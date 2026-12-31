#include "threepp/extras/geometry/Sdf.hpp"

#include "threepp/core/BufferGeometry.hpp"

#include <array>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace threepp;
using namespace threepp::sdf;

// Dual marching cubes. Where the surface passes through a cell of the grid it is one or more
// loops over the cell's faces, and each loop becomes a vertex: the middle of the places where
// it crosses the cell's edges. Each edge of the grid that the surface crosses becomes a
// quadrilateral between the four cells round it.
//
// Two cells see the same four signs on the face between them, and join up what crosses it by the
// same rule, so nothing is left open. One thing can still go wrong: a loop that crosses one face
// twice, on both sides of it. All four quadrilaterals there would then have the same edge. There
// the four crossings are joined up the other way for both cells, which parts either loop in two.
// (Schaefer, Ju and Warren 2007 and Wenger 2013 write about this. The 36 of the 256 cells it can
// happen to have one such face each, and no other face with four crossings.)

namespace {

    constexpr int kSide = 8;// nodes along a brick
    constexpr int kNodes = kSide * kSide * kSide;
    constexpr unsigned int kNone = 0xffffffffu;

    // Corners are numbered with a bit for each axis, and an edge by its axis and the corner it
    // starts from. A face is its axis, and which end of it.
    constexpr int edgeOf(int axis, int corner) {
        const int b = (axis + 1) % 3, c = (axis + 2) % 3;
        return axis * 4 + ((corner >> b) & 1) + 2 * ((corner >> c) & 1);
    }

    struct Loops {
        std::array<signed char, 12> of{};// the loop that crosses each edge, -1 where none does
        int count = 0;
        int twice = -1;// the face that one loop crosses twice
    };

    // `turned` is the face to join up the other way, if any.
    Loops loopsOf(int inside, int turned) {
        std::array<int, 12> parent{};
        std::iota(parent.begin(), parent.end(), 0);
        const auto root = [&](int e) {
            while (parent[static_cast<size_t>(e)] != e) e = parent[static_cast<size_t>(e)];
            return e;
        };
        const auto link = [&](int e, int f) { parent[static_cast<size_t>(root(e))] = root(f); };
        std::array<std::array<int, 4>, 6> round{};
        std::array<bool, 6> four{};
        for (int face = 0; face < 6; ++face) {
            const int axis = face / 2, b = (axis + 1) % 3, c = (axis + 2) % 3, base = (face % 2) << axis;
            const std::array<int, 4> corner{base, base | 1 << b, base | 1 << b | 1 << c, base | 1 << c};
            std::array<bool, 4> in{};
            auto& edge = round[static_cast<size_t>(face)];// from each corner to the next
            for (size_t i = 0; i < 4; ++i) {
                in[i] = (inside >> corner[i]) & 1;
                edge[i] = edgeOf(i % 2 == 0 ? b : c, std::min(corner[i], corner[(i + 1) % 4]));
            }
            std::array<int, 4> crossed{};
            size_t n = 0;
            for (size_t i = 0; i < 4; ++i)
                if (in[i] != in[(i + 1) % 4]) crossed[n++] = edge[i];
            if (n == 2) link(crossed[0], crossed[1]);
            if (n == 4) {
                four[static_cast<size_t>(face)] = true;
                // Each corner that is inside is cut off by itself; turned, each that is outside.
                for (size_t i = 0; i < 4; ++i)
                    if (in[i] == (face != turned)) link(edge[(i + 3) % 4], edge[i]);
            }
        }
        Loops l;
        l.of.fill(-1);
        std::array<int, 12> number{};
        number.fill(-1);
        for (int axis = 0; axis < 3; ++axis) {
            for (int corner = 0; corner < 8; ++corner) {
                if ((corner >> axis) & 1 || ((inside >> corner) & 1) == ((inside >> (corner | 1 << axis)) & 1)) continue;
                const int e = edgeOf(axis, corner);
                int& k = number[static_cast<size_t>(root(e))];
                if (k < 0) k = l.count++;
                l.of[static_cast<size_t>(e)] = static_cast<signed char>(k);
            }
        }
        for (size_t face = 0; face < 6; ++face) {
            const auto of = [&](size_t i) { return l.of[static_cast<size_t>(round[face][i])]; };
            if (four[face] && of(0) == of(1) && of(0) == of(2) && of(0) == of(3)) l.twice = static_cast<int>(face);
        }
        return l;
    }

    // By the corners inside; with 256 added, its face that is crossed twice joined up the other way.
    const std::array<Loops, 512>& loops() {
        static const std::array<Loops, 512> all = [] {
            std::array<Loops, 512> t;
            for (int m = 0; m < 256; ++m) {
                t[static_cast<size_t>(m)] = loopsOf(m, -1);
                t[static_cast<size_t>(m + 256)] = loopsOf(m, t[static_cast<size_t>(m)].twice);
            }
            return t;
        }();
        return all;
    }

    struct Int3 {
        int x, y, z;
        [[nodiscard]] int operator[](int a) const { return a == 0 ? x : a == 1 ? y : z; }
    };

    struct Brick {
        std::array<float, kNodes> value;
        // Of the cells whose lowest node each node is.
        std::array<unsigned int, kNodes> first;// its first vertex, kNone where the surface does not pass
        std::array<unsigned short, kNodes> kind;
    };

    class Mesher {

    public:
        Mesher(const Distances& distance, const Box3& box, float cell, const MeshOptions& options, std::size_t batch)
            : f_(distance), options_(options), low_(box.min()), cell_(cell), batch_(std::max<std::size_t>(batch, kNodes)) {
            if (!(cell > 0.f) || !std::isfinite(cell)) throw std::invalid_argument("sdf::mesh: the cell size must be above 0");
            const Vector3 size = box.max() - box.min();
            double bricks = 1.;
            std::array<int, 3> n{};
            for (int a = 0; a < 3; ++a) {
                const float s = size[static_cast<size_t>(a)];
                if (!(s > 0.f) || !std::isfinite(s)) throw std::invalid_argument("sdf::mesh: the box is empty");
                const double nodes = std::max(std::ceil(static_cast<double>(s) / cell - 1e-3) + 1., 2.);
                bricks *= std::ceil((nodes + 2.) / kSide);
                if (bricks > double(1 << 24)) throw std::length_error("sdf::mesh: the cells are far too small for this box");
                n[static_cast<size_t>(a)] = static_cast<int>(nodes);
            }
            // One more layer of nodes round the box, in the same places as its outermost ones. The
            // cells between are flat: what they add is the surface's edge, on the box.
            own_ = {n[0], n[1], n[2]};
            nodes_ = {n[0] + 2, n[1] + 2, n[2] + 2};
            bricks_ = {(nodes_.x + kSide - 1) / kSide, (nodes_.y + kSide - 1) / kSide, (nodes_.z + kSide - 1) / kSide};
        }

        Surface run() {
            find();
            Surface s;
            place(s);
            connect();
            if (options_.crumbs > 0.f) sweep(s);
            pull(s);
            finish(s);
            return s;
        }

    private:
        const Distances& f_;
        const MeshOptions options_;
        const Vector3 low_;
        const float cell_;
        const std::size_t batch_;
        Int3 own_{}, nodes_{}, bricks_{};

        std::vector<float> middle_;// each brick's distance in its middle
        std::vector<int> slot_;    // where in brick_ it is, -1 for one that was not looked into
        std::vector<Brick> brick_;
        std::vector<int> which_;           // the brick each of brick_ is
        std::vector<int> order_;           // brick_ in the order of those numbers, not the order they were found in
        std::vector<unsigned char> onEdge_;// a bit for each axis along which a vertex must stay where it is
        std::vector<std::array<unsigned int, 4>> quads_;

        template<class Fn>
        static void parallel(std::size_t n, Fn&& fn) { ThreadPool::shared().parallelFor(0, static_cast<int>(n), fn); }

        [[nodiscard]] float along(int axis, int node) const {
            return low_[static_cast<size_t>(axis)] + cell_ * static_cast<float>(std::clamp(node - 1, 0, own_[axis] - 1));
        }
        [[nodiscard]] Vector3 at(const Int3& n) const { return {along(0, n.x), along(1, n.y), along(2, n.z)}; }
        [[nodiscard]] int brickAt(const Int3& b) const { return b.x + bricks_.x * (b.y + bricks_.y * b.z); }
        [[nodiscard]] Int3 brick(int i) const { return {i % bricks_.x, i / bricks_.x % bricks_.y, i / bricks_.x / bricks_.y}; }
        [[nodiscard]] int brickOf(const Int3& n) const { return brickAt({n.x / kSide, n.y / kSide, n.z / kSide}); }
        static std::size_t inBrick(const Int3& n) { return static_cast<std::size_t>(n.x % kSide + kSide * (n.y % kSide + kSide * (n.z % kSide))); }

        [[nodiscard]] float value(const Int3& n) const {
            const auto b = static_cast<size_t>(brickOf(n));
            return slot_[b] < 0 ? middle_[b] : brick_[static_cast<size_t>(slot_[b])].value[inBrick(n)];
        }
        static Int3 corner(const Int3& cell, int c) { return {cell.x + (c & 1), cell.y + ((c >> 1) & 1), cell.z + (c >> 2)}; }
        [[nodiscard]] int inside(const Int3& cell) const {
            int mask = 0;
            for (int c = 0; c < 8; ++c) mask |= (value(corner(cell, c)) < 0.f) << c;
            return mask;
        }
        [[nodiscard]] bool isCell(const Int3& c) const {
            return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < nodes_.x - 1 && c.y < nodes_.y - 1 && c.z < nodes_.z - 1;
        }

        // `count` distances, asked for in batches that `points` fills in from one index to another.
        template<class Points>
        void ask(std::size_t count, std::vector<float>& to, const Points& points) const {
            to.resize(count);
            std::vector<Vector3> p(std::min(count, batch_));
            for (std::size_t from = 0; from < count; from += batch_) {
                const std::size_t n = std::min(batch_, count - from);
                parallel(n, [&](int i) { p[static_cast<size_t>(i)] = points(from + static_cast<size_t>(i)); });
                f_(p.data(), to.data() + from, n);
            }
            // What is not a number is outside, and nothing is without end.
            for (float& d : to) d = std::isnan(d) ? cell_ : std::clamp(d, -1e9f, 1e9f);
        }

        // Looks into every brick the surface passes through.
        void find() {
            const std::size_t count = static_cast<std::size_t>(bricks_.x) * static_cast<std::size_t>(bricks_.y) * static_cast<std::size_t>(bricks_.z);
            const auto ends = [&](int i, Vector3& a, Vector3& b) {
                const Int3 k = brick(i);
                a = at({k.x * kSide, k.y * kSide, k.z * kSide}), b = at({k.x * kSide + kSide, k.y * kSide + kSide, k.z * kSide + kSide});
            };
            const auto centre = [&](std::size_t i) {
                Vector3 a, b;
                ends(static_cast<int>(i), a, b);
                return (a + b) * 0.5f;
            };
            ask(count, middle_, centre);
            slot_.assign(count, -1);

            std::vector<unsigned char> wanted(count, 0);
            parallel(count, [&](int i) {
                const auto n = static_cast<size_t>(i);
                const Int3 k = brick(i);
                Vector3 a, b;
                ends(i, a, b);
                const Vector3 here = (a + b) * 0.5f;
                // The distances may change faster than the point moves: as much as they do from here to the next bricks.
                float slope = 1.f;
                for (int axis = 0; axis < 3; ++axis) {
                    for (const int step : {-1, 1}) {
                        Int3 o = k;
                        (axis == 0 ? o.x : axis == 1 ? o.y : o.z) += step;
                        if (o[axis] < 0 || o[axis] >= bricks_[axis]) continue;
                        const auto m = static_cast<size_t>(brickAt(o));
                        const float apart = (centre(m) - here).length();
                        if (apart > 0.f) slope = std::max(slope, std::abs(middle_[m] - middle_[n]) / apart);
                    }
                }
                wanted[n] = !(std::abs(middle_[n]) > std::min(slope, 8.f) * 0.5f * (b - a).length());
                // The surface is somewhere between two that are not on the same side of it.
                for (int c = 0; c < 27 && !wanted[n]; ++c) {
                    const Int3 o{k.x + c % 3 - 1, k.y + c / 3 % 3 - 1, k.z + c / 9 - 1};
                    if (o.x < 0 || o.y < 0 || o.z < 0 || o.x >= bricks_.x || o.y >= bricks_.y || o.z >= bricks_.z) continue;
                    wanted[n] = (middle_[static_cast<size_t>(brickAt(o))] < 0.f) != (middle_[n] < 0.f);
                }
            });
            std::vector<int> next;
            for (std::size_t i = 0; i < count; ++i)
                if (wanted[i]) next.push_back(static_cast<int>(i));

            while (!next.empty()) {
                const std::size_t from = brick_.size();
                look(next);
                // Where the surface leaves a brick for one that has not been looked into, that one is next.
                std::vector<std::vector<int>> found(next.size());
                parallel(next.size(), [&](int i) {
                    const Int3 k = brick(which_[from + static_cast<size_t>(i)]);
                    for (int z = -1; z < kSide; ++z) {
                        for (int y = -1; y < kSide; ++y) {
                            const bool rim = z == -1 || z == kSide - 1 || y == -1 || y == kSide - 1;
                            for (int x = -1; x < kSide; x += rim ? 1 : kSide) {
                                const Int3 cell{k.x * kSide + x, k.y * kSide + y, k.z * kSide + z};
                                if (!isCell(cell)) continue;
                                const int mask = inside(cell);
                                if (mask == 0 || mask == 255) continue;
                                for (int c = 0; c < 8; ++c) {
                                    const int b = brickOf(corner(cell, c));
                                    if (slot_[static_cast<size_t>(b)] < 0) found[static_cast<size_t>(i)].push_back(b);
                                }
                            }
                        }
                    }
                });
                next.clear();
                for (const auto& each : found) next.insert(next.end(), each.begin(), each.end());
                std::sort(next.begin(), next.end());
                next.erase(std::unique(next.begin(), next.end()), next.end());
            }
        }

        void look(const std::vector<int>& bricks) {
            std::vector<float> d;
            ask(bricks.size() * kNodes, d, [&](std::size_t i) {
                const Int3 k = brick(bricks[i / kNodes]);
                const int n = static_cast<int>(i % kNodes);
                return at({k.x * kSide + n % kSide, k.y * kSide + n / kSide % kSide, k.z * kSide + n / kSide / kSide});
            });
            const std::size_t from = brick_.size();
            brick_.resize(from + bricks.size());
            which_.insert(which_.end(), bricks.begin(), bricks.end());
            parallel(bricks.size(), [&](int i) {
                const auto n = static_cast<size_t>(i);
                std::copy_n(d.begin() + static_cast<std::ptrdiff_t>(n * kNodes), kNodes, brick_[from + n].value.begin());
                slot_[static_cast<size_t>(bricks[n])] = static_cast<int>(from + n);
            });
        }

        template<class Fn>
        void eachNode(int slot, const Fn& fn) const {
            const Int3 k = brick(which_[static_cast<size_t>(slot)]);
            for (int z = k.z * kSide; z < std::min((k.z + 1) * kSide, nodes_.z); ++z)
                for (int y = k.y * kSide; y < std::min((k.y + 1) * kSide, nodes_.y); ++y)
                    for (int x = k.x * kSide; x < std::min((k.x + 1) * kSide, nodes_.x); ++x) fn(Int3{x, y, z});
        }

        // A vertex to every loop.
        void place(Surface& s) {
            const auto& all = loops();
            std::vector<unsigned int> from(brick_.size() + 1, 0);
            parallel(brick_.size(), [&](int i) {
                auto& b = brick_[static_cast<size_t>(i)];
                b.first.fill(kNone), b.kind.fill(0);
                unsigned int n = 0;
                eachNode(i, [&](const Int3& cell) {
                    if (!isCell(cell)) return;
                    int kind = inside(cell);
                    if (kind == 0 || kind == 255) return;
                    if (const int face = all[static_cast<size_t>(kind)].twice; face >= 0) {
                        Int3 over = cell;
                        (face / 2 == 0 ? over.x : face / 2 == 1 ? over.y : over.z) += face % 2 == 0 ? -1 : 1;
                        if (isCell(over) && all[static_cast<size_t>(inside(over))].twice == (face ^ 1)) kind += 256;
                    }
                    b.first[inBrick(cell)] = n, b.kind[inBrick(cell)] = static_cast<unsigned short>(kind);
                    n += static_cast<unsigned int>(all[static_cast<size_t>(kind)].count);
                });
                from[static_cast<size_t>(i) + 1] = n;
            });
            order_.resize(brick_.size());
            std::iota(order_.begin(), order_.end(), 0);
            std::sort(order_.begin(), order_.end(), [&](int a, int b) { return which_[static_cast<size_t>(a)] < which_[static_cast<size_t>(b)]; });
            unsigned int count = 0;
            std::vector<unsigned int> start(brick_.size());
            for (const int i : order_) start[static_cast<size_t>(i)] = count, count += from[static_cast<size_t>(i) + 1];
            s.positions.resize(count), onEdge_.assign(count, 0);

            parallel(brick_.size(), [&](int i) {
                auto& b = brick_[static_cast<size_t>(i)];
                eachNode(i, [&](const Int3& cell) {
                    unsigned int& first = b.first[inBrick(cell)];
                    if (first == kNone) return;
                    first += start[static_cast<size_t>(i)];
                    const Loops& l = all[b.kind[inBrick(cell)]];
                    std::array<float, 8> d{};
                    std::array<Vector3, 8> p;
                    for (int c = 0; c < 8; ++c) d[static_cast<size_t>(c)] = value(corner(cell, c)), p[static_cast<size_t>(c)] = at(corner(cell, c));
                    std::array<Vector3, 4> sum;
                    std::array<float, 4> n{};
                    for (int axis = 0; axis < 3; ++axis) {
                        for (int c = 0; c < 8; ++c) {
                            if ((c >> axis) & 1) continue;
                            const int loop = l.of[static_cast<size_t>(edgeOf(axis, c))];
                            if (loop < 0) continue;
                            const auto a = static_cast<size_t>(c), e = static_cast<size_t>(c | 1 << axis);
                            sum[static_cast<size_t>(loop)] += p[a] + (p[e] - p[a]) * std::clamp(d[a] / (d[a] - d[e]), 0.f, 1.f);
                            n[static_cast<size_t>(loop)] += 1.f;
                        }
                    }
                    unsigned char flat = 0;
                    for (int axis = 0; axis < 3; ++axis) flat |= static_cast<unsigned char>((cell[axis] == 0 || cell[axis] == nodes_[axis] - 2) << axis);
                    for (int k = 0; k < l.count; ++k) {
                        Vector3 middle = sum[static_cast<size_t>(k)] * (1.f / n[static_cast<size_t>(k)]);
                        for (int axis = 0; axis < 3; ++axis)
                            if ((flat >> axis) & 1) middle[static_cast<size_t>(axis)] = along(axis, cell[axis]);// to the last bit
                        s.positions[first + static_cast<unsigned int>(k)] = middle;
                        onEdge_[first + static_cast<unsigned int>(k)] = flat;
                    }
                });
            });
        }

        // The quadrilateral round every edge that is crossed.
        void connect() {
            const auto& all = loops();
            std::vector<std::vector<std::array<unsigned int, 4>>> each(brick_.size());
            parallel(brick_.size(), [&](int i) {
                eachNode(order_[static_cast<size_t>(i)], [&](const Int3& node) {
                    const bool in = value(node) < 0.f;
                    for (int axis = 0; axis < 3; ++axis) {
                        const int b = (axis + 1) % 3, c = (axis + 2) % 3;
                        if (node[axis] + 1 >= nodes_[axis] || node[b] < 1 || node[c] < 1 || node[b] > nodes_[b] - 2 || node[c] > nodes_[c] - 2) continue;
                        if (in == (value(corner(node, 1 << axis)) < 0.f)) continue;
                        std::array<unsigned int, 4> q{};
                        for (int k = 0; k < 4; ++k) {
                            // Round the axis, against the clock.
                            const int back = (k == 1 || k == 2 ? 1 << b : 0) | (k >= 2 ? 1 << c : 0);
                            const Int3 cell{node.x - (back & 1), node.y - ((back >> 1) & 1), node.z - (back >> 2)};
                            const Brick& of = brick_[static_cast<size_t>(slot_[static_cast<size_t>(brickOf(cell))])];
                            const std::size_t at = inBrick(cell);
                            q[static_cast<size_t>(in ? k : 3 - k)] = of.first[at] + static_cast<unsigned int>(all[of.kind[at]].of[static_cast<size_t>(edgeOf(axis, back))]);
                        }
                        each[static_cast<size_t>(i)].push_back(q);
                    }
                });
            });
            std::size_t n = 0;
            for (const auto& e : each) n += e.size();
            quads_.reserve(n);
            for (const auto& e : each) quads_.insert(quads_.end(), e.begin(), e.end());
            brick_ = {}, slot_ = {}, middle_ = {}, which_ = {}, order_ = {};
        }

        // Leaves the small pieces out.
        void sweep(Surface& s) {
            std::vector<unsigned int> parent(s.positions.size());
            std::iota(parent.begin(), parent.end(), 0u);
            const auto root = [&](unsigned int v) {
                while (parent[v] != v) v = parent[v] = parent[parent[v]];
                return v;
            };
            for (const auto& q : quads_)
                for (size_t k = 1; k < 4; ++k) parent[root(q[k])] = root(q[0]);
            std::vector<unsigned int> size(parent.size(), 0);
            unsigned int largest = 0;
            for (unsigned int v = 0; v < parent.size(); ++v) largest = std::max(largest, ++size[root(v)]);
            const float least = options_.crumbs * static_cast<float>(largest);
            std::vector<unsigned int> now(parent.size(), kNone);
            unsigned int n = 0;
            for (unsigned int v = 0; v < parent.size(); ++v) {
                if (static_cast<float>(size[root(v)]) < least) continue;
                s.positions[n] = s.positions[v], onEdge_[n] = onEdge_[v];
                now[v] = n++;
            }
            s.positions.resize(n), onEdge_.resize(n);
            std::size_t kept = 0;
            for (const auto& q : quads_)
                if (now[q[0]] != kNone) quads_[kept++] = {now[q[0]], now[q[1]], now[q[2]], now[q[3]]};
            quads_.resize(kept);
        }

        // The slope at each of `p`, from places `step` away: the four corners of a tetrahedron, or both ways along
        // each axis. The four are off by as much as the solid is curved over a step, which would show in a normal.
        template<std::size_t N>
        void slopes(const std::vector<Vector3>& p, float step, const std::array<Vector3, N>& ways, std::vector<Vector3>& to) const {
            std::vector<float> d;
            ask(p.size() * N, d, [&](std::size_t i) { return p[i / N] + ways[i % N] * step; });
            to.resize(p.size());
            parallel(p.size(), [&](int i) {
                Vector3 g;
                for (size_t k = 0; k < N; ++k) g += ways[k] * d[N * static_cast<size_t>(i) + k];
                to[static_cast<size_t>(i)] = g * (3.f / (static_cast<float>(N) * step));
            });
        }

        // Each vertex goes down the slope to the surface, no more than a cell away, and stays where it was nearest to it.
        void pull(Surface& s) {
            if (s.positions.empty() || options_.pulls <= 0) return;
            constexpr float c = 0.57735027f;
            static const std::array<Vector3, 4> corners{Vector3(c, -c, -c), Vector3(-c, -c, c), Vector3(-c, c, -c), Vector3(c, c, c)};
            const std::vector<Vector3> start = s.positions;
            std::vector<Vector3> p = start, g;
            std::vector<float> d, best(p.size(), Infinity<float>);
            for (int k = 0; k <= options_.pulls; ++k) {
                ask(p.size(), d, [&](std::size_t i) { return p[i]; });
                parallel(p.size(), [&](int i) {
                    const auto n = static_cast<size_t>(i);
                    if (std::abs(d[n]) < best[n]) best[n] = std::abs(d[n]), s.positions[n] = p[n];
                });
                if (k == options_.pulls) break;
                slopes(p, 0.25f * cell_, corners, g);
                parallel(p.size(), [&](int i) {
                    const auto n = static_cast<size_t>(i);
                    Vector3 w = g[n];
                    if (onEdge_[n] & 1) w.x = 0.f;
                    if (onEdge_[n] & 2) w.y = 0.f;
                    if (onEdge_[n] & 4) w.z = 0.f;
                    const float steep = w.dot(w);
                    if (!(steep > 1e-6f)) return;
                    Vector3 step = w * (-d[n] / steep);
                    if (const float far = step.length(); far > 0.5f * cell_) step *= 0.5f * cell_ / far;
                    Vector3 off = p[n] + step - start[n];
                    if (const float far = off.length(); far > cell_) off *= cell_ / far;
                    p[n] = start[n] + off;
                });
            }
        }

        // Normals, and each quadrilateral as two triangles.
        void finish(Surface& s) const {
            if (s.positions.empty()) return;
            static const std::array<Vector3, 6> axes{Vector3(1.f, 0.f, 0.f), Vector3(-1.f, 0.f, 0.f), Vector3(0.f, 1.f, 0.f), Vector3(0.f, -1.f, 0.f), Vector3(0.f, 0.f, 1.f), Vector3(0.f, 0.f, -1.f)};
            slopes(s.positions, std::max(options_.normals, 1e-2f) * cell_, axes, s.normals);
            s.index.resize(quads_.size() * 6);
            parallel(quads_.size(), [&](int i) {
                const auto& q = quads_[static_cast<size_t>(i)];
                const Vector3 one = s.positions[q[2]] - s.positions[q[0]], other = s.positions[q[3]] - s.positions[q[1]];
                // Over the shorter way, or a ridge that runs askew to the grid is a saw.
                const std::array<unsigned int, 6> t = one.dot(one) <= other.dot(other) ? std::array<unsigned int, 6>{q[0], q[1], q[2], q[0], q[2], q[3]}
                                                                                       : std::array<unsigned int, 6>{q[0], q[1], q[3], q[1], q[2], q[3]};
                std::copy(t.begin(), t.end(), s.index.begin() + 6 * static_cast<std::ptrdiff_t>(i));
            });
            // Where the distances have no slope, the faces round it say which way is out.
            std::vector<unsigned int> flat;
            for (unsigned int v = 0; v < s.normals.size(); ++v) {
                const float l = s.normals[v].length();
                if (l > 1e-6f && std::isfinite(l)) s.normals[v] *= 1.f / l;
                else flat.push_back(v), s.normals[v].set(0.f, 0.f, 0.f);
            }
            if (flat.empty()) return;
            std::vector<Vector3> out(s.normals.size());
            for (std::size_t i = 0; i < s.index.size(); i += 3) {
                Vector3 n;
                n.crossVectors(s.positions[s.index[i + 1]] - s.positions[s.index[i]], s.positions[s.index[i + 2]] - s.positions[s.index[i]]);
                for (size_t k = 0; k < 3; ++k) out[s.index[i + k]] += n;
            }
            for (const unsigned int v : flat) {
                const float l = out[v].length();
                s.normals[v] = l > 0.f ? out[v] * (1.f / l) : Vector3(0.f, 1.f, 0.f);
            }
        }
    };

    // The distances at N places about each of `count` points: place(i, k) is the k-th of the i-th, done(i, distances) gets
    // the N of it.
    template<std::size_t N, class Place, class Done>
    void about(const Distances& distance, std::size_t count, std::size_t batch, const Place& place, const Done& done) {
        const std::size_t most = std::max<std::size_t>(batch / N, 1);
        std::vector<Vector3> p;
        std::vector<float> d;
        for (std::size_t from = 0; from < count; from += most) {
            const std::size_t n = std::min(most, count - from);
            p.resize(n * N), d.resize(n * N);
            ThreadPool::shared().parallelFor(0, static_cast<int>(n), [&](int i) {
                const auto s = static_cast<std::size_t>(i);
                for (std::size_t k = 0; k < N; ++k) p[N * s + k] = place(from + s, k);
            });
            distance(p.data(), d.data(), p.size());
            ThreadPool::shared().parallelFor(0, static_cast<int>(n), [&](int i) {
                const auto s = static_cast<std::size_t>(i);
                done(from + s, &d[N * s]);
            });
        }
    }

    // The six that are `step` away from each point, there and back along x, y and z.
    template<class Done>
    void aside(const Distances& distance, const std::vector<Vector3>& points, float step, std::size_t batch, const Done& done) {
        const auto place = [&](std::size_t i, std::size_t k) {
            Vector3 p = points[i];
            p[k / 2] += k % 2 == 0 ? step : -step;
            return p;
        };
        about<6>(distance, points.size(), batch, place, done);
    }

}// namespace

std::vector<Vector3> sdf::normals(const Distances& distance, const std::vector<Vector3>& points, float step, std::size_t batch) {
    if (!(step > 0.f)) throw std::invalid_argument("sdf::normals: the step must be above 0");
    std::vector<Vector3> out(points.size());
    aside(distance, points, step, batch, [&](std::size_t i, const float* d) {
        const Vector3 g(d[0] - d[1], d[2] - d[3], d[4] - d[5]);
        const float l = g.length();
        out[i] = l > 0.f && std::isfinite(l) ? g * (1.f / l) : Vector3();
    });
    return out;
}

std::vector<float> sdf::occlusion(const Distances& distance, const std::vector<Vector3>& points, const std::vector<Vector3>& facing, float reach, std::size_t batch) {
    if (!(reach > 0.f)) throw std::invalid_argument("sdf::occlusion: the reach must be above 0");
    if (facing.size() != points.size()) throw std::invalid_argument("sdf::occlusion: " + std::to_string(facing.size()) + " normals for " + std::to_string(points.size()) + " points");
    constexpr std::size_t kSteps = 5;
    const auto far = [&](std::size_t k) { return reach * static_cast<float>(k + 1) / static_cast<float>(kSteps); };
    std::vector<float> out(points.size());
    const auto place = [&](std::size_t i, std::size_t k) { return points[i] + facing[i] * far(k); };
    about<kSteps>(distance, points.size(), batch, place, [&](std::size_t i, const float* d) {
        // On a plain the distance is as much as one has gone. What is near counts for more.
        float hidden = 0.f, all = 0.f, weight = 1.f;
        for (std::size_t k = 0; k < kSteps; ++k, weight *= 0.75f) {
            hidden += weight * std::clamp(1.f - d[k] / far(k), 0.f, 1.f);
            all += weight;
        }
        out[i] = 1.f - hidden / all;
    });
    return out;
}

std::vector<float> sdf::convexity(const Distances& distance, const std::vector<Vector3>& points, float size, std::size_t batch) {
    if (!(size > 0.f)) throw std::invalid_argument("sdf::convexity: the size must be above 0");
    std::vector<float> out(points.size());
    aside(distance, points, size, batch, [&](std::size_t i, const float* d) {
        out[i] = std::clamp((d[0] + d[1] + d[2] + d[3] + d[4] + d[5]) / (2.f * size), -1.f, 1.f);
    });
    return out;
}

Surface sdf::meshInBatches(const Distances& distance, const Box3& box, float cell, const MeshOptions& options, std::size_t batch) {
    return Mesher(distance, box, cell, options, batch).run();
}

std::shared_ptr<BufferGeometry> Surface::geometry() const {
    const auto flat = [](const std::vector<Vector3>& from) {
        std::vector<float> to(from.size() * 3);
        for (std::size_t i = 0; i < from.size(); ++i) to[3 * i] = from[i].x, to[3 * i + 1] = from[i].y, to[3 * i + 2] = from[i].z;
        return FloatBufferAttribute::create(std::move(to), 3);
    };
    auto g = BufferGeometry::create();
    g->setAttribute("position", flat(positions));
    g->setAttribute("normal", flat(normals));
    g->setIndex(index);
    return g;
}
