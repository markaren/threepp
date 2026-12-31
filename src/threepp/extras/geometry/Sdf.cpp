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
//
// Where it is to be finer, cells are parted in eight, and those again. An edge with cells of two
// sizes round it goes by the smaller ones, and over the face of a larger one there are only three
// cells round it: that is a triangle.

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
        [[nodiscard]] int& operator[](int a) { return a == 0 ? x : a == 1 ? y : z; }
    };

    // From the lowest to the highest, both of them too.
    struct Block {
        Int3 low, high;

        [[nodiscard]] bool has(const Int3& c) const {
            return c.x >= low.x && c.y >= low.y && c.z >= low.z && c.x <= high.x && c.y <= high.y && c.z <= high.z;
        }
        [[nodiscard]] bool has(const Block& b) const { return has(b.low) && has(b.high); }
    };
    bool within(const std::vector<Block>& blocks, const Int3& c) {
        for (const Block& b : blocks)
            if (b.has(c)) return true;
        return false;
    }

    struct Brick {
        std::array<float, kNodes> value;
        // Of the cells whose lowest node each node is.
        std::array<unsigned int, kNodes> first;// its first vertex, kNone where the surface does not pass
        std::array<unsigned short, kNodes> kind;
    };

    Int3 corner(const Int3& cell, int c) { return {cell.x + (c & 1), cell.y + ((c >> 1) & 1), cell.z + (c >> 2)}; }

    // The grid over the box, or one that is twice as fine as the one before it and in place of some of its cells.
    //
    // One more layer of nodes goes round the box, in the same places as its outermost ones. The
    // cells between are flat: what they add is the surface's edge, on the box.
    //
    // So node i of a grid is node 2i - 1 of the next, and cell i is cells 2i - 1 and 2i of it. Only the
    // flat ones are not parted that way.
    struct Grid {
        Vector3 low;
        float cell = 0.f;
        Int3 own{}, nodes{};   // how many along each axis, in the box and with that layer
        Int3 first{}, bricks{};// the lowest brick there is, and how many
        const Grid* before = nullptr;
        std::vector<Block> here;// the cells of the grid before that this one is in place of
        std::vector<Block> gone;// the cells of this one that the next is in place of

        std::vector<float> middle;      // each brick's distance in its middle
        std::vector<unsigned char> open;// 0 for a brick where this grid has nothing to say
        std::vector<int> slot;          // where in `looked` it is, -1 for one that was not looked into
        std::vector<Brick> looked;
        std::vector<int> which;// the brick each of those is
        std::vector<int> order;// they in the order of those numbers, not the order they were found in

        [[nodiscard]] float along(int axis, int node) const {
            return low[static_cast<size_t>(axis)] + cell * static_cast<float>(std::clamp(node - 1, 0, own[axis] - 1));
        }
        [[nodiscard]] Vector3 at(const Int3& n) const { return {along(0, n.x), along(1, n.y), along(2, n.z)}; }
        [[nodiscard]] int brickAt(const Int3& b) const { return b.x - first.x + bricks.x * (b.y - first.y + bricks.y * (b.z - first.z)); }
        [[nodiscard]] Int3 brick(int i) const { return {first.x + i % bricks.x, first.y + i / bricks.x % bricks.y, first.z + i / bricks.x / bricks.y}; }
        [[nodiscard]] int brickOf(const Int3& n) const { return brickAt({n.x / kSide, n.y / kSide, n.z / kSide}); }
        [[nodiscard]] bool isOpen(const Int3& b) const {
            return b.x >= first.x && b.y >= first.y && b.z >= first.z && b.x < first.x + bricks.x && b.y < first.y + bricks.y && b.z < first.z + bricks.z && open[static_cast<size_t>(brickAt(b))];
        }
        static std::size_t inBrick(const Int3& n) { return static_cast<std::size_t>(n.x % kSide + kSide * (n.y % kSide + kSide * (n.z % kSide))); }

        [[nodiscard]] float value(const Int3& n) const {
            const auto b = static_cast<size_t>(brickOf(n));
            return slot[b] < 0 ? middle[b] : looked[static_cast<size_t>(slot[b])].value[inBrick(n)];
        }
        [[nodiscard]] int inside(const Int3& c) const {
            int mask = 0;
            for (int k = 0; k < 8; ++k) mask |= (value(corner(c, k)) < 0.f) << k;
            return mask;
        }
        [[nodiscard]] bool isCell(const Int3& c) const {
            return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < nodes.x - 1 && c.y < nodes.y - 1 && c.z < nodes.z - 1;
        }
        // The cell of the grid before that a cell is part of.
        static Int3 whole(const Int3& c) { return {(c.x + 1) / 2, (c.y + 1) / 2, (c.z + 1) / 2}; }
        // Whether a cell is this grid's, and not a finer or a coarser one's.
        [[nodiscard]] bool has(const Int3& c) const { return isCell(c) && (!before || within(here, whole(c))) && !within(gone, c); }
        // Its nodes, for a block of cells of the grid before.
        [[nodiscard]] Block nodesOf(const Block& b) const {
            Block n{};
            for (int a = 0; a < 3; ++a) n.low[a] = std::max(2 * b.low[a] - 1, 0), n.high[a] = std::min(2 * b.high[a] + 1, nodes[a] - 1);
            return n;
        }
        // The cells of the grid before that nodes are in, or on the rim of.
        static Block round(const Block& n) { return {{n.low.x / 2, n.low.y / 2, n.low.z / 2}, {(n.high.x + 1) / 2, (n.high.y + 1) / 2, (n.high.z + 1) / 2}}; }

        // ------ where it meets the grid before
        //
        // Both have to see the same on the faces between them. So a node there does not get its own distance but what the
        // coarser grid makes of the place: that of its own node, or halfway between two or four of them. Each edge that is
        // crossed there is then crossed once here too, in one of its halves.

        [[nodiscard]] bool meets(const Int3& n) const {
            const Block r = round({n, n});
            bool in = false, out = false;
            for (int z = r.low.z; z <= r.high.z; ++z)
                for (int y = r.low.y; y <= r.high.y; ++y)
                    for (int x = r.low.x; x <= r.high.x; ++x) (within(here, {x, y, z}) ? in : out) = true;
            return in && out;
        }
        // Halfway from a node to the next.
        [[nodiscard]] float halfway(const Int3& n, int axis) const {
            const float a = value(n), b = value(corner(n, 1 << axis)), mean = 0.5f * (a + b);
            if (mean >= 0.f || (a < 0.f) == (b < 0.f)) return mean;
            // On a face with four crossings each corner that is inside is cut off by itself: what is between them is outside.
            for (const int other : {(axis + 1) % 3, (axis + 2) % 3}) {
                for (const int step : {-1, 1}) {
                    Int3 m = n;
                    m[other] += step;
                    if (m[other] < 0 || m[other] >= nodes[other]) continue;
                    if ((value(m) < 0.f) == (b < 0.f) && (value(corner(m, 1 << axis)) < 0.f) == (a < 0.f)) return 0.f;
                }
            }
            return mean;
        }
        [[nodiscard]] float given(const Int3& n) const {
            const Int3 at{(n.x + 1) / 2, (n.y + 1) / 2, (n.z + 1) / 2};// the node it is, or the one below it
            std::array<int, 3> half{};
            size_t halves = 0;
            for (int a = 0; a < 3; ++a)
                if (n[a] % 2 == 0) half[halves++] = a;
            if (halves == 0) return before->value(at);
            if (halves == 1) return before->halfway(at, half[0]);
            const int a = half[0], b = half[1];
            return 0.25f * (before->halfway(at, a) + before->halfway(corner(at, 1 << b), a) + before->halfway(at, b) + before->halfway(corner(at, 1 << a), b));
        }
        // The vertex of a cell of the grid before where an edge of this one crosses it, along one of its edges or over one of
        // its faces.
        [[nodiscard]] unsigned int beyond(const Int3& node, int axis, const Int3& c) const {
            const Brick& of = before->looked[static_cast<size_t>(before->slot[static_cast<size_t>(before->brickOf(c))])];
            const Loops& l = loops()[of.kind[inBrick(c)]];
            const auto vertex = [&](int edge) { return l.of[static_cast<size_t>(edge)] < 0 ? kNone : of.first[inBrick(c)] + static_cast<unsigned int>(l.of[static_cast<size_t>(edge)]); };
            const auto end = [&](int a) { return ((node[a] + 1) / 2 - c[a]) << a; };
            const int b = (axis + 1) % 3, d = (axis + 2) % 3;
            if (node[b] % 2 != 0 && node[d] % 2 != 0) return vertex(edgeOf(axis, end(b) | end(d)));
            // What crosses a face once crosses two of its sides, and both are of one loop.
            const int over = node[b] % 2 == 0 ? b : d, other = node[b] % 2 == 0 ? d : b;
            for (const int side : {0, 1})
                for (const int edge : {edgeOf(axis, side << over | end(other)), edgeOf(over, side << axis | end(other))})
                    if (const unsigned int v = vertex(edge); v != kNone) return v;
            return kNone;
        }
        [[nodiscard]] unsigned int vertex(const Int3& c, int edge) const {
            const Brick& of = looked[static_cast<size_t>(slot[static_cast<size_t>(brickOf(c))])];
            return of.first[inBrick(c)] + static_cast<unsigned int>(loops()[of.kind[inBrick(c)]].of[static_cast<size_t>(edge)]);
        }
    };

    class Mesher {

    public:
        Mesher(const Distances& distance, const Box3& box, float cell, const MeshOptions& options, std::size_t batch)
            : f_(distance), options_(options), cell_(cell), batch_(std::max<std::size_t>(batch, kNodes)) {
            if (!(cell > 0.f) || !std::isfinite(cell)) throw std::invalid_argument("sdf::mesh: the cell size must be above 0");
            const Vector3 size = box.max() - box.min();
            double bricks = 1.;
            Int3 own{};
            for (int a = 0; a < 3; ++a) {
                const float s = size[static_cast<size_t>(a)];
                if (!(s > 0.f) || !std::isfinite(s)) throw std::invalid_argument("sdf::mesh: the box is empty");
                const double nodes = std::max(std::ceil(static_cast<double>(s) / cell - 1e-3) + 1., 2.);
                bricks *= std::ceil((nodes + 2.) / kSide);
                if (bricks > kMostBricks) throw std::length_error("sdf::mesh: the cells are far too small for this box");
                own[a] = static_cast<int>(nodes);
            }
            grids_.resize(1);
            Grid& g = grids_[0];
            g.low = box.min(), g.cell = cell, g.own = own, g.nodes = {own.x + 2, own.y + 2, own.z + 2};
            g.bricks = {(g.nodes.x + kSide - 1) / kSide, (g.nodes.y + kSide - 1) / kSide, (g.nodes.z + kSide - 1) / kSide};
            if (!options.finer.empty()) refine();
        }

        Surface run() {
            for (Grid& g : grids_) find(g);
            Surface s;
            place(s);
            connect();
            if (options_.crumbs > 0.f) sweep(s);
            pull(s);
            finish(s);
            return s;
        }

    private:
        static constexpr double kMostBricks = 1 << 24;
        static constexpr const char* kFarTooSmall = "sdf::mesh: the cells of a finer box are far too small for this one";

        const Distances& f_;
        const MeshOptions options_;
        const float cell_;
        const std::size_t batch_;
        std::vector<Grid> grids_;// from the coarsest to the finest

        std::vector<unsigned char> onEdge_;// a bit for each axis along which a vertex must stay where it is
        std::vector<float> size_;          // how large the cells are where each vertex is
        std::vector<std::array<unsigned int, 4>> quads_;
        std::vector<std::array<unsigned int, 3>> triangles_;// where grids meet

        template<class Fn>
        static void parallel(std::size_t n, Fn&& fn) { ThreadPool::shared().parallelFor(0, static_cast<int>(n), fn); }

        // Makes the finer grids. Between one and what it is in, there is a cell of each that is between them, so that no two
        // meet that are not one step apart.
        void refine() {
            std::vector<std::vector<Block>> blocks;// that each grid but the first is in place of, in cells of the one before
            const auto add = [](std::vector<Block>& to, const Block& b) {
                if (std::any_of(to.begin(), to.end(), [&](const Block& o) { return o.has(b); })) return;
                std::erase_if(to, [&](const Block& o) { return b.has(o); });
                to.push_back(b);
            };
            const Grid base = grids_[0];
            const auto cellsOf = [&](size_t grid, int axis) { return ((base.own[axis] - 1) << grid) + 2; };// with the flat ones
            for (const Finer& f : options_.finer) {
                if (!(f.cell > 0.f) || !std::isfinite(f.cell)) throw std::invalid_argument("sdf::mesh: the cell size of a finer box must be above 0");
                if (f.box.isEmpty()) throw std::invalid_argument("sdf::mesh: a finer box is empty");
                const float steps = std::ceil(std::log2(cell_ / f.cell) - 1e-3f);
                if (steps < 1.f) continue;
                if (std::ldexp(static_cast<double>(std::max({base.own.x, base.own.y, base.own.z})), static_cast<int>(std::min(steps, 99.f))) > double(1 << 30)) throw std::length_error(kFarTooSmall);
                const auto deep = static_cast<size_t>(steps);
                const double cell = std::ldexp(static_cast<double>(cell_), 1 - static_cast<int>(deep));
                Block b{};
                bool there = true;
                for (int a = 0; a < 3; ++a) {
                    const auto axis = static_cast<size_t>(a);
                    const double last = cellsOf(deep - 1, a) - 2, from = (static_cast<double>(f.box.min()[axis]) - base.low[axis]) / cell, to = (static_cast<double>(f.box.max()[axis]) - base.low[axis]) / cell;
                    there = there && to > 0. && from < last;
                    b.low[a] = from <= 0. ? 0 : static_cast<int>(std::min(std::floor(from), last)) + 1;
                    b.high[a] = to >= last ? static_cast<int>(last) + 1 : static_cast<int>(std::max(std::ceil(to), 0.));
                }
                if (!there) continue;
                if (blocks.size() < deep) blocks.resize(deep);
                add(blocks[deep - 1], b);
                for (size_t k = deep - 1; k > 0; --k) {
                    for (int a = 0; a < 3; ++a) b.low[a] = std::max(b.low[a] - 1, 0), b.high[a] = std::min(b.high[a] + 1, cellsOf(k, a) - 1);
                    b = {Grid::whole(b.low), Grid::whole(b.high)};
                    add(blocks[k - 1], b);
                }
            }
            grids_.resize(1 + blocks.size());
            for (size_t k = 1; k < grids_.size(); ++k) {
                Grid& g = grids_[k];
                g.before = &grids_[k - 1];
                g.here = grids_[k - 1].gone = blocks[k - 1];
                g.low = base.low, g.cell = std::ldexp(cell_, -static_cast<int>(k));
                for (int a = 0; a < 3; ++a) g.nodes[a] = cellsOf(k, a) + 1, g.own[a] = g.nodes[a] - 2;
                Block all = g.nodesOf(g.here[0]);
                for (const Block& b : g.here) {
                    const Block n = g.nodesOf(b);
                    for (int a = 0; a < 3; ++a) all.low[a] = std::min(all.low[a], n.low[a]), all.high[a] = std::max(all.high[a], n.high[a]);
                }
                double bricks = 1.;
                for (int a = 0; a < 3; ++a) g.first[a] = all.low[a] / kSide, g.bricks[a] = all.high[a] / kSide - g.first[a] + 1, bricks *= g.bricks[a];
                if (bricks > kMostBricks) throw std::length_error(kFarTooSmall);
            }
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

        // The bricks that a grid has anything to say about, in the order of their numbers.
        static std::vector<int> open(Grid& g) {
            const std::size_t count = static_cast<std::size_t>(g.bricks.x) * static_cast<std::size_t>(g.bricks.y) * static_cast<std::size_t>(g.bricks.z);
            g.open.assign(count, g.before ? 0 : 1);
            for (const Block& b : g.here) {
                const Block n = g.nodesOf(b);
                for (int z = n.low.z / kSide; z <= n.high.z / kSide; ++z)
                    for (int y = n.low.y / kSide; y <= n.high.y / kSide; ++y)
                        for (int x = n.low.x / kSide; x <= n.high.x / kSide; ++x) g.open[static_cast<size_t>(g.brickAt({x, y, z}))] = 1;
            }
            std::vector<int> all;
            all.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                if (!g.open[i]) continue;
                if (!g.gone.empty()) {// nothing where the next one is all round
                    Block round{};
                    const Int3 k = g.brick(static_cast<int>(i));
                    for (int a = 0; a < 3; ++a) round.low[a] = std::max(k[a] * kSide - 1, 0), round.high[a] = std::min(k[a] * kSide + kSide - 1, g.nodes[a] - 2);
                    if (std::any_of(g.gone.begin(), g.gone.end(), [&](const Block& b) { return b.has(round); })) {
                        g.open[i] = 0;
                        continue;
                    }
                }
                all.push_back(static_cast<int>(i));
            }
            return all;
        }

        // Looks into every brick the surface passes through.
        void find(Grid& g) {
            const std::vector<int> bricks = open(g);
            const auto ends = [&](int i, Vector3& a, Vector3& b) {
                const Int3 k = g.brick(i);
                a = g.at({k.x * kSide, k.y * kSide, k.z * kSide}), b = g.at({k.x * kSide + kSide, k.y * kSide + kSide, k.z * kSide + kSide});
            };
            const auto centre = [&](int i) {
                Vector3 a, b;
                ends(i, a, b);
                return (a + b) * 0.5f;
            };
            std::vector<float> d;
            ask(bricks.size(), d, [&](std::size_t i) { return centre(bricks[i]); });
            g.middle.assign(g.open.size(), cell_), g.slot.assign(g.open.size(), -1);
            for (std::size_t i = 0; i < bricks.size(); ++i) g.middle[static_cast<size_t>(bricks[i])] = d[i];

            std::vector<unsigned char> wanted(g.open.size(), 0);
            parallel(bricks.size(), [&](int i) {
                const auto n = static_cast<size_t>(bricks[static_cast<size_t>(i)]);
                const Int3 k = g.brick(static_cast<int>(n));
                Vector3 a, b;
                ends(static_cast<int>(n), a, b);
                const Vector3 here = (a + b) * 0.5f;
                // The distances may change faster than the point moves: as much as they do from here to the next bricks.
                float slope = 1.f;
                for (int axis = 0; axis < 3; ++axis) {
                    for (const int step : {-1, 1}) {
                        Int3 o = k;
                        o[axis] += step;
                        if (!g.isOpen(o)) continue;
                        const int m = g.brickAt(o);
                        const float apart = (centre(m) - here).length();
                        if (apart > 0.f) slope = std::max(slope, std::abs(g.middle[static_cast<size_t>(m)] - g.middle[n]) / apart);
                    }
                }
                wanted[n] = !(std::abs(g.middle[n]) > std::min(slope, 8.f) * 0.5f * (b - a).length());
                // The surface is somewhere between two that are not on the same side of it.
                for (int c = 0; c < 27 && !wanted[n]; ++c) {
                    const Int3 o{k.x + c % 3 - 1, k.y + c / 3 % 3 - 1, k.z + c / 9 - 1};
                    if (g.isOpen(o)) wanted[n] = (g.middle[static_cast<size_t>(g.brickAt(o))] < 0.f) != (g.middle[n] < 0.f);
                }
            });
            if (g.before) heed(g, wanted);
            std::vector<int> next;
            for (std::size_t i = 0; i < wanted.size(); ++i)
                if (wanted[i]) next.push_back(static_cast<int>(i));

            while (!next.empty()) {
                const std::size_t from = g.looked.size();
                look(g, next);
                // Where the surface leaves a brick for one that has not been looked into, that one is next.
                std::vector<std::vector<int>> found(next.size());
                parallel(next.size(), [&](int i) {
                    const Int3 k = g.brick(g.which[from + static_cast<size_t>(i)]);
                    for (int z = -1; z < kSide; ++z) {
                        for (int y = -1; y < kSide; ++y) {
                            const bool rim = z == -1 || z == kSide - 1 || y == -1 || y == kSide - 1;
                            for (int x = -1; x < kSide; x += rim ? 1 : kSide) {
                                const Int3 cell{k.x * kSide + x, k.y * kSide + y, k.z * kSide + z};
                                if (!g.has(cell)) continue;
                                const int mask = g.inside(cell);
                                if (mask == 0 || mask == 255) continue;
                                for (int c = 0; c < 8; ++c) {
                                    const int b = g.brickOf(corner(cell, c));
                                    if (g.slot[static_cast<size_t>(b)] < 0) found[static_cast<size_t>(i)].push_back(b);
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
            g.order.resize(g.looked.size());
            std::iota(g.order.begin(), g.order.end(), 0);
            std::sort(g.order.begin(), g.order.end(), [&](int a, int b) { return g.which[static_cast<size_t>(a)] < g.which[static_cast<size_t>(b)]; });
        }

        // Where the grid before has the surface on what is between the two, or has a node on another side of it than the brick
        // here is, that brick is wanted too.
        static void heed(const Grid& g, std::vector<unsigned char>& wanted) {
            const Grid& o = *g.before;
            for (const Block& b : g.here) {
                const Block own = g.nodesOf(b);
                for (int axis = 0; axis < 3; ++axis) {
                    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    for (const int plane : {b.low[axis], b.high[axis] + 1}) {
                        if (plane == 0 || plane == o.nodes[axis] - 1) continue;// there is nothing beyond
                        std::vector<std::vector<int>> found(static_cast<size_t>(b.high[u] - b.low[u] + 2));
                        parallel(found.size(), [&](int i) {
                            Int3 n{};
                            n[axis] = plane, n[u] = b.low[u] + i;
                            for (n[v] = b.low[v]; n[v] <= b.high[v] + 1; ++n[v]) {
                                const bool in = o.value(n) < 0.f;
                                for (int k = 0; k < 9; ++k) {
                                    Int3 m{};
                                    m[axis] = 2 * plane - 1;
                                    m[u] = std::clamp(2 * n[u] - 2 + k % 3, own.low[u], own.high[u]), m[v] = std::clamp(2 * n[v] - 2 + k / 3, own.low[v], own.high[v]);
                                    const int at = g.brickOf(m);
                                    auto& to = found[static_cast<size_t>(i)];
                                    if (g.open[static_cast<size_t>(at)] && (g.middle[static_cast<size_t>(at)] < 0.f) != in && (to.empty() || to.back() != at)) to.push_back(at);
                                }
                            }
                        });
                        for (const auto& each : found)
                            for (const int at : each) wanted[static_cast<size_t>(at)] = 1;
                    }
                }
            }
        }

        void look(Grid& g, const std::vector<int>& bricks) {
            std::vector<float> d;
            ask(bricks.size() * kNodes, d, [&](std::size_t i) {
                const Int3 k = g.brick(bricks[i / kNodes]);
                const int n = static_cast<int>(i % kNodes);
                return g.at({k.x * kSide + n % kSide, k.y * kSide + n / kSide % kSide, k.z * kSide + n / kSide / kSide});
            });
            const std::size_t from = g.looked.size();
            g.looked.resize(from + bricks.size());
            g.which.insert(g.which.end(), bricks.begin(), bricks.end());
            parallel(bricks.size(), [&](int i) {
                const auto n = static_cast<size_t>(i);
                Brick& to = g.looked[from + n];
                std::copy_n(d.begin() + static_cast<std::ptrdiff_t>(n * kNodes), kNodes, to.value.begin());
                g.slot[static_cast<size_t>(bricks[n])] = static_cast<int>(from + n);
                if (!g.before) return;
                const Int3 k = g.brick(bricks[n]);
                Block own{};
                for (int a = 0; a < 3; ++a) own.low[a] = k[a] * kSide, own.high[a] = std::min(k[a] * kSide + kSide, g.nodes[a]) - 1;
                if (const Block round = Grid::round(own); std::any_of(g.here.begin(), g.here.end(), [&](const Block& b) { return b.has(round); })) return;
                eachNode(g, static_cast<int>(from + n), [&](const Int3& node) {
                    if (g.meets(node)) to.value[Grid::inBrick(node)] = g.given(node);
                });
            });
        }

        template<class Fn>
        static void eachNode(const Grid& g, int slot, const Fn& fn) {
            const Int3 k = g.brick(g.which[static_cast<size_t>(slot)]);
            for (int z = k.z * kSide; z < std::min((k.z + 1) * kSide, g.nodes.z); ++z)
                for (int y = k.y * kSide; y < std::min((k.y + 1) * kSide, g.nodes.y); ++y)
                    for (int x = k.x * kSide; x < std::min((k.x + 1) * kSide, g.nodes.x); ++x) fn(Int3{x, y, z});
        }

        // A vertex to every loop.
        void place(Surface& s) {
            const auto& all = loops();
            unsigned int count = 0;
            for (Grid& g : grids_) {
                std::vector<unsigned int> has(g.looked.size(), 0);
                parallel(g.looked.size(), [&](int i) {
                    auto& b = g.looked[static_cast<size_t>(i)];
                    b.first.fill(kNone), b.kind.fill(0);
                    unsigned int n = 0;
                    eachNode(g, i, [&](const Int3& cell) {
                        if (!g.has(cell)) return;
                        int kind = g.inside(cell);
                        if (kind == 0 || kind == 255) return;
                        if (const int face = all[static_cast<size_t>(kind)].twice; face >= 0) {
                            Int3 over = cell;
                            over[face / 2] += face % 2 == 0 ? -1 : 1;
                            if (g.has(over) && all[static_cast<size_t>(g.inside(over))].twice == (face ^ 1)) kind += 256;
                        }
                        b.first[Grid::inBrick(cell)] = n, b.kind[Grid::inBrick(cell)] = static_cast<unsigned short>(kind);
                        n += static_cast<unsigned int>(all[static_cast<size_t>(kind)].count);
                    });
                    has[static_cast<size_t>(i)] = n;
                });
                std::vector<unsigned int> start(g.looked.size());
                for (const int i : g.order) start[static_cast<size_t>(i)] = count, count += has[static_cast<size_t>(i)];
                s.positions.resize(count), onEdge_.resize(count, 0), size_.resize(count, g.cell);

                parallel(g.looked.size(), [&](int i) {
                    auto& b = g.looked[static_cast<size_t>(i)];
                    eachNode(g, i, [&](const Int3& cell) {
                        unsigned int& first = b.first[Grid::inBrick(cell)];
                        if (first == kNone) return;
                        first += start[static_cast<size_t>(i)];
                        const Loops& l = all[b.kind[Grid::inBrick(cell)]];
                        std::array<float, 8> d{};
                        std::array<Vector3, 8> p;
                        for (int c = 0; c < 8; ++c) d[static_cast<size_t>(c)] = g.value(corner(cell, c)), p[static_cast<size_t>(c)] = g.at(corner(cell, c));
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
                        for (int axis = 0; axis < 3; ++axis) flat |= static_cast<unsigned char>((cell[axis] == 0 || cell[axis] == g.nodes[axis] - 2) << axis);
                        for (int k = 0; k < l.count; ++k) {
                            Vector3 middle = sum[static_cast<size_t>(k)] * (1.f / n[static_cast<size_t>(k)]);
                            for (int axis = 0; axis < 3; ++axis)
                                if ((flat >> axis) & 1) middle[static_cast<size_t>(axis)] = g.along(axis, cell[axis]);// to the last bit
                            s.positions[first + static_cast<unsigned int>(k)] = middle;
                            onEdge_[first + static_cast<unsigned int>(k)] = flat;
                        }
                    });
                });
            }
        }

        // The quadrilateral round every edge that is crossed.
        void connect() {
            struct Round {
                std::vector<std::array<unsigned int, 4>> quads;
                std::vector<std::array<unsigned int, 3>> triangles;
            };
            for (const Grid& g : grids_) {
                std::vector<Round> each(g.looked.size());
                parallel(g.looked.size(), [&](int i) {
                    eachNode(g, g.order[static_cast<size_t>(i)], [&](const Int3& node) {
                        const bool in = g.value(node) < 0.f;
                        for (int axis = 0; axis < 3; ++axis) {
                            const int b = (axis + 1) % 3, c = (axis + 2) % 3;
                            if (node[axis] + 1 >= std::min(g.nodes[axis], (g.first[axis] + g.bricks[axis]) * kSide) || node[b] < 1 || node[c] < 1 || node[b] > g.nodes[b] - 2 || node[c] > g.nodes[c] - 2) continue;
                            if (in == (g.value(corner(node, 1 << axis)) < 0.f)) continue;
                            // Round the axis, against the clock.
                            std::array<int, 4> back{};
                            std::array<Int3, 4> cell{};
                            std::array<bool, 4> own{};
                            bool finer = false;
                            for (size_t k = 0; k < 4; ++k) {
                                back[k] = (k == 1 || k == 2 ? 1 << b : 0) | (k >= 2 ? 1 << c : 0);
                                cell[k] = {node.x - (back[k] & 1), node.y - ((back[k] >> 1) & 1), node.z - (back[k] >> 2)};
                                own[k] = !g.before || within(g.here, Grid::whole(cell[k]));
                                finer = finer || within(g.gone, cell[k]);
                            }
                            // It is dealt with where the finest of the cells round it are.
                            if (finer || std::find(own.begin(), own.end(), true) == own.end()) continue;
                            std::array<unsigned int, 4> q{};
                            for (size_t k = 0; k < 4; ++k) q[in ? k : 3 - k] = own[k] ? g.vertex(cell[k], edgeOf(axis, back[k])) : g.beyond(node, axis, Grid::whole(cell[k]));
                            // Over the face of a larger cell that one is there twice.
                            const auto twice = [&] {
                                for (size_t k = 0; k < 4; ++k)
                                    if (q[k] == q[(k + 1) % 4]) return k;
                                return std::size_t{4};
                            }();
                            auto& to = each[static_cast<size_t>(i)];
                            if (twice < 4) to.triangles.push_back({q[(twice + 1) % 4], q[(twice + 2) % 4], q[(twice + 3) % 4]});
                            else to.quads.push_back(q);
                        }
                    });
                });
                std::size_t n = quads_.size();
                for (const auto& e : each) n += e.quads.size();
                quads_.reserve(n);
                for (const auto& e : each) quads_.insert(quads_.end(), e.quads.begin(), e.quads.end()), triangles_.insert(triangles_.end(), e.triangles.begin(), e.triangles.end());
            }
            grids_ = {};
        }

        // Leaves the small pieces out.
        void sweep(Surface& s) {
            std::vector<unsigned int> parent(s.positions.size());
            std::iota(parent.begin(), parent.end(), 0u);
            const auto root = [&](unsigned int v) {
                while (parent[v] != v) v = parent[v] = parent[parent[v]];
                return v;
            };
            const auto link = [&](const auto& faces) {
                for (const auto& f : faces)
                    for (size_t k = 1; k < f.size(); ++k) parent[root(f[k])] = root(f[0]);
            };
            link(quads_), link(triangles_);
            std::vector<unsigned int> size(parent.size(), 0);
            unsigned int largest = 0;
            for (unsigned int v = 0; v < parent.size(); ++v) largest = std::max(largest, ++size[root(v)]);
            const float least = options_.crumbs * static_cast<float>(largest);
            std::vector<unsigned int> now(parent.size(), kNone);
            unsigned int n = 0;
            for (unsigned int v = 0; v < parent.size(); ++v) {
                if (static_cast<float>(size[root(v)]) < least) continue;
                s.positions[n] = s.positions[v], onEdge_[n] = onEdge_[v], size_[n] = size_[v];
                now[v] = n++;
            }
            s.positions.resize(n), onEdge_.resize(n), size_.resize(n);
            const auto keep = [&](auto& faces) {
                std::erase_if(faces, [&](const auto& f) { return now[f[0]] == kNone; });
                for (auto& f : faces)
                    for (auto& v : f) v = now[v];
            };
            keep(quads_), keep(triangles_);
        }

        // The slope at each of `p`, from places `step` cells away: the four corners of a tetrahedron, or both ways along
        // each axis. The four are off by as much as the solid is curved over a step, which would show in a normal.
        template<std::size_t N>
        void slopes(const std::vector<Vector3>& p, float step, const std::array<Vector3, N>& ways, std::vector<Vector3>& to) const {
            std::vector<float> d;
            ask(p.size() * N, d, [&](std::size_t i) { return p[i / N] + ways[i % N] * (step * size_[i / N]); });
            to.resize(p.size());
            parallel(p.size(), [&](int i) {
                Vector3 g;
                for (size_t k = 0; k < N; ++k) g += ways[k] * d[N * static_cast<size_t>(i) + k];
                to[static_cast<size_t>(i)] = g * (3.f / (static_cast<float>(N) * (step * size_[static_cast<size_t>(i)])));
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
                slopes(p, 0.25f, corners, g);
                parallel(p.size(), [&](int i) {
                    const auto n = static_cast<size_t>(i);
                    Vector3 w = g[n];
                    if (onEdge_[n] & 1) w.x = 0.f;
                    if (onEdge_[n] & 2) w.y = 0.f;
                    if (onEdge_[n] & 4) w.z = 0.f;
                    const float steep = w.dot(w);
                    if (!(steep > 1e-6f)) return;
                    Vector3 step = w * (-d[n] / steep);
                    if (const float far = step.length(); far > 0.5f * size_[n]) step *= 0.5f * size_[n] / far;
                    Vector3 off = p[n] + step - start[n];
                    if (const float far = off.length(); far > size_[n]) off *= size_[n] / far;
                    p[n] = start[n] + off;
                });
            }
        }

        // Normals, and each quadrilateral as two triangles.
        void finish(Surface& s) const {
            if (s.positions.empty()) return;
            static const std::array<Vector3, 6> axes{Vector3(1.f, 0.f, 0.f), Vector3(-1.f, 0.f, 0.f), Vector3(0.f, 1.f, 0.f), Vector3(0.f, -1.f, 0.f), Vector3(0.f, 0.f, 1.f), Vector3(0.f, 0.f, -1.f)};
            slopes(s.positions, std::max(options_.normals, 1e-2f), axes, s.normals);
            s.index.resize(quads_.size() * 6);
            parallel(quads_.size(), [&](int i) {
                const auto& q = quads_[static_cast<size_t>(i)];
                const Vector3 one = s.positions[q[2]] - s.positions[q[0]], other = s.positions[q[3]] - s.positions[q[1]];
                // Over the shorter way, or a ridge that runs askew to the grid is a saw.
                const std::array<unsigned int, 6> t = one.dot(one) <= other.dot(other) ? std::array<unsigned int, 6>{q[0], q[1], q[2], q[0], q[2], q[3]}
                                                                                       : std::array<unsigned int, 6>{q[0], q[1], q[3], q[1], q[2], q[3]};
                std::copy(t.begin(), t.end(), s.index.begin() + 6 * static_cast<std::ptrdiff_t>(i));
            });
            for (const auto& t : triangles_) s.index.insert(s.index.end(), t.begin(), t.end());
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

    // The six that are `step(point)` away from each point, there and back along x, y and z.
    template<class Step, class Done>
    void aside(const Distances& distance, const std::vector<Vector3>& points, const Step& step, std::size_t batch, const Done& done) {
        const auto place = [&](std::size_t i, std::size_t k) {
            Vector3 p = points[i];
            p[k / 2] += k % 2 == 0 ? step(i) : -step(i);
            return p;
        };
        about<6>(distance, points.size(), batch, place, done);
    }

    template<class Step>
    std::vector<Vector3> uphill(const Distances& distance, const std::vector<Vector3>& points, const Step& step, std::size_t batch) {
        std::vector<Vector3> out(points.size());
        aside(distance, points, step, batch, [&](std::size_t i, const float* d) {
            const Vector3 g(d[0] - d[1], d[2] - d[3], d[4] - d[5]);
            const float l = g.length();
            out[i] = l > 0.f && std::isfinite(l) ? g * (1.f / l) : Vector3();
        });
        return out;
    }

}// namespace

std::vector<Vector3> sdf::normals(const Distances& distance, const std::vector<Vector3>& points, float step, std::size_t batch) {
    if (!(step > 0.f)) throw std::invalid_argument("sdf::normals: the step must be above 0");
    return uphill(distance, points, [step](std::size_t) { return step; }, batch);
}

std::vector<Vector3> sdf::normals(const Distances& distance, const std::vector<Vector3>& points, std::span<const float> steps, std::size_t batch) {
    if (steps.size() != points.size()) throw std::invalid_argument("sdf::normals: " + std::to_string(steps.size()) + " steps for " + std::to_string(points.size()) + " points");
    if (!std::all_of(steps.begin(), steps.end(), [](float s) { return s > 0.f; })) throw std::invalid_argument("sdf::normals: every step must be above 0");
    return uphill(distance, points, [steps](std::size_t i) { return steps[i]; }, batch);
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
    aside(distance, points, [size](std::size_t) { return size; }, batch, [&](std::size_t i, const float* d) {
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
