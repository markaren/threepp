#include "threepp/extras/geometry/SkinWeights.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/utils/BVH.hpp"

#include "Laplacian.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

using namespace threepp;
using namespace threepp::surfaces;

namespace {

    // A body is made this large to work on, whatever it was. What a ray passes over near where it starts, 1e-4, is then a
    // millionth of it.
    constexpr double kSize = 100.;
    // How far under the skin a vertex looks from, and how wide a gap may be that it looks across, as between two parts that
    // touch.
    constexpr float kUnder = 0.01f;
    constexpr float kGap = 0.05f;
    // The way over which one bone goes over into the next, for a limb of radius 1.
    constexpr double kSoft = 0.7;
    // Of a piece that sees less than this of any bone, such as a coat, all goes by plain distance.
    constexpr double kSeen = 0.1;
    // Cloth is between two parts of the body if one is less than so many times as far as the other, and those are two if more
    // than this of their weights differs.
    constexpr float kBetween = 5.f;
    constexpr float kApart = 0.2f;
    constexpr std::size_t kAtOnce = 8;// bones that are solved for together

    template<class Fn>
    void each(std::size_t count, const Fn& fn) {
        constexpr std::size_t kBlock = 512;
        ThreadPool::shared().parallelFor(0, static_cast<int>((count + kBlock - 1) / kBlock), [&](int b) {
            const std::size_t from = static_cast<std::size_t>(b) * kBlock, to = std::min(from + kBlock, count);
            for (std::size_t i = from; i < to; ++i) fn(i);
        });
    }

    Vector3 toVector(const Point3& p) { return {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)}; }

    struct Shape {
        std::vector<Point3> at;
        std::vector<Tri> triangles;

        Shape(const BufferGeometry& geometry, const std::string& who) {
            const FloatAttributeView position(geometry.getAttribute("position"));
            if (!position || position.itemSize() != 3 || position.count() == 0) throw std::invalid_argument(who + ": the geometry has no positions");
            at.resize(static_cast<std::size_t>(position.count()));
            for (std::size_t i = 0; i < at.size(); ++i) {
                at[i] = {position[3 * i], position[3 * i + 1], position[3 * i + 2]};
                if (!std::isfinite(at[i].x + at[i].y + at[i].z)) throw std::invalid_argument(who + ": vertex " + std::to_string(i) + " is nowhere");
            }
            std::vector<unsigned int> index;
            if (geometry.hasIndex()) index = geometry.getIndex()->array();
            else {
                index.resize(at.size());
                std::iota(index.begin(), index.end(), 0u);
            }
            triangles.resize(index.size() / 3);
            for (std::size_t i = 0; i < 3 * triangles.size(); ++i) {
                if (index[i] >= at.size()) throw std::invalid_argument(who + ": the index has vertices that the geometry doesn't");
                triangles[i / 3][i % 3] = static_cast<int>(index[i]);
            }
        }
    };

    // Makes a figure as large as is good to work with.
    struct Fit {
        Point3 low;
        double times = 1.;

        explicit Fit(const std::vector<Point3>& at) {
            const auto [least, most] = bounds(at);
            low = least;
            if (const double size = length(most - least); size > 0.) times = kSize / size;
        }
        [[nodiscard]] Point3 of(const Point3& p) const { return (p - low) * times; }
        [[nodiscard]] Point3 of(const Vector3& p) const { return of(Point3{p.x, p.y, p.z}); }
    };

    // The surface of a shape. Vertices at the same place are one here.
    struct Surface {
        std::vector<int> place;// of each vertex of the shape
        std::vector<Point3> at, out;
        std::vector<Tri> triangles;
        std::vector<double> area;// what of the surface is nearest to it
        std::vector<int> piece;  // things that don't hang together have different ones
        int pieces = 0;

        Surface(const Shape& shape, const Fit& fit) {
            const auto same = welded(shape.at);
            place.resize(same.size());
            for (std::size_t i = 0; i < same.size(); ++i) {
                if (same[i] == static_cast<int>(i)) {
                    place[i] = static_cast<int>(at.size());
                    at.push_back(fit.of(shape.at[i]));
                } else {
                    place[i] = place[static_cast<std::size_t>(same[i])];
                }
            }
            for (const auto& t : shape.triangles) {
                const Tri n{place[static_cast<std::size_t>(t[0])], place[static_cast<std::size_t>(t[1])], place[static_cast<std::size_t>(t[2])]};
                if (n[0] != n[1] && n[1] != n[2] && n[2] != n[0]) triangles.push_back(n);
            }
            number();
            face();
        }

        [[nodiscard]] Point3 across(const Tri& t) const {
            const Point3& a = at[static_cast<std::size_t>(t[0])];
            return cross(at[static_cast<std::size_t>(t[1])] - a, at[static_cast<std::size_t>(t[2])] - a);
        }

    private:
        void number() {
            std::vector<int> to(at.size());
            std::iota(to.begin(), to.end(), 0);
            const auto root = [&](int i) {
                while (to[static_cast<std::size_t>(i)] != i) i = to[static_cast<std::size_t>(i)] = to[static_cast<std::size_t>(to[static_cast<std::size_t>(i)])];
                return i;
            };
            for (const auto& t : triangles)
                for (int k = 1; k < 3; ++k) {
                    const int a = root(t[0]), b = root(t[static_cast<std::size_t>(k)]);
                    to[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
                }
            piece.resize(at.size());
            for (std::size_t i = 0; i < at.size(); ++i) {
                const int r = root(static_cast<int>(i));
                piece[i] = r == static_cast<int>(i) ? pieces++ : piece[static_cast<std::size_t>(r)];
            }
        }

        // Finds the way out of the body. A piece that is inside out is turned over.
        void face() {
            struct Solid {
                Point3 middle;
                double vertices = 0, volume = 0, area = 0;
            };
            std::vector<Solid> solid(static_cast<std::size_t>(pieces));
            for (std::size_t i = 0; i < at.size(); ++i) {
                Solid& s = solid[static_cast<std::size_t>(piece[i])];
                s.middle = s.middle + at[i];
                s.vertices += 1.;
            }
            for (auto& s : solid) s.middle = s.middle * (1. / s.vertices);
            for (const auto& t : triangles) {
                Solid& s = solid[static_cast<std::size_t>(piece[static_cast<std::size_t>(t[0])])];
                const Point3 n = across(t);
                s.volume += dot(at[static_cast<std::size_t>(t[0])] - s.middle, n) / 6.;
                s.area += length(n) / 2.;
            }
            area.assign(at.size(), 1e-9);
            out.assign(at.size(), {});
            for (auto& t : triangles) {
                // A sheet that is nearly flat holds nothing either way.
                if (const Solid& s = solid[static_cast<std::size_t>(piece[static_cast<std::size_t>(t[0])])]; s.volume < -1e-3 * std::pow(s.area, 1.5)) std::swap(t[1], t[2]);
                const Point3 n = across(t);
                for (const int v : t) {
                    out[static_cast<std::size_t>(v)] = out[static_cast<std::size_t>(v)] + n;
                    area[static_cast<std::size_t>(v)] += length(n) / 6.;
                }
            }
            for (auto& n : out)
                if (const double l = length(n); l > 0.) n = n * (1. / l);
        }
    };

    // What is inside a surface and what is not.
    class Inside {

    public:
        explicit Inside(const Surface& s): s_(s) {
            std::vector<float> positions;
            positions.reserve(3 * s.at.size());
            for (const auto& p : s.at)
                for (const double v : {p.x, p.y, p.z}) positions.push_back(static_cast<float>(v));
            std::vector<unsigned int> index;
            index.reserve(3 * s.triangles.size());
            for (const auto& t : s.triangles)
                for (const int v : t) index.push_back(static_cast<unsigned int>(v));
            tree_.build(positions, index);
        }

        // Whether a vertex sees a place without looking through the air. Where it comes through another piece it is inside too.
        [[nodiscard]] bool sees(std::size_t vertex, const Vector3& place) const {
            const Vector3 from = toVector(s_.at[vertex]) - toVector(s_.out[vertex]) * kUnder;
            Vector3 way = place - from;
            const float far = way.length();
            if (!(far > kGap)) return true;
            way *= 1.f / far;
            return far - skinAlong(from, way, far) < kGap;
        }

        // How far it is to the outside from a place inside, and `most` if it is further than that.
        [[nodiscard]] float skinAlong(const Vector3& from, const Vector3& way, float most) const {
            int in = 1;
            float gone = 0.f, left = 0.f;
            for (;;) {
                const auto hit = tree_.raycast(Ray(from + way * gone, way), most - gone);
                if (in == 0 && (!hit || gone + hit->distance - left > kGap)) {
                    // Out of one piece, but it may have been in others all along.
                    if (s_.pieces > 1) in = around(from + way * (left + 0.5f * kGap));
                    if (in == 0) return left;
                }
                if (!hit) return most;
                gone += hit->distance;
                in = std::max(in + (leaving(*hit, way) ? -1 : 1), 0);
                if (in == 0) left = gone;
            }
        }

        // How far it is to the next surface, whichever way that faces.
        [[nodiscard]] float ahead(const Vector3& from, const Vector3& way) const {
            const auto hit = tree_.raycast(Ray(from, way));
            return hit ? hit->distance : std::numeric_limits<float>::infinity();
        }

        // Whether most of a line is in the body.
        [[nodiscard]] bool holds(const Vector3& a, const Vector3& b) const {
            constexpr int kPlaces = 15;
            int in = 0;
            for (int i = 0; i < kPlaces; ++i) in += around(a + (b - a) * ((static_cast<float>(i) + 0.5f) / static_cast<float>(kPlaces))) > 0;
            return 2 * in > kPlaces;
        }

    private:
        const Surface& s_;
        BVH tree_;

        [[nodiscard]] bool leaving(const BVH::RayHit& hit, const Vector3& way) const {
            return dot(s_.across(s_.triangles[static_cast<std::size_t>(hit.triangleIndex)]), {way.x, way.y, way.z}) > 0.;
        }

        // How many pieces a place is in, by what one comes through on the way out. A hole leads astray, so three ways vote.
        [[nodiscard]] int around(const Vector3& place) const {
            std::array<int, 3> in{};
            const std::array<Vector3, 3> ways{Vector3(0.98f, 0.17f, 0.10f), Vector3(-0.13f, 0.97f, 0.20f), Vector3(0.09f, -0.21f, 0.97f)};
            for (std::size_t w = 0; w < 3; ++w) {
                const Vector3 way = ways[w] * (1.f / ways[w].length());
                float gone = 0.f;
                while (const auto hit = tree_.raycast(Ray(place + way * gone, way))) {
                    in[w] += leaving(*hit, way) ? 1 : -1;
                    gone += hit->distance;
                }
            }
            std::sort(in.begin(), in.end());
            return std::max(in[1], 0);
        }
    };

    struct Line {
        int bone;
        Vector3 from, to;

        [[nodiscard]] Vector3 nearest(const Vector3& p) const {
            const Vector3 way = to - from;
            const float l = way.dot(way);
            return l > 0.f ? from + way * std::clamp((p - from).dot(way) / l, 0.f, 1.f) : from;
        }
    };

    // Where the last bone of a limb ends: as far as one can go in the body from its joint, and rather on the way that the bone
    // before it came than to the side. So a foot runs to the toes, and an arm down when the shoulder it hangs from is level.
    Vector3 endOf(const Vector3& joint, const Vector3& way, float usual, const Inside& inside) {
        constexpr auto kOpen = static_cast<float>(4. * kSize);
        Vector3 best = way;
        float far = usual, good = 0.f;
        const auto look = [&](const Vector3& d) {
            const float run = inside.skinAlong(joint, d, kOpen), worth = run * 0.5f * (1.f + d.dot(way));
            if (run < kOpen && worth > good) best = d, far = run, good = worth;// the others go out through a hole
        };
        look(way);
        // All round at first, and then closer and closer round the best.
        float least = -1.f;
        for (int round = 0; round < 5; ++round) {
            constexpr int kWays = 256;
            const Vector3 axis = best;
            Vector3 side, up;
            side.crossVectors(axis, std::abs(axis.y) < 0.9f ? Vector3(0.f, 1.f, 0.f) : Vector3(1.f, 0.f, 0.f)).normalize();
            up.crossVectors(axis, side);
            for (int i = 0; i < kWays; ++i) {
                const float along = 1.f - (static_cast<float>(i) + 0.5f) / static_cast<float>(kWays) * (1.f - least), out = std::sqrt(1.f - along * along), turn = 2.39996323f * static_cast<float>(i);
                look(axis * along + side * (out * std::cos(turn)) + up * (out * std::sin(turn)));
            }
            least = 1.f - 0.1f * (1.f - least);
        }
        return joint + best * far;
    }

    // The straight lines that bones run along, where the figure is as large as `fit` makes it.
    std::vector<Line> linesOf(const Skeleton& skeleton, const SkinOptions& options, const Fit& fit, const Inside& inside) {
        const std::size_t bones = skeleton.bones.size();
        std::vector<char> takes(bones, 1);
        for (const int b : options.leaveOut) {
            if (b < 0 || static_cast<std::size_t>(b) >= bones) throw std::invalid_argument("skinWeights: there is no bone " + std::to_string(b) + " to leave out");
            takes[static_cast<std::size_t>(b)] = 0;
        }
        for (const auto& [b, end] : options.ends)
            if (b < 0 || static_cast<std::size_t>(b) >= bones) throw std::invalid_argument("skinWeights: there is no bone " + std::to_string(b) + " to end anywhere");

        std::vector<Vector3> joint(bones);
        std::unordered_map<const Object3D*, int> number;
        for (std::size_t b = 0; b < bones; ++b) {
            if (!skeleton.bones[b] || b >= skeleton.boneInverses.size()) {
                takes[b] = 0;
                continue;
            }
            Matrix4 stands = skeleton.boneInverses[b];
            joint[b] = toVector(fit.of(Vector3().setFromMatrixPosition(stands.invert())));
            number[skeleton.bones[b].get()] = static_cast<int>(b);
        }
        std::vector<int> before(bones, -1);
        std::vector<std::vector<int>> after(bones);
        for (std::size_t b = 0; b < bones; ++b) {
            if (!takes[b]) continue;
            for (const Object3D* o = skeleton.bones[b]->parent; o && before[b] < 0; o = o->parent)
                if (const auto it = number.find(o); it != number.end() && takes[static_cast<std::size_t>(it->second)]) before[b] = it->second;
            if (before[b] >= 0) after[static_cast<std::size_t>(before[b])].push_back(static_cast<int>(b));
        }

        std::vector<Line> lines;
        std::vector<char> root;// lines of a bone that none comes before
        constexpr float kNone = 1e-3f;
        for (std::size_t b = 0; b < bones; ++b) {
            if (!takes[b]) continue;
            const Vector3& from = joint[b];
            const auto add = [&](const Vector3& to, bool first) {
                lines.push_back({static_cast<int>(b), from, to});
                root.push_back(first);
            };
            if (const auto end = options.ends.find(static_cast<int>(b)); end != options.ends.end()) {
                add(toVector(fit.of(end->second)), false);
            } else if (!after[b].empty()) {
                // One that starts where the next one does holds nothing, as a root in the hips.
                for (const int next : after[b])
                    if (from.distanceTo(joint[static_cast<std::size_t>(next)]) > kNone) add(joint[static_cast<std::size_t>(next)], before[b] < 0);
            } else {
                int last = before[b];
                while (last >= 0 && from.distanceTo(joint[static_cast<std::size_t>(last)]) <= kNone) last = before[static_cast<std::size_t>(last)];
                if (last < 0) {
                    add(from, false);
                    continue;
                }
                Vector3 way = from - joint[static_cast<std::size_t>(last)];
                const float l = way.length();
                way *= 1.f / l;
                add(inside.holds(from, from) ? endOf(from, way, l, inside) : from + way * l, false);
            }
        }
        // A root on the floor would hold the crotch: that is where it comes in.
        std::vector<char> in(lines.size());
        for (std::size_t i = 0; i < lines.size(); ++i) in[i] = inside.holds(lines[i].from, lines[i].to);
        if (std::find(in.begin(), in.end(), 1) != in.end()) {
            std::vector<Line> some;
            for (std::size_t i = 0; i < lines.size(); ++i)
                if (in[i] || !root[i]) some.push_back(lines[i]);
            lines = std::move(some);
        }
        if (lines.empty()) throw std::invalid_argument("skinWeights: there is no bone that could hold anything");
        return lines;
    }

    // The bones that hold a vertex: the nearest that may, or as many as are equally near.
    struct Hold {
        float far = -1.f;// to the nearest there is, which tells how thick the body is there; below zero: it sees none
        int count = 0;
        std::array<int, 4> bones{};

        [[nodiscard]] bool has(int bone) const { return std::find(bones.begin(), bones.begin() + count, bone) != bones.begin() + count; }
    };

    Hold holdOf(const Vector3& p, const std::vector<Line>& lines, const auto& may, const auto& sees) {
        struct Near {
            float far;
            Vector3 place;
            int bone;
        };
        std::vector<Near> near;
        near.reserve(lines.size());
        for (const Line& l : lines) {
            const Vector3 place = l.nearest(p);
            near.push_back({p.distanceTo(place), place, l.bone});
        }
        std::stable_sort(near.begin(), near.end(), [](const Near& a, const Near& b) { return a.far < b.far; });
        Hold h;
        float first = 0.f;
        for (const Near& n : near) {
            if (h.count > 0 && n.far > first * 1.001f) break;
            const bool holds = may(n.bone);
            if ((!holds && h.far >= 0.f) || h.has(n.bone) || !sees(n.place)) continue;
            if (h.far < 0.f) h.far = n.far;
            if (!holds) continue;
            if (h.count == 0) first = n.far;
            h.bones[static_cast<std::size_t>(h.count++)] = n.bone;
            if (h.count == static_cast<int>(h.bones.size())) break;
        }
        return h;
    }

    using Some = std::array<double, kAtOnce>;

    // Spreads over a surface what put(vertex, first bone, row) puts into a few bones at a time; take(vertex, first bone, row)
    // gets what comes of it.
    void spread(const Solver& solver, std::size_t vertices, std::size_t bones, const auto& put, const auto& take) {
        ThreadPool::shared().parallelFor(0, static_cast<int>((bones + kAtOnce - 1) / kAtOnce), [&](int n) {
            const std::size_t first = static_cast<std::size_t>(n) * kAtOnce;
            std::vector<Some> x(vertices, Some{});
            for (std::size_t v = 0; v < vertices; ++v) put(v, first, x[v]);
            solver.solve(x);
            for (std::size_t v = 0; v < vertices; ++v) take(v, first, x[v]);
        });
    }

    // How hard something pulls that is so far off: over about that far it evens out, and never over less than the triangles
    // round the vertex.
    double pullOf(double area, double far, double soft) { return area / (soft * soft * (far * far + area)); }

    struct Four {
        std::array<float, 4> bone{}, weight{};
    };

    // The four strongest of what is given, adding up to 1; nothing if there is none. What the fifth has is taken off them all:
    // so the fourth is down to nothing by where another one takes over from it, and nothing jumps.
    std::optional<Four> strongest(const auto& given) {
        std::array<std::pair<float, float>, 5> best{};// weight, bone
        for (const auto& [bone, weight] : given) {
            const auto w = static_cast<float>(weight);
            if (!(w > best[4].first)) continue;
            std::size_t k = 4;
            for (; k > 0 && w > best[k - 1].first; --k) best[k] = best[k - 1];
            best[k] = {w, static_cast<float>(bone)};
        }
        const float fifth = best[0].first > best[4].first ? best[4].first : 0.f;
        Four f;
        float sum = 0.f;
        for (std::size_t k = 0; k < 4; ++k) {
            f.weight[k] = best[k].first - fifth;
            f.bone[k] = f.weight[k] > 0.f ? best[k].second : 0.f;
            sum += f.weight[k];
        }
        if (!(sum > 0.f) || !std::isfinite(sum)) return std::nullopt;
        for (auto& w : f.weight) w /= sum;
        f.weight[0] = 1.f - (f.weight[3] + f.weight[2] + f.weight[1]);
        return f;
    }

    void give(BufferGeometry& geometry, const std::vector<Four>& of) {
        std::vector<float> index, weight;
        index.reserve(4 * of.size()), weight.reserve(4 * of.size());
        for (const auto& f : of) {
            index.insert(index.end(), f.bone.begin(), f.bone.end());
            weight.insert(weight.end(), f.weight.begin(), f.weight.end());
        }
        geometry.setAttribute("skinIndex", FloatBufferAttribute::create(std::move(index), 4));
        geometry.setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weight), 4));
    }

    std::vector<Four> given(const BufferGeometry& geometry, const std::string& who) {
        const FloatAttributeView position(geometry.getAttribute("position")), index(geometry.getAttribute("skinIndex")), weight(geometry.getAttribute("skinWeight"));
        if (!position || !index || !weight || index.itemSize() != 4 || weight.itemSize() != 4 || index.count() != position.count() || weight.count() != position.count())
            throw std::invalid_argument(who + ": the geometry has no skinIndex and skinWeight with four numbers for each vertex");
        std::vector<Four> all(static_cast<std::size_t>(position.count()));
        for (std::size_t i = 0; i < 4 * all.size(); ++i) all[i / 4].bone[i % 4] = index[i], all[i / 4].weight[i % 4] = weight[i];
        return all;
    }

}// namespace

SkinWeights threepp::skinWeights(const BufferGeometry& geometry, const Skeleton& skeleton, const SkinOptions& options) {
    const Shape shape(geometry, "skinWeights");
    const std::size_t bones = skeleton.bones.size(), vertices = shape.at.size();
    if (bones == 0) throw std::invalid_argument("skinWeights: the skeleton has no bones");
    if (!(options.soft > 0.f) || !std::isfinite(options.soft)) throw std::invalid_argument("skinWeights: soft must be more than 0");
    if (!options.allow.empty() && options.allow.size() != vertices * bones)
        throw std::invalid_argument("skinWeights: allow has " + std::to_string(options.allow.size()) + " numbers for " + std::to_string(vertices) + " vertices and " + std::to_string(bones) + " bones");
    const Fit fit(shape.at);
    const Surface s(shape, fit);
    if (s.triangles.empty()) throw std::invalid_argument("skinWeights: the geometry has no surface");
    const Inside inside(s);
    const auto lines = linesOf(skeleton, options, fit, inside);

    const std::size_t places = s.at.size();
    std::vector<unsigned char> allowed(options.allow.empty() ? 0 : places * bones);
    if (!allowed.empty())
        for (std::size_t v = 0; v < vertices; ++v)
            for (std::size_t b = 0; b < bones; ++b)
                if (options.allow[v * bones + b]) allowed[static_cast<std::size_t>(s.place[v]) * bones + b] = 1;
    const auto may = [&](std::size_t v) {
        return [&, v](int bone) { return allowed.empty() || allowed[v * bones + static_cast<std::size_t>(bone)] != 0; };
    };

    std::vector<Hold> hold(places);
    each(places, [&](std::size_t v) { hold[v] = holdOf(toVector(s.at[v]), lines, may(v), [&](const Vector3& place) { return inside.sees(v, place); }); });
    std::vector<double> whole(static_cast<std::size_t>(s.pieces)), seen(whole.size());
    for (std::size_t v = 0; v < places; ++v) {
        whole[static_cast<std::size_t>(s.piece[v])] += s.area[v];
        if (hold[v].count > 0) seen[static_cast<std::size_t>(s.piece[v])] += s.area[v];
    }
    each(places, [&](std::size_t v) {
        // Who says which bones may hold a vertex means it, whether it sees them or not.
        const auto piece = static_cast<std::size_t>(s.piece[v]);
        const auto mine = may(v);
        if (hold[v].count == 0 && (seen[piece] < kSeen * whole[piece] || std::any_of(lines.begin(), lines.end(), [&](const Line& l) { return !mine(l.bone); }))) {
            const float thick = hold[v].far;
            hold[v] = holdOf(toVector(s.at[v]), lines, mine, [](const Vector3&) { return true; });
            if (thick >= 0.f) hold[v].far = thick;
        }
    });

    Laplacian l(s.at, s.triangles);
    std::vector<double> pull(places, 0.);
    std::vector<char> held(static_cast<std::size_t>(s.pieces), 0);
    for (std::size_t v = 0; v < places; ++v) {
        if (hold[v].count == 0) continue;
        held[static_cast<std::size_t>(s.piece[v])] = 1;
        pull[v] = pullOf(s.area[v], hold[v].far, kSoft * options.soft);
        l.sum[v] += pull[v];
    }
    for (std::size_t v = 0; v < vertices; ++v)
        if (!held[static_cast<std::size_t>(s.piece[static_cast<std::size_t>(s.place[v])])]) throw std::invalid_argument("skinWeights: no bone may hold any of the piece that vertex " + std::to_string(v) + " belongs to");

    std::vector<int> column(bones, -1), some;
    for (const Line& line : lines)
        if (int& c = column[static_cast<std::size_t>(line.bone)]; c < 0) c = static_cast<int>(some.size()), some.push_back(line.bone);
    std::vector<float> of(places * some.size());
    spread(
            Solver(l, s.at, std::vector<char>(places, 0)), places, some.size(),
            [&](std::size_t v, std::size_t first, Some& row) {
                for (int k = 0; k < hold[v].count; ++k)
                    if (const std::size_t n = static_cast<std::size_t>(column[static_cast<std::size_t>(hold[v].bones[static_cast<std::size_t>(k)])]) - first; n < kAtOnce) row[n] = pull[v] / hold[v].count;
            },
            [&](std::size_t v, std::size_t first, const Some& row) {
                for (std::size_t n = first; n < std::min(first + kAtOnce, some.size()); ++n) of[v * some.size() + n] = static_cast<float>(row[n - first]);
            });

    SkinWeights weights;
    weights.bones = static_cast<int>(bones);
    weights.values.assign(vertices * bones, 0.f);
    each(vertices, [&](std::size_t v) {
        const float* const from = of.data() + static_cast<std::size_t>(s.place[v]) * some.size();
        double sum = 0;
        for (std::size_t n = 0; n < some.size(); ++n) sum += std::max(from[n], 0.f);
        for (std::size_t n = 0; n < some.size(); ++n) weights.values[v * bones + static_cast<std::size_t>(some[n])] = static_cast<float>(std::max(from[n], 0.f) / sum);
    });
    return weights;
}

void threepp::setSkinWeights(BufferGeometry& geometry, const SkinWeights& weights) {
    const auto* position = geometry.getAttribute("position");
    const std::size_t vertices = position ? static_cast<std::size_t>(position->count()) : 0, bones = static_cast<std::size_t>(std::max(weights.bones, 0));
    if (vertices == 0) throw std::invalid_argument("setSkinWeights: the geometry has no positions");
    if (bones == 0 || weights.values.size() != vertices * bones)
        throw std::invalid_argument("setSkinWeights: " + std::to_string(weights.values.size()) + " weights for " + std::to_string(vertices) + " vertices and " + std::to_string(bones) + " bones");
    std::vector<Four> all(vertices);
    std::vector<char> none(vertices, 0);
    each(vertices, [&](std::size_t v) {
        std::vector<std::pair<int, float>> row(bones);
        for (std::size_t b = 0; b < bones; ++b) row[b] = {static_cast<int>(b), weights.values[v * bones + b]};
        if (const auto four = strongest(row)) all[v] = *four;
        else
            none[v] = 1;
    });
    if (const auto it = std::find(none.begin(), none.end(), 1); it != none.end()) throw std::invalid_argument("setSkinWeights: vertex " + std::to_string(it - none.begin()) + " follows no bone");
    give(geometry, all);
}

SkinWeights threepp::getSkinWeights(const BufferGeometry& geometry, int bones) {
    const auto all = given(geometry, "getSkinWeights");
    SkinWeights weights;
    weights.bones = bones;
    weights.values.assign(all.size() * static_cast<std::size_t>(std::max(bones, 0)), 0.f);
    for (std::size_t v = 0; v < all.size(); ++v)
        for (std::size_t k = 0; k < 4; ++k) {
            if (!(all[v].weight[k] > 0.f)) continue;
            const auto b = static_cast<int>(all[v].bone[k]);
            if (b < 0 || b >= bones) throw std::invalid_argument("getSkinWeights: vertex " + std::to_string(v) + " follows bone " + std::to_string(b) + " of " + std::to_string(bones));
            weights.of(v)[static_cast<std::size_t>(b)] += all[v].weight[k];
        }
    return weights;
}

void threepp::carryWeights(const BufferGeometry& skin, BufferGeometry& to, const CarryOptions& options) {
    const std::string who = "carryWeights";
    const Shape from(skin, who), shape(to, who);
    const auto four = given(skin, who);
    if (from.triangles.empty()) throw std::invalid_argument(who + ": the skin has no surface");
    if (!options.from.empty() && options.from.size() != shape.at.size())
        throw std::invalid_argument(who + ": " + std::to_string(options.from.size()) + " places for " + std::to_string(shape.at.size()) + " vertices");
    if (!(options.reach >= 0.f)) throw std::invalid_argument(who + ": reach must not be less than 0");

    const Fit fit(from.at);
    BVH tree;
    std::vector<Vector3> facing;// of each triangle
    {
        std::vector<float> positions;
        for (const auto& p : from.at)
            for (const Point3 q = fit.of(p); const double v : {q.x, q.y, q.z}) positions.push_back(static_cast<float>(v));
        std::vector<unsigned int> index;
        for (const auto& t : from.triangles) {
            for (const int v : t) index.push_back(static_cast<unsigned int>(v));
            const Point3& a = from.at[static_cast<std::size_t>(t[0])];
            const Point3 n = cross(from.at[static_cast<std::size_t>(t[1])] - a, from.at[static_cast<std::size_t>(t[2])] - a);
            facing.push_back(toVector(n * (1. / std::max(length(n), 1e-300))));
        }
        tree.build(positions, index);
    }

    using Share = std::pair<int, float>;
    const auto shares = [&](const BVH::PointHit& hit) {
        std::vector<Share> all;
        const Tri& t = from.triangles[static_cast<std::size_t>(hit.triangleIndex)];
        const std::array<float, 3> part{hit.barycentric.x, hit.barycentric.y, hit.barycentric.z};
        for (std::size_t k = 0; k < 3; ++k)
            for (std::size_t j = 0; j < 4; ++j) {
                const Four& f = four[static_cast<std::size_t>(t[k])];
                const float w = f.weight[j] * part[k];
                if (!(w > 0.f)) continue;
                const int bone = static_cast<int>(f.bone[j]);
                const auto it = std::find_if(all.begin(), all.end(), [&](const Share& s) { return s.first == bone; });
                if (it != all.end()) it->second += w;
                else
                    all.emplace_back(bone, w);
            }
        std::sort(all.begin(), all.end());
        return all;
    };
    std::vector<Four> all(shape.at.size());
    std::vector<char> none(all.size(), 0);
    const auto take = [&](std::size_t v, const auto& of) {
        if (const auto f = strongest(of)) all[v] = *f;
        else
            none[v] = 1;
    };
    const auto finish = [&] {
        if (const auto it = std::find(none.begin(), none.end(), 1); it != none.end()) throw std::invalid_argument(who + ": the skin that vertex " + std::to_string(it - none.begin()) + " is nearest to follows no bone");
        give(to, all);
    };
    if (!options.from.empty()) {
        each(all.size(), [&](std::size_t v) {
            const auto hit = tree.closestPoint(toVector(fit.of(options.from[v])));
            take(v, hit ? shares(*hit) : std::vector<Share>{});
        });
        finish();
        return;
    }

    constexpr float kFar = std::numeric_limits<float>::infinity();
    const Surface s(shape, fit);
    const Inside own(s);
    const std::size_t places = s.at.size();
    std::vector<std::vector<Share>> known(places);
    std::vector<float> far(places, 0.f);
    std::vector<char> held(places, 0);// lies on the skin, and moves with it
    // Whether there is another part of the body, not much further away than the skin it found: then it can't tell by itself
    // which of the two it belongs to.
    const auto between = [&](const Vector3& p, const BVH::PointHit& hit, const std::vector<Share>& found) {
        Vector3 away = p - hit.point;
        if (away.length() > 0.f) away.normalize();
        else
            away = facing[static_cast<std::size_t>(hit.triangleIndex)];
        Vector3 side, up;
        side.crossVectors(away, std::abs(away.y) < 0.9f ? Vector3(0.f, 1.f, 0.f) : Vector3(1.f, 0.f, 0.f)).normalize();
        up.crossVectors(away, side);
        constexpr int kWays = 16;
        for (int i = 0; i < kWays; ++i) {
            const float along = 1.f - static_cast<float>(i) / static_cast<float>(kWays), out = std::sqrt(1.f - along * along), turn = 2.39996323f * static_cast<float>(i);
            const Vector3 way = away * along + side * (out * std::cos(turn)) + up * (out * std::sin(turn));
            const auto ahead = tree.raycast(Ray(p, way), kBetween * std::max(hit.distance, kGap));
            if (!ahead || facing[static_cast<std::size_t>(ahead->triangleIndex)].dot(way) >= 0.f) continue;
            float same = 0.f;
            for (const auto& [bone, w] : shares(*tree.closestPoint(ahead->point)))
                for (const auto& [b, x] : found)
                    if (b == bone) same += std::min(w, x);
            if (same < 1.f - kApart) return true;
        }
        return false;
    };
    // Finds the skin that a vertex goes by. Skin that faces the other way counts as up to three times as far: a sleeve that
    // is a sheet has the arm behind it, facing as it does, and in front of it the body beside. In cloth with walls both sides
    // face some skin, and there it only counts as further off by how thick the wall is.
    const auto look = [&](std::size_t v, float reach, bool any) {
        const Vector3 p = toVector(s.at[v]), out = toVector(s.out[v]);
        const float thick = own.ahead(p - out * kUnder, out * -1.f);
        const auto hit = tree.closestPoint(p, kFar, [&](int i, float sq) {
            const float d = std::sqrt(sq), w = d + (1.f - facing[static_cast<std::size_t>(i)].dot(out)) * std::min(d, 0.5f * thick);
            return w * w;
        });
        if (!hit || hit->distance > reach) return;
        auto found = shares(*hit);
        const bool on = static_cast<double>(hit->distance) * hit->distance < 0.25 * s.area[v];
        if (!on && !any && between(p, *hit, found)) return;
        known[v] = std::move(found);
        far[v] = hit->distance;
        held[v] = on;
    };
    each(places, [&](std::size_t v) { look(v, options.reach > 0.f ? options.reach * static_cast<float>(fit.times) : kFar, false); });
    std::vector<char> near(static_cast<std::size_t>(s.pieces), 0);
    for (std::size_t v = 0; v < places; ++v)
        if (!known[v].empty()) near[static_cast<std::size_t>(s.piece[v])] = 1;
    each(places, [&](std::size_t v) {
        if (!near[static_cast<std::size_t>(s.piece[v])]) look(v, kFar, true);
    });
    // The looser it hangs, the more it goes by what is round it as well.
    std::vector<int> some;                      // the bones there are
    std::vector<std::size_t> row(places), loose;// what is not held, and where in `found` it is
    for (std::size_t v = 0; v < places; ++v) {
        for (const auto& [bone, w] : known[v]) some.push_back(bone);
        if (held[v]) continue;
        row[v] = loose.size();
        loose.push_back(v);
    }
    std::sort(some.begin(), some.end());
    some.erase(std::unique(some.begin(), some.end()), some.end());
    std::vector<float> found(loose.size() * some.size());
    if (!loose.empty()) {
        Laplacian l(s.at, s.triangles);
        std::vector<double> pull(places, 0.);
        for (const std::size_t v : loose) {
            if (known[v].empty()) continue;
            pull[v] = pullOf(s.area[v], far[v], kSoft);
            l.sum[v] += pull[v];
        }
        spread(
                Solver(l, s.at, held), places, some.size(),
                [&](std::size_t v, std::size_t first, Some& of) {
                    if (held[v]) return;
                    const auto add = [&](const std::vector<Share>& shares, double times) {
                        for (const auto& [bone, w] : shares)
                            if (const std::size_t n = static_cast<std::size_t>(std::lower_bound(some.begin(), some.end(), bone) - some.begin()) - first; n < kAtOnce) of[n] += times * w;
                    };
                    add(known[v], pull[v]);
                    for (int e = l.start[v]; e < l.start[v + 1]; ++e)
                        if (const auto o = static_cast<std::size_t>(l.to[static_cast<std::size_t>(e)]); held[o]) add(known[o], l.weight[static_cast<std::size_t>(e)]);
                },
                [&](std::size_t v, std::size_t first, const Some& of) {
                    if (held[v]) return;
                    for (std::size_t n = first; n < std::min(first + kAtOnce, some.size()); ++n) found[row[v] * some.size() + n] = static_cast<float>(of[n - first]);
                });
    }
    each(all.size(), [&](std::size_t i) {
        const auto v = static_cast<std::size_t>(s.place[i]);
        if (held[v]) return take(i, known[v]);
        std::vector<Share> of;
        for (std::size_t n = 0; n < some.size(); ++n)
            if (const float w = found[row[v] * some.size() + n]; w > 0.f) of.emplace_back(some[n], w);
        take(i, of);
    });
    finish();
}
