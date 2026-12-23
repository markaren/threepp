#include "FenceParts.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::terrain;

namespace build = threepp::industrial::build;

// ---------------------------------------------------------------------- pieces

namespace threepp::terrain::fence {

    Color Splash::on(const Color& colour, float y) const {

        if (much <= 0.f || y >= up) return colour;
        const float t = std::min(much * (1.f - y / up), 1.5f);
        return {colour.r * (1.f - 0.5f * t), colour.g * (1.f - 0.44f * t), colour.b * (1.f - 0.6f * t)};
    }

    std::vector<Vector2> upright(float x, float width, float y0, float y1) {

        const float a = 0.5f * width;
        return {{x - a, y0}, {x + a, y0}, {x + a, y1}, {x - a, y1}};
    }

    void plank(SolidBuilder& b, const std::vector<Vector2>& outline, float z0, float z1, float bevel, const Splash& splash, const Vector2& grain) {

        const std::size_t n = outline.size();
        const float r = std::min(bevel, 0.45f * (z1 - z0));

        // The way out of the edge that begins at each corner, and the corners of the faces within the bevel.
        std::vector<Vector2> out(n), in(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto &from = outline[i], &to = outline[(i + 1) % n];
            const float length = std::max(from.distanceTo(to), 1e-6f);
            out[i].set((to.y - from.y) / length, (from.x - to.x) / length);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const auto &a = out[(i + n - 1) % n], &c = out[i];
            const float by = r / std::max(1.f + a.x * c.x + a.y * c.y, 0.3f);
            in[i].set(outline[i].x - (a.x + c.x) * by, outline[i].y - (a.y + c.y) * by);
        }

        // The corners, and the points where the splashes end, so that the wood above keeps its colour.
        struct Rim {
            Vector2 edge, face;
            std::size_t on;// the edge that goes on from here
        };
        std::vector<Rim> rim;
        const float line = splash.much > 0.f ? splash.up : -1e9f;
        const auto parted = [&](const Vector2& a, const Vector2& c) { return (a.y - line) * (c.y - line) < 0.f; };
        const auto crossing = [&](const Vector2& a, const Vector2& c) {
            return Vector2(a.x + (c.x - a.x) * (line - a.y) / (c.y - a.y), line);
        };
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j = (i + 1) % n;
            rim.push_back({outline[i], in[i], i});
            if (parted(outline[i], outline[j]) && parted(in[i], in[j])) rim.push_back({crossing(outline[i], outline[j]), crossing(in[i], in[j]), i});
        }

        const Color base = b.colour;
        const auto along = [&](const Vector2& v) { return v.x * grain.x + v.y * grain.y; };
        const auto across = [&](const Vector2& v) { return v.x * grain.y - v.y * grain.x; };
        const auto onFace = [&](const Vector2& at, float z, const Vector3& normal) {
            b.colour = splash.on(base, at.y);
            return b.vertex({at.x, at.y, z}, normal, along(at), across(at));
        };
        const auto onEdge = [&](const Vector2& at, float z, const Vector3& normal, bool endGrain) {
            b.colour = splash.on(base, at.y);
            // Streaks do not show in the end grain: it takes a small piece of the texture.
            return endGrain ? b.vertex({at.x, at.y, z}, normal, 0.05f * across(at), 0.05f * z)
                            : b.vertex({at.x, at.y, z}, normal, along(at), across(at) + z);
        };
        // Of edge `a` where it meets `c`: smooth if that is a slight turn.
        const auto normal = [&](std::size_t a, std::size_t c) {
            Vector3 v(out[a].x, out[a].y, 0.f);
            if (a != c && out[a].x * out[c].x + out[a].y * out[c].y > 0.8f) v.add({out[c].x, out[c].y, 0.f}).normalize();
            return v;
        };

        for (std::size_t k = 0; k < rim.size(); ++k) {
            const auto &before = rim[(k + rim.size() - 1) % rim.size()], &a = rim[k], &c = rim[(k + 1) % rim.size()];
            const Vector3 na = normal(a.on, before.on), nc = normal(a.on, c.on);
            const bool endGrain = std::abs(along(out[a.on])) > 0.7f;
            b.quad(onEdge(a.edge, z0 + r, na, endGrain), onEdge(c.edge, z0 + r, nc, endGrain),
                   onEdge(c.edge, z1 - r, nc, endGrain), onEdge(a.edge, z1 - r, na, endGrain));
            if (r <= 0.f) continue;
            for (const float s : {-1.f, 1.f}) {
                const float face = s > 0.f ? z1 : z0;
                const Vector3 flat(0.f, 0.f, s);
                b.quad(onFace(a.edge, face - s * r, na), onFace(c.edge, face - s * r, nc), onFace(c.face, face, flat), onFace(a.face, face, flat));
            }
        }
        for (const bool low : {true, false}) {
            std::vector<Vector2> part;
            for (const auto& each : rim) {
                if (low ? each.face.y <= line + 1e-5f : each.face.y >= line - 1e-5f) part.push_back(each.face);
            }
            if (part.size() < 3) continue;
            for (const float s : {-1.f, 1.f}) {
                std::vector<unsigned int> id;
                for (const auto& at : part) id.push_back(onFace(at, s > 0.f ? z1 : z0, {0.f, 0.f, s}));
                for (std::size_t k = 1; k + 1 < id.size(); ++k) b.triangle(id[0], id[k], id[k + 1]);
            }
        }
        b.colour = base;
    }

    Section shifted(Section section, float z, float y) {

        for (auto& v : section.points) v.set(v.x + z, v.y + y);
        return section;
    }

    void lengthwise(SolidBuilder& b, const Section& section, float x0, float x1, float cut0, float cut1, const Splash& splash) {

        const Color base = b.colour;
        const auto at = [&](const Vector2& v, bool far) { return Vector3(far ? x1 + cut1 * v.x : x0 + cut0 * v.x, v.y, v.x); };
        // Of a bar between two corners close to each other the cuts may leave nothing.
        if (std::any_of(section.points.begin(), section.points.end(), [&](const Vector2& v) { return at(v, true).x - at(v, false).x < 1e-3f; })) return;
        const auto put = [&](std::size_t i, bool far, float round) {
            const Vector3 place = at(section.points[i], far);
            b.colour = splash.on(base, place.y);
            return b.vertex(place, {0.f, section.normals[i].y, section.normals[i].x}, place.x, round);
        };
        const std::size_t n = section.points.size();
        float round = 0.f;
        std::vector<Vector2> contour;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j = (i + 1) % n;
            const float step = section.points[i].distanceTo(section.points[j]);
            if (step < 1e-6f) continue;
            contour.push_back(section.points[i]);
            b.quad(put(i, false, round), put(j, false, round + step), put(j, true, round + step), put(i, true, round));
            round += step;
        }
        std::vector<std::vector<Vector2>> holes;
        const auto faces = shapeutils::triangulateShape(contour, holes);
        for (const bool far : {false, true}) {
            const float cut = far ? cut1 : cut0, s = far ? 1.f : -1.f;
            const Vector3 normal = Vector3(s, 0.f, -s * cut).normalize();
            std::vector<unsigned int> id;
            for (const auto& v : contour) {
                b.colour = splash.on(base, v.y);
                id.push_back(b.vertex(at(v, far), normal, 0.05f * v.x, 0.05f * v.y));
            }
            for (const auto& f : faces) b.triangle(id[f[0]], id[f[1]], id[f[2]]);
        }
        b.colour = base;
    }

    void pyramid(SolidBuilder& b, const Vector3& foot, float half, float height) {

        const float slope = std::hypot(half, height);
        for (const float s : {-1.f, 1.f}) {
            for (const bool front : {false, true}) {
                const Vector3 out = front ? Vector3(0.f, 0.f, s) : Vector3(s, 0.f, 0.f), side = front ? Vector3(1.f, 0.f, 0.f) : Vector3(0.f, 0.f, 1.f);
                const Vector3 normal = (out * height + Vector3(0.f, half, 0.f)).normalize();
                b.triangle(b.vertex(foot + (out - side) * half, normal, -half, 0.f), b.vertex(foot + (out + side) * half, normal, half, 0.f),
                           b.vertex(foot + Vector3(0.f, height, 0.f), normal, 0.f, slope));
            }
        }
    }

    void turned(SolidBuilder& b, const std::vector<Vector2>& profile, int sides) {

        const std::size_t n = profile.size();
        const auto out = [&](std::size_t i) {// of the part from point i to the next, as (outwards, up)
            const Vector2 d = profile[i + 1] - profile[i];
            return Vector2(d.y, -d.x) * (1.f / std::max(d.length(), 1e-9f));
        };
        const auto blend = [&](std::size_t i, std::size_t other) {
            Vector2 v = out(i);
            const Vector2 w = out(other);
            if (v.x * w.x + v.y * w.y > 0.7f) v = v + w;
            return v * (1.f / v.length());
        };
        float along = 0.f;
        for (std::size_t i = 0; i + 1 < n; ++i) {
            const auto &p = profile[i], &q = profile[i + 1];
            const float step = p.distanceTo(q);
            if (step < 1e-7f) continue;
            const Vector2 np = i > 0 ? blend(i, i - 1) : out(i), nq = i + 2 < n ? blend(i, i + 1) : out(i);
            const auto put = [&](const Vector2& at, const Vector2& normal, int k, float v) {
                const float a = math::TWO_PI * static_cast<float>(k) / static_cast<float>(sides), c = std::cos(a), s = std::sin(a);
                return b.vertex({at.x * c, at.y, at.x * s}, {normal.x * c, normal.y, normal.x * s}, a * std::max(p.x, q.x), v);
            };
            for (int k = 0; k < sides; ++k) {
                const auto a = put(p, np, k, along), c = put(p, np, k + 1, along), d = put(q, nq, k + 1, along + step), e = put(q, nq, k, along + step);
                if (p.x > 1e-6f) b.triangle(a, c, d);
                if (q.x > 1e-6f) b.triangle(a, d, e);
            }
            along += step;
        }
    }

    std::vector<Vector2> ball(float y, float radius, float neck, int steps) {

        std::vector<Vector2> out;
        const float from = std::asin(std::clamp(neck / radius, 0.f, 1.f)) - 0.5f * math::PI;
        for (int i = 0; i <= steps; ++i) {
            const float a = from + (0.5f * math::PI - from) * static_cast<float>(i) / static_cast<float>(steps);
            out.emplace_back(i == steps ? 0.f : radius * std::cos(a), y + radius * std::sin(a));
        }
        return out;
    }

    float atHand(const std::vector<float>& levels, float hand) {

        return *std::min_element(levels.begin(), levels.end(), [&](float a, float b) { return std::abs(a - hand) < std::abs(b - hand); });
    }

    void dropBolt(SolidBuilder& b, float x, float low, float high, float z) {

        const float rod = z - 0.011f, top = high + 0.07f;
        b.tube(industrial::build::rounded({{x, 0.012f, rod}, {x, top, rod}, {x - 0.05f, top, rod}}, 0.02f, 5), {0.006f}, 12);
        for (const float y : {low, high}) b.box({x, y, 0.5f * (z + rod - 0.009f)}, {0.034f, 0.014f, z - rod + 0.009f}, 0.002f);
    }

}// namespace threepp::terrain::fence

// ---------------------------------------------------------------------- layout

namespace {

    using fence::Leg;
    using Gate = Fence::Gate;
    using Params = Fence::Params;
    using Style = Fence::Style;

    constexpr float kLeast = 0.3f;  // the narrowest bay
    constexpr float kBeside = 0.45f;// from a corner to the nearest post of a gate

    std::unique_ptr<fence::Maker> makerOf(const Params& p) {

        switch (p.style) {
            case Style::Board: return fence::makeBoard(p);
            case Style::Ranch: return fence::makeRanch(p);
            case Style::Roundpole: return fence::makeRoundpole(p);
            case Style::Iron: return fence::makeIron(p);
            case Style::ChainLink: return fence::makeChainLink(p);
            case Style::Picket: break;
        }
        return fence::makePicket(p);
    }

    Params bounded(Params p) {

        std::vector<int> corner;
        p.path = build::tidied(p.path, p.closed, &corner);
        // Gates stay on their sides when corners before them are left out.
        for (auto& g : p.gates) {
            const auto n = static_cast<int>(corner.size());
            if (g.side < 0 || g.side >= n) continue;
            const int from = corner[static_cast<std::size_t>(g.side)], to = corner[static_cast<std::size_t>((g.side + 1) % n)];
            g.side = from == to ? -1 : from;
        }
        if (p.path.size() < 2) p.path = {{0.f, 0.f}, {1.f, 0.f}};
        if (p.path.size() < 3) p.closed = false;
        p.height = std::clamp(p.height, 0.6f, 3.f);
        p.postSpacing = std::clamp(p.postSpacing, 0.6f, 4.f);
        p.weathering = std::clamp(p.weathering, 0.f, 1.f);

        const auto sides = build::sidesOf(p.path, p.closed);
        const float post = makerOf(p)->post(true);
        for (auto& g : p.gates) {
            g.open = std::clamp(g.open, 0.f, 1.f);
            g.width = std::max(g.width, g.twoLeaves ? 1.2f : 0.6f);
            g.flipped = g.flipped && !g.twoLeaves;
            if (g.side < 0 || g.side >= static_cast<int>(sides.size())) continue;
            // Beside a corner a gate has a post of its own if there is room for one: on the corner's its hinges
            // or its latch would be in the way of the next side, and that side in the way of its leaf.
            const bool first = !p.closed && g.side == 0, last = !p.closed && g.side + 1 == static_cast<int>(sides.size());
            if (first && last) continue;
            const float half = 0.5f * (g.width + post), spare = sides[static_cast<std::size_t>(g.side)].length - 2.f * half;
            const float beside = std::min(kBeside, first || last ? spare : 0.5f * spare);
            if (beside >= kLeast) g.at = std::max((first ? 0.f : beside) + half, std::min(g.at, spare + half - (last ? 0.f : beside)));
        }
        p.gates = build::placed(p.gates, sides, post, kLeast);
        return p;
    }

    bool same(float a, float b) { return std::abs(a - b) < 1e-3f; }

    // Along `side`, how much farther than the corner two lines meet that run a metre in front of it and of
    // its neighbour.
    float mitre(const Leg& side, const Leg& neighbour) {

        const float level = side.front.x * neighbour.front.x + side.front.y * neighbour.front.y;
        return (neighbour.front.x * side.way.x + neighbour.front.y * side.way.y) / std::max(1.f + level, 0.2f);
    }

    fence::Layout layoutOf(const Params& p, const fence::Maker& maker) {

        using fence::Place;
        fence::Layout out;
        out.sides = build::sidesOf(p.path, p.closed);
        const float stout = maker.post(true), half = 0.5f * stout;
        const std::size_t n = out.sides.size();

        std::vector<std::vector<build::Bay>> bays(n);
        for (std::size_t i = 0; i < n; ++i) bays[i] = build::baysOf(out.sides, i, p.gates, stout, p.postSpacing);
        // Whether the fence reaches a side's first corner, and its last; otherwise a gate does.
        const auto begins = [&](std::size_t i) { return !bays[i].empty() && same(bays[i].front().from, 0.f); };
        const auto ends = [&](std::size_t i) { return !bays[i].empty() && same(bays[i].back().to, out.sides[i].length); };

        for (std::size_t i = 0; i < n; ++i) {
            const auto &side = out.sides[i], &before = out.sides[(i + n - 1) % n], &after = out.sides[(i + 1) % n];
            const bool first = !p.closed && i == 0, last = !p.closed && i + 1 == n;

            const std::size_t begun = out.runs.size();
            for (const auto& bay : bays[i]) {
                if (out.runs.size() == begun || !same(out.runs.back().posts.back(), bay.from)) out.runs.push_back({i, {bay.from}, {}, {}});
                out.runs.back().posts.push_back(bay.to);
            }
            for (std::size_t k = begun; k < out.runs.size(); ++k) {
                auto& run = out.runs[k];
                const float a = run.posts.front(), b = run.posts.back();
                const bool atFirst = same(a, 0.f), atLast = same(b, side.length);
                run.from = {!atFirst ? Place::Gate : first ? Place::End : Place::Corner, a + half};
                run.to = {!atLast ? Place::Gate : last ? Place::End : Place::Corner, b - half};
                if (run.from.place == Place::Corner) {
                    run.from.cut = mitre(side, before);
                    run.from.gate = !ends((i + n - 1) % n);
                }
                if (run.to.place == Place::Corner) {
                    run.to.cut = mitre(side, after);
                    run.to.gate = !begins((i + 1) % n);
                }
            }

            struct Stand {
                float s;
                Place place;
                bool alone;
            };
            std::vector<Stand> here;
            const auto stand = [&](float s, Place place, bool alone) {
                if (!last && same(s, side.length)) return;// the next side's
                for (auto& each : here) {
                    if (!same(each.s, s)) continue;
                    if (place == Place::Gate) each.place = place;
                    each.alone = each.alone && alone;
                    return;
                }
                here.push_back({s, place, alone});
            };
            const bool joined = !first && ends((i + n - 1) % n);
            stand(0.f, first ? Place::End : joined ? Place::Corner : Place::Gate, !joined);
            if (last) stand(side.length, Place::End, true);
            for (std::size_t k = begun; k < out.runs.size(); ++k) {
                for (const float s : out.runs[k].posts) stand(s, Place::Line, false);
            }
            for (const auto& g : p.gates) {
                if (g.side != static_cast<int>(i)) continue;
                for (const float way : {-0.5f, 0.5f}) stand(g.at + way * (g.width + stout), Place::Gate, true);
            }
            std::sort(here.begin(), here.end(), [](const Stand& a, const Stand& b) { return a.s < b.s; });
            // The post at a corner is square to the side that begins there, but to the one that ends there if
            // that has a gate beside it and this one has none.
            for (const auto& each : here) {
                const bool turn = !first && same(each.s, 0.f) && joined != begins(i);
                out.posts.push_back({turn && !joined ? before.frame(before.length) : side.frame(each.s), i, each.place, each.alone, turn});
            }
        }
        return out;
    }

    // A leaf as it hangs when it is shut.
    struct Hung {
        std::size_t gate;
        fence::Leaf made;
        float s;// the side it hangs on: 1 at the opening's earlier post, -1 at its later one
        Vector3 pin;
        Vector2 way;// from there to its free edge, as long as it is
        float yaw;
        Matrix4 frame;// what it is built in, about its pin
    };

    // The side a leaf hangs on, by its number.
    float hungOn(const Gate& g, int leaf) { return leaf == 1 || g.flipped ? -1.f : 1.f; }

    // Those of all gates, in their order.
    std::vector<Hung> leavesOf(const Params& p, const std::vector<Leg>& sides, const fence::Hang& hang) {

        using fence::operator*;
        std::vector<Hung> out;
        for (std::size_t i = 0; i < p.gates.size(); ++i) {
            const auto& g = p.gates[i];
            const auto& side = sides[static_cast<std::size_t>(g.side)];
            const Matrix4 here = side.frame(g.at);
            const float yaw = std::atan2(here.elements[8], here.elements[10]);
            const float width = g.twoLeaves ? 0.5f * (g.width - 3.f * hang.gap) : g.width - 2.f * hang.gap;
            for (int leaf = 0; leaf < (g.twoLeaves ? 2 : 1); ++leaf) {
                const float s = hungOn(g, leaf);
                out.push_back({i, {width, leaf == 0, leaf == 1}, s, Vector3(-s * (0.5f * g.width - hang.x), 0.f, hang.z).applyMatrix4(here), side.way * (s * width), yaw,
                               (s < 0.f ? fence::mirrored() : Matrix4()) * fence::moved(hang.gap - hang.x, 0.f, -hang.z)});
            }
        }
        return out;
    }

    // `yaws` has the leaves' turns about y, or is null for shut ones.
    std::vector<industrial::ColliderBox> solidsOf(const Params& p, const std::vector<float>* yaws) {

        using fence::operator*;
        const auto maker = makerOf(p);
        const auto layout = layoutOf(p, *maker);
        std::vector<industrial::ColliderBox> out;
        const auto put = [&](const Matrix4& at, const fence::Solid& solid) {
            const Vector3 size = solid.high - solid.low;
            if (size.x > 1e-3f) out.push_back(build::solidAt(at, (solid.low + solid.high) * 0.5f, size));
        };
        for (const auto& post : layout.posts) {
            const float high = maker->high(post), half = 0.5f * maker->post(post.stout());
            if (high > 0.f) put(post.at, {{-half, 0.f, -half}, {half, high, half}});
        }
        for (const auto& run : layout.runs) {
            for (const auto& solid : maker->solids(run)) put(layout.sides[run.side].frame(), solid);
        }
        const auto leaves = leavesOf(p, layout.sides, maker->hang());
        for (std::size_t i = 0; i < leaves.size(); ++i) {
            Matrix4 at;
            at.makeRotationY(yaws ? (*yaws)[i] : leaves[i].yaw).setPosition(leaves[i].pin);
            for (const auto& solid : maker->solids(leaves[i].made)) put(at * leaves[i].frame, solid);
        }
        return out;
    }

    // From the middle of what stands along a side, but at its corners, where only posts do.
    float distance(const Vector2& p, const Leg& side) {

        const float post = std::min(0.1f, 0.5f * side.length);
        return p.distanceTo(side.at(std::clamp((p - side.from).dot(side.way), post, side.length - post)));
    }

    // How far `leaf`, which is `hung` on side `own`, can turn before it comes up against another side or gets
    // in the way of a gate beside its own. It is shut, with its latch drawn, and opens by turning about its node.
    float opens(Object3D& leaf, const Hung& hung, const std::vector<Hung>& all, const fence::Hang& hang, const std::vector<Leg>& sides, std::size_t own) {

        constexpr float step = math::DEG2RAD, room = 5.f * math::DEG2RAD;// left between them
        const float way = hung.s;
        const Vector2 pin(leaf.position.x, leaf.position.z);
        std::vector<Vector2> points;// of the leaf from above, but beside its hinges, where it goes clear of the post
        float reach = 0.f;
        leaf.updateMatrixWorld(true);
        leaf.traverseType<Mesh>([&](Mesh& mesh) {
            if (mesh.name.starts_with("wires")) return;// within its frame
            const auto& from = *mesh.geometry()->getAttribute<float>("position");
            for (int i = 0; i < from.count(); ++i) {
                const Vector3 v = Vector3(from.getX(i), from.getY(i), from.getZ(i)).applyMatrix4(*mesh.matrixWorld);
                const Vector2 p(v.x - pin.x, v.z - pin.y);
                if (p.length() < 0.12f) continue;
                points.push_back(p);
                reach = std::max(reach, p.length());
            }
        });

        float most = hang.most;
        for (std::size_t k = 0; k < sides.size(); ++k) {
            if (k == own || distance(pin, sides[k]) > reach + hang.back) continue;
            // How near to that side each point may come. An edge that shuts against the post at its corner is
            // near its line from the start, and comes a little nearer before it goes away.
            constexpr float nearer = 0.015f;
            std::vector<float> least;
            for (const auto& p : points) least.push_back(std::min(hang.back, std::abs((pin + p - sides[k].from).dot(sides[k].front)) - nearer));
            for (float turn = step; turn < most + room; turn += step) {
                const float c = std::cos(turn), s = way * std::sin(turn);
                std::size_t j = 0;
                while (j < points.size() && distance({pin.x + points[j].x * c + points[j].y * s, pin.y - points[j].x * s + points[j].y * c}, sides[k]) >= least[j]) ++j;
                if (j < points.size()) most = std::max(turn - room, 0.f);
            }
        }

        // The leaves of two gates that hang on one post, or round a corner, each stay on their side of the line
        // halfway between their hinges, whichever is opened first.
        for (const auto& other : all) {
            const Vector2 there = Vector2(other.pin.x, other.pin.z) - pin;
            const float apart = there.length();
            if (other.gate == hung.gate || apart < 1e-3f || apart > reach + other.way.length()) continue;
            if (hung.way.dot(there) > 0.f || other.way.dot(there) < 0.f) continue;// not hinge to hinge
            const float far = apart * (0.5f * apart - 0.02f);
            for (float turn = step; turn < most; turn += step) {
                const float c = std::cos(turn), s = way * std::sin(turn);
                const auto over = [&](const Vector2& p) { return Vector2(p.x * c + p.y * s, p.y * c - p.x * s).dot(there) > far; };
                if (std::ranges::any_of(points, over)) most = turn - step;
            }
        }
        return most;
    }

}// namespace

// ----------------------------------------------------------------------- fence

Params Params::of(Style style) {

    Params p;
    p.style = style;
    switch (style) {
        case Style::Picket: break;
        case Style::Board:
            p.height = 1.8f;
            p.painted = false;
            p.color = Color(0x8c5e3c);
            break;
        case Style::Ranch:
            p.height = 1.25f;
            p.postSpacing = 2.4f;
            p.painted = false;
            p.color = Color(0xc2a27a);
            p.weathering = 0.5f;
            break;
        case Style::Roundpole:
            p.height = 1.15f;
            p.postSpacing = 0.95f;
            p.painted = false;
            p.color = Color(0xb9a27f);
            p.weathering = 0.85f;
            break;
        case Style::Iron:
            p.height = 1.4f;
            p.postSpacing = 2.2f;
            p.color = Color(0x17191b);
            p.weathering = 0.1f;
            break;
        case Style::ChainLink:
            p.height = 1.8f;
            p.postSpacing = 2.8f;
            p.painted = false;
            p.color = Color(0xb4babd);
            p.weathering = 0.1f;
            break;
    }
    return p;
}

Params Params::plot(Style style, float length, float width) {

    Params p = of(style);
    const float x = 0.5f * length, z = 0.5f * width;
    p.path = {{-x, z}, {x, z}, {x, -z}, {-x, -z}};
    p.closed = true;
    return p;
}

std::shared_ptr<Fence> Fence::create() { return create(Params{}); }

std::shared_ptr<Fence> Fence::create(const Params& params) { return std::shared_ptr<Fence>(new Fence(params)); }

std::vector<Gate> Fence::gates(const Params& params) { return bounded(params).gates; }

std::vector<industrial::ColliderBox> Fence::colliders() const {

    std::vector<float> yaws;
    for (const auto& leaf : leaves_) yaws.push_back(leaf.node->rotation.y);
    return solidsOf(params_, &yaws);
}

std::vector<industrial::ColliderBox> Fence::colliders(const Params& params) {

    // How far a leaf opens beside another side depends on its shape.
    const auto shut = [](const Gate& g) { return g.open <= 0.f; };
    return std::ranges::all_of(params.gates, shut) ? solidsOf(bounded(params), nullptr) : create(params)->colliders();
}

Fence::Fence(const Params& params): params_(bounded(params)) {

    using fence::operator*;
    using fence::mirrored;
    using fence::moved;

    name = "Fence";
    const auto maker = makerOf(params_);
    const auto layout = layoutOf(params_, *maker);
    for (const auto& post : layout.posts) posts_.emplace_back(post.at.elements[12], post.at.elements[14]);

    const auto body = maker->material();
    const auto iron = build::finish("black iron", Color(0x1b1c1e), 0.5f), zinc = build::galvanised();
    const auto put = [&](Object3D& to, const fence::Parts& parts) {
        build::addSolid(to, "fence", parts.body, body);
        build::addSolid(to, "iron fittings", parts.iron, iron);
        build::addSolid(to, "zinc fittings", parts.zinc, zinc);
        fence::addNets(to, parts.nets, body);
    };
    const auto bar = maker->oneBar(), ring = maker->oneRing();

    for (std::size_t i = 0; i < layout.sides.size(); ++i) {
        const auto& side = layout.sides[i];
        fence::Parts parts;
        for (const auto& post : layout.posts) {
            if (post.side == i) parts.in(post.at, [&] { maker->addPost(parts, post); });
        }
        for (const auto& run : layout.runs) {
            if (run.side == i) parts.in(side.frame(), [&] { maker->addRun(parts, run); });
        }
        for (const auto& g : params_.gates) {
            if (g.side != static_cast<int>(i)) continue;
            const auto atPost = [&](float s) { return side.frame(g.at) * moved(-0.5f * s * g.width, 0.f, 0.f) * (s < 0.f ? mirrored() : Matrix4()); };
            for (int leaf = 0; leaf < (g.twoLeaves ? 2 : 1); ++leaf) parts.in(atPost(hungOn(g, leaf)), [&] { maker->addHinges(parts); });
            if (!g.twoLeaves) parts.in(atPost(-hungOn(g, 0)), [&] { maker->addCatch(parts); });
        }
        put(*this, parts);
        build::addMany(*this, "bars", bar, body, parts.bars);
        build::addMany(*this, "rings", ring, body, parts.rings);
    }

    const auto hang = maker->hang();
    const auto all = leavesOf(params_, layout.sides, hang);
    for (const auto& hung : all) {
        const float s = hung.s;
        auto node = Group::create();
        node->name = "gate leaf";
        node->position.copy(hung.pin);
        node->rotation.y = hung.yaw;
        fence::Parts parts;
        parts.in(hung.frame, [&] { maker->addLeaf(parts, hung.made); });
        put(*node, parts);
        add(node);
        leaves_.push_back({hung.gate, node, hung.yaw, hung.yaw, nullptr, {}, {}, 0.f});
        auto& leaf = leaves_.back();
        if (hung.made.latch) {
            const auto draw = maker->draw(hung.made);
            leaf.at = Vector3(draw.pivot).applyMatrix4(hung.frame);
            leaf.slide.set(s * draw.slide.x, draw.slide.y, draw.slide.z);
            leaf.turn = s * draw.turn;
            leaf.latch = Group::create();
            leaf.latch->name = "gate latch";
            fence::Parts loose;
            loose.in(moved(-leaf.at.x, -leaf.at.y, -leaf.at.z) * hung.frame, [&] { maker->addLatch(loose, hung.made); });
            put(*leaf.latch, loose);
            leaf.latch->position.copy(leaf.at + leaf.slide);
            leaf.latch->rotation.z = leaf.turn;
            node->add(leaf.latch);
        }
        leaf.open += s * opens(*node, hung, all, hang, layout.sides, static_cast<std::size_t>(params_.gates[hung.gate].side));
    }
    for (std::size_t i = 0; i < params_.gates.size(); ++i) swing(i, params_.gates[i].open);
}

void Fence::swing(std::size_t i, float open) {

    constexpr float drawn = 0.04f, ahead = 0.1f;
    auto& gate = params_.gates.at(i);
    gate.open = std::clamp(open, 0.f, 1.f);
    for (auto& leaf : leaves_) {
        if (leaf.gate != i) continue;
        const float from = leaf.latch ? drawn : drawn + ahead, to = leaf.latch && gate.twoLeaves ? 1.f - ahead : 1.f;
        leaf.node->rotation.y = leaf.shut + (leaf.open - leaf.shut) * std::clamp((gate.open - from) / (to - from), 0.f, 1.f);
        if (!leaf.latch) continue;
        const float t = std::min(gate.open / drawn, 1.f);
        leaf.latch->position.copy(leaf.at + leaf.slide * t);
        leaf.latch->rotation.z = leaf.turn * t;
    }
}
