#include "threepp/extras/industrial/GuardRail.hpp"

#include "threepp/extras/industrial/Ladder.hpp"

#include "Steelwork.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"

using namespace threepp;
using namespace threepp::industrial;

namespace {

    using industrial::build::Bay;
    using industrial::build::rounded;
    using industrial::build::Leg;
    using industrial::build::SolidBuilder;
    using Kind = GuardRail::Kind;
    using Opening = GuardRail::Opening;
    using Params = GuardRail::Params;

    // The tubes are those of a ladder's handrails.
    constexpr float kTube = Ladder::railRadius, kMiddle = 0.0145f, kHalfWay = 0.52f;
    constexpr float kBend = 0.12f, kCorner = 0.1f;
    constexpr float kToeHigh = 0.1f, kToeThick = 0.006f, kToeFrom = 0.01f;
    constexpr float kBesideCorner = 0.22f;// from a corner to the posts on both sides of it

    constexpr float kPost = 0.12f, kPlate = 0.015f;         // a barrier's posts and what they stand on
    constexpr float kBeamHigh = 0.31f, kBeamSheet = 0.004f; // its beams
    constexpr float kBeamLow = 0.11f;                       // from the floor to the lowest one
    constexpr float kBeamFront = 0.024f, kBeamBack = -0.036f;

    float thickness(Kind kind) { return kind == Kind::Handrail ? 2 * kTube : kPost; }

    // ---------------------------------------------------------------- handrail

    // A rail between two openings: where it goes, and the straight parts of it.
    struct Stretch {
        struct Part {
            std::size_t side;
            float from, to;
        };
        std::vector<Part> parts;
        bool ring = false;// all round, without an end
    };

    std::vector<Stretch> stretches(const std::vector<Leg>& sides, const std::vector<Opening>& openings, bool closed) {

        std::vector<Stretch> out;
        bool goesOn = false;// the last part reached its side's end
        for (std::size_t i = 0; i < sides.size(); ++i) {
            for (const auto& b : industrial::build::baysOf(sides, i, openings, 2 * kTube, 1e6f)) {
                if (!(goesOn && b.from < 1e-3f)) out.emplace_back();
                out.back().parts.push_back({i, b.from, b.to});
                goesOn = b.to > sides[i].length - 1e-3f;
            }
            // an opening right up against the corner
            if (const auto bays = industrial::build::baysOf(sides, i, openings, 2 * kTube, 1e6f); bays.empty() || bays.back().to < sides[i].length - 1e-3f) goesOn = false;
        }
        if (closed && goesOn && !out.empty() && out.front().parts.front().side == 0 && out.front().parts.front().from < 1e-3f) {
            if (out.size() == 1) {
                out.front().ring = true;
            } else {
                auto& first = out.front().parts;
                auto& last = out.back().parts;
                last.insert(last.end(), first.begin(), first.end());
                out.erase(out.begin());
            }
        }
        return out;
    }

    // Its corners and ends on the floor, `out` in front of the posts' middles.
    std::vector<Vector2> line(const std::vector<Leg>& sides, const Stretch& s, float out) {

        std::vector<Vector2> points;
        const auto corner = [&](const Leg& a, const Leg& b) {
            const float turn = a.way.x * b.way.x + a.way.y * b.way.y;
            const Vector2 both(a.front.x + b.front.x, a.front.y + b.front.y);
            const float by = out / std::max(1.f + turn, 0.2f);
            points.emplace_back(b.from.x + both.x * by, b.from.y + both.y * by);
        };
        const auto& first = s.parts.front();
        const auto& last = s.parts.back();
        if (s.ring) {// from the middle of its first side
            const auto start = sides[first.side].at(0.5f * first.to, out);
            points.push_back(start);
            for (std::size_t k = 1; k <= s.parts.size(); ++k) corner(sides[s.parts[k - 1].side], sides[s.parts[k % s.parts.size()].side]);
            points.push_back(start);
            return points;
        }
        points.push_back(sides[first.side].at(first.from, out));
        for (std::size_t k = 1; k < s.parts.size(); ++k) corner(sides[s.parts[k - 1].side], sides[s.parts[k].side]);
        points.push_back(sides[last.side].at(last.to, out));
        return points;
    }

    void flange(SolidBuilder& b, const Vector2& at, const Leg& side) {

        b.prism({at.x, 0, at.y}, 0.05f, 0.007f, 28, true);
        // two bolts along the rail, clear of the toe board
        for (const float s : {-0.034f, 0.034f}) industrial::build::anchor(b, {at.x + side.way.x * s, 0.007f, at.y + side.way.y * s}, 0.0095f);
        b.tube({{at.x, 0.006f, at.y}, {at.x, 0.0105f, at.y}, {at.x, 0.0135f, at.y}}, {kTube + 0.006f, kTube + 0.004f, kTube}, 24);// the weld
    }

    struct RailPost {
        Vector2 at;
        const Leg* side;
        bool end;// the rail's own end, bent down to the floor
    };

    std::vector<RailPost> postsOf(const std::vector<Leg>& sides, const Stretch& s, float spacing) {

        std::vector<RailPost> out;
        for (std::size_t k = 0; k < s.parts.size(); ++k) {
            const auto& part = s.parts[k];
            const auto& side = sides[part.side];
            const float length = part.to - part.from, in = std::min(kBesideCorner, length / 3.f);
            const bool starts = k == 0 && !s.ring, ends = k + 1 == s.parts.size() && !s.ring;
            const float a = part.from + (starts ? 0.f : in), b = part.to - (ends ? 0.f : in);
            const int n = std::max(1, static_cast<int>(std::ceil((b - a) / spacing - 1e-3f)));
            for (int j = 0; j <= n; ++j) {
                out.push_back({side.at(a + (b - a) * static_cast<float>(j) / static_cast<float>(n)), &side, (starts && j == 0) || (ends && j == n)});
            }
        }
        return out;
    }

    std::vector<Vector2> buildHandrail(SolidBuilder& steel, const Params& p, const std::vector<Leg>& sides) {

        std::vector<Vector2> posts;
        const float high = p.height, half = kHalfWay * p.height;
        const auto lifted = [](const std::vector<Vector2>& flat, float y) {
            std::vector<Vector3> out;
            for (const auto& v : flat) out.emplace_back(v.x, y, v.y);
            return out;
        };
        for (const auto& s : stretches(sides, p.openings, p.closed)) {
            const auto flat = line(sides, s, 0.f);
            auto top = lifted(flat, high);
            if (!s.ring) {// its ends are bent down to the floor
                auto a = rounded({{flat.front().x, 0.004f, flat.front().y}, top.front(), top[1]}, kBend, 10);
                auto b = rounded({top[top.size() - 2], top.back(), {flat.back().x, 0.004f, flat.back().y}}, kBend, 10);
                std::vector<Vector3> all(a.begin(), a.end() - 1);
                if (top.size() == 2) {
                    // both bends are on one straight part, and each has at most its half
                    b.erase(b.begin());
                } else {
                    auto middle = rounded(top, kCorner);
                    all.insert(all.end(), middle.begin() + 1, middle.end() - 1);
                    b.erase(b.begin());
                }
                all.insert(all.end(), b.begin(), b.end());
                steel.tube(all, {kTube}, 24);
            } else {
                steel.tube(rounded(top, kCorner), {kTube}, 24);
            }
            steel.tube(rounded(lifted(flat, half), kCorner), {kMiddle}, 18);

            for (const auto& post : postsOf(sides, s, p.spacing)) {
                const auto& at = post.at;
                posts.push_back(at);
                flange(steel, at, *post.side);
                if (!post.end) steel.tube({{at.x, 0.004f, at.y}, {at.x, high - 0.4f * kTube, at.y}}, {kTube}, 24);
            }
            if (p.toeBoard) {
                const auto toe = industrial::build::roundedPath(line(sides, s, kTube + kToeThick + 0.0005f), 0.03f, 5);
                steel.sheet(toe, kToeThick, kToeFrom, kToeFrom + kToeHigh);
            }
        }
        return posts;
    }

    constexpr float kGateTube = 0.0165f, kGateGap = 0.03f;// between the posts and the middle of the gate's tubes

    // The frames of an opening and of its gate, whose hinges are the latter's y axis and whose tubes'
    // middles go from there to `wide`.
    struct Gate {
        Matrix4 here, swung;
        float wide;

        Gate(const Leg& side, const Opening& o): here(side.frame(o.at)), wide(o.width - 2 * kGateGap) {
            Matrix4 m;
            if (o.flipped) here.multiply(m.makeScale(-1.f, 1.f, 1.f));
            swung = here;
            swung.multiply(m.makeTranslation(-0.5f * o.width + kGateGap, 0, 0));
            swung.multiply(m.makeRotationY(-std::clamp(o.open, 0.f, 1.f) * 88.f * math::DEG2RAD));
        }
    };

    // A frame of tube on two hinges that swings to the front, and the stop it comes to rest on.
    void buildGate(SolidBuilder& paint, SolidBuilder& steel, const Params& p, const Leg& side, const Opening& o) {

        const Gate gate(side, o);
        const Matrix4& here = gate.here;
        const float edge = 0.5f * o.width, high = p.height, low = kHalfWay * p.height, r = kGateTube;
        steel.frame = here;
        for (const float y : {low + 0.09f, high - 0.09f}) {// clamps round the post
            steel.tube({{-edge - kTube, y - 0.02f, 0}, {-edge - kTube, y + 0.02f, 0}}, {kTube + 0.005f}, 24);
            steel.box({-edge + 0.012f, y, 0}, {0.03f, 0.03f, 0.01f}, 0.0015f);
        }
        const float stop = high - 0.09f;
        steel.tube({{edge + kTube, stop - 0.02f, 0}, {edge + kTube, stop + 0.02f, 0}}, {kTube + 0.005f}, 24);
        steel.box({edge - 0.018f, stop, -0.0195f}, {0.05f, 0.035f, 0.005f}, 0.0015f);

        paint.frame = gate.swung;
        const float wide = gate.wide;
        paint.tube({{0, low, 0}, {0, high, 0}}, {r}, 20);
        // the spring that shuts it
        steel.frame = gate.swung;
        steel.tube({{0, low + 0.15f, 0}, {0, low + 0.30f, 0}}, {r + 0.007f}, 20);
        paint.tube(rounded({{0, high - 0.02f, 0}, {wide, high - 0.02f, 0}, {wide, low + 0.02f, 0}, {0, low + 0.02f, 0}}, 0.09f, 8), {r}, 20);
        paint.frame.identity();
        steel.frame.identity();
    }

    // ----------------------------------------------------------------- barrier

    // Three ribs between two valleys, seen along the beam: x up, z to the front.
    industrial::build::SheetPath beamPath() {

        constexpr float h = 0.5f * kBeamHigh, f = kBeamFront, v = -0.02f;
        return industrial::build::roundedPath({{-h, kBeamBack}, {-h, f}, {-0.092f, f}, {-0.076f, v}, {-0.048f, v}, {-0.032f, f},
                                               {0.032f, f}, {0.048f, v}, {0.076f, v}, {0.092f, f}, {h, f}, {h, kBeamBack}},
                                              0.008f, 4);
    }

    int beams(const Params& p) { return p.height > 2 * kBeamHigh + kBeamLow + 0.12f ? 2 : 1; }

    // How high the beams' middles are.
    std::vector<float> levelsOf(const Params& p) {

        const float low = kBeamLow + 0.5f * kBeamHigh;
        if (beams(p) == 1) return {std::min(low, p.height - 0.5f * kBeamHigh)};
        return {low, p.height - 0.03f - 0.5f * kBeamHigh};
    }

    // Where a barrier's posts are, and what its beams span between their faces.
    struct Barrier {
        struct Post {
            const Leg* side;
            float at;
        };
        struct Span {
            const Leg* side;
            float from, to;
        };
        std::vector<Post> posts;
        std::vector<Span> spans;
    };

    Barrier barrierOf(const Params& p, const std::vector<Leg>& sides) {

        Barrier out;
        constexpr float half = 0.5f * kPost;
        for (std::size_t i = 0; i < sides.size(); ++i) {
            const auto& side = sides[i];
            const auto bays = industrial::build::baysOf(sides, i, p.openings, kPost, p.spacing);
            std::vector<float> at{0.f, side.length};
            for (const auto& b : bays) at.insert(at.end(), {b.from, b.to});
            for (const auto& o : p.openings) {
                if (o.side == static_cast<int>(i)) at.insert(at.end(), {o.at - 0.5f * (o.width + kPost), o.at + 0.5f * (o.width + kPost)});
            }
            std::sort(at.begin(), at.end());
            const bool last = !p.closed && i + 1 == sides.size();
            float before = -1.f;
            for (const float s : at) {
                if (s < before + 1e-3f || (!last && s > side.length - 1e-3f)) continue;
                out.posts.push_back({&side, s});
                before = s;
            }
            const auto& next = sides[(i + 1) % sides.size()];
            const float end = last ? half : industrial::build::reach(half, next.way, side.way);
            for (const auto& b : bays) {
                const float from = b.from + half, to = b.to - (b.to > side.length - 1e-3f ? end : half);
                if (to - from >= 0.05f) out.spans.push_back({&side, from, to});
            }
        }
        return out;
    }

    std::vector<Vector2> buildBarrier(SolidBuilder& paint, SolidBuilder& zinc, const Params& p, const std::vector<Leg>& sides) {

        std::vector<Vector2> posts;
        const float half = 0.5f * kPost;
        const auto beam = beamPath();
        const auto levels = levelsOf(p);

        const auto post = [&](const Leg& side, float s) {
            posts.push_back(side.at(s));
            paint.frame = zinc.frame = side.frame(s);
            paint.bar(industrial::build::rectSection(kPost, kPost, 0.01f, 5), {0, kPlate, 0}, {0, p.height - 0.006f, 0}, {1, 0, 0});
            // a lid with a lower rim
            paint.box({0, p.height - 0.004f, 0}, {kPost + 0.008f, 0.008f, kPost + 0.008f}, 0.003f);
            paint.box({0, p.height + 0.003f, 0}, {kPost - 0.02f, 0.008f, kPost - 0.02f}, 0.0038f);
            paint.box({0, 0.5f * kPlate, 0}, {0.25f, kPlate, 0.25f}, 0.002f);
            for (const float d : {-1.f, 1.f}) {// the weld
                paint.box({0, kPlate, d * half}, {kPost, 0.012f, 0.012f}, 0.005f);
                paint.box({d * half, kPlate, 0}, {0.012f, 0.012f, kPost}, 0.005f, 2);
                for (const float e : {-1.f, 1.f}) industrial::build::anchor(zinc, {d * 0.095f, kPlate, e * 0.095f}, 0.0175f);
            }
        };
        const auto span = [&](const Leg& side, float x0, float x1) {
            for (const float y : levels) {
                // the path's x is up and what it is drawn out along is x
                Matrix4 lie;
                lie.makeBasis({0, 1, 0}, {1, 0, 0}, {0, 0, 1});
                lie.setPosition(0, y, 0);
                Matrix4 m = side.frame();
                paint.frame.multiplyMatrices(m, lie);
                paint.sheet(beam, kBeamSheet, x0 + 0.004f, x1 - 0.004f);
                paint.frame = zinc.frame = m;
                for (const float d : {0.f, 1.f}) {
                    const float x = d > 0.f ? x1 : x0, in = d > 0.f ? -1.f : 1.f;
                    // the plate on the post, and the tongue behind the beam it is bolted to
                    paint.box({x + in * 0.004f, y, -0.004f}, {0.008f, kBeamHigh + 0.03f, 0.09f}, 0.0015f, 1);
                    paint.box({x + in * 0.06f, y, -0.029f}, {0.11f, kBeamHigh - 0.05f, 0.008f}, 0.0015f);
                    for (const float up : {-0.062f, 0.062f}) {
                        for (const float a : {0.045f, 0.09f}) industrial::build::hexBolt(zinc, {x + in * a, y + up, -0.02f}, 0.0125f);
                    }
                }
            }
        };

        const auto places = barrierOf(p, sides);
        for (const auto& each : places.posts) post(*each.side, each.at);
        for (const auto& each : places.spans) span(*each.side, each.from, each.to);
        paint.frame.identity();
        zinc.frame.identity();
        return posts;
    }

    Params bounded(Params p) {

        p.path = industrial::build::tidied(p.path, p.closed);
        if (p.path.size() < 2) p.path = {{0.f, 0.f}, {1.f, 0.f}};
        if (p.path.size() < 3) p.closed = false;
        const bool rail = p.kind == Kind::Handrail;
        p.height = std::clamp(p.height, rail ? 0.6f : kBeamLow + kBeamHigh, 1.5f);
        p.spacing = std::clamp(p.spacing, 0.5f, 4.f);
        for (auto& o : p.openings) {
            o.open = std::clamp(o.open, 0.f, 1.f);
            o.gate = o.gate && rail;
        }
        p.openings = industrial::build::placed(p.openings, industrial::build::sidesOf(p.path, p.closed), thickness(p.kind), rail ? 0.3f : 0.4f);
        return p;
    }

}// namespace

Params Params::barrier(int beams) {

    Params p;
    p.kind = Kind::Barrier;
    p.height = beams > 1 ? 1.1f : 0.45f;
    p.spacing = 2.4f;
    p.color = Color(0xf0b400);
    p.painted = true;
    return p;
}

std::shared_ptr<GuardRail> GuardRail::create() { return create(Params{}); }

std::shared_ptr<GuardRail> GuardRail::create(const Params& params) { return std::shared_ptr<GuardRail>(new GuardRail(params)); }

std::vector<Opening> GuardRail::openings(const Params& params) { return bounded(params).openings; }

GuardRail::GuardRail(const Params& params): params_(bounded(params)) {

    name = "GuardRail";
    const auto sides = industrial::build::sidesOf(params_.path, params_.closed);
    const auto zinc = industrial::build::galvanised();
    const auto body = params_.painted ? industrial::build::wornPaint("rail paint", params_.color, 0.42f) : industrial::build::galvanised(params_.color);

    SolidBuilder steel, bolts;
    steel.uvScale = params_.painted ? industrial::build::paintScale() : Vector2(4.f, 4.f);
    bolts.uvScale.set(4.f, 4.f);
    if (params_.kind == Kind::Barrier) {
        posts_ = buildBarrier(steel, bolts, params_, sides);
        industrial::build::addSolid(*this, "barrier", steel, body);
        industrial::build::addSolid(*this, "bolts", bolts, zinc);
        return;
    }
    SolidBuilder gates;
    posts_ = buildHandrail(steel, params_, sides);
    for (const auto& o : params_.openings) {
        if (o.gate) buildGate(gates, bolts, params_, sides[static_cast<std::size_t>(o.side)], o);
    }
    industrial::build::addSolid(*this, "rail", steel, body);
    industrial::build::addSolid(*this, "gates", gates, industrial::build::finish("gate paint", Color(0xf0b400), 0.42f));
    industrial::build::addSolid(*this, "gate hinges", bolts, zinc);
}

std::vector<ColliderBox> GuardRail::colliders(const Params& params) {

    using industrial::build::solidAt;
    const Params p = bounded(params);
    const auto sides = industrial::build::sidesOf(p.path, p.closed);
    std::vector<ColliderBox> out;

    if (p.kind == Kind::Barrier) {
        const auto places = barrierOf(p, sides);
        for (const auto& post : places.posts) out.push_back(solidAt(post.side->frame(post.at), {0, 0.5f * p.height, 0}, {kPost, p.height, kPost}));
        for (const auto& span : places.spans) {
            for (const float y : levelsOf(p)) {
                out.push_back(solidAt(span.side->frame(), {0.5f * (span.from + span.to), y, 0.5f * (kBeamFront + kBeamBack)},
                                      {span.to - span.from, kBeamHigh, kBeamFront - kBeamBack}));
            }
        }
        return out;
    }

    const auto along = [&](const std::vector<Vector2>& points, float y, float high, float deep) {
        for (std::size_t i = 0; i + 1 < points.size(); ++i) {
            const auto &a = points[i], &b = points[i + 1];
            const Leg leg = industrial::build::sidesOf({a, b}, false).front();
            out.push_back(solidAt(leg.frame(0.5f * leg.length), {0, y, 0}, {leg.length, high, deep}));
        }
    };
    for (const auto& s : stretches(sides, p.openings, p.closed)) {
        const auto middle = line(sides, s, 0.f);
        along(middle, p.height, 2 * kTube, 2 * kTube);
        along(middle, kHalfWay * p.height, 2 * kMiddle, 2 * kMiddle);
        // the board as thick as from the posts' middles to its face
        constexpr float deep = kTube + kToeThick;
        if (p.toeBoard) along(line(sides, s, 0.5f * deep), kToeFrom + 0.5f * kToeHigh, kToeHigh, deep);
        for (const auto& post : postsOf(sides, s, p.spacing)) {
            Matrix4 at = post.side->frame();
            at.setPosition(post.at.x, 0, post.at.y);
            out.push_back(solidAt(at, {0, 0.5f * p.height, 0}, {2 * kTube, p.height, 2 * kTube}));
        }
    }
    for (const auto& o : p.openings) {
        if (!o.gate) continue;
        const Gate gate(sides[static_cast<std::size_t>(o.side)], o);
        const float low = kHalfWay * p.height, high = p.height, d = 2 * kGateTube;
        for (const float x : {0.f, gate.wide}) out.push_back(solidAt(gate.swung, {x, 0.5f * (low + high), 0}, {d, high - low, d}));
        for (const float y : {low + 0.02f, high - 0.02f}) out.push_back(solidAt(gate.swung, {0.5f * gate.wide, y, 0}, {gate.wide, d, d}));
    }
    return out;
}
