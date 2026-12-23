// The skigard of Fence: split poles laid aslant between pairs of stakes, on withies wound round both.

#include "FenceParts.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

using namespace threepp;
using namespace threepp::terrain;
using namespace threepp::terrain::fence;

namespace build = threepp::industrial::build;

namespace {

    constexpr float kInSoil = 0.3f;

    // ------------------------------------------------------------------- poles

    // What is left of a stem of radius 1 split in `parts`: a part of its round, facing x, and the two faces
    // it was split along, with its middle at the origin.
    Section split(int parts) {

        Section out;
        const float half = math::PI / static_cast<float>(parts);
        const int steps = parts == 2 ? 8 : 5;
        for (int i = 0; i <= steps; ++i) {
            const float a = half - 2.f * half * static_cast<float>(i) / static_cast<float>(steps);
            out.normals.emplace_back(std::cos(a), std::sin(a));
            out.points.push_back(out.normals.back());
        }
        const Vector2 heart(0.f, 0.f), edge(std::cos(half), std::sin(half));
        out.points.insert(out.points.end(), {{edge.x, -edge.y}, heart, heart, edge});
        out.normals.insert(out.normals.end(), {{-edge.y, -edge.x}, {-edge.y, -edge.x}, {-edge.y, edge.x}, {-edge.y, edge.x}});
        for (auto& v : out.points) v.x -= 0.5f;
        return out;
    }

    // From one point to another, r0 thick at the first and r1 at the second, and crooked by `bow`. The
    // outline's x is `front`, turned about the pole by `roll`.
    struct Pole {
        const Section& outline;
        Vector3 from, to;
        float r0, r1, bow;
        float roll = 0.f;
        Vector3 front{0.f, 0.f, 1.f};
    };

    void add(SolidBuilder& b, const Pole& pole, math::Rng& rng, const Splash& splash) {

        const Vector3 whole = pole.to - pole.from;
        const float length = whole.length();
        const Vector3 along = whole / length;
        Vector3 x = pole.front - along * pole.front.dot(along), y;
        x.normalize();
        y.crossVectors(along, x);
        const float c = std::cos(pole.roll), s = std::sin(pole.roll);
        const Vector3 u = x * c + y * s, v = y * c - x * s;

        const Color base = b.colour;
        const auto& points = pole.outline.points;
        const std::size_t n = points.size();
        const int stations = std::max(1, static_cast<int>(std::lround(length / 0.4f)));
        const float bowU = rng.nextFloatSpread(2.f * pole.bow), bowV = rng.nextFloatSpread(2.f * pole.bow), wave = rng.nextFloatSpread(pole.bow);
        std::vector<unsigned int> last;
        for (int i = 0; i <= stations; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(stations), r = (pole.r0 + (pole.r1 - pole.r0) * t) * (1.f + rng.nextFloatSpread(0.1f));
            const float arch = 4.f * t * (1.f - t), snake = std::sin(math::TWO_PI * t);
            const Vector3 middle = pole.from + whole * t + u * (bowU * arch + wave * snake) + v * (bowV * arch - wave * snake);
            const auto rim = [&](std::size_t k) { return middle + (u * points[k % n].x + v * points[k % n].y) * r; };

            std::vector<unsigned int> ring;
            float round = 0.f;
            for (std::size_t k = 0; k <= n; ++k) {
                if (k > 0) round += points[k % n].distanceTo(points[k - 1]) * pole.r0;
                const auto& normal = pole.outline.normals[k % n];
                const Vector3 at = rim(k);
                b.colour = splash.on(base, at.y);
                ring.push_back(b.vertex(at, u * normal.x + v * normal.y, t * length, round));
            }
            for (std::size_t k = 0; i > 0 && k < n; ++k) {
                if (points[k].distanceTo(points[(k + 1) % n]) > 1e-6f) b.quad(last[k], last[k + 1], ring[k + 1], ring[k]);
            }
            last = std::move(ring);

            if (i > 0 && i < stations) continue;
            std::vector<unsigned int> cap;
            for (std::size_t k = 0; k < n; ++k) {
                if (points[k].distanceTo(points[(k + 1) % n]) < 1e-6f) continue;
                const Vector3 at = rim(k);
                const Color dark = splash.on(base, at.y);
                b.colour = Color(dark.r * 0.8f, dark.g * 0.78f, dark.b * 0.75f);
                cap.push_back(b.vertex(at, i == 0 ? along * -1.f : along, 0.05f * points[k].x, 0.05f * points[k].y));
            }
            for (std::size_t k = 1; k + 1 < cap.size(); ++k) b.triangle(cap[0], cap[k], cap[k + 1]);
        }
        b.colour = base;
    }

    // Turned about itself with its round side to the front or its split one, more or less.
    float rolled(math::Rng& rng, float spread) {

        const float half = rng.nextFloat() < 0.5f ? 0.f : math::PI;
        return half + rng.nextFloatSpread(spread);
    }

    // ------------------------------------------------------------------ withies

    constexpr float kWithy = 0.0055f;

    // Wound `turns` times round two poles that go along `axis`, whose middles are given with their radii.
    void lash(SolidBuilder& b, const Vector3& c0, float r0, const Vector3& c1, float r1, const Vector3& axis, int turns) {

        const float apart = c0.distanceTo(c1);
        const Vector3 e = (c1 - c0) / apart;
        Vector3 f;
        f.crossVectors(axis, e);
        std::vector<Vector3> path;
        constexpr int steps = 18;
        for (int k = 0; k <= turns * steps; ++k) {
            const float turn = static_cast<float>(k) / static_cast<float>(steps), a = math::TWO_PI * turn;
            const bool second = std::cos(a) * apart + r1 - r0 > 0.f;
            path.push_back((second ? c1 : c0) + (e * std::cos(a) + f * std::sin(a)) * ((second ? r1 : r0) + 0.8f * kWithy) +
                           axis * (1.9f * kWithy * (turn - 0.5f * static_cast<float>(turns))));
        }
        path.push_back(path.back() + f * 0.035f + axis * 0.012f);
        b.tube(path, {kWithy}, 6);
    }

    // ---------------------------------------------------------------- roundpole

    class Roundpole: public Wooden {

        static constexpr float kPost = 0.15f;
        static constexpr float kSlope = 0.31f; // upwards for each metre along
        static constexpr float kApart = 0.137f;// from one pole to the next, upwards
        static constexpr float kRoom = 0.036f; // from the middle to the stakes on either side
        static constexpr float kStile = 0.034f;
        static constexpr float kDeep = 0.04f;// about half a pole, from the middle

    public:
        using Wooden::Wooden;

        [[nodiscard]] float post(bool stout) const override { return stout ? kPost : 0.06f; }

        // The leaf turns about its own stile.
        [[nodiscard]] Hang hang() const override { return {0.035f, 0.035f + kStile, 0.f, 0.11f}; }

        // The stakes come with the poles between them.
        void addPost(Parts& parts, const Post& post) override {

            if (high(post) == 0.f) return;
            next(parts.body);
            const float top = high(post) + rng.nextFloatSpread(0.08f);
            const float x = rng.nextFloatSpread(0.02f), z = rng.nextFloatSpread(0.02f);
            add(parts.body, {trunk_, {0.f, -kInSoil, 0.f}, {x, top, z}, 0.5f * kPost, 0.46f * kPost, 0.006f}, rng, splash());
        }

        void addRun(Parts& parts, const Run& run) override {

            auto& b = parts.body;
            const auto edge = [&](bool last) {// against the post, or past the stakes that end the fence
                const auto& e = last ? run.to : run.from;
                const float way = last ? 1.f : -1.f;
                return e.place == Place::End ? (last ? run.posts.back() : run.posts.front()) + way * rng.nextFloat(0.12f, 0.4f) : e.face + way * 0.012f;
            };

            // Each pole lies `kApart` over the one before it, from the ground to the top or from post to post.
            struct Laid {
                float x0, x1, y0;
                [[nodiscard]] float at(float x) const { return y0 + (x - x0) * kSlope; }
            };
            std::vector<Laid> laid;
            constexpr float foot = 0.035f;
            const float top = p.height - 0.03f;
            for (float s = run.posts.front() - (top - foot) / kSlope - 0.5f; s < run.posts.back() + 0.4f; s += kApart / kSlope) {
                const float start = s + rng.nextFloatSpread(0.07f), high = top - rng.nextFloat(0.f, 0.09f);
                const float from = edge(false), to = edge(true), x0 = std::max(start, from), x1 = std::min(start + (high - foot) / kSlope, to);
                const int kind = rng.nextInt(0, 6);
                const float r = kind == 0 ? rng.nextFloat(0.028f, 0.033f) : kind == 1 ? rng.nextFloat(0.043f, 0.05f) : rng.nextFloat(0.054f, 0.063f);
                const float roll = rolled(rng, 0.35f), bow = rng.nextFloat(0.006f, 0.014f);
                if (x1 - x0 < std::min(0.5f, 0.8f * (to - from))) continue;
                const Laid pole{x0, x1, foot + (x0 - start) * kSlope};
                next(b);
                add(b, {kind == 0 ? stem_ : kind == 1 ? half_ : quarter_, {x0, pole.y0, 0.f}, {x1, pole.at(x1), 0.f}, r, 0.72f * r, bow, roll}, rng, splash());
                laid.push_back(pole);
            }

            const auto hold = [&](float x) {
                std::vector<float> levels;
                for (const auto& pole : laid) {
                    if (x > pole.x0 && x < pole.x1) levels.push_back(pole.at(x));
                }
                std::sort(levels.begin(), levels.end());
                stakes(b, x, levels);
            };
            for (const auto& [x, fixed] : stakesOf(run)) hold(x + (fixed ? 0.f : rng.nextFloatSpread(0.06f)));
        }

        void addLeaf(Parts& parts, const Leaf& leaf) override {

            auto& b = parts.body;
            const Vector3 alongX(1.f, 0.f, 0.f), up(0.f, 1.f, 0.f);
            const float w = leaf.width, top = p.height - 0.02f;
            for (const bool far : {false, true}) {
                next(b);
                const float x = far ? w - kStile : kStile;
                add(b, {stem_, {x, far ? 0.09f : 0.05f, 0.f}, {x, top + rng.nextFloat(0.f, 0.05f), 0.f}, kStile, 0.9f * kStile, 0.002f}, rng, splash());
            }
            // Poles through the stiles.
            const auto levels = levelsOfLeaf();
            for (const float y : levels) {
                next(b);
                const float r = rng.nextFloat(0.045f, 0.05f), roll = rolled(rng, 0.3f);
                add(b, {quarter_, {-0.012f, y, 0.f}, {w + 0.012f, y + rng.nextFloatSpread(0.016f), 0.f}, r, 0.85f * r, 0.004f, roll}, rng, splash());
            }
            // From the hinges' side at the bottom to the other at the top, on the back, where it passes behind the
            // post when the leaf is open.
            const Vector3 from(kStile + 0.1f, levels.front() - 0.05f, -0.052f), to(w - kStile - 0.02f, levels.back() + 0.05f, -0.052f);
            next(b);
            add(b, {quarter_, from, to, 0.04f, 0.036f, 0.003f, math::PI}, rng, splash());
            withies(b);
            for (const float y : {levels.front(), levels.back()}) {
                const Vector3 cross = from + (to - from) * ((y - from.y) / (to.y - from.y));
                lash(b, {cross.x, y, 0.f}, 0.03f, cross, 0.022f, alongX, 3);
            }

            const float middle = latchAt();
            if (leaf.latch) {
                const auto [in, out] = loose(leaf);
                withies(b);
                for (const float t : {0.18f, 0.62f}) {
                    const Vector3 at = in + (out - in) * t;
                    lash(b, {at.x, middle, 0.f}, 0.032f, at, 0.021f, alongX, 2);
                }
            }
            if (leaf.bolt) {
                // A stake through two withies, stuck in the ground.
                const float x = w - 0.14f, z = 0.056f;
                next(b);
                add(b, {stem_, {x, -0.1f, z}, {x, middle + 0.12f, z}, 0.018f, 0.018f, 0.001f}, rng, splash());
                withies(b);
                for (const float y : {levels.front(), middle}) lash(b, {x, y, 0.f}, 0.03f, {x, y, z}, 0.02f, up, 2);
            }
        }

        void addLatch(Parts& parts, const Leaf& leaf) override {

            const auto [in, out] = loose(leaf);
            next(parts.body);
            add(parts.body, {stem_, in, out, 0.019f, 0.016f, 0.002f}, rng, splash());
        }

        [[nodiscard]] Draw draw(const Leaf& leaf) const override {

            const auto [in, out] = loose(leaf);
            return {(in - out).normalize() * 0.185f};
        }

        // One withy round the post and the stile, twice, and a stone for the stile to turn on.
        void addHinges(Parts& parts) override {

            auto& b = parts.body;
            withies(b);
            const auto levels = levelsOfLeaf();// between the lowest poles, and over the highest one
            for (const float y : {0.5f * (levels[0] + levels[1]), p.height - 0.06f}) {
                lash(b, {-0.5f * kPost, y, 0.f}, 0.485f * kPost, {hang().x, y, 0.f}, kStile, {0.f, 1.f, 0.f}, 3);
            }
            b.uvScale.set(0.05f, 0.05f);// too little of the wood's texture to show
            b.colour = Color(0.2f, 0.2f, 0.19f);
            b.frame = b.frame * moved(hang().x, 0.f, 0.f);
            turned(b, {{0.115f, -0.05f}, {0.12f, 0.02f}, {0.1f, 0.045f}, {0.05f, 0.052f}, {0.f, 0.05f}}, 9);
        }

        void addCatch(Parts&) override {}

        [[nodiscard]] float high(const Post& post) const override {

            return post.place == Place::Gate ? p.height + 0.22f : post.place == Place::Corner ? p.height + 0.12f : 0.f;
        }

        [[nodiscard]] std::vector<Solid> solids(const Run& run) const override {

            // The poles go on past the stakes at an end.
            const float x0 = run.posts.front() - (run.from.place == Place::End ? 0.26f : 0.f);
            const float x1 = run.posts.back() + (run.to.place == Place::End ? 0.26f : 0.f);
            std::vector<Solid> out{{{x0, 0.f, -kDeep}, {x1, p.height - 0.03f, kDeep}}};
            for (const auto& [x, fixed] : stakesOf(run)) out.push_back({{x - 0.045f, 0.f, -kRoom - 0.06f}, {x + 0.045f, p.height + 0.15f, kRoom + 0.06f}});
            return out;
        }

        [[nodiscard]] std::vector<Solid> solids(const Leaf& leaf) const override {

            return {{{0.f, 0.07f, -0.052f - 0.5f * kDeep}, {leaf.width, p.height, kDeep}}};
        }

    private:
        const Section trunk_ = build::roundSection(1.f, 24), stem_ = build::roundSection(1.f, 12), half_ = split(2), quarter_ = split(4);

        // Where the pairs of stakes along a run are, and whether they stay there or are moved a little. Beside
        // a post they hold the poles that end at it.
        [[nodiscard]] static std::vector<std::pair<float, bool>> stakesOf(const Run& run) {

            std::vector<std::pair<float, bool>> out;
            const std::size_t last = run.bays();
            for (std::size_t k = 0; k <= last; ++k) {
                const auto& end = k == 0 ? run.from : run.to;
                const float bay = k == 0 ? run.posts[1] - end.face : end.face - run.posts[last - 1];
                if ((k > 0 && k < last) || end.place == Place::End) out.emplace_back(run.posts[k], false);
                else if (bay > 0.45f) out.emplace_back(end.face + (k == 0 ? 0.12f : -0.12f), true);
            }
            return out;
        }

        // How high a leaf's poles are.
        [[nodiscard]] std::vector<float> levelsOfLeaf() const {

            const float low = 0.2f, high = p.height - 0.12f;
            const int n = std::max(3, static_cast<int>(std::lround((high - low) / 0.17f)) + 1);
            std::vector<float> out;
            for (int i = 0; i < n; ++i) out.push_back(low + (high - low) * static_cast<float>(i) / static_cast<float>(n - 1));
            return out;
        }

        // Not at the highest or the lowest pole, where the brace is tied.
        [[nodiscard]] float latchAt() const {

            const auto levels = levelsOfLeaf();
            return atHand({levels.begin() + 1, levels.end() - 1}, 0.75f);
        }

        // From where to where the pole goes that is pushed out in front of the post, or of the other leaf.
        [[nodiscard]] std::pair<Vector3, Vector3> loose(const Leaf& leaf) const {

            const float w = leaf.width, y = latchAt();
            return {{w - 0.52f * std::min(1.f, w), y, 0.05f}, {w + hang().gap + 0.13f, y + 0.004f, 0.108f}};
        }

        // What is built next is one.
        void withies(SolidBuilder& b) {

            next(b);
            b.colour = Color(b.colour.r * 0.52f, b.colour.g * 0.45f, b.colour.b * 0.38f);
        }

        // A pair of them about x, one on either side of the poles, which cross it at `levels`, and the
        // withies that three of the poles rest on.
        void stakes(SolidBuilder& b, float x, const std::vector<float>& levels) {

            const float r[2] = {rng.nextFloat(0.029f, 0.034f), rng.nextFloat(0.021f, 0.026f)};
            const float high[2] = {p.height + rng.nextFloat(0.16f, 0.48f), p.height + rng.nextFloat(-0.04f, 0.2f)};
            const float front = rng.nextFloat() < 0.5f ? 1.f : -1.f, lean = rng.nextFloatSpread(0.05f);
            const float z[2] = {front * (kRoom + r[0]), -front * (kRoom + r[1])};
            for (int i = 0; i < 2; ++i) {
                next(b);
                const float to = x + lean + rng.nextFloatSpread(0.02f), out = z[i] * (1.f + rng.nextFloat(0.f, 0.15f));
                add(b, {stem_, {x - 0.3f * lean, -kInSoil, z[i]}, {to, high[i], out}, 1.05f * r[i], 0.78f * r[i], 0.005f}, rng, splash());
            }

            withies(b);
            std::size_t before = 0;// the pole that rests on the last one
            for (const float wanted : {0.3f, 0.62f, 0.94f}) {
                std::size_t best = 0;
                for (std::size_t k = 1; k < levels.size(); ++k) {
                    if (levels[k] - levels[k - 1] < 0.1f) continue;// no room between them
                    if (best == 0 || std::abs(levels[k] - wanted * p.height) < std::abs(levels[best] - wanted * p.height)) best = k;
                }
                if (best == before) continue;
                before = best;
                eight(b, {x + 0.35f * lean, levels[best] - 0.052f, 0.f}, z, r);
            }
        }

        // Twice round both stakes, crossing between them.
        static void eight(SolidBuilder& b, const Vector3& at, const float (&z)[2], const float (&r)[2]) {

            constexpr int steps = 22, turns = 2;
            std::vector<Vector3> path;
            for (int k = 0; k <= turns * steps; ++k) {
                const float turn = static_cast<float>(k) / static_cast<float>(steps), a = math::TWO_PI * turn, c = std::cos(a);
                const int i = c * z[0] > 0.f ? 0 : 1;
                const float out = std::abs(z[i]) + r[i] + kWithy, dx = (r[i] + 1.6f * kWithy) * std::sin(2.f * a);
                path.push_back(at + Vector3(dx, dx * kSlope + 2.f * kWithy * (turn - 0.5f * turns), c * out));
            }
            path.push_back(path.back() + Vector3(0.035f, 0.012f, 0.f));
            b.tube(path, {kWithy}, 6);
        }
    };

}// namespace

std::unique_ptr<Maker> fence::makeRoundpole(const Fence::Params& params) { return std::make_unique<Roundpole>(params); }
