// The sawn wooden styles of Fence: pickets, close boards and the rails of a paddock.

#include "FenceParts.hpp"

#include "../industrial/Woodwork.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

using namespace threepp;
using namespace threepp::terrain;
using namespace threepp::terrain::fence;

namespace build = threepp::industrial::build;

namespace {

    using Top = Fence::Top;

    constexpr float kInSoil = 0.3f;// how far the posts go into it

    Color mixed(const Color& a, const Color& b, float t) {

        return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
    }

    // ---------------------------------------------------------------- fittings

    // y away from a front, for what is turned.
    Matrix4 onFront(const Vector3& at) {

        Matrix4 m;
        m.makeBasis({1.f, 0.f, 0.f}, {0.f, 0.f, 1.f}, {0.f, -1.f, 0.f});
        m.setPosition(at);
        return m;
    }

    // A round head on a face at `at`, standing out along z by `out`.
    void screw(SolidBuilder& b, const Vector3& at, float out, float radius = 0.0045f) {

        const Vector3 step(0.f, 0.f, out);
        b.tube({at, at + step * 0.6f, at + step}, {radius, radius * 0.95f, radius * 0.55f}, 10);
    }

    // The leaf's half of a strap hinge on the back of a rail, whose face is at z: the strap tapers from
    // the pin along the rail.
    void strap(SolidBuilder& b, const Hang& hang, float y, float z, float length) {

        const float pin = hang.x - hang.gap;
        plank(b, {{pin, y - 0.02f}, {length - 0.012f, y - 0.011f}, {length, y - 0.004f}, {length, y + 0.004f}, {length - 0.012f, y + 0.011f}, {pin, y + 0.02f}},
              z - 0.004f, z, 0.0012f);
        for (const float t : {0.2f, 0.55f, 0.9f}) screw(b, {t * length, y, z - 0.004f}, -0.0025f);
        b.tube({{pin, y - 0.02f, hang.z}, {pin, y + 0.02f, hang.z}}, {0.0075f}, 14);
    }

    // The post's half: a plate on its back, whose face is at z, and the ends of the barrel.
    void hingePlate(SolidBuilder& b, const Hang& hang, float y, float z) {

        plank(b, upright(0.5f * (hang.x - 0.036f), hang.x + 0.036f, y - 0.062f, y + 0.062f), z - 0.004f, z, 0.0012f);
        for (const float up : {-0.045f, 0.045f}) screw(b, {-0.02f, y + up, z - 0.004f}, -0.0025f);
        for (const float s : {-1.f, 1.f}) b.tube({{hang.x, y + s * 0.021f, hang.z}, {hang.x, y + s * 0.042f, hang.z}}, {0.0075f}, 14);
    }

    // A bar on the leaf's back at height y that runs out behind the latch post, whose back is at `post`.
    void bar(SolidBuilder& b, float width, float gap, float y, float post) {

        b.tube({{width - 0.11f, y, post - 0.012f}, {width + gap + 0.032f, y, post - 0.012f}}, {0.0055f}, 12);
    }

    // What it slides in.
    void barGuides(SolidBuilder& b, float width, float y, float back, float post) {

        const float z = post - 0.021f;
        for (const float x : {width - 0.095f, width - 0.03f}) b.box({x, y, 0.5f * (back + z)}, {0.012f, 0.028f, back - z}, 0.002f, 1);
    }

    void knob(SolidBuilder& b, const Vector3& at) {

        const Matrix4 was = b.frame;
        b.frame = was * onFront(at);
        auto profile = ball(0.032f, 0.016f, 0.007f);
        profile.insert(profile.begin(), {{0.014f, 0.f}, {0.014f, 0.003f}, {0.007f, 0.004f}});
        turned(b, profile, 20);
        b.frame = was;
    }

    // A ring that turns the latch, on its plate on the front of a leaf at `at`.
    void ringHandle(SolidBuilder& b, const Vector3& at) {

        plank(b, upright(at.x, 0.046f, at.y - 0.06f, at.y + 0.06f), at.z, at.z + 0.004f, 0.0015f);
        for (const float y : {-0.047f, 0.047f}) screw(b, {at.x, at.y + y, at.z + 0.004f}, 0.0025f);
        const Matrix4 was = b.frame;
        b.frame = was * onFront({at.x, at.y + 0.012f, at.z + 0.004f});
        turned(b, {{0.012f, 0.f}, {0.012f, 0.012f}, {0.009f, 0.017f}, {0.f, 0.018f}}, 18);
        b.frame = was;
        std::vector<Vector3> ring;// hanging from the boss
        for (int k = 0; k <= 28; ++k) {
            const float a = math::TWO_PI * static_cast<float>(k) / 28.f;
            ring.emplace_back(at.x + 0.031f * std::sin(a), at.y - 0.019f + 0.031f * std::cos(a), at.z + 0.012f - 0.003f * std::cos(a));
        }
        b.tube(ring, {0.0042f}, 10);
    }

    // The hook the bar rests in, on the back, at `back`, of a post or of another leaf.
    void hook(SolidBuilder& b, float y, float post, float back) {

        plank(b, upright(-0.024f, 0.034f, y - 0.034f, y + 0.034f), post - 0.004f, back, 0.0012f);
        b.box({-0.024f, y - 0.011f, post - 0.012f}, {0.016f, 0.008f, 0.02f}, 0.0015f);
        b.box({-0.024f, y + 0.002f, post - 0.022f}, {0.016f, 0.034f, 0.005f}, 0.0015f, 1);
    }

    // The brace of a leaf between two of its rails: from the hinges' side at the bottom up to the free
    // one, where it carries the weight down to the lower hinge.
    void brace(SolidBuilder& b, float x0, float x1, float y0, float y1, float wide, float z0, float z1, const Splash& splash) {

        float cut = wide;// along the rails, of its slanted end
        for (int k = 0; k < 4; ++k) cut = wide * std::hypot(x1 - x0 - cut, y1 - y0) / (y1 - y0);
        const float dx = x1 - x0 - cut, dy = y1 - y0, length = std::hypot(dx, dy);
        plank(b, {{x0, y0}, {x0 + cut, y0}, {x1, y1}, {x1 - cut, y1}}, z0, z1, 0.003f, splash, {dx / length, dy / length});
    }

    // A flat board and a pyramid on a square post that ends at `top`.
    void cap(SolidBuilder& b, float post, float top) {

        b.box({0.f, top + 0.009f, 0.f}, {post + 0.026f, 0.018f, post + 0.026f}, 0.004f);
        pyramid(b, {0.f, top + 0.018f, 0.f}, 0.5f * post + 0.009f, 0.034f);
    }

    // ------------------------------------------------------------------ picket

    class Picket: public Wooden {

        static constexpr float kPost = 0.09f;
        static constexpr float kPale = 0.07f, kPaleDeep = 0.021f, kApart = 0.045f, kFoot = 0.06f;
        static constexpr float kRailHigh = 0.073f, kRailDeep = 0.036f;
        // The rails' back is nearly flush with the posts', and the pales are on their front.
        static constexpr float kBack = -0.042f, kFace = kBack + kRailDeep;

    public:
        using Wooden::Wooden;

        [[nodiscard]] float post(bool) const override { return kPost; }

        [[nodiscard]] Hang hang() const override { return {0.012f, 0.006f, -0.5f * kPost - 0.0075f, 0.5f * kPost}; }

        void addPost(Parts& parts, const Post& post) override {

            auto& b = parts.body;
            const float top = high(post);
            next(b);
            plank(b, upright(0.f, kPost, -kInSoil, top), -0.5f * kPost, 0.5f * kPost, 0.004f, splash());
            next(b);
            cap(b, kPost, top);
        }

        void addRun(Parts& parts, const Run& run) override {

            for (std::size_t k = 0; k < run.bays(); ++k) {
                for (const float y : levels()) rail(parts.body, run.railFrom(k, kPost), run.railTo(k, kPost), y);
                pales(parts.body, run.begin(k, kPost), run.end(k, kPost), false);
            }
        }

        void addLeaf(Parts& parts, const Leaf& leaf) override {

            auto& b = parts.body;
            const float w = leaf.width;
            const auto at = levels();
            for (const float y : at) rail(b, 0.f, w, y);
            for (std::size_t k = 0; k + 1 < at.size(); ++k) {
                next(b);
                brace(b, 0.02f, w - 0.02f, at[k] + 0.5f * kRailHigh, at[k + 1] - 0.5f * kRailHigh, 0.07f, kBack + 0.003f, kFace, splash());
            }
            pales(b, 0.f, w, true);

            for (const float y : {at.front(), at.back()}) strap(parts.iron, hang(), y, kBack, std::min(0.3f, 0.45f * w));
            const float y = atHand(at);
            if (leaf.latch) {
                barGuides(parts.iron, w, y, kBack, -0.5f * kPost);
                knob(parts.iron, {w - 0.5f * kPale, y, kFace + kPaleDeep});
            }
            if (leaf.bolt) {
                dropBolt(parts.iron, w - 0.075f, at.front(), y - 0.12f, kBack);
                parts.in(moved(w, 0.f, 0.f), [&] { hook(parts.iron, y, -0.5f * kPost, kBack); });
            }
        }

        void addLatch(Parts& parts, const Leaf& leaf) override { bar(parts.iron, leaf.width, hang().gap, atHand(levels()), -0.5f * kPost); }

        [[nodiscard]] Draw draw(const Leaf&) const override { return {{-0.045f, 0.f, 0.f}}; }

        void addHinges(Parts& parts) override {

            const auto at = levels();
            for (const float y : {at.front(), at.back()}) hingePlate(parts.iron, hang(), y, -0.5f * kPost);
        }

        void addCatch(Parts& parts) override { hook(parts.iron, atHand(levels()), -0.5f * kPost, -0.5f * kPost); }

        [[nodiscard]] float high(const Post&) const override { return p.height + 0.03f; }

        [[nodiscard]] std::vector<Solid> solids(const Run& run) const override { return {solid(run.posts.front(), run.posts.back())}; }

        [[nodiscard]] std::vector<Solid> solids(const Leaf& leaf) const override { return {solid(0.f, leaf.width)}; }

    private:
        // How high the rails' middles are.
        [[nodiscard]] std::vector<float> levels() const {

            const float in = std::min(0.2f, 0.24f * p.height);
            if (p.height > 1.35f) return {in, 0.5f * p.height, p.height - in};
            return {in, p.height - in};
        }

        void rail(SolidBuilder& b, float x0, float x1, float y) {

            next(b);
            lengthwise(b, shifted(build::rectSection(kRailDeep, kRailHigh, 0.003f), kBack + 0.5f * kRailDeep, y), x0, x1, 0.f, 0.f, splash());
        }

        [[nodiscard]] std::vector<Vector2> outline(float x) const {

            constexpr float a = 0.5f * kPale;
            const float h = p.height;
            if (p.top == Top::Flat) return upright(x, kPale, kFoot, h);
            std::vector<Vector2> out{{x - a, kFoot}, {x + a, kFoot}};
            if (p.top == Top::Pointed) {
                out.insert(out.end(), {{x + a, h - 0.05f}, {x, h}, {x - a, h - 0.05f}});
            } else {
                for (int k = 0; k <= 10; ++k) {
                    const float turn = math::PI * static_cast<float>(k) / 10.f;
                    out.emplace_back(x + a * std::cos(turn), h - a + a * std::sin(turn));
                }
            }
            return out;
        }

        // The rails and the pales on them.
        [[nodiscard]] Solid solid(float x0, float x1) const { return {{x0, kFoot, kBack}, {x1, p.height, kFace + kPaleDeep}}; }

        // Pales from x0 to x1: with a gap beside the posts, or on a leaf right out to its edges.
        void pales(SolidBuilder& b, float x0, float x1, bool leaf) {

            const float w = x1 - x0;
            if (w < kPale) return;
            const int n = std::max(leaf ? 2 : 1, static_cast<int>(std::lround((w + (leaf ? kApart : -kApart)) / (kPale + kApart))));
            const float gap = (w - static_cast<float>(n) * kPale) / static_cast<float>(leaf ? n - 1 : n + 1);
            for (int i = 0; i < n; ++i) {
                next(b);
                plank(b, outline(x0 + (leaf ? 0.f : gap) + 0.5f * kPale + static_cast<float>(i) * (kPale + gap)), kFace, kFace + kPaleDeep, 0.003f, splash());
            }
        }
    };

    // ------------------------------------------------------------------- board

    class Board: public Wooden {

        static constexpr float kPost = 0.098f;
        // Boards with a space between them, and narrower ones over the spaces.
        static constexpr float kUnder = 0.145f, kApart = 0.07f, kOver = 0.12f, kThick = 0.019f, kFoot = 0.05f;
        static constexpr float kRailHigh = 0.098f, kRailDeep = 0.036f, kCoping = 0.06f, kCopingHigh = 0.038f;// half the coping's width
        static constexpr float kBack = -0.04f, kFace = kBack + kRailDeep;
        static constexpr float kTurned = 0.075f;// how much higher a post is with a gate and a run round a corner

    public:
        using Wooden::Wooden;

        [[nodiscard]] float post(bool) const override { return kPost; }

        [[nodiscard]] Hang hang() const override { return {0.012f, 0.006f, -0.5f * kPost - 0.0075f, kCoping}; }

        void addPost(Parts& parts, const Post& post) override {

            const float top = p.height + (post.turn ? kTurned : 0.f);// the copings end against one that is higher
            next(parts.body);
            plank(parts.body, upright(0.f, kPost, -kInSoil, top), -0.5f * kPost, 0.5f * kPost, 0.004f, splash());
            if (post.alone) coping(parts.body, -0.5f * kPost, 0.5f * kPost);
            if (post.turn) {
                next(parts.body);
                cap(parts.body, kPost, top);
            }
        }

        void addRun(Parts& parts, const Run& run) override {

            const std::size_t n = run.bays();
            const auto [first, firstCut] = tip(run, false);
            const auto [last, lastCut] = tip(run, true);
            for (std::size_t k = 0; k < n; ++k) {
                for (const float y : levels()) rail(parts.body, run.railFrom(k, kPost), run.railTo(k, kPost), y);
                boards(parts.body, run.begin(k, kPost), run.end(k, kPost));
                coping(parts.body, k == 0 ? first : run.posts[k] + 0.001f, k + 1 == n ? last : run.posts[k + 1] - 0.001f,
                       k == 0 ? firstCut : 0.f, k + 1 == n ? lastCut : 0.f);
            }
        }

        void addLeaf(Parts& parts, const Leaf& leaf) override {

            auto& b = parts.body;
            const float w = leaf.width;
            const auto at = levels();
            for (const float y : at) rail(b, 0.f, w, y);
            for (std::size_t k = 0; k + 1 < at.size(); ++k) {
                next(b);
                brace(b, 0.03f, w - 0.03f, at[k] + 0.5f * kRailHigh, at[k + 1] - 0.5f * kRailHigh, 0.095f, kBack + 0.003f, kFace, splash());
            }
            boards(b, 0.f, w);
            coping(b, 0.f, w);

            const float y = atHand(at);
            for (const float level : at) strap(parts.iron, hang(), level, kBack, std::min(0.42f, 0.5f * w));
            if (leaf.latch) {
                barGuides(parts.iron, w, y, kBack, -0.5f * kPost);
                ringHandle(parts.iron, {w - 0.06f, y, kFace + kThick});
            }
            if (leaf.bolt) {
                dropBolt(parts.iron, w - 0.1f, at.front(), std::max(at.front() + 0.1f, y - 0.2f), kBack);
                parts.in(moved(w, 0.f, 0.f), [&] { hook(parts.iron, y, -0.5f * kPost, kBack); });
                // over the gap between the leaves, on this one, which opens last
                next(b);
                plank(b, upright(w + 0.5f * hang().gap, 0.06f, kFoot, p.height - 0.005f), kFace + kThick, kFace + 2.f * kThick, 0.002f, splash());
            }
        }

        void addLatch(Parts& parts, const Leaf& leaf) override { bar(parts.iron, leaf.width, hang().gap, atHand(levels()), -0.5f * kPost); }

        [[nodiscard]] Draw draw(const Leaf&) const override { return {{-0.045f, 0.f, 0.f}}; }

        void addHinges(Parts& parts) override {

            for (const float y : levels()) hingePlate(parts.iron, hang(), y, -0.5f * kPost);
            stop(parts.body);
        }

        void addCatch(Parts& parts) override {

            hook(parts.iron, atHand(levels()), -0.5f * kPost, -0.5f * kPost);
            stop(parts.body);
        }

        [[nodiscard]] float high(const Post& post) const override { return p.height + (post.turn ? kTurned : kCopingHigh); }

        [[nodiscard]] std::vector<Solid> solids(const Run& run) const override {

            return filled(run.posts.front(), run.posts.back(), tip(run, false).first, tip(run, true).first);
        }

        [[nodiscard]] std::vector<Solid> solids(const Leaf& leaf) const override { return filled(0.f, leaf.width, 0.f, leaf.width); }

    private:
        [[nodiscard]] std::vector<float> levels() const {

            const float low = std::min(0.22f, 0.2f * p.height), high = p.height - low;
            if (p.height < 1.3f) return {low, high};
            return {low, 0.5f * (low + high), high};
        }

        // Where a run's coping ends, and its cut. Against a post that is turned it goes farther in, up to the middle.
        [[nodiscard]] static std::pair<float, float> tip(const Run& run, bool last) {

            const auto& e = last ? run.to : run.from;
            if (!e.gate) return {run.tip(last, 0.02f), e.cut};
            const float out = 0.5f * kPost * (1.f - std::abs(std::sin(4.f * std::atan(e.cut))));
            return {last ? run.posts.back() - out : run.posts.front() + out, 0.f};
        }

        // The rails and the boards on them, and the coping from `from` to `to`.
        [[nodiscard]] std::vector<Solid> filled(float x0, float x1, float from, float to) const {

            return {{{x0, kFoot, kBack}, {x1, p.height, kFace + 2.f * kThick}}, {{from, p.height, -kCoping}, {to, p.height + kCopingHigh, kCoping}}};
        }

        // A batten on the post, in front of the leaf's edge and under its coping, that covers the gap beside it.
        void stop(SolidBuilder& b) {

            next(b);
            plank(b, upright(0.0135f, 0.027f, kFoot, p.height - 0.005f), kFace + 2.f * kThick + 0.002f, 0.5f * kPost, 0.002f, splash());
        }

        void rail(SolidBuilder& b, float x0, float x1, float y) {

            next(b);
            lengthwise(b, shifted(build::rectSection(kRailDeep, kRailHigh, 0.003f), kBack + 0.5f * kRailDeep, y), x0, x1, 0.f, 0.f, splash());
        }

        void boards(SolidBuilder& b, float x0, float x1) {

            const float w = x1 - x0;
            if (w < 0.01f) return;
            const int n = std::max(1, static_cast<int>(std::lround((w + kApart) / (kUnder + kApart))));
            const float s = w / (static_cast<float>(n) * (kUnder + kApart) - kApart), pitch = s * (kUnder + kApart);
            for (const bool over : {false, true}) {
                for (int i = 0; i < n - (over ? 1 : 0); ++i) {
                    next(b);
                    const float x = x0 + 0.5f * s * kUnder + (static_cast<float>(i) + (over ? 0.5f : 0.f)) * pitch, z = kFace + (over ? kThick : 0.f);
                    plank(b, upright(x, s * (over ? kOver : kUnder), kFoot, p.height), z, z + kThick, 0.002f, splash());
                }
            }
        }

        // A roof of two slopes over the boards' and the posts' ends.
        void coping(SolidBuilder& b, float x0, float x1, float cut0 = 0.f, float cut1 = 0.f) {

            constexpr float half = kCoping, e = 0.0015f;
            next(b);
            lengthwise(b, shifted(build::section({{-half, 0.018f, e}, {0.f, kCopingHigh, 0.004f}, {half, 0.018f, e}, {half, 0.f, e}, {-half, 0.f, e}}), 0.f, p.height), x0, x1, cut0, cut1);
        }
    };

    // ------------------------------------------------------------------- ranch

    class Ranch: public Wooden {

        static constexpr float kPost = 0.1f, kFront = 0.5f * kPost;
        static constexpr float kBoard = 0.145f, kBoardDeep = 0.032f;
        static constexpr float kStile = 0.1f, kStileDeep = 0.036f, kBack = kFront - kStileDeep;
        static constexpr float kBolt = -0.014f;// from the leaf's back

    public:
        using Wooden::Wooden;

        [[nodiscard]] float post(bool) const override { return kPost; }

        // On pins that stand out from the post.
        [[nodiscard]] Hang hang() const override { return {0.04f, 0.02f, kBack - 0.009f, 0.5f * kPost}; }

        void addPost(Parts& parts, const Post& post) override {

            auto& b = parts.body;
            const float top = high(post) + rng.nextFloatSpread(0.012f);
            next(b);
            plank(b, upright(0.f, kPost, -kInSoil, top), -0.5f * kPost, 0.5f * kPost, 0.005f, splash());
            pyramid(b, {0.f, top, 0.f}, 0.5f * kPost - 0.005f, 0.016f);
        }

        void addRun(Parts& parts, const Run& run) override {

            auto& b = parts.body;
            const auto at = levels();
            const std::size_t n = run.bays();
            const auto [first, firstCut] = tip(run, false);
            const auto [last, lastCut] = tip(run, true);
            for (std::size_t row = 0; row < at.size(); ++row) {
                // Boards over two bays, their joints on every other post, a post further on from row to row.
                for (std::size_t k = 0; k < n;) {
                    const std::size_t to = std::min(n, k + (k == 0 && row % 2 == 1 ? 1 : 2));
                    const float x0 = k == 0 ? first : run.posts[k] + 0.0015f, x1 = to == n ? last : run.posts[to] - 0.0015f;
                    const float y = at[row] + rng.nextFloatSpread(0.006f), front = kFront + kBoardDeep;
                    const float cut0 = k == 0 ? firstCut : 0.f, cut1 = to == n ? lastCut : 0.f;
                    board(b, x0, x1, y, cut0, cut1);
                    for (std::size_t j = k; j <= to; ++j) {
                        const float x = run.posts[j] + (j == k ? 0.026f : j == to ? -0.026f : 0.f);
                        if (x - 0.01f < x0 + cut0 * front || x + 0.01f > x1 + cut1 * front) continue;// an inner corner, where the board ends before its post
                        for (const float up : {-0.045f, 0.045f}) screw(parts.zinc, {x, y + up, front}, 0.0025f, 0.0055f);
                    }
                    k = to;
                }
            }
        }

        void addLeaf(Parts& parts, const Leaf& leaf) override {

            auto& b = parts.body;
            auto& zinc = parts.zinc;
            const float w = leaf.width;
            const auto at = levels();
            const float low = at.front() - 0.5f * kBoard, high = at.back() + 0.5f * kBoard;
            for (const float x : {0.5f * kStile, w - 0.5f * kStile}) {
                next(b);
                plank(b, upright(x, kStile, low - 0.03f, high + 0.03f), kBack, kFront, 0.004f, splash());
                for (const float y : at) {
                    for (const float s : {-1.f, 1.f}) dome(zinc, {x + s * 0.024f, y - s * 0.04f, kFront + kBoardDeep});
                }
            }
            next(b);
            brace(b, kStile, w - kStile, low, high, 0.1f, kBack + 0.002f, kFront, splash());
            for (const float y : at) board(b, 0.f, w, y, 0.f, 0.f);

            for (const float y : {at.front(), at.back()}) {
                const auto h = hang();
                const float pin = h.x - h.gap;
                plank(zinc, upright(0.5f * (pin + kStile), kStile - pin - 0.004f, y - 0.022f, y + 0.022f), kBack - 0.006f, kBack, 0.0015f);
                for (const float x : {0.03f, 0.075f}) dome(zinc, {x, y, kBack - 0.006f}, -1.f);
                zinc.tube({{pin, y - 0.022f, h.z}, {pin, y + 0.022f, h.z}}, {0.0125f}, 16);
            }
            const float y = atHand(at);
            if (leaf.latch) {
                for (const float x : {w - 0.087f, w - 0.013f}) zinc.box({x, y, kBack + 0.5f * (kBolt - 0.011f)}, {0.018f, 0.034f, 0.011f - kBolt}, 0.002f, 1);
            }
            if (leaf.bolt) {
                dropBolt(zinc, w - 0.07f, low + 0.03f, std::max(low + 0.13f, y - 0.1f), kBack);
                parts.in(moved(w, 0.f, 0.f), [&] { addCatch(parts); });
            }
        }

        // A bolt with a handle.
        void addLatch(Parts& parts, const Leaf& leaf) override {

            const float w = leaf.width, y = atHand(levels()), z = kBack + kBolt;
            parts.zinc.tube({{w - 0.115f, y, z}, {w + hang().gap - 0.01f, y, z}}, {0.007f}, 14);
            parts.zinc.tube({{w - 0.036f, y, z}, {w - 0.036f, y + 0.055f, z - 0.004f}}, {0.005f}, 12);
        }

        [[nodiscard]] Draw draw(const Leaf&) const override { return {{-0.028f, 0.f, 0.f}}; }

        void addHinges(Parts& parts) override {

            const auto at = levels();
            const auto h = hang();
            for (const float y : {at.front(), at.back()}) {
                const float under = y - 0.031f;
                parts.zinc.tube(build::rounded({{-0.02f, under, h.z}, {h.x, under, h.z}, {h.x, y + 0.036f, h.z}}, 0.006f, 4), {0.0075f}, 14);
                parts.zinc.tube({{0.f, under, h.z}, {0.005f, under, h.z}}, {0.017f}, 6);
            }
        }

        // A keep on the face, between whose lips the bar goes.
        void addCatch(Parts& parts) override {

            const float y = atHand(levels()), z = kBack + kBolt;
            parts.zinc.box({0.002f, y, z}, {0.004f, 0.075f, 0.05f}, 0.001f, 1);
            for (const float s : {-1.f, 1.f}) parts.zinc.box({0.011f, y, z + s * 0.0115f}, {0.018f, 0.04f, 0.004f}, 0.001f, 1);
        }

        [[nodiscard]] float high(const Post& post) const override { return p.height + (post.place == Place::Gate ? 0.12f : 0.05f); }

        [[nodiscard]] std::vector<Solid> solids(const Run& run) const override {

            // to the middle of a slanting end
            constexpr float z = kFront + 0.5f * kBoardDeep;
            const auto [first, firstCut] = tip(run, false);
            const auto [last, lastCut] = tip(run, true);
            std::vector<Solid> out;
            for (const float y : levels()) out.push_back(solid(first + firstCut * z, last + lastCut * z, y));
            return out;
        }

        [[nodiscard]] std::vector<Solid> solids(const Leaf& leaf) const override {

            const auto at = levels();
            const float low = at.front() - 0.5f * kBoard - 0.03f, high = at.back() + 0.5f * kBoard + 0.03f;
            std::vector<Solid> out;
            for (const float y : at) out.push_back(solid(0.f, leaf.width, y));
            for (const float x : {0.f, leaf.width - kStile}) out.push_back({{x, low, kBack}, {x + kStile, high, kFront}});
            return out;
        }

    private:
        // How high the boards' middles are, from the lowest.
        [[nodiscard]] std::vector<float> levels() const {

            const float low = std::min(0.4f, 0.36f * p.height), high = p.height - 0.5f * kBoard;
            const int n = std::max(2, static_cast<int>(std::lround((high - low) / 0.38f)) + 1);
            std::vector<float> out;
            for (int i = 0; i < n; ++i) out.push_back(low + (high - low) * static_cast<float>(i) / static_cast<float>(n - 1));
            return out;
        }

        // Where a run's boards end, and their cut. With a gate round an outer corner they go over the post.
        [[nodiscard]] static std::pair<float, float> tip(const Run& run, bool last) {

            const auto& e = last ? run.to : run.from;
            if (!e.gate || (last ? e.cut : -e.cut) <= 0.f) return {run.tip(last), e.cut};
            return {last ? run.posts.back() + 0.5f * kPost : run.posts.front() - 0.5f * kPost, 0.f};
        }

        [[nodiscard]] static Solid solid(float x0, float x1, float y) {

            return {{x0, y - 0.5f * kBoard, kFront}, {x1, y + 0.5f * kBoard, kFront + kBoardDeep}};
        }

        void board(SolidBuilder& b, float x0, float x1, float y, float cut0, float cut1) {

            next(b);
            lengthwise(b, shifted(build::rectSection(kBoardDeep, kBoard, 0.004f), kFront + 0.5f * kBoardDeep, y), x0, x1, cut0, cut1, splash());
        }

        // The head of a coach bolt.
        static void dome(SolidBuilder& b, const Vector3& at, float way = 1.f) {

            const Vector3 out(0.f, 0.f, way);
            b.tube({at, at + out * 0.002f, at + out * 0.0045f, at + out * 0.006f}, {0.0115f, 0.0105f, 0.0072f, 0.002f}, 14);
        }
    };

}// namespace

std::shared_ptr<MeshStandardMaterial> Wooden::material() const {

    auto m = build::finish(p.painted ? "paint" : "wood", p.painted ? p.color : Color(1.f, 1.f, 1.f), p.painted ? 0.48f + 0.25f * p.weathering : 0.88f);
    m->map = p.painted ? build::paintedBoardTexture() : build::boardTexture();
    m->normalMap = build::boardNormals();
    const float relief = p.painted ? 0.6f : 1.f + 1.5f * p.weathering;
    m->normalScale.set(relief, relief);
    return m;
}

void Wooden::next(SolidBuilder& b) {

    const float spread = p.painted ? 0.02f + 0.04f * p.weathering : 0.15f, tone = 1.f + rng.nextFloatSpread(2.f * spread), red = rng.nextFloatSpread(0.5f * spread);
    // Left bare it goes silver grey.
    const Color wood = p.painted ? mixed(Color(1.f, 1.f, 1.f), Color(0.6f, 0.6f, 0.5f), p.weathering * p.weathering)
                                 : mixed(p.color, Color(0x918d86), 0.9f * p.weathering);
    b.colour = Color(wood.r * tone * (1.f + red), wood.g * tone, wood.b * tone * (1.f - red));
    b.uvScale.set(1.f / build::kBoardLength, 1.f / build::kBoardWidth);
    const float along = rng.nextFloat(), across = rng.nextFloat();
    b.uvOffset.set(along, across);
}

std::unique_ptr<Maker> fence::makePicket(const Fence::Params& params) { return std::make_unique<Picket>(params); }
std::unique_ptr<Maker> fence::makeBoard(const Fence::Params& params) { return std::make_unique<Board>(params); }
std::unique_ptr<Maker> fence::makeRanch(const Fence::Params& params) { return std::make_unique<Ranch>(params); }
