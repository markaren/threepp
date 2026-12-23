// The steel styles of Fence: wrought iron, and chain link on tubes.

#include "FenceParts.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <mutex>
#include <utility>

using namespace threepp;
using namespace threepp::terrain;
using namespace threepp::terrain::fence;

namespace build = threepp::industrial::build;

namespace {

    using Top = Fence::Top;

    constexpr float kInSoil = 0.3f;

    class Steel: public Maker {

    public:
        using Maker::Maker;

        [[nodiscard]] std::shared_ptr<MeshStandardMaterial> material() const override {

            if (p.painted) return build::finish("paint", p.color, 0.36f + 0.3f * p.weathering);
            auto zinc = build::galvanised(p.color);// which goes a dull, darker grey
            zinc->color.multiplyScalar(1.f - 0.35f * p.weathering);
            zinc->roughness += 0.4f * p.weathering;
            zinc->metalness *= 1.f - 0.7f * p.weathering;
            return zinc;
        }

    protected:
        static SolidBuilder& begin(Parts& parts) {

            parts.body.uvScale.set(4.f, 4.f);
            return parts.body;
        }

        // Turned about `way` instead of y, from `at`.
        static void turnedAt(SolidBuilder& b, const Vector3& at, const std::vector<Vector2>& profile, int sides, const Vector3& way = {0.f, 1.f, 0.f}) {

            const Matrix4 was = b.frame;
            Vector3 x = std::abs(way.x) < 0.9f ? Vector3(1.f, 0.f, 0.f) : Vector3(0.f, 0.f, 1.f), z;
            x = x - way * x.dot(way);
            x.normalize();
            z.crossVectors(x, way);
            Matrix4 m;
            m.makeBasis(x, way, z);
            m.setPosition(at);
            b.frame = was * m;
            turned(b, profile, sides);
            b.frame = was;
        }
    };

    // -------------------------------------------------------------------- iron

    class Iron: public Steel {

        static constexpr float kPost = 0.05f, kStout = 0.08f;
        static constexpr float kBar = 0.014f, kApart = 0.1f;// the bars, and clear between them
        static constexpr float kRail = 0.01f, kRailDeep = 0.036f, kLow = 0.12f, kFoot = 0.06f;
        static constexpr float kStile = 0.034f, kStileDeep = 0.03f;

    public:
        using Steel::Steel;

        [[nodiscard]] float post(bool stout) const override { return stout ? kStout : kPost; }

        [[nodiscard]] Hang hang() const override { return {0.013f, 0.0105f, -0.5f * kStileDeep - 0.0085f, 0.5f * kStout + 0.009f}; }

        void addPost(Parts& parts, const Post& post) override {

            auto& b = begin(parts);
            const float s = post.stout() ? kStout : kPost, top = high(post), y = top + 0.01f;
            b.box({0.f, 0.5f * (top - kInSoil), 0.f}, {s, top + kInSoil, s}, 0.004f, 1);
            b.box({0.f, top + 0.005f, 0.f}, {s + 0.018f, 0.01f, s + 0.018f}, 0.0025f);
            if (p.top == Top::Flat) {
                pyramid(b, {0.f, y, 0.f}, 0.5f * s + 0.006f, 0.014f);
                return;
            }
            const float r = 0.56f * s, neck = 0.42f * r;
            auto profile = ball(y + 0.012f + 0.9f * r, r, neck, 12);
            profile.insert(profile.begin(), {{0.5f * s, y}, {0.46f * s, y + 0.005f}, {neck, y + 0.008f}});
            turned(b, profile, 24);
        }

        void addRun(Parts& parts, const Run& run) override {

            for (std::size_t k = 0; k < run.bays(); ++k) panel(parts, run.begin(k, kPost), run.end(k, kPost), run.railFrom(k, kPost), run.railTo(k, kPost), true);
        }

        void addLeaf(Parts& parts, const Leaf& leaf) override {

            auto& b = begin(parts);
            const float w = leaf.width, low = 0.075f, high = upper() - 0.5f * kRail;
            panel(parts, kStile, w - kStile, kStile - 0.002f, w - kStile + 0.002f, false);
            for (const float x : {0.5f * kStile, w - 0.5f * kStile}) {
                b.box({x, 0.5f * (low + high), 0.f}, {kStile, high - low, kStileDeep}, 0.003f, 1);
                b.box({x, upper(), 0.f}, {kStile, kRail, kRailDeep}, 0.0015f);// the top rail lies on the stiles
            }

            for (const float y : hinges()) barrel(b, {hang().x - hang().gap, y + 0.001f, hang().z});
            if (leaf.latch) {
                const float y = lockAt(), x = w - kStile - 0.034f;// of the spindle
                b.box({x - 0.012f, y - 0.02f, 0.f}, {0.092f, 0.17f, 0.034f}, 0.003f, 1);
                for (const float s : {-1.f, 1.f}) {
                    const float face = s * 0.017f;
                    const Vector3 out(0.f, 0.f, s);
                    turnedAt(b, {x, y, face}, {{0.021f, 0.f}, {0.021f, 0.003f}, {0.018f, 0.006f}, {0.009f, 0.007f}, {0.009f, 0.035f}, {0.f, 0.035f}}, 20, out);
                    b.tube(build::rounded({{x, y, face + s * 0.02f}, {x, y, face + s * 0.044f}, {x - 0.112f, y - 0.004f, face + s * 0.044f}}, 0.012f, 5), {0.0075f}, 14);
                    turnedAt(b, {x, y - 0.065f, face}, {{0.012f, 0.f}, {0.012f, 0.002f}, {0.0095f, 0.004f}, {0.f, 0.004f}}, 16, out);
                }
            }
            if (leaf.bolt) {
                dropBolt(b, w - 0.5f * kStile, low + 0.06f, std::max(low + 0.16f, lockAt() - 0.25f), -0.5f * kStileDeep);
                // over the gap between the leaves, on the one that opens last
                b.box({w + 0.5f * hang().gap, 0.5f * (low + high), 0.5f * kStileDeep + 0.003f}, {0.05f, high - low, 0.006f}, 0.0015f, 1);
                slot(b, w, lockAt());
            }
        }

        // The tongue of the lock.
        void addLatch(Parts& parts, const Leaf& leaf) override {

            begin(parts).box({leaf.width + 0.5f * hang().gap - 0.005f, lockAt(), 0.f}, {hang().gap + 0.03f, 0.024f, 0.012f}, 0.001f);
        }

        [[nodiscard]] Draw draw(const Leaf&) const override { return {{-0.022f, 0.f, 0.f}}; }

        void addHinges(Parts& parts) override {

            auto& b = begin(parts);
            for (const float y : hinges()) {
                barrel(b, {hang().x, y - 0.051f, hang().z});
                b.box({0.5f * hang().x - 0.001f, y - 0.026f, hang().z}, {hang().x + 0.002f, 0.04f, 0.009f}, 0.001f);// welded to the post
            }
        }

        void addCatch(Parts& parts) override {

            auto& b = begin(parts);
            b.box({0.0015f, lockAt() - 0.02f, 0.f}, {0.003f, 0.17f, 0.036f}, 0.001f, 1);
            slot(b, 0.003f, lockAt());
        }

        [[nodiscard]] SolidBuilder oneBar() const override { return alone(&Iron::addBar); }
        [[nodiscard]] SolidBuilder oneRing() const override { return alone(&Iron::addRing); }

        [[nodiscard]] float high(const Post& post) const override { return p.height + (p.top == Top::Flat ? 0.02f : -0.06f) + (post.stout() ? 0.03f : 0.f); }

        [[nodiscard]] std::vector<Solid> solids(const Run& run) const override { return {solid(run.posts.front(), run.posts.back())}; }

        [[nodiscard]] std::vector<Solid> solids(const Leaf& leaf) const override { return {solid(0.f, leaf.width)}; }

    private:
        // The hole the tongue goes into, in a face at x: a black patch.
        static void slot(SolidBuilder& b, float x, float y) {

            const Color was = b.colour;
            b.colour = Color(0.f, 0.f, 0.f);
            b.box({x - 0.001f, y, 0.f}, {0.0026f, 0.03f, 0.017f}, 0.0002f, 1);
            b.colour = was;
        }

        // How far the bars go over the upper rail.
        [[nodiscard]] float finial() const { return p.top == Top::Pointed ? 0.145f : p.top == Top::Round ? 0.075f : 0.f; }
        [[nodiscard]] float upper() const { return p.height - finial() - 0.5f * kRail; }
        [[nodiscard]] float second() const { return upper() - kApart - kRail; }
        [[nodiscard]] float lockAt() const { return std::min(0.95f, 0.58f * p.height); }
        [[nodiscard]] std::vector<float> hinges() const { return {kLow + 0.08f, std::max(upper() - 0.22f, kLow + 0.2f)}; }

        [[nodiscard]] Solid solid(float x0, float x1) const { return {{x0, kFoot, -0.5f * kRailDeep}, {x1, p.height, 0.5f * kRailDeep}}; }

        // Half of a hinge, which stands on the other half or carries it.
        static void barrel(SolidBuilder& b, const Vector3& foot) {

            turnedAt(b, foot, {{0.f, 0.f}, {0.008f, 0.f}, {0.0095f, 0.0015f}, {0.0095f, 0.0485f}, {0.008f, 0.05f}, {0.f, 0.05f}}, 16);
        }

        // Rails from r0 to r1, with bars and rings between x0 and x1.
        void panel(Parts& parts, float x0, float x1, float r0, float r1, bool copies) {

            auto& b = begin(parts);
            const float w = x1 - x0;
            for (const float y : {kLow, second(), upper()}) b.box({0.5f * (r0 + r1), y, 0.f}, {r1 - r0, kRail, kRailDeep}, 0.0015f);
            const auto add = [&](float x, Piece piece, std::vector<Matrix4>& many) {
                const Matrix4 was = b.frame;
                b.frame = was * moved(x, 0.f, 0.f);
                if (copies) many.push_back(b.frame);
                else (this->*piece)(b);
                b.frame = was;
            };
            const int n = std::max(0, static_cast<int>(std::lround((w - kApart) / (kApart + kBar))));
            const float gap = (w - static_cast<float>(n) * kBar) / static_cast<float>(n + 1);
            for (int i = 0; i <= n; ++i) {
                const float left = x0 + static_cast<float>(i) * (gap + kBar);
                if (gap > 0.07f) add(left + 0.5f * gap, &Iron::addRing, parts.rings);
                if (i < n) add(left + gap + 0.5f * kBar, &Iron::addBar, parts.bars);
            }
        }

        // One of those, at x = 0.
        using Piece = void (Iron::*)(SolidBuilder&) const;

        [[nodiscard]] SolidBuilder alone(Piece piece) const {

            SolidBuilder b;
            b.uvScale.set(4.f, 4.f);
            (this->*piece)(b);
            return b;
        }

        // A bar and what is on its top.
        void addBar(SolidBuilder& b) const {

            const float top = upper() + 0.5f * kRail, low = kFoot, high = top + (p.top == Top::Pointed ? 0.022f : p.top == Top::Round ? 0.03f : -0.5f * kRail);
            b.box({0.f, 0.5f * (low + high), 0.f}, {kBar, high - low, kBar}, 0.0012f, 1);
            if (p.top == Top::Pointed) spear(b, {0.f, high, 0.f}, p.height - high);
            if (p.top == Top::Round) {
                auto profile = ball(p.height - 0.019f, 0.019f, 0.007f, 9);
                profile.insert(profile.begin(), {{0.012f, high - 0.003f}, {0.012f, high + 0.003f}, {0.007f, high + 0.005f}});
                turnedAt(b, {0.f, 0.f, 0.f}, profile, 16);
            }
        }

        // A flat ring on edge, between the upper two rails.
        void addRing(SolidBuilder& b) const {

            constexpr int steps = 28;
            constexpr float radius = 0.5f * kApart, thick = 0.005f, deep = 0.014f;
            const float middle = 0.5f * (second() + upper());
            const auto put = [&](int k, float r, float z, float outwards, float forwards, float v) {
                const float a = math::TWO_PI * static_cast<float>(k) / static_cast<float>(steps), c = std::cos(a), s = std::sin(a);
                return b.vertex({r * c, middle + r * s, z}, {outwards * c, outwards * s, forwards}, a * radius, v);
            };
            for (int k = 0; k < steps; ++k) {
                for (const float s : {-1.f, 1.f}) {
                    const float r = s < 0.f ? radius - thick : radius, z = 0.5f * deep;
                    b.quad(put(k, r, -z, s, 0.f, 0.f), put(k + 1, r, -z, s, 0.f, 0.f), put(k + 1, r, z, s, 0.f, deep), put(k, r, z, s, 0.f, deep));
                    b.quad(put(k, radius - thick, s * z, 0.f, s, 0.f), put(k + 1, radius - thick, s * z, 0.f, s, 0.f), put(k + 1, radius, s * z, 0.f, s, thick), put(k, radius, s * z, 0.f, s, thick));
                }
            }
        }

        // A collar, and a leaf forged flat with a ridge down each side.
        static void spear(SolidBuilder& b, const Vector3& foot, float high) {

            turnedAt(b, foot, {{0.007f, -0.003f}, {0.0125f, 0.f}, {0.0135f, 0.005f}, {0.0125f, 0.01f}, {0.006f, 0.013f}}, 12);
            struct Cut {
                float y, wide, deep;
            };
            const Cut cuts[] = {{0.012f, 0.0055f, 0.0055f}, {0.3f * high, 0.0085f, 0.0065f}, {0.44f * high, 0.0165f, 0.0085f}, {0.56f * high, 0.0175f, 0.0085f}, {high, 0.0006f, 0.0006f}};
            for (std::size_t i = 0; i + 1 < std::size(cuts); ++i) {
                const auto &a = cuts[i], &c = cuts[i + 1];
                for (const float sx : {-1.f, 1.f}) {
                    for (const float sz : {-1.f, 1.f}) {
                        const Vector3 side0 = foot + Vector3(sx * a.wide, a.y, 0.f), ridge0 = foot + Vector3(0.f, a.y, sz * a.deep);
                        const Vector3 side1 = foot + Vector3(sx * c.wide, c.y, 0.f), ridge1 = foot + Vector3(0.f, c.y, sz * c.deep);
                        Vector3 normal;
                        normal.crossVectors(ridge0 - side0, side1 - side0).normalize();
                        if (normal.x * sx + normal.z * sz < 0.f) normal.negate();
                        b.quad(b.vertex(side0, normal, 0.f, a.y), b.vertex(ridge0, normal, a.wide, a.y), b.vertex(ridge1, normal, c.wide, c.y), b.vertex(side1, normal, 0.f, c.y));
                    }
                }
            }
        }
    };

    // -------------------------------------------------------------- chain link

    // Half the diagonal of a mesh of 50 mm, and the wire's radius.
    constexpr float kMesh = 0.03536f, kWire = 0.0016f;

    class ChainLink: public Steel {

        static constexpr float kPost = 0.048f, kStout = 0.06f, kRail = 0.021f;// kRail is the radius of the rail and of the gates' tubes
        static constexpr float kNet = 0.5f * kPost + 2.f * kWire;             // how far the net is in front of the posts' middle
        static constexpr float kFoot = 0.045f, kLeafFoot = 0.075f;
        static constexpr float kBand = 0.025f;// from a post's face to the bar that stretches the net

    public:
        using Steel::Steel;

        [[nodiscard]] float post(bool stout) const override { return stout ? kStout : kPost; }

        [[nodiscard]] Hang hang() const override { return {0.045f, 0.0225f, 0.f, 0.5f * kStout + 0.005f}; }

        void addPost(Parts& parts, const Post& post) override {

            auto& b = begin(parts);
            const float r = 0.5f * (post.stout() ? kStout : kPost), top = high(post);
            b.tube({{0.f, -kInSoil, 0.f}, {0.f, top, 0.f}}, {r}, 24);
            turned(b, {{r + 0.0025f, top - 0.02f}, {r + 0.0025f, top + 0.002f}, {0.9f * r, top + 0.4f * r}, {0.62f * r, top + 0.68f * r}, {0.3f * r, top + 0.82f * r}, {0.f, top + 0.86f * r}}, 24);
        }

        void addRun(Parts& parts, const Run& run) override {

            auto& b = begin(parts);
            const float from = run.from.face, to = run.to.face, first = run.posts.front(), end = run.posts.back(), tight = kNet - 2.5f * kWire;
            b.tube({{first, railAt(), 0.f}, {end, railAt(), 0.f}}, {kRail}, 18);
            for (const float y : {kFoot + 0.02f, 0.5f * p.height}) b.tube({{first, y, tight}, {end, y, tight}}, {0.0018f}, 6);
            if (to - from < 0.1f) return;
            for (std::size_t k = 0; k < run.bays(); ++k) {
                net(parts, k == 0 ? from + kBand : run.posts[k], k + 1 == run.bays() ? to - kBand : run.posts[k + 1], kFoot, p.height, kNet);
            }
            for (const bool last : {false, true}) {
                const float way = last ? -1.f : 1.f, face = last ? to : from, middle = face - way * 0.5f * kStout;
                stretcher(b, face + way * kBand, kNet, kFoot, p.height);
                for (const float t : {0.06f, 0.35f, 0.65f, 0.94f}) band(b, middle, 0.5f * kStout, face + way * kBand, kNet, kFoot + t * (p.height - kFoot));
                // A strut down to the ground, short of the next post.
                if (to - from < 1.f) continue;
                const float bay = last ? to - run.begin(run.bays() - 1, kPost) : run.end(0, kPost) - from;
                const float out = std::min({0.62f * p.height, 0.45f * (to - from), bay - 0.1f}), high = 0.74f * p.height;
                b.tube({{face + way * out, -0.05f, 0.f}, {face - way * 0.01f, high, 0.f}}, {0.019f}, 16);
                collar(b, middle, 0.5f * kStout, high - 0.03f, 0.032f);
            }
        }

        void addLeaf(Parts& parts, const Leaf& leaf) override {

            auto& b = begin(parts);
            const float w = leaf.width, low = kLeafFoot, high = railAt(), r = kRail;
            b.tube(build::rounded({{0.5f * w, low + r, 0.f}, {w - r, low + r, 0.f}, {w - r, high, 0.f}, {r, high, 0.f}, {r, low + r, 0.f}, {0.5f * w, low + r, 0.f}}, 0.055f, 8), {r}, 18);
            const bool divided = p.height > 1.3f;// by a tube the net lies on
            const float middle = 0.5f * (low + high), in = 2.f * r + 0.016f, z = divided ? 0.8f * r + 2.f * kWire : 0.f;
            if (divided) b.tube({{1.5f * r, middle, 0.f}, {w - 1.5f * r, middle, 0.f}}, {0.8f * r}, 16);
            net(parts, in, w - in, low + 2.f * r + 0.006f, high - r - 0.006f, z);
            for (const bool far : {false, true}) {
                const float x = far ? w - in : in;
                stretcher(b, x, z, low + 2.f * r + 0.012f, high - r - 0.012f);
                for (const float t : {0.1f, 0.38f, 0.62f, 0.9f}) band(b, far ? w - r : r, r, x, z, low + t * (high - low));
            }

            // Eyes on collars, which turn on the post's pins.
            const float pin = hang().x - hang().gap;
            for (const float y : hinges()) {
                collar(b, r, r, y, 0.032f);
                b.box({0.5f * pin, y, 0.f}, {-pin, 0.026f, 0.008f}, 0.001f);
                turnedAt(b, {pin, y - 0.016f, 0.f}, {{0.f, 0.f}, {0.0115f, 0.f}, {0.0115f, 0.032f}, {0.f, 0.032f}}, 16);
            }
            const float y = latchAt();
            if (leaf.latch) {// what the fork turns on
                for (const float up : {-0.03f, 0.03f}) collar(b, w - r, r, y + up, 0.026f);
                b.box({w - r, y, r + 0.008f}, {0.022f, 0.075f, 0.006f}, 0.0015f, 1);
            }
            if (leaf.bolt) dropBolt(b, w - r, low + 0.12f, std::max(low + 0.17f, y - 0.35f), -r);
        }

        // A fork that drops over the post, or over the other leaf's edge.
        void addLatch(Parts& parts, const Leaf& leaf) override {

            auto& b = begin(parts);
            const float w = leaf.width, r = kRail, y = latchAt(), across = 0.5f * kStout + 0.0085f, cross = w + 0.02f, front = across - 0.012f;
            b.tube(build::rounded({{cross + 0.055f, y, -across}, {cross, y, -across}, {cross, y, across}, {cross + 0.055f, y, across}}, 0.012f, 5), {0.0065f}, 12);
            b.tube(build::rounded({{cross, y, front}, {w - r, y, front}, {w - r - 0.09f, y - 0.004f, front + 0.006f}}, 0.01f, 3), {0.0065f}, 12);
        }

        [[nodiscard]] Draw draw(const Leaf& leaf) const override { return {{}, 65.f * math::DEG2RAD, {leaf.width - kRail, latchAt(), 0.f}}; }

        void addHinges(Parts& parts) override {

            auto& b = begin(parts);
            for (const float y : hinges()) {
                const float under = y - 0.026f;
                collar(b, -0.5f * kStout, 0.5f * kStout, under, 0.024f);
                b.box({0.5f * hang().x, under, 0.f}, {hang().x + 0.014f, 0.016f, 0.012f}, 0.0015f);
                b.tube({{hang().x, under - 0.008f, 0.f}, {hang().x, y + 0.024f, 0.f}}, {0.0065f}, 14);
            }
        }

        void addCatch(Parts&) override {}

        [[nodiscard]] float high(const Post& post) const override { return p.height + (post.stout() ? 0.05f : 0.025f); }

        // From the rail's back to the net.
        [[nodiscard]] std::vector<Solid> solids(const Run& run) const override {

            return {{{run.posts.front(), kFoot, -kRail}, {run.posts.back(), p.height, kNet + kWire}}};
        }

        [[nodiscard]] std::vector<Solid> solids(const Leaf& leaf) const override { return {{{0.f, kLeafFoot, -kRail}, {leaf.width, railAt() + kRail, kRail}}}; }

    private:
        [[nodiscard]] float railAt() const { return p.height - 0.035f; }
        [[nodiscard]] float latchAt() const { return std::min(1.02f, 0.6f * p.height); }
        [[nodiscard]] std::vector<float> hinges() const { return {0.17f * p.height, 0.83f * p.height}; }

        static void net(Parts& parts, float x0, float x1, float y0, float y1, float z) {

            parts.nets.push_back({parts.body.frame * moved(0.5f * (x0 + x1), 0.5f * (y0 + y1), z), x1 - x0, y1 - y0});
        }

        // A flat bar through the net's last meshes.
        static void stretcher(SolidBuilder& b, float x, float z, float y0, float y1) {

            b.box({x, 0.5f * (y0 + y1), z}, {0.016f, y1 - y0, 0.005f}, 0.001f, 1);
        }

        // Round an upright tube at x, `high` in all.
        static void collar(SolidBuilder& b, float x, float radius, float y, float high) {

            const float r = radius + 0.0025f, h = 0.5f * high;
            turnedAt(b, {x, y, 0.f}, {{radius, -h}, {r, -h}, {r, h}, {radius, h}}, 24);
        }

        // A collar with a lug that a bolt holds to the stretcher at (to, z).
        static void band(SolidBuilder& b, float x, float radius, float to, float z, float y) {

            collar(b, x, radius, y, 0.022f);
            const float way = to > x ? 1.f : -1.f, from = x + way * 0.5f * radius, end = to + way * 0.012f, at = z + 0.0045f;
            b.box({0.5f * (from + end), y, at}, {std::abs(end - from), 0.022f, 0.004f}, 0.001f);
            turnedAt(b, {to, y, at + 0.002f}, {{0.008f, 0.f}, {0.008f, 0.0045f}, {0.0065f, 0.006f}, {0.f, 0.006f}}, 6, {0.f, 0.f, 1.f});
        }
    };

    // One diamond of the net, for afar: white, and as opaque as the wires cover each pixel.
    std::shared_ptr<Texture> diamond() {

        static std::mutex mutex;
        static std::weak_ptr<DataTexture> made;
        const std::lock_guard lock(mutex);
        if (auto t = made.lock()) return t;

        constexpr unsigned int n = 64;
        constexpr float size = n, radius = kWire / (2.f * kMesh) * size;
        const auto wire = [&](float d) {// `d` pixels from it along either axis, or from the next diamond's
            return std::clamp(radius + 0.5f - std::min(std::abs(d), size - std::abs(d)) * 0.70710678f, 0.f, 1.f);
        };
        std::vector<unsigned char> pixels(n * n * 4, 255);
        for (unsigned int y = 0; y < n; ++y) {
            for (unsigned int x = 0; x < n; ++x) {
                const float u = static_cast<float>(x) + 0.5f, v = static_cast<float>(y) + 0.5f;
                const float open = (1.f - wire(u - v)) * (1.f - wire(std::fmod(u + v, size)));
                pixels[(y * n + x) * 4 + 3] = static_cast<unsigned char>(std::lround(255.f * (1.f - open)));
            }
        }
        auto t = DataTexture::create(pixels, n, n);
        texgen::finishTexture(t, true, true, 8);
        made = t;
        return t;
    }

    // Each wire zigzags up between two lines, hooked into the next one at every turn, about the middle of a
    // net of n by m half diamonds.
    std::shared_ptr<BufferGeometry> zigzags(float w, float h, int n, int m) {

        SolidBuilder b;
        b.uvScale.set(4.f, 4.f);
        for (int i = 0; i < n; ++i) {
            std::vector<Vector3> path;
            for (int j = 0; j <= m; ++j) {
                const int right = (i + j) % 2;
                path.emplace_back(w * (static_cast<float>(i + right) / static_cast<float>(n) - 0.5f), h * (static_cast<float>(j) / static_cast<float>(m) - 0.5f), right ? kWire : -kWire);
            }
            b.tube(path, {1.15f * kWire}, 4);
            // Over the top the ends of two wires are twisted together.
            if ((i + m) % 2 == 1) {
                const Vector3 end(path.back().x, path.back().y, 0.f);
                b.tube({end, end + Vector3(0.f, 0.02f, 0.f)}, {1.8f * kWire}, 5);
            }
        }
        return b.build();
    }

}// namespace

void fence::addNets(Object3D& to, const std::vector<Net>& nets, const std::shared_ptr<MeshStandardMaterial>& wire) {

    if (nets.empty()) return;
    constexpr float wiresTo = 6.f;// metres from the camera

    // Wires are round: they spread their highlights, and take a little less light than a flat picture of them.
    constexpr float shade = 0.75f;
    auto film = MeshStandardMaterial::create();
    film->name = "net from afar";
    film->color = Color(shade * wire->color.r, shade * wire->color.g, shade * wire->color.b);
    film->metalness = wire->metalness;
    film->roughness = 1.f;
    film->map = diamond();
    film->transparent = true;
    film->depthWrite = false;
    film->side = Side::Double;

    struct Made {
        std::shared_ptr<BufferGeometry> near, far;
    };
    std::map<std::pair<long, long>, Made> made;
    for (const auto& net : nets) {
        auto& each = made[{std::lround(net.w * 1e4f), std::lround(net.h * 1e4f)}];
        if (!each.near) {
            const int n = std::max(1, static_cast<int>(std::lround(net.w / kMesh))), m = std::max(1, static_cast<int>(std::lround(net.h / kMesh)));
            each.near = zigzags(net.w, net.h, n, m);
            each.far = PlaneGeometry::create(net.w, net.h);
            auto& uv = *each.far->getAttribute<float>("uv");
            for (int i = 0; i < static_cast<int>(uv.count()); ++i) {
                uv.setXY(i, uv.getX(i) * 0.5f * static_cast<float>(n), uv.getY(i) * 0.5f * static_cast<float>(m));
            }
        }
        auto wires = Mesh::create(each.near, wire);
        wires->name = "wires";
        wires->castShadow = wires->receiveShadow = true;
        auto sheet = Mesh::create(each.far, film);
        sheet->name = "wires from afar";
        sheet->receiveShadow = true;
        auto lod = LOD::create();
        lod->name = "net";
        lod->addLevel(wires, 0.f).addLevel(sheet, wiresTo, 0.08f);
        // Without the mirroring of a leaf that hangs on the other side: a net is the same both ways round.
        const auto& e = net.at.elements;
        lod->position.set(e[12], e[13], e[14]);
        lod->rotation.y = std::atan2(e[8], e[10]);
        to.add(lod);
    }
}

std::unique_ptr<Maker> fence::makeIron(const Fence::Params& params) { return std::make_unique<Iron>(params); }
std::unique_ptr<Maker> fence::makeChainLink(const Fence::Params& params) { return std::make_unique<ChainLink>(params); }
