// What the styles of Fence share: the pieces they are put together from, where the posts stand and how a
// gate hangs. Each style is a Maker, whose gates are made with the same functions as its fence.

#ifndef THREEPP_TERRAIN_FENCEPARTS_HPP
#define THREEPP_TERRAIN_FENCEPARTS_HPP

#include "../industrial/Steelwork.hpp"

#include "threepp/extras/terrain/Fence.hpp"
#include "threepp/math/Rng.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace threepp::terrain::fence {

    using industrial::build::Leg;
    using industrial::build::Section;
    using industrial::build::SolidBuilder;

    inline Matrix4 moved(float x, float y, float z) {

        Matrix4 m;
        m.makeTranslation(x, y, z);
        return m;
    }

    inline Matrix4 mirrored() {

        Matrix4 m;
        m.makeScale(-1.f, 1.f, 1.f);
        return m;
    }

    inline Matrix4 operator*(const Matrix4& a, const Matrix4& b) {

        Matrix4 m;
        m.multiplyMatrices(a, b);
        return m;
    }

    // ------------------------------------------------------------------ pieces

    // Wood and paint near the ground are darker and greener: by `much`, 0..1, on the ground itself and
    // less from there up to `up`.
    struct Splash {
        float up = 0.f, much = 0.f;

        [[nodiscard]] Color on(const Color& colour, float y) const;
    };

    // A board seen from the front: its outline, convex and counterclockwise in x and y, from z0 to z1,
    // with bevelled edges. `grain` is the way its fibres run.
    void plank(SolidBuilder& b, const std::vector<Vector2>& outline, float z0, float z1, float bevel,
               const Splash& splash = {}, const Vector2& grain = {0.f, 1.f});

    // The outline of an upright board from y0 to y1 about x.
    std::vector<Vector2> upright(float x, float width, float y0, float y1);

    // A bar along x whose section has z for x and y for z. Its ends are cut across at x0 + cut0 * z and
    // x1 + cut1 * z.
    void lengthwise(SolidBuilder& b, const Section& section, float x0, float x1, float cut0 = 0.f, float cut1 = 0.f,
                    const Splash& splash = {});

    Section shifted(Section section, float z, float y);

    // Four sloping faces over a square, from its middle `foot`.
    void pyramid(SolidBuilder& b, const Vector3& foot, float half, float height);

    // Turned about the frame's y axis: `profile` has (radius, y), from the bottom up. Smooth but where it
    // turns by more than 45 degrees.
    void turned(SolidBuilder& b, const std::vector<Vector2>& profile, int sides);
    // The profile of a ball about y, from where it is `neck` thick to the top.
    std::vector<Vector2> ball(float y, float radius, float neck = 0.f, int steps = 10);

    // A rod on the back of a leaf that is bolted to the ground, held at two heights. The leaf's back is at z.
    void dropBolt(SolidBuilder& b, float x, float low, float high, float z);

    // A piece of netting w x h, by where its middle is.
    struct Net {
        Matrix4 at;
        float w, h;
    };

    // One part of a fence, by what it is made of.
    struct Parts {
        SolidBuilder body;// Maker::material()
        SolidBuilder iron;// black fittings
        SolidBuilder zinc;// galvanised ones
        std::vector<Net> nets;
        std::vector<Matrix4> bars, rings;// where a run has copies of Maker::oneBar() and Maker::oneRing()

        Parts() { zinc.uvScale.set(4.f, 4.f); }

        // Builds in the frame `m` within the present one.
        template<class F>
        void in(const Matrix4& m, F&& build) {

            const Matrix4 was = body.frame, now = was * m;
            for (auto* b : {&body, &iron, &zinc}) b->frame = now;
            build();
            for (auto* b : {&body, &iron, &zinc}) b->frame = was;
        }
    };

    // ------------------------------------------------------------------ layout

    enum class Place {
        Line,
        End,
        Corner,
        Gate
    };

    struct Post {
        Matrix4 at;// its middle on the ground, x along its side
        std::size_t side;
        Place place;
        bool alone;// between two gates, or a gate and an end
        bool turn; // at a corner, with a gate on one side and a run on the other

        [[nodiscard]] bool stout() const { return place != Place::Line; }
    };

    // What stands along one side between two corners or gates.
    struct Run {
        struct End {
            Place place;      // Gate if there is one on the post's other side
            float face;       // of the post there, along the side
            float cut = 0.f;  // what goes round a corner `z` in front of the posts ends at the corner + cut * z
            bool gate = false;// round the corner is one, and not the fence
        };
        std::size_t side;
        std::vector<float> posts;// their middles along the side, the first and the last at the run's ends
        End from, to;

        [[nodiscard]] std::size_t bays() const { return posts.size() - 1; }
        // From post to post, face to face, where those within the run are `post` thick.
        [[nodiscard]] float begin(std::size_t bay, float post) const { return bay == 0 ? from.face : posts[bay] + 0.5f * post; }
        [[nodiscard]] float end(std::size_t bay, float post) const { return bay + 1 == bays() ? to.face : posts[bay + 1] - 0.5f * post; }
        // The ends of a bay's rails: a little way into the posts, but in the middle of the run's first and
        // last one, which may be turned at a corner.
        [[nodiscard]] float railFrom(std::size_t bay, float post) const { return bay == 0 ? posts.front() : begin(bay, post) - 0.005f; }
        [[nodiscard]] float railTo(std::size_t bay, float post) const { return bay + 1 == bays() ? posts.back() : end(bay, post) + 0.005f; }

        // Where something ends that lies on the posts, or on their front, at the run's beginning or its
        // end: over the last post, `past` beyond it at an end of the fence, or at the corner itself.
        [[nodiscard]] float tip(bool last, float past = 0.f) const {
            const auto& e = last ? to : from;
            const float middle = last ? posts.back() : posts.front();
            return e.place == Place::Corner ? middle : 2.f * middle - e.face + (e.place == Place::End ? (last ? past : -past) : 0.f);
        }
    };

    struct Layout {
        std::vector<Leg> sides;
        std::vector<Post> posts;
        std::vector<Run> runs;
    };

    // ------------------------------------------------------------------ styles

    // How a leaf hangs: the gap between it and its post, and the hinges' axis, from the post's face
    // towards the leaf and from the fence's middle to the front.
    struct Hang {
        float gap = 0.012f;
        float x = 0.006f, z = 0.f;
        float back = 0.05f;                // how far another side of the fence reaches back from its middle, towards an open leaf
        float most = 100.f * math::DEG2RAD;// how far it opens where nothing is in the way
    };

    // How a latch is drawn before its leaf can open: slid along `slide` and turned up about z through `pivot`.
    struct Draw {
        Vector3 slide{};
        float turn = 0.f;
        Vector3 pivot{};
    };

    // Of the heights a leaf's rails are at, the one for its latch: the nearest to where a hand is.
    float atHand(const std::vector<float>& levels, float hand = 0.9f);

    // What is on a leaf besides itself.
    struct Leaf {
        float width;
        bool latch;// the one that is opened first
        bool bolt; // of two, the one that is bolted to the ground
    };

    // A box that stands in for something in collisions, in the frame that thing is built in.
    struct Solid {
        Vector3 low, high;
    };

    class Maker {

    public:
        explicit Maker(const Fence::Params& params): p(params), rng(params.seed) {}
        virtual ~Maker() = default;

        // How thick a post is along the fence.
        [[nodiscard]] virtual float post(bool stout) const = 0;
        [[nodiscard]] virtual Hang hang() const = 0;
        [[nodiscard]] virtual std::shared_ptr<MeshStandardMaterial> material() const = 0;

        // Everything stands on y = 0, with z to the front.

        // About the origin, x along the side.
        virtual void addPost(Parts& parts, const Post& post) = 0;
        // Between a run's posts and along them, x from the side's first corner.
        virtual void addRun(Parts& parts, const Run& run) = 0;
        // Its hinged edge at x = 0 and the other at x = leaf.width.
        virtual void addLeaf(Parts& parts, const Leaf& leaf) = 0;
        // The part of its latch that is drawn, where it is when the gate is shut.
        virtual void addLatch(Parts& parts, const Leaf& leaf) = 0;
        [[nodiscard]] virtual Draw draw(const Leaf& leaf) const = 0;
        // The hinges' halves on the post, whose face is x = 0, with the leaf on the side of +x.
        virtual void addHinges(Parts& parts) = 0;
        // What a latch goes into, on the other post, seen from the leaf in the same way.
        virtual void addCatch(Parts& parts) = 0;
        // What a run has many of, and all alike. They are stored once.
        [[nodiscard]] virtual SolidBuilder oneBar() const { return {}; }
        [[nodiscard]] virtual SolidBuilder oneRing() const { return {}; }

        // For collisions: how high a post is, 0 for none, and what fills a run and a leaf.
        [[nodiscard]] virtual float high(const Post& post) const = 0;
        [[nodiscard]] virtual std::vector<Solid> solids(const Run& run) const = 0;
        [[nodiscard]] virtual std::vector<Solid> solids(const Leaf& leaf) const = 0;

    protected:
        const Fence::Params& p;
        math::Rng rng;
    };

    // The styles that are made of wood.
    class Wooden: public Maker {

    public:
        using Maker::Maker;

        [[nodiscard]] std::shared_ptr<MeshStandardMaterial> material() const override;

    protected:
        // Makes the next piece one of its own: its shade, and where on the texture it is cut from.
        void next(SolidBuilder& b);

        [[nodiscard]] Splash splash() const { return {0.35f, 0.15f + 0.85f * p.weathering}; }
    };

    std::unique_ptr<Maker> makePicket(const Fence::Params& params);
    std::unique_ptr<Maker> makeBoard(const Fence::Params& params);
    std::unique_ptr<Maker> makeRanch(const Fence::Params& params);
    std::unique_ptr<Maker> makeRoundpole(const Fence::Params& params);
    std::unique_ptr<Maker> makeIron(const Fence::Params& params);
    std::unique_ptr<Maker> makeChainLink(const Fence::Params& params);

    // Wires from close by, a picture of them from afar.
    void addNets(Object3D& to, const std::vector<Net>& nets, const std::shared_ptr<MeshStandardMaterial>& wire);

}// namespace threepp::terrain::fence

#endif//THREEPP_TERRAIN_FENCEPARTS_HPP
