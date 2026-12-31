// On hands and knees, and the way down there and up again. Like the feet of one who walks, a hand or a knee
// stays where it was put down until its next step, and that is planned from where the body goes; the trunk is
// fitted to the four of them, so it follows the ground.

#ifndef THREEPP_CRAWLGAIT_HPP
#define THREEPP_CRAWLGAIT_HPP

#include "HeldPose.hpp"

#include <functional>

namespace threepp::character {

    class CrawlGait {

    public:
        struct Place {
            Vector3 position;
            float yaw = 0.f;
        };

        static constexpr float kHipsBack = -0.24f;// from the place, for one of 1.78 m

        // What it has to know of the world.
        struct World {
            std::function<Vector3(const Vector3& at)> ground;// the ground there
            std::function<Place(float seconds)> ahead;       // where the body will be
            std::function<void(int limb, const Vector3& at)> touches;
        };

        // From standing, or on hands and knees at once.
        void begin(const Place& place, const std::array<HeldStand, 2>& stands, const HeldBody& body, const World& world);

        // `down`: 0 on its feet, 1 on hands and knees; `speed` with what turning adds.
        HeldPose update(float dt, float down, const Place& place, float speed, bool goes, const World& world);

        // On hands and knees at rest somewhere else.
        void rest(const Place& place, const World& world);

        // Where the feet stand when it is up.
        [[nodiscard]] const std::array<HeldStand, 2>& stands() const { return stands_; }

    private:
        enum Limb { HandL, HandR, KneeL, KneeR };

        struct Step {
            Vector3 base, from, to;// on the ground: under the wrist, under the knee
            float yaw = 0.f, fromYaw = 0.f, toYaw = 0.f;
            bool planted = true;
            float start = 0.f, progress = 1.f;
        };

        HeldBody body_;// in metres
        Place place_;
        std::array<HeldStand, 2> stands_;
        std::array<Step, 4> limb_;
        int back_ = 1;// the foot that goes back first
        float down_ = 0.f, phase_ = 0.f, time_ = 0.f;
        bool idle_ = true;
        std::array<Follower<float>, 2> trails_;// the ground under the feet
        float dt_ = 0.f;

        [[nodiscard]] Vector3 neutral(int i, const Place& place) const;
        [[nodiscard]] float lift(int i) const;
        void step(float dt, float speed, bool goes, const World& world);
        [[nodiscard]] HeldPose crawls(const World& world);
        [[nodiscard]] HeldPose between(float u, const HeldPose& low) const;
    };

}// namespace threepp::character

#endif//THREEPP_CRAWLGAIT_HPP
