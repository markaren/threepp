// Flat on the ground: the way down there from hands and knees and up again, and rolling over sideways, from the
// front to the back and on, for as far as it likes.

#ifndef THREEPP_LYING_HPP
#define THREEPP_LYING_HPP

#include "CrawlGait.hpp"

namespace threepp::character {

    class Lying {

    public:
        // The hips over the ground, for a body of the usual size that has rolled to its left by an angle: 0 on its
        // front, pi on its back. It rolls without slipping if it goes aside by this times the angle.
        [[nodiscard]] static float height(float rolled);

        void begin(const HeldBody& body);

        // `down`: 0 on hands and knees, in the pose `low`, 1 flat on the ground; `rolled` counts from there on.
        HeldPose update(float dt, float down, float rolled, const CrawlGait::Place& place, const HeldPose& low, const CrawlGait::World& world);

    private:
        HeldBody body_;
        std::array<Follower<float>, 2> busy_;// the arms, 1 while it rolls
        float was_ = 0.f, time_ = 0.f;
    };

}// namespace threepp::character

#endif//THREEPP_LYING_HPP
