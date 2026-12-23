// A tunnel's cross-section and its two ends: what Corridors digs for and Tunnel builds.

#ifndef THREEPP_TUNNELSHAPE_HPP
#define THREEPP_TUNNELSHAPE_HPP

#include "threepp/extras/terrain/Tunnel.hpp"

#include <algorithm>
#include <cmath>

namespace threepp::terrain {

    struct TunnelShape {

        float edge = 3.25f;// half the road
        float foot = 4.25f;// the wall, at the road's level
        float high = 4.6f; // free over the road

        // The least that is free: a circle through the walls' feet and over the clear space. All the rock lies outside it.
        float centre = 1.5f;// its middle over the road's
        float radius = 4.6f;
        float crown = 6.1f;

        // Each end is a pipe of concrete that comes out of a bank and is cut off along it: two legs beside the road, and
        // from them its edge leans back with the ground until the crown.
        static constexpr float kShell = 0.6f;  // its thickness
        static constexpr float kLeg = 0.6f;    // upright so far
        static constexpr float kLean = 0.84f;  // then so many metres up for each metre in
        static constexpr float kProud = 0.5f;  // the edge over the ground beside it
        static constexpr float kCover = 1.1f;  // of ground over the crown further in, at the least
        static constexpr float kBuried = 0.1f; // the ground ends so far inside the shell
        static constexpr float kStepMost = 3.f;// and no further than this behind the edge over the road's middle

        float run = 7.3f; // from the legs in to where the edge is over the road's middle: the opening
        float top = 6.4f; // of the ground there
        float half = 6.f; // so far to each side it goes on level where the bank had to be filled up

        TunnelShape() = default;
        TunnelShape(float width, const TunnelOptions& options)
            : edge(0.5f * width), foot(edge + std::max(options.verge, 0.4f)), high(std::max(options.headroom, 2.5f)) {

            centre = std::max((edge * edge + high * high - foot * foot) / (2.f * high), 0.f);
            radius = std::max(std::hypot(foot, centre), std::hypot(edge, high - centre)) + 0.08f;
            crown = centre + radius;
            run = edgeAt(crown + kShell);
            top = crown + kShell - kProud;
            half = outer() + 0.8f;
        }

        [[nodiscard]] float outer() const { return radius + kShell; }
        // The outside of the shell so far to the side, over the road.
        [[nodiscard]] float over(float side) const { return centre + std::sqrt(std::max(outer() * outer() - side * side, 0.f)); }
        // From the road's middle to the concrete or the rock, so high over the road.
        [[nodiscard]] float side(float up) const { return std::sqrt(std::max(radius * radius - (up - centre) * (up - centre), 0.f)); }
        // How far in from the legs the edge is, where it is so high over the road.
        [[nodiscard]] static float edgeAt(float up) { return std::max(up - kLeg, 0.f) / kLean; }
        // Whether ground so far to the side and so high over the road would lie in the tunnel.
        [[nodiscard]] bool holds(float side, float up) const {
            const float r = outer() - kBuried;
            return up > centre ? side * side + (up - centre) * (up - centre) < r * r : std::abs(side) < r;
        }
    };

}// namespace threepp::terrain

#endif//THREEPP_TUNNELSHAPE_HPP
