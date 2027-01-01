// Which bones hold what of the gull, and how few triangles do for it in all its poses.

#ifndef THREEPP_FAUNA_GULL_HOLDS_HPP
#define THREEPP_FAUNA_GULL_HOLDS_HPP

#include "threepp/extras/fauna/Gull.hpp"

#include <array>
#include <span>
#include <utility>
#include <vector>

namespace threepp::fauna::gull {

    // Up to four bones and how much each counts.
    using Hold = std::array<std::pair<int, float>, 4>;
    inline Hold on(int bone) { return {{{bone, 1.f}, {0, 0.f}, {0, 0.f}, {0, 0.f}}}; }
    inline Hold between(int a, int b, float t) { return {{{a, 1.f - t}, {b, t}, {0, 0.f}, {0, 0.f}}}; }
    // Held partly as one and partly as the other, by the four bones that count most.
    Hold between(const Hold& a, const Hold& b, float t);

    // The same bone of the other side.
    int otherSide(int bone);

    // The trunk, neck and head at `z` (m).
    Hold alongTrunk(float z);
    // The left leg at a place on it.
    Hold alongLeg(const GullRig& rig, const Vector3& p);
    // The arm of the left wing at `x` along it: its own bones hold what is `ahead` of where the quills begin, and those of the
    // feather what is behind. Near the trunk it goes over into that, unless it is `loose`.
    Hold armHold(const GullRig& rig, float x, int feather, float ahead, bool loose = false);
    // The same at any place, going over from feather to feather. It ends inside the trunk and is loose: it isn't drawn out between
    // the two when the wing folds.
    Hold alongArm(const GullRig& rig, const Vector3& p);

    // The triangles that stay within `off` of a geometry with skin indices and weights for the rig's bones: at rest, standing with
    // the wings folded, and in the upstroke.
    std::vector<unsigned int> thinnedInPoses(const BufferGeometry& geometry, const GullRig& rig, float off, std::span<const float> detail = {});

}// namespace threepp::fauna::gull

#endif//THREEPP_FAUNA_GULL_HOLDS_HPP
