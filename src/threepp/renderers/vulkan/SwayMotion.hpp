// The layouts instance_sway.comp reads and writes. The motion itself is in
// threepp/objects/SwayMotion.hpp, which GL shares; VulkanRenderer::instanceSwayCheck
// compares the shader with its CPU reference.
#ifndef THREEPP_VULKAN_SWAY_MOTION_HPP
#define THREEPP_VULKAN_SWAY_MOTION_HPP

#include "threepp/objects/SwayMotion.hpp"

namespace threepp::vulkan::sway {

    using namespace threepp::sway;

    // One entry's inputs (std430, 80 B).
    struct Input {
        float rest[12];// its world transform at rest: three rows of four (VkTransformMatrixKHR order)
        float foot[3]; // its foot, world
        float active;  // 1: this entry sways
        float own[4];  // lean, flutter, flutter rate (rad/s), phase
    };
    static_assert(sizeof(Input) == 80, "instance_sway.comp SwayInput drift");

    // One entry's shear (std430, 32 B): what the vertex shaders and the TLAS patch apply.
    struct Row {
        float foot[3];
        float active;  // 1: sheared
        float shear[4];// sideways travel per metre above the foot: now (x, z), at the last frame (x, z)
    };
    static_assert(sizeof(Row) == 32, "instance_sway.comp SwayRow drift");

    struct Globals {
        Instant now;
        Instant prev;
        float   wave[4][4];// gust j at a foot (x, z): phase = wave.x x + wave.y z + wave.z
    };
    static_assert(sizeof(Globals) == 192, "instance_sway.comp Globals drift");

}// namespace threepp::vulkan::sway

#endif//THREEPP_VULKAN_SWAY_MOTION_HPP
