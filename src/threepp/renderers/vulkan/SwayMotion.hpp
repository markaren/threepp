// The sway's motion (InstancedMesh::sway, Scene::wind): the layouts
// instance_sway.comp reads and writes, the wind at one moment, and the CPU
// reference of the shear that shader computes (VulkanRenderer::instanceSwayCheck
// compares the two).
//
// The wind is four trains of gusts travelling downwind, of 27 m down to 2 m from
// crest to crest, a breath that freshens and falls off over some seconds and a
// direction that wanders a little. Each instance adds a quiver of its own at
// about InstanceSway::flutterHz, and draws its own lean, rate and phase from where
// its foot stands in the mesh's frame, so the parts of one plant, and a near and
// a far build of it, move as one.
#ifndef THREEPP_VULKAN_SWAY_MOTION_HPP
#define THREEPP_VULKAN_SWAY_MOTION_HPP

#include "threepp/math/Vector3.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace threepp::vulkan::sway {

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

    // The wind at one moment (std430, 64 B).
    struct Instant {
        float gustSin[4];// each gust's share x cos(how far it has run)
        float gustCos[4];// -share x sin(the same)
        float dir[2];    // the way the air moves now (x, z)
        float push;      // breath x strength
        float quiver;    // the instances' own clock, s, wrapped within the hour
        float strength;
        float pad[3];
    };
    static_assert(sizeof(Instant) == 64, "instance_sway.comp SwayInstant drift");

    struct Globals {
        Instant now;
        Instant prev;
        float   wave[4][4];// gust j at a foot (x, z): phase = wave.x x + wave.y z + wave.z
    };
    static_assert(sizeof(Globals) == 192, "instance_sway.comp Globals drift");

    // Metres from crest to crest, the turn from the wind's way (rad), speed (m/s) and share.
    struct Gust {
        double length, turn, speed, share;
    };
    inline constexpr std::array<Gust, 4> kGusts{{{27.0, 0.0, 3.1, 0.58},
                                                 {10.5, 0.5, 2.7, 0.30},
                                                 {4.1, -0.65, 2.3, 0.11},
                                                 {1.9, 0.3, 1.9, 0.04}}};
    inline constexpr double kTau = 6.283185307179586;

    inline double towardAngle(const SceneWind& w) {
        return (w.toward.x == 0.f && w.toward.y == 0.f) ? 0.0 : std::atan2(double(w.toward.y), double(w.toward.x));
    }

    // How hard it blows at time t against its usual.
    inline double breath(double t) {
        return 0.68 + 0.24 * std::sin(kTau * t / 11.3) + 0.12 * std::sin(kTau * t / 4.7 + 1.9);
    }

    // Dead calm is all zeros whatever the clock, so a still scene writes nothing anew.
    inline Instant instantAt(const SceneWind& w) {
        const double t = w.time;
        Instant      out{};
        if (w.strength == 0.f) return out;
        for (int j = 0; j < 4; ++j) {
            const Gust&  g = kGusts[j];
            // each train hurries and hangs back, so nothing beats time
            const double run = std::fmod((kTau * g.speed / g.length) * t +
                                                 1.5 * std::sin(0.43 * (1.0 + 0.37 * j) * t + 2.0 * j),
                                         kTau);
            out.gustSin[j] = static_cast<float>(g.share * std::cos(run));
            out.gustCos[j] = static_cast<float>(-g.share * std::sin(run));
        }
        const double way = towardAngle(w) + 0.16 * std::sin(kTau * t / 19.0);
        out.dir[0]       = static_cast<float>(std::cos(way));
        out.dir[1]       = static_cast<float>(std::sin(way));
        out.push         = static_cast<float>(breath(t) * w.strength);
        // The quiver's rates are whole turns an hour (quantizedRate), so the
        // clock wraps without a jump; its unevenness is taken from t itself.
        out.quiver   = static_cast<float>(std::fmod(t, 3600.0) + 0.24 * std::sin(0.61 * t) +
                                          0.13 * std::sin(1.37 * t + 1.0));
        out.strength = w.strength;
        return out;
    }

    inline void waves(const SceneWind& w, float (&out)[4][4]) {
        const double base = towardAngle(w);
        for (int j = 0; j < 4; ++j) {
            const double k = kTau / kGusts[j].length;
            out[j][0]      = static_cast<float>(k * std::cos(base + kGusts[j].turn));
            out[j][1]      = static_cast<float>(k * std::sin(base + kGusts[j].turn));
            out[j][2]      = static_cast<float>(1.7 * j);
            out[j][3]      = 0.f;
        }
    }

    // A rate rounded to a whole number of turns an hour (instance_sway.comp quantized()).
    inline float quantizedRate(float rate) { return std::floor(rate * 572.957795f + 0.5f) / 572.957795f; }

    // The shear (x, z per metre above the foot) of one instance at one moment,
    // as instance_sway.comp's shearAt().
    inline std::array<float, 2> shearAt(const Instant& w, const float (&wave)[4][4], float footX, float footZ,
                                        const float (&own)[4]) {
        float push = 0.55f;
        for (int j = 0; j < 4; ++j) {
            const float phase = wave[j][0] * footX + wave[j][1] * footZ + wave[j][2];
            push += w.gustSin[j] * std::sin(phase) + w.gustCos[j] * std::cos(phase);
        }
        push *= own[0] * w.push;
        const float a = std::sin(quantizedRate(own[2]) * w.quiver + own[3]);
        const float b = std::sin(quantizedRate(1.73f * own[2]) * w.quiver + 2.73f * own[3]);
        const float c = std::sin(quantizedRate(1.31f * own[2]) * w.quiver + 3.41f * own[3]);
        push += (0.62f * a + 0.38f * b) * own[1] * w.strength;
        const float side = c * own[1] * 0.65f * w.strength;
        return {push * w.dir[0] - side * w.dir[1], push * w.dir[1] + side * w.dir[0]};
    }

    // The most a shear can reach, per metre above the foot (the bounds are widened by it).
    inline float maxShear(const InstanceSway& s, float strength) {
        return std::abs(strength) * (2.1f * std::abs(s.lean) + 2.0f * std::abs(s.flutter));
    }

    // One instance's own lean, flutter, rate and phase, drawn from where its foot
    // stands in the mesh's frame (quantized to 1/16 m, so two parts of a plant
    // whose matrices differ by rounding draw the same).
    inline void ownOf(const InstanceSway& s, const Vector3& footInMesh, float (&own)[4]) {
        const auto cell = [](float v) { return static_cast<int64_t>(std::floor((double(v) + 0.0137) * 16.0)); };
        uint64_t   state = 0x9E3779B97F4A7C15ull;
        for (const int64_t c : {cell(footInMesh.x), cell(footInMesh.z)}) {
            state ^= static_cast<uint64_t>(c) + 0x9E3779B97F4A7C15ull + (state << 6) + (state >> 2);
        }
        const auto draw = [&state] {// splitmix64
            uint64_t z = (state += 0x9E3779B97F4A7C15ull);
            z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z ^= z >> 31;
            return static_cast<float>(double(z >> 11) * (1.0 / 9007199254740992.0));// [0, 1)
        };
        own[0] = s.lean * (0.75f + 0.50f * draw());
        own[1] = s.flutter * (0.82f + 0.38f * draw());
        own[2] = static_cast<float>(kTau) * s.flutterHz * (0.85f + 0.33f * draw());
        own[3] = static_cast<float>(kTau) * draw();
    }

}// namespace threepp::vulkan::sway

#endif//THREEPP_VULKAN_SWAY_MOTION_HPP
