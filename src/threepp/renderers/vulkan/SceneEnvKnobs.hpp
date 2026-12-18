// SceneEnvKnobs — the Vulkan renderer's reading of three.js's five scene
// environment/background controls (Scene::environmentIntensity,
// environmentRotation, backgroundIntensity, backgroundRotation,
// backgroundBlurriness), resolved once per frame with GLRenderer's
// conventions (commit 9804c236):
//
//  - a rotation R = makeRotationFromEuler(euler) takes ENV directions to WORLD
//    ones; every lookup uses its transpose (world -> env), and the extracted
//    env sun is turned by R itself, so it is reported in world space;
//  - environmentIntensity MULTIPLIES material.envMapIntensity (as on GL);
//  - the background knobs apply only to a TEXTURE background (GL leaves a
//    Color background alone).
//
// Vulkan has one environment image: scene.environment, or the background
// texture when there is none. In that fallback the image IS the background,
// so its lookups turn with backgroundRotation, keeping a mirror's reflection
// on the sky it reflects (GL has no counterpart: with no scene.environment a
// GL material gets no IBL at all).

#ifndef THREEPP_VULKAN_SCENE_ENV_KNOBS_HPP
#define THREEPP_VULKAN_SCENE_ENV_KNOBS_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Euler.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>

namespace threepp::vulkan {

    // How far a change of the environment must go in one frame for the temporal
    // histories to restart. Under it (a fade, a turning sky) they are kept, but
    // short (envHistoryCap).
    inline constexpr float kEnvJumpShare = 0.25f;// of the larger of the two values
    inline constexpr float kEnvJumpFloor = 0.05f;// and no smaller than this

    inline bool envValueJumped(float a, float b) {
        const float top = std::max(std::abs(a), std::abs(b));
        return std::abs(a - b) > std::max(kEnvJumpShare * top, kEnvJumpFloor);
    }

    // A background colour that lights the scene: some channel moved that far,
    // measured against the brightest one.
    inline bool envColourJumped(const Color& a, const Color& b) {
        const float top  = std::max({a.r, a.g, a.b, b.r, b.g, b.b});
        const float step = std::max({std::abs(a.r - b.r), std::abs(a.g - b.g), std::abs(a.b - b.b)});
        return step > std::max(kEnvJumpShare * top, kEnvJumpFloor);
    }

    // The share of an intensity, or of the brightest channel of a colour, that
    // one frame moved it.
    inline float envValueRate(float a, float b) {
        return std::abs(a - b) / std::max({std::abs(a), std::abs(b), kEnvJumpFloor});
    }
    inline float envColourRate(const Color& a, const Color& b) {
        const float top = std::max({a.r, a.g, a.b, b.r, b.g, b.b, kEnvJumpFloor});
        return std::max({std::abs(a.r - b.r), std::abs(a.g - b.g), std::abs(a.b - b.b)}) / top;
    }

    // The longest history (frames) the accumulators keep while the environment
    // moves `rate` a frame, so that what they show lags it by under 2 %. Faster
    // than 2 % a frame it is 1: a restart without its drain. A slow change keeps
    // a long, steady history. 0: it did not move, no cap.
    inline float envHistoryCap(float rate) {
        return rate > 0.f ? std::max(1.f, 0.02f / rate) : 0.f;
    }

    struct SceneEnvKnobs {
        // Env -> world rotation, column-major 3x3 (the Euler's own rotation).
        float envToWorld[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        bool  envRotActive = false;
        float envIntensity = 1.f;
        float bgToWorld[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        bool  bgRotActive = false;
        float bgIntensity  = 1.f;
        float bgBlurriness = 0.f;

        // Column-major world -> env (the transpose), as the GLSL mat3 columns.
        static void worldToEnvColumns(const float envToWorld[9], float out[9]) {
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < 3; ++r) out[c * 3 + r] = envToWorld[r * 3 + c];
        }

        // Rotate an env-space direction to world space (the env sun).
        void envDirToWorld(const float in[3], float out[3]) const {
            for (int r = 0; r < 3; ++r)
                out[r] = envToWorld[0 * 3 + r] * in[0] + envToWorld[1 * 3 + r] * in[1] + envToWorld[2 * 3 + r] * in[2];
        }

        bool operator==(const SceneEnvKnobs& o) const {
            return std::equal(envToWorld, envToWorld + 9, o.envToWorld) && envRotActive == o.envRotActive &&
                   envIntensity == o.envIntensity && std::equal(bgToWorld, bgToWorld + 9, o.bgToWorld) &&
                   bgRotActive == o.bgRotActive && bgIntensity == o.bgIntensity && bgBlurriness == o.bgBlurriness;
        }
        bool operator!=(const SceneEnvKnobs& o) const { return !(*this == o); }

        // A change since `prev`, one frame before, too large to follow: an
        // intensity jump, a turn of more than 10 degrees or a quarter of the
        // blur range.
        [[nodiscard]] bool jumpedFrom(const SceneEnvKnobs& prev) const {
            constexpr float kTurn = math::PI / 18.f;
            return envValueJumped(envIntensity, prev.envIntensity) || envValueJumped(bgIntensity, prev.bgIntensity) ||
                   std::abs(bgBlurriness - prev.bgBlurriness) > 0.25f ||
                   turn(envToWorld, prev.envToWorld) > kTurn || turn(bgToWorld, prev.bgToWorld) > kTurn;
        }

        // How far the light moved since `prev` (envHistoryCap's rate): the
        // environment's intensity and its turn, 60 degrees counting as a whole.
        // The background knobs change only what is drawn behind the scene.
        [[nodiscard]] float lightingRateFrom(const SceneEnvKnobs& prev) const {
            return std::max(envValueRate(envIntensity, prev.envIntensity),
                            turn(envToWorld, prev.envToWorld) / (math::PI / 3.f));
        }

        // The angle between two rotations: |A - B| = 2 sqrt(2) sin(angle / 2),
        // which holds its precision at the small turns of one frame.
        static float turn(const float a[9], const float b[9]) {
            float d2 = 0.f;
            for (int i = 0; i < 9; ++i) d2 += (a[i] - b[i]) * (a[i] - b[i]);
            return 2.f * std::asin(std::min(1.f, std::sqrt(d2 / 8.f)));
        }

        static SceneEnvKnobs fromScene(const Object3D& scene) {
            SceneEnvKnobs k;
            const auto* sc = dynamic_cast<const Scene*>(&scene);
            if (!sc) return k;

            const auto rotation = [](const Euler& e, float out[9]) {
                if (static_cast<float>(e.x) == 0 && static_cast<float>(e.y) == 0 && static_cast<float>(e.z) == 0)
                    return false;
                Matrix4 m;
                m.makeRotationFromEuler(e);
                for (int c = 0; c < 3; ++c)
                    for (int r = 0; r < 3; ++r) out[c * 3 + r] = m.elements[c * 4 + r];
                return true;
            };

            const bool textureBackground = sc->background.isTexture();
            if (textureBackground) {
                k.bgRotActive  = rotation(sc->backgroundRotation, k.bgToWorld);
                k.bgIntensity  = sc->backgroundIntensity;
                k.bgBlurriness = std::clamp(sc->backgroundBlurriness, 0.f, 1.f);
            }
            const bool envIsBackground = !sc->environment && textureBackground;
            if (envIsBackground) {
                k.envRotActive = k.bgRotActive;
                std::copy(k.bgToWorld, k.bgToWorld + 9, k.envToWorld);
            } else {
                k.envRotActive = rotation(sc->environmentRotation, k.envToWorld);
            }
            k.envIntensity = sc->environmentIntensity;
            return k;
        }
    };

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_SCENE_ENV_KNOBS_HPP
