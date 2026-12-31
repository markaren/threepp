// The air of a scene as both renderers take it: Scene::fog and Scene::heightFog in one.

#ifndef THREEPP_AIRMEDIUM_HPP
#define THREEPP_AIRMEDIUM_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/scenes/Scene.hpp"

#include <optional>

namespace threepp {

    // Extinction per metre at height y: air + density * e^(-max(y - baseY, 0) / falloff).
    struct AirMedium {

        // Scene::heightFog with its values in range. Without one the air is the
        // same at every height.
        std::optional<HeightFog> layer;

        Color colour{1.f, 1.f, 1.f};// Scene::fog's
        float even = 0.f;           // Scene::fog's extinction
        float density = 0.f;        // the profile's at its base: the layer's own, or `even`
        float air = 0.f;            // `even` again, beneath a layer with a density of its own

        [[nodiscard]] bool active() const { return density > 0.f; }
        // The layer's density is its own and not Scene::fog's.
        [[nodiscard]] bool ownDensity() const { return layer && layer->density > 0.f; }
        [[nodiscard]] bool noisyTop() const { return active() && layer && layer->topNoise > 0.f; }
    };

    [[nodiscard]] AirMedium airMediumOf(const Object3D& scene);

    // Extinction per metre: FogExp2's density, or one over a Fog's span.
    [[nodiscard]] float extinctionOf(const FogVariant& fog);

    // The wind the layer's top drifts with where nothing else sets one (m/s).
    inline const Vector3 kLayerWind{8.f, 0.f, 2.f};

    // What the fog of GLRenderer moves by: the renderer's sim time, or the wall's
    // since the first call while none is set (below 0).
    [[nodiscard]] float airSeconds(double simTime);

    // heightFogDisplacedBaseY's offset (height_fog.glsl) at a time in seconds:
    // the drift in x and z, the noise's phase in y.
    [[nodiscard]] Vector3 topNoiseOffset(const HeightFog& layer, const Vector3& wind, float seconds);

}// namespace threepp

#endif//THREEPP_AIRMEDIUM_HPP
