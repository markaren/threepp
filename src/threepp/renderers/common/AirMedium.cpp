#include "threepp/renderers/common/AirMedium.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace threepp;

namespace {

    HeightFog inRange(HeightFog fog) {

        // A value that is not finite is taken as the default: NaN passes a clamp.
        const HeightFog standard;
        for (const auto field : {&HeightFog::density, &HeightFog::baseY, &HeightFog::falloff, &HeightFog::noiseAmount,
                                 &HeightFog::topNoise, &HeightFog::topNoiseScale, &HeightFog::topNoiseSpeed}) {
            if (!std::isfinite(fog.*field)) fog.*field = standard.*field;
        }
        fog.density = std::max(fog.density, 0.f);
        fog.falloff = std::max(fog.falloff, 1.f);
        fog.noiseAmount = std::clamp(fog.noiseAmount, 0.f, 1.f);
        fog.topNoise = std::max(fog.topNoise, 0.f);
        fog.topNoiseScale = std::max(fog.topNoiseScale, 1.f);
        return fog;
    }

}// namespace

float threepp::extinctionOf(const FogVariant& fog) {

    if (const auto* exp2 = std::get_if<FogExp2>(&fog)) return exp2->density;
    const auto& linear = std::get<Fog>(fog);
    return 1.f / std::max(linear.farPlane - linear.nearPlane, 1e-4f);
}

AirMedium threepp::airMediumOf(const Object3D& object) {

    AirMedium medium;
    const auto* scene = dynamic_cast<const Scene*>(&object);
    if (!scene) return medium;

    if (scene->fog) {
        if (const float even = extinctionOf(*scene->fog); even > 0.f) {
            medium.even = even;
            medium.colour = std::visit([](const auto& fog) { return fog.color; }, *scene->fog);
        }
    }
    if (scene->heightFog) medium.layer = inRange(*scene->heightFog);

    medium.density = medium.ownDensity() ? medium.layer->density : medium.even;
    medium.air = medium.ownDensity() ? medium.even : 0.f;
    return medium;
}

float threepp::airSeconds(double simTime) {

    static const auto start = std::chrono::steady_clock::now();
    return simTime >= 0 ? static_cast<float>(simTime) : std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
}

Vector3 threepp::topNoiseOffset(const HeightFog& layer, const Vector3& wind, float seconds) {

    const float perMetre = 1.f / layer.topNoiseScale;
    return {wind.x * seconds * perMetre, layer.topNoiseSpeed * seconds * perMetre, wind.z * seconds * perMetre};
}
