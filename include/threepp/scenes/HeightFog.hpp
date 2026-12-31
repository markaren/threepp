// Fog that lies in a layer: dense up to a height, thinner above it.

#ifndef THREEPP_HEIGHTFOG_HPP
#define THREEPP_HEIGHTFOG_HPP

namespace threepp {

    // The height profile of a scene's air (Scene::heightFog), on GLRenderer and
    // VulkanRenderer:
    //     extinction(y) = density * e^(-max(y - baseY, 0) / falloff),
    // y the world's. Scene::fog gives the air its colour (white without one).
    // Beneath a layer that has a density of its own, Scene::fog stays as even
    // air, so far ground fades however high it stands.
    struct HeightFog {

        // Extinction per metre at and below baseY. 0: Scene::fog's density, in
        // this profile.
        float density = 0.02f;
        float baseY = 0.f;
        // The layer thins to 1/e over this height above baseY (m).
        float falloff = 80.f;

        // VulkanRenderer only: how much a drifting noise breaks up the glow of
        // point and spot lights in the layer. 0 = smooth, 1 = all noise.
        float noiseAmount = 0.6f;

        // Above 0 the top of the layer climbs and falls by up to this many
        // metres, after a filamentary 3D noise whose largest features are
        // topNoiseScale metres. It is read at the far end of each line of sight
        // and moves baseY for the whole of it. It drifts with the wind of
        // VulkanRenderer::setClouds, or at 8 m/s along x and 2 along z without
        // one, and changes in place at topNoiseSpeed m/s. The sky, particles,
        // splats and the path tracer see the layer level.
        float topNoise = 0.f;
        float topNoiseScale = 150.f;
        float topNoiseSpeed = 4.f;

        bool operator==(const HeightFog&) const = default;
    };

}// namespace threepp

#endif//THREEPP_HEIGHTFOG_HPP
