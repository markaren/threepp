// Began as three.js r129's examples/js/objects/Water.js. Level water for the GL
// renderer: wind waves simulated on the GPU (an FFT ocean), a planar mirror, a
// view of what lies under the water that fades with depth into the water
// colour, Fresnel between the two, sun glitter, and whitecaps where the waves
// break.
//
// The waves are in metres, one world unit each. They displace the geometry's
// vertices, so give it vertices to move: seaGeometry() for open water, or a
// finely divided PlaneGeometry for a pond. A coarse mesh stays flat and shows
// the waves in its shading only. Set the "time" uniform (seconds) each frame to
// make them run.

#ifndef THREEPP_WATER_HPP
#define THREEPP_WATER_HPP

#include "threepp/objects/Mesh.hpp"

namespace threepp {

    class Water: public Mesh {

    public:
        struct Options {

            std::optional<unsigned int> textureWidth;
            std::optional<unsigned int> textureHeight;
            std::optional<float> clipBias;
            std::optional<float> alpha;
            std::optional<float> time;
            std::optional<Vector3> sunDirection;
            std::optional<Color> sunColor;
            std::optional<Color> waterColor;
            std::optional<Vector3> eye;
            // How strongly the waves break up the mirror image. Default 3.7.
            std::optional<float> distortionScale;
            std::optional<Side> side;
            std::optional<bool> fog;
            // The wind that raises the waves, m/s: 0 a mirror, 6 (default) a
            // breeze with waves under a metre, 15 a high sea.
            std::optional<float> windSpeed;
            // The direction the waves run, radians in the world XZ plane:
            // (cos, sin), so 0 is toward +X. Default 0.
            std::optional<float> windDirection;
            // How far the water is dragged into the crests: 0 gives round
            // swell, 1 sharp crests. Default 0.8.
            std::optional<float> choppiness;
            // How far one sees into the water, in world units. Default 6. Zero
            // is opaque water, which also saves the scene pass that draws what
            // lies below. The "visibility" uniform changes it afterwards.
            std::optional<float> visibility;
            // How much of the waves' whitecaps is drawn: 1 (default) is what
            // breaks at this wind, next to nothing under 7 m/s; 0 is none. The
            // "foam" uniform changes it afterwards.
            std::optional<float> foam;
        };

        Water(const std::shared_ptr<BufferGeometry>& geometry, const Options& options);

        [[nodiscard]] const std::string& type() const override;

        static std::shared_ptr<Water> create(
                const std::shared_ptr<BufferGeometry>& geometry,
                const Options& options = Options());

        // A clone draws its own mirror and waves: it shares the geometry, and
        // takes the source's settings into a material of its own.
        void copy(const Object3D& source, bool recursive = true) override;

        // The height of the surface (world y) over a world x, z at the current
        // "time" uniform, for things that float. Sums the strongest waves on the
        // CPU, so the smallest ripples are left out.
        [[nodiscard]] float sampleHeight(float x, float z) const;

        // sampleHeight at `count` points at once: out[i] = sampleHeight(x[i], z[i]).
        void sampleHeights(const float* x, const float* z, float* out, size_t count) const;

        // A disc of water out to `radius`, fine in the middle (0.4 m) and coarser
        // outwards (about a sixtieth of the distance from the centre), laid in
        // the XY plane like a PlaneGeometry. Move the water's x and z with a
        // camera that travels, to keep it over the fine part.
        static std::shared_ptr<BufferGeometry> seaGeometry(float radius = 10000.f);

        // How far apart its vertices are at a distance from its centre.
        [[nodiscard]] static float seaSpacing(float distance);

        ~Water() override;

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_WATER_HPP
