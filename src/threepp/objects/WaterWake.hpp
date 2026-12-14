// What vessels do to the GL water: their footprints in it, and an ocean's wake
// field (DisplacedMesh::WakeField), the foam, air, churn and calm they leave
// behind and the waves they make. The model of the Vulkan renderer's
// wake_field.comp and wake_ripple.comp, in fragment passes, and of what its
// displacement and shade make of them. KEEP IN SYNC. Private to the water.
//
// All patches are stepped at once, side by side in one texture.

#ifndef THREEPP_WATERWAKE_HPP
#define THREEPP_WATERWAKE_HPP

#include "WaterPass.hpp"

#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace threepp {

    class WaterWake {

    public:
        // Whether the ocean has a vessel in it, or anything that leaves a wake.
        [[nodiscard]] static bool wanted(const DisplacedMesh& ocean);

        // Takes the footprints of the ocean's vessels. `spacing` is how far
        // apart the water's vertices are at a world x, z.
        static void setHulls(const DisplacedMesh& ocean, UniformMap& uniforms, const std::function<float(float, float)>& spacing);

        // Moves what the producers have left on the water to `time`, and points
        // the uniforms at it.
        void simulate(Renderer& renderer, const DisplacedMesh& ocean, float time, UniformMap& uniforms);

        // What the water's two stages declare under VESSELS. They need
        // WaterFoam::splineSource before them.
        static const std::string& vertexSource();
        static const std::string& fragmentSource();

    private:
        static constexpr int kPatches = static_cast<int>(DisplacedMesh::kMaxWakePatches);
        static constexpr int kSources = static_cast<int>(DisplacedMesh::kMaxWakeSources);

        // One patch, as the last step left it.
        struct Patch {
            float size = 0.f, x = 0.f, z = 0.f;
            float rippleSize = 0.f;
            bool rippling = false;// its waves have been running
            bool touching = false;// and a ship's thickness makes them: they stand against her side
            float quiet = 0.f, speed = 0.f;
        };
        std::array<Patch, kPatches> patches_;

        bool running_ = false;
        float time_ = 0.f;
        int resolution_ = 0, rippleResolution_ = 0;
        int columns_ = 0;// patches the textures have room for

        WaterPass pass_;
        std::shared_ptr<ShaderMaterial> copy_, carry_, correct_, settle_;
        std::shared_ptr<ShaderMaterial> turn_, pack_, butterfly_, show_, sponge_, back_;
        std::array<std::shared_ptr<RenderTarget>, 3> state_;// foam, air, churn (m/s), calm
        std::array<std::shared_ptr<RenderTarget>, 2> flow_; // the water's mean flow, m/s
        std::array<std::shared_ptr<RenderTarget>, 2> sea_;  // the wake's waves by wavenumber, and the still dents
        std::array<std::shared_ptr<RenderTarget>, 2> work_;
        std::shared_ptr<RenderTarget> ripples_;// slope x, slope z, their squares' sum, height
        // Where each patch of the state and of the ripples lies, and how the state is drawn.
        std::vector<float> wakePlace_ = std::vector<float>(kPatches * 4), ripplePlace_ = std::vector<float>(kPatches * 4);
        Vector4 look_;
        std::shared_ptr<DataTexture> sources_;

        void createPasses();
        void fit(Renderer& renderer, int columns);
        void transform(Renderer& renderer);
        void bind(UniformMap& uniforms) const;
    };

}// namespace threepp

#endif//THREEPP_WATERWAKE_HPP
