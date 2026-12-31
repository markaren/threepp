// https://github.com/mrdoob/three.js/blob/r129/src/scenes/Scene.js

#ifndef THREEPP_SCENE_HPP
#define THREEPP_SCENE_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/math/Euler.hpp"
#include "threepp/math/Vector2.hpp"

#include "threepp/scenes/Fog.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/scenes/HeightFog.hpp"

#include <memory>
#include <variant>

namespace threepp {

    class Texture;
    class CubeTexture;
    typedef std::variant<Fog, FogExp2> FogVariant;

    // The wind that swaying instanced meshes lean with (InstancedMesh::sway):
    // gusts travelling downwind over the scene, a breath that
    // freshens and falls off over some seconds and a direction that wanders a
    // little. `time` is the caller's clock in seconds, as
    // GrassMesh::Params::time: held, the plants stand still, so films and path
    // traces repeat.
    struct SceneWind {
        Vector2 toward{1.f, 0.f};// the way the air moves, in world x and z
        float strength = 0.f;    // 1: lean and flutter as each mesh sets them; 0: dead calm
        float time     = 0.f;
    };

    class Background {

    public:
        Background();
        Background(int color);
        Background(const Color& color);
        Background(const std::shared_ptr<Texture>& texture);
        Background(const std::shared_ptr<CubeTexture>& texture);

        [[nodiscard]] bool isColor() const;

        [[nodiscard]] bool isTexture() const;

        [[nodiscard]] Color& color();

        [[nodiscard]] std::shared_ptr<Texture> texture() const;

        [[nodiscard]] bool empty() const;

    private:
        bool hasValue_{false};
        std::optional<Color> color_;
        std::shared_ptr<Texture> texture_;
    };

    class Scene: public Object3D {

    public:
        Background background;
        std::shared_ptr<Texture> environment;
        std::optional<FogVariant> fog;
        // Lays the fog in a layer over the ground; drawn with or without `fog`.
        std::optional<HeightFog> heightFog;

        // three.js r146-r163 background/environment controls (same names, same
        // defaults; the defaults reproduce the renderer's output from before
        // they existed). Honoured by GLRenderer and VulkanRenderer with the same
        // conventions. Vulkan keeps one environment image (`environment`, or a
        // texture `background` when there is none) and draws that image as a
        // texture background; when the background texture stands in for the
        // environment, its lookups turn with backgroundRotation so reflections
        // match the sky. (PMREMGenerator::fromScene / RoomEnvironment remain
        // GL-only.)
        //
        // Blur of a texture background, 0 (sharp) .. 1 (fully diffuse). Blurred
        // backgrounds are read from the environment's prefiltered PMREM, so they
        // need an equirectangular or cube texture background.
        float backgroundBlurriness = 0;
        // Linear multiplier on a texture background (not on a Color background).
        float backgroundIntensity = 1;
        // Rotation of a texture background (cube / equirect).
        Euler backgroundRotation;
        // Multiplier on the IBL of every material lit by `environment` (one that
        // has no envMap of its own). threepp multiplies it with the material's
        // envMapIntensity; see GLRenderer. The environment's extracted sun
        // follows this and environmentRotation on both renderers.
        float environmentIntensity = 1;
        // Rotation of `environment`, for every material lit by it.
        Euler environmentRotation;

        std::shared_ptr<Material> overrideMaterial;

        SceneWind wind;

        bool autoUpdate = true;

        [[nodiscard]] const std::string& type() const override;

        // Background, environment, fog and override material are shared with
        // the source, not cloned.
        void copy(const Object3D& source, bool recursive = true) override;

        static std::shared_ptr<Scene> create();

    protected:
        std::shared_ptr<Object3D> createDefault() override;
    };

}// namespace threepp

#endif//THREEPP_SCENE_HPP
