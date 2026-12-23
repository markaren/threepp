// https://github.com/mrdoob/three.js/blob/r129/src/materials/MeshStandardMaterial.js

#ifndef THREEPP_MESHSTANDARDMATERIAL_HPP
#define THREEPP_MESHSTANDARDMATERIAL_HPP

#include "interfaces.hpp"
#include "threepp/materials/Material.hpp"

#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"

#include <optional>
#include <utility>

namespace threepp {

    class MeshStandardMaterial
        : public virtual Material,
          public MaterialWithMap,
          public MaterialWithColor,
          public MaterialWithRoughness,
          public MaterialWithMetalness,
          public MaterialWithNormalMap,
          public MaterialWithDetailMap,
          public MaterialWithTerrainMaps,
          public MaterialWithTranslucency,
          public MaterialWithHair,
          public MaterialWithSkin,
          public MaterialWithEmissive,
          public MaterialWithBumpMap,
          public MaterialWithAoMap,
          public MaterialWithAlphaMap,
          public MaterialWithEnvMap,
          public MaterialWithLightMap,
          public MaterialWithDisplacementMap,
          public MaterialWithWireframe,
          public MaterialWithFlatShading,
          public MaterialWithVertexTangents,
          public virtual MaterialWithRefractionRatio,
          public MaterialWithMorphTargets,
          public MaterialWithDefines {

    public:
        // Typed, order-free, compiler-checked alternative to the stringly-typed
        // create({{"key", value}}) map. A typo or wrong type is a COMPILE error (not a runtime
        // "Unused material values" line or std::bad_variant_access), every field autocompletes,
        // and -- unlike C++20 designated initializers -- the fluent setters chain in ANY order,
        // matching three.js's order-free object literal:
        //
        //     auto m = MeshStandardMaterial::create(
        //         MeshStandardMaterial::Params{}
        //             .roughness(0.4f)   // order-free: roughness before color is fine
        //             .color(0xff0000)
        //             .flatShading(true));
        //
        // Only the fields you set are applied; the rest keep their constructor defaults.
        class Params : public MaterialParams<Params> {
        public:
#define TPP_PARAM(type, field)  \
    Params& field(type v) {     \
        field##_ = std::move(v);\
        return *this;           \
    }
            TPP_PARAM(Color, color)
            TPP_PARAM(float, roughness)
            TPP_PARAM(float, metalness)
            TPP_PARAM(std::shared_ptr<Texture>, map)
            TPP_PARAM(std::shared_ptr<Texture>, roughnessMap)
            TPP_PARAM(std::shared_ptr<Texture>, metalnessMap)
            TPP_PARAM(Color, emissive)
            TPP_PARAM(float, emissiveIntensity)
            TPP_PARAM(std::shared_ptr<Texture>, emissiveMap)
            TPP_PARAM(std::shared_ptr<Texture>, normalMap)
            TPP_PARAM(NormalMapType, normalMapType)
            TPP_PARAM(Vector2, normalScale)
            TPP_PARAM(std::shared_ptr<Texture>, bumpMap)
            TPP_PARAM(float, bumpScale)
            TPP_PARAM(std::shared_ptr<Texture>, aoMap)
            TPP_PARAM(float, aoMapIntensity)
            TPP_PARAM(std::shared_ptr<Texture>, displacementMap)
            TPP_PARAM(float, displacementScale)
            TPP_PARAM(float, displacementBias)
            TPP_PARAM(std::shared_ptr<Texture>, alphaMap)
            TPP_PARAM(std::shared_ptr<Texture>, lightMap)
            TPP_PARAM(float, lightMapIntensity)
            TPP_PARAM(std::shared_ptr<Texture>, envMap)
            TPP_PARAM(float, envMapIntensity)
            TPP_PARAM(float, refractionRatio)
            TPP_PARAM(bool, wireframe)
            TPP_PARAM(float, wireframeLinewidth)
            TPP_PARAM(bool, flatShading)
            TPP_PARAM(bool, vertexTangents)
#undef TPP_PARAM

        private:
            friend class MeshStandardMaterial;

            std::optional<Color> color_;
            std::optional<float> roughness_;
            std::optional<float> metalness_;
            std::shared_ptr<Texture> map_;
            std::shared_ptr<Texture> roughnessMap_;
            std::shared_ptr<Texture> metalnessMap_;
            std::optional<Color> emissive_;
            std::optional<float> emissiveIntensity_;
            std::shared_ptr<Texture> emissiveMap_;
            std::shared_ptr<Texture> normalMap_;
            std::optional<NormalMapType> normalMapType_;
            std::optional<Vector2> normalScale_;
            std::shared_ptr<Texture> bumpMap_;
            std::optional<float> bumpScale_;
            std::shared_ptr<Texture> aoMap_;
            std::optional<float> aoMapIntensity_;
            std::shared_ptr<Texture> displacementMap_;
            std::optional<float> displacementScale_;
            std::optional<float> displacementBias_;
            std::shared_ptr<Texture> alphaMap_;
            std::shared_ptr<Texture> lightMap_;
            std::optional<float> lightMapIntensity_;
            std::shared_ptr<Texture> envMap_;
            std::optional<float> envMapIntensity_;
            std::optional<float> refractionRatio_;
            std::optional<bool> wireframe_;
            std::optional<float> wireframeLinewidth_;
            std::optional<bool> flatShading_;
            std::optional<bool> vertexTangents_;
        };

        // Flat water under a rotor downwash (VulkanRenderer::setDownwash):
        // > 0 makes the G-buffer normal take the downwash's concentric rings
        // and its struck disc's roughness, scaled by this value (1 = as
        // tuned). 0 (default) = off. Vulkan deferred G-buffer only; ray hits
        // on the surface and the GL renderer see the plain normal. An edit
        // after the first render shows on the next frame, as for any
        // material value.
        float ripples = 0.f;

        // Running water whose mesh carries its own flow (objects/River.hpp, or
        // any shallow-water surface). > 0 turns the flow mode on, in both
        // renderers: the mesh's "uv2" holds the water's velocity in m/s along
        // world x and z, its "uv" the foam (0..1) and the depth (m, 0 where it
        // is not known). The normal map is laid over world XZ at flowTile
        // metres a tile (down the face where the water falls) and carried along
        // that velocity in two phases flowPeriod seconds long, crossfaded (the
        // classic flow map, but the flow is the simulation's, so the ripples
        // move with the water); flow scales their tilt, which also grows with
        // the speed. Foam, broken up by the normal map's alpha (a foam pattern
        // carried with the ripples), turns the surface white toward
        // flowFoamAlbedo and rough, and on a transmissive material takes
        // flowFoam of its transmission (white water is opaque). flowTime is the
        // clock in seconds: a River sets it, for a mesh of your own set it
        // every frame. 0 (default) = off, as it is without a normal map.
        float flow = 0.f;
        float flowTile = 0.5f;
        float flowPeriod = 1.f;
        float flowTime = 0.f;
        float flowFoam = 1.f;
        float flowFoamAlbedo = 0.8f;

        [[nodiscard]] const std::string& type() const override;

        static std::shared_ptr<MeshStandardMaterial> create(const std::unordered_map<std::string, MaterialValue>& values = {});

        static std::shared_ptr<MeshStandardMaterial> create(const Params& params);

    protected:
        MeshStandardMaterial();

        std::shared_ptr<Material> createDefault() const override;

        void copyInto(Material& material) const override;

        bool setValue(const std::string& key, const MaterialValue& value) override;
    };

}// namespace threepp

#endif//THREEPP_MESHSTANDARDMATERIAL_HPP
