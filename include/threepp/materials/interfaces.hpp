
#ifndef THREEPP_INTERFACES_HPP
#define THREEPP_INTERFACES_HPP

#include "threepp/materials/Material.hpp"
#include "threepp/materials/MaterialParams.hpp"

#include "threepp/textures/Texture.hpp"

#include <array>

namespace threepp {

    struct MaterialWithColor: virtual Material {

        Color color;

        explicit MaterialWithColor(Color color): color(color) {}
    };

    struct MaterialWithRotation: virtual Material {

        float rotation{};
    };

    struct MaterialWithClipping: virtual Material {

        bool clipping;

        explicit MaterialWithClipping(bool clipping): clipping(clipping) {}
    };

    struct MaterialWithLights: virtual Material {

        bool lights;

        explicit MaterialWithLights(bool lights): lights(lights) {}
    };

    struct MaterialWithSize: virtual Material {

        float size;
        bool sizeAttenuation;

        MaterialWithSize(float size, bool sizeAttenuation): size(size), sizeAttenuation(sizeAttenuation) {}
    };

    struct MaterialWithLineWidth: virtual Material {

        float linewidth;

        explicit MaterialWithLineWidth(float linewidth): linewidth(linewidth) {}
    };

    struct MaterialWithEmissive: virtual Material {

        Color emissive;
        float emissiveIntensity;
        std::shared_ptr<Texture> emissiveMap;

        MaterialWithEmissive(Color emissive, float emissiveIntensity): emissive(emissive), emissiveIntensity(emissiveIntensity) {}
    };

    struct MaterialWithSpecular: virtual Material {

        Color specular;
        float shininess;

        MaterialWithSpecular(Color specular, float shininess): specular(specular), shininess(shininess) {}
    };

    struct MaterialWithRefractionRatio: virtual Material {

        float refractionRatio;

        explicit MaterialWithRefractionRatio(float refractionRatio): refractionRatio(refractionRatio) {}
    };

    // MaterialWithRefractionRatio is a VIRTUAL base here (and in
    // MeshStandardMaterial) so that MeshPhysicalMaterial -- which reaches it
    // both through MeshStandardMaterial and through this mixin -- ends up with
    // exactly one refractionRatio. With two, `material->refractionRatio` was
    // ambiguous, dynamic_cast<MaterialWithRefractionRatio*> returned null (so
    // ObjectLoader/ObjectExporter skipped the field entirely), and the GL
    // renderer read a different copy than the one setValues() wrote.
    //
    // Consequence of the virtual base: every concrete material that inherits
    // this mixin must name MaterialWithRefractionRatio in its own ctor
    // init-list, since it has no default ctor and only the most-derived class
    // initializes a virtual base.
    struct MaterialWithReflectivity: virtual Material, virtual MaterialWithRefractionRatio {

        float reflectivity;

        MaterialWithReflectivity(float reflectivity, float refractionRatio): MaterialWithRefractionRatio(refractionRatio), reflectivity(reflectivity) {}
    };

    struct MaterialWithWireframe: virtual Material {

        bool wireframe;
        float wireframeLinewidth;

        MaterialWithWireframe(bool wireframe, float wireframeLinewidth): wireframe(wireframe), wireframeLinewidth(wireframeLinewidth) {}
    };

    struct MaterialWithMap: virtual Material {

        std::shared_ptr<Texture> map;
    };

    struct MaterialWithAlphaMap: virtual Material {

        std::shared_ptr<Texture> alphaMap;
    };

    struct MaterialWithSpecularMap: virtual Material {

        std::shared_ptr<Texture> specularMap;
    };

    struct MaterialWithEnvMap: virtual Material {

        float envMapIntensity;// Only used by MeshStandardMaterial
        std::shared_ptr<Texture> envMap;

        explicit MaterialWithEnvMap(float envMapIntensity = 1.f): envMapIntensity(envMapIntensity) {}
    };

    struct MaterialWithGradientMap: virtual Material {

        std::shared_ptr<Texture> gradientMap;
    };

    struct MaterialWithAoMap: virtual Material {

        std::shared_ptr<Texture> aoMap;
        float aoMapIntensity;

        explicit MaterialWithAoMap(float aoMapIntensity): aoMapIntensity(aoMapIntensity) {}
    };

    struct MaterialWithBumpMap: virtual Material {

        std::shared_ptr<Texture> bumpMap;
        float bumpScale;

        explicit MaterialWithBumpMap(float bumpScale): bumpScale(bumpScale) {}
    };

    struct MaterialWithLightMap: virtual Material {

        std::shared_ptr<Texture> lightMap;
        float lightMapIntensity;

        explicit MaterialWithLightMap(float lightMapIntensity): lightMapIntensity(lightMapIntensity) {}
    };

    struct MaterialWithDisplacementMap: virtual Material {

        std::shared_ptr<Texture> displacementMap;
        float displacementScale;
        float displacementBias;

        MaterialWithDisplacementMap(float displacementScale, float displacementBias): displacementScale(displacementScale), displacementBias(displacementBias) {}
    };

    struct MaterialWithNormalMap: virtual Material {

        std::shared_ptr<Texture> normalMap;
        NormalMapType normalMapType;
        Vector2 normalScale;

        MaterialWithNormalMap(NormalMapType normalMapType, Vector2 normalScale): normalMapType(normalMapType), normalScale(normalScale) {}
    };

    // threepp extension (no three.js equivalent). Tiled detail albedo layered
    // over the base `map` at close range — the game-engine answer to large
    // surfaces (terrain) whose unique-texel macro texture is inevitably
    // coarse per meter. Sampled WORLD-anchored (worldPos.xz * detailRepeat,
    // not mesh UVs) so tiles of any size share one seamless detail field.
    // Texture convention: LINEAR color space, 0.5 = neutral; the shader
    // applies albedo *= mix(1, 2*detail, strength*fade) and fades the layer
    // out once a repeat approaches pixel scale (no distant tiling patterns).
    // Consumed by the Vulkan deferred renderer's raster G-buffer only
    // (secondary rays skip it — a primary-visibility embellishment).
    struct MaterialWithDetailMap: virtual Material {

        std::shared_ptr<Texture> detailMap;
        float detailRepeat;  // repeats per world meter (XZ-anchored)
        float detailStrength;// 0..1 modulation strength

        // Optional detail NORMAL + ROUGHNESS layer, sharing the same world-XZ
        // stochastic projection as detailMap (Vulkan deferred G-buffer only).
        // RGBA, LINEAR: RGB = tangent-space normal (0.5 = flat), A = roughness
        // modulation (0.5 = neutral, shader applies roughness *= mix(1, 2*A,
        // detailRoughStrength*fade)). Both terms fade with distance like the
        // albedo layer, so they never shimmer far away. Inert when null.
        std::shared_ptr<Texture> detailNormalMap;
        float detailNormalScale = 1.f;   // tangent-space xy perturbation scale
        float detailRoughStrength = 0.6f;// 0..1 roughness modulation strength

        MaterialWithDetailMap(float detailRepeat, float detailStrength)
            : detailRepeat(detailRepeat), detailStrength(detailStrength) {}
    };

    // threepp extension (no three.js equivalent). Terrain splat shading: the
    // mesh's `map` stays the coarse per-tile MACRO colour (splat bands, baked
    // AO/macro variation, painted roads), and this interface adds what resolves
    // the surface at SCREEN density instead of bake density:
    //   • terrainWeightMap  — RGBA, LINEAR, mesh UVs: coverage weight of up to
    //     four structure bands (e.g. grass/rock/scree/snow), baked with the
    //     macro colour. Selects which band texture sets shade each pixel.
    //   • terrainNormalMap  — RGB, LINEAR, mesh UVs: WORLD-space surface normal
    //     (n*0.5+0.5). Replaces the interpolated vertex normal in the G-buffer:
    //     mip selection band-limits it per screen footprint, so tiles baked at
    //     different LOD densities agree at their shared border (per-vertex
    //     normals cannot — their finite-difference epsilon tracks tile
    //     resolution and jumps across a LOD seam).
    //   • band sets — per band, a repeating 0.5-neutral albedo overlay (A =
    //     material HEIGHT for height-based band blending) and a normal +
    //     roughness map (RGB tangent normal, A = roughness modulation), sampled
    //     world-XZ anchored with the detail layer's stochastic tiling +
    //     triplanar machinery, at a per-band repeat rate. Per-band base
    //     roughness REPLACES the material roughness where bands cover.
    // Consumed by the Vulkan deferred renderer's raster G-buffer only; every
    // other renderer/path ignores it (tiles then show the macro `map`).
    struct MaterialWithTerrainMaps: virtual Material {

        static constexpr int kTerrainBands = 4;

        std::shared_ptr<Texture> terrainWeightMap; // RGBA band weights (mesh UVs)
        std::shared_ptr<Texture> terrainNormalMap; // world-space normal (mesh UVs)

        // Per-band repeating texture sets (LINEAR; null band = inert).
        std::array<std::shared_ptr<Texture>, kTerrainBands> terrainBandAlbedo{};     // 0.5-neutral, A = height
        std::array<std::shared_ptr<Texture>, kTerrainBands> terrainBandNormalRough{};// RGB normal, A = rough mod
        std::array<float, kTerrainBands> terrainBandRepeat{0.5f, 0.5f, 0.5f, 0.5f}; // repeats per world metre
        std::array<float, kTerrainBands> terrainBandRoughness{0.9f, 0.9f, 0.9f, 0.9f};// base roughness per band

        float terrainBandStrength = 1.f;    // 0..1 albedo-overlay modulation
        float terrainBandNormalScale = 1.f; // tangent xy perturbation scale
        float terrainBandRoughStrength = 0.6f;// 0..1 roughness modulation strength
        float terrainHeightBlend = 6.f;     // height-blend sharpness (0 = plain linear)

        // What the ground carries where its plants are no longer drawn. Past
        // terrainFarStart metres from the eye each band's share of the albedo
        // is multiplied toward that band's terrainBandFarTint (linear rgb),
        // in full from terrainFarEnd on. The tint is the colour the band's
        // vegetation gives the ground seen from a distance (a meadow's grass,
        // a forest floor's heath), so a carpet of plants that ends at a
        // streaming radius hands over to ground of its own colour instead of
        // to the bare soil under it, and near the eye the ground between the
        // plants keeps its own. The distance is from the camera of the view
        // being drawn. terrainFarEnd <= terrainFarStart (the default) = off.
        std::array<Color, kTerrainBands> terrainBandFarTint{};// Color() is white
        float terrainFarStart = 0.f;
        float terrainFarEnd = 0.f;

        [[nodiscard]] bool terrainMapsActive() const {
            return terrainWeightMap != nullptr &&
                   (terrainBandAlbedo[0] || terrainBandNormalRough[0]);
        }
    };

    // Thin-leaf / foliage two-sided subsurface. Light reaching the BACK of a thin
    // card is partially transmitted to the front, so backlit canopies GLOW rather
    // than going flat-dark. Consumed by the Vulkan renderer only: where the leaf is
    // seen, in a mirror or a pane too, a sun term (wrap back-light + view-dependent
    // forward scatter) plus the light that reaches it from behind; in the light
    // that bounces between surfaces, and in the path tracer, what the leaf passes on
    // of every light. The GL renderer and the lidar ignore it. translucency == 0 →
    // no effect at all.
    struct MaterialWithTranslucency: virtual Material {

        float translucency = 0.f;         // 0..1 transmission strength (0 = off)
        Color translucencyColor{1, 1, 1}; // tint applied to the transmitted light
    };

    // Hair cards: alpha-tested strips that each carry a clump of strands, the
    // strands running along the card's v (the texture's root at high v). The
    // Vulkan deferred renderer shades them as hair: a sheen that runs along the
    // strand (a white lobe and one in the hair's colour, both broad and weak: a
    // narrow one glints off single cards), light through the hair (a little MaterialWithTranslucency is added when
    // none is set), shadow rays that a card dims instead of stopping, and
    // bounce light that sees past the cards next to it. The GL renderer and
    // the ray-hit shading paths shade the cards as before. A glTF material
    // says it with extras {"threepp_hair": <0..1>}. 0 = off.
    struct MaterialWithHair: virtual Material {

        float hair = 0.f;// 0..1: how much of the hair shading (0 = a plain surface)
    };

    // Skin: light that goes in and comes out a few millimetres away, red light
    // furthest. The Vulkan deferred renderer shades a skin surface's direct
    // light with a profile of human skin (d'Eon and Luebke's six Gaussians)
    // pre-integrated round the surface's curvature (Penner): the edge between
    // light and shadow is wider and turns red, more where the surface bends
    // sharply (nose, lips, ears). The diffuse light sees the normal map less
    // the wider a part of the profile is, so pores and fine bumps fade from the
    // red light and stay in the blue; the specular keeps the full normal map.
    // Under DLSS Ray Reconstruction a cast shadow's edge on skin turns red too.
    // Thin parts lit from behind (ears, nostrils) let the light through, by a
    // ray that measures how thick they are. skinScatter scales every distance
    // of the profile (1 = human skin, scene units in metres). The GL renderer
    // and the ray-hit shading paths shade skin as a plain surface; a material
    // that is hair as well is shaded as hair. A glTF material says it with
    // extras {"threepp_skin": <0..1>} and optionally
    // {"threepp_skin_scatter": <x>}. 0 = off.
    struct MaterialWithSkin: virtual Material {

        float skin = 0.f;        // 0..1: how much of the skin shading (0 = a plain surface)
        float skinScatter = 1.f; // how far light spreads under it, as a multiple of human skin's
    };

    struct MaterialWithMatCap: virtual Material {

        std::shared_ptr<Texture> matcap;
    };

    struct MaterialWithRoughness: virtual Material {

        float roughness;
        std::shared_ptr<Texture> roughnessMap;

        explicit MaterialWithRoughness(float roughness): roughness(roughness) {}
    };

    struct MaterialWithMetalness: virtual Material {

        float metalness;
        std::shared_ptr<Texture> metalnessMap;

        explicit MaterialWithMetalness(float metalness): metalness(metalness) {}
    };

    struct MaterialWithThickness: virtual Material {

        // The thickness of the volume beneath a transmissive surface, in the
        // mesh's units: three.js's and glTF's (KHR_materials_volume) meaning.
        // 0 (the default) = THIN-WALLED: the surface is a sheet with nothing
        // inside it (a window, a visor, a lens of a pair of glasses), and what
        // is behind it is seen straight through. > 0 = the surface BOUNDS a
        // volume (a glass ball, a bottle, a block of ice): light refracts on
        // the way in and again on the way out. The rasterizer (GL) offsets its
        // refraction and absorbs over this distance; the ray tracers trace the
        // mesh itself, so for them only "0 or not" matters.
        float thickness = 0;
        std::shared_ptr<Texture> thicknessMap;
    };

    struct MaterialWithClearcoat: virtual Material {

        float clearcoat = 0;
        std::shared_ptr<Texture> clearcoatMap;
        float clearcoatRoughness = 0;
        std::shared_ptr<Texture> clearcoatRoughnessMap;
        Vector2 clearcoatNormalScale{1, 1};
        std::shared_ptr<Texture> clearcoatNormalMap;
    };

    struct MaterialWithTransmission: virtual Material {

        float transmission = 0;
        float ior = 1.5f;
        float dispersion = 0;
        std::shared_ptr<Texture> transmissionMap;
    };

    struct MaterialWithAttenuation: virtual Material {

        float attenuationDistance = 0;
        Color attenuationColor{1, 1, 1};

        // ── Volume IN-SCATTER (the other half of the medium) ─────────────────
        // attenuationColor/attenuationDistance describe what the medium TAKES
        // OUT of a ray (Beer-Lambert absorption). These two describe what it
        // puts BACK IN: single scattering off suspended matter. Glacial and
        // silty water is bright turquoise BECAUSE of rock flour scattering the
        // skylight sideways into the eye, which absorption cannot produce at
        // any parameter value (it can only ever darken).
        //
        //   scatterColor    — single-scattering albedo weight per channel
        //                     (σ_s direction: which wavelengths scatter).
        //   scatterDistance — mean free path in METRES, i.e. 1/σ_s. 0 = OFF.
        //
        // scatterDistance == 0 is the default and every arithmetic path that
        // reads these is gated on it being > 0, so existing materials render
        // bit-identically. Consumed by the Vulkan deferred WATER body only
        // (deferred_shade_50_water_glass.glsl); the GL renderer and the path
        // tracer ignore both fields.
        float scatterDistance = 0;
        Color scatterColor{0, 0, 0};
    };

    struct MaterialWithSheen: virtual Material {

        Color sheenColor{0, 0, 0};
        float sheenRoughness{0.f};
    };

    struct MaterialWithIridescence: virtual Material {

        float iridescence = 0.f;            // 0..1 layer intensity
        float iridescenceIOR = 1.3f;        // thin-film IOR (1.0..2.5 typical)
        float iridescenceThicknessNm = 400.f;// thin-film thickness in nanometers
    };

    // A planar mirror of the scene as the material's specular environment:
    // what the GL renderer's PlanarReflection helper renders into its target,
    // with the matrix that takes a WORLD position to that target's texture
    // coordinates (bias * projection * view of the mirrored camera). Where the
    // mirror holds a drawn pixel (alpha 1) it replaces the environment map's
    // reflection; where it holds nothing (alpha 0, the target is cleared to
    // transparent) the environment stays. The lookup is pushed about by the
    // shading normal's tilt off the geometric normal, so a normal-mapped
    // surface (water) breaks the mirror up the way objects/Water does:
    // planarReflectionDistortion is the world offset in metres per unit tilt.
    // Null here means no mirror and the unchanged shader.
    struct MaterialWithPlanarReflection: virtual Material {

        std::shared_ptr<Texture> planarReflection;
        Matrix4 planarReflectionMatrix;
        float planarReflectionDistortion = 2.f;
    };

    struct MaterialWithPbrSpecular: virtual Material {

        float specularIntensity{1.f};
        Color specularColor{1, 1, 1};
    };

    struct MaterialWithCombine: virtual Material {

        CombineOperation combine;

        explicit MaterialWithCombine(CombineOperation combine): combine(combine) {}
    };

    struct MaterialWithDepthPacking: virtual Material {

        DepthPacking depthPacking;

        explicit MaterialWithDepthPacking(DepthPacking depthPacking): depthPacking(depthPacking) {}
    };

    struct MaterialWithFlatShading: virtual Material {

        bool flatShading;

        explicit MaterialWithFlatShading(bool flatShading): flatShading(flatShading) {}
    };

    struct MaterialWithVertexTangents: virtual Material {

        bool vertexTangents;

        explicit MaterialWithVertexTangents(bool vertexTangents): vertexTangents(vertexTangents) {}
    };

    struct MaterialWithDefines: virtual Material {

        std::unordered_map<std::string, std::string> defines;
    };

    struct MaterialWithMorphTargets: virtual Material {

        bool morphTargets = false;
        bool morphNormals = false;
    };

}// namespace threepp


#endif//THREEPP_INTERFACES_HPP
