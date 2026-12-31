
#include "threepp/renderers/gl/ProgramParameters.hpp"

#include "threepp/renderers/Renderer.hpp"
#include "threepp/renderers/gl/GLFogLight.hpp"
#include "threepp/renderers/gl/GLMorphTargets.hpp"
#include "threepp/renderers/gl/GLUtils.hpp"
#include "threepp/renderers/shaders/ShaderLib.hpp"

#include "threepp/materials/RawShaderMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/TypeCast.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

using namespace threepp;
using namespace threepp::gl;

namespace {

    ColorSpace getTextureEncodingFromMap(const std::shared_ptr<Texture>& map) {

        return map ? map->colorSpace : ColorSpace::Linear;
    }

}// namespace

namespace {

    // Whether `drawing` may move or thin out `mesh`: both it and the mesh's own
    // material are the renderer's shading. A shader of the application's places
    // and discards for itself, and the shadow must not leave that picture.
    bool ownShading(const Mesh& mesh, Material* drawing) {

        const auto builtIn = [](Material* m) { return !m->is<ShaderMaterial>() && !m->is<RawShaderMaterial>(); };
        const auto own = mesh.material();
        return builtIn(drawing) && (!own || builtIn(own.get()));
    }

}// namespace

bool ProgramParameters::coloursInstances(Object3D* object) {

    // asked on every draw: typeCast, not a dynamic_cast through the virtual base
    const auto mesh = utils::typeCast<InstancedMesh>(object);
    return mesh && mesh->instanceColor();
}

bool ProgramParameters::sways(Object3D* object, Material* material) {

    const auto instanced = utils::typeCast<InstancedMesh>(object);
    return instanced && instanced->sway.has_value() && ownShading(*instanced, material);
}

bool ProgramParameters::bends(Object3D* object, Material* material) {

    const auto grass = utils::typeCast<GrassMesh>(object);
    if (!grass || !ownShading(*grass, material)) return false;
    const auto geometry = grass->geometry();
    return geometry && geometry->hasAttribute("heightFrac");
}

int ProgramParameters::fades(Object3D* object, Material* material) {

    const auto mesh = utils::typeCast<Mesh>(object);
    if (!mesh) return 0;
    const auto instanced = utils::typeCast<InstancedMesh>(object);
    const int fade = instanced && instanced->instanceFade() ? 2 : mesh->fade() < 1.f ? 1 : 0;
    return fade && ownShading(*mesh, material) ? fade : 0;
}

ProgramParameters::ProgramParameters(
        const Renderer& renderer,
        const ShadowConfig& shadowConfig,
        const RendererCapabilities& capabilities,
        const GLClipping& clipping,
        const Lights::LightState& lights,
        size_t numShadows,
        Object3D* object,
        Scene* scene,
        Material* material,
        Texture* resolvedEnvMap,
        const std::unordered_map<std::string, std::string>& shaderIDs,
        ColorSpace outputColorSpace,
        ToneMapping toneMapping,
        const MorphLayout& morph) {

    auto mapMaterial = dynamic_cast<MaterialWithMap*>(material);
    auto alphaMaterial = dynamic_cast<MaterialWithAlphaMap*>(material);
    auto aomapMaterial = dynamic_cast<MaterialWithAoMap*>(material);
    auto bumpmapMaterial = dynamic_cast<MaterialWithBumpMap*>(material);
    auto matcapMaterial = dynamic_cast<MaterialWithMatCap*>(material);
    auto gradientMaterial = dynamic_cast<MaterialWithGradientMap*>(material);
    auto envmapMaterial = dynamic_cast<MaterialWithEnvMap*>(material);
    auto lightmapMaterial = dynamic_cast<MaterialWithLightMap*>(material);
    auto emissiveMaterial = dynamic_cast<MaterialWithEmissive*>(material);
    auto normalMaterial = dynamic_cast<MaterialWithNormalMap*>(material);
    auto specularMapMaterial = dynamic_cast<MaterialWithSpecularMap*>(material);
    auto displacementMapMaterial = dynamic_cast<MaterialWithDisplacementMap*>(material);
    auto combineMaterial = dynamic_cast<MaterialWithCombine*>(material);
    auto flatshadeMaterial = dynamic_cast<MaterialWithFlatShading*>(material);
    auto vertextangentsMaterial = dynamic_cast<MaterialWithVertexTangents*>(material);
    auto depthpackMaterial = dynamic_cast<MaterialWithDepthPacking*>(material);
    auto sheenMaterial = dynamic_cast<MaterialWithSheen*>(material);
    auto pbrSpecularMaterial = dynamic_cast<MaterialWithPbrSpecular*>(material);
    auto iridescenceMaterial = dynamic_cast<MaterialWithIridescence*>(material);
    auto shaderMaterial = dynamic_cast<ShaderMaterial*>(material);
    auto definesMaterial = dynamic_cast<MaterialWithDefines*>(material);
    auto thicknessMaterial = dynamic_cast<MaterialWithThickness*>(material);
    auto clearcoatMaterial = dynamic_cast<MaterialWithClearcoat*>(material);
    auto transmissionMaterial = dynamic_cast<MaterialWithTransmission*>(material);
    auto roughnessMaterial = dynamic_cast<MaterialWithRoughness*>(material);
    auto metallnessMaterial = dynamic_cast<MaterialWithMetalness*>(material);
    auto planarReflectionMaterial = dynamic_cast<MaterialWithPlanarReflection*>(material);

    std::string vShader, fShader;
    if (shaderIDs.contains(material->type())) {

        shaderID = shaderIDs.at(material->type());
        const auto& shader = shaders::ShaderLib::instance().get(*shaderID);
        vShader = shader.vertexShader;
        fShader = shader.fragmentShader;

    } else {

        if (!shaderMaterial) {
            throw std::runtime_error("GLRenderer cannot draw a material of type '" + material->type() +
                                     "': it is neither one of the built-in materials nor a ShaderMaterial");
        }

        vShader = shaderMaterial->vertexShader;
        fShader = shaderMaterial->fragmentShader;
    }

    shaderName = material->type();

    // three.js keys a hooked program by the hook's source text; C++ has none to read, so a
    // material that names no key gets a program of its own.
    if (material->onBeforeCompile) {
        customProgramCacheKey = "onBeforeCompile:" + (material->customProgramCacheKey.empty() ? material->uuid() : material->customProgramCacheKey);
    }

    vertexShader = std::move(vShader);
    fragmentShader = std::move(fShader);

    if (definesMaterial) {
        defines = definesMaterial->defines;
    }

    isRawShaderMaterial = material->is<RawShaderMaterial>();

    precision = "highp";

    auto instancedMesh = dynamic_cast<InstancedMesh*>(object);
    instancing = instancedMesh != nullptr;
    instancingColor = coloursInstances(object);
    instanceSway = sways(object, material);
    grassWind = bends(object, material);
    lodFade = fades(object, material);

    supportsVertexTextures = capabilities.vertexTextures;

    // Not renderer.outputColorSpace: a shader drawing into a render target has
    // to encode into *that* target's colour space, which is normally linear.
    // Reading the renderer's instead put the display encode into every
    // offscreen pass, so anything sampling the result got it twice.
    outputEncoding = outputColorSpace;

    map = mapMaterial && mapMaterial->map;
    mapEncoding = getTextureEncodingFromMap(map ? mapMaterial->map : nullptr);
    matcap = matcapMaterial && matcapMaterial->matcap;
    matcapEncoding = getTextureEncodingFromMap(matcap ? matcapMaterial->matcap : nullptr);
    // Pure three.js port: WebGLPrograms calls `cubeuvmaps.get( material.envMap || environment )`
    // and reads `.mapping` from the *resolved* texture (PMREM atlas for equirect sources).
    // The caller threads the resolved envMap in via `resolvedEnvMap`.
    Texture* effectiveEnvMap = resolvedEnvMap;

    envMap = effectiveEnvMap != nullptr;
    if (envMap) {
        envMapMode = as_integer(effectiveEnvMap->mapping);
    }
    envMapEncoding = effectiveEnvMap ? effectiveEnvMap->colorSpace : ColorSpace::Linear;
    envMapCubeUV = envMapMode != 0 &&
                   (static_cast<Mapping>(envMapMode) == Mapping::CubeUVReflection ||
                    static_cast<Mapping>(envMapMode) == Mapping::CubeUVRefraction);
    lightMap = lightmapMaterial && lightmapMaterial->lightMap;
    lightMapEncoding = getTextureEncodingFromMap(lightMap ? lightmapMaterial->lightMap : nullptr);
    aoMap = aomapMaterial && aomapMaterial->aoMap;
    emissiveMap = emissiveMaterial && emissiveMaterial->emissiveMap;
    emissiveMapEncoding = getTextureEncodingFromMap(emissiveMap ? emissiveMaterial->emissiveMap : nullptr);
    bumpMap = bumpmapMaterial && bumpmapMaterial->bumpMap;
    normalMap = normalMaterial && normalMaterial->normalMap;
    objectSpaceNormalMap = normalMaterial && normalMaterial->normalMapType == NormalMapType::ObjectSpace;
    tangentSpaceNormalMap = normalMaterial && normalMaterial->normalMapType == NormalMapType::TangentSpace;
    clearcoatMap = clearcoatMaterial && clearcoatMaterial->clearcoatMap;
    clearcoatRoughnessMap = clearcoatMaterial && clearcoatMaterial->clearcoatRoughnessMap;
    clearcoatNormalMap = clearcoatMaterial && clearcoatMaterial->clearcoatNormalMap;
    displacementMap = displacementMapMaterial && displacementMapMaterial->displacementMap;
    roughnessMap = roughnessMaterial && roughnessMaterial->roughnessMap;
    metalnessMap = metallnessMaterial && metallnessMaterial->metalnessMap;
    specularMap = specularMapMaterial && specularMapMaterial->specularMap;
    alphaMap = alphaMaterial && alphaMaterial->alphaMap;

    gradientMap = gradientMaterial && gradientMaterial->gradientMap;

    // KHR_materials_sheen is an additive lobe, so a black sheenColor is a no-op —
    // gate the define on it and spare every other physical material the cost.
    sheen = sheenMaterial && !sheenMaterial->sheenColor.equals(Color(0, 0, 0));

    // KHR_materials_specular at its defaults (intensity 1, colour white) is the
    // identity, so gate on "was it touched" — untouched materials keep the
    // cheaper program variant AND byte-identical output.
    pbrSpecular = pbrSpecularMaterial &&
                  (pbrSpecularMaterial->specularIntensity != 1.f ||
                   !pbrSpecularMaterial->specularColor.equals(Color(1, 1, 1)));

    // Iridescence is a layer weight: at 0 the thin-film Fresnel is mixed in
    // with weight zero, so the variant is pure cost.
    iridescence = iridescenceMaterial && iridescenceMaterial->iridescence > 0;

    transmission =transmissionMaterial && transmissionMaterial->transmission > 0;
    transmissionMap = transmissionMaterial && transmissionMaterial->transmissionMap;
    transmissionCoverage = transmission && material->transparent;
    thicknessMap = thicknessMaterial && thicknessMaterial->thicknessMap;

    planarReflection = planarReflectionMaterial && planarReflectionMaterial->planarReflection;

    {
        const auto* standard = dynamic_cast<MeshStandardMaterial*>(material);
        flow = standard && standard->flow > 0.f && standard->normalMap;
    }

    {
        // Per-map UV set (three.js r152 #25721, #25788). Texture::channel 0/1/2
        // selects the "uv"/"uv2"/"uv3" attribute; threepp keeps "uv2" as the
        // name of the second set (r152 renamed it uv1). An aoMap or lightMap
        // left at channel 0 on a geometry that has "uv2" samples uv2, as it
        // always did here, so existing light-mapped scenes are unchanged.
        const bool hasUv2 = object->geometry() && object->geometry()->hasAttribute("uv2");
        bool useUv2 = false, useUv3 = false;
        std::ostringstream ss;
        auto add = [&](const char* define, const Texture* tex, bool legacySecondSet) {
            if (!tex) return;
            int ch = std::clamp(tex->channel, 0, 2);
            if (ch == 0 && legacySecondSet && hasUv2) ch = 1;
            useUv2 = useUv2 || ch == 1;
            useUv3 = useUv3 || ch == 2;
            ss << "#define " << define << (ch == 0 ? " uv" : ch == 1 ? " uv2" : " uv3") << '\n';
        };
        if (map) add("MAP_UV", mapMaterial->map.get(), false);
        if (alphaMap) add("ALPHAMAP_UV", alphaMaterial->alphaMap.get(), false);
        if (lightMap) add("LIGHTMAP_UV", lightmapMaterial->lightMap.get(), true);
        if (aoMap) add("AOMAP_UV", aomapMaterial->aoMap.get(), true);
        if (bumpMap) add("BUMPMAP_UV", bumpmapMaterial->bumpMap.get(), false);
        if (normalMap) add("NORMALMAP_UV", normalMaterial->normalMap.get(), false);
        if (displacementMap) add("DISPLACEMENTMAP_UV", displacementMapMaterial->displacementMap.get(), false);
        if (emissiveMap) add("EMISSIVEMAP_UV", emissiveMaterial->emissiveMap.get(), false);
        if (metalnessMap) add("METALNESSMAP_UV", metallnessMaterial->metalnessMap.get(), false);
        if (roughnessMap) add("ROUGHNESSMAP_UV", roughnessMaterial->roughnessMap.get(), false);
        if (specularMap) add("SPECULARMAP_UV", specularMapMaterial->specularMap.get(), false);
        if (clearcoatMap) add("CLEARCOATMAP_UV", clearcoatMaterial->clearcoatMap.get(), false);
        if (clearcoatNormalMap) add("CLEARCOAT_NORMALMAP_UV", clearcoatMaterial->clearcoatNormalMap.get(), false);
        if (clearcoatRoughnessMap) add("CLEARCOAT_ROUGHNESSMAP_UV", clearcoatMaterial->clearcoatRoughnessMap.get(), false);
        if (transmissionMap) add("TRANSMISSIONMAP_UV", transmissionMaterial->transmissionMap.get(), false);
        if (thicknessMap) add("THICKNESSMAP_UV", thicknessMaterial->thicknessMap.get(), false);
        if (useUv2 || flow) ss << "#define USE_UV2_ATTRIBUTE\n";
        if (useUv3) ss << "#define USE_UV3_ATTRIBUTE\n";
        uvDefines = ss.str();
    }

    if (combineMaterial) {
        combine = combineMaterial->combine;
    }

    vertexTangents = normalMaterial && vertextangentsMaterial && vertextangentsMaterial->vertexTangents;
    vertexColors = material->vertexColors;
    // Untyped lookup: itemSize lives on the base class, and the typed getter
    // returns null for a narrowed (compressAttributes) color attribute.
    vertexAlphas = material->vertexColors &&
                   object->geometry() &&
                   object->geometry()->hasAttribute("color") &&
                   object->geometry()->getAttribute("color")->itemSize() == 4;
    vertexUvs = true;     // TODO
    uvsVertexOnly = false;// TODO;

    const int fogKind = fogKindOf(*scene);
    fog = fogKind != 0;
    useFog = material->fog;
    fogExp2 = (fogKind & FogExponential) != 0;
    fogLayer = (fogKind & FogLayered) != 0;
    fogTopNoise = (fogKind & FogNoisyTop) != 0;

    if (flatshadeMaterial) {
        flatShading = flatshadeMaterial->flatShading;
    }
    {
        // three.js r184 (#32831): a lit mesh whose geometry has no normals
        // (and no normal map to replace them) is shaded flat from screen-space
        // derivatives instead of reading an unbound normal attribute (black).
        const auto wireMaterial = dynamic_cast<MaterialWithWireframe*>(material);
        const bool wireframe = wireMaterial && wireMaterial->wireframe;
        const auto& type = material->type();
        const bool litMesh = type == "MeshLambertMaterial" || type == "MeshPhongMaterial" ||
                             type == "MeshStandardMaterial" || type == "MeshPhysicalMaterial";
        if (litMesh && !wireframe && !normalMap && object->geometry() &&
            !object->geometry()->hasAttribute("normal")) {
            flatShading = true;
        }
    }

    auto sizeMaterial = material->as<MaterialWithSize>();
    sizeAttenuation = sizeMaterial ? sizeMaterial->sizeAttenuation : false;

    skinning = object->is<SkinnedMesh>();
    maxBones = 64;// TODO
    useVertexTexture = capabilities.floatVertexTextures;

    tetSkinning = material->tetSkinning;

    morphTargets = morph.count > 0;
    morphNormals = morph.normals;
    morphTargetsCount = morph.count;
    morphTextureStride = morph.stride;

    numDirLights = lights.directional.size();
    numPointLights = lights.point.size();
    numSpotLights = lights.spot.size();
    numRectAreaLights = lights.rectArea.size();
    numHemiLights = lights.hemi.size();

    numDirLightShadows = lights.directionalShadowMap.size();
    numPointLightShadows = lights.pointShadowMap.size();
    numSpotLightShadows = lights.spotShadowMap.size();

    numClippingPlanes = clipping.numPlanes;
    numClipIntersection = clipping.numIntersection;

    dithering = material->dithering;

    shadowMapEnabled = shadowConfig.enabled && numShadows > 0;
    shadowMapType = shadowConfig.type;

    this->toneMapping = toneMapping;
    useLegacyLights = renderer.useLegacyLights;

    premultipliedAlpha = material->premultipliedAlpha;

    alphaTest = material->alphaTest;
    alphaHash = material->alphaHash;
    alphaToCoverage = material->alphaToCoverage;
    opaque = !material->transparent && material->blending == Blending::Normal && !material->alphaToCoverage;
    doubleSided = material->side == Side::Double;
    flipSided = material->side == Side::Back;

    depthPacking = depthpackMaterial ? as_integer(depthpackMaterial->depthPacking) : 0;

    if (shaderMaterial) {
        index0AttributeName = shaderMaterial->index0AttributeName;
    }
}

std::string ProgramParameters::hash() const {

    std::stringstream s;

    s << std::to_string(instancing) << '\n';
    s << std::to_string(instancingColor) << '\n';
    s << std::to_string(instanceSway) << '\n';
    s << std::to_string(grassWind) << '\n';
    s << std::to_string(lodFade) << '\n';

    s << std::to_string(supportsVertexTextures) << '\n';
    s << std::to_string(as_integer(outputEncoding)) << '\n';
    s << std::to_string(map) << '\n';
    s << std::to_string(as_integer(mapEncoding)) << '\n';
    s << std::to_string(matcap) << '\n';
    s << std::to_string(as_integer(matcapEncoding)) << '\n';
    s << std::to_string(envMap) << '\n';
    s << std::to_string(as_integer(envMapEncoding)) << '\n';
    s << std::to_string(envMapMode) << '\n';
    s << std::to_string(as_integer(envMapEncoding)) << '\n';
    s << std::to_string(envMapCubeUV) << '\n';
    s << std::to_string(lightMap) << '\n';
    s << std::to_string(as_integer(lightMapEncoding)) << '\n';
    s << std::to_string(aoMap) << '\n';
    s << std::to_string(emissiveMap) << '\n';
    s << std::to_string(as_integer(emissiveMapEncoding)) << '\n';
    s << std::to_string(bumpMap) << '\n';
    s << std::to_string(normalMap) << '\n';
    s << std::to_string(objectSpaceNormalMap) << '\n';
    s << std::to_string(tangentSpaceNormalMap) << '\n';
    s << std::to_string(clearcoatMap) << '\n';
    s << std::to_string(clearcoatRoughnessMap) << '\n';
    s << std::to_string(clearcoatNormalMap) << '\n';
    s << std::to_string(displacementMap) << '\n';
    s << std::to_string(roughnessMap) << '\n';
    s << std::to_string(metalnessMap) << '\n';
    s << std::to_string(specularMap) << '\n';
    s << std::to_string(alphaMap) << '\n';

    s << std::to_string(gradientMap) << '\n';

    s << std::to_string(sheen) << '\n';
    s << std::to_string(pbrSpecular) << '\n';
    s << std::to_string(iridescence) << '\n';

    s << std::to_string(transmission) << '\n';
    s << std::to_string(transmissionMap) << '\n';
    s << std::to_string(transmissionCoverage) << '\n';
    s << std::to_string(thicknessMap) << '\n';
    s << std::to_string(planarReflection) << '\n';
    s << std::to_string(flow) << '\n';
    s << uvDefines << '\n';

    s << (combine.has_value() ? std::to_string(as_integer(*combine)) : std::string("undefined")) << '\n';

    s << std::to_string(vertexTangents) << '\n';
    s << std::to_string(vertexColors) << '\n';
    s << std::to_string(vertexAlphas) << '\n';
    s << std::to_string(vertexUvs) << '\n';
    s << std::to_string(uvsVertexOnly) << '\n';

    s << std::to_string(fog) << '\n';
    s << std::to_string(useFog) << '\n';
    s << std::to_string(fogExp2) << '\n';
    s << std::to_string(fogLayer) << '\n';
    s << std::to_string(fogTopNoise) << '\n';

    s << std::to_string(flatShading) << '\n';

    s << std::to_string(sizeAttenuation) << '\n';
    s << std::to_string(logarithmicDepthBuffer) << '\n';
    s << std::to_string(labels) << '\n';

    s << std::to_string(morphTargets) << '\n';
    s << std::to_string(morphNormals) << '\n';
    s << std::to_string(morphTargetsCount) << '\n';
    s << std::to_string(morphTextureStride) << '\n';

    s << std::to_string(skinning) << '\n';
    s << std::to_string(useVertexTexture) << '\n';
    s << std::to_string(tetSkinning) << '\n';

    s << std::to_string(numDirLights) << '\n';
    s << std::to_string(numPointLights) << '\n';
    s << std::to_string(numSpotLights) << '\n';
    s << std::to_string(numRectAreaLights) << '\n';
    s << std::to_string(numHemiLights) << '\n';

    s << std::to_string(numDirLightShadows) << '\n';
    s << std::to_string(numPointLightShadows) << '\n';
    s << std::to_string(numSpotLightShadows) << '\n';

    s << std::to_string(numClippingPlanes) << '\n';
    s << std::to_string(numClipIntersection) << '\n';

    s << std::to_string(dithering) << '\n';

    s << std::to_string(shadowMapEnabled) << '\n';
    s << std::to_string(as_integer(shadowMapType)) << '\n';

    s << std::to_string(as_integer(toneMapping)) << '\n';
    s << std::to_string(useLegacyLights) << '\n';
    s << std::to_string(shown) << '\n';
    s << std::to_string(as_integer(shownThrough)) << '\n';
    s << std::to_string(as_integer(shownEncoding)) << '\n';

    s << std::to_string(premultipliedAlpha) << '\n';

    s << floatToString(alphaTest) << '\n';
    s << std::to_string(alphaHash) << std::to_string(alphaToCoverage) << std::to_string(opaque) << '\n';
    s << std::to_string(doubleSided) << '\n';
    s << std::to_string(flipSided) << '\n';

    s << std::to_string(depthPacking) << '\n';

    s << (index0AttributeName.has_value() ? *index0AttributeName : std::string("undefined")) << '\n';

    return s.str();
}
