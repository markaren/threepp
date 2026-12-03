
#include "threepp/materials/MeshStandardMaterial.hpp"

using namespace threepp;


MeshStandardMaterial::MeshStandardMaterial()
    : MaterialWithColor(0xffffff),
      MaterialWithRoughness(1),
      MaterialWithMetalness(0),
      MaterialWithNormalMap(NormalMapType::TangentSpace, {1, 1}),
      MaterialWithDetailMap(0.8f, 1.f),
      MaterialWithEmissive(0x000000, 1),
      MaterialWithBumpMap(1),
      MaterialWithAoMap(1),
      MaterialWithEnvMap(1.f),
      MaterialWithLightMap(1),
      MaterialWithDisplacementMap(1, 0),
      MaterialWithWireframe(false, 1),
      MaterialWithFlatShading(false),
      MaterialWithVertexTangents(false),
      MaterialWithRefractionRatio(0.98) {

    defines["STANDARD"] = "";
}


const std::string& MeshStandardMaterial::type() const {

    static const std::string typeName = "MeshStandardMaterial";
    return typeName;
}

std::shared_ptr<Material> MeshStandardMaterial::createDefault() const {

    return std::shared_ptr<MeshStandardMaterial>(new MeshStandardMaterial());
}

std::shared_ptr<MeshStandardMaterial> MeshStandardMaterial::create(const std::unordered_map<std::string, MaterialValue>& values) {

    auto m = std::shared_ptr<MeshStandardMaterial>(new MeshStandardMaterial());
    m->setValues(values);

    return m;
}

std::shared_ptr<MeshStandardMaterial> MeshStandardMaterial::create(const Params& p) {

    auto m = std::shared_ptr<MeshStandardMaterial>(new MeshStandardMaterial());

    p.applyBaseTo(*m);

    // Apply only the fields the caller set; everything else keeps the constructor default.
    // Params stores each value in a `field_` member; the material's field is `field`.
#define TPP_SET(field) \
    if (p.field##_) m->field = *p.field##_;
#define TPP_TEX(field) \
    if (p.field##_) m->field = p.field##_;

    TPP_SET(color)
    TPP_SET(roughness)
    TPP_SET(metalness)
    TPP_TEX(map)
    TPP_TEX(roughnessMap)
    TPP_TEX(metalnessMap)
    TPP_SET(emissive)
    TPP_SET(emissiveIntensity)
    TPP_TEX(emissiveMap)
    TPP_TEX(normalMap)
    TPP_SET(normalMapType)
    TPP_SET(normalScale)
    TPP_TEX(bumpMap)
    TPP_SET(bumpScale)
    TPP_TEX(aoMap)
    TPP_SET(aoMapIntensity)
    TPP_TEX(displacementMap)
    TPP_SET(displacementScale)
    TPP_SET(displacementBias)
    TPP_TEX(alphaMap)
    TPP_TEX(lightMap)
    TPP_SET(lightMapIntensity)
    TPP_TEX(envMap)
    TPP_SET(envMapIntensity)
    TPP_SET(refractionRatio)
    TPP_SET(wireframe)
    TPP_SET(wireframeLinewidth)
    TPP_SET(flatShading)
    TPP_SET(vertexTangents)

#undef TPP_SET
#undef TPP_TEX

    return m;
}

void MeshStandardMaterial::copyInto(Material& material) const {

    Material::copyInto(material);

    auto m = material.as<MeshStandardMaterial>();

    m->defines = defines;
    m->defines["STANDARD"] = "";

    m->color.copy(color);
    m->roughness = roughness;
    m->metalness = metalness;

    m->map = map;

    m->lightMap = lightMap;
    m->lightMapIntensity = lightMapIntensity;

    m->aoMap = aoMap;
    m->aoMapIntensity = aoMapIntensity;

    m->detailMap = detailMap;
    m->detailRepeat = detailRepeat;
    m->detailStrength = detailStrength;
    m->detailNormalMap = detailNormalMap;
    m->detailNormalScale = detailNormalScale;
    m->detailRoughStrength = detailRoughStrength;

    m->terrainWeightMap = terrainWeightMap;
    m->terrainNormalMap = terrainNormalMap;
    m->terrainBandAlbedo = terrainBandAlbedo;
    m->terrainBandNormalRough = terrainBandNormalRough;
    m->terrainBandRepeat = terrainBandRepeat;
    m->terrainBandRoughness = terrainBandRoughness;
    m->terrainBandStrength = terrainBandStrength;
    m->terrainBandNormalScale = terrainBandNormalScale;
    m->terrainBandRoughStrength = terrainBandRoughStrength;
    m->terrainHeightBlend = terrainHeightBlend;
    m->terrainBandFarTint = terrainBandFarTint;
    m->terrainFarStart = terrainFarStart;
    m->terrainFarEnd = terrainFarEnd;

    m->translucency = translucency;
    m->translucencyColor.copy(translucencyColor);
    m->hair = hair;
    m->skin = skin;
    m->skinScatter = skinScatter;

    m->ripples = ripples;
    m->flow = flow;
    m->flowTile = flowTile;
    m->flowPeriod = flowPeriod;
    m->flowTime = flowTime;
    m->flowFoam = flowFoam;
    m->flowFoamAlbedo = flowFoamAlbedo;

    m->emissive.copy(emissive);
    m->emissiveMap = emissiveMap;
    m->emissiveIntensity = emissiveIntensity;

    m->bumpMap = bumpMap;
    m->bumpScale = bumpScale;

    m->normalMap = normalMap;
    m->normalMapType = normalMapType;
    m->normalScale.copy(normalScale);

    m->displacementMap = displacementMap;
    m->displacementScale = displacementScale;
    m->displacementBias = displacementBias;

    m->roughnessMap = roughnessMap;

    m->metalnessMap = metalnessMap;

    m->alphaMap = alphaMap;

    m->envMap = envMap;
    m->envMapIntensity = envMapIntensity;

    m->refractionRatio = refractionRatio;

    m->wireframe = wireframe;
    m->wireframeLinewidth = wireframeLinewidth;

    m->flatShading = flatShading;

    m->vertexTangents = vertexTangents;

    m->morphTargets = morphTargets;
    m->morphNormals = morphNormals;
}

bool MeshStandardMaterial::setValue(const std::string& key, const MaterialValue& value) {

    if (key == "color") {

        color.copy(extractColor(value));
        return true;

    } else if (key == "map") {

        map = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "emissive") {

        emissive.copy(extractColor(value));
        return true;

    } else if (key == "emissiveIntensity") {

        emissiveIntensity = extractFloat(value);
        return true;

    } else if (key == "emissiveMap") {

        emissiveMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "bumpMap") {

        bumpMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "bumpScale") {

        bumpScale = extractFloat(value);
        return true;

    } else if (key == "lightMap") {

        lightMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "lightMapIntensity") {

        lightMapIntensity = extractFloat(value);
        return true;

    } else if (key == "aoMap") {

        aoMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "aoMapIntensity") {

        aoMapIntensity = extractFloat(value);
        return true;

    } else if (key == "normalMap") {

        normalMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "normalScale") {

        normalScale.copy(std::get<Vector2>(value));
        return true;

    } else if (key == "normalMapType") {

        normalMapType = std::get<NormalMapType>(value);
        return true;

    } else if (key == "displacementMap") {

        displacementMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "displacementScale") {

        displacementScale = extractFloat(value);
        return true;

    } else if (key == "displacementBias") {

        displacementBias = extractFloat(value);
        return true;

    } else if (key == "alphaMap") {

        alphaMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "roughnessMap") {

        roughnessMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "roughness") {

        roughness = extractFloat(value);
        return true;

    } else if (key == "metalnessMap") {

        metalnessMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "metalness") {

        metalness = extractFloat(value);
        return true;

    } else if (key == "envMap") {

        envMap = std::get<std::shared_ptr<Texture>>(value);
        return true;

    } else if (key == "envMapIntensity") {

        envMapIntensity = extractFloat(value);
        return true;

    } else if (key == "refractionRatio") {

        refractionRatio = extractFloat(value);
        return true;

    } else if (key == "wireframe") {

        wireframe = std::get<bool>(value);
        return true;

    } else if (key == "wireframeLinewidth") {

        wireframeLinewidth = extractFloat(value);
        return true;

    } else if (key == "flatShading") {

        flatShading = std::get<bool>(value);
        return true;

    } else if (key == "vertexTangents") {

        vertexTangents = std::get<bool>(value);
        return true;

    }

    return false;
}
