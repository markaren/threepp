
#include "threepp/renderers/gl/GLMaterials.hpp"

#include "threepp/renderers/gl/GLProperties.hpp"

#include "threepp/materials/MeshDepthMaterial.hpp"
#include "threepp/materials/MeshDistanceMaterial.hpp"
#include "threepp/materials/MeshMatcapMaterial.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshToonMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/materials/materials.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/textures/CubeTexture.hpp"
#include "threepp/utils/TypeCast.hpp"

#include <algorithm>

using namespace threepp;
using namespace threepp::gl;

namespace {

    // three.js r152 refreshTransformUniform: each map carries its own
    // offset/repeat/rotation into "<name>Transform".
    void refreshTransformUniform(UniformMap& uniforms, const char* name, Texture* map) {
        if (!map) return;
        if (map->matrixAutoUpdate) map->updateMatrix();
        auto it = uniforms.find(name);
        if (it != uniforms.end()) it->second.value<Matrix3>().copy(map->matrix);
    }

    // A normal map's scale as the shader is to apply it. The map's green
    // channel points up the picture. Without vertex tangents the shader builds
    // the map's frame from the surface's derivatives (perturbNormal2Arb), with
    // the bitangent along +v, and +v runs up the picture only when the rows
    // were stored bottom-up: a map kept top-down (Texture::flipY false, which
    // is every glTF image) takes y negated, the flip three.js's GLTFLoader
    // writes into normalScale itself. Here it stays out of the material, whose
    // map may be swapped for one stored the other way; VulkanRenderer makes the
    // same flip (materialDescOf). Vertex tangents carry their own bitangent,
    // cross(normal, tangent) * w, and get no flip. A back side turns both axes
    // round, as in three.js.
    void writeNormalScale(UniformMap& uniforms, const char* name, const Vector2& scale,
                          const Texture& map, bool vertexTangents, Side side) {
        auto& value = uniforms.at(name).value<Vector2>();
        value.copy(scale);
        if (!vertexTangents && !map.flipY) value.y = -value.y;
        if (side == Side::Back) value.negate();
    }

}// namespace

struct GLMaterials::Impl {

    GLProperties& properties;

    explicit Impl(GLProperties& properties): properties(properties) {}

    void refreshUniformsCommon(UniformMap& uniforms, Material* material) {

        auto colorMaterial = utils::typeCast<MaterialWithColor>(material);
        auto mapMaterial = utils::typeCast<MaterialWithMap>(material);
        auto specularMaterial = utils::typeCast<MaterialWithSpecularMap>(material);
        auto displacementMaterial = utils::typeCast<MaterialWithDisplacementMap>(material);
        auto normalMaterial = utils::typeCast<MaterialWithNormalMap>(material);
        auto bumpMaterial = utils::typeCast<MaterialWithBumpMap>(material);
        auto roughnessMaterial = utils::typeCast<MaterialWithRoughness>(material);
        auto metalnessMaterial = utils::typeCast<MaterialWithMetalness>(material);
        auto alphaMaterial = utils::typeCast<MaterialWithAlphaMap>(material);
        auto emissiveMaterial = utils::typeCast<MaterialWithEmissive>(material);
        // auto spriteMaterial = dynamic_cast<SpriteMaterial*>(material);

        auto aoMaterial = utils::typeCast<MaterialWithAoMap>(material);
        auto lightMaterial = utils::typeCast<MaterialWithLightMap>(material);

        uniforms.at("opacity").setValue(material->opacity);

        if (colorMaterial) {

            uniforms.at("diffuse").value<Color>().copy(colorMaterial->color);
        }

        if (emissiveMaterial) {

            uniforms.at("emissive").value<Color>().copy(emissiveMaterial->emissive).multiplyScalar(emissiveMaterial->emissiveIntensity);
        }

        if (mapMaterial && mapMaterial->map) {

            uniforms.at("map").setValue(mapMaterial->map.get());
        }

        if (alphaMaterial && alphaMaterial->alphaMap) {

            uniforms.at("alphaMap").setValue(alphaMaterial->alphaMap.get());
        }

        if (specularMaterial && specularMaterial->specularMap) {

            uniforms.at("specularMap").setValue(specularMaterial->specularMap.get());
        }

        auto envMap = properties.materialProperties.get(material)->envMap;
        if (envMap) {

            auto cubeTexture = utils::typeCast<CubeTexture>(envMap);

            uniforms.at("envMap").setValue(envMap);
            // -1 / +1, not a bool. Writing true/false uploaded 1.0 where the flip
            // was needed, so a loaded cube map (which always needs it) came out
            // mirrored in x, and would have uploaded 0.0 where it was not, which
            // collapses the sampled direction onto the yz plane entirely.
            uniforms.at("flipEnvMap").value<float>() =
                    (cubeTexture && cubeTexture->_needsFlipEnvMap) ? -1.f : 1.f;

            auto reflectiveMaterial = utils::typeCast<MaterialWithReflectivity>(material);
            if (reflectiveMaterial) {
                uniforms.at("reflectivity").value<float>() = reflectiveMaterial->reflectivity;
                uniforms.at("refractionRatio").value<float>() = reflectiveMaterial->refractionRatio;
            }

            const auto maxMipMapLevel = properties.textureProperties.get(envMap)->maxMipLevel;
            if (maxMipMapLevel) {
                // .at, not operator[]: the registry now carries this key under the
                // name the shader declares, so a future mismatch should throw here
                // rather than silently insert a uniform nothing reads.
                uniforms.at("maxMipLevel").value<int>() = *maxMipMapLevel;
            }
        }

        if (lightMaterial && lightMaterial->lightMap) {
            uniforms.at("lightMap").setValue(lightMaterial->lightMap.get());
            uniforms.at("lightMapIntensity").setValue(lightMaterial->lightMapIntensity);
        }

        if (aoMaterial && aoMaterial->aoMap) {
            uniforms.at("aoMap").setValue(aoMaterial->aoMap.get());
            uniforms.at("aoMapIntensity").setValue(aoMaterial->aoMapIntensity);
        }

        // Per-map transforms (three.js r152 #25721). The legacy uvTransform /
        // uv2Transform below still feed vUv / vUv2 for custom shaders.
        if (mapMaterial) refreshTransformUniform(uniforms, "mapTransform", mapMaterial->map.get());
        if (alphaMaterial) refreshTransformUniform(uniforms, "alphaMapTransform", alphaMaterial->alphaMap.get());
        if (specularMaterial) refreshTransformUniform(uniforms, "specularMapTransform", specularMaterial->specularMap.get());
        if (displacementMaterial) refreshTransformUniform(uniforms, "displacementMapTransform", displacementMaterial->displacementMap.get());
        if (normalMaterial) refreshTransformUniform(uniforms, "normalMapTransform", normalMaterial->normalMap.get());
        if (bumpMaterial) refreshTransformUniform(uniforms, "bumpMapTransform", bumpMaterial->bumpMap.get());
        if (roughnessMaterial) refreshTransformUniform(uniforms, "roughnessMapTransform", roughnessMaterial->roughnessMap.get());
        if (metalnessMaterial) refreshTransformUniform(uniforms, "metalnessMapTransform", metalnessMaterial->metalnessMap.get());
        if (emissiveMaterial) refreshTransformUniform(uniforms, "emissiveMapTransform", emissiveMaterial->emissiveMap.get());
        if (aoMaterial) refreshTransformUniform(uniforms, "aoMapTransform", aoMaterial->aoMap.get());
        if (lightMaterial) refreshTransformUniform(uniforms, "lightMapTransform", lightMaterial->lightMap.get());

        // uv repeat and offset setting priorities
        // 1. color map
        // 2. specular map
        // 3. displacementMap map
        // 4. normal map
        // 5. bump map
        // 6. roughnessMap map
        // 7. metalnessMap map
        // 8. alphaMap map
        // 9. emissiveMap map
        // The clearcoat maps are not in this list: each has its own transform
        // uniform, set in refreshUniformsPhysical.


        Texture* uvScaleMap = nullptr;

        if (mapMaterial && mapMaterial->map) {
            uvScaleMap = mapMaterial->map.get();
        } else if (specularMaterial && specularMaterial->specularMap) {
            uvScaleMap = specularMaterial->specularMap.get();
        } else if (displacementMaterial && displacementMaterial->displacementMap) {
            uvScaleMap = displacementMaterial->displacementMap.get();
        } else if (normalMaterial && normalMaterial->normalMap) {
            uvScaleMap = normalMaterial->normalMap.get();
        } else if (bumpMaterial && bumpMaterial->bumpMap) {
            uvScaleMap = bumpMaterial->bumpMap.get();
        } else if (roughnessMaterial && roughnessMaterial->roughnessMap) {
            uvScaleMap = roughnessMaterial->roughnessMap.get();
        } else if (metalnessMaterial && metalnessMaterial->metalnessMap) {
            uvScaleMap = metalnessMaterial->metalnessMap.get();
        } else if (alphaMaterial && alphaMaterial->alphaMap) {
            uvScaleMap = alphaMaterial->alphaMap.get();
        } else if (emissiveMaterial && emissiveMaterial->emissiveMap) {
            uvScaleMap = emissiveMaterial->emissiveMap.get();
        }

        if (uvScaleMap) {

            if (uvScaleMap->matrixAutoUpdate) {

                uvScaleMap->updateMatrix();
            }

            uniforms.at("uvTransform").value<Matrix3>().copy(uvScaleMap->matrix);
        }

        // uv repeat and offset setting priorities for uv2
        // 1. ao map
        // 2. light map

        std::shared_ptr<Texture> uv2ScaleMap = nullptr;

        if (aoMaterial && aoMaterial->aoMap) {

            uv2ScaleMap = aoMaterial->aoMap;

        } else if (lightMaterial && lightMaterial->lightMap) {

            uv2ScaleMap = lightMaterial->lightMap;
        }

        if (uv2ScaleMap) {

            if (uv2ScaleMap->matrixAutoUpdate) {

                uv2ScaleMap->updateMatrix();
            }

            uniforms.at("uv2Transform").value<Matrix3>().copy(uv2ScaleMap->matrix);
        }
    }

    void refreshUniformsLambert(UniformMap& uniforms, MeshLambertMaterial* material) {

        // As for Phong: diffuse IBL comes from scene.environment only (r184
        // #32791). A Lambert with its own envMap keeps its pre-r184 look.
        uniforms.at("envMapIntensity").value<float>() = material->envMap ? 0.f : material->envMapIntensity;

        auto& emissiveMap = material->emissiveMap;
        if (emissiveMap) {
            uniforms.at("emissiveMap").setValue(emissiveMap.get());
        }
    }

    void refreshUniformsPhong(UniformMap& uniforms, MeshPhongMaterial* material) {

        uniforms.at("specular").value<Color>().copy(material->specular);
        uniforms.at("shininess").value<float>() = std::max(material->shininess, static_cast<float>(1E-4));// to prevent pow( 0.0, 0.0 )
        // Diffuse IBL for Phong is a scene.environment feature (r184 #32795):
        // with its own envMap, r186 does not PMREM it and so adds no IBL. Here
        // an equirect envMap is PMREM'd for every material, so zeroing the
        // scale is what keeps such a Phong exactly as it rendered before.
        uniforms.at("envMapIntensity").value<float>() = material->envMap ? 0.f : material->envMapIntensity;

        if (material->emissiveMap) {

            uniforms.at("emissiveMap").setValue(material->emissiveMap.get());
        }

        if (material->bumpMap) {

            uniforms.at("bumpMap").setValue(material->bumpMap.get());
            uniforms.at("bumpScale").setValue(material->bumpScale);
            if (material->side == Side::Back) {
                uniforms.at("bumpScale").value<float>() *= -1;
            }
        }

        if (material->normalMap) {

            uniforms.at("normalMap").setValue(material->normalMap.get());
            writeNormalScale(uniforms, "normalScale", material->normalScale, *material->normalMap,
                             /*vertexTangents*/ false, material->side);
        }

        if (material->displacementMap) {

            uniforms.at("displacementMap").setValue(material->displacementMap.get());
            uniforms.at("displacementScale").value<float>() = material->displacementScale;
            uniforms.at("displacementBias").value<float>() = material->displacementBias;
        }
    }

    void refreshUniformsStandard(UniformMap& uniforms, MeshStandardMaterial* material) {

        uniforms.at("roughness").value<float>() = material->roughness;
        uniforms.at("metalness").value<float>() = material->metalness;

        if (material->roughnessMap) {

            uniforms.at("roughnessMap").setValue(material->roughnessMap.get());
        }

        if (material->flow > 0.f) {

            uniforms.at("flow").value<float>() = material->flow;
            uniforms.at("flowTile").value<float>() = std::max(material->flowTile, 1e-3f);
            uniforms.at("flowPeriod").value<float>() = std::max(material->flowPeriod, 0.05f);
            uniforms.at("flowTime").value<float>() = material->flowTime;
            uniforms.at("flowFoam").value<float>() = material->flowFoam;
            uniforms.at("flowFoamAlbedo").value<float>() = material->flowFoamAlbedo;
        }

        if (material->metalnessMap) {

            uniforms.at("metalnessMap").setValue(material->metalnessMap.get());
        }

        if (material->emissiveMap) {

            uniforms.at("emissiveMap").setValue(material->emissiveMap.get());
        }

        if (material->bumpMap) {

            uniforms.at("bumpMap").setValue(material->bumpMap.get());
            uniforms.at("bumpScale").setValue(material->bumpScale);
            if (material->side == Side::Back) {
                uniforms.at("bumpScale").value<float>() *= -1;
            }
        }

        if (material->normalMap) {

            uniforms.at("normalMap").setValue(material->normalMap.get());
            writeNormalScale(uniforms, "normalScale", material->normalScale, *material->normalMap,
                             material->vertexTangents, material->side);
        }

        if (material->displacementMap) {

            uniforms.at("displacementMap").setValue(material->displacementMap.get());
            uniforms.at("displacementScale").value<float>() = material->displacementScale;
            uniforms.at("displacementBias").value<float>() = material->displacementBias;
        }

        // The properties record is never null; what r129 tests here is whether
        // it holds an environment map.
        const auto* materialProps = properties.materialProperties.get(material);
        if (materialProps && materialProps->envMap) {

            uniforms["envMapIntensity"].value<float>() = material->envMapIntensity;
        }
    }

    void refreshUniformsPhysical(UniformMap& uniforms, MeshPhysicalMaterial* material, RenderTarget* transmissionRenderTarget) {

        refreshUniformsStandard(uniforms, material);

        uniforms.at("reflectivity").value<float>() = material->reflectivity;

        uniforms.at("clearcoat").value<float>() = material->clearcoat;
        uniforms.at("clearcoatRoughness").value<float>() = material->clearcoatRoughness;

        uniforms.at("sheenColor").value<Color>().copy(material->sheenColor);
        uniforms.at("sheenRoughness").value<float>() = material->sheenRoughness;

        // Unconditional on purpose. materialProperties->uniforms points at the
        // ONE global ShaderLib::physical.uniforms map shared by every
        // standard/physical material, so a write skipped inside an `if` leaves
        // whatever the previously drawn material put there.
        uniforms.at("specularIntensity").value<float>() = material->specularIntensity;
        uniforms.at("specularColor").value<Color>().copy(material->specularColor);

        // Same clamps the Vulkan path applies: an IOR below 1 inverts Snell
        // inside evalIridescence, a negative thickness is meaningless.
        uniforms.at("iridescence").value<float>() = material->iridescence;
        uniforms.at("iridescenceIOR").value<float>() = std::max(1.f, material->iridescenceIOR);
        uniforms.at("iridescenceThicknessNm").value<float>() = std::max(0.f, material->iridescenceThicknessNm);

        if (material->clearcoatMap) {
            uniforms.at("clearcoatMap").setValue(material->clearcoatMap.get());
        }
        refreshTransformUniform(uniforms, "clearcoatMapTransform", material->clearcoatMap.get());
        refreshTransformUniform(uniforms, "clearcoatRoughnessMapTransform", material->clearcoatRoughnessMap.get());
        refreshTransformUniform(uniforms, "clearcoatNormalMapTransform", material->clearcoatNormalMap.get());
        refreshTransformUniform(uniforms, "transmissionMapTransform", material->transmissionMap.get());
        refreshTransformUniform(uniforms, "thicknessMapTransform", material->thicknessMap.get());

        if (material->clearcoatRoughnessMap) {
            uniforms.at("clearcoatRoughnessMap").setValue(material->clearcoatRoughnessMap.get());
        }

        if (material->clearcoatNormalMap) {
            writeNormalScale(uniforms, "clearcoatNormalScale", material->clearcoatNormalScale,
                             *material->clearcoatNormalMap, material->vertexTangents, material->side);
            uniforms.at("clearcoatNormalMap").setValue(material->clearcoatNormalMap.get());
        }

        uniforms.at("transmission").value<float>() = material->transmission;

        if (material->transmissionMap) {
            uniforms.at("transmissionMap").setValue(material->transmissionMap.get());
        }

        if (material->transmission > 0.0f && transmissionRenderTarget) {
            uniforms.at("transmissionSamplerMap").setValue(transmissionRenderTarget->texture.get());
            uniforms.at("transmissionSamplerSize").value<Vector2>().set(static_cast<float>(transmissionRenderTarget->width), static_cast<float>(transmissionRenderTarget->height));
        }

        uniforms.at("thickness").value<float>() = material->thickness;

        if (material->thicknessMap) {
            uniforms.at("thicknessMap").setValue(material->thicknessMap.get());
        }

        uniforms.at("attenuationDistance").value<float>() = material->attenuationDistance;
        uniforms.at("attenuationColor").value<Color>().copy(material->attenuationColor);

        // Read only by a program compiled with USE_PLANAR_REFLECTION, which
        // ProgramParameters keys on the same texture being set.
        if (material->planarReflection) {
            uniforms.at("planarReflection").setValue(material->planarReflection.get());
            uniforms.at("planarReflectionMatrix").value<Matrix4>().copy(material->planarReflectionMatrix);
            uniforms.at("planarReflectionDistortion").value<float>() = material->planarReflectionDistortion;
        }
    }

    void refreshUniformsMatcap(UniformMap& uniforms, MeshMatcapMaterial* material) {

        if (material->matcap) {

            uniforms.at("matcap").setValue(material->matcap.get());
        }

        if (material->bumpMap) {

            uniforms.at("bumpMap").setValue(material->bumpMap.get());
            uniforms.at("bumpScale").setValue(material->bumpScale);
            if (material->side == Side::Back) {
                uniforms.at("bumpScale").value<float>() *= -1;
            }
        }

        if (material->normalMap) {

            uniforms.at("normalMap").setValue(material->normalMap.get());
            writeNormalScale(uniforms, "normalScale", material->normalScale, *material->normalMap,
                             /*vertexTangents*/ false, material->side);
        }

        if (material->displacementMap) {

            uniforms.at("displacementMap").setValue(material->displacementMap.get());
            uniforms.at("displacementScale").value<float>() = material->displacementScale;
            uniforms.at("displacementBias").value<float>() = material->displacementBias;
        }
    }

    void refreshUniformsDepth(UniformMap& uniforms, MeshDepthMaterial* material) {

        if (material->displacementMap) {

            uniforms.at("displacementMap").setValue(material->displacementMap.get());
            uniforms.at("displacementScale").value<float>() = material->displacementScale;
            uniforms.at("displacementBias").value<float>() = material->displacementBias;
        }
    }

    void refreshUniformsDistance(UniformMap& uniforms, MeshDistanceMaterial* material) {

        if (material->displacementMap) {

            uniforms.at("displacementMap").setValue(material->displacementMap.get());
            uniforms.at("displacementScale").value<float>() = material->displacementScale;
            uniforms.at("displacementBias").value<float>() = material->displacementBias;
        }

        uniforms.at("referencePosition").value<Vector3>().copy(material->referencePosition);
        uniforms.at("nearDistance").value<float>() = material->nearDistance;
        uniforms.at("farDistance").value<float>() = material->farDistance;
    }

    void refreshUniformsToon(UniformMap& uniforms, MeshToonMaterial* material) {

        auto& gradientMap = material->gradientMap;
        if (gradientMap) {

            uniforms.at("gradientMap").setValue(gradientMap.get());
        }

        auto& emissiveMap = material->emissiveMap;
        if (emissiveMap) {

            uniforms.at("emissiveMap").setValue(emissiveMap.get());
        }

        auto& bumpMap = material->bumpMap;
        if (bumpMap) {

            uniforms.at("bumpMap").setValue(bumpMap.get());
            uniforms.at("bumpScale").value<float>() = material->bumpScale;
            if (material->side == Side::Back) {
                uniforms.at("bumpScale").value<float>() *= -1;
            }
        }

        auto& normalMap = material->normalMap;
        if (normalMap) {

            uniforms.at("normalMap").setValue(normalMap.get());
            writeNormalScale(uniforms, "normalScale", material->normalScale, *normalMap,
                             /*vertexTangents*/ false, material->side);
        }

        auto& displacementMap = material->displacementMap;
        if (displacementMap) {

            uniforms.at("displacementMap").setValue(displacementMap.get());
            uniforms.at("displacementScale").value<float>() = material->displacementScale;
            uniforms.at("displacementBias").value<float>() = material->displacementBias;
        }
    }


    // r129 WebGLMaterials.js refreshUniformsNormal. MeshNormalMaterial has no
    // colour and no diffuse map; what it does carry is the three surface-detail
    // maps, and leaving their samplers unassigned is not merely inert — the
    // upload reads an empty variant and throws.
    void refreshUniformsNormal(UniformMap& uniforms, MeshNormalMaterial* material) {

        auto& bumpMap = material->bumpMap;
        if (bumpMap) {

            uniforms.at("bumpMap").setValue(bumpMap.get());
            uniforms.at("bumpScale").value<float>() = material->bumpScale;
            if (material->side == Side::Back) {
                uniforms.at("bumpScale").value<float>() *= -1;
            }
        }

        auto& normalMap = material->normalMap;
        if (normalMap) {

            uniforms.at("normalMap").setValue(normalMap.get());
            writeNormalScale(uniforms, "normalScale", material->normalScale, *normalMap,
                             /*vertexTangents*/ false, material->side);
        }

        auto& displacementMap = material->displacementMap;
        if (displacementMap) {

            uniforms.at("displacementMap").setValue(displacementMap.get());
            uniforms.at("displacementScale").value<float>() = material->displacementScale;
            uniforms.at("displacementBias").value<float>() = material->displacementBias;
        }
    }

    void refreshUniformsLine(UniformMap& uniforms, LineBasicMaterial* material) {

        uniforms.at("diffuse").value<Color>().copy(material->color);
        uniforms.at("opacity").value<float>() = material->opacity;
    }

    void refreshUniformsDash(UniformMap& uniforms, LineDashedMaterial* material) {

        uniforms.at("dashSize").value<float>() = material->dashSize;
        uniforms.at("totalSize").value<float>() = material->dashSize + material->gapSize;
        uniforms.at("scale").value<float>() = material->scale;
    }

    void refreshUniformsPoints(UniformMap& uniforms, PointsMaterial* material, float pixelRatio, float height) {

        uniforms.at("diffuse").value<Color>().copy(material->color);
        uniforms.at("opacity").value<float>() = material->opacity;
        uniforms.at("size").value<float>() = material->size * pixelRatio;
        uniforms.at("scale").value<float>() = height * 0.5f;

        if (material->map) {

            uniforms.at("map").setValue(material->map.get());
        }

        if (material->alphaMap) {

            uniforms.at("alphaMap").setValue(material->alphaMap.get());
        }

        // uv repeat and offset setting priorities
        // 1. color map
        // 2. alpha map

        std::shared_ptr<Texture> uvScaleMap = nullptr;

        if (material->map) {

            uvScaleMap = material->map;

        } else if (material->alphaMap) {

            uvScaleMap = material->alphaMap;
        }

        if (uvScaleMap) {

            if (uvScaleMap->matrixAutoUpdate) {

                uvScaleMap->updateMatrix();
            }

            uniforms.at("uvTransform").value<Matrix3>().copy(uvScaleMap->matrix);
        }
    }

    void refreshUniformsSprites(UniformMap& uniforms, SpriteMaterial* material) {
        uniforms.at("diffuse").value<Color>().copy(material->color);
        uniforms.at("opacity").value<float>() = material->opacity;
        uniforms.at("rotation").value<float>() = material->rotation;

        if (material->map) {

            uniforms.at("map").setValue(material->map.get());
        }

        if (material->alphaMap) {

            uniforms.at("alphaMap").setValue(material->alphaMap.get());
        }

        refreshTransformUniform(uniforms, "mapTransform", material->map.get());
        refreshTransformUniform(uniforms, "alphaMapTransform", material->alphaMap.get());

        // uv repeat and offset setting priorities
        // 1. color map
        // 2. alpha map

        std::shared_ptr<Texture> uvScaleMap = nullptr;

        if (material->map) {

            uvScaleMap = material->map;

        } else if (material->alphaMap) {

            uvScaleMap = material->alphaMap;
        }

        if (uvScaleMap) {

            if (uvScaleMap->matrixAutoUpdate) {

                uvScaleMap->updateMatrix();
            }

            uniforms.at("uvTransform").value<Matrix3>().copy(uvScaleMap->matrix);
        }
    }

    void refreshFogUniforms(UniformMap& uniforms, FogVariant& fog, const std::vector<Vector3>& air, const GLFogLight::Layer& layer, ColorSpace outputColorSpace) {

        // the fog's colour in the scene's light (GLFogLight), which the shader shows as it shows its own
        uniforms["fogAir"].setValue(air);
        if (const auto& medium = layer.medium; medium.layer) {
            uniforms["fogLayer"].setValue(Vector4(medium.density, medium.layer->falloff, medium.layer->baseY, medium.air));
            uniforms["fogTop"].setValue(Vector2(medium.layer->topNoise, 1.f / medium.layer->topNoiseScale));
            uniforms["fogTopOffset"].setValue(layer.topOffset);
        }

        // fogColor is for shaders with a fog of their own, as three.js has it.
        //
        // The fog mix runs LAST in the fragment shader, after tonemapping and
        // encodings (the r129 chunk order) -- i.e. in OUTPUT space -- while
        // Color has authored hex/CSS values as LINEAR since the colour
        // management change. Encoding the uniform here is what makes a fully
        // fogged surface land exactly on the authored value, which is also
        // what a Color background clears to: fog meets background with no
        // horizon line, the property scenes are designed around. Without it,
        // full fog converged to EOTF(authored) -- near-black for any dusk
        // haze -- while the background stayed at the authored value.
        //
        // Which encode, though, depends on WHERE this pass is drawing. The
        // shader's linearToOutputTexel is compiled from the bound target's colour
        // space, and a RenderTarget defaults to NoColorSpace, for which that
        // transform is the identity. Encoding to sRGB unconditionally therefore
        // put an sRGB value into a linear buffer for every offscreen pass -- an
        // EffectComposer, the transmission backdrop, a mirror target -- roughly
        // trebling the fog there, and reopening against the background clear the
        // very horizon seam this encode exists to close, because GLBackground
        // already chooses ITS encode from the bound target (see setClear).
        auto encode = [&](const Color& authored) {
            Color c;
            c.copy(authored);
            ColorManagement::workingToColorSpace(c, outputColorSpace);
            return c;
        };

        if (fog.index() == 0) {

            auto& f = std::get<Fog>(fog);
            uniforms.at("fogColor").value<Color>().copy(encode(f.color));

            uniforms.at("fogNear").value<float>() = f.nearPlane;
            uniforms.at("fogFar").value<float>() = f.farPlane;
        } else {

            auto& f = std::get<FogExp2>(fog);
            uniforms.at("fogColor").value<Color>().copy(encode(f.color));

            uniforms.at("fogDensity").value<float>() = f.density;
        }
    }

    void refreshMaterialUniforms(UniformMap& uniforms, Material* material, float pixelRatio, int height, RenderTarget* transmissionRenderTarget) {

        const auto& type = material->type();

        if (type == "MeshBasicMaterial") {

            refreshUniformsCommon(uniforms, material);

        } else if (type == "MeshLambertMaterial") {

            auto m = utils::typeCast<MeshLambertMaterial>(material);
            refreshUniformsCommon(uniforms, m);
            refreshUniformsLambert(uniforms, m);

        } else if (type == "MeshToonMaterial") {

            auto m = utils::typeCast<MeshToonMaterial>(material);
            refreshUniformsCommon(uniforms, m);
            refreshUniformsToon(uniforms, m);

        } else if (type == "MeshPhongMaterial") {

            auto m = utils::typeCast<MeshPhongMaterial>(material);
            refreshUniformsCommon(uniforms, m);
            refreshUniformsPhong(uniforms, m);

        } else if (type == "MeshStandardMaterial" || type == "MeshPhysicalMaterial") {

            auto m = utils::typeCast<MeshStandardMaterial>(material);
            refreshUniformsCommon(uniforms, material);

            if (type == "MeshPhysicalMaterial") {
                auto m = utils::typeCast<MeshPhysicalMaterial>(material);
                refreshUniformsPhysical(uniforms, m, transmissionRenderTarget);
            } else {
                refreshUniformsStandard(uniforms, m);
            }

        } else if (type == "MeshMatcapMaterial") {

            auto m = utils::typeCast<MeshMatcapMaterial>(material);
            refreshUniformsCommon(uniforms, m);
            refreshUniformsMatcap(uniforms, m);

        } else if (type == "MeshDepthMaterial") {

            auto m = utils::typeCast<MeshDepthMaterial>(material);
            refreshUniformsCommon(uniforms, m);
            refreshUniformsDepth(uniforms, m);

        } else if (type == "MeshDistanceMaterial") {

            auto m = utils::typeCast<MeshDistanceMaterial>(material);
            refreshUniformsCommon(uniforms, m);
            refreshUniformsDistance(uniforms, m);

        } else if (type == "MeshNormalMaterial") {

            auto m = utils::typeCast<MeshNormalMaterial>(material);
            refreshUniformsCommon(uniforms, m);
            refreshUniformsNormal(uniforms, m);

        } else if (type == "LineBasicMaterial") {

            auto m = utils::typeCast<LineBasicMaterial>(material);
            refreshUniformsLine(uniforms, m);

        } else if (type == "LineDashedMaterial") {

            // The dispatch is on the exact type string, so a LineDashedMaterial
            // never matched "LineBasicMaterial" above and left every one of its
            // uniforms at the ShaderLib defaults: white, opaque, dashSize 1,
            // totalSize 2, scale 1. r129 nests this inside the line branch
            // (WebGLMaterials.js refreshUniformsDash).
            auto m = utils::typeCast<LineDashedMaterial>(material);
            refreshUniformsLine(uniforms, m);
            refreshUniformsDash(uniforms, m);

        } else if (type == "PointsMaterial") {

            auto m = utils::typeCast<PointsMaterial>(material);
            refreshUniformsPoints(uniforms, m, pixelRatio, static_cast<float>(height));

        } else if (type == "ShadowMaterial") {

            const auto m = utils::typeCast<ShadowMaterial>(material);
            uniforms.at("color").value<Color>().copy(m->color);
            uniforms.at("opacity").value<float>() = material->opacity;

        } else if (type == "SpriteMaterial") {

            auto m = utils::typeCast<SpriteMaterial>(material);
            refreshUniformsSprites(uniforms, m);


        } else if (type == "ShaderMaterial") {

            auto m = utils::typeCast<ShaderMaterial>(material);
            m->uniformsNeedUpdate = false;
        }
    }
};

void GLMaterials::refreshFogUniforms(UniformMap& uniforms, FogVariant& fog, const std::vector<Vector3>& air, const GLFogLight::Layer& layer, ColorSpace outputColorSpace) {

    return pimpl_->refreshFogUniforms(uniforms, fog, air, layer, outputColorSpace);
}

void GLMaterials::refreshMaterialUniforms(UniformMap& uniforms, Material* material, float pixelRatio, int height, RenderTarget* transmissionRenderTarget) {

    pimpl_->refreshMaterialUniforms(uniforms, material, pixelRatio, height, transmissionRenderTarget);
}

GLMaterials::GLMaterials(GLProperties& properties)
    : pimpl_(std::make_unique<Impl>(properties)) {}

GLMaterials::~GLMaterials() = default;
