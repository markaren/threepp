
#ifndef THREEPP_PROGRAMPARAMETERS_HPP
#define THREEPP_PROGRAMPARAMETERS_HPP

#include "GLClipping.hpp"
#include "threepp/renderers/common/Lights.hpp"
#include "threepp/renderers/common/RendererCapabilities.hpp"
#include "threepp/renderers/common/ShadowConfig.hpp"
#include "threepp/core/Uniform.hpp"

#include <optional>
#include <string>
#include <unordered_map>

namespace threepp {

    class Scene;
    class Renderer;
    class Texture;

    namespace gl {

        struct MorphLayout;

        struct ProgramParameters {

            std::optional<std::string> shaderID;
            std::string shaderName;

            std::unordered_map<std::string, std::string> defines;

            std::string vertexShader;
            std::string fragmentShader;

            // Material::onBeforeCompile's share key (empty: no hook).
            std::string customProgramCacheKey;

            bool isRawShaderMaterial{};

            std::string precision = "highp";

            bool instancing{};
            bool instancingColor{};
            // Wind in the vertex shader (wind_pars_vertex.glsl).
            bool instanceSway{};
            bool grassWind{};
            // The LOD fade: 0 none, 1 the mesh's (Mesh::setFade), 2 each instance's.
            int lodFade{};

            // Whether `object` is an InstancedMesh with a colour for each instance.
            static bool coloursInstances(Object3D* object);
            // Whether `material` draws `object` with its instances swaying
            // (InstancedMesh::sway), or its blades bending (GrassMesh). Not for
            // an object that wears a ShaderMaterial or RawShaderMaterial.
            static bool sways(Object3D* object, Material* material);
            static bool bends(Object3D* object, Material* material);
            // lodFade for `material` drawing `object`.
            static int fades(Object3D* object, Material* material);

            bool supportsVertexTextures;
            ColorSpace outputEncoding{};
            bool map{};
            ColorSpace mapEncoding{};
            bool matcap{};
            ColorSpace matcapEncoding{};
            bool envMap{};
            int envMapMode{};
            ColorSpace envMapEncoding{};
            bool envMapCubeUV{};
            bool lightMap{};
            ColorSpace lightMapEncoding{};
            bool aoMap{};
            bool emissiveMap{};
            ColorSpace emissiveMapEncoding{};
            bool bumpMap{};
            bool normalMap{};
            bool objectSpaceNormalMap{};
            bool tangentSpaceNormalMap{};
            bool clearcoatMap{};
            bool clearcoatRoughnessMap{};
            bool clearcoatNormalMap{};
            bool displacementMap{};
            bool roughnessMap{};
            bool metalnessMap{};
            bool specularMap{};
            bool alphaMap{};

            // three.js r152 (#25721): "#define MAP_UV uv" etc., one line per
            // map in use, naming the attribute each map samples.
            std::string uvDefines;

            bool opaque{};         // r186: !transparent && Normal blending && !alphaToCoverage
            bool alphaHash{};      // r154 #24271
            bool alphaToCoverage{};// r161 #22172

            bool gradientMap{};

            bool sheen{};
            bool pbrSpecular{};
            bool iridescence{};

            bool transmission{};
            bool transmissionMap{};
            bool transmissionCoverage{};// transmissive AND alpha-blended: alpha is coverage
            bool thicknessMap{};

            // MaterialWithPlanarReflection holds a mirror texture: the specular
            // environment reads it where it was drawn (USE_PLANAR_REFLECTION).
            bool planarReflection{};
            bool flow{};// running water (MeshStandardMaterial::flow)

            std::optional<CombineOperation> combine;

            bool vertexTangents{};
            bool vertexColors{};
            bool vertexAlphas{};
            bool vertexUvs{};
            bool uvsVertexOnly{};

            bool fog{};
            bool useFog{};
            bool fogExp2{};
            bool fogLayer{};   // Scene::heightFog
            bool fogTopNoise{};// and its topNoise

            bool flatShading{};

            bool sizeAttenuation{};
            bool logarithmicDepthBuffer{};

            bool labels{};// writes its object's label in place of the colour (GLRenderer::readLabels)

            bool skinning{};
            size_t maxBones{};
            bool useVertexTexture{};
            bool tetSkinning{};

            bool morphTargets{};
            bool morphNormals{};
            int morphTargetsCount{};
            int morphTextureStride{};

            size_t numDirLights{};
            size_t numPointLights{};
            size_t numSpotLights{};
            size_t numRectAreaLights{};
            size_t numHemiLights{};

            size_t numDirLightShadows{};
            size_t numPointLightShadows{};
            size_t numSpotLightShadows{};

            int numClippingPlanes{};
            int numClipIntersection{};

            bool dithering{};

            bool shadowMapEnabled{};
            ShadowMap shadowMapType{};

            ToneMapping toneMapping{};
            bool useLegacyLights{};

            // A shader that leaves what the screen shows, drawn into the frame of
            // linear light: 1 linear, 2 encoded into shownEncoding; and the curve
            // its light will be shown through. 3: straight to the screen without that
            // curve, which its fog still goes through. 0 everywhere else.
            int shown{};
            ToneMapping shownThrough{};
            ColorSpace shownEncoding{};

            bool premultipliedAlpha{};

            float alphaTest{};
            bool doubleSided{};
            bool flipSided{};

            int depthPacking{};

            std::optional<std::string> index0AttributeName;

            UniformMap* uniforms = nullptr;

            ProgramParameters(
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
                    // Colour space the fragment shader must encode into: the
                    // bound render target's, or the renderer's when drawing to
                    // the screen. Resolved by the caller, which is the only
                    // side that knows what is currently bound.
                    ColorSpace outputColorSpace,
                    // Tone mapping compiled into the program, resolved by the
                    // caller for the same reason: the renderer's operator when
                    // drawing to the screen (or a display target), None into
                    // an ordinary render target. See GLRenderer.
                    ToneMapping toneMapping,
                    // The morphing of the geometry being drawn, which need not
                    // be the object's own.
                    const MorphLayout& morph);

            [[nodiscard]] std::string hash() const;
        };

    }// namespace gl

}// namespace threepp

#endif//THREEPP_PROGRAMPARAMETERS_HPP
