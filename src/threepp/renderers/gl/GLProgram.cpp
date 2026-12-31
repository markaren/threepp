
#include "threepp/renderers/gl/GLProgram.hpp"

#include "threepp/renderers/gl/GLBindingStates.hpp"
#include "threepp/renderers/gl/GLPrograms.hpp"
#include "threepp/renderers/gl/GLUniforms.hpp"
#include "threepp/renderers/gl/GLUtils.hpp"

#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/renderers/shaders/ShaderChunk.hpp"
#include "threepp/utils/RegexUtil.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <algorithm>
#include <cmath>
#include "threepp/renderers/gl/GLLog.hpp"
#include <list>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GLES3/gl32.h>
#endif

using namespace threepp;
using namespace threepp::gl;

namespace {

    inline unsigned int createShader(int type, const char* str) {

        const auto shader = glCreateShader(type);

        glShaderSource(shader, 1, &str, nullptr);
        glCompileShader(shader);

        return shader;
    }

    std::pair<std::string, std::string> getEncodingComponents(ColorSpace encoding) {

        switch (encoding) {

            case ColorSpace::NoColorSpace:
                return {"Linear", "( value )"};
            case ColorSpace::Linear:
                return {"Linear", "( value )"};
            case ColorSpace::sRGB:
                return {"sRGB", "( value )"};
            case ColorSpace::RGBE:
                return {"RGBE", "( value )"};
            case ColorSpace::RGBM7:
                return {"RGBM", "( value, 7.0 )"};
            case ColorSpace::RGBM16:
                return {"RGBM", "( value, 16.0 )"};
            case ColorSpace::RGBD:
                return {"RGBD", "( value, 256.0 )"};
            case ColorSpace::Gamma:
                return {"Gamma", "( value, float( GAMMA_FACTOR ) )"};
            case ColorSpace::LogLuv:
                return {"LogLuv", "( value )"};
            default:
                THREEPP_LOG(kLogProgram, Warn) << "Color space " << as_integer(encoding)
                                               << " is not supported here; the shader reads the value as linear";
                return {"Linear", "( value )"};
        }
    }

    std::string loopReplacer(const std::smatch& match) {

        static std::regex reg1(R"(\[\s*i\s*\])");
        static std::regex reg2("UNROLLED_LOOP_INDEX");

        auto start = utils::parseInt(match[1].str());
        auto end = utils::parseInt(match[2].str());

        std::stringstream ss;
        for (int i = start; i < end; ++i) {

            auto str = std::regex_replace(match[3].str(), reg1, "[ " + std::to_string(i) + " ]");
            utils::replaceAll(str, "UNROLLED_LOOP_INDEX", std::to_string(i));
            ss << str;
        }

        return ss.str();
    }

    std::string getTexelDecodingFunction(const std::string& functionName, ColorSpace encoding) {

        const auto components = getEncodingComponents(encoding);
        return "vec4 " + functionName + "( vec4 value ) { return " + components.first + "ToLinear" + components.second + "; }";
    }

    std::string getTexelEncodingFunction(const std::string& functionName, ColorSpace encoding) {

        const auto components = getEncodingComponents(encoding);
        return "vec4 " + functionName + "( vec4 value ) { return LinearTo" + components.first + components.second + "; }";
    }

    std::string getToneMappingFunction(const std::string& functionName, ToneMapping toneMapping) {

        std::string toneMappingName;

        switch (toneMapping) {

            case ToneMapping::Linear:
                toneMappingName = "Linear";
                break;

            case ToneMapping::Reinhard:
                toneMappingName = "Reinhard";
                break;

            case ToneMapping::Cineon:
                toneMappingName = "OptimizedCineon";
                break;

            case ToneMapping::ACESFilmic:
                toneMappingName = "ACESFilmic";
                break;

            case ToneMapping::Neutral:
                toneMappingName = "Neutral";
                break;

            case ToneMapping::AgX:
                toneMappingName = "AgX";
                break;

            case ToneMapping::Custom:
                toneMappingName = "Custom";
                break;

            default:
                THREEPP_LOG(kLogProgram, Warn) << "Tone mapping " << as_integer(toneMapping)
                                               << " is not supported; the shader uses linear tone mapping";
                toneMappingName = "Linear";
        }

        return "vec3 " + functionName + "( vec3 color ) { return " + toneMappingName + "ToneMapping( color ); }";
    }

    std::string generateDefines(const std::unordered_map<std::string, std::string>& defines) {

        std::list<std::string> chunks;

        for (const auto& [name, value] : defines) {

            if (value == "false") continue;

            std::stringstream chunk;
            chunk << "#define " << name << " " << value;
            chunks.emplace_back(chunk.str());
        }

        return utils::join(chunks);
    }

    std::unordered_map<std::string, GLint> fetchAttributeLocations(GLuint program) {

        std::unordered_map<std::string, GLint> attributes;

        GLint n;
        glGetProgramiv(program, GL_ACTIVE_ATTRIBUTES, &n);

        GLsizei length;
        GLint size;
        GLenum type;
        GLchar nameBuffer[256];
        for (int i = 0; i < n; ++i) {

            glGetActiveAttrib(program, i, 256, &length, &size, &type, nameBuffer);

            std::string name(nameBuffer, length);
            attributes[name] = glGetAttribLocation(program, name.c_str());
        }

        return attributes;
    }

    bool filterEmptyLine(const std::string& str) {

        return str.empty();
    }

    void replaceLightNums(std::string& str, const ProgramParameters* parameters) {

        std::string& result = str;
        utils::replaceAll(result, "NUM_DIR_LIGHTS", std::to_string(parameters->numDirLights));
        utils::replaceAll(result, "NUM_SPOT_LIGHTS", std::to_string(parameters->numSpotLights));
        utils::replaceAll(result, "NUM_RECT_AREA_LIGHTS", std::to_string(parameters->numRectAreaLights));
        utils::replaceAll(result, "NUM_POINT_LIGHTS", std::to_string(parameters->numPointLights));
        utils::replaceAll(result, "NUM_HEMI_LIGHTS", std::to_string(parameters->numHemiLights));
        utils::replaceAll(result, "NUM_DIR_LIGHT_SHADOWS", std::to_string(parameters->numDirLightShadows));
        utils::replaceAll(result, "NUM_SPOT_LIGHT_SHADOWS", std::to_string(parameters->numSpotLightShadows));
        utils::replaceAll(result, "NUM_POINT_LIGHT_SHADOWS", std::to_string(parameters->numPointLightShadows));
    }

    void replaceClippingPlaneNums(std::string& str, const ProgramParameters* parameters) {

        utils::replaceAll(str, "NUM_CLIPPING_PLANES", std::to_string(parameters->numClippingPlanes));
        utils::replaceAll(str, "UNION_CLIPPING_PLANES", std::to_string(parameters->numClippingPlanes - parameters->numClipIntersection));
    }

    // Resolve Includes

    std::string resolveIncludes(const std::string& str) {

        static const std::regex rex("#include +<([\\w\\d.]+)>");

        std::string result;

        std::sregex_iterator rex_it(str.begin(), str.end(), rex);
        std::sregex_iterator rex_end;
        size_t pos = 0;

        while (rex_it != rex_end) {
            std::smatch match = *rex_it;
            result.append(str, pos, match.position(0) - pos);
            pos = match.position(0) + match.length(0);

            const std::ssub_match& sub = match[1];
            const std::string& r = shaders::ShaderChunk::instance().get(sub.str());
            if (r.empty()) {
                std::stringstream ss;
                ss << "unable to resolve #include <" << sub.str() << ">";
                throw std::logic_error(ss.str());
            }
            result.append(resolveIncludes(r));// a chunk may include another
            ++rex_it;
        }

        if (pos == 0) return str;
        else {
            result.append(str, pos, str.length());
            return result;
        }
    }

    // Unroll loops

    std::string unrollLoops(const std::string& glsl) {

        static const std::regex rex(R"(#pragma unroll_loop_start\s+for\s*\(\s*int\s+i\s*=\s*(\d+)\s*;\s*i\s*<\s*(\d+)\s*;\s*i\s*\+\+\s*\)\s*\{([\s\S]+?)\}\s+#pragma unroll_loop_end)");

        return regex_replace(glsl, rex, loopReplacer);
    }

    inline std::string generatePrecision() {

#ifdef __EMSCRIPTEN__
        // GLSL ES 3.00 gives shadow samplers no default precision, and the
        // shadow chunks declare sampler2DShadow / samplerCubeShadow (three.js
        // r186 WebGLProgram declares the same).
        return "precision highp float;\nprecision highp int;\nprecision highp sampler2DShadow;\nprecision highp samplerCubeShadow;\n#define HIGH_PRECISION";
#else
        return "precision highp float;\nprecision highp int;\n#define HIGH_PRECISION";
#endif
    }

    std::string generateShadowMapTypeDefine(const ProgramParameters* parameters) {

        std::string shadowMapTypeDefine = "SHADOWMAP_TYPE_BASIC";

        // PCFSoft was removed in three.js r183: it compiles as PCF, whose
        // Vogel-disk filter is the softer of the two anyway.
        if (parameters->shadowMapType == ShadowMap::PFC || parameters->shadowMapType == ShadowMap::PFCSoft) {

            shadowMapTypeDefine = "SHADOWMAP_TYPE_PCF";

        } else if (parameters->shadowMapType == ShadowMap::VSM) {

            shadowMapTypeDefine = "SHADOWMAP_TYPE_VSM";
        }

        return shadowMapTypeDefine;
    }

    std::string generateEnvMapTypeDefine(const ProgramParameters* parameters) {

        std::string envMapTypeDefine = "ENVMAP_TYPE_CUBE";

        if (parameters->envMap) {

            switch (parameters->envMapMode) {

                case as_integer(Mapping::CubeReflection):
                case as_integer(Mapping::CubeRefraction):
                    envMapTypeDefine = "ENVMAP_TYPE_CUBE";
                    break;

                case as_integer(Mapping::CubeUVReflection):
                case as_integer(Mapping::CubeUVRefraction):
                    envMapTypeDefine = "ENVMAP_TYPE_CUBE_UV";
                    break;
            }
        }

        return envMapTypeDefine;
    }

    std::string generateEnvMapModeDefine(const ProgramParameters* parameters) {

        std::string envMapModeDefine = "ENVMAP_MODE_REFLECTION";

        if (parameters->envMap) {

            switch (parameters->envMapMode) {

                case as_integer(Mapping::CubeRefraction):
                case as_integer(Mapping::CubeUVRefraction):

                    envMapModeDefine = "ENVMAP_MODE_REFRACTION";
                    break;
            }
        }

        return envMapModeDefine;
    }

    std::string generateEnvMapBlendingDefine(const ProgramParameters* parameters) {

        std::string envMapBlendingDefine = "ENVMAP_BLENDING_NONE";

        if (parameters->envMap && parameters->combine.has_value()) {

            switch (*parameters->combine) {

                case CombineOperation::Multiply:
                    envMapBlendingDefine = "ENVMAP_BLENDING_MULTIPLY";
                    break;

                case CombineOperation::Mix:
                    envMapBlendingDefine = "ENVMAP_BLENDING_MIX";
                    break;

                case CombineOperation::Add:
                    envMapBlendingDefine = "ENVMAP_BLENDING_ADD";
                    break;
            }
        }

        return envMapBlendingDefine;
    }


}// namespace


std::string gl::toneMappingFunction(const std::string& name, ToneMapping toneMapping) {

    return getToneMappingFunction(name, toneMapping);
}

std::string gl::texelEncodingFunction(const std::string& name, ColorSpace colorSpace) {

    return getTexelEncodingFunction(name, colorSpace);
}

GLProgram::GLProgram(const GLRenderer* renderer, std::string cacheKey, const ProgramParameters* parameters, GLBindingStates* bindingStates)
    : cacheKey(std::move(cacheKey)), bindingStates(bindingStates) {

    auto& defines = parameters->defines;

    auto vertexShader = parameters->vertexShader;
    auto fragmentShader = parameters->fragmentShader;

    auto shadowMapTypeDefine = generateShadowMapTypeDefine(parameters);
    auto envMapTypeDefine = generateEnvMapTypeDefine(parameters);
    auto envMapModeDefine = generateEnvMapModeDefine(parameters);
    auto envMapBlendingDefine = generateEnvMapBlendingDefine(parameters);

    auto customDefines = generateDefines(defines);

    this->program = glCreateProgram();

    std::string prefixVertex, prefixFragment;

    if (parameters->isRawShaderMaterial) {

        {
            std::vector<std::string> v{customDefines};

            v.erase(
                    std::remove_if(
                            v.begin(),
                            v.end(),
                            [](const std::string& s) { return filterEmptyLine(s); }),
                    v.end());

            prefixVertex = utils::join(v);

            if (!prefixVertex.empty()) {

                prefixVertex += "\n";
            }
        }

        {
            std::vector<std::string> v{customDefines};

            v.erase(
                    std::remove_if(
                            v.begin(),
                            v.end(),
                            [](const std::string& s) { return filterEmptyLine(s); }),
                    v.end());

            prefixFragment = utils::join(v);

            if (!prefixFragment.empty()) {

                prefixFragment += "\n";
            }
        }
    } else {

        {
            std::vector<std::string> v{

                    generatePrecision(),

                    "#define SHADER_NAME " + parameters->shaderName,

                    customDefines,

                    parameters->instancing ? "#define USE_INSTANCING" : "",
                    parameters->instancingColor ? "#define USE_INSTANCING_COLOR" : "",
                    parameters->instanceSway ? "#define USE_INSTANCE_SWAY" : "",
                    parameters->grassWind ? "#define USE_GRASS_WIND" : "",
                    parameters->lodFade ? "#define USE_LOD_FADE" : "",
                    parameters->lodFade == 2 ? "#define USE_INSTANCING_FADE" : "",

                    parameters->supportsVertexTextures ? "#define VERTEX_TEXTURES" : "",

                    "#define MAX_BONES " + std::to_string(parameters->maxBones),
                    (parameters->useFog && parameters->fog) ? "#define USE_FOG" : "",
                    (parameters->useFog && parameters->fogExp2) ? "#define FOG_EXP2" : "",
                    (parameters->useFog && parameters->fogLayer) ? "#define FOG_LAYER" : "",

                    parameters->map ? "#define USE_MAP" : "",
                    parameters->envMap ? "#define USE_ENVMAP" : "",
                    parameters->envMap ? "#define " + envMapModeDefine : "",
                    parameters->lightMap ? "#define USE_LIGHTMAP" : "",
                    parameters->aoMap ? "#define USE_AOMAP" : "",
                    parameters->emissiveMap ? "#define USE_EMISSIVEMAP" : "",
                    parameters->bumpMap ? "#define USE_BUMPMAP" : "",
                    parameters->normalMap ? "#define USE_NORMALMAP" : "",
                    (parameters->normalMap && parameters->objectSpaceNormalMap) ? "#define OBJECTSPACE_NORMALMAP" : "",
                    (parameters->normalMap && parameters->tangentSpaceNormalMap) ? "#define TANGENTSPACE_NORMALMAP" : "",

                    parameters->clearcoatMap ? "#define USE_CLEARCOATMAP" : "",
                    parameters->clearcoatRoughnessMap ? "#define USE_CLEARCOAT_ROUGHNESSMAP" : "",
                    parameters->clearcoatNormalMap ? "#define USE_CLEARCOAT_NORMALMAP" : "",
                    parameters->displacementMap && parameters->supportsVertexTextures ? "#define USE_DISPLACEMENTMAP" : "",
                    parameters->specularMap ? "#define USE_SPECULARMAP" : "",
                    parameters->roughnessMap ? "#define USE_ROUGHNESSMAP" : "",
                    parameters->metalnessMap ? "#define USE_METALNESSMAP" : "",
                    parameters->alphaMap ? "#define USE_ALPHAMAP" : "",
                    parameters->alphaHash ? "#define USE_ALPHAHASH" : "",
                    parameters->transmission ? "#define USE_TRANSMISSION" : "",
                    parameters->transmissionMap ? "#define USE_TRANSMISSIONMAP" : "",
                    parameters->thicknessMap ? "#define USE_THICKNESSMAP" : "",
                    parameters->planarReflection ? "#define USE_PLANAR_REFLECTION" : "",
                    parameters->flow ? "#define USE_FLOW" : "",

                    parameters->vertexTangents ? "#define USE_TANGENT" : "",
                    parameters->vertexColors ? "#define USE_COLOR" : "",
                    parameters->vertexAlphas ? "#define USE_COLOR_ALPHA" : "",
                    parameters->vertexUvs ? "#define USE_UV" : "",
                    parameters->uvsVertexOnly ? "#define UVS_VERTEX_ONLY" : "",
                    parameters->uvDefines,

                    parameters->flatShading ? "#define FLAT_SHADED" : "",

                    parameters->skinning ? "#define USE_SKINNING" : "",
                    parameters->useVertexTexture ? "#define BONE_TEXTURE" : "",

                    parameters->tetSkinning ? "#define USE_TET_SKIN" : "",

                    parameters->morphTargets ? "#define USE_MORPHTARGETS" : "",
                    parameters->morphNormals && !parameters->flatShading ? "#define USE_MORPHNORMALS" : "",
                    parameters->morphTargets ? "#define MORPHTARGETS_COUNT " + std::to_string(parameters->morphTargetsCount) : "",
                    parameters->morphTargets ? "#define MORPHTARGETS_TEXTURE_STRIDE " + std::to_string(parameters->morphTextureStride) : "",
                    parameters->doubleSided ? "#define DOUBLE_SIDED" : "",
                    parameters->flipSided ? "#define FLIP_SIDED" : "",

                    parameters->shadowMapEnabled ? "#define USE_SHADOWMAP" : "",
                    parameters->shadowMapEnabled ? "#define " + shadowMapTypeDefine : "",

                    parameters->sizeAttenuation ? "#define USE_SIZEATTENUATION" : "",

                    parameters->logarithmicDepthBuffer ? "#define USE_LOGDEPTHBUF" : "",

                    "uniform mat4 modelMatrix;",
                    "uniform mat4 modelViewMatrix;",
                    "uniform mat4 projectionMatrix;",
                    "uniform mat4 viewMatrix;",
                    "uniform mat3 normalMatrix;",
                    "uniform vec3 cameraPosition;",
                    "uniform bool isOrthographic;",

                    "#ifdef USE_INSTANCING",

                    "	attribute mat4 instanceMatrix;",

                    "#endif",

                    "#ifdef USE_INSTANCING_COLOR",

                    "	attribute vec3 instanceColor;",

                    "#endif",

                    "attribute vec3 position;",
                    "attribute vec3 normal;",
                    "attribute vec2 uv;",

                    "#if defined( USE_LIGHTMAP ) || defined( USE_AOMAP ) || defined( USE_UV2_ATTRIBUTE )",

                    "	attribute vec2 uv2;",

                    "#endif",

                    "#ifdef USE_UV3_ATTRIBUTE",

                    "	attribute vec2 uv3;",

                    "#endif",

                    "#ifdef USE_TANGENT",

                    "	attribute vec4 tangent;",

                    "#endif",

                    "#if defined( USE_COLOR_ALPHA )",

                    "	attribute vec4 color;",

                    "#elif defined( USE_COLOR )",

                    "	attribute vec3 color;",

                    "#endif",

                    "#ifdef USE_SKINNING",

                    "	attribute vec4 skinIndex;",
                    "	attribute vec4 skinWeight;",

                    "#endif",

                    "#ifdef USE_TET_SKIN",

                    "	attribute vec4 tetIndex;",
                    "	attribute vec4 tetWeight;",
                    "	attribute vec3 tetRestInv0;",
                    "	attribute vec3 tetRestInv1;",
                    "	attribute vec3 tetRestInv2;",

                    "#endif",

                    // Its functions read the matrices and instanceMatrix declared above.
                    parameters->instanceSway || parameters->grassWind ? shaders::ShaderChunk::instance().get("wind_pars_vertex") : "",

                    "\n"

            };

            v.erase(std::remove_if(v.begin(), v.end(), [](const std::string& s) {
                        return s.empty();
                    }),
                    v.end());

            prefixVertex = utils::join(v);
        }

        {
            std::vector<std::string> v{

                    generatePrecision(),

                    "#define SHADER_NAME " + parameters->shaderName,

                    customDefines,

                    (parameters->alphaTest != 0) ? "#define ALPHATEST " + floatToString(parameters->alphaTest) + (!(std::isnan(std::fmod(parameters->alphaTest, 1.f))) ? "" : ".0") : "",// add ".0" if integer

                    parameters->lodFade ? "#define USE_LOD_FADE" : "",

                    (parameters->useFog && parameters->fog) ? "#define USE_FOG" : "",
                    (parameters->useFog && parameters->fogExp2) ? "#define FOG_EXP2" : "",
                    (parameters->useFog && parameters->fogLayer) ? "#define FOG_LAYER" : "",
                    (parameters->useFog && parameters->fogTopNoise) ? "#define FOG_TOP_NOISE" : "",

                    parameters->map ? "#define USE_MAP" : "",
                    parameters->matcap ? "#define USE_MATCAP" : "",
                    parameters->envMap ? "#define USE_ENVMAP" : "",
                    parameters->envMap ? "#define " + envMapTypeDefine : "",
                    parameters->envMap ? "#define " + envMapModeDefine : "",
                    parameters->envMap ? "#define " + envMapBlendingDefine : "",
                    parameters->lightMap ? "#define USE_LIGHTMAP" : "",
                    parameters->aoMap ? "#define USE_AOMAP" : "",
                    parameters->emissiveMap ? "#define USE_EMISSIVEMAP" : "",
                    parameters->bumpMap ? "#define USE_BUMPMAP" : "",
                    parameters->normalMap ? "#define USE_NORMALMAP" : "",
                    (parameters->normalMap && parameters->objectSpaceNormalMap) ? "#define OBJECTSPACE_NORMALMAP" : "",
                    (parameters->normalMap && parameters->tangentSpaceNormalMap) ? "#define TANGENTSPACE_NORMALMAP" : "",
                    parameters->clearcoatMap ? "#define USE_CLEARCOATMAP" : "",
                    parameters->clearcoatRoughnessMap ? "#define USE_CLEARCOAT_ROUGHNESSMAP" : "",
                    parameters->clearcoatNormalMap ? "#define USE_CLEARCOAT_NORMALMAP" : "",
                    parameters->specularMap ? "#define USE_SPECULARMAP" : "",
                    parameters->roughnessMap ? "#define USE_ROUGHNESSMAP" : "",
                    parameters->metalnessMap ? "#define USE_METALNESSMAP" : "",
                    parameters->alphaMap ? "#define USE_ALPHAMAP" : "",
                    parameters->alphaHash ? "#define USE_ALPHAHASH" : "",
                    parameters->alphaToCoverage ? "#define ALPHA_TO_COVERAGE" : "",
                    parameters->opaque ? "#define OPAQUE" : "",

                    parameters->sheen ? "#define USE_SHEEN" : "",
                    parameters->pbrSpecular ? "#define USE_SPECULAR" : "",
                    parameters->iridescence ? "#define USE_IRIDESCENCE" : "",
                    parameters->transmission ? "#define USE_TRANSMISSION" : "",
                    parameters->transmissionMap ? "#define USE_TRANSMISSIONMAP" : "",
                    parameters->transmissionCoverage ? "#define TRANSMISSION_COVERAGE" : "",
                    parameters->thicknessMap ? "#define USE_THICKNESSMAP" : "",
                    parameters->planarReflection ? "#define USE_PLANAR_REFLECTION" : "",
                    parameters->flow ? "#define USE_FLOW" : "",

                    parameters->vertexTangents ? "#define USE_TANGENT" : "",
                    parameters->vertexColors || parameters->instancingColor ? "#define USE_COLOR" : "",
                    parameters->vertexAlphas ? "#define USE_COLOR_ALPHA" : "",
                    parameters->vertexUvs ? "#define USE_UV" : "",
                    parameters->uvsVertexOnly ? "#define UVS_VERTEX_ONLY" : "",

                    parameters->gradientMap ? "#define USE_GRADIENTMAP" : "",

                    parameters->flatShading ? "#define FLAT_SHADED" : "",

                    parameters->doubleSided ? "#define DOUBLE_SIDED" : "",
                    parameters->flipSided ? "#define FLIP_SIDED" : "",

                    parameters->shadowMapEnabled ? "#define USE_SHADOWMAP" : "",
                    parameters->shadowMapEnabled ? "#define " + shadowMapTypeDefine : "",

                    parameters->premultipliedAlpha ? "#define PREMULTIPLIED_ALPHA" : "",

                    parameters->useLegacyLights ? "#define USE_LEGACY_LIGHTS" : "",

                    parameters->logarithmicDepthBuffer ? "#define USE_LOGDEPTHBUF" : "",

                    "uniform mat4 viewMatrix;",
                    "uniform vec3 cameraPosition;",
                    "uniform bool isOrthographic;",

                    (parameters->toneMapping != ToneMapping::None) ? "#define TONE_MAPPING" : "",
                    (parameters->toneMapping != ToneMapping::None) ? shaders::ShaderChunk::instance().tonemapping_pars_fragment() : "",// this code is required here because it is used by the toneMapping() function defined below
                    (parameters->toneMapping != ToneMapping::None) ? getToneMappingFunction("toneMapping", parameters->toneMapping) : "",

                    parameters->dithering ? "#define DITHERING" : "",

                    shaders::ShaderChunk::instance().encodings_pars_fragment(),// this code is required here because it is used by the various encoding/decoding function defined below
                    parameters->map ? getTexelDecodingFunction("mapTexelToLinear", parameters->mapEncoding) : "",
                    parameters->matcap ? getTexelDecodingFunction("matcapTexelToLinear", parameters->matcapEncoding) : "",
                    parameters->envMap ? getTexelDecodingFunction("envMapTexelToLinear", parameters->envMapEncoding) : "",
                    parameters->emissiveMap ? getTexelDecodingFunction("emissiveMapTexelToLinear", parameters->emissiveMapEncoding) : "",
                    parameters->lightMap ? getTexelDecodingFunction("lightMapTexelToLinear", parameters->lightMapEncoding) : "",
                    getTexelEncodingFunction("linearToOutputTexel", parameters->outputEncoding),

                    parameters->depthPacking ? "#define DEPTH_PACKING " + std::to_string(parameters->depthPacking) : "",

                    "\n"

            };

            v.erase(
                    std::remove_if(
                            v.begin(),
                            v.end(),
                            [](const std::string& s) { return s.empty(); }),
                    v.end());

            prefixFragment = utils::join(v);
        }
    }

    vertexShader = resolveIncludes(vertexShader);
    replaceLightNums(vertexShader, parameters);
    replaceClippingPlaneNums(vertexShader, parameters);

    fragmentShader = resolveIncludes(fragmentShader);
    replaceLightNums(fragmentShader, parameters);
    replaceClippingPlaneNums(fragmentShader, parameters);

    vertexShader = unrollLoops(vertexShader);
    fragmentShader = unrollLoops(fragmentShader);

    // The material's own shader to the end, and then the label where its colour
    // would go. Nothing reads the colour any more but for how much it covers, so
    // the compiler drops the rest of the shading.
    const bool labels = parameters->labels && !parameters->isRawShaderMaterial;
    if (labels) {

        fragmentShader = "uniform vec4 labelColor;\n"
                         "uniform float labelCutoff;\n"
                         "#define main shadeSurface\n" +
                         fragmentShader +
                         "\n#undef main\n"
                         "void main() {\n"
                         "	shadeSurface();\n"
                         "	if ( pc_fragColor.a < labelCutoff ) discard;\n"
                         "	label = labelColor;\n"
                         "}\n";
    }

    // What the shader leaves is what the screen is to show. The frame holds light
    // (GLHdrFrame), so the light that is shown as it takes its place, walked to as
    // in lightShownAs().
    if (parameters->shown != 0 && !parameters->isRawShaderMaterial) {

        // 3: straight to the screen, and only the fog's light needs the curve.
        const bool walked = parameters->shown != 3;
        const bool curve = parameters->shownThrough != ToneMapping::None && parameters->shownThrough != ToneMapping::Custom;
        std::string back;
        if (curve) {
            back = shaders::ShaderChunk::instance().tonemapping_pars_fragment() + "\n" +
                   getToneMappingFunction("shownCurve", parameters->shownThrough) + "\n";
        }
        const std::string fog = curve ? "shownCurve( light )" : "( light )";
        back += parameters->shown == 2 && parameters->shownEncoding == ColorSpace::sRGB
                        ? "#define FOG_SHOWN( light ) LinearTosRGB( vec4( " + fog + ", 1.0 ) ).rgb\n"
                        : "#define FOG_SHOWN( light ) " + fog + "\n";
        if (walked) back += "#define main shadeSurface\n";
        fragmentShader = back + fragmentShader;
        if (walked) fragmentShader +=
                         std::string("\n#undef main\n") +
                         "void main() {\n"
                         "	shadeSurface();\n"
                         "	vec3 wanted = max( gl_FragColor.rgb, vec3( 0.0 ) );\n" +
                         (parameters->shown == 2 && parameters->shownEncoding == ColorSpace::sRGB
                                  ? "	wanted = sRGBToLinear( vec4( wanted, 1.0 ) ).rgb;\n"
                                  : "") +
                         (curve ? "	vec3 light = max( wanted, vec3( 1e-4 ) ) / max( toneMappingExposure, 1e-6 );\n"
                                  "	for ( int i = 0; i < 12; i ++ ) light = clamp( light * max( wanted, vec3( 1e-5 ) ) / max( shownCurve( light ), vec3( 1e-5 ) ), 0.0, 64.0 );\n"
                                  "	wanted = light;\n"
                                : "") +
                         "	gl_FragColor.rgb = wanted;\n"
                         "}\n";
    }

    std::string glslVersion{"330 core"};
#ifdef __EMSCRIPTEN__
    glslVersion = "300 es";
#endif

    if (!parameters->isRawShaderMaterial) {

        {
            std::vector<std::string> v{
                    "#version " + glslVersion + "\n",
                    "#define attribute in",
                    "#define varying out",
                    "#define texture2D texture"

            };

            prefixVertex = utils::join(v) + "\n" + prefixVertex;
        }

        {
            std::vector<std::string> v{
                    "#version " + glslVersion + "\n",
                    "#define varying in",
                    labels ? "out highp vec4 label;\nvec4 pc_fragColor;" : "out highp vec4 pc_fragColor;",
                    "#define gl_FragColor pc_fragColor",
                    //                    ( parameters->glslVersion == GLSL3 ) ? "" : "out highp vec4 pc_fragColor;",
                    //                    ( parameters->glslVersion == GLSL3 ) ? "" : "#define gl_FragColor pc_fragColor",
                    "#define gl_FragDepthEXT gl_FragDepth",
                    "#define texture2D texture",
                    "#define textureCube texture",
                    "#define texture2DProj textureProj",
                    "#define texture2DLodEXT textureLod",
                    "#define texture2DProjLodEXT textureProjLod",
                    "#define textureCubeLodEXT textureLod",
                    "#define texture2DGradEXT textureGrad",
                    "#define texture2DProjGradEXT textureProjGrad",
                    "#define textureCubeGradEXT textureGrad"

            };

            prefixFragment = utils::join(v) + "\n" + prefixFragment;
        }
    }

    std::string vertexGlsl = prefixVertex + vertexShader;
    std::string fragmentGlsl = prefixFragment + fragmentShader;

    const auto glVertexShader = createShader(GL_VERTEX_SHADER, vertexGlsl.c_str());
    const auto glFragmentShader = createShader(GL_FRAGMENT_SHADER, fragmentGlsl.c_str());

    glAttachShader(program, glVertexShader);
    glAttachShader(program, glFragmentShader);

    if (parameters->index0AttributeName) {

        glBindAttribLocation(program, 0, parameters->index0AttributeName.value().c_str());

    } else if (parameters->morphTargets) {

        // programs with morphTargets displace position out of attribute 0
        glBindAttribLocation(program, 0, "position");
    }

    glLinkProgram(program);

    if (renderer->checkShaderErrors) {

        // The STATUS, not just the log. Reading only the info log cannot tell a
        // failure from a warning, and cannot see a failure at all when the driver
        // leaves the log empty — so a shader that did not compile produced a
        // program that silently drew nothing, with no way to find out why.
        // r129 checks COMPILE_STATUS per shader and LINK_STATUS for the program.
        const auto reportShader = [&](GLuint shader, const char* stage) {
            GLint compiled = GL_FALSE;
            glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
            if (compiled == GL_TRUE) return;

            GLint len = 0;
            glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
            std::string msg(len > 0 ? static_cast<size_t>(len) : 0, '\0');
            if (len > 0) glGetShaderInfoLog(shader, len, nullptr, msg.data());

            THREEPP_LOG(kLogProgram, Error) << "The " << stage << " shader of '" << parameters->shaderName
                                            << "' did not compile; what uses it draws nothing:\n"
                                            << msg;
        };

        reportShader(glVertexShader, "vertex");
        reportShader(glFragmentShader, "fragment");

        GLint linked = GL_FALSE;
        glGetProgramiv(program, GL_LINK_STATUS, &linked);

        int length;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);

        std::string msg;
        if (length > 0) {
            msg.resize(length);
            GLsizei written = 0;
            glGetProgramInfoLog(program, length, &written, &msg.front());
            msg.resize(std::max<GLsizei>(0, written));
        }
        // A clean link can still report a length of 1 (WebGL does: the log is just its
        // terminating zero), so only a log with something in it is worth printing.
        const bool blank = msg.find_first_not_of(std::string(" \t\r\n\0", 5)) == std::string::npos;

        if (!blank) {

            if (linked == GL_TRUE) {
                THREEPP_LOG(kLogProgram, Warn) << "The shader program of '" << parameters->shaderName
                                               << "' linked with warnings:\n"
                                               << msg;
            } else {
                THREEPP_LOG(kLogProgram, Error) << "The shader program of '" << parameters->shaderName
                                                << "' did not link; what uses it draws nothing:\n"
                                                << msg;
            }

        } else if (linked != GL_TRUE) {

            THREEPP_LOG(kLogProgram, Error) << "The shader program of '" << parameters->shaderName
                                            << "' did not link and the driver gave no log; what uses it draws nothing";
        }
    }

    glDeleteShader(glVertexShader);
    glDeleteShader(glFragmentShader);
}

GLUniforms* GLProgram::getUniforms() {

    if (!cachedUniforms) {
        cachedUniforms = std::make_unique<GLUniforms>(program);
    }

    return cachedUniforms.get();
}

const std::unordered_map<std::string, int>& GLProgram::getAttributes() {

    if (cachedAttributes.empty()) {

        cachedAttributes = fetchAttributeLocations(program);
    }

    return cachedAttributes;
}

void GLProgram::destroy() {

    bindingStates->releaseStatesOfProgram(*this);

    glDeleteProgram(program);
    this->program = -1;
}
