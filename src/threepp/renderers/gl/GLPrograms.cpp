
#include "threepp/renderers/gl/GLPrograms.hpp"

#include "threepp/materials/RawShaderMaterial.hpp"
#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/utils/StringUtils.hpp"
#include "threepp/renderers/gl/GLCapabilities.hpp"
#include "threepp/renderers/gl/GLState.hpp"

#include "threepp/renderers/shaders/ShaderLib.hpp"

#include <algorithm>

using namespace threepp;
using namespace threepp::gl;

namespace {

    std::unordered_map<std::string, std::string> shaderIDs{
            {"MeshDepthMaterial", "depth"},
            {"MeshDistanceMaterial", "distanceRGBA"},
            {"MeshNormalMaterial", "normal"},
            {"MeshBasicMaterial", "basic"},
            {"MeshLambertMaterial", "lambert"},
            {"MeshPhongMaterial", "phong"},
            {"MeshToonMaterial", "toon"},
            {"MeshStandardMaterial", "physical"},
            {"MeshPhysicalMaterial", "physical"},
            {"MeshMatcapMaterial", "matcap"},
            {"LineBasicMaterial", "basic"},
            {"LineDashedMaterial", "dashed"},
            {"PointsMaterial", "points"},
            {"ShadowMaterial", "shadow"},
            {"SpriteMaterial", "sprite"}};

}// namespace


GLPrograms::GLPrograms(GLState& state, GLBindingStates& bindingStates, GLClipping& clipping)
    : logarithmicDepthBuffer(GLCapabilities::instance().logarithmicDepthBuffer),
      floatVertexTextures(GLCapabilities::instance().floatVertexTextures),
      maxVertexUniforms(GLCapabilities::instance().maxVertexUniforms),
      vertexTextures(GLCapabilities::instance().vertexTextures),
      state(state),
      bindingStates(bindingStates),
      clipping(clipping) {}


ProgramParameters GLPrograms::getParameters(
        const GLRenderer& renderer,
        const ShadowConfig& shadowConfig,
        const RendererCapabilities& capabilities,
        const GLClipping& clipping,
        Material* material,
        const Lights::LightState& lights,
        size_t numShadows,
        Scene* scene,
        Object3D* object,
        Texture* resolvedEnvMap,
        ColorSpace outputColorSpace,
        ToneMapping toneMapping,
        const MorphLayout& morph) {

    return {renderer, shadowConfig, capabilities, clipping, lights, numShadows, object, scene, material, resolvedEnvMap, shaderIDs, outputColorSpace, toneMapping, morph};
}

std::string GLPrograms::getProgramCacheKey(const GLRenderer& renderer, const ProgramParameters& parameters) {

    std::vector<std::string> array;

    if (parameters.shaderID) {

        array.emplace_back(*parameters.shaderID);

    } else {

        array.emplace_back(parameters.fragmentShader);
        array.emplace_back(parameters.vertexShader);
    }

    if (!parameters.defines.empty()) {

        for (const auto& [name, value] : parameters.defines) {

            array.emplace_back(name);
            array.emplace_back(value);
        }
    }

    if (!parameters.isRawShaderMaterial) {

        auto hash = utils::split(parameters.hash(), '\n');
        for (const auto& value : hash) {

            array.emplace_back(value);
        }

        array.emplace_back(std::to_string(as_integer(renderer.outputColorSpace)));
    }

    if (!parameters.customProgramCacheKey.empty()) {
        array.emplace_back(parameters.customProgramCacheKey);
    }

    return utils::join(array);
}

UniformMap* GLPrograms::getUniforms(Material& material) {

    if (shaderIDs.contains(material.type())) {

        auto shaderID = shaderIDs.at(material.type());

        auto& shader = shaders::ShaderLib::instance().get(shaderID);
        return &shader.uniforms;
    }

    if (auto shaderMaterial = material.as<ShaderMaterial>()) {
        return &shaderMaterial->uniforms;
    }

    return nullptr;
}

GLProgram* GLPrograms::acquireProgram(const GLRenderer& renderer, const ProgramParameters& parameters, const std::string& cacheKey) {

    GLProgram* program = nullptr;

    // Check if code has been already compiled
    for (auto& preexistingProgram : programs) {

        if (preexistingProgram->cacheKey == cacheKey) {

            program = preexistingProgram.get();
            ++(program->usedTimes);

            break;
        }
    }

    if (!program) {

        programs.emplace_back(std::make_unique<GLProgram>(&renderer, cacheKey, &parameters, &bindingStates));
        program = programs.back().get();
    }

    return program;
}

void GLPrograms::releaseProgram(GLProgram* program) {

    if (--(program->usedTimes) == 0) {

        if (const auto it = std::ranges::find_if(programs, [program](auto& p) {
                return p->id == program->id;
            });
            it != programs.end()) {

            const auto glProgram = program->program;

            program->destroy();

            // The name is free for reuse once nothing has it current: drop it
            // from the program cache or the next program to be handed the same
            // name skips its glUseProgram.
            state.purgeProgram(glProgram);

            programs.erase(it);// Remove the element from the vector
        }
    }
}
