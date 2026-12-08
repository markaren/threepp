// https://github.com/mrdoob/three.js/blob/r129/src/renderers/webgl/WebGLPrograms.js

#ifndef THREEPP_GLPROGRAMS_HPP
#define THREEPP_GLPROGRAMS_HPP

#include "GLClipping.hpp"
#include "GLProgram.hpp"
#include "ProgramParameters.hpp"

#include "threepp/core/Object3D.hpp"
#include <threepp/core/Uniform.hpp>

#include <memory>
#include <string>

#include <vector>

namespace threepp {

    class GLRenderer;

    namespace gl {

        struct GLState;

        struct GLPrograms {

            std::vector<std::unique_ptr<GLProgram>> programs;

            bool logarithmicDepthBuffer;
            bool floatVertexTextures;
            int maxVertexUniforms;
            bool vertexTextures;

        private:
            GLState& state;
            GLClipping& clipping;
            GLBindingStates& bindingStates;

        public:
            GLPrograms(GLState& state, GLBindingStates& bindingStates, GLClipping& clipping);

            static ProgramParameters getParameters(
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
                    const MorphLayout& morph);

            static std::string getProgramCacheKey(const GLRenderer& renderer, const ProgramParameters& parameters);

            static UniformMap* getUniforms(Material& material);

            GLProgram* acquireProgram(const GLRenderer& renderer, const ProgramParameters& parameters, const std::string& cacheKey);

            void releaseProgram(GLProgram* program);
        };

    }// namespace gl

}// namespace threepp

#endif//THREEPP_GLPROGRAMS_HPP
