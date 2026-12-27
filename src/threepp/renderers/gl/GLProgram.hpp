// https://github.com/mrdoob/three.js/blob/r129/src/renderers/webgl/WebGLProgram.js

#ifndef THREEPP_GLPROGRAM_HPP
#define THREEPP_GLPROGRAM_HPP

#include "GLUniforms.hpp"
#include "ProgramParameters.hpp"

#include <memory>
#include <utility>

namespace threepp {

    class GLRenderer;

    namespace gl {

        class GLBindingStates;

        // The GLSL of a function that applies the curve, and of one that encodes
        // into a colour space (tonemapping_pars_fragment, encodings_pars_fragment).
        std::string toneMappingFunction(const std::string& name, ToneMapping toneMapping);
        std::string texelEncodingFunction(const std::string& name, ColorSpace colorSpace);

        struct GLProgram {

            std::string name;
            int id = programIdCount++;
            std::string cacheKey;
            int usedTimes = 1;
            int program = -1;

            GLProgram(const GLRenderer* renderer, std::string cacheKey, const ProgramParameters* parameters, GLBindingStates* bindingStates);

            GLProgram(const GLProgram&) = delete;
            GLProgram(GLProgram&&) = delete;
            GLProgram& operator=(const GLProgram&) = delete;
            GLProgram& operator=(GLProgram&&) = delete;

            GLUniforms* getUniforms();

            const std::unordered_map<std::string, int>& getAttributes();

            void destroy();

        protected:
            GLBindingStates* bindingStates = nullptr;
            std::unique_ptr<GLUniforms> cachedUniforms;
            std::unordered_map<std::string, int> cachedAttributes;

            GLProgram() = default;

            // Deliberately NOT atomic, unlike the Object3D/BufferGeometry/Material/
    // Texture counters: a GLProgram is only ever constructed while the GL
    // context is current, and a GL context belongs to exactly one thread. There
    // is no second thread that can reach this.
    inline static int programIdCount{0};
        };

    }// namespace gl

}// namespace threepp

#endif//THREEPP_GLPROGRAM_HPP
