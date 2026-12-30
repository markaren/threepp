// https://github.com/mrdoob/three.js/blob/r129/src/renderers/webgl/WebGLBindingStates.js

#ifndef THREEPP_GLBINDINGSTATES_HPP
#define THREEPP_GLBINDINGSTATES_HPP

#include "GLAttributes.hpp"
#include "GLCapabilities.hpp"
#include "GLProgram.hpp"

#include "threepp/core/BufferGeometry.hpp"

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace threepp::gl {

    struct GLBindingState {

        std::vector<int> newAttributes;
        std::vector<int> enabledAttributes;
        std::vector<int> attributeDivisors;
        std::optional<unsigned int> object;
        // What the array was set up from: the geometry's set of attributes
        // (BufferGeometry::attributesVersion, empty before the first set-up) and
        // the id of the index, 0 for none.
        std::optional<unsigned int> attributesVersion;
        std::uint64_t index = 0;
        // The version of the index last sent to its buffer.
        unsigned int indexVersion = 0;

        GLBindingState(
                std::vector<int> newAttributes,
                std::vector<int> enabledAttributes,
                std::vector<int> attributeDivisors,
                const std::optional<unsigned int>& object)
            : newAttributes(std::move(newAttributes)),
              enabledAttributes(std::move(enabledAttributes)),
              attributeDivisors(std::move(attributeDivisors)),
              object(object) {}
    };

    class GLBindingStates {

    public:
        explicit GLBindingStates(GLAttributes& attributes);

        void setup(Object3D* object, Material* material, GLProgram* program, BufferGeometry* geometry, BufferAttribute* index);

        // After setup() of an InstancedMesh: the next draw's first instance is row `first`.
        void startAtRow(Object3D* object, GLProgram* program, BufferGeometry* geometry, unsigned int first);

        void initAttributes();

        void enableAttribute(int attribute);

        void disableUnusedAttributes();

        void dispose();

        void releaseStatesOfGeometry(BufferGeometry* geometry);

        void releaseStatesOfProgram(GLProgram& program);

        void reset();

        ~GLBindingStates();

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::gl

#endif//THREEPP_GLBINDINGSTATES_HPP
