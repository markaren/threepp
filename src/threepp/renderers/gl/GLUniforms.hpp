// https://github.com/mrdoob/three.js/blob/r129/src/renderers/webgl/WebGLUniforms.js

#ifndef THREEPP_GLUNIFORMS_HPP
#define THREEPP_GLUNIFORMS_HPP

#include "threepp/core/Uniform.hpp"

#include <array>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace threepp::gl {

    struct GLTextures;

    // True if any of the given values differs from the corresponding cache slot.
    // Pure comparison, independent of any GL context, so it's directly unit-testable.
    inline bool uniformCacheDiffers(const std::vector<float>& cache, std::initializer_list<float> values) {

        std::size_t i = 0;
        for (const float v : values) {
            if (cache[i] != v) return true;
            ++i;
        }
        return false;
    }

    // Where a GL uniform name leads: the containers above the leaf (a struct
    // name, or an index into an array of structs), the leaf, and whether the
    // leaf is a bottom-level array, which GL reports as "name[0]". The name
    // walk is the one part of program reflection that needs no GL, so it is
    // split out for the test.
    struct UniformPath {

        std::vector<std::string> containers;
        std::string leaf;
        bool leafIsArray = false;
    };

    UniformPath parseUniformPath(const std::string& name);

    struct UniformObject {

        std::string id;

        explicit UniformObject(std::string id): id(std::move(id)) {}

        virtual void setValue(const UniformValue& value, GLTextures* textures = nullptr) = 0;

        // A mat4 or mat3 from its elements, with no UniformValue built on the
        // way. False when the uniform is not of that type.
        virtual bool setMatrix(const std::array<float, 16>&) { return false; }
        virtual bool setMatrix(const std::array<float, 9>&) { return false; }

        virtual ~UniformObject() = default;
    };

    // Uniforms are asked for by literals while drawing: a transparent hash, so
    // that a name too long for a string's own buffer allocates nothing.
    struct UniformNameHash {

        using is_transparent = void;

        std::size_t operator()(std::string_view name) const noexcept { return std::hash<std::string_view>{}(name); }
    };

    struct Container {

        std::vector<std::unique_ptr<UniformObject>> seq;
        std::unordered_map<std::string, UniformObject*, UniformNameHash, std::equal_to<>> map;

        virtual ~Container() = default;
    };

    struct GLUniforms: Container {

        explicit GLUniforms(unsigned int program);

        void setValue(std::string_view name, const UniformValue& value, GLTextures* textures = nullptr);

        // The three matrices of a draw. Their uniforms are found when the
        // program is read, so setting them looks up no name.
        void setObjectMatrices(const Matrix4& modelView, const Matrix3& normal, const Matrix4& model);

        static void upload(std::vector<UniformObject*>& seq, UniformMap& values, GLTextures* textures);

        static std::vector<UniformObject*> seqWithValue(const std::vector<std::unique_ptr<UniformObject>>& seq, UniformMap& values);

    private:
        UniformObject* modelViewMatrix_ = nullptr;
        UniformObject* normalMatrix_ = nullptr;
        UniformObject* modelMatrix_ = nullptr;
    };

}// namespace threepp::gl

#endif//THREEPP_GLUNIFORMS_HPP
