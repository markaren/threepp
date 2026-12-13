// https://github.com/mrdoob/three.js/blob/r129/src/renderers/webgl/WebGLAttributes.js

#ifndef THREEPP_GLATTRIBUTES_HPP
#define THREEPP_GLATTRIBUTES_HPP

#include "threepp/core/BufferAttribute.hpp"

#include "threepp/renderers/gl/Buffer.hpp"

#include <cstdint>
#include <unordered_map>

namespace threepp::gl {

    class GLAttributes {

    public:
        Buffer createBuffer(BufferAttribute* attribute, unsigned int bufferType);

        void updateBuffer(unsigned int buffer, BufferAttribute* attribute, unsigned int bufferType, int bytesPerElement);

        Buffer get(BufferAttribute* attribute) const;

        // Whether the attribute has a buffer; get() throws where it has none.
        [[nodiscard]] bool has(BufferAttribute& attribute) const;

        void remove(BufferAttribute* attribute);

        // By the id of an attribute that may be gone already (see keyOf).
        void remove(std::uint64_t key);

        void update(BufferAttribute* attribute, unsigned int bufferType);

        // What an attribute's buffer is filed under: its id, or for an
        // interleaved one the id of the buffer it shares.
        [[nodiscard]] static std::uint64_t keyOf(BufferAttribute& attribute);

    private:
        std::unordered_map<std::uint64_t, Buffer> buffers_;
    };

}// namespace threepp::gl

#endif//THREEPP_GLATTRIBUTES_HPP
