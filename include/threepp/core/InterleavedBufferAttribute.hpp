// https://github.com/mrdoob/three.js/blob/r129/src/core/InterleavedBufferAttribute.js

#ifndef THREEPP_INTERLEAVEDBUFFERATTRIBUTE_HPP
#define THREEPP_INTERLEAVEDBUFFERATTRIBUTE_HPP

#include <memory>
#include <vector>

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/InterleavedBuffer.hpp"

namespace threepp {

    // An attribute whose items live in an InterleavedBuffer it shares with
    // other attributes: item i starts `offset` values into row i of the
    // buffer. It is read and written through the same accessors and items()
    // as any attribute, which stride through the shared buffer; array() and
    // data() give the whole buffer. A clone or copy is a plain attribute that
    // owns its items, packed.
    class InterleavedBufferAttribute: public FloatBufferAttribute {

    public:
        // Fixed at construction: the attribute reads through them.
        const unsigned int offset;
        const std::shared_ptr<InterleavedBuffer> data;

        InterleavedBufferAttribute(std::shared_ptr<InterleavedBuffer> data, int itemSize, unsigned int offset, bool normalized)
            : TypedBufferAttribute<float>(*data, itemSize, static_cast<size_t>(data->stride()), offset, normalized),
              offset(offset), data(std::move(data)) {}
    };

}// namespace threepp

#endif//THREEPP_INTERLEAVEDBUFFERATTRIBUTE_HPP
