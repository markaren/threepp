
#include "threepp/renderers/gl/GLAttributes.hpp"
#include "threepp/core/Assert.hpp"
#include "threepp/core/InterleavedBufferAttribute.hpp"
#include "threepp/utils/TypeCast.hpp"

#include <cstddef>
#include <stdexcept>

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GLES3/gl3.h>
#endif

using namespace threepp;
using namespace threepp::gl;

namespace {

    // GLBindingStates already dispatches glVertexAttribIPointer vs
    // glVertexAttribPointer off this enum and forwards the attribute's
    // `normalized` flag, so widening the table here is all that a narrow
    // attribute type needs to render correctly.
    GLint glTypeOf(AttributeType type) {

        switch (type) {
            case AttributeType::Float: return GL_FLOAT;
            case AttributeType::UInt32: return GL_UNSIGNED_INT;
            case AttributeType::UInt16: return GL_UNSIGNED_SHORT;
            case AttributeType::Int16: return GL_SHORT;
            case AttributeType::UInt8: return GL_UNSIGNED_BYTE;
            case AttributeType::Int8: return GL_BYTE;
        }

        throw std::runtime_error("[GLAttributes] unhandled AttributeType");
    }

}// namespace

Buffer GLAttributes::createBuffer(BufferAttribute* attribute, GLenum bufferType) {

    const auto usage = attribute->getUsage();
    const auto type = attribute->type();

    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(bufferType, buffer);

    glBufferData(bufferType,
                 static_cast<GLsizeiptr>(attribute->byteLength()),
                 attribute->data(),
                 as_integer(usage));

    return {buffer,
            glTypeOf(type),
            static_cast<int>(threepp::bytesPerElement(type)),
            attribute->version};// attribute->version + 1 (?)
}

void GLAttributes::updateBuffer(GLuint buffer, BufferAttribute* attribute, GLenum bufferType, int bytesPerElement) {

    auto& updateRange = attribute->updateRange;

    glBindBuffer(bufferType, buffer);

    // updateRange is expressed in scalar elements, not items.
    const auto* base = static_cast<const std::byte*>(attribute->data());

    if (updateRange.count == -1) {

        glBufferSubData(bufferType, 0, static_cast<GLsizeiptr>(attribute->byteLength()), base);

    } else {

        // Point glBufferSubData straight into the attribute's storage. This used
        // to materialise a fresh std::vector holding a copy of the sub-range on
        // every partial update — an allocation plus a memcpy per dirty attribute
        // per frame, for data the driver was about to copy again anyway.
        const auto offsetBytes = static_cast<GLintptr>(updateRange.offset) * bytesPerElement;
        const auto sizeBytes = static_cast<GLsizeiptr>(updateRange.count) * bytesPerElement;

        THREEPP_ASSERT_MSG(static_cast<size_t>(offsetBytes + sizeBytes) <= attribute->byteLength(),
                           "GLAttributes: updateRange extends past the attribute array");

        glBufferSubData(bufferType, offsetBytes, sizeBytes, base + offsetBytes);

        updateRange.count = -1;
    }
}

std::uint64_t GLAttributes::keyOf(BufferAttribute& attribute) {

    if (auto attr = utils::typeCast<InterleavedBufferAttribute>(&attribute)) {
        return attr->data->id;
    }

    return attribute.id;
}

Buffer GLAttributes::get(BufferAttribute* attribute) const {

    return buffers_.at(attribute ? keyOf(*attribute) : 0);
}

bool GLAttributes::has(BufferAttribute& attribute) const {

    return buffers_.contains(keyOf(attribute));
}

void GLAttributes::remove(BufferAttribute* attribute) {

    remove(keyOf(*attribute));
}

void GLAttributes::remove(std::uint64_t key) {

    if (const auto it = buffers_.find(key); it != buffers_.end()) {

        glDeleteBuffers(1, &it->second.buffer);

        buffers_.erase(it);
    }
}

void GLAttributes::update(BufferAttribute* attribute, GLenum bufferType) {

    if (auto attr = utils::typeCast<InterleavedBufferAttribute>(attribute)) {
        attribute = attr->data.get();
    }

    const auto it = buffers_.find(attribute->id);

    if (it == buffers_.end()) {

        buffers_.emplace(attribute->id, createBuffer(attribute, bufferType));

    } else {

        auto& data = it->second;

        if (data.version < attribute->version) {
            updateBuffer(data.buffer, attribute, bufferType, data.bytesPerElement);
            // The buffer now holds this version, however many needsUpdate()
            // calls led to it. Counting up by one instead uploaded the same
            // data again on each following frame until the count caught up.
            data.version = attribute->version;
        }
    }
}
