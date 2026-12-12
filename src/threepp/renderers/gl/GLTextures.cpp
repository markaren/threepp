
#include "threepp/renderers/gl/GLTextures.hpp"

#include "threepp/renderers/gl/GLCapabilities.hpp"
#include "threepp/renderers/gl/GLUtils.hpp"

#include "threepp/textures/CubeDepthTexture.hpp"
#include "threepp/textures/CubeTexture.hpp"
#include "threepp/textures/DataTexture3D.hpp"

#ifdef __EMSCRIPTEN__
#include <GLES3/gl32.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <optional>
#include "threepp/renderers/gl/GLLog.hpp"

using namespace threepp;

namespace {

    GLint compareFunctionToGL(DepthFunc func) {
        switch (func) {
            case DepthFunc::Never: return GL_NEVER;
            case DepthFunc::Always: return GL_ALWAYS;
            case DepthFunc::Less: return GL_LESS;
            case DepthFunc::LessEqual: return GL_LEQUAL;
            case DepthFunc::Equal: return GL_EQUAL;
            case DepthFunc::GreaterEqual: return GL_GEQUAL;
            case DepthFunc::Greater: return GL_GREATER;
            case DepthFunc::NotEqual: return GL_NOTEQUAL;
        }
        return GL_LEQUAL;
    }

    std::unordered_map<TextureWrapping, int> wrappingToGL{
            {TextureWrapping::Repeat, GL_REPEAT},
            {TextureWrapping::ClampToEdge, GL_CLAMP_TO_EDGE},
            {TextureWrapping::MirroredRepeat, GL_MIRRORED_REPEAT}};

    std::unordered_map<Filter, int> filterToGL{
            {Filter::Nearest, GL_NEAREST},
            {Filter::NearestMipmapNearest, GL_NEAREST_MIPMAP_NEAREST},
            {Filter::NearestMipmapLinear, GL_NEAREST_MIPMAP_LINEAR},

            {Filter::Linear, GL_LINEAR},
            {Filter::LinearMipmapNearest, GL_LINEAR_MIPMAP_NEAREST},
            {Filter::LinearMipmapLinear, GL_LINEAR_MIPMAP_LINEAR}};

    bool textureNeedsGenerateMipmaps(const Texture& texture) {

        return texture.generateMipmaps &&
               texture.minFilter != Filter::Nearest && texture.minFilter != Filter::Linear;
    }

    GLint getInternalFormat(GLuint glFormat, GLuint glType) {

        GLint internalFormat = glFormat;

        if (glFormat == GL_RED) {

            if (glType == GL_FLOAT) internalFormat = GL_R32F;
            if (glType == GL_HALF_FLOAT) internalFormat = GL_R16F;
            if (glType == GL_UNSIGNED_BYTE) internalFormat = GL_R8;
        }

        if (glFormat == GL_RG) {

            if (glType == GL_FLOAT) internalFormat = GL_RG32F;
            if (glType == GL_HALF_FLOAT) internalFormat = GL_RG16F;
            if (glType == GL_UNSIGNED_BYTE) internalFormat = GL_RG8;
        }

        if (glFormat == GL_RGB) {

            if (glType == GL_FLOAT) internalFormat = GL_RGB32F;
            if (glType == GL_HALF_FLOAT) internalFormat = GL_RGB16F;
            if (glType == GL_UNSIGNED_BYTE) internalFormat = GL_RGB8;
        }

        if (glFormat == GL_RGBA) {

            if (glType == GL_FLOAT) internalFormat = GL_RGBA32F;
            if (glType == GL_HALF_FLOAT) internalFormat = GL_RGBA16F;
            if (glType == GL_UNSIGNED_BYTE) internalFormat = GL_RGBA8;
        }

        return internalFormat;
    }

    // The row alignment GL should assume for a CPU buffer. A buffer of exactly
    // width x height x channels x bytes is tightly packed, whatever alignment the
    // texture asks for (4 by default): GL would step every row by the padded
    // stride, skewing the rows and reading past the end of the vector. A buffer
    // of any other size keeps the texture's alignment.
    GLint unpackAlignmentFor(const Image& image, Format format, GLuint glType, GLint alignment) {

        size_t bytesPerChannel = 0;
        switch (glType) {
            case GL_UNSIGNED_BYTE: bytesPerChannel = 1; break;
            case GL_HALF_FLOAT: bytesPerChannel = 2; break;
            case GL_FLOAT: bytesPerChannel = 4; break;
            default: return alignment;
        }

        const size_t rowBytes = static_cast<size_t>(image.width()) * gl::numChannels(format) * bytesPerChannel;
        const size_t slices = image.depth() > 0 ? image.depth() : 1;
        const bool tightlyPacked = rowBytes * image.height() * slices == image.byteSize();

        return (tightlyPacked && alignment > 1 && rowBytes % static_cast<size_t>(alignment) != 0) ? 1 : alignment;
    }

    // Sized internal format for a depth (or depth-stencil) attachment, given
    // whether it carries a stencil and the depth texture's type (none for a
    // plain depth buffer).
    //
    // A depth texture and the renderbuffers standing in for it (a multisampled
    // target draws into those and resolves into the texture) are all allocated
    // from here, and that is the point: resolving is a glBlitFramebuffer, and a
    // depth blit is only legal when the read and draw attachments carry the
    // *same* format. It is also why the stencil case names GL_DEPTH24_STENCIL8
    // rather than the unsized GL_DEPTH_STENCIL — unsized leaves the pick to the
    // driver, and there is no guarantee it picks the same thing for a
    // renderbuffer as for a multisampled one.
    //
    // Depth is 24-bit unless a float depth texture asks for 32, as in three.js:
    // 16 bits cannot tell surfaces a few centimetres apart a few tens of metres
    // away. The one exception is the web, where WebGL 2 pairs
    // DEPTH_COMPONENT24 only with UNSIGNED_INT data, so a depth texture of any
    // other type stays 16-bit there.
    GLint depthInternalFormat(bool stencil, std::optional<Type> textureType) {

        if (textureType == Type::Float) return GL_DEPTH_COMPONENT32F;
        if (stencil || textureType == Type::UnsignedInt248) return GL_DEPTH24_STENCIL8;
#ifdef __EMSCRIPTEN__
        if (textureType && *textureType != Type::UnsignedInt) return GL_DEPTH_COMPONENT16;
#endif
        return GL_DEPTH_COMPONENT24;
    }

    // The format of a target's depth renderbuffer: its depth texture's when it
    // has one, so that the resolve blit into that texture is legal.
    GLint depthRenderbufferFormat(const GLRenderTarget* renderTarget) {

        if (const auto& depthTexture = renderTarget->depthTexture) {

            return depthInternalFormat(depthTexture->format == Format::DepthStencil, depthTexture->type);
        }

        return depthInternalFormat(renderTarget->stencilBuffer, std::nullopt);
    }

}// namespace

gl::GLTextures::GLTextures(gl::GLState& state, gl::GLProperties& properties, gl::GLInfo& info)
    : maxTextures(GLCapabilities::instance().maxTextures),
      maxCubemapSize(GLCapabilities::instance().maxCubemapSize),
      maxTextureSize(GLCapabilities::instance().maxTextureSize),
      maxSamples(GLCapabilities::instance().maxSamples),
      info(&info),
      state(&state),
      properties(&properties),
      onTextureDispose_(this),
      onRenderTargetDispose_(this) {}

Texture& gl::GLTextures::emptyTexture2D() {

    if (!emptyTexture2D_) {
        emptyTexture2D_ = Texture::create(Image(std::vector<unsigned char>(4, 0), 1, 1));
        emptyTexture2D_->name = "emptyTexture";
    }
    return *emptyTexture2D_;
}

Texture& gl::GLTextures::emptyTexture2DArray() {

    if (!emptyTexture2DArray_) {
        emptyTexture2DArray_ = Texture::create();
        emptyTexture2DArray_->name = "emptyArrayTexture";
    }
    // no image to upload it from again after a dispose, so ask each time
    if (!properties->textureProperties.get(emptyTexture2DArray_.get())->glInit) {
        const float black[4]{};
        uploadDataArray(*emptyTexture2DArray_, 1, 1, 1, black);
    }
    return *emptyTexture2DArray_;
}

Texture& gl::GLTextures::emptyTexture3D() {

    if (!emptyTexture3D_) {
        emptyTexture3D_ = DataTexture3D::create(std::vector<unsigned char>(4, 0), 1, 1, 1);
        emptyTexture3D_->name = "emptyTexture3d";
    }
    return *emptyTexture3D_;
}

Texture& gl::GLTextures::emptyTextureCube() {

    if (!emptyTextureCube_) {
        emptyTextureCube_ = CubeTexture::create(std::vector<Image>(6, Image(std::vector<unsigned char>(4, 0), 1, 1)));
        emptyTextureCube_->name = "emptyCubeTexture";
    }
    return *emptyTextureCube_;
}

void gl::GLTextures::generateMipmap(GLuint target, Texture& texture, GLuint width, GLuint height) {

    glGenerateMipmap(target);

    auto textureProperties = properties->textureProperties.get(&texture);

    textureProperties->maxMipLevel = static_cast<int>(std::log2(std::max(width, height)));
}

void gl::GLTextures::setTextureParameters(GLuint textureType, Texture& texture) {

    glTexParameteri(textureType, GL_TEXTURE_WRAP_S, wrappingToGL.at(texture.wrapS));
    glTexParameteri(textureType, GL_TEXTURE_WRAP_T, wrappingToGL.at(texture.wrapT));

    if (textureType == GL_TEXTURE_3D || textureType == GL_TEXTURE_2D_ARRAY) {

        glTexParameteri(textureType, GL_TEXTURE_WRAP_R, wrappingToGL.at(dynamic_cast<DataTexture3D*>(&texture)->wrapR));
    }

    glTexParameteri(textureType, GL_TEXTURE_MAG_FILTER, filterToGL[texture.magFilter]);

    // A mipmap min filter on a texture that will never get a mip chain
    // (generateMipmaps off, no baked mipmaps) makes the texture INCOMPLETE in
    // GL — every sample returns black. Fall back to the non-mip equivalent.
    Filter minFilter = texture.minFilter;
    if (minFilter != Filter::Nearest && minFilter != Filter::Linear &&
        !texture.generateMipmaps && texture.mipmaps().empty()) {
        minFilter = (minFilter == Filter::NearestMipmapNearest ||
                     minFilter == Filter::NearestMipmapLinear)
                            ? Filter::Nearest
                            : Filter::Linear;
    }
    glTexParameteri(textureType, GL_TEXTURE_MIN_FILTER, filterToGL[minFilter]);

    // Depth textures sampled through a shadow sampler compare in hardware; a
    // Linear filter then returns the 2x2 PCF of the comparison. Written for
    // every depth texture so one that drops its compare function reverts to
    // raw depth. As three.js r186 WebGLTextures.setTextureParameters.
    if (auto* depthTexture = dynamic_cast<DepthTexture*>(&texture)) {
        if (depthTexture->compareFunction) {
            glTexParameteri(textureType, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
            glTexParameteri(textureType, GL_TEXTURE_COMPARE_FUNC, compareFunctionToGL(*depthTexture->compareFunction));
        } else {
            glTexParameteri(textureType, GL_TEXTURE_COMPARE_MODE, GL_NONE);
        }
    }

    if (texture.anisotropy > 1 || properties->textureProperties.get(&texture)->currentAnisotropy) {

        glTexParameterf(textureType, GL_TEXTURE_MAX_ANISOTROPY_EXT, std::min(texture.anisotropy, GLCapabilities::instance().maxAnisotropy));
        properties->textureProperties.get(&texture)->currentAnisotropy = texture.anisotropy;
    }
}

void gl::GLTextures::uploadTexture(TextureProperties* textureProperties, Texture& texture, GLuint slot) {

    if (texture.images().empty()) {

        watchTexture(texture);
        return;
    }

    GLint textureType = GL_TEXTURE_2D;

    auto dataTexture3D = dynamic_cast<DataTexture3D*>(&texture);
    if (dataTexture3D) {
        textureType = GL_TEXTURE_3D;
    }

    initTexture(textureProperties, texture);

    state->activeTexture(GL_TEXTURE0 + slot);
    state->bindTexture(textureType, textureProperties->glTexture);

    glPixelStorei(GL_UNPACK_ALIGNMENT, texture.unpackAlignment);

    auto& image = texture.image();

    GLuint glFormat = toGLFormat(texture.format);

    GLuint glType = toGLType(texture.type);
    auto glInternalFormat = getInternalFormat(glFormat, glType);

    setTextureParameters(textureType, texture);

    auto& mipmaps = texture.mipmaps();

    // What GL_UNPACK_ALIGNMENT holds for the buffer being uploaded: the texture's, unless that buffer is packed tighter.
    GLint unpackAlignment = texture.unpackAlignment;
    const auto alignFor = [&](const Image& buffer) {
        const auto wanted = unpackAlignmentFor(buffer, texture.format, glType, texture.unpackAlignment);
        if (wanted != unpackAlignment) {
            glPixelStorei(GL_UNPACK_ALIGNMENT, wanted);
            unpackAlignment = wanted;
        }
    };

    if (dynamic_cast<DepthTexture*>(&texture)) {

        // the same format as the renderbuffers a multisampled target resolves from
        glInternalFormat = depthInternalFormat(texture.format == Format::DepthStencil, texture.type);

        //

        state->texImage2D(GL_TEXTURE_2D, 0, glInternalFormat, image.width(), image.height(), glFormat, glType, nullptr);

    } else if (dataTexture3D) {

        alignFor(image);
        const void* texels = image.isHalfFloat() ? static_cast<const void*>(image.data<std::uint16_t>().data())
                             : image.isFloat()   ? static_cast<const void*>(image.data<float>().data())
                                                 : static_cast<const void*>(image.data().data());
        state->texImage3D(GL_TEXTURE_3D, 0, glInternalFormat,
                          static_cast<int>(image.width()),
                          static_cast<int>(image.height()),
                          static_cast<int>(image.depth()),
                          glFormat, glType, texels);
        textureProperties->maxMipLevel = 0;

    } else {

        // regular Texture (image, video, canvas)

        // use manually created mipmaps if available
        // if there are no manual mipmaps
        // set 0 level mipmap and then use GL to generate other mipmap levels

        if (image.compressedFormat.has_value()) {

            // GPU-native compressed texture (e.g. DDS/BCn).
            // Level 0 is the base image; additional mip levels are in mipmaps().
            const GLuint compFmt = static_cast<GLuint>(*image.compressedFormat);
            auto uploadCompressed = [&](int level, Image& img) {
                const auto& buf = img.data();
                state->texCompressedImage2D(GL_TEXTURE_2D, level, compFmt,
                        static_cast<int>(img.width()), static_cast<int>(img.height()),
                        static_cast<int>(buf.size()), buf.data());
            };
            uploadCompressed(0, image);
            for (unsigned i = 0; i < mipmaps.size(); ++i) {
                uploadCompressed(static_cast<int>(i + 1), mipmaps[i]);
            }
            texture.generateMipmaps = false;
            textureProperties->maxMipLevel = static_cast<int>(mipmaps.size());

        } else if (!mipmaps.empty()) {

            for (unsigned i = 0; i < mipmaps.size(); ++i) {

                auto& mipmap = mipmaps[i];
                alignFor(mipmap);
                state->texImage2D(GL_TEXTURE_2D, i, glInternalFormat,
                                  static_cast<int>(mipmap.width()), static_cast<int>(mipmap.height()),
                                  glFormat, glType, mipmap.data().data());
            }

            texture.generateMipmaps = false;
            textureProperties->maxMipLevel = static_cast<int>(mipmaps.size()) - 1;

        } else {

            alignFor(image);
            if (glType == GL_UNSIGNED_BYTE) {
                state->texImage2D(GL_TEXTURE_2D, 0, glInternalFormat,
                                  static_cast<int>(image.width()), static_cast<int>(image.height()),
                                  glFormat, glType, texture.image().data().data());
            } else if (glType == GL_FLOAT) {
                state->texImage2D(GL_TEXTURE_2D, 0, glInternalFormat,
                                  static_cast<int>(image.width()), static_cast<int>(image.height()),
                                  glFormat, glType, texture.image().data<float>().data());
            } else if (glType == GL_HALF_FLOAT) {
                // Type::HalfFloat with CPU data: the buffer is raw half bits
                // (see threepp/extras/DataUtils.hpp), and getInternalFormat has
                // already picked the matching R/RG/RGB/RGBA 16F.
                state->texImage2D(GL_TEXTURE_2D, 0, glInternalFormat,
                                  static_cast<int>(image.width()), static_cast<int>(image.height()),
                                  glFormat, glType, texture.image().data<std::uint16_t>().data());
            } else {

                THREEPP_LOG(gl::kLogTexture, Warn) << "Texture '" << texture.name << "' has GL data type 0x" << std::hex << glType
                                                << ", which cannot be uploaded from CPU data; the texture stays empty";
            }
            textureProperties->maxMipLevel = 0;
        }
    }

    if (unpackAlignment != texture.unpackAlignment) {

        glPixelStorei(GL_UNPACK_ALIGNMENT, texture.unpackAlignment);
    }

    if (textureNeedsGenerateMipmaps(texture)) {

        generateMipmap(textureType, texture, image.width(), image.height());
    }

    textureProperties->version = texture.version();
}

void gl::GLTextures::uploadDataArray(Texture& texture, int width, int height, int layers, const float* rgba) {

    auto textureProperties = properties->textureProperties.get(&texture);

    initTexture(textureProperties, texture);

    // the scratch unit: the units materials sample keep their bindings
    state->activeTexture();
    state->bindTexture(GL_TEXTURE_2D_ARRAY, textureProperties->glTexture);

    // Float texels without a mip chain: with any other filter the texture
    // would be incomplete, and read as zero.
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    state->texImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA32F, width, height, layers, GL_RGBA, GL_FLOAT, rgba);

    textureProperties->maxMipLevel = 0;
    textureProperties->version = texture.version();
}

void gl::GLTextures::initTexture(TextureProperties* textureProperties, Texture& texture) {

    if (!textureProperties->glInit) {

        textureProperties->glInit = true;

        watchTexture(texture);

        GLuint glTexture;
        glGenTextures(1, &glTexture);
        textureProperties->glTexture = glTexture;

        info->memory.textures++;
    }
}

// A texture's properties entry has to go when the texture does, also when the
// texture never got as far as an upload (it has no image): GLProperties::dispose()
// calls dispose() on every key it still holds.
void gl::GLTextures::watchTexture(Texture& texture) {

    if (!texture.hasEventListener("dispose", onTextureDispose_)) {

        texture.addEventListener("dispose", onTextureDispose_);
    }
}

void gl::GLTextures::deallocateTexture(Texture* texture) {

    if (!properties) return;

    auto textureProperties = properties->textureProperties.get(texture);

    if (textureProperties->glInit) {

        const auto glTexture = textureProperties->glTexture.value();

        glDeleteTextures(1, &textureProperties->glTexture.value());

        // The name is free for reuse the moment it is deleted — drop it from the
        // bind cache or the next texture to be handed the same name is skipped.
        state->purgeTexture(static_cast<int>(glTexture));

        --info->memory.textures;
    }

    properties->textureProperties.remove(texture);
}

void gl::GLTextures::deallocateRenderTarget(GLRenderTarget* renderTarget) {

    if (!renderTarget) return;

    const auto& texture = renderTarget->texture;

    auto renderTargetProperties = properties->renderTargetProperties.get(renderTarget);
    const auto& textureProperties = properties->textureProperties.get(texture.get());

    if (textureProperties->glTexture) {

        const auto glTexture = textureProperties->glTexture.value();

        glDeleteTextures(1, &textureProperties->glTexture.value());

        state->purgeTexture(static_cast<int>(glTexture));

        info->memory.textures--;
    }

    if (renderTarget->depthTexture) {

        renderTarget->depthTexture->dispose();
    }

    // As for the texture above: a deleted framebuffer's name leaves the bind cache.
    if (renderTargetProperties->glCubeFramebuffers) {
        glDeleteFramebuffers(6, renderTargetProperties->glCubeFramebuffers->data());
        for (const auto framebuffer : *renderTargetProperties->glCubeFramebuffers) state->purgeFramebuffer(framebuffer);
    } else if (renderTargetProperties->glFramebuffer) {
        glDeleteFramebuffers(1, &renderTargetProperties->glFramebuffer.value());
        state->purgeFramebuffer(*renderTargetProperties->glFramebuffer);
    }
    if (renderTargetProperties->glDepthbuffer) glDeleteRenderbuffers(1, &renderTargetProperties->glDepthbuffer.value());

    if (renderTargetProperties->glMultisampledFramebuffer) {
        glDeleteFramebuffers(1, &renderTargetProperties->glMultisampledFramebuffer.value());
        state->purgeFramebuffer(*renderTargetProperties->glMultisampledFramebuffer);
    }
    if (renderTargetProperties->glColorRenderbuffer) glDeleteRenderbuffers(1, &renderTargetProperties->glColorRenderbuffer.value());
    if (renderTargetProperties->glDepthRenderbuffer) glDeleteRenderbuffers(1, &renderTargetProperties->glDepthRenderbuffer.value());

    properties->textureProperties.remove(texture.get());
    properties->renderTargetProperties.remove(renderTarget);
}

void gl::GLTextures::resetTextureUnits() {

    textureUnits = 0;
}

int gl::GLTextures::allocateTextureUnit() {

    int textureUnit = textureUnits;

    if (textureUnit >= maxTextures) {

        THREEPP_LOG_ONCE(gl::kLogTexture, Warn) << "A material needs " << (textureUnit + 1) << " texture units, but the GPU has "
                                       << maxTextures << "; the textures past that do not bind";
    }

    textureUnits += 1;

    return textureUnit;
}

void gl::GLTextures::setTexture2D(Texture& texture, GLuint slot) {

    const auto textureProperties = properties->textureProperties.get(&texture);

    // Upload on first use (glInit==false) or when the CPU-side texture has
    // been marked dirty via needsUpdate(). A freshly-created Texture has
    // version()==0 — without the glInit branch we'd fall through to
    // bindTexture() on an uninitialized glTexture handle.
    const bool needsUpload = !textureProperties->glInit ||
                             textureProperties->version != texture.version();

    if (needsUpload) {

        const auto& image = texture.images();

        if (image.empty()) {

            watchTexture(texture);
            THREEPP_LOG_ONCE(gl::kLogTexture, Warn) << "Texture '" << texture.name << "' needs an update but has no image; it is not uploaded";

        } else {

            uploadTexture(textureProperties, texture, slot);
            return;
        }
    }

    state->activeTexture(GL_TEXTURE0 + slot);
    state->bindTexture(GL_TEXTURE_2D, textureProperties->glTexture);
}

void gl::GLTextures::setTexture2DArray(Texture& texture, GLuint slot) {

    auto textureProperties = properties->textureProperties.get(&texture);

    if (!textureProperties->glInit || textureProperties->version != texture.version()) {

        uploadTexture(textureProperties, texture, slot);
        return;
    }

    state->activeTexture(GL_TEXTURE0 + slot);
    state->bindTexture(GL_TEXTURE_2D_ARRAY, textureProperties->glTexture);
}

void gl::GLTextures::setTexture3D(Texture& texture, GLuint slot) {

    auto textureProperties = properties->textureProperties.get(&texture);

    if (!textureProperties->glInit || textureProperties->version != texture.version()) {

        uploadTexture(textureProperties, texture, slot);
        return;
    }

    state->activeTexture(GL_TEXTURE0 + slot);
    state->bindTexture(GL_TEXTURE_3D, textureProperties->glTexture);
}

void gl::GLTextures::setTextureCube(Texture& texture, GLuint slot) {

    auto textureProperties = properties->textureProperties.get(&texture);

    if (!textureProperties->glInit || textureProperties->version != texture.version()) {

        uploadCubeTexture(textureProperties, texture, slot);
        return;
    }

    state->activeTexture(GL_TEXTURE0 + slot);
    state->bindTexture(GL_TEXTURE_CUBE_MAP, textureProperties->glTexture);
}

void gl::GLTextures::uploadCubeTexture(TextureProperties* textureProperties, Texture& texture, GLuint slot) {

    initTexture(textureProperties, texture);

    state->activeTexture(GL_TEXTURE0 + slot);
    state->bindTexture(GL_TEXTURE_CUBE_MAP, textureProperties->glTexture);

    glPixelStorei(GL_UNPACK_ALIGNMENT, texture.unpackAlignment);

    GLuint glFormat = toGLFormat(texture.format);
    GLuint glType = toGLType(texture.type);
    auto glInternalFormat = getInternalFormat(glFormat, glType);
    setTextureParameters(GL_TEXTURE_CUBE_MAP, texture);

    auto& images = texture.images();
    auto& mipmaps = texture.mipmaps();
    for (int i = 0; i < 6; i++) {
        auto& image = images[i];
        state->texImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, glInternalFormat, image.width(), image.height(), glFormat, glType, image.data().data());

        for (unsigned j = 0; j < mipmaps.size(); j++) {
            const auto& mipmap = mipmaps[j];
            state->texImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, j + 1, glInternalFormat, mipmap.width(), mipmap.height(), glFormat, glType, mipmap.data().data());
        }
    }

    textureProperties->maxMipLevel = static_cast<int>(mipmaps.size());

    if (textureNeedsGenerateMipmaps(texture)) {
        generateMipmap(GL_TEXTURE_CUBE_MAP, texture, images.front().width(), images.front().height());
    }

    textureProperties->version = texture.version();
}

void gl::GLTextures::setupFrameBufferTexture(
        unsigned int framebuffer,
        GLRenderTarget* renderTarget,
        Texture& texture, GLuint attachment, GLuint textureTarget) {

    const auto glFormat = toGLFormat(texture.format);
    const auto glType = toGLType(texture.type);
    const auto glInternalFormat = getInternalFormat(/*texture.internalFormat,*/ glFormat, glType);

    if (textureTarget == GL_TEXTURE_3D || textureTarget == GL_TEXTURE_2D_ARRAY) {

        state->texImage3D(textureTarget, 0, glInternalFormat, renderTarget->width, renderTarget->height, renderTarget->depth, glFormat, glType, nullptr);

    } else {

        state->texImage2D(textureTarget, 0, glInternalFormat, renderTarget->width, renderTarget->height, glFormat, glType, nullptr);
    }

    state->bindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, attachment, textureTarget, *properties->textureProperties.get(&texture)->glTexture, 0);
    state->bindFramebuffer(GL_FRAMEBUFFER, 0);
}

void gl::GLTextures::setupRenderBufferStorage(unsigned int renderbuffer, GLRenderTarget* renderTarget, bool isMultisample) {

    glBindRenderbuffer(GL_RENDERBUFFER, renderbuffer);

    const int samples = isMultisample ? getRenderTargetSamples(renderTarget) : 0;

    if (renderTarget->depthBuffer) {

        const GLint glInternalFormat = depthRenderbufferFormat(renderTarget);

        if (samples > 0) {
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, glInternalFormat, renderTarget->width, renderTarget->height);
        } else {
            glRenderbufferStorage(GL_RENDERBUFFER, glInternalFormat, renderTarget->width, renderTarget->height);
        }

        const GLenum attachment = renderTarget->stencilBuffer ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, attachment, GL_RENDERBUFFER, renderbuffer);

    } else {

        // Use the first texture for MRT so far
        const auto texture = renderTarget->texture;

        const auto glFormat = toGLFormat(texture->format);
        const auto glType = toGLType(texture->type);
        const auto glInternalFormat = getInternalFormat(glFormat, glType);

        if (samples > 0) {
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, glInternalFormat, renderTarget->width, renderTarget->height);
        } else {
            glRenderbufferStorage(GL_RENDERBUFFER, glInternalFormat, renderTarget->width, renderTarget->height);
        }
    }

    glBindRenderbuffer(GL_RENDERBUFFER, 0);
}

void gl::GLTextures::setupDepthTexture(unsigned int framebuffer, GLRenderTarget* renderTarget) {

    state->bindFramebuffer(GL_FRAMEBUFFER, framebuffer);

    // upload an empty depth texture with framebuffer size
    if (!properties->textureProperties.get(renderTarget->depthTexture.get())->glTexture ||
        renderTarget->depthTexture->image().width() != renderTarget->width ||
        renderTarget->depthTexture->image().height() != renderTarget->height) {

        renderTarget->depthTexture->image() = Image(std::vector<unsigned char>{}, renderTarget->width, renderTarget->height);
        renderTarget->depthTexture->needsUpdate();
    }

    setTexture2D(*renderTarget->depthTexture, 0);

    const auto glDepthTexture = properties->textureProperties.get(renderTarget->depthTexture.get())->glTexture;

    if (renderTarget->depthTexture->format == Format::Depth) {

        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, *glDepthTexture, 0);
        GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            THREEPP_LOG(gl::kLogTexture, Error) << "The render target's depth texture framebuffer is incomplete (status 0x" << std::hex << status
                                         << "); drawing into it fails";
        }
    } else if (renderTarget->depthTexture->format == Format::DepthStencil) {

        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, *glDepthTexture, 0);
        GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            THREEPP_LOG(gl::kLogTexture, Error) << "The render target's depth-stencil texture framebuffer is incomplete (status 0x" << std::hex << status
                                         << "); drawing into it fails";
        }
    } else {

        throw std::runtime_error("Unknown depthTexture format");
    }
}

void gl::GLTextures::setupDepthRenderbuffer(GLRenderTarget* renderTarget) {

    const auto renderTargetProperties = properties->renderTargetProperties.get(renderTarget);

    if (renderTarget->depthTexture) {

        setupDepthTexture(*renderTargetProperties->glFramebuffer, renderTarget);

    } else {

        state->bindFramebuffer(GL_FRAMEBUFFER, renderTargetProperties->glFramebuffer.value());
        GLuint glDepthbuffer;
        glGenRenderbuffers(1, &glDepthbuffer);
        renderTargetProperties->glDepthbuffer = glDepthbuffer;
        setupRenderBufferStorage(*renderTargetProperties->glDepthbuffer, renderTarget);
    }


    state->bindFramebuffer(GL_FRAMEBUFFER, 0);
}

void gl::GLTextures::setupRenderTarget(GLRenderTarget* renderTarget) {

    const auto& texture = renderTarget->texture;

    auto renderTargetProperties = properties->renderTargetProperties.get(renderTarget);
    auto textureProperties = properties->textureProperties.get(texture.get());

    renderTarget->addEventListener("dispose", onRenderTargetDispose_);

    GLuint glTexture;
    glGenTextures(1, &glTexture);
    textureProperties->glTexture = glTexture;
    textureProperties->glInit = true;
    textureProperties->version = texture->version();
    info->memory.textures++;

    // Handles WebGL2 RGBFormat fallback - #18858
    if (texture->format == Format::RGB && (texture->type == Type::Float || texture->type == Type::HalfFloat)) {
        texture->format = Format::RGBA;
        THREEPP_LOG(gl::kLogTexture, Warn) << "A float RGB render target cannot be drawn into; its texture is made RGBA";
    }

    const bool isCube = dynamic_cast<CubeTexture*>(texture.get()) != nullptr;

    if (isCube) {

        // Allocate a single GL_TEXTURE_CUBE_MAP with storage for all 6 faces.
        const GLuint glFormat = toGLFormat(texture->format);
        const GLuint glType = toGLType(texture->type);
        const auto glInternalFormat = getInternalFormat(glFormat, glType);

        state->bindTexture(GL_TEXTURE_CUBE_MAP, glTexture);
        setTextureParameters(GL_TEXTURE_CUBE_MAP, *texture);

        for (int i = 0; i < 6; i++) {
            state->texImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, glInternalFormat,
                              renderTarget->width, renderTarget->height, glFormat, glType, nullptr);
        }

        // Create one FBO per face and attach the corresponding cube face.
        std::array<GLuint, 6> fbos{};
        glGenFramebuffers(6, fbos.data());
        renderTargetProperties->glCubeFramebuffers = {fbos[0], fbos[1], fbos[2], fbos[3], fbos[4], fbos[5]};
        renderTargetProperties->glFramebuffer = fbos[0];// face 0 is the "default"

        for (int i = 0; i < 6; i++) {
            state->bindFramebuffer(GL_FRAMEBUFFER, fbos[i]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                   GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, glTexture, 0);
        }

        if (auto* cubeDepth = dynamic_cast<CubeDepthTexture*>(renderTarget->depthTexture.get())) {

            // A native depth cube map as the depth attachment, one face per FBO:
            // what point-light shadows render into and sample as a
            // samplerCubeShadow. Allocated here in full, so the texture is
            // already current when a sampler binds it (setTextureCube uploads
            // nothing for it).
            auto depthProperties = properties->textureProperties.get(cubeDepth);
            initTexture(depthProperties, *cubeDepth);
            depthProperties->version = cubeDepth->version();
            cubeDepth->image() = Image(std::vector<unsigned char>{}, renderTarget->width, renderTarget->height);

            const GLint depthInternalFormat = cubeDepth->type == Type::Float ? GL_DEPTH_COMPONENT32F : GL_DEPTH_COMPONENT24;
            const GLenum depthType = cubeDepth->type == Type::Float ? GL_FLOAT : GL_UNSIGNED_INT;

            state->bindTexture(GL_TEXTURE_CUBE_MAP, *depthProperties->glTexture);
            setTextureParameters(GL_TEXTURE_CUBE_MAP, *cubeDepth);
            for (int i = 0; i < 6; i++) {
                state->texImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, depthInternalFormat,
                                  renderTarget->width, renderTarget->height, GL_DEPTH_COMPONENT, depthType, nullptr);
            }

            for (int i = 0; i < 6; i++) {
                state->bindFramebuffer(GL_FRAMEBUFFER, fbos[i]);
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                       GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, *depthProperties->glTexture, 0);
                const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
                if (status != GL_FRAMEBUFFER_COMPLETE) {
                    THREEPP_LOG(gl::kLogTexture, Error) << "A cube depth framebuffer is incomplete (status 0x" << std::hex << status
                                                     << "); drawing into that face fails";
                }
            }

        } else if (renderTarget->depthBuffer) {

            // Shared depth renderbuffer across all faces.
            GLuint glDepthbuffer;
            glGenRenderbuffers(1, &glDepthbuffer);
            renderTargetProperties->glDepthbuffer = glDepthbuffer;

            glBindRenderbuffer(GL_RENDERBUFFER, glDepthbuffer);
            glRenderbufferStorage(GL_RENDERBUFFER, depthInternalFormat(false, std::nullopt),
                                  renderTarget->width, renderTarget->height);
            glBindRenderbuffer(GL_RENDERBUFFER, 0);

            for (int i = 0; i < 6; i++) {
                state->bindFramebuffer(GL_FRAMEBUFFER, fbos[i]);
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                         GL_RENDERBUFFER, glDepthbuffer);
            }
        }

        state->bindFramebuffer(GL_FRAMEBUFFER, 0);
        state->bindTexture(GL_TEXTURE_CUBE_MAP, 0);

    } else {

        // Standard 2D render target.

        GLuint glFramebuffer;
        glGenFramebuffers(1, &glFramebuffer);
        renderTargetProperties->glFramebuffer = glFramebuffer;

        auto glTextureType = GL_TEXTURE_2D;

        state->bindTexture(glTextureType, textureProperties->glTexture);
        setTextureParameters(glTextureType, *texture);
        setupFrameBufferTexture(*renderTargetProperties->glFramebuffer, renderTarget, *texture, GL_COLOR_ATTACHMENT0, glTextureType);

        if (textureNeedsGenerateMipmaps(*texture)) {
            generateMipmap(GL_TEXTURE_2D, *texture, renderTarget->width, renderTarget->height);
        }

        state->bindTexture(GL_TEXTURE_2D, 0);

        if (renderTarget->depthBuffer) {
            setupDepthRenderbuffer(renderTarget);
        }

        // Multisampled target: a second framebuffer with multisampled
        // renderbuffers for colour (and depth) is what actually gets drawn
        // into. The texture-backed framebuffer built above stays as the resolve
        // destination — see updateMultisampleRenderTarget.
        if (getRenderTargetSamples(renderTarget) > 0) {

            GLuint glMultisampledFramebuffer;
            glGenFramebuffers(1, &glMultisampledFramebuffer);
            renderTargetProperties->glMultisampledFramebuffer = glMultisampledFramebuffer;

            GLuint glColorRenderbuffer;
            glGenRenderbuffers(1, &glColorRenderbuffer);
            renderTargetProperties->glColorRenderbuffer = glColorRenderbuffer;

            const auto glFormat = toGLFormat(texture->format);
            const auto glType = toGLType(texture->type);
            const auto glInternalFormat = getInternalFormat(glFormat, glType);

            glBindRenderbuffer(GL_RENDERBUFFER, glColorRenderbuffer);
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, getRenderTargetSamples(renderTarget),
                                             glInternalFormat, renderTarget->width, renderTarget->height);

            state->bindFramebuffer(GL_FRAMEBUFFER, glMultisampledFramebuffer);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, glColorRenderbuffer);
            glBindRenderbuffer(GL_RENDERBUFFER, 0);

            if (renderTarget->depthBuffer) {

                GLuint glDepthRenderbuffer;
                glGenRenderbuffers(1, &glDepthRenderbuffer);
                renderTargetProperties->glDepthRenderbuffer = glDepthRenderbuffer;
                setupRenderBufferStorage(glDepthRenderbuffer, renderTarget, true);
            }

            const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
            if (status != GL_FRAMEBUFFER_COMPLETE) {
                THREEPP_LOG(gl::kLogTexture, Error) << "The multisampled framebuffer is incomplete (status 0x" << std::hex << status
                                                << "); drawing into the render target fails";
            }

            state->bindFramebuffer(GL_FRAMEBUFFER, 0);
        }
    }
}

int gl::GLTextures::getRenderTargetSamples(const GLRenderTarget* renderTarget) const {

    if (!renderTarget || renderTarget->samples == 0) return 0;

    // A cube target renders six faces through six framebuffers; there is no
    // resolve path for those, so the request is ignored rather than half-honoured.
    if (dynamic_cast<CubeTexture*>(renderTarget->texture.get())) return 0;

    return std::min(maxSamples, static_cast<int>(renderTarget->samples));
}

void gl::GLTextures::updateMultisampleRenderTarget(GLRenderTarget* renderTarget) {

    if (getRenderTargetSamples(renderTarget) == 0) return;

    const auto renderTargetProperties = properties->renderTargetProperties.get(renderTarget);
    if (!renderTargetProperties->glMultisampledFramebuffer) return;

    const auto width = static_cast<int>(renderTarget->width);
    const auto height = static_cast<int>(renderTarget->height);

    GLbitfield mask = GL_COLOR_BUFFER_BIT;
    if (renderTarget->depthBuffer) mask |= GL_DEPTH_BUFFER_BIT;
    if (renderTarget->stencilBuffer) mask |= GL_STENCIL_BUFFER_BIT;

    // Deliberately not going through GLState here. Its cache is keyed by bind
    // target, so a READ/DRAW split recorded in it would linger as two entries
    // that disagree with the single GL_FRAMEBUFFER entry every other call site
    // uses — the next bind could then be skipped as redundant while the driver
    // still has the split in effect. Splitting the binding raw and putting it
    // back together before returning leaves the cache true as written.
    glBindFramebuffer(GL_READ_FRAMEBUFFER, *renderTargetProperties->glMultisampledFramebuffer);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, *renderTargetProperties->glFramebuffer);

    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, mask, GL_NEAREST);

    // The target may still be the current one — restore it as a whole, which is
    // what GLState already believes is bound.
    glBindFramebuffer(GL_FRAMEBUFFER, *renderTargetProperties->glMultisampledFramebuffer);
}

void gl::GLTextures::updateRenderTargetMipmap(GLRenderTarget* renderTarget) {

    const auto texture = renderTarget->texture;

    if (textureNeedsGenerateMipmaps(*texture)) {

        const auto isCube = dynamic_cast<CubeTexture*>(texture.get()) != nullptr;
        const auto target = isCube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
        const auto glTexture = properties->textureProperties.get(texture.get())->glTexture;

        state->bindTexture(target, *glTexture);
        generateMipmap(target, *texture, renderTarget->width, renderTarget->height);
        state->bindTexture(target, 0);
    }
}

std::optional<unsigned int> gl::GLTextures::getGlTexture(Texture& texture) const {

    // Not get(): a texture that was never drawn has no entry, and one made here would have no listener.
    const auto textureProperties = properties->textureProperties.find(&texture);

    return textureProperties ? textureProperties->glTexture : std::nullopt;
}

void gl::GLTextures::TextureEventListener::onEvent(Event& event) {

    const auto texture = std::any_cast<Texture*>(event.target);

    texture->removeEventListener("dispose", *this);

    scope_->deallocateTexture(texture);
}

void gl::GLTextures::RenderTargetEventListener::onEvent(Event& event) {

    const auto renderTarget = std::any_cast<GLRenderTarget*>(event.target);

    renderTarget->removeEventListener("dispose", *this);

    scope_->deallocateRenderTarget(renderTarget);
}
