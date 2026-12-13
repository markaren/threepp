
#include "threepp/renderers/gl/GLUiPass.hpp"

#include "threepp/renderers/gl/GLState.hpp"
#include "threepp/renderers/gl/GLTextures.hpp"
#include "threepp/renderers/shaders/ShaderChunk.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/ui/FontFace.hpp"

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GLES3/gl32.h>
#endif

#include <stdexcept>
#include <string>

using namespace threepp;
using namespace threepp::gl;

namespace {

#ifndef __EMSCRIPTEN__
    constexpr const char* kVersion = "#version 330 core\n";
#else
    constexpr const char* kVersion = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
#endif

    constexpr const char* kVertex = R"(
#define UI_GLYPH(t) 0.0
#define UI_IMAGE(t) vec4(0.0)
@shapes
layout(location = 0) in vec4 inRect;
layout(location = 1) in vec4 inClip;
layout(location = 2) in vec4 inRadii;
layout(location = 3) in vec4 inUv;
layout(location = 4) in vec4 inParams;
layout(location = 5) in uvec4 inColors;
uniform vec2 size;
out vec2 vPixel;
flat out vec4 vRect;
flat out vec4 vClip;
flat out vec4 vRadii;
flat out vec4 vUv;
flat out vec4 vParams;
flat out vec4 vFill;
flat out vec4 vFill2;
flat out vec4 vBorder;
flat out uint vFlags;
void main() {
    vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    vPixel = uiCorner(corner, inRect, inClip, inParams);
    vRect = inRect;
    vClip = inClip;
    vRadii = inRadii;
    vUv = inUv;
    vParams = inParams;
    vFill = uiUnpack(inColors.x);
    vFill2 = uiUnpack(inColors.y);
    vBorder = uiUnpack(inColors.z);
    vFlags = inColors.w;
    vec2 ndc = vPixel / size * 2.0 - 1.0;
    gl_Position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
}
)";

    constexpr const char* kFragment = R"(
uniform sampler2D glyphs;
uniform sampler2D image;
in vec2 vPixel;
flat in vec4 vRect;
flat in vec4 vClip;
flat in vec4 vRadii;
flat in vec4 vUv;
flat in vec4 vParams;
flat in vec4 vFill;
flat in vec4 vFill2;
flat in vec4 vBorder;
flat in uint vFlags;
out vec4 outColor;
vec4 sampleImage(vec2 uv) {
    vec4 s = texture(image, uv);
    if (vFlags != 0u) {
        // The sampler decoded an sRGB texture; back to what is shown.
        vec3 high = 1.055 * pow(max(s.rgb, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
        s.rgb = mix(high, s.rgb * 12.92, vec3(lessThanEqual(s.rgb, vec3(0.0031308))));
    }
    return s;
}
#define UI_GLYPH(t) texelFetch(glyphs, t, 0).r
#define UI_IMAGE(t) sampleImage(t)
@shapes
void main() {
    outColor = uiShade(vPixel, vRect, vClip, vRadii, vUv, vParams, vFill, vFill2, vBorder);
}
)";

    unsigned int compile(unsigned int type, std::string source) {

        const std::string tag = "@shapes";
        source.replace(source.find(tag), tag.size(), shaders::ShaderChunk::instance().get("ui_shapes"));
        source = kVersion + source;

        const auto shader = glCreateShader(type);
        const char* text = source.c_str();
        glShaderSource(shader, 1, &text, nullptr);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[2048]{};
            glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
            glDeleteShader(shader);
            throw std::runtime_error(std::string("GLUiPass: the shader does not compile: ") + log);
        }
        return shader;
    }

}// namespace

void GLUiPass::create() {

    const auto vertex = compile(GL_VERTEX_SHADER, kVertex);
    const auto fragment = compile(GL_FRAGMENT_SHADER, kFragment);
    program_ = glCreateProgram();
    glAttachShader(program_, vertex);
    glAttachShader(program_, fragment);
    glLinkProgram(program_);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    GLint ok = 0;
    glGetProgramiv(program_, GL_LINK_STATUS, &ok);
    if (!ok) throw std::runtime_error("GLUiPass: the program does not link");
    sizeLocation_ = glGetUniformLocation(program_, "size");

    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &buffer_);
}

void GLUiPass::uploadAtlas(const ui::GlyphAtlas& atlas, GLState& state) {

    if (atlas_ == 0) {
        glGenTextures(1, &atlas_);
        state.bindTexture(GL_TEXTURE_2D, static_cast<int>(atlas_));
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    } else {
        state.bindTexture(GL_TEXTURE_2D, static_cast<int>(atlas_));
    }
    if (atlasOf_ == &atlas && atlasVersion_ == atlas.version() && atlasGeneration_ == atlas.generation()) return;

    // The renderer flips or premultiplies some uploads, and leaves it so.
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    const unsigned char none = 0;
    const bool empty = atlas.height() == 0;
    const int width = empty ? 1 : atlas.width(), height = empty ? 1 : atlas.height();
    const void* pixels = empty ? &none : atlas.pixels().data();
    if (atlasOf_ == &atlas && atlasHeight_ == height) {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RED, GL_UNSIGNED_BYTE, pixels);
    } else {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, width, height, 0, GL_RED, GL_UNSIGNED_BYTE, pixels);
    }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    atlasOf_ = &atlas;
    atlasVersion_ = atlas.version();
    atlasGeneration_ = atlas.generation();
    atlasHeight_ = height;
}

void GLUiPass::draw(const ui::DrawList& list, GLState& state, GLTextures& textures) {

    if (list.primitives.empty()) return;
    if (program_ == 0) create();

    // Pictures first: uploading one binds what it needs to.
    for (const auto& command : list.commands) {
        if (command.image) {
            state.activeTexture(GL_TEXTURE0 + 1);
            textures.setTexture2D(*command.image, 1);
        }
    }

    state.activeTexture(GL_TEXTURE0);
    if (list.atlas) uploadAtlas(*list.atlas, state);

    const bool first = state.currentProgram != static_cast<int>(program_);
    state.useProgram(program_);
    if (first) {
        glUniform1i(glGetUniformLocation(program_, "glyphs"), 0);
        glUniform1i(glGetUniformLocation(program_, "image"), 1);
    }
    glUniform2f(sizeLocation_, list.width, list.height);

    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, buffer_);
    const std::size_t bytes = list.primitives.size() * sizeof(ui::Primitive);
    if (bytes > capacity_) capacity_ = bytes + bytes / 2;
    // A new store each time, so that the frame still drawing keeps the old one.
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(capacity_), nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes), list.primitives.data());

    state.depthBuffer.setTest(false);
    state.depthBuffer.setMask(false);
    state.stencilBuffer.setTest(false);
    state.colorBuffer.setMask(true);
    state.setCullFace(CullFace::None);
    state.setPolygonOffset(false);
    state.setBlending(Blending::Normal, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, true);

    for (const auto& command : list.commands) {
        if (command.image) {
            state.activeTexture(GL_TEXTURE0 + 1);
            textures.setTexture2D(*command.image, 1);
        }
        // GL 3.3 has no first instance, so the attributes start there instead.
        const auto at = [&](std::size_t offset) { return reinterpret_cast<const void*>(command.first * sizeof(ui::Primitive) + offset); };
        for (unsigned int i = 0; i < 6; ++i) {
            glEnableVertexAttribArray(i);
            if (i < 5) glVertexAttribPointer(i, 4, GL_FLOAT, GL_FALSE, sizeof(ui::Primitive), at(i * 16));
            else glVertexAttribIPointer(i, 4, GL_UNSIGNED_INT, sizeof(ui::Primitive), at(i * 16));
            glVertexAttribDivisor(i, 1);
        }
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, static_cast<GLsizei>(command.count));
    }
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void GLUiPass::dispose(GLState& state) {

    if (program_ == 0) return;
    glDeleteProgram(program_);
    state.purgeProgram(program_);
    glDeleteVertexArrays(1, &vao_);
    glDeleteBuffers(1, &buffer_);
    if (atlas_ != 0) {
        glDeleteTextures(1, &atlas_);
        state.purgeTexture(static_cast<int>(atlas_));
    }
    *this = {};
}
