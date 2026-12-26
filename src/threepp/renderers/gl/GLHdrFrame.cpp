#include "threepp/renderers/gl/GLHdrFrame.hpp"

#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/gl/GLLog.hpp"
#include "threepp/renderers/gl/GLProgram.hpp"
#include "threepp/renderers/gl/GLProperties.hpp"
#include "threepp/renderers/gl/GLState.hpp"
#include "threepp/renderers/shaders/ShaderChunk.hpp"

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GLES3/gl32.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace threepp;
using namespace threepp::gl;

namespace {

    using Rgb = std::array<float, 3>;

    float sat(float v) { return std::clamp(v, 0.f, 1.f); }

    // Columns, as GLSL's mat3 constructor takes them.
    Rgb mul(const std::array<Rgb, 3>& m, const Rgb& v) {

        Rgb r{};
        for (int i = 0; i < 3; ++i) r[i] = m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2];
        return r;
    }

    // tonemapping_pars_fragment.glsl on the CPU, for the few colours that need the way back.
    Rgb curve(Rgb c, ToneMapping toneMapping, float exposure) {

        if (toneMapping == ToneMapping::None || toneMapping == ToneMapping::Custom) return c;
        for (auto& v : c) v *= exposure;

        switch (toneMapping) {
            case ToneMapping::Linear:
                for (auto& v : c) v = sat(v);
                return c;
            case ToneMapping::Reinhard:
                for (auto& v : c) v = sat(v / (1.f + v));
                return c;
            case ToneMapping::Cineon:
                for (auto& v : c) {
                    v = std::max(0.f, v - 0.004f);
                    v = std::pow((v * (6.2f * v + 0.5f)) / (v * (6.2f * v + 1.7f) + 0.06f), 2.2f);
                }
                return c;
            case ToneMapping::ACESFilmic: {
                for (auto& v : c) v /= 0.6f;
                c = mul({{{0.59719f, 0.07600f, 0.02840f}, {0.35458f, 0.90834f, 0.13383f}, {0.04823f, 0.01566f, 0.83777f}}}, c);
                for (auto& v : c) v = (v * (v + 0.0245786f) - 0.000090537f) / (v * (0.983729f * v + 0.4329510f) + 0.238081f);
                c = mul({{{1.60475f, -0.10208f, -0.00327f}, {-0.53108f, 1.10813f, -0.07276f}, {-0.07367f, -0.00605f, 1.07602f}}}, c);
                for (auto& v : c) v = sat(v);
                return c;
            }
            case ToneMapping::Neutral: {
                constexpr float start = 0.8f - 0.04f;
                const float x = std::min({c[0], c[1], c[2]});
                const float offset = x < 0.08f ? x - 6.25f * x * x : 0.04f;
                for (auto& v : c) v -= offset;
                const float peak = std::max({c[0], c[1], c[2]});
                if (peak < start) return c;
                constexpr float d = 1.f - start;
                const float newPeak = 1.f - d * d / (peak + d - start);
                const float g = 1.f - 1.f / (0.15f * (peak - newPeak) + 1.f);
                for (auto& v : c) {
                    v *= newPeak / peak;
                    v += (newPeak - v) * g;
                }
                return c;
            }
            case ToneMapping::AgX: {
                c = mul({{{0.6274f, 0.0691f, 0.0164f}, {0.3293f, 0.9195f, 0.0880f}, {0.0433f, 0.0113f, 0.8956f}}}, c);
                c = mul({{{0.856627153315983f, 0.137318972929847f, 0.11189821299995f},
                          {0.0951212405381588f, 0.761241990602591f, 0.0767994186031903f},
                          {0.0482516061458583f, 0.101439036467562f, 0.811302368396859f}}}, c);
                for (auto& v : c) {
                    v = sat((std::log2(std::max(v, 1e-10f)) + 12.47393f) / (4.026069f + 12.47393f));
                    const float v2 = v * v, v4 = v2 * v2;
                    v = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v + 0.4298f * v2 + 0.1191f * v - 0.00232f;
                }
                c = mul({{{1.1271005818144368f, -0.1413297634984383f, -0.14132976349843826f},
                          {-0.11060664309660323f, 1.157823702216272f, -0.11060664309660294f},
                          {-0.016493938717834573f, -0.016493938717834257f, 1.2519364065950405f}}}, c);
                for (auto& v : c) v = std::pow(std::max(0.f, v), 2.2f);
                c = mul({{{1.6605f, -0.1246f, -0.0182f}, {-0.5876f, 1.1329f, -0.1006f}, {-0.0728f, -0.0083f, 1.1187f}}}, c);
                for (auto& v : c) v = sat(v);
                return c;
            }
            default: return c;
        }
    }

#ifndef __EMSCRIPTEN__

    constexpr const char* kVertex = R"(#version 330 core
void main() {
    vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
)";

    constexpr const char* kFragment = R"(
#ifdef MULTISAMPLED
uniform sampler2DMS frame;
#else
uniform sampler2D frame;
#endif
uniform int sampleCount;
uniform vec3 backLight;
uniform vec3 backShown;
out vec4 outColor;
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 sum = vec4(0.0);
    for (int i = 0; i < sampleCount; ++i) {
        vec4 light = texelFetch(frame, pixel, i);
        // the backdrop as authored, within what a half float rounds
        bool back = all(lessThanEqual(abs(light.rgb - backLight), backLight * 0.001 + 1e-6));
        vec3 shown = back ? backShown : toneMapping(light.rgb);
        sum += clamp(vec4(shown, light.a), 0.0, 1.0);
    }
    outColor = clamp(linearToOutput(sum / float(sampleCount)), 0.0, 1.0);
}
)";

    unsigned int compile(unsigned int type, const std::string& source) {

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
            throw std::runtime_error(std::string("GLHdrFrame: the shader does not compile: ") + log);
        }
        return shader;
    }

#endif

}// namespace

Color threepp::gl::lightShownAs(const Color& shown, ToneMapping toneMapping, float exposure) {

    if (toneMapping == ToneMapping::None || toneMapping == ToneMapping::Custom) return shown;

    // No curve has its inverse at hand, so it is walked to, as in Vulkan's post_composite.comp.
    const Rgb wanted{std::max(shown.r, 0.f), std::max(shown.g, 0.f), std::max(shown.b, 0.f)};
    Rgb light = wanted;
    for (auto& v : light) v = std::max(v, 1e-4f) / std::max(exposure, 1e-6f);
    Rgb best = light;
    float least = 1e9f;
    for (int i = 0; i < 48; ++i) {
        const auto now = curve(light, toneMapping, exposure);
        float off = 0.f;
        for (int k = 0; k < 3; ++k) off = std::max(off, std::abs(std::sqrt(std::max(now[k], 0.f)) - std::sqrt(wanted[k])));
        if (off < least) {
            least = off;
            best = light;
        }
        for (int k = 0; k < 3; ++k) light[k] = std::clamp(light[k] * std::max(wanted[k], 1e-5f) / std::max(now[k], 1e-5f), 0.f, 64.f);
    }
    return {best[0], best[1], best[2]};
}

#ifndef __EMSCRIPTEN__

RenderTarget* GLHdrFrame::prepare(int width, int height, GLState& state, GLProperties& properties) {

    if (refused_ || width <= 0 || height <= 0) return nullptr;
    if (target_ && width_ == width && height_ == height) return target_.get();

    release(state, properties);

    // The depth is handed on by a blit, which wants the window's own format and samples.
    GLint samples = 0, maxSamples = 0, depthBits = 0, stencilBits = 0;
    glGetIntegerv(GL_SAMPLES, &samples);
    glGetIntegerv(GL_MAX_COLOR_TEXTURE_SAMPLES, &maxSamples);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE, &depthBits);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE, &stencilBits);
    if (depthBits != 24 || stencilBits != 8 || samples > maxSamples) {
        refused_ = true;
        return nullptr;
    }

    glGenTextures(1, &color_);
    state.activeTexture(GL_TEXTURE0);
    const GLenum kind = samples > 0 ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
    state.bindTexture(static_cast<int>(kind), static_cast<int>(color_));
    GLint given = samples;
    if (samples > 0) {
        glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, samples, GL_RGBA16F, width, height, GL_TRUE);
        glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES, &given);
    } else {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    state.unbindTexture();

    glGenRenderbuffers(1, &depth_);
    glBindRenderbuffer(GL_RENDERBUFFER, depth_);
    // 0 samples: a plain one
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH24_STENCIL8, width, height);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    glGenFramebuffers(1, &framebuffer_);
    state.bindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, kind, color_, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth_);
    // a driver may give more samples than asked for, which the window has no place for
    const bool complete = given == samples && glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    state.bindFramebuffer(GL_FRAMEBUFFER, 0);

    if (!complete) {
        THREEPP_LOG(kLogRenderer, Warn) << "No half-float frame with the window's samples on this driver: fog stays display-referred";
        refused_ = true;
        release(state, properties);
        return nullptr;
    }

    // Known to the renderer as a target like any other; its framebuffer is this one.
    RenderTarget::Options options;
    options.type = Type::HalfFloat;
    options.stencilBuffer = true;
    options.generateMipmaps = false;
    target_ = RenderTarget::create(width, height, options);
    properties.renderTargetProperties.get(target_.get())->glFramebuffer = framebuffer_;
    width_ = width;
    height_ = height;
    samples_ = samples;
    return target_.get();
}

void GLHdrFrame::build(ToneMapping toneMapping, ColorSpace outputColorSpace, GLState& state) {

    if (program_ != 0 && builtToneMapping_ == toneMapping && builtColorSpace_ == outputColorSpace && builtMultisampled_ == (samples_ > 0)) return;
    if (program_ != 0) {
        glDeleteProgram(program_);
        state.purgeProgram(program_);
        program_ = 0;
    }

    auto& chunks = shaders::ShaderChunk::instance();
    std::string fragment = "#version 330 core\n";
    if (samples_ > 0) fragment += "#define MULTISAMPLED\n";
    fragment += chunks.tonemapping_pars_fragment();
    fragment += toneMapping == ToneMapping::None ? "\nvec3 toneMapping(vec3 color) { return color; }\n"
                                                  : "\n" + toneMappingFunction("toneMapping", toneMapping) + "\n";
    fragment += chunks.encodings_pars_fragment();
    fragment += "\n" + texelEncodingFunction("linearToOutput", outputColorSpace) + "\n";
    fragment += kFragment;

    const auto vs = compile(GL_VERTEX_SHADER, kVertex);
    const auto fs = compile(GL_FRAGMENT_SHADER, fragment);
    program_ = glCreateProgram();
    glAttachShader(program_, vs);
    glAttachShader(program_, fs);
    glLinkProgram(program_);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(program_, GL_LINK_STATUS, &ok);
    if (!ok) throw std::runtime_error("GLHdrFrame: the program does not link");

    exposure_ = glGetUniformLocation(program_, "toneMappingExposure");
    sampleCount_ = glGetUniformLocation(program_, "sampleCount");
    backLight_ = glGetUniformLocation(program_, "backLight");
    backShown_ = glGetUniformLocation(program_, "backShown");
    state.useProgram(program_);
    glUniform1i(glGetUniformLocation(program_, "frame"), 0);
    if (vao_ == 0) glGenVertexArrays(1, &vao_);
    builtToneMapping_ = toneMapping;
    builtColorSpace_ = outputColorSpace;
    builtMultisampled_ = samples_ > 0;
}

void GLHdrFrame::present(int x, int y, int width, int height, const Backdrop& backdrop,
                         ToneMapping toneMapping, float exposure, ColorSpace outputColorSpace, GLState& state) {

    // The depth first, for what is still drawn over the picture. Past GLState, which
    // has no word for a split read and draw, and whole again after it.
    if (!handedOn_) while (glGetError() != GL_NO_ERROR) {}
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer_);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(x, y, x + width, y + height, x, y, x + width, y + height,
                      GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!handedOn_) {
        if (glGetError() != GL_NO_ERROR) {
            THREEPP_LOG(kLogRenderer, Warn) << "The window does not take the frame's depth: fog stays display-referred";
            refused_ = true;
        }
        handedOn_ = true;
    }

    const auto sceneProgram = state.currentProgram;
    build(toneMapping, outputColorSpace, state);
    state.useProgram(program_);
    if (exposure_ >= 0) glUniform1f(exposure_, exposure);
    glUniform1i(sampleCount_, std::max(samples_, 1));
    glUniform3f(backLight_, backdrop.light.r, backdrop.light.g, backdrop.light.b);
    glUniform3f(backShown_, backdrop.shown.r, backdrop.shown.g, backdrop.shown.b);

    state.activeTexture(GL_TEXTURE0);
    const auto sceneTexture = state.currentBoundTextures[GL_TEXTURE0];
    state.bindTexture(samples_ > 0 ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D, static_cast<int>(color_));
    state.depthBuffer.setTest(false);
    state.depthBuffer.setMask(false);
    state.stencilBuffer.setTest(false);
    state.colorBuffer.setMask(true);
    state.setCullFace(CullFace::None);
    state.setPolygonOffset(false);
    state.setBlending(Blending::None);
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    state.unbindTexture();
    // as the scene left them
    if (sceneTexture.type && sceneTexture.texture) state.bindTexture(*sceneTexture.type, sceneTexture.texture);
    if (sceneProgram) state.useProgram(*sceneProgram);
}

void GLHdrFrame::release(GLState& state, GLProperties& properties) {

    if (target_) properties.renderTargetProperties.remove(target_.get());
    target_.reset();
    if (framebuffer_ != 0) {
        glDeleteFramebuffers(1, &framebuffer_);
        state.purgeFramebuffer(framebuffer_);
    }
    if (depth_ != 0) glDeleteRenderbuffers(1, &depth_);
    if (color_ != 0) {
        glDeleteTextures(1, &color_);
        state.purgeTexture(static_cast<int>(color_));
    }
    framebuffer_ = color_ = depth_ = 0;
    width_ = height_ = samples_ = 0;
}

void GLHdrFrame::dispose(GLState& state, GLProperties& properties) {

    release(state, properties);
    if (program_ != 0) {
        glDeleteProgram(program_);
        state.purgeProgram(program_);
        program_ = 0;
    }
    if (vao_ != 0) {
        glDeleteVertexArrays(1, &vao_);
        vao_ = 0;
    }
}

#else

// WebGL 2 has no multisample textures: a page's frame is still drawn straight to its canvas.
RenderTarget* GLHdrFrame::prepare(int, int, GLState&, GLProperties&) { return nullptr; }
void GLHdrFrame::present(int, int, int, int, const Backdrop&, ToneMapping, float, ColorSpace, GLState&) {}
void GLHdrFrame::build(ToneMapping, ColorSpace, GLState&) {}
void GLHdrFrame::release(GLState&, GLProperties&) {}
void GLHdrFrame::dispose(GLState&, GLProperties&) {}

#endif
