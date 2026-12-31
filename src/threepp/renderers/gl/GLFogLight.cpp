#include "threepp/renderers/gl/GLFogLight.hpp"

#include "threepp/math/MathUtils.hpp"
#include "threepp/renderers/gl/GLProgram.hpp"
#include "threepp/renderers/gl/GLState.hpp"
#include "threepp/renderers/shaders/ShaderChunk.hpp"
#include "threepp/utils/StringUtils.hpp"

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GLES3/gl32.h>
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace threepp;
using namespace threepp::gl;

namespace {

    // GLPMREM.cpp's atlas: a strip for each of seven roughnesses
    constexpr int kStripWidth = 512, kStripHeight = 256, kFirstStrip = 4;

#ifndef __EMSCRIPTEN__
    constexpr const char* kVersion = "#version 330 core\n";
#else
    constexpr const char* kVersion = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
#endif

    constexpr const char* kVertex = R"(
out vec2 ndc;
void main() {
    vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    ndc = corner * 2.0 - 1.0;
    gl_Position = vec4(ndc, 1.0, 1.0);
}
)";

    // applySkyFog of deferred_shade_60_fog_volumetrics.glsl
    constexpr const char* kFragment = R"(
in vec2 ndc;
uniform vec3 up;
uniform vec4 frustum;// the tangents to a pixel: scale, offset
uniform bool parallel;
uniform float strength;// of the even air
uniform vec4 layer;// Scene::heightFog: density, falloff, base height; density 0: none
uniform float eyeY;
out vec4 outColor;
void main() {
    vec2 at = ndc * frustum.xy + frustum.zw;
    vec3 way = parallel ? vec3(0.0, 0.0, -1.0) : vec3(at, -1.0);
    vec3 dir = normalize((vec4(way, 0.0) * viewMatrix).xyz);
    float haze = strength * exp(-2.5 * clamp(dot(dir, up), 0.0, 1.0));
    if (layer.x > 0.0) {
        float fromY = eyeY + (parallel ? (vec4(at, 0.0, 0.0) * viewMatrix).y : 0.0);
        haze = 1.0 - (1.0 - haze) * exp(-min(heightFogSkyOpticalDepth(dir.y, fromY, layer.x, layer.y, layer.z), 80.0));
    }
    outColor = vec4(fogHaze(way) * haze, haze);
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
            throw std::runtime_error(std::string("GLFogLight: the shader does not compile: ") + log);
        }
        return shader;
    }

}// namespace

int threepp::gl::fogKindOf(const Scene& scene) {

    int kind = 0;
    if (scene.fog) kind |= FogPresent | (std::holds_alternative<FogExp2>(*scene.fog) ? FogExponential : 0);
    if (scene.heightFog) {
        const auto medium = airMediumOf(scene);
        if (medium.active()) kind |= FogPresent | FogLayered | (medium.noisyTop() ? FogNoisyTop : 0);
    }
    return kind;
}

GLFogLight::Terms GLFogLight::even(const Color& light) {

    const Vector3 all{light.r, light.g, light.b};
    return {all, all, {}, {}, {}, {}};
}

GLFogLight::Terms GLFogLight::sky(unsigned int atlas, unsigned int key, const Matrix3& toMap, float intensity) {

    if (atlas != atlas_ || key != key_) {

        std::vector<float> texels(static_cast<size_t>(kStripWidth) * kStripHeight * kStrips * 4);
        GLint before = 0;
        glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &before);
        GLuint framebuffer = 0;
        glGenFramebuffers(1, &framebuffer);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, atlas, 0);
        glReadPixels(0, kFirstStrip * kStripHeight, kStripWidth, kStripHeight * kStrips, GL_RGBA, GL_FLOAT, texels.data());
        glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(before));
        glDeleteFramebuffers(1, &framebuffer);

        constexpr int block = kStripWidth / kWidth;
        for (int y = 0; y < kHeight * kStrips; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                Vector3 sum;
                for (int j = 0; j < block; ++j) {
                    for (int i = 0; i < block; ++i) {
                        const auto* t = &texels[(static_cast<size_t>(y * block + j) * kStripWidth + x * block + i) * 4];
                        sum.x += t[0];
                        sum.y += t[1];
                        sum.z += t[2];
                    }
                }
                small_[static_cast<size_t>(y) * kWidth + x] = sum.multiplyScalar(1.f / (block * block));
            }
        }
        atlas_ = atlas;
        key_ = key;
    }

    const auto turned = [&](float x, float y, float z) {
        Vector3 dir{x, y, z};
        dir.normalize().applyMatrix3(toMap);
        return dir;
    };

    Terms terms(6);
    terms[0] = sample(kStrips - 1, turned(0, 1, 0));
    // Vulkan's 0.7 of the mip chain lies between the strips of lod 4 and 5
    constexpr int around = 16;
    for (int i = 0; i < around; ++i) {
        const float azimuth = math::TWO_PI * static_cast<float>(i) / around;
        const float c = std::cos(azimuth), s = std::sin(azimuth);
        const auto dir = turned(c, 0.2f, s);
        const auto light = sample(0, dir).multiplyScalar(0.8f).add(sample(1, dir).multiplyScalar(0.2f));
        terms[1].addScaledVector(light, 1.f / around);
        terms[2].addScaledVector(light, 2.f / around * c);
        terms[3].addScaledVector(light, 2.f / around * s);
        terms[4].addScaledVector(light, 2.f / around * (c * c - s * s));
        terms[5].addScaledVector(light, 2.f / around * 2.f * c * s);
    }
    for (auto& term : terms) term.multiplyScalar(intensity);
    return terms;
}

Vector3 GLFogLight::sample(int strip, const Vector3& dir) const {

    const float u = std::atan2(dir.z, dir.x) / math::TWO_PI + 0.5f;
    const float v = std::asin(std::clamp(dir.y, -1.f, 1.f)) / math::PI + 0.5f;
    const float x = u * kWidth - 0.5f, y = std::clamp(v * kHeight - 0.5f, 0.f, kHeight - 1.f);
    const float x0 = std::floor(x), y0 = std::floor(y);
    const auto at = [&](int i, int j) {
        return small_[static_cast<size_t>(strip * kHeight + std::min(j, kHeight - 1)) * kWidth + (i + kWidth) % kWidth];
    };
    const int i = static_cast<int>(x0), j = static_cast<int>(y0);
    Vector3 low = at(i, j), high = at(i, j + 1);
    low.lerp(at(i + 1, j), x - x0);
    high.lerp(at(i + 1, j + 1), x - x0);
    return low.lerp(high, y - y0);
}

void GLFogLight::build(ToneMapping toneMapping, ColorSpace outputColorSpace, GLState& state) {

    if (program_ != 0 && builtToneMapping_ == toneMapping && builtColorSpace_ == outputColorSpace) return;
    if (program_ != 0) {
        glDeleteProgram(program_);
        state.purgeProgram(program_);
        program_ = 0;
    }

    auto& chunks = shaders::ShaderChunk::instance();
    std::string fragment = kVersion;
    fragment += "#define USE_FOG\n#define varying in\nuniform mat4 viewMatrix;\n";
    if (toneMapping != ToneMapping::None) {
        fragment += "#define TONE_MAPPING\n" + chunks.tonemapping_pars_fragment() + "\n" + toneMappingFunction("toneMapping", toneMapping) + "\n";
    }
    fragment += chunks.encodings_pars_fragment();
    fragment += "\n" + texelEncodingFunction("linearToOutputTexel", outputColorSpace) + "\n";
    std::string fog = chunks.fog_pars_fragment();
    utils::replaceAll(fog, "#include <height_fog>", "");
    fragment += chunks.height_fog() + "\n" + fog;
    fragment += kFragment;

    const auto vs = compile(GL_VERTEX_SHADER, std::string(kVersion) + kVertex);
    const auto fs = compile(GL_FRAGMENT_SHADER, fragment);
    program_ = glCreateProgram();
    glAttachShader(program_, vs);
    glAttachShader(program_, fs);
    glLinkProgram(program_);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(program_, GL_LINK_STATUS, &ok);
    if (!ok) throw std::runtime_error("GLFogLight: the program does not link");

    air_ = glGetUniformLocation(program_, "fogAir");
    view_ = glGetUniformLocation(program_, "viewMatrix");
    up_ = glGetUniformLocation(program_, "up");
    frustum_ = glGetUniformLocation(program_, "frustum");
    parallel_ = glGetUniformLocation(program_, "parallel");
    strength_ = glGetUniformLocation(program_, "strength");
    layer_ = glGetUniformLocation(program_, "layer");
    eyeY_ = glGetUniformLocation(program_, "eyeY");
    exposure_ = glGetUniformLocation(program_, "toneMappingExposure");
    if (vao_ == 0) glGenVertexArrays(1, &vao_);
    builtToneMapping_ = toneMapping;
    builtColorSpace_ = outputColorSpace;
}

void GLFogLight::hazeBackground(const Terms& air, const AirMedium& medium, Camera& camera,
                                ToneMapping toneMapping, float exposure, ColorSpace outputColorSpace, GLState& state) {

    // A layer thicker than this is as good as even: its way to the sky has no end.
    const bool layered = medium.active() && medium.layer && medium.layer->falloff < 4000.f;
    const float strength = 1.f - std::exp(-45.f * std::max(layered ? medium.air : medium.density, 0.f));
    if (strength <= 0.f && !layered) return;

    const auto sceneProgram = state.currentProgram;
    build(toneMapping, outputColorSpace, state);
    state.useProgram(program_);
    std::array<float, 18> colours{};
    for (size_t i = 0; i < 6; ++i) {
        colours[i * 3] = air[i].x;
        colours[i * 3 + 1] = air[i].y;
        colours[i * 3 + 2] = air[i].z;
    }
    glUniform3fv(air_, 6, colours.data());
    glUniformMatrix4fv(view_, 1, GL_FALSE, camera.matrixWorldInverse.elements.data());
    Vector3 up = camera.up;
    if (up.lengthSq() < 1e-6f) up.set(0, 1, 0);
    up.normalize();
    glUniform3f(up_, up.x, up.y, up.z);
    const auto& p = camera.projectionMatrix.elements;
    const bool parallel = p[11] == 0.f;
    glUniform1i(parallel_, parallel);
    if (parallel) glUniform4f(frustum_, 1.f / p[0], 1.f / p[5], -p[12] / p[0], -p[13] / p[5]);
    else glUniform4f(frustum_, 1.f / p[0], 1.f / p[5], p[8] / p[0], p[9] / p[5]);
    glUniform1f(strength_, strength);
    if (layered) glUniform4f(layer_, medium.density, medium.layer->falloff, medium.layer->baseY, 0.f);
    else glUniform4f(layer_, 0.f, 1.f, 0.f, 0.f);
    glUniform1f(eyeY_, camera.matrixWorld->elements[13]);
    if (exposure_ >= 0) glUniform1f(exposure_, exposure);

    state.depthBuffer.setTest(false);
    state.depthBuffer.setMask(false);
    state.stencilBuffer.setTest(false);
    state.colorBuffer.setMask(true);
    state.setCullFace(CullFace::None);
    state.setPolygonOffset(false);
    state.setBlending(Blending::Custom, BlendEquation::Add, BlendFactor::One, BlendFactor::OneMinusSrcAlpha,
                      BlendEquation::Add, BlendFactor::Zero, BlendFactor::One);
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    state.depthBuffer.setMask(true);
    if (sceneProgram) state.useProgram(*sceneProgram);
}

void GLFogLight::dispose(GLState& state) {

    if (program_ != 0) {
        glDeleteProgram(program_);
        state.purgeProgram(program_);
        program_ = 0;
    }
    if (vao_ != 0) {
        glDeleteVertexArrays(1, &vao_);
        vao_ = 0;
    }
    atlas_ = key_ = 0;
}
