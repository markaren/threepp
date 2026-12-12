// https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgl/WebGLUtils.js

#ifndef THREEPP_GLUTILS_HPP
#define THREEPP_GLUTILS_HPP

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GL/gl.h>
#endif

#include "threepp/constants.hpp"

#include <cstddef>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace threepp::gl {

    // std::to_string(float), but always with a decimal point: to_string follows LC_NUMERIC, and a host that
    // switches to a comma-decimal locale would write `#define ALPHATEST 0,500000` into a shader.
    inline std::string floatToString(float value) {

        std::ostringstream ss;
        ss.imbue(std::locale::classic());
        ss << std::fixed << std::setprecision(6) << value;
        return ss.str();
    }

    inline GLint glGetParameteri(GLenum id) {
        GLint result;
        glGetIntegerv(id, &result);
        return result;
    }

    inline GLfloat glGetParameterf(GLenum id) {
        GLfloat result;
        glGetFloatv(id, &result);
        return result;
    }

    constexpr GLuint toGLFormat(Format p) {

        switch (p) {
            case Format::Alpha:
                return GL_ALPHA;
            case Format::RGB:
                return GL_RGB;
            case Format::RGBA:
                return GL_RGBA;
            case Format::BGR:
                return GL_BGR;
            case Format::BGRA:
                return GL_BGRA;
            case Format::Luminance:
                return GL_LUMINANCE;
            case Format::LuminanceAlpha:
                return GL_LUMINANCE_ALPHA;
            case Format::Depth:
                return GL_DEPTH_COMPONENT;
            case Format::DepthStencil:
                return GL_DEPTH_STENCIL;
            case Format::Red:
                return GL_RED;
            case Format::RedInteger:
                return GL_RED_INTEGER;
            case Format::RG:
                return GL_RG;
            case Format::RGInteger:
                return GL_RG_INTEGER;
            case Format::RGBInteger:
                return GL_RGB_INTEGER;
            case Format::RGBAInteger:
                return GL_RGBA_INTEGER;
            default:
                return 0;
        }
    }

    constexpr GLuint toGLType(Type p) {

        switch (p) {
            case Type::UnsignedByte:
                return GL_UNSIGNED_BYTE;
            case Type::UnsignedShort4444:
                return GL_UNSIGNED_SHORT_4_4_4_4;
            case Type::UnsignedShort5551:
                return GL_UNSIGNED_SHORT_5_5_5_1;
            case Type::UnsignedShort565:
                return GL_UNSIGNED_SHORT_5_6_5;

            case Type::Byte:
                return GL_BYTE;
            case Type::Short:
                return GL_SHORT;
            case Type::UnsignedShort:
                return GL_UNSIGNED_SHORT;
            case Type::Int:
                return GL_INT;
            case Type::UnsignedInt:
                return GL_UNSIGNED_INT;
            case Type::Float:
                return GL_FLOAT;
            case Type::HalfFloat:
                return GL_HALF_FLOAT;

            case Type::UnsignedInt248:
                return GL_UNSIGNED_INT_24_8;
            default:
                return 0;
        }
    }

    constexpr int numChannels(Format f) {
        switch (f) {
            case Format::Red:
            case Format::RedInteger:
            case Format::Alpha:
            case Format::Luminance:
            case Format::Depth:
                return 1;
            case Format::RG:
            case Format::RGInteger:
            case Format::LuminanceAlpha:
            case Format::DepthStencil:
                return 2;
            case Format::RGB:
            case Format::BGR:
            case Format::RGBInteger:
                return 3;
            default:
                return 4;
        }
    }

    // Bytes one tightly packed texel takes in client memory, for buffers handed to
    // or filled by GL. The packed types hold a whole texel in one value, so the
    // format's channel count does not enter.
    constexpr std::size_t bytesPerTexel(Format f, Type p) {

        const auto channels = static_cast<std::size_t>(numChannels(f));

        switch (p) {
            case Type::UnsignedShort4444:
            case Type::UnsignedShort5551:
            case Type::UnsignedShort565:
                return 2;
            case Type::UnsignedInt248:
                return 4;
            case Type::Short:
            case Type::UnsignedShort:
            case Type::HalfFloat:
                return channels * 2;
            case Type::Int:
            case Type::UnsignedInt:
            case Type::Float:
                return channels * 4;
            default:
                return channels;
        }
    }

}// namespace threepp::gl

#endif//THREEPP_GLUTILS_HPP
