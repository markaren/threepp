// The frame GLRenderer draws a scene for the screen into: linear light in half
// floats, with the window's own number of samples. What is solid, the fog on it,
// glass and smoke meet as light there, and present() puts the picture on the
// screen: every sample through the tone curve, then their mean, then the output
// encode, so an edge against something bright is as smooth as one between two
// dark greys. What is transparent is laid over that picture, as the Vulkan renderer
// lays it.
//
// Core OpenGL 3.3: a texture, multisampled (3.2) where the window is.

#ifndef THREEPP_GLHDRFRAME_HPP
#define THREEPP_GLHDRFRAME_HPP

#include "threepp/constants.hpp"
#include "threepp/math/Color.hpp"

#include <memory>

namespace threepp {

    class RenderTarget;

}// namespace threepp

namespace threepp::gl {

    struct GLState;
    class GLProperties;

    // The light the curve shows as `shown` (both linear). What no light is shown
    // as, a colour outside the curve's gamut, gets the nearest the search finds.
    Color lightShownAs(const Color& shown, ToneMapping toneMapping, float exposure);

    class GLHdrFrame {

    public:
        // A colour the picture shows as it was authored: the background's.
        struct Backdrop {
            Color light;// as the frame was cleared to it
            Color shown;// as the curve shows it
        };

        // The target of this size to draw into, or null where the window's
        // framebuffer has nothing it can be handed on to. The default
        // framebuffer has to be bound.
        RenderTarget* prepare(int width, int height, GLState& state, GLProperties& properties);

        // Into the default framebuffer, which has to be bound, over the viewport
        // that is set: the picture, and the depth and stencil under it. Should
        // the window refuse the depth, prepare() answers null from then on.
        void present(int x, int y, int width, int height, const Backdrop& backdrop,
                     ToneMapping toneMapping, float exposure, ColorSpace outputColorSpace, GLState& state);

        void dispose(GLState& state, GLProperties& properties);

    private:
        std::shared_ptr<RenderTarget> target_;
        unsigned int framebuffer_{0}, color_{0}, depth_{0};
        int width_{0}, height_{0}, samples_{0};// 0 samples: a plain texture
        bool refused_{false};
        bool handedOn_{false};// the window has taken the depth once

        unsigned int program_{0}, vao_{0};
        ToneMapping builtToneMapping_{ToneMapping::None};
        ColorSpace builtColorSpace_{ColorSpace::NoColorSpace};
        bool builtMultisampled_{false};
        int exposure_{-1}, sampleCount_{-1}, backLight_{-1}, backShown_{-1};

        void build(ToneMapping toneMapping, ColorSpace outputColorSpace, GLState& state);
        void release(GLState& state, GLProperties& properties);
    };

}// namespace threepp::gl

#endif//THREEPP_GLHDRFRAME_HPP
