// GLSensorStage — GLRenderer's image-space camera model: lens distortion,
// lateral chromatic aberration, vignetting and sensor noise applied to the
// finished frame, a port of the Vulkan renderer's final sensor pass
// (src/threepp/renderers/vulkan/shaders/sensor_image.comp).
//
// GLRenderer owns one. While no effect is on it is never consulted beyond
// active(): no texture, no framebuffer, no program, no draw. When one is,
// GLRenderer::render renders the scene as usual (the camera's frustum widened
// by the overscan), snapshots the viewport into an RGBA8 texture, and draws
// one full-screen pass with this stage's material back over it.

#ifndef THREEPP_GLSENSORSTAGE_HPP
#define THREEPP_GLSENSORSTAGE_HPP

#include "threepp/cameras/SensorModel.hpp"
#include "threepp/constants.hpp"

#include <cstdint>
#include <memory>

namespace threepp {

    class FullScreenQuad;
    class ShaderMaterial;
    class Texture;

}// namespace threepp

namespace threepp::gl {

    class GLSensorStage {

    public:
        // ── Settings (sanitised by GLRenderer's setters, SensorModel.hpp) ──
        LensDistortion lens;
        float overscan = 1.f;
        SensorNoise noise;
        uint32_t noiseFrame = 0u;// frames processed since the last (re)start
        Vignetting vignetting;
        ChromaticAberration aberration;

        // Is there anything for the stage to do for a camera of this kind? An
        // orthographic camera has no lens: only the noise applies to it.
        [[nodiscard]] bool active(bool perspective) const {
            return noise.enabled || (perspective && (lens.active() || vignetting.enabled || aberration.enabled));
        }

        // The factor the camera's frustum is widened by this frame. Unlike the
        // Vulkan renderer (whose fisheye reads side views instead), the GL
        // fisheye overscans as well: there is nothing else to fill its corners.
        [[nodiscard]] float effectiveOverscan(bool perspective) const {
            return perspective && lens.active() ? overscan : 1.f;
        }

        // The snapshot texture, (re)created at width x height. Its GL storage
        // is created by the renderer's texture manager on first bind.
        Texture& snapshot(int width, int height, bool& resized);

        struct Frame {
            int viewportX = 0, viewportY = 0;// sensor rectangle, framebuffer pixels, bottom-left origin
            int width = 0, height = 0;
            bool perspective = true;
            // (fx/W, fy/H, cx/W, cy/H) of the OUTPUT camera, top-left EDGE origin.
            float normK[4] = {0.5f, 0.5f, 0.5f, 0.5f};
            ColorSpace outputColorSpace = ColorSpace::sRGB;
        };

        // Fill the material's uniforms for this frame (advancing the noise
        // sequence when the noise is on) and return the full-screen pass to draw.
        FullScreenQuad& prepare(const Frame& frame);

        GLSensorStage();
        GLSensorStage(const GLSensorStage&) = delete;
        GLSensorStage& operator=(const GLSensorStage&) = delete;
        ~GLSensorStage();

    private:
        std::shared_ptr<ShaderMaterial> material_;
        std::unique_ptr<FullScreenQuad> quad_;
        std::shared_ptr<Texture> snapshot_;
        int snapW_ = 0, snapH_ = 0;
        bool builtLinear_ = false;

        void ensureMaterial();
    };

}// namespace threepp::gl

#endif//THREEPP_GLSENSORSTAGE_HPP
