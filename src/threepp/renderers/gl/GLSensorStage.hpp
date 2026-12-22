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
//
// A fisheye (LensModel::Fisheye on a PerspectiveCamera) is the fisheye rig of
// src/threepp/renderers/common/LensRig.hpp, as on Vulkan: the primary renders
// as the camera describes it (no overscan) and up to four side views, each a
// display-referred render target seen by its own PerspectiveCamera, hold the
// directions the primary's frame cannot; the pass resamples per output ray.

#ifndef THREEPP_GLSENSORSTAGE_HPP
#define THREEPP_GLSENSORSTAGE_HPP

#include "threepp/cameras/SensorModel.hpp"
#include "threepp/constants.hpp"
#include "threepp/renderers/common/LensRig.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class Camera;
    class FullScreenQuad;
    class PerspectiveCamera;
    class RenderTarget;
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
        LensSoftness softness;

        // Is there anything for the stage to do for a camera of this kind? An
        // orthographic camera has no lens: only the noise applies to it.
        [[nodiscard]] bool active(bool perspective) const {
            return noise.enabled || (perspective && (lens.active() || vignetting.enabled || aberration.enabled || softness.enabled));
        }

        // The factor the camera's frustum is widened by this frame: only a
        // Brown-Conrady lens takes it. A fisheye reads side views instead, as
        // on Vulkan, so its primary renders exactly as the camera describes it.
        [[nodiscard]] float effectiveOverscan(bool perspective) const {
            return perspective && lens.active() && lens.model != LensModel::Fisheye ? overscan : 1.f;
        }

        // ── The fisheye rig ──────────────────────────────────────────────────
        // Does this camera take the rig this frame? A fisheye on a
        // PerspectiveCamera (Vulkan's rule); any other camera with a fisheye
        // falls back to the pinhole warp of lensUndistort, as on Vulkan.
        [[nodiscard]] bool rigWanted(const Camera& camera) const;

        struct RigFace {
            int face = 0;
            RenderTarget* target = nullptr;
            PerspectiveCamera* camera = nullptr;
        };

        // Lay the faces out for this frame (cached while the lens, the size and
        // normK are unchanged), keep a render target per needed face (size
        // hysteresis as Vulkan's) and pose its camera from `camera`'s world
        // matrix. Returns the faces to render; every one of them starts in the
        // frame's mask, rigFaceFailed takes one out.
        std::vector<RigFace> prepareRig(Camera& camera, const float normK[4], int width, int height);
        // A face that could not be rendered this frame: the resample reads the
        // primary's nearest edge there (Vulkan's missing face). Logs once.
        void rigFaceFailed(int face, const char* why);
        // As prepareRig laid it out, with the faces of this frame.
        [[nodiscard]] lensrig::Frame rigLayout() const;
        // Release every face target (the lens left Fisheye, or dispose).
        void disposeRig();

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
            bool rig = false;// prepareRig ran for this frame: resample the rig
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

        // The rig's layout cache and its faces.
        lensrig::Frame rigLayout_;
        LensDistortion rigLens_;
        int rigW_ = 0, rigH_ = 0;
        float rigNormK_[4] = {0.f, 0.f, 0.f, 0.f};
        bool rigLaidOut_ = false;
        uint32_t rigMask_ = 0u;// faces rendered this frame
        std::array<std::unique_ptr<RenderTarget>, lensrig::kFaceCount> rigTargets_;
        std::array<std::shared_ptr<PerspectiveCamera>, lensrig::kFaceCount> rigCams_;

        void ensureMaterial();
    };

}// namespace threepp::gl

#endif//THREEPP_GLSENSORSTAGE_HPP
