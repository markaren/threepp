// Backend-neutral renderer interface.
// GLRenderer and VulkanRenderer derive from this.

#ifndef THREEPP_RENDERER_HPP
#define THREEPP_RENDERER_HPP

#include "threepp/constants.hpp"

#include "threepp/math/Color.hpp"
#include "threepp/math/Plane.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/math/Vector4.hpp"

#include "threepp/canvas/Canvas.hpp"
#include "threepp/core/misc.hpp"

#include <filesystem>
#include <memory>
#include <cstdint>
#include <optional>
#include <vector>

namespace threepp {

    class Camera;
    class Scene;
    class Object3D;
    class RenderTarget;
    class Texture;

    namespace ui {
        struct DrawList;
    }

    class Renderer {

    public:
        // --- Common configuration (non-virtual, shared by all backends) ---

        bool autoClear = true;
        bool autoClearColor = true;
        bool autoClearDepth = true;
        bool autoClearStencil = true;

        // Does render() draw the scene's screen-space sprites (TextOverlay, a
        // HUD) on top? The sensors and the environment captures turn it off
        // for their own renders: the text is on the window, not in the scene.
        // OpenGL only; Vulkan draws them into nothing but the window.
        bool screenSpaceOverlay = true;

        bool sortObjects = true;

        std::vector<Plane> clippingPlanes;
        bool localClippingEnabled = false;

        // Color space of the final output (post tone mapping). SRGBColorSpace
        // applies the linear→sRGB encode for display. LinearSRGBColorSpace
        // emits raw linear values (used by HDR / readback pipelines and the
        // furnace tests). Default matches three.js r166+.
        ColorSpace outputColorSpace{ColorSpace::sRGB};

        // When false (default), lights are physically correct (no π scale,
        // Frostbite punctual falloff). When true, lights match the legacy GL
        // pipeline. Default matches three.js r166+ (`useLegacyLights = false`).
        bool useLegacyLights = false;

        ToneMapping toneMapping{ToneMapping::None};
        float toneMappingExposure = 1.0f;

        // On, as in three.js (WebGLRenderer.js: `debug: { checkShaderErrors: true }`).
        // Off, a shader that fails to compile produces a program that silently
        // draws nothing — the single most expensive way to lose an afternoon in a
        // renderer. It only reports real failures and non-empty driver logs, so a
        // healthy scene stays quiet.
        bool checkShaderErrors = true;

        // --- Core rendering ---

        virtual void render(Object3D& scene, Camera& camera) = 0;

        // Draws an interface over what was rendered last, at the full resolution
        // of the output. ui::Document::render calls this. With `last` it goes over
        // another interface (ImGui) that is drawn in the same frame, too: call it
        // after that one.
        virtual void renderUi(const ui::DrawList& /*list*/, bool /*last*/ = false) {}

        // --- Size and pixel ratio ---

        [[nodiscard]] virtual WindowSize size() const = 0;
        virtual void setSize(const std::pair<int, int>& size) = 0;
        [[nodiscard]] virtual float getTargetPixelRatio() const = 0;
        virtual void setPixelRatio(float value) = 0;

        // --- Viewport ---

        virtual void setViewport(const Vector4& v) = 0;
        virtual void setViewport(int x, int y, int width, int height) = 0;

        // The viewport actually being rendered into right now, in pixels. The
        // base answer is the full drawing buffer; a backend that tracks render
        // targets overrides this with the bound target's viewport.
        virtual void getCurrentViewport(Vector4& target) const {
            const auto s = size();
            const auto r = getTargetPixelRatio();
            target.set(0.f, 0.f,
                       static_cast<float>(s.width()) * r,
                       static_cast<float>(s.height()) * r);
        }

        // --- Scissor ---

        virtual void setScissor(const Vector4& v) = 0;
        virtual void setScissor(int x, int y, int width, int height) = 0;
        virtual void setScissorTest(bool boolean) = 0;

        // --- Shadow map ---

        virtual ShadowMapConfig& shadowMap() { return shadowMapConfig_; }
        [[nodiscard]] virtual const ShadowMapConfig& shadowMap() const { return shadowMapConfig_; }

        // --- Clearing ---

        virtual void setClearColor(const Color& color, float alpha = 1) = 0;
        virtual void getClearColor(Color& target) const {}
        virtual void setClearAlpha(float alpha) {}
        [[nodiscard]] virtual float getClearAlpha() const { return 1.f; }
        virtual void clear(bool color = true, bool depth = true, bool stencil = true) = 0;
        virtual void clearColor() { clear(true, false, false); }
        virtual void clearDepth() { clear(false, true, false); }
        virtual void clearStencil() { clear(false, false, true); }

        // --- Render target ---

        virtual RenderTarget* getRenderTarget() = 0;
        virtual void setRenderTarget(RenderTarget* renderTarget, int activeCubeFace = 0, int activeMipmapLevel = 0) = 0;

        // --- Readback ---

        // The current framebuffer as tightly packed RGB. OpenGL starts with the
        // picture's bottom row, Vulkan with its top one.
        [[nodiscard]] virtual std::vector<unsigned char> readRGBPixels() = 0;

        // Save the current framebuffer — the default framebuffer / swapchain,
        // or the bound RenderTarget — to an image file (.png/.jpg/.jpeg/.bmp,
        // chosen by extension). Missing parent directories are created.
        // Throws on an unsupported extension, on encode failure, or when no
        // framebuffer is readable.
        virtual void writeFramebuffer(const std::filesystem::path& filename) = 0;

        virtual void copyFramebufferToTexture(const Vector2& /*position*/, Texture& /*texture*/, int /*level*/ = 0) {}

        virtual void copyTextureToImage(Texture& /*texture*/) {}

        // --- Labels: which object a pixel shows ---

        // Instance and semantic segmentation of a frame, rows from the top.
        struct LabelImage {
            int width = 0;
            int height = 0;
            // One per pixel: the id of the object it shows, 0 where there is none.
            std::vector<std::uint32_t> instanceIds;
            // And that object's class, 0 where none was set.
            std::vector<std::uint32_t> classIds;
        };

        // An object gets an id of its own when it is first drawn and keeps it.
        // Those ids count up from here, so an id below this is no other object's
        // unless it was given to that one, too.
        static constexpr std::uint32_t kFirstOwnInstanceId = 1u << 20;

        // This gives an object an id of your choosing, up to 2^31 - 1: best one
        // from 1 to kFirstOwnInstanceId - 1. Objects given the same one are one
        // instance.
        virtual void setObjectInstanceId(const Object3D& /*object*/, std::uint32_t /*instanceId*/) {}
        // The object's semantic class, up to 255.
        virtual void setObjectClassId(const Object3D& /*object*/, std::uint32_t /*classId*/) {}

        // The labels of the frame render() drew last, which has to have been of
        // this scene and camera. Meshes have labels, all the instances of an
        // InstancedMesh the same one. A sky, lines, points, sprites, particles
        // and splats have none: a pixel of theirs has the label of what is
        // behind. A decal leaves its surface's. False when there is no frame.
        //
        // VulkanRenderer reads them from its G-buffer, where wireframes and a
        // MeshBasicMaterial with `transparent` set and no map are missing, too.
        // GLRenderer draws the scene once more for them (GLRenderer::readLabels).
        virtual bool readLabels(Object3D& /*scene*/, Camera& /*camera*/, LabelImage& /*out*/) { return false; }

        // --- HDRI sun (the one-sun policy) ---

        // An equirect HDR sky bakes its sun into every prefiltered env level, so
        // a scene that ALSO carries a DirectionalLight (the raster convention:
        // raster cannot shadow from an env map) ends up lit by two suns — the
        // brighter, warmer, flat-shadowed look that made the two backends
        // disagree on colour temperature. Both backends therefore detect the
        // disc, clamp it out of the glossy/rough env levels, and re-inject its
        // exact energy as one analytic directional light:
        //   Auto (default) — clamp always; inject ONLY while the scene has no
        //     visible DirectionalLight of its own. Exactly one sun either way.
        //   Always — clamp AND inject regardless of the scene's lights.
        //   Off — no extraction: the raw env in every level, nothing injected.
        // Base defaults describe a backend that does not implement the policy.
        enum class EnvSunPolicy { Auto, Always, Off };
        virtual void setEnvSunPolicy(EnvSunPolicy) {}
        [[nodiscard]] virtual EnvSunPolicy envSunPolicy() const { return EnvSunPolicy::Auto; }

        // The measured env sun (valid while envSunFound()): unit direction
        // TOWARD the sun and the disc's integrated energy Σ L·dΩ (linear RGB
        // irradiance). Use to ALIGN an explicit DirectionalLight with the HDRI
        // so both backends shadow from the same side as the sky.
        [[nodiscard]] virtual bool envSunFound() const { return false; }
        [[nodiscard]] virtual Vector3 envSunDirection() const { return {0.f, 1.f, 0.f}; }
        [[nodiscard]] virtual Vector3 envSunColor() const { return {}; }

        // --- Convention flags ---

        // True if render-target textures need a Y-flip when sampling with
        // clip-space-derived UVs. GL puts UV (0,0) at bottom-left and needs no
        // flip, so no backend currently returns true; the hook is retained for
        // a top-left-origin backend (Reflector, Water and DepthSensor branch
        // on it).
        [[nodiscard]] virtual bool renderTargetFlipY() const { return false; }

        // --- Scene clock ---

        // Pins the clock of what the renderer itself animates to a simulation
        // time in seconds, so a run can be replayed; negative (the default) is
        // the wall clock. GLRenderer runs threepp::Ocean's waves by it,
        // VulkanRenderer its whole frame (see there).
        virtual void setSimTime(double seconds) { simTime_ = seconds; }
        [[nodiscard]] virtual double simTime() const { return simTime_; }

        // --- Depth state ---

        virtual void setDepthMask(bool /*flag*/) {}

        // --- Lifecycle ---

        virtual void dispose() = 0;

        virtual ~Renderer() = default;

    protected:
        ShadowMapConfig shadowMapConfig_;
        double simTime_ = -1.0;
    };

}// namespace threepp

#endif//THREEPP_RENDERER_HPP
