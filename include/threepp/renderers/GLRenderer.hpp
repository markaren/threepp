// https://github.com/mrdoob/three.js/blob/r129/src/renderers/WebGLRenderer.js

#ifndef THREEPP_GLRENDERER_HPP
#define THREEPP_GLRENDERER_HPP

#include "threepp/renderers/Renderer.hpp"

#include "threepp/cameras/SensorModel.hpp"

#include "threepp/renderers/gl/GLInfo.hpp"
#include "threepp/renderers/gl/GLShadowMap.hpp"
#include "threepp/renderers/gl/GLState.hpp"

namespace threepp {

    class Camera;
    class Canvas;
    class Scene;
    class BufferGeometry;
    class Object3D;
    class Material;
    class Texture;
    class RenderTarget;
    class BufferAttribute;

    class GLRenderer : public Renderer {

    public:
        struct Parameters {

            // bool alpha;
            // bool depth;
            bool premultipliedAlpha;
        };

        /// Canvas-aware constructor: initialises the OpenGL window on `canvas`
        /// and derives the viewport size from it. Preferred over the size-only
        /// constructor when using Canvas, as it handles lazy window init.
        explicit GLRenderer(Canvas& canvas, const Parameters& parameters = {});

        /// Size-only constructor, for a GL context this renderer does not own
        /// and a Canvas cannot provide: an EglContext on a display-less node
        /// (see canvas/EglContext.hpp), or a context some host application has
        /// already made current. The context MUST be current on this thread
        /// before the call — nothing here creates one. Rendering targets a
        /// framebuffer object, so no swapchain and no window is involved.
        explicit GLRenderer(std::pair<int, int> size, const Parameters& parameters = {});

        GLRenderer(GLRenderer&&) = delete;
        GLRenderer(const GLRenderer&) = delete;
        GLRenderer& operator=(const GLRenderer&) = delete;
        GLRenderer& operator=(GLRenderer&&) = delete;

        // --- GL-specific accessors (not on Renderer base) ---

        const gl::GLInfo& info();

        gl::GLShadowMap& shadowMap() override;

        [[nodiscard]] const gl::GLShadowMap& shadowMap() const override;

        gl::GLState& state();

        [[nodiscard]] std::optional<unsigned int> getGlTextureId(Texture& texture) const;

        [[nodiscard]] std::optional<unsigned int> getGlBufferId(BufferAttribute& bufferAttribute) const;

        // --- Renderer interface overrides ---

        [[nodiscard]] float getTargetPixelRatio() const override;

        void setPixelRatio(float value) override;

        [[nodiscard]] WindowSize size() const override;

        void setSize(const std::pair<int, int>& size) override;

        void setViewport(const Vector4& v) override;

        void setViewport(int x, int y, int width, int height) override;

        void setScissor(const Vector4& v) override;

        void setScissor(int x, int y, int width, int height) override;

        void setScissorTest(bool boolean) override;

        void setClearColor(const Color& color, float alpha = 1) override;

        void clear(bool color = true, bool depth = true, bool stencil = true) override;

        void render(Object3D& scene, Camera& camera) override;

        RenderTarget* getRenderTarget() override;

        void setRenderTarget(RenderTarget* renderTarget, int activeCubeFace = 0, int activeMipmapLevel = 0) override;

        [[nodiscard]] std::vector<unsigned char> readRGBPixels() override;

        // A frame read back: tightly packed RGB, bottom row first, as readRGBPixels.
        struct Pixels {
            std::vector<unsigned char> rgb;
            int width = 0;
            int height = 0;
        };

        // Readback one frame behind. A call queues a read of the current
        // framebuffer into a pixel pack buffer and returns the frame the previous
        // call queued (empty rgb the first time), so the GPU goes on drawing
        // while the caller works on the frame before: a film loop overlaps its
        // encoder and scene work with the render instead of waiting for it.
        // flushDeferredRGBPixels() returns the frame still queued, after the last
        // render. Reading with readRGBPixels() in between is fine; it is not
        // part of the ring.
        [[nodiscard]] Pixels readRGBPixelsDeferred();
        [[nodiscard]] Pixels flushDeferredRGBPixels();

        void dispose() override;

        // --- HDRI sun (one-sun policy; see Renderer::EnvSunPolicy) ---
        //
        // The GL PMREM keeps the sun disc in strip 0 only and prefilters the
        // glossy/rough strips from a sun-clamped copy, then this renderer pushes
        // one shadowless DirectionalLight carrying the removed energy. Auto
        // stands down when the scene pushed a visible DirectionalLight of its
        // own, so the artist's sun keeps the shadow and the env stays sky-only.
        void setEnvSunPolicy(EnvSunPolicy policy) override;
        [[nodiscard]] EnvSunPolicy envSunPolicy() const override;
        [[nodiscard]] bool envSunFound() const override;
        [[nodiscard]] Vector3 envSunDirection() const override;
        [[nodiscard]] Vector3 envSunColor() const override;

        // --- Labels (see Renderer) ---

        void setObjectInstanceId(const Object3D& object, std::uint32_t instanceId) override;
        void setObjectClassId(const Object3D& object, std::uint32_t classId) override;

        // Draws the scene once more, every mesh by its own material's shader with
        // the label in place of the colour: what a cutout, a skin, the wind, a
        // clipping plane or a custom shader does to the picture it does to the
        // labels. A blended surface has the pixels its texture covers at least
        // half. The image has the size of the current viewport, one sample a
        // pixel, at its centre. Into the default framebuffer it goes through the
        // lens set on the renderer like the picture does, nearest sampled.
        //
        // Objects' onBeforeRender is not called, and the sea of an Ocean and the
        // animation stand as the last render() left them. A mesh with a
        // RawShaderMaterial is labelled by its bare geometry.
        bool readLabels(Object3D& scene, Camera& camera, LabelImage& out) override;
        // The same at a size of your choosing, without a lens: a camera on the
        // side, as helpers/CameraSensor renders one.
        bool readLabels(Object3D& scene, Camera& camera, int width, int height, LabelImage& out);

        // --- Additional GLRenderer-specific methods ---

        void getDrawingBufferSize(Vector2& target) const;

        void setDrawingBufferSize(const std::pair<int, int>& size, int pixelRatio);

        void getCurrentViewport(Vector4& target) const override;

        void getViewport(Vector4& target) const;

        void setViewport(const std::pair<int, int>& pos, const std::pair<int ,int>& size);

        void getScissor(Vector4& target);

        void setScissor(const std::pair<int, int>& pos, const std::pair<int, int>& size);

        [[nodiscard]] bool getScissorTest() const;

        void getClearColor(Color& target) const override;

        [[nodiscard]] float getClearAlpha() const override;

        void setClearAlpha(float clearAlpha) override;

        void clearColor() override;
        void clearDepth() override;
        void clearStencil() override;

        void renderBufferDirect(Camera* camera, Scene* scene, BufferGeometry* geometry, Material* material, Object3D* object, std::optional<GeometryGroup> group);

        [[nodiscard]] int getActiveCubeFace() const;

        [[nodiscard]] int getActiveMipmapLevel() const;

        void copyFramebufferToTexture(const Vector2& position, Texture& texture, int level = 0) override;

        void readPixels(const Vector2& position, const std::pair<int, int>& size, Format format, unsigned char* data);

        // Experimental threepp function
        void copyTextureToImage(Texture& texture) override;

        void setDepthMask(bool flag) override;

        void resetState();

        // Into the canvas, or the render target bound: over all of it, whatever
        // the viewport and scissor.
        void renderUi(const ui::DrawList& list, bool last = false) override;

        [[nodiscard]] const gl::GLInfo& info() const;

        void writeFramebuffer(const std::filesystem::path& filename) override;

        // --- Camera model (image space) ---
        //
        // The same image-space camera model as VulkanRenderer's final sensor
        // pass, with the same names, defaults, clamping and maths (the structs
        // and the rules live in cameras/SensorModel.hpp), so a script written
        // for one backend runs on the other. VulkanRenderer.hpp documents each
        // effect in full; what GL does differently:
        //
        //   * The stage processes the finished, display-referred frame (after
        //     tone mapping and the output encode), like Vulkan's. It applies to
        //     renders into the DEFAULT framebuffer only (no render target set,
        //     an EglContext's pbuffer included), and to the outermost render:
        //     RenderTarget renders, CameraSensor renders and an EffectComposer's
        //     intermediate passes are untouched.
        //   * The sensor frame is the current viewport rectangle, so a camera
        //     feed drawn into a sub-viewport gets its own lens and noise.
        //   * LensModel::Fisheye on a PerspectiveCamera is Vulkan's side-view
        //     rig (renderers/common/LensRig.hpp): the primary renders as the
        //     camera describes it (a pinhole with the fisheye's centre focal
        //     length, full resolution, no overscan) and up to four side views
        //     (right, left, down, up, each an off-axis frustum cropped to the
        //     directions it owns, in a display-referred render target) hold
        //     the field the primary cannot, so the lens sees past 90 degrees
        //     (up to 170 off axis); the pass resamples each output ray with
        //     Catmull-Rom. Each side view in use is one more scene render
        //     (1.7x to 2.5x the pixels of a plain frame for typical fisheyes);
        //     the shadow maps are rendered once per frame. setLensOverscan is
        //     ignored for the fisheye, as on Vulkan, and cameraIntrinsics()
        //     reports the camera's own pinhole.
        //   * No rolling shutter (GL has no motion vectors), and of the AOVs only the
        //     labels (readLabels).
        //   * No physical-camera exposure on GL: ISO gain is 1 and dark current
        //     integrates over Vulkan's default 1/125 s shutter.
        //   * An OrthographicCamera has no lens: only the noise applies to it,
        //     and cameraIntrinsics() keeps the last perspective camera's.
        //
        // Every effect is OFF by default; with all of them off a frame is
        // byte-identical to one rendered without this stage, at no cost.

        // The pinhole intrinsics of the last camera rendered into the default
        // framebuffer, in drawing-buffer pixels of the viewport it was
        // rendered into: origin top-left, pixel CENTRES on integers (OpenCV),
        // so a centred camera has cx = (width - 1) / 2. Zero-sized before the
        // first render. With an overscan set it still reports the OUTPUT
        // camera, the one you configured.
        [[nodiscard]] CameraIntrinsics cameraIntrinsics() const;

        void setLensDistortion(const LensDistortion& distortion);
        [[nodiscard]] LensDistortion lensDistortion() const;

        // Render the scene with the frustum widened by this factor (1..4) so
        // the lens has real geometry for the output corners. 1 (default) = off;
        // only meaningful with a Brown-Conrady lens: a fisheye ignores it (its
        // side views cover the field instead), as on Vulkan.
        void setLensOverscan(float factor);
        [[nodiscard]] float lensOverscan() const;

        void setSensorNoise(const SensorNoise& noise);
        [[nodiscard]] SensorNoise sensorNoise() const;
        // Restart the noise sequence (call on episode reset so two episodes
        // with the same seed produce the same frames).
        void resetSensorNoise();

        void setVignetting(const Vignetting& vignetting);
        [[nodiscard]] Vignetting vignetting() const;

        void setChromaticAberration(const ChromaticAberration& aberration);
        [[nodiscard]] ChromaticAberration chromaticAberration() const;

        void setLensSoftness(const LensSoftness& softness);
        [[nodiscard]] LensSoftness lensSoftness() const;

        ~GLRenderer() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_GLRENDERER_HPP
