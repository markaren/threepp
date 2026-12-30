// Vulkan deferred (RasterFirst) renderer + G-buffer AOV readback.
//
// Compiled unconditionally, but the body is active only when threepp is built
// with the Vulkan backend (THREEPP_PY_HAS_VULKAN, defined by python/CMakeLists
// when THREEPP_WITH_VULKAN is ON). Otherwise init_vulkan only sets HAS_VULKAN.
//
// The deferred renderer writes a full G-buffer every frame (world normals,
// optical flow, instance-segmentation ids, albedo, depth). Two readback paths:
//
//   * Visualisation (8-bit): render_aov / render_aovs go through the debug-
//     resolve compute pass (setHybridDebugView) → swapchain → readRGBPixels,
//     returning (H, W, 3) uint8 (normals as n*0.5+0.5, segmentation as per-id
//     hashed colour, albedo passthrough). Good for montages / eyeballing.
//
//   * Lossless (float / int): read_depth, read_normals_float, read_instance_ids,
//     read_motion and read_aovs_typed copy the native G-buffer attachment
//     straight to host memory via VulkanRenderer::readGBufferAOV — full-
//     precision depth (f32), world normals (f32), RECOVERABLE integer instance
//     ids (u32, no hashing) and metric motion (f32). This is the material an ML
//     / sensor pipeline actually trains on.
#include "bindings.hpp"
#include "bind_sensor_camera.hpp"

#ifdef THREEPP_PY_HAS_VULKAN

// functional.h is here for enable_vertex_interop's per-frame callback — the
// first callback this file binds. It is deliberately the std::function caster
// rather than the manual py::function + py::gil_scoped_acquire idiom used in
// bind_physx.cpp: pybind11's func_handle re-acquires the GIL on BOTH invoke and
// destruction, and both matter here. PyVulkanRenderer::render releases the GIL
// for the whole frame, the callback fires inside it, and the renderer may also
// DROP the callback from inside that same frame (a topology change disables
// interop mid-ensureSceneBuilt) — which destroys the std::function with the GIL
// released.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "threepp/cameras/Camera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/objects/Plot.hpp"
#include "threepp/helpers/PathTracedLidarSensor.hpp"
#include "threepp/helpers/SonarSensor.hpp"
#include "threepp/helpers/ImagingSonar.hpp"
#include "threepp/helpers/MarineRadar.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/Downwash.hpp"
#include "threepp/renderers/vulkan/ExitPolicy.hpp"
#include "threepp/renderers/vulkan/NoContraction.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/utils/Log.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace py = pybind11;// the threepp_py::py alias isn't visible in the anon namespace below
using namespace threepp;

namespace {

#ifdef THREEPP_PY_HAS_FSR
    constexpr bool kHasFsr = true;
#else
    constexpr bool kHasFsr = false;
#endif
#ifdef THREEPP_PY_HAS_DLSS
    constexpr bool kHasDlss = true;
#else
    constexpr bool kHasDlss = false;
#endif

    // The Python renderer properties' own messages.
    constinit threepp::log::Category kLogRenderer{"python.renderer"};

    // `renderer.fsr = True` / `renderer.dlss = True` while the upscaler is not
    // available stays a no-op (scripts set them opportunistically), but says
    // why once per property per process instead of silently running the TAA.
    void warn_upscaler_unavailable(const char* prop, bool compiledIn) {
        static bool warnedFsr = false;
        static bool warnedDlss = false;
        const bool isFsr = std::strcmp(prop, "fsr") == 0;
        bool& warned = isFsr ? warnedFsr : warnedDlss;
        if (warned) return;
        warned = true;
        if (!compiledIn) {
            THREEPP_LOGF(kLogRenderer, Warn,
                         "renderer.%s = True ignored: not compiled into this build "
                         "(threepp.%s is False); the built-in TAA upscaler runs.",
                         prop, isFsr ? "HAS_FSR" : "HAS_DLSS");
        } else if (isFsr) {
            THREEPP_LOG(kLogRenderer, Warn)
                    << "renderer.fsr = True ignored: compiled in, but this renderer has no FSR "
                       "context (amd_fidelityfx_vk.dll missing, the GPU/driver refused it, or it was "
                       "skipped at init while DLSS held the upscaler); fsr_available is False.";
        } else {
            THREEPP_LOG(kLogRenderer, Warn)
                    << "renderer.dlss = True ignored: compiled in, but NGX created no DLSS "
                       "feature (nvngx_dlss.dll missing, or a non-RTX GPU / driver refused it); "
                       "dlss_available is False.";
        }
    }

    // Is the Vulkan LOADER present at runtime? The two platforms differ:
    //
    //   Windows: the wheel links vulkan-1.dll with /DELAYLOAD (python/CMakeLists),
    //   so `import threepp` succeeds on machines with no Vulkan runtime — but the
    //   first delay-loaded call on such a machine raises a structured exception,
    //   not a C++ one, which no Python except can catch. This probe is what turns
    //   that crash into the clean RuntimeError below.
    //
    //   Linux: the loader is a normal link dependency; auditwheel vendors
    //   libvulkan.so.1 into the wheel, so if the module imported, the loader is
    //   loaded. Present by construction — a machine without a GPU/ICD then fails
    //   at VulkanContext creation with a catchable std::runtime_error
    //   ("no Vulkan-capable GPU found"), which pybind surfaces as RuntimeError.
    bool vulkan_loader_present() {
#ifdef _WIN32
        return ::LoadLibraryW(L"vulkan-1.dll") != nullptr;
#else
        return true;
#endif
    }

    // Is the interpreter shutting down? CPython made Py_IsFinalizing public in
    // 3.13; 3.10 to 3.12 export the same function as _Py_IsFinalizing, and the
    // wheels are built for all five.
    bool interpreter_finalizing() {
#if PY_VERSION_HEX >= 0x030D0000
        return Py_IsFinalizing() != 0;
#else
        return _Py_IsFinalizing() != 0;
#endif
    }

    // IEEE-754 half (binary16) -> float32. The G-buffer normal/motion attachments
    // are R16G16B16A16_SFLOAT; the native AOV readback returns their raw bytes, so
    // we decode the halves host-side (numpy has no lossless half decode we can rely
    // on across versions). Handles subnormals, inf and NaN.
    inline float half_to_float(uint16_t hbits) {
        const uint32_t sign = static_cast<uint32_t>(hbits & 0x8000u) << 16;
        const uint32_t exp  = (hbits & 0x7C00u) >> 10;
        const uint32_t mant = (hbits & 0x03FFu);
        uint32_t bits;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign;// signed zero
            } else {
                // Subnormal: normalize into a float32 normal.
                int e    = 0;
                uint32_t m = mant;
                while ((m & 0x0400u) == 0u) { m <<= 1; ++e; }
                m &= 0x03FFu;
                bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (m << 13);
            }
        } else if (exp == 0x1Fu) {
            bits = sign | 0x7F800000u | (mant << 13);// inf / NaN
        } else {
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    // AOV name -> setHybridDebugView code. 0 = the shaded RGB output (Off).
    int aov_code(const std::string& aov) {
        if (aov == "rgb" || aov == "shaded" || aov == "color") return 0;
        if (aov == "normals" || aov == "normal") return 1;
        if (aov == "motion" || aov == "flow") return 2;
        if (aov == "segmentation" || aov == "seg" || aov == "ids") return 3;
        if (aov == "albedo") return 4;
        throw std::invalid_argument(
                "unknown AOV '" + aov + "' — use one of: rgb, normals, segmentation, albedo, motion");
    }

    // VulkanRenderer::LightingView names, in enum order (lighting_view property).
    const std::array<const char*, 8>& lighting_view_names() {
        static const std::array<const char*, 8> names = {"final", "direct_unshadowed", "direct_temporal", "direct",
                                                         "indirect_temporal", "indirect", "reflections",
                                                         "final_temporal"};
        return names;
    }

    // Python-facing facade over VulkanRenderer that hides the deferred
    // frame-model: submit+present is deferred to the canvas frame-end callback,
    // so outside the canvas loop a frame is driven through animateOnce() (not
    // render() directly). One call draws one frame, in and out of the loop: a
    // caller that steps a scene gets one picture, one set of motion vectors and
    // one tick of the clock per step, and one that wants a still to settle
    // (TAA, denoiser, probe GI) renders it as many times as it wants.
    class PyVulkanRenderer {
    public:
        explicit PyVulkanRenderer(Canvas& canvas)
            : canvas_(canvas), renderer_(canvas) {
            // An OrthographicCamera handed to render / save_frame / render_aov is
            // a 3D view here (a top-down map, a BEV label, an orthophoto), so it
            // takes the deferred path like a perspective camera. The C++ default
            // (off) reads it as a 2D HUD instead: unlit fills in scene order with
            // no depth test and no background texture, which draws a ground plane added
            // after a box straight over the box. The HUD pattern this default
            // protects cannot occur here anyway: outside canvas.animate each
            // render() runs its own frames, so a second ortho render() never
            // lands on an open frame. Inside canvas.animate it still does, and
            // stays overlay-only whatever this says.
            renderer_.setOrthographicSceneRendering(true);
        }

        void render(Object3D& scene, Camera& camera) {
            // Works in both usage models:
            //  - inside canvas.animate(...): the canvas loop already owns
            //    submit/present, so just record this frame (draw_frame would nest
            //    animateOnce and run whole frames inside the displayed one);
            //  - standalone/headless: there is no outer loop, so we drive the
            //    deferred frame-model ourselves.
            if (canvas_.isInsideAnimateLoop()) {
                // GIL released for the GPU frame. Python callbacks reachable
                // from inside (window-resize etc.) arrive through pybind11's
                // functional caster, which re-acquires per invocation.
                py::gil_scoped_release release;
                renderer_.render(scene, camera);
            } else {
                // Here every render() is a whole frame of its own, so this one
                // would replace the picture it is meant to be drawn over.
                if (!renderer_.autoClear) {
                    throw std::runtime_error("VulkanRenderer.render with auto_clear = False draws onto an open frame: make both "
                                             "render() calls inside canvas.animate or canvas.animate_once. For text, a "
                                             "TextOverlay in the scene needs no second render()");
                }
                draw_frame(scene, camera);// releases the GIL itself
            }
        }
        bool auto_clear() const { return renderer_.autoClear; }
        void set_auto_clear(bool clear) { renderer_.autoClear = clear; }

        // read_pixels(deferred=True) / flush_pixels(): None when nothing was queued before.
        using PyPixels = py::typing::Optional<py::array_t<uint8_t>>;
        PyPixels read_pixels(bool deferred) {
            if (!deferred) return PyPixels(to_numpy(read_rgb_released()));
            return deferred_pixels([this] { return renderer_.readRGBPixelsDeferred(); });
        }
        bool arm_primary_capture(int width, int height) { return renderer_.armPrimaryCapture(width, height, false); }
        PyPixels flush_pixels() {
            return deferred_pixels([this] { return renderer_.flushDeferredRGBPixels(); });
        }
        PyPixels take_primary_capture() {
            return deferred_pixels([this] {
                auto frame = renderer_.takePrimaryCapture();
                return VulkanRenderer::Pixels{std::move(frame.rgb), frame.width, frame.height};
            });
        }

        // Scene-only swapchain capture: the post-TAA / pre-overlay frame, WITHOUT
        // any sprite / ImGui overlays composited on top — what sensor pipelines
        // need to avoid feeding their own overlay back in. Reuses to_numpy →
        // (H, W, 3) uint8. Enable once, then read after a render(); the per-frame
        // copy costs only while enabled.
        void set_scene_capture(bool enabled) { renderer_.setSceneCaptureEnabled(enabled); }
        bool scene_capture() const { return renderer_.sceneCaptureEnabled(); }
        py::array_t<uint8_t> read_scene_pixels() { return to_numpy(read_scene_rgb_released()); }

        // ── Multi-view: N cameras per frame ─────────────────────────────
        // Every render() produces the primary AND every added view from ONE
        // scene build, in a single submission — N viewpoints of the SAME
        // simulated instant, which N render() calls can never give. Views are
        // PERSISTENT: addView drains the device and allocates a full deferred
        // chain, so add once and render every frame, never add/remove per frame.
        uint32_t add_view(Camera& camera, int width, int height) {
            py::gil_scoped_release release;// device-idle + allocation
            return renderer_.addView(camera, width, height);
        }
        bool remove_view(uint32_t handle) {
            py::gil_scoped_release release;
            return renderer_.removeView(handle);
        }
        bool set_view_camera(uint32_t handle, Camera& camera) {
            return renderer_.setViewCamera(handle, camera);
        }
        bool set_view_display_rect(uint32_t handle, int x, int y, int w, int h) {
            return renderer_.setViewDisplayRect(handle, x, y, w, h);
        }
        bool hide_view(uint32_t handle) { return renderer_.hideView(handle); }
        bool set_view_paused(uint32_t handle, bool paused) { return renderer_.setViewPaused(handle, paused); }

        // (w, h) as passed to add_view, or None for an unknown handle.
        py::object view_size(uint32_t handle) const {
            int w = 0, h = 0;
            if (!renderer_.viewSize(handle, w, h)) return py::none();
            return py::make_tuple(w, h);
        }

        PyPixels read_view_rgb_pixels(uint32_t handle, bool deferred) {
            if (deferred) {
                return deferred_pixels([this, handle] {
                    auto frame = renderer_.readViewDeferred(handle);
                    return VulkanRenderer::Pixels{std::move(frame.rgb), frame.width, frame.height};
                });
            }
            int w = 0, h = 0;
            if (!renderer_.viewSize(handle, w, h) || w <= 0 || h <= 0) {
                return PyPixels(py::array_t<uint8_t>({py::ssize_t(0), py::ssize_t(0), py::ssize_t(3)}));
            }
            std::vector<unsigned char> px;
            {
                py::gil_scoped_release release;// vkDeviceWaitIdle + staging copy
                px = renderer_.readViewRGBPixels(handle);
            }
            const size_t want = static_cast<size_t>(w) * h * 3;
            // The renderer returns nothing for a view it cannot read; zeros would pass for
            // a black frame.
            if (px.size() < want) {
                throw std::runtime_error(
                        "VulkanRenderer.read_view_rgb_pixels: the readback returned " + std::to_string(px.size()) +
                        " bytes for a " + std::to_string(w) + "x" + std::to_string(h) + " view (" +
                        std::to_string(want) + " expected)");
            }
            py::array_t<uint8_t> arr({static_cast<py::ssize_t>(h),
                                      static_cast<py::ssize_t>(w),
                                      static_cast<py::ssize_t>(3)});
            std::memcpy(arr.mutable_data(), px.data(), want);
            return PyPixels(arr);
        }

        // Viewport / scissor (forwarded to the native renderer; (x,y,w,h) overload).
        void set_viewport(int x, int y, int w, int h) { renderer_.setViewport(x, y, w, h); }
        void set_scissor(int x, int y, int w, int h) { renderer_.setScissor(x, y, w, h); }
        void set_scissor_test(bool enabled) { renderer_.setScissorTest(enabled); }

        // ── Native G-buffer AOV readback (lossless float / int) ──────────
        // These decode the *last rendered frame's* G-buffer attachment straight
        // from its native GPU format via VulkanRenderer::readGBufferAOV — no
        // 8-bit swapchain round-trip, no id hashing. The *_last() helpers assume a
        // frame is already on screen (call render()/drive first); the public
        // read_* wrappers below drive a frame themselves for one-shot use.

        // Each AOV is a pure decode over the fetched attachment bytes, shared
        // by the single *_last() fetches and the batched read_aovs_typed —
        // decodes run with the GIL held; only the fetch releases it.

        // Depth (H, W) float32: the PLANAR view-space depth of each pixel, its
        // distance along the camera's viewing axis in scene units (the reverse-Z
        // NDC value linearised with the camera's near and far: hyperbolic under
        // a perspective projection, linear under an orthographic one; see
        // VulkanRenderer::decodeDepthAOV), not the length of the pixel's ray; a
        // fronto-parallel wall reads one value across the whole frame.
        // Background (cleared to the far plane) reads as `far`. Full 32-bit
        // precision from the D32 depth buffer (the old path quantized to 24 bits).
        static py::array_t<float> decode_depth(const std::vector<uint8_t>& raw, int w, int h,
                                               const Camera& camera) {
            if (raw.empty() || w <= 0 || h <= 0) {
                // ShapeContainer spelled out: a braced {0, 0} is ambiguous to
                // gcc-14 (constant zeros also convert toward the buffer_info /
                // pointer overloads); non-zero shapes like {n, 7} are not.
                return py::array_t<float>(py::array::ShapeContainer{0, 0});
            }
            py::array_t<float> arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)});
            VulkanRenderer::decodeDepthAOV(reinterpret_cast<const float*>(raw.data()),// D32_SFLOAT
                                           static_cast<size_t>(w) * h, camera, arr.mutable_data());
            return arr;
        }

        py::array_t<float> depth_last(Camera& camera) {
            std::vector<uint8_t> raw;
            int w = 0, h = 0, bpp = 0;
            if (!read_aov_released(VulkanRenderer::GBufferAOV::Depth, raw, w, h, bpp)) w = h = 0;
            return decode_depth(raw, w, h, camera);
        }

        // World-space unit normals (H, W, 3) float32, components in [-1, 1].
        static py::array_t<float> decode_normals(const std::vector<uint8_t>& raw, int w, int h) {
            if (raw.empty() || w <= 0 || h <= 0) {
                return py::array_t<float>({py::ssize_t(0), py::ssize_t(0), py::ssize_t(3)});
            }
            py::array_t<float> arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w), py::ssize_t(3)});
            auto* dst     = arr.mutable_data();
            const auto* s = reinterpret_cast<const uint16_t*>(raw.data());// RGBA16F, xyz = n*0.5+0.5
            const size_t px = static_cast<size_t>(w) * h;
            for (size_t i = 0; i < px; ++i)
                for (int c = 0; c < 3; ++c)
                    dst[i * 3 + c] = half_to_float(s[i * 4 + c]) * 2.f - 1.f;
            return arr;
        }

        py::array_t<float> normals_last() {
            std::vector<uint8_t> raw;
            int w = 0, h = 0, bpp = 0;
            if (!read_aov_released(VulkanRenderer::GBufferAOV::Normal, raw, w, h, bpp)) w = h = 0;
            return decode_normals(raw, w, h);
        }

        // Stable, recoverable integer instance ids (H, W) uint32. 0 = sky / no
        // hit; otherwise a per-object id that persists across frames (outIds.y).
        // No hashing, no collisions. Assign specific ids with set_instance_id.
        static py::array_t<uint32_t> decode_ids(const std::vector<uint8_t>& raw, int w, int h) {
            if (raw.empty() || w <= 0 || h <= 0) {
                return py::array_t<uint32_t>(py::array::ShapeContainer{0, 0});// see decode_depth
            }
            py::array_t<uint32_t> arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)});
            auto* dst     = arr.mutable_data();
            const auto* s = reinterpret_cast<const uint32_t*>(raw.data());// RGBA32_UINT, .y = stable id
            const size_t px = static_cast<size_t>(w) * h;
            for (size_t i = 0; i < px; ++i) dst[i] = s[i * 4 + 1];
            return arr;
        }

        py::array_t<uint32_t> ids_last() {
            std::vector<uint8_t> raw;
            int w = 0, h = 0, bpp = 0;
            if (!read_aov_released(VulkanRenderer::GBufferAOV::Ids, raw, w, h, bpp)) w = h = 0;
            return decode_ids(raw, w, h);
        }

        // Semantic class ids (H, W) uint32 from outIds.z bits 8..15. 0 = unset;
        // tag objects with set_class_id. Gives semantic segmentation alongside
        // the instance ids above, from the same G-buffer read.
        static py::array_t<uint32_t> decode_class(const std::vector<uint8_t>& raw, int w, int h) {
            if (raw.empty() || w <= 0 || h <= 0) {
                return py::array_t<uint32_t>(py::array::ShapeContainer{0, 0});// see decode_depth
            }
            py::array_t<uint32_t> arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)});
            auto* dst     = arr.mutable_data();
            const auto* s = reinterpret_cast<const uint32_t*>(raw.data());// RGBA32_UINT, .z = flags|class
            const size_t px = static_cast<size_t>(w) * h;
            for (size_t i = 0; i < px; ++i) dst[i] = (s[i * 4 + 2] >> 8) & 0xFFu;
            return arr;
        }

        py::array_t<uint32_t> class_last() {
            std::vector<uint8_t> raw;
            int w = 0, h = 0, bpp = 0;
            if (!read_aov_released(VulkanRenderer::GBufferAOV::Ids, raw, w, h, bpp)) w = h = 0;
            return decode_class(raw, w, h);
        }

        // Screen-space motion vectors (H, W, 2) float32, in PIXELS: where each
        // surface was last frame minus where it is now (prev - curr). +x is
        // rightward, +y down the rows. The attachment holds an NDC delta from
        // before the raster's y flip, whose y is up.
        static py::array_t<float> decode_motion(const std::vector<uint8_t>& raw, int w, int h) {
            if (raw.empty() || w <= 0 || h <= 0) {
                return py::array_t<float>({py::ssize_t(0), py::ssize_t(0), py::ssize_t(2)});
            }
            py::array_t<float> arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w), py::ssize_t(2)});
            auto* dst     = arr.mutable_data();
            const auto* s = reinterpret_cast<const uint16_t*>(raw.data());// RGBA16F, .xy = NDC delta
            const float sx = 0.5f * static_cast<float>(w);
            const float sy = -0.5f * static_cast<float>(h);
            const size_t px = static_cast<size_t>(w) * h;
            for (size_t i = 0; i < px; ++i) {
                dst[i * 2 + 0] = half_to_float(s[i * 4 + 0]) * sx;// NDC delta → pixels
                dst[i * 2 + 1] = half_to_float(s[i * 4 + 1]) * sy;
            }
            return arr;
        }

        py::array_t<float> motion_last() {
            std::vector<uint8_t> raw;
            int w = 0, h = 0, bpp = 0;
            if (!read_aov_released(VulkanRenderer::GBufferAOV::Motion, raw, w, h, bpp)) w = h = 0;
            return decode_motion(raw, w, h);
        }

        // Linear base colour + metalness (H, W, 4) uint8: rgb = linear albedo,
        // a = metalness. Native G-buffer read (no debug-blit re-render).
        static py::array_t<uint8_t> decode_albedo(const std::vector<uint8_t>& raw, int w, int h) {
            if (raw.empty() || w <= 0 || h <= 0) {
                return py::array_t<uint8_t>({py::ssize_t(0), py::ssize_t(0), py::ssize_t(4)});
            }
            py::array_t<uint8_t> arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w), py::ssize_t(4)});
            std::memcpy(arr.mutable_data(), raw.data(), raw.size());// RGBA8, tightly packed
            return arr;
        }

        py::array_t<float> read_depth(Object3D& scene, Camera& camera) {
            draw_frame(scene, camera);
            return depth_last(camera);
        }
        py::array_t<float> read_normals_float(Object3D& scene, Camera& camera) {
            draw_frame(scene, camera);
            return normals_last();
        }
        py::array_t<uint32_t> read_instance_ids(Object3D& scene, Camera& camera) {
            draw_frame(scene, camera);
            return ids_last();
        }
        py::array_t<uint32_t> read_class_ids(Object3D& scene, Camera& camera) {
            draw_frame(scene, camera);
            return class_last();
        }
        py::array_t<float> read_motion(Object3D& scene, Camera& camera) {
            draw_frame(scene, camera);
            return motion_last();
        }

        // ── Frame zero-copy interop (Vulkan -> CUDA), "frames out" ───────
        // Names, not the enum, at the boundary: every other AOV entry point
        // here takes a string ("depth", "albedo", ...) and the enum is bound
        // beside them for callers who prefer it. Both are accepted.
        static bool parse_frame_channel(const py::handle& h,
                                        VulkanRenderer::FrameChannel& out) {
            using FC = VulkanRenderer::FrameChannel;
            if (py::isinstance<FC>(h)) {
                out = h.cast<FC>();
                return true;
            }
            const auto n = h.cast<std::string>();
            if (n == "color") { out = FC::Color; return true; }
            if (n == "depth") { out = FC::Depth; return true; }
            if (n == "normal" || n == "normals") { out = FC::Normal; return true; }
            if (n == "motion" || n == "flow") { out = FC::Motion; return true; }
            if (n == "ids" || n == "instance_ids" || n == "segmentation") { out = FC::Ids; return true; }
            if (n == "albedo") { out = FC::Albedo; return true; }
            if (n == "splat_depth" || n == "splatdepth") { out = FC::SplatDepth; return true; }
            throw std::invalid_argument("unknown frame interop channel '" + n +
                                        "' (color/depth/normal/motion/ids/albedo/splat_depth)");
        }
        static const char* frame_channel_name(VulkanRenderer::FrameChannel c) {
            using FC = VulkanRenderer::FrameChannel;
            switch (c) {
                case FC::Color: return "color";
                case FC::Depth: return "depth";
                case FC::Normal: return "normal";
                case FC::Motion: return "motion";
                case FC::Ids: return "ids";
                case FC::Albedo: return "albedo";
                case FC::SplatDepth: return "splat_depth";
            }
            return "?";
        }

        py::list enable_frame_interop(uint32_t view, const py::iterable& channels) {
            std::vector<VulkanRenderer::FrameChannel> wanted;
            for (const auto& item : channels) {
                VulkanRenderer::FrameChannel c{};
                if (parse_frame_channel(item, c)) wanted.push_back(c);
            }
            std::vector<VulkanRenderer::FrameInteropExport> got;
            if (!wanted.empty()) {
                py::gil_scoped_release release;// allocation + a possible drain
                got = renderer_.enableFrameInterop(view, wanted);
            }
            py::list out;
            for (const auto& e : got) {
                py::dict d;
                d["channel"]         = frame_channel_name(e.channel);
                d["handle"]          = reinterpret_cast<uintptr_t>(e.osHandle);
                d["size_bytes"]      = e.sizeBytes;
                d["width"]           = e.width;
                d["height"]          = e.height;
                d["bytes_per_pixel"] = e.bytesPerPixel;
                d["bgra"]            = e.bgra;
                out.append(std::move(d));
            }
            return out;
        }
        void disable_frame_interop(uint32_t view) {
            py::gil_scoped_release release;// device drain
            renderer_.disableFrameInterop(view);
        }
        bool sync_frame_interop() {
            py::gil_scoped_release release;// one fence wait
            return renderer_.syncFrameInterop();
        }
        bool frame_interop_active(uint32_t view) const {
            return renderer_.frameInteropActive(view);
        }

        // The raw bytes of one G-buffer attachment of the last rendered frame,
        // as (H, W, bytes_per_pixel) uint8 — no decode, no lens warp applied by
        // the caller's side. This is the host readback the frame-interop path
        // is checked byte-for-byte against; the decoded read_depth /
        // read_instance_ids helpers above are what applications use.
        py::object read_gbuffer_aov_raw(const std::string& name, uint32_t view) {
            using AOV = VulkanRenderer::GBufferAOV;
            AOV aov{};
            if (name == "depth") aov = AOV::Depth;
            else if (name == "normal" || name == "normals") aov = AOV::Normal;
            else if (name == "motion" || name == "flow") aov = AOV::Motion;
            else if (name == "ids" || name == "instance_ids" || name == "segmentation") aov = AOV::Ids;
            else if (name == "albedo") aov = AOV::Albedo;
            else if (name == "splat_depth" || name == "splatdepth") aov = AOV::SplatDepth;
            else throw std::invalid_argument("unknown AOV '" + name + "'");

            std::vector<VulkanRenderer::AOVReadback> got;
            {
                py::gil_scoped_release release;// device wait + staging copy
                (void) renderer_.readViewGBufferAOVs(view, {aov}, got);
            }
            if (got.empty()) return py::none();
            const auto& r = got.front();
            py::array_t<uint8_t> arr({static_cast<py::ssize_t>(r.height),
                                      static_cast<py::ssize_t>(r.width),
                                      static_cast<py::ssize_t>(r.bytesPerPixel)});
            std::memcpy(arr.mutable_data(), r.data.data(), r.data.size());
            return std::move(arr);
        }

        // Label assignment for the segmentation AOVs. instance id overrides the
        // auto-assigned stable id (outIds.y); class id (0..255) tags the object
        // for semantic segmentation (outIds.z). Take effect on the next render.
        void set_instance_id(Object3D& obj, uint32_t id) { renderer_.setObjectInstanceId(obj, id); }
        void set_class_id(Object3D& obj, uint32_t cls) { renderer_.setObjectClassId(obj, cls); }

        // Render ONCE, then read every requested AOV from that same frame, each
        // as its natural numpy dtype: depth (H,W) f32 · normals (H,W,3) f32 ·
        // instance_ids (H,W) u32 · motion (H,W,2) f32 · rgb/segmentation/albedo
        // (H,W,3) u8. The efficient multi-AOV entry point for dataset generation.
        py::dict read_aovs_typed(Object3D& scene, Camera& camera,
                                 const std::vector<std::string>& aovs) {
            draw_frame(scene, camera);

            // Map the requested names onto the attachments they need —
            // instance_ids and class_ids decode the SAME Ids read — and fetch
            // every needed attachment from the same frame in one batched call:
            // one device wait, one submit, one staging buffer, instead of a
            // full drain per AOV.
            using AOV     = VulkanRenderer::GBufferAOV;
            auto requested = [&](std::initializer_list<const char*> names) {
                for (const auto& n : aovs)
                    for (const char* c : names)
                        if (n == c) return true;
                return false;
            };
            std::vector<AOV> wanted;
            if (requested({"depth"})) wanted.push_back(AOV::Depth);
            if (requested({"normals", "normal"})) wanted.push_back(AOV::Normal);
            if (requested({"instance_ids", "ids", "segmentation",
                           "class_ids", "class", "semantic"})) wanted.push_back(AOV::Ids);
            if (requested({"motion", "flow"})) wanted.push_back(AOV::Motion);
            if (requested({"albedo"})) wanted.push_back(AOV::Albedo);

            std::vector<VulkanRenderer::AOVReadback> got;
            if (!wanted.empty()) {
                py::gil_scoped_release release;// one wait for the whole batch
                (void) renderer_.readGBufferAOVs(wanted, got);
            }
            const auto find = [&](AOV a) -> const VulkanRenderer::AOVReadback* {
                for (const auto& r : got)
                    if (r.aov == a) return &r;
                return nullptr;
            };
            // A missing entry decodes from an empty buffer, which yields the
            // same empty-shaped arrays the *_last() fetch failures return.
            static const std::vector<uint8_t> kEmpty;

            py::dict out;
            for (const auto& name : aovs) {
                if (name == "depth") {
                    const auto* r      = find(AOV::Depth);
                    out[py::str(name)] = decode_depth(r ? r->data : kEmpty, r ? r->width : 0,
                                                      r ? r->height : 0, camera);
                } else if (name == "normals" || name == "normal") {
                    const auto* r      = find(AOV::Normal);
                    out[py::str(name)] = decode_normals(r ? r->data : kEmpty, r ? r->width : 0,
                                                        r ? r->height : 0);
                } else if (name == "instance_ids" || name == "ids" || name == "segmentation") {
                    const auto* r      = find(AOV::Ids);
                    out[py::str(name)] = decode_ids(r ? r->data : kEmpty, r ? r->width : 0,
                                                    r ? r->height : 0);
                } else if (name == "class_ids" || name == "class" || name == "semantic") {
                    const auto* r      = find(AOV::Ids);
                    out[py::str(name)] = decode_class(r ? r->data : kEmpty, r ? r->width : 0,
                                                      r ? r->height : 0);
                } else if (name == "motion" || name == "flow") {
                    const auto* r      = find(AOV::Motion);
                    out[py::str(name)] = decode_motion(r ? r->data : kEmpty, r ? r->width : 0,
                                                       r ? r->height : 0);
                } else if (name == "rgb" || name == "shaded" || name == "color") {
                    out[py::str(name)] = to_numpy(read_rgb_released());
                } else if (name == "albedo") {
                    const auto* r      = find(AOV::Albedo);
                    out[py::str(name)] = decode_albedo(r ? r->data : kEmpty, r ? r->width : 0,
                                                       r ? r->height : 0);
                } else {
                    throw std::invalid_argument("unknown typed AOV '" + name +
                            "' — use: depth, normals, instance_ids, class_ids, motion, rgb, albedo");
                }
            }
            return out;
        }

        py::array_t<uint8_t> render_aov(Object3D& scene, Camera& camera, const std::string& aov) {
            const int code = aov_code(aov);
            renderer_.setHybridDebugView(code);
            draw_frame(scene, camera);
            auto arr = to_numpy(read_rgb_released());
            renderer_.setHybridDebugView(0);// leave the renderer in shaded mode
            return arr;
        }

        // Render once per requested AOV and return {name: (H,W,3) uint8}.
        py::dict render_aovs(Object3D& scene, Camera& camera, const std::vector<std::string>& aovs) {
            py::dict out;
            for (const auto& aov : aovs) out[py::str(aov)] = render_aov(scene, camera, aov);
            return out;
        }

        void save_frame(Object3D& scene, Camera& camera, const std::filesystem::path& path) {
            // Read back after the frame has ended, like every other capture
            // here: render() only records, and the pixels exist once the
            // frame-end callback has submitted it.
            canvas_.animateOnce([&] { renderer_.render(scene, camera); });
            renderer_.writeFramebuffer(path);
        }

        void set_clear_color(const Color& c, float alpha) { renderer_.setClearColor(c, alpha); }

        // Accepted for GLRenderer API parity. The Vulkan backend's analytic
        // lights cast ray-traced shadows unconditionally (there is no shadow-map
        // pass to toggle), so this flag is stored but has no rendering effect —
        // it just lets GL-targeted code run unchanged on Vulkan.
        bool shadow_map_enabled() const { return shadowMapEnabled_; }
        void set_shadow_map_enabled(bool v) { shadowMapEnabled_ = v; }

        void set_size(int w, int h) { renderer_.setSize({w, h}); }

        std::pair<int, int> size() const {
            const auto s = renderer_.framebufferSize();
            return {s.width(), s.height()};
        }

        // Underlying threepp renderer — used to attach the ImGui Vulkan overlay.
        VulkanRenderer& native() { return renderer_; }

        // Whether a canvas frame is open, which a second, overlay render() needs.
        bool inside_frame() const { return canvas_.isInsideAnimateLoop(); }

        // A renderer that dies with the interpreter leaves its device to the
        // OS. vkDestroyDevice would otherwise block ~20 s on Windows/NVIDIA
        // for a driver cache write it then abandons (ExitPolicy.hpp); nothing
        // after interpreter finalization needs the device. The flag is
        // process-wide, so once finalization has begun every context torn
        // down after this one skips the destroy as well, which is what
        // finalization order would do anyway. `del renderer` mid-script still
        // destroys properly.
        ~PyVulkanRenderer() {
            if (interpreter_finalizing()) vulkan::setProcessExiting(true);
        }

    private:
        void draw_frame(Object3D& scene, Camera& camera) {
            // A full GPU frame — see the GIL policy on the leaf helpers below.
            py::gil_scoped_release release;
            canvas_.animateOnce([&] { renderer_.render(scene, camera); });
        }

        // ── GIL policy ──────────────────────────────────────────────────
        // Every def that stalls on the GPU (render, device-idle readbacks)
        // releases the GIL for the stall, so torch inference, dataset writers
        // and ROS spinners on other Python threads keep running. The release
        // lives ONLY in these leaf helpers (and draw_frame/render above):
        // pybind11's gil_scoped_release must not nest, so callers hold the
        // GIL and never wrap them again. numpy arrays are always built with
        // the GIL held.
        bool read_aov_released(VulkanRenderer::GBufferAOV aov,
                               std::vector<uint8_t>& raw, int& w, int& h, int& bpp) {
            py::gil_scoped_release release;// vkDeviceWaitIdle + staging copy
            return renderer_.readGBufferAOV(aov, raw, w, h, bpp);
        }
        std::vector<unsigned char> read_rgb_released() {
            py::gil_scoped_release release;
            return renderer_.readRGBPixels();
        }
        std::vector<unsigned char> read_scene_rgb_released() {
            py::gil_scoped_release release;
            return renderer_.readSceneRGBPixels();
        }

        // The array takes the picture's own memory: no copy with the GIL held.
        template<class Read>
        static PyPixels deferred_pixels(Read&& read) {
            auto px = std::make_unique<VulkanRenderer::Pixels>();
            {
                py::gil_scoped_release release;// one fence wait + the conversion
                *px = read();
            }
            if (px->rgb.empty()) return PyPixels(py::none());
            auto* p = px.get();
            py::capsule owner(p, [](void* o) { delete static_cast<VulkanRenderer::Pixels*>(o); });
            px.release();
            return PyPixels(py::array_t<uint8_t>({static_cast<py::ssize_t>(p->height), static_cast<py::ssize_t>(p->width),
                                                  static_cast<py::ssize_t>(3)},
                                                 p->rgb.data(), owner));
        }

        py::array_t<uint8_t> to_numpy(const std::vector<unsigned char>& px) {
            const auto s = renderer_.framebufferSize();
            const int w = s.width(), h = s.height();
            py::array_t<uint8_t> arr({static_cast<py::ssize_t>(h),
                                      static_cast<py::ssize_t>(w),
                                      static_cast<py::ssize_t>(3)});
            const size_t pxCount = static_cast<size_t>(w) * h;
            const size_t ch = pxCount ? px.size() / pxCount : 3;// 3 (RGB) or 4 (RGBA)
            // Anything else (an empty readback above all: read_scene_pixels with
            // scene_capture off, or a read before the first render()) would hand
            // back the array uninitialised.
            if (ch != 3 && ch != 4) {
                throw std::runtime_error(
                        "VulkanRenderer: the readback returned " + std::to_string(px.size()) + " bytes for a " +
                        std::to_string(w) + "x" + std::to_string(h) +
                        " frame (render() first; read_scene_pixels also needs scene_capture = True)");
            }
            auto* dst = arr.mutable_data();
            if (ch == 3) {
                // readRGBPixels hands back tightly packed RGB, so the channel
                // pick below would be byte-for-byte a memcpy — do the memcpy.
                std::memcpy(dst, px.data(), pxCount * 3);
            } else {
                for (size_t i = 0; i < pxCount; ++i) {
                    dst[i * 3 + 0] = px[i * 4 + 0];
                    dst[i * 3 + 1] = px[i * 4 + 1];
                    dst[i * 3 + 2] = px[i * 4 + 2];
                }
            }
            return arr;
        }

        Canvas& canvas_;
        VulkanRenderer renderer_;
        bool shadowMapEnabled_ = true;// no-op parity flag (Vulkan shadows are always on)
    };

}// namespace

namespace threepp_py {

    void init_vulkan(py::module_& m) {
        // Channels of the zero-copy frames-out path. enable_frame_interop also
        // accepts the equivalent lowercase strings, which is what the helpers
        // in threepp.torch_frames pass.
        py::enum_<VulkanRenderer::FrameChannel>(m, "FrameChannel",
                                                "A per-frame image the Vulkan renderer can export "
                                                "for zero-copy CUDA/torch consumption.")
                .value("Color", VulkanRenderer::FrameChannel::Color)
                .value("Depth", VulkanRenderer::FrameChannel::Depth)
                .value("Normal", VulkanRenderer::FrameChannel::Normal)
                .value("Motion", VulkanRenderer::FrameChannel::Motion)
                .value("Ids", VulkanRenderer::FrameChannel::Ids)
                .value("Albedo", VulkanRenderer::FrameChannel::Albedo)
                .value("SplatDepth", VulkanRenderer::FrameChannel::SplatDepth);

        // Lidar returns as a dict of numpy arrays rather than a list of LidarReturn
        // objects: a 100k-beam scan as 100k Python objects is unusable. One layout
        // for VulkanRenderer.scan_lidar, the sensors' scan() and the sonars' last_returns().
        auto returns_to_dict = [](const std::vector<LidarReturn>& rs) {
            const auto n = static_cast<py::ssize_t>(rs.size());
            py::array_t<float>   pos({n, static_cast<py::ssize_t>(3)});
            py::array_t<float>   nrm({n, static_cast<py::ssize_t>(3)});
            py::array_t<float>   dist(n);
            py::array_t<float>   inten(n);
            py::array_t<int32_t> inst(n);
            py::array_t<int32_t> rno(n);
            py::array_t<int32_t> rkind(n);
            auto *pp = pos.mutable_data(), *pn = nrm.mutable_data();
            auto *pd = dist.mutable_data(), *pi = inten.mutable_data();
            auto *pinst = inst.mutable_data(), *prno = rno.mutable_data(),
                 *pkind = rkind.mutable_data();
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& r = rs[static_cast<size_t>(i)];
                pp[i * 3 + 0] = r.position.x; pp[i * 3 + 1] = r.position.y; pp[i * 3 + 2] = r.position.z;
                pn[i * 3 + 0] = r.normal.x;   pn[i * 3 + 1] = r.normal.y;   pn[i * 3 + 2] = r.normal.z;
                pd[i] = r.distance; pi[i] = r.intensity;
                pinst[i] = r.hitInstanceId; prno[i] = r.returnNo; pkind[i] = r.returnKind;
            }
            py::dict d;
            d["position"] = pos; d["normal"] = nrm; d["distance"] = dist;
            d["intensity"] = inten; d["instance_id"] = inst;
            d["return_no"] = rno; d["return_kind"] = rkind;
            return d;
        };

        py::class_<PyVulkanRenderer>(m, "VulkanRenderer")
                .def(py::init([](Canvas& c) {
                         if (!vulkan_loader_present()) {
                             throw std::runtime_error(
                                     "Vulkan loader (vulkan-1.dll) not found — this machine has no "
                                     "Vulkan runtime. The GL renderer (threepp.GLRenderer) works "
                                     "everywhere; VulkanRenderer needs a Vulkan-capable GPU driver. "
                                     "Check threepp.vulkan_available() before constructing.");
                         }
                         return std::make_unique<PyVulkanRenderer>(c);
                     }),
                     py::arg("canvas"), py::keep_alive<1, 2>(),
                     "Deferred (RasterFirst) Vulkan renderer. Pass a headless Canvas "
                     "created with vsync=False.")
                .def("render", &PyVulkanRenderer::render, py::arg("scene"), py::arg("camera"),
                     "Draw one frame. Inside canvas.animate it is the frame the loop shows; outside "
                     "one, the call draws a whole frame of its own. A still whose temporal passes "
                     "(TAA and upscaling, denoiser, probe GI) should settle takes several calls: "
                     "threepp.capture.render(..., frames=N) is that loop.")
                .def_property("auto_clear", &PyVulkanRenderer::auto_clear, &PyVulkanRenderer::set_auto_clear,
                              "False: the next render() draws over the picture already in the frame, as a 2D overlay "
                              "through an OrthographicCamera does. That needs an open frame: both render() calls go "
                              "inside canvas.animate / canvas.animate_once, and outside one it raises.")
                .def("read_pixels", &PyVulkanRenderer::read_pixels, py::arg("deferred") = false,
                     "Final shaded RGB of the last render as (H, W, 3) uint8. deferred=True queues the "
                     "read and returns the frame the previous deferred call queued (None the first "
                     "time): the same pictures one call late, without waiting for the GPU, which then "
                     "draws one frame while Python builds the next. flush_pixels() returns the one "
                     "still queued after the last render. Headless canvases only gain from it.")
                .def("flush_pixels", &PyVulkanRenderer::flush_pixels,
                     "The frame a deferred read_pixels() still has queued, or None.")
                .def("arm_primary_capture", [](PyVulkanRenderer& r, int width, int height) {
                        if (width <= 0 || height <= 0) throw py::value_error("arm_primary_capture: the size must be positive");
                        return r.arm_primary_capture(width, height); },
                     py::arg("width"), py::arg("height"),
                     "Asks the next render() to keep a copy of its picture, before overlays, scaled to width x "
                     "height on the GPU. take_primary_capture() returns it a few frames later. Nothing waits "
                     "and the frame stays open, unlike with read_pixels(). False when the canvas's images "
                     "cannot be copied from.")
                .def("take_primary_capture", &PyVulkanRenderer::take_primary_capture,
                     "The oldest finished arm_primary_capture() not yet taken, as (H, W, 3) uint8, or None.")
                .def_property("scene_capture",
                              [](PyVulkanRenderer& r) { return r.scene_capture(); },
                              [](PyVulkanRenderer& r, bool v) { r.set_scene_capture(v); },
                              "Toggle scene-only swapchain capture (post-TAA, pre-overlay). When on, "
                              "read it via read_scene_pixels(); off = no cost.")
                // ── Multi-view: N cameras per frame ──────────────────────
                .def("add_view", &PyVulkanRenderer::add_view,
                     py::arg("camera"), py::arg("width"), py::arg("height"), py::keep_alive<1, 2>(),
                     "Attach a persistent extra view. Every render() then produces the primary "
                     "AND every added view from one scene build, in a single queue submission — "
                     "N viewpoints of the SAME simulated instant, which N render() calls cannot "
                     "give. Each view has its own G-buffer, temporal history and camera state; "
                     "acceleration structures, lights, materials and probe GI are shared.\n\n"
                     "Views are PERSISTENT: this call drains the device and allocates a full "
                     "deferred chain, while rendering an existing view every frame is cheap. Do "
                     "NOT add and remove per frame.\n\n"
                     "Secondary views are deliberately plainer than the primary — native "
                     "resolution with the built-in temporal resolve, no DLSS/FSR, no occlusion "
                     "culling, no UI overlay, no depth of field, no lens or sensor model. They "
                     "are measurement cameras, not the display.\n\n"
                     "Returns a handle (> 0), or 0 if the view could not be created — notably "
                     "when render() has not run yet, since a view shares the primary's render "
                     "pass and pipelines.")
                .def("remove_view", &PyVulkanRenderer::remove_view, py::arg("handle"),
                     "Destroy the view and free everything it owns. False for an unknown handle. "
                     "Handles are never reused, so a stale one is inert rather than dangerous.")
                .def("set_view_camera", &PyVulkanRenderer::set_view_camera,
                     py::arg("handle"), py::arg("camera"), py::keep_alive<1, 3>(),
                     "Repoint a view at a different camera. Treated as a CUT: the view's temporal "
                     "history is dropped rather than reprojected across a discontinuity that "
                     "never happened in world space.")
                .def("read_view_rgb_pixels", &PyVulkanRenderer::read_view_rgb_pixels, py::arg("handle"),
                     py::arg("deferred") = false,
                     "This view's most recent frame as (H, W, 3) uint8, TOP-LEFT origin — the "
                     "same convention as read_pixels. Reads the view's own colour image, never "
                     "the swapchain. An unknown handle gives an empty (0, 0, 3) array. "
                     "deferred=True queues the read and returns the frame the previous deferred "
                     "call queued (None the first time), without waiting for the GPU, in a window too.")
                .def("set_view_display_rect", &PyVulkanRenderer::set_view_display_rect,
                     py::arg("handle"), py::arg("x"), py::arg("y"), py::arg("width"), py::arg("height"),
                     "Picture-in-picture: show this view inside the primary's frame with its "
                     "top-left corner at (x, y) in window pixels. The image is already resolved, "
                     "on the device and in the swapchain's format, so this is a single image copy "
                     "in the frame's own command buffer — no readback, no upload, no texture, no "
                     "second submission.\n\n"
                     "1:1 ONLY: width/height must equal the size the view was added at, and a "
                     "mismatch draws NOTHING rather than a filtered rescale. A rect running off "
                     "the window edge is clipped. Composited after the scene capture and before "
                     "the UI overlay, so ImGui and screen-space sprites still draw on top.")
                .def("hide_view", &PyVulkanRenderer::hide_view, py::arg("handle"),
                     "Back to a measurement camera: still rendered, still readable, no longer "
                     "drawn into the frame.")
                .def("set_view_paused", &PyVulkanRenderer::set_view_paused, py::arg("handle"), py::arg("paused"),
                     "A paused view is not prepared or drawn, and costs nothing: for a second camera nobody "
                     "is looking at. It keeps its resources, and its last picture stays readable; resuming "
                     "is a cut. False for an unknown handle.")
                .def("view_size", &PyVulkanRenderer::view_size, py::arg("handle"),
                     "Pixel size of a view's output as (width, height), or None if the handle is "
                     "unknown.")
                // ── Sensor-only surfaces ─────────────────────────────────
                // Geometry the SENSORS may perceive and the camera may not —
                // splats.make_sensor_mesh's baked scan surface is the case it
                // exists for.
                .def("set_sensor_only_surfaces",
                     [](PyVulkanRenderer& r, bool enabled) { r.native().setSensorOnlySurfaces(enabled); },
                     py::arg("enabled"),
                     "Scene master switch for sensor-only surfaces (meshes from "
                     "splats.make_sensor_mesh). OFF, the default, nothing at all sees them. ON, "
                     "lidar beams hit them and the secondary views that ALSO ask "
                     "(set_view_sensor_surfaces) rasterize them. The primary view never draws "
                     "them either way, and no radiance trace — reflection, shadow, GI — has "
                     "them in its cull mask: the real splats are what the picture shows.")
                .def_property_readonly("sensor_only_surfaces",
                                       [](PyVulkanRenderer& r) { return r.native().sensorOnlySurfaces(); },
                                       "Whether sensor-only surfaces are perceivable at all (the scene "
                                       "master switch).")
                .def("set_view_sensor_surfaces",
                     [](PyVulkanRenderer& r, uint32_t handle, bool enabled) {
                         return r.native().setViewSensorSurfaces(handle, enabled);
                     },
                     py::arg("handle"), py::arg("enabled"),
                     "Let ONE secondary view rasterize sensor-only surfaces. OFF by default for "
                     "every view, because 'secondary' does not mean 'sensor': an RGB camera "
                     "preview showing an untextured bake shell in front of the splats it "
                     "approximates is a defect. A DEPTH consumer is the caller that turns it "
                     "on. Takes effect only if set_sensor_only_surfaces(True) as well. False "
                     "for an unknown handle, and for handle 0 — the primary never draws them.")
                .def("view_sensor_surfaces",
                     [](PyVulkanRenderer& r, uint32_t handle) { return r.native().viewSensorSurfaces(handle); },
                     py::arg("handle"),
                     "Whether this view has asked for sensor-only surfaces.")
                .def("set_view_taa",
                     [](PyVulkanRenderer& r, uint32_t handle, bool enabled) {
                         return r.native().setViewTaa(handle, enabled);
                     },
                     py::arg("handle"), py::arg("enabled"),
                     "Temporal anti-aliasing on ONE view (0 = the primary). On by default. Off, "
                     "the view rasterizes unjittered and its resolve passes the current frame "
                     "through: no history, no sub-pixel lag, and no anti-aliasing. "
                     "For sensor views scored against sub-pixel ground truth. The primary honours "
                     "it only while DLSS and FSR are off. False for an unknown handle.")
                .def("view_taa",
                     [](PyVulkanRenderer& r, uint32_t handle) { return r.native().viewTaa(handle); },
                     py::arg("handle"),
                     "Whether temporal anti-aliasing is on for this view.")
                // ── Splat depth AOV ──────────────────────────────────────
                // The one G-buffer channel that is not always allocated: a
                // full-res r32f per frame in flight, off unless asked for or
                // latched on. Read it with read_gbuffer_aov_raw('splat_depth').
                .def("set_splat_depth_aov",
                     [](PyVulkanRenderer& r, const std::string& mode) {
                         using M = VulkanRenderer::SplatDepthMode;
                         M m{};
                         if (mode == "off" || mode == "none") m = M::Off;
                         else if (mode == "expected" || mode == "mean") m = M::Expected;
                         else if (mode == "median") m = M::Median;
                         else throw std::invalid_argument(
                                 "unknown splat depth mode '" + mode + "' (off/expected/median)");
                         r.native().setSplatDepthAov(m);
                     },
                     py::arg("mode"),
                     "Ask for the Gaussian-splat depth AOV: 'off', 'expected' (the "
                     "transmittance-weighted mean view distance) or 'median' (the front of the "
                     "cloud — what an occlusion test wants). A SETUP knob: turning it on or off "
                     "reallocates the render targets, so call it once before the loop, not per "
                     "frame. Changing only the statistic reallocates nothing. Primary view only.")
                .def_property_readonly("splat_depth_aov",
                                       [](PyVulkanRenderer& r) { return r.native().splatDepthAov(); },
                                       "Whether the APPLICATION asked for the splat depth AOV. Note "
                                       "the renderer also turns it on by itself — the first frame a "
                                       "scene holds both splat clouds and overlay content (lines, "
                                       "wireframe, world sprites, unlit transparent meshes), so the "
                                       "cloud can occlude them — and that does NOT show up here. A "
                                       "read_gbuffer_aov_raw('splat_depth') can therefore succeed "
                                       "while this is False; it returns None only when the AOV is "
                                       "genuinely unallocated (a 1x1 placeholder).")
                .def_property_readonly("splat_depth_aov_mode",
                                       [](PyVulkanRenderer& r) {
                                           switch (r.native().splatDepthAovMode()) {
                                               case VulkanRenderer::SplatDepthMode::Expected: return "expected";
                                               case VulkanRenderer::SplatDepthMode::Median: return "median";
                                               default: return "off";
                                           }
                                       },
                                       "Which statistic set_splat_depth_aov asked for: 'off', "
                                       "'expected' or 'median'. 'off' with a readable AOV means the "
                                       "renderer latched it on for overlay occlusion, in which case "
                                       "the image carries the median.")
                .def("read_scene_pixels", &PyVulkanRenderer::read_scene_pixels,
                     "Last captured scene-only RGB (post-TAA, pre-overlay; no sprite/ImGui) as "
                     "(H, W, 3) uint8. Requires scene_capture=True.")
                .def("render_aov", &PyVulkanRenderer::render_aov,
                     py::arg("scene"), py::arg("camera"), py::arg("aov"),
                     "Render and return a G-buffer AOV as (H, W, 3) uint8: "
                     "'rgb' | 'normals' | 'segmentation' | 'albedo' | 'motion'.")
                .def("render_aovs", &PyVulkanRenderer::render_aovs,
                     py::arg("scene"), py::arg("camera"),
                     py::arg("aovs") = std::vector<std::string>{"rgb", "normals", "segmentation"},
                     "Render the requested AOVs and return {name: (H, W, 3) uint8}.")
                .def("read_normals", [](PyVulkanRenderer& r, Object3D& s, Camera& c) { return r.render_aov(s, c, "normals"); },
                     py::arg("scene"), py::arg("camera"))
                .def("read_segmentation", [](PyVulkanRenderer& r, Object3D& s, Camera& c) { return r.render_aov(s, c, "segmentation"); },
                     py::arg("scene"), py::arg("camera"))
                .def("read_albedo", [](PyVulkanRenderer& r, Object3D& s, Camera& c) { return r.render_aov(s, c, "albedo"); },
                     py::arg("scene"), py::arg("camera"))
                .def("read_depth", &PyVulkanRenderer::read_depth, py::arg("scene"), py::arg("camera"),
                     "Depth as (H, W) float32: each pixel's PLANAR view-space depth, its distance "
                     "along the camera's viewing axis in scene units, as a depth map has it (the "
                     "convention OpenCV, posed-splat and world-model inputs expect), not the length "
                     "of the pixel's ray: a wall facing the camera reads one value edge to edge. "
                     "An orthographic camera's depth is decoded as such (linear in the depth "
                     "buffer). For a perspective camera a point cloud follows from "
                     "camera_intrinsics: X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy, Z = depth "
                     "(u, v = the pixel's column and row); "
                     "that pinhole recipe does not apply to an orthographic camera. Background "
                     "reads as the camera far plane. Full 32-bit precision (native D32 read). "
                     "The array has the render size: render_scale times the canvas each way, 0.67 by "
                     "default. Set render_scale = 1.0 to pair it with the picture pixel for pixel.")
                // ── Lossless float / int AOV readback (native G-buffer copy) ──
                .def("read_instance_ids", &PyVulkanRenderer::read_instance_ids,
                     py::arg("scene"), py::arg("camera"),
                     "Stable per-pixel instance ids as (H, W) uint32. 0 = sky / no hit; otherwise "
                     "a per-object id that persists across frames and visible-set changes. "
                     "Auto-assigned from 2**20 up; override with set_instance_id(). "
                     "The array has the render size: render_scale times the canvas each way, 0.67 by "
                     "default. Set render_scale = 1.0 to pair it with the picture pixel for pixel.")
                .def("read_class_ids", &PyVulkanRenderer::read_class_ids,
                     py::arg("scene"), py::arg("camera"),
                     "Semantic class ids as (H, W) uint32 (0..255; 0 = unset). Tag objects with "
                     "set_class_id() to get semantic segmentation alongside the instance ids. "
                     "The array has the render size: render_scale times the canvas each way, 0.67 by "
                     "default. Set render_scale = 1.0 to pair it with the picture pixel for pixel.")
                .def("set_instance_id", &PyVulkanRenderer::set_instance_id,
                     py::arg("object"), py::arg("instance_id"),
                     "Assign a specific stable instance id to an object for the ids AOV, up to "
                     "2**31 - 1. Overrides the auto-assigned id. Ids from 1 to 2**20 - 1 are "
                     "never auto-assigned, so they are free to choose from. Takes effect on the "
                     "next render.")
                .def("set_class_id", &PyVulkanRenderer::set_class_id,
                     py::arg("object"), py::arg("class_id"),
                     "Tag an object with a semantic class id (0..255) for read_class_ids(). "
                     "Objects sharing a class id share a semantic label.")
                .def("set_emissive_casts_light",
                     [](PyVulkanRenderer& r, const Object3D& obj, bool casts_light) {
                         r.native().setEmissiveCastsLight(obj, casts_light);
                     },
                     py::arg("object"), py::arg("casts_light"),
                     "casts_light=False: the object's emissive glows but is not a light. It "
                     "still shows on its surface, in reflections and through glass, and lights "
                     "what is near it through the diffuse GI bounce, but it leaves the emitter "
                     "list that ReSTIR DI and the emitter NEE sample (a shadow ray per sample, "
                     "rebuilt on the CPU whenever the mesh moves). For a faint self-glow over "
                     "many small triangles that list is nearly all cost. Keyed by object id; "
                     "may be called before the object is added. Default True.")
                .def("read_normals_float", &PyVulkanRenderer::read_normals_float,
                     py::arg("scene"), py::arg("camera"),
                     "World-space unit normals as (H, W, 3) float32, components in [-1, 1] "
                     "(full precision; read_normals() stays the 8-bit visualisation). "
                     "The array has the render size: render_scale times the canvas each way, 0.67 by "
                     "default. Set render_scale = 1.0 to pair it with the picture pixel for pixel.")
                .def("read_motion", &PyVulkanRenderer::read_motion,
                     py::arg("scene"), py::arg("camera"),
                     "Screen-space motion vectors as (H, W, 2) float32, in pixels "
                     "(previous - current surface position; +x rightward, y down-positive). "
                     "RENDERS the scene first, one frame, and returns the motion of that frame: "
                     "what moved since the frame before it. To measure the frame a step loop "
                     "just rendered, call last_motion() after its render(); a read_motion() "
                     "there draws the unmoved scene again and reads 0. The pixels are the "
                     "array's own. "
                     "The array has the render size: render_scale times the canvas each way, 0.67 by "
                     "default. Set render_scale = 1.0 to pair it with the picture pixel for pixel.")
                .def("last_motion", &PyVulkanRenderer::motion_last,
                     "The motion vectors of the last rendered frame, as read_motion returns "
                     "them, without rendering again: (H, W, 2) float32 in pixels.")
                .def("read_aovs_typed", &PyVulkanRenderer::read_aovs_typed,
                     py::arg("scene"), py::arg("camera"),
                     py::arg("aovs") = std::vector<std::string>{"rgb", "depth", "normals", "instance_ids"},
                     "Render ONCE and read every requested AOV from that same frame, each as "
                     "its natural dtype: depth (H,W) f32 · normals (H,W,3) f32 · instance_ids "
                     "(H,W) u32 · motion (H,W,2) f32 · rgb (H,W,3) u8 · albedo (H,W,4) u8 "
                     "(linear rgb + metalness). The efficient multi-AOV entry point. rgb has the canvas's "
                     "size and the others the render size: set render_scale = 1.0 first for arrays of "
                     "one shape.")
                .def("set_clear_color", &PyVulkanRenderer::set_clear_color, py::arg("color"), py::arg("alpha") = 1.f)
                // No-op shadow toggle for GLRenderer API parity: Vulkan analytic
                // lights always cast ray-traced shadows, so this is stored but
                // ignored — the same script runs on GL and Vulkan unchanged.
                .def_property("shadow_map_enabled",
                              [](PyVulkanRenderer& r) { return r.shadow_map_enabled(); },
                              [](PyVulkanRenderer& r, bool v) { r.set_shadow_map_enabled(v); })
                // Tone mapping — same knobs as GLRenderer. The deferred renderer
                // syncs these (from the Renderer base) into its composite/resolve
                // pass each frame, so they can be flipped between renders. Default
                // operator is NoToneMapping (HDR clips); ACESFilmic/Neutral give a
                // filmic roll-off.
                .def_property("tone_mapping",
                              [](PyVulkanRenderer& r) { return r.native().toneMapping; },
                              [](PyVulkanRenderer& r, ToneMapping t) { r.native().toneMapping = t; })
                .def_property("tone_mapping_exposure",
                              [](PyVulkanRenderer& r) { return r.native().toneMappingExposure; },
                              [](PyVulkanRenderer& r, float e) { r.native().toneMappingExposure = e; })
                // Internal render scale: the deferred G-buffer + ray-traced channels
                // run at (extent * scale) and TAA upsamples to full resolution. 0.67 is
                // the default; 1.0 = none; 0.5 quarters the shaded pixel count
                // (quadratic perf lever).
                // Valid range [0.25, 1.0]: the C++ setter clamps, the Python setter
                // raises instead so a typo (2.0, 0.1) is not silently a different
                // resolution. Reallocates + resets accumulation, so don't set it
                // from inside a render().
                .def_property("render_scale",
                              [](PyVulkanRenderer& r) { return r.native().renderScale(); },
                              [](PyVulkanRenderer& r, float s) {
                                  if (!(s >= 0.25f && s <= 1.0f)) {
                                      throw py::value_error("render_scale must be in [0.25, 1.0], got " + std::to_string(s));
                                  }
                                  r.native().setRenderScale(s);
                              },
                              "Internal render scale in [0.25, 1.0]: the G-buffer and ray-traced passes run at "
                              "extent * scale and the temporal upscaler restores full resolution. Default 0.67; 1.0 = none. "
                              "The AOVs and camera_intrinsics have the scaled size: set 1.0 to pair them pixel for "
                              "pixel with the picture. "
                              "Raises ValueError outside the range (supersampling above 1 is not supported).")
                .def_property("orthographic_scene_rendering",
                              [](PyVulkanRenderer& r) { return r.native().orthographicSceneRendering(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setOrthographicSceneRendering(v); },
                              "Is an OrthographicCamera a 3D view? Default True: a standalone render "
                              "with one is shaded, depth-tested and backgrounded exactly like a "
                              "perspective render. False draws it as a 2D overlay instead: unlit "
                              "fills in scene order, no depth test, a background colour but no "
                              "background texture. A second ortho "
                              "render() over an open frame inside canvas.animate is an overlay "
                              "either way.")
                // AMD FidelityFX FSR 3.1 temporal upscaler. Available only in a
                // build with -DTHREEPP_WITH_FSR=ON (Windows/Vulkan) that ships
                // amd_fidelityfx_vk.dll next to the module — see fsr_available.
                // Setting it while unavailable is a no-op (the built-in TAA
                // upscaler runs); the getter reflects whether FSR is the active
                // upscaler. Frame-to-frame switchable (resets temporal history).
                .def_property("fsr",
                              [](PyVulkanRenderer& r) { return r.native().fsr(); },
                              [](PyVulkanRenderer& r, bool v) {
                                  // While DLSS runs, FSR's context is created only once DLSS is
                                  // turned off: the request is kept, not ignored, so no line.
                                  if (v && !r.native().fsrAvailable() && !r.native().dlss()) {
                                      warn_upscaler_unavailable("fsr", kHasFsr);
                                  }
                                  r.native().setFsr(v);
                              },
                              "AMD FSR 3.1 upscaler on/off (no-op / False if unavailable — see fsr_available). "
                              "Setting True while unavailable prints the reason to stderr once per process.")
                .def_property_readonly("fsr_available",
                              [](PyVulkanRenderer& r) { return r.native().fsrAvailable(); },
                              "True when FSR was compiled in and its context created on this GPU.")
                // NVIDIA DLSS. Auto-enabled on an RTX GPU when the NGX feature comes
                // up; a determinism audit turns it off (a vendor upscaler is a black
                // box no bit-exact claim can cover) and pins the in-house TAA.
                .def_property("dlss",
                              [](PyVulkanRenderer& r) { return r.native().dlss(); },
                              [](PyVulkanRenderer& r, bool v) {
                                  if (v && !r.native().dlssAvailable()) warn_upscaler_unavailable("dlss", kHasDlss);
                                  r.native().setDlss(v);
                              },
                              "NVIDIA DLSS upscaler on/off (no-op / False if unavailable — see dlss_available). "
                              "Setting True while unavailable prints the reason to stderr once per process.")
                .def_property_readonly("dlss_available",
                              [](PyVulkanRenderer& r) { return r.native().dlssAvailable(); },
                              "True when DLSS was compiled in and NGX created its feature on this GPU.")
                // DLSS Ray Reconstruction: on by default, while DLSS and the
                // denoiser run. In place of the denoiser it takes one ray per
                // denoised term, with the shade's albedo, normal, roughness and
                // hit-distance guides.
                .def_property("dlss_ray_reconstruction",
                              [](PyVulkanRenderer& r) { return r.native().dlssRayReconstruction(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setDlssRayReconstruction(v); },
                              "NVIDIA DLSS Ray Reconstruction on/off (default on). Honoured only while dlss and "
                              "denoise are both on; the feature is created on the next rendered frame, so this "
                              "reads True from then on. Replaces the denoiser: one ray per denoised term, guided "
                              "by the shade's albedo, normal, roughness and hit distance. Pays where the sun, GI, "
                              "emitters or reflections are traced; a frame with nothing noisy to denoise only pays "
                              "its resolve. Known gap: dense, noisy foliage resolves about 9 % brighter than the "
                              "mean of its input. Its output moves with every NGX DLL update: set False for "
                              "image baselines.")
                .def_property_readonly("dlss_ray_reconstruction_available",
                              [](PyVulkanRenderer& r) { return r.native().dlssRayReconstructionAvailable(); },
                              "True when DLSS runs and NGX reports Ray Reconstruction supported "
                              "(driver + nvngx_dlssd.dll).")
                .def_property_readonly("ray_tracing",
                              [](PyVulkanRenderer& r) { return r.native().rayTracingSupported(); },
                              "True when the device traces rays (ray query + acceleration structures) and "
                              "THREEPP_VULKAN_NO_RT=1 did not turn them off. False: a raster-only frame where "
                              "every ray misses (sky/env-only GI and reflections, no lidar); shadows come from "
                              "shadow maps (shadow_mode).")
                // ── Path trace of the current view ─────────────────────────
                .def("path_trace_begin",
                     [](PyVulkanRenderer& r, uint32_t samples_per_frame, uint32_t max_bounces, float firefly_clamp,
                        uint32_t width, uint32_t height, float dome_port) {
                         VulkanRenderer::PathTraceParams p;
                         p.samplesPerFrame = samples_per_frame;
                         p.maxBounces      = max_bounces;
                         p.fireflyClamp    = firefly_clamp;
                         p.width           = width;
                         p.height          = height;
                         p.domePort        = dome_port;
                         r.native().pathTraceBegin(p);
                     },
                     py::arg("samples_per_frame") = 8, py::arg("max_bounces") = 6, py::arg("firefly_clamp") = 0.f,
                     py::arg("width") = 0, py::arg("height") = 0, py::arg("dome_port") = 0.f,
                     "Start (or restart) a progressive path trace of the primary view over the scene "
                     "the frame renders: every frame drawn while the session is active adds "
                     "samples_per_frame camera paths per pixel, read back with path_trace_read(). "
                     "width, height: the picture's own extent (0 = the canvas's, whatever the render scale), which may be larger "
                     "than the window or the screen; a picture of another shape keeps the camera's vertical "
                     "field. A frame traces a band of rows no larger than the frame, so path_trace_samples "
                     "counts whole passes and path_trace_progress the rows of the pass in progress too. "
                     "dome_port: a dome port's radius about the lens (m, 0 = none): every camera ray starts where it "
                     "leaves the dome, so a camera at the waterline traces the over-under picture. "
                     "The frame on screen is untouched. Converges over a still scene only (pin the "
                     "sim time); stepping the scene between frames averages over what it does "
                     "(motion blur). A renderer's first session compiles the trace's pipeline: about 10 s "
                     "where the driver has not cached it, a fraction of a second afterwards. "
                     "Raises RuntimeError without ray_tracing.")
                .def("path_trace_stop", [](PyVulkanRenderer& r) { r.native().pathTraceStop(); },
                     "End the session; render() adds no more samples.")
                .def_property_readonly("path_trace_active",
                                       [](PyVulkanRenderer& r) { return r.native().pathTraceActive(); })
                .def_property_readonly("path_trace_samples",
                                       [](PyVulkanRenderer& r) { return r.native().pathTraceSamples(); },
                                       "Samples per pixel accumulated over the whole picture so far in the session.")
                .def_property_readonly("path_trace_progress",
                                       [](PyVulkanRenderer& r) { return r.native().pathTraceProgress(); },
                                       "path_trace_samples with the pass in progress counted by its share of the "
                                       "rows: rises with every frame that traces.")
                .def("path_trace_read",
                     [](PyVulkanRenderer& r) {
                         std::vector<float> rgb;
                         int w = 0, h = 0;
                         bool ok = false;
                         {
                             py::gil_scoped_release release;
                             ok = r.native().pathTraceRead(rgb, w, h);
                         }
                         if (!ok || w <= 0 || h <= 0)
                             return py::array_t<float>({py::ssize_t(0), py::ssize_t(0), py::ssize_t(3)});
                         py::array_t<float> arr({py::ssize_t(h), py::ssize_t(w), py::ssize_t(3)});
                         std::memcpy(arr.mutable_data(), rgb.data(), rgb.size() * sizeof(float));
                         return arr;
                     },
                     "The averaged picture so far as (H, W, 3) float32 linear RGB, top row first, at "
                     "the session's extent; (0, 0, 3) before the first pass. Drains the device.")
                .def("path_trace_read_rgb",
                     [](PyVulkanRenderer& r) {
                         std::vector<unsigned char> rgb;
                         int w = 0, h = 0;
                         bool ok = false;
                         {
                             py::gil_scoped_release release;
                             ok = r.native().pathTraceReadRGB(rgb, w, h);
                         }
                         if (!ok || w <= 0 || h <= 0)
                             return py::array_t<uint8_t>({py::ssize_t(0), py::ssize_t(0), py::ssize_t(3)});
                         py::array_t<uint8_t> arr({py::ssize_t(h), py::ssize_t(w), py::ssize_t(3)});
                         std::memcpy(arr.mutable_data(), rgb.data(), rgb.size());
                         return arr;
                     },
                     "The averaged picture so far through the renderer's display transform "
                     "(white balance, the frame's exposure, tone_mapping, sRGB, the colour grade; "
                     "not the bloom) as (H, W, 3) uint8, top row first, "
                     "as read_pixels() gives a frame; (0, 0, 3) before the first sample. Drains the device.")
                .def("path_trace_to_file",
                     [](PyVulkanRenderer& r, Object3D& scene, Camera& camera, const std::filesystem::path& path,
                        uint32_t samples, uint32_t samples_per_frame, uint32_t max_bounces, float firefly_clamp,
                        uint32_t width, uint32_t height, float dome_port) {
                         VulkanRenderer::PathTraceParams p;
                         p.samplesPerFrame = samples_per_frame;
                         p.maxBounces      = max_bounces;
                         p.fireflyClamp    = firefly_clamp;
                         p.width           = width;
                         p.height          = height;
                         p.domePort        = dome_port;
                         py::gil_scoped_release release;
                         return r.native().pathTraceToFile(scene, camera, path, samples, p);
                     },
                     py::arg("scene"), py::arg("camera"), py::arg("path"), py::arg("samples") = 1024,
                     py::arg("samples_per_frame") = 16, py::arg("max_bounces") = 6, py::arg("firefly_clamp") = 0.f,
                     py::arg("width") = 0, py::arg("height") = 0, py::arg("dome_port") = 0.f,
                     "The one-liner: trace `samples` per pixel of the current view and write the picture "
                     "(.png / .jpg / .bmp by extension) through the renderer's display transform, as "
                     "save_frame would a frame. False when no frame added samples.")
                .def("path_trace",
                     [](PyVulkanRenderer& r, Object3D& scene, Camera& camera, uint32_t samples,
                        uint32_t samples_per_frame, uint32_t max_bounces, float firefly_clamp,
                        uint32_t width, uint32_t height, float dome_port) {
                         VulkanRenderer::PathTraceParams p;
                         p.samplesPerFrame = samples_per_frame;
                         p.maxBounces      = max_bounces;
                         p.fireflyClamp    = firefly_clamp;
                         p.width           = width;
                         p.height          = height;
                         p.domePort        = dome_port;
                         std::vector<float> rgb;
                         int w = 0, h = 0;
                         bool ok = false;
                         {
                             py::gil_scoped_release release;
                             ok = r.native().pathTrace(scene, camera, samples, rgb, w, h, p);
                         }
                         if (!ok || w <= 0 || h <= 0)
                             return py::array_t<float>({py::ssize_t(0), py::ssize_t(0), py::ssize_t(3)});
                         py::array_t<float> arr({py::ssize_t(h), py::ssize_t(w), py::ssize_t(3)});
                         std::memcpy(arr.mutable_data(), rgb.data(), rgb.size() * sizeof(float));
                         return arr;
                     },
                     py::arg("scene"), py::arg("camera"), py::arg("samples") = 1024,
                     py::arg("samples_per_frame") = 16, py::arg("max_bounces") = 6, py::arg("firefly_clamp") = 0.f,
                     py::arg("width") = 0, py::arg("height") = 0, py::arg("dome_port") = 0.f,
                     "Blocking form: begin a session, render() until `samples` per pixel are in, read "
                     "and stop. Returns (H, W, 3) float32 linear RGB, top row first; (0, 0, 3) when no "
                     "frame added samples. See path_trace_begin for what the trace models.")
                // For high frame rates: a ray or two a pixel, and no denoiser.
                .def_property("fast_mode",
                              [](PyVulkanRenderer& r) { return r.native().fastMode(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setFastMode(v); },
                              "For high frame rates (a 240 Hz screen): a ray or two a pixel, and no denoiser. Default off. "
                              "One ray a pixel for the sun's shadows, shadow maps for the lamps with cast_shadow, a few "
                              "half-resolution rays for the other lights' shadows and one for the bounce light, rays of "
                              "its own only for what mirrors, glass and water, and DLSS Super Resolution (or, with dlss "
                              "off, FSR or TAA) without Ray Reconstruction. Switch it at any time: the frames stay as they "
                              "are until the other mode's shaders are compiled (fast_mode_active), up to a minute the first "
                              "time.")
                .def_property_readonly("fast_mode_active",
                                       [](PyVulkanRenderer& r) { return r.native().fastModeActive(); },
                                       "The last frame was drawn in the fast mode. Never without ray_tracing.")
                // Shadows: 'auto' (ray traced where ray_tracing, else shadow
                // maps), 'rt', 'sm' (shadow maps), 'off'.
                .def_property("shadow_mode",
                              [](PyVulkanRenderer& r) -> std::string {
                                  switch (r.native().shadowMode()) {
                                      case VulkanRenderer::ShadowMode::RayTraced: return "rt";
                                      case VulkanRenderer::ShadowMode::ShadowMaps: return "sm";
                                      case VulkanRenderer::ShadowMode::Off: return "off";
                                      default: return "auto";
                                  }
                              },
                              [](PyVulkanRenderer& r, const std::string& v) {
                                  if (v == "auto") r.native().setShadowMode(VulkanRenderer::ShadowMode::Auto);
                                  else if (v == "rt") r.native().setShadowMode(VulkanRenderer::ShadowMode::RayTraced);
                                  else if (v == "sm") r.native().setShadowMode(VulkanRenderer::ShadowMode::ShadowMaps);
                                  else if (v == "off") r.native().setShadowMode(VulkanRenderer::ShadowMode::Off);
                                  else throw std::invalid_argument("shadow_mode: expected 'auto', 'rt', 'sm' or 'off'");
                              },
                              "How the sun and lamps cast shadows: 'auto' (ray traced where ray_tracing, else "
                              "shadow maps), 'rt' (a ray per light per pixel), 'sm' (shadow maps: the sun in "
                              "cascades, the strongest lamps near the camera in their own maps), 'off'.")
                .def_property_readonly("shadow_mode_active",
                                       [](PyVulkanRenderer& r) -> std::string {
                                           switch (r.native().activeShadowMode()) {
                                               case VulkanRenderer::ShadowMode::ShadowMaps: return "sm";
                                               case VulkanRenderer::ShadowMode::Off: return "off";
                                               default: return "rt";
                                           }
                                       },
                                       "The shadow mode that runs: 'rt', 'sm' or 'off' (never 'auto').")
                .def_property("shadow_distance",
                              [](PyVulkanRenderer& r) { return r.native().shadowDistance(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setShadowDistance(v); },
                              "How far the sun's shadow cascades reach, metres; 0 (default) = the camera's far "
                              "plane clamped to [50, 2000].")
                .def_property("shadow_cascades",
                              [](PyVulkanRenderer& r) { return r.native().shadowCascades(); },
                              [](PyVulkanRenderer& r, uint32_t v) { r.native().setShadowCascades(v); },
                              "The sun's shadow cascades, 1-4 (default 4).")
                .def_property("shadow_cache_stale_frames",
                              [](PyVulkanRenderer& r) { return r.native().shadowCacheStaleFrames(); },
                              [](PyVulkanRenderer& r, uint32_t v) { r.native().setShadowCacheStaleFrames(v); },
                              "Frames a cached sun cascade may keep a changed static caster set before it is "
                              "redrawn. 0 (default) redraws at once: a scene whose LODs change as the camera "
                              "moves redraws its cascades every frame. n > 0: casters that joined are drawn "
                              "over the cache meanwhile, ones that left keep their old shadow for up to n "
                              "frames (a mesh that starts moving leaves its shadow behind that long).")
                .def("set_displacement_detail",
                     [](PyVulkanRenderer& r, float pixel_edge, float min_edge) {
                         r.native().setDisplacementDetail(pixel_edge, min_edge);
                     },
                     py::arg("pixel_edge"), py::arg("min_edge") = 0.01f,
                     "Refine meshes with a material displacement_map around the camera: split edges until none "
                     "is longer than pixel_edge output pixels (nor min_edge metres) where the relief would show. "
                     "0 (default) = off, only the mesh's own vertices move.")
                .def_property_readonly("displacement_pixel_edge",
                                       [](PyVulkanRenderer& r) { return r.native().displacementPixelEdge(); })
                .def_property_readonly("displacement_min_edge",
                                       [](PyVulkanRenderer& r) { return r.native().displacementMinEdge(); })
                .def_property("displacement_frustum_limit",
                              [](PyVulkanRenderer& r) { return r.native().displacementFrustumLimit(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setDisplacementFrustumLimit(v); },
                              "Refine fully only in the focus camera's view (plus 15 %); 8x coarser outside. "
                              "Default True.")
                .def("refine_displacement", [](PyVulkanRenderer& r) { r.native().refineDisplacement(); },
                     "Re-refine the displaced meshes around the camera of the next frame.")
                .def("set_shadowed_lamps",
                     [](PyVulkanRenderer& r, uint32_t spots, uint32_t points) {
                         r.native().setShadowedLamps(spots, points);
                     },
                     py::arg("spots"), py::arg("points"),
                     "How many spot and point lamps get a shadow map per frame (defaults 4 and 8, at most 8 "
                     "and 16). Only lamps with cast_shadow get one, the strongest near the camera first. "
                     "Without ray tracing a lamp without a map casts no shadow.")
                .def_property_readonly("shadowed_lamps",
                                       [](PyVulkanRenderer& r) {
                                           return std::make_tuple(r.native().shadowedSpots(),
                                                                  r.native().shadowedPoints());
                                       },
                                       "(spots, points) as set_shadowed_lamps left them.")
                // HDR bloom (added in linear HDR before the tone-map curve).
                .def_property("bloom_intensity",
                              [](PyVulkanRenderer& r) { return r.native().bloomIntensity(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setBloomIntensity(v); },
                              "Bloom strength. 0 disables; typical 0.2-0.8.")
                .def_property("bloom_threshold",
                              [](PyVulkanRenderer& r) { return r.native().bloomThreshold(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setBloomThreshold(v); },
                              "Bright-pass cutoff (linear-HDR luma); higher = only the brightest glow. Typical 0.8-2.0.")
                .def_property("bloom_clamp",
                              [](PyVulkanRenderer& r) { return r.native().bloomClamp(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setBloomClamp(v); },
                              "Bloom input clamp to stabilise flickery ultra-bright highlights. <=0 disables (default); typical 8-32.")
                .def_property("sharpen_strength",
                              [](PyVulkanRenderer& r) { return r.native().sharpenStrength(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setSharpenStrength(v); },
                              "Post-TAA RCAS sharpen strength (default 0.5). 0 disables.")
                .def_property("motion_blur",
                              [](PyVulkanRenderer& r) { return r.native().motionBlur(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setMotionBlur(v); },
                              "Camera motion blur from per-pixel motion vectors: the shutter's open fraction of the frame "
                              "interval (0.5 = a 180 degree shutter, 1 = a full frame of smear; up to 4, for an exposure longer "
                              "than the frame). 0 disables (default).")
                // Procedural stars on SKY pixels — hash-based points in
                // direction space, so they stay pixel-crisp at any resolution
                // or FOV instead of smearing the way a baked star map does.
                .def_property("starfield",
                              [](PyVulkanRenderer& r) { return r.native().deferredStarfield(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setDeferredStarfield(v); },
                              "Procedural star field drawn on sky pixels. 0 disables (default); "
                              "~1.0 is a night sky. Ramp it with the daylight rather than snapping it on.")
                // Deterministic frame clock. Without this every wall-clock read
                // in the frame path runs on glfwGetTime(), so an offline render
                // whose frames take 80 ms of wall time animates the engine-side
                // fields ~5x faster than the dt the app integrates with. None
                // releases the pin (C++ simTime() < 0). A negative time is an
                // error: released without a word, the sea ran on while the
                // app's own simulation counted up to 0. The getter hands the
                // wall-clock state back as None rather than leaking the -1
                // sentinel, so `r.sim_time += dt` on an unpinned
                // renderer raises instead of silently staying on the wall clock.
                .def_property("sim_time",
                              [](PyVulkanRenderer& r) -> std::optional<double> {
                                  const double t = r.native().simTime();
                                  if (t < 0.0) return std::nullopt;
                                  return t;
                              },
                              [](PyVulkanRenderer& r, const std::optional<double>& v) {
                                  if (v && *v < 0.0) {
                                      throw py::value_error("sim_time: " + std::to_string(*v) + " is negative; start the clock at 0 or later (None returns to the wall clock)");
                                  }
                                  r.native().setSimTime(v.value_or(-1.0));
                              },
                              "Simulation time in seconds that pins EVERY wall-clock read the frame\n"
                              "path makes, or None while the renderer runs on the wall clock (the\n"
                              "default). Pinned, it drives every renderer-side animated field: the\n"
                              "ocean/DisplacedMesh FFT deform and its foam decay, grass wind, the\n"
                              "clouds, the shared shader timeSec (water, particle lights, splats),\n"
                              "the TAA's frame time and the DLSS/FSR frame deltas. Set it once per frame\n"
                              "BEFORE render(), monotonically non-decreasing; stepping it by a fixed\n"
                              "dt makes ocean/grass/particle animation deterministic and frame-rate\n"
                              "independent, and the output replayable bit-for-bit. Unpinned, an\n"
                              "offline render whose frames take 80 ms of wall time animates the sea\n"
                              "~5x faster than the dt the app integrates its own physics with (the\n"
                              "hull can no longer follow the waves). None returns to\n"
                              "the wall clock, which is what a live window wants; a negative time\n"
                              "raises.\n"
                              "A headless canvas with sim_time never set does not read the wall\n"
                              "clock: the renderer steps its own clock 1/60 s per frame and says so\n"
                              "once on stderr, so a stepped loop renders as a 60 fps one. Set\n"
                              "sim_time for any other rate; the getter stays None meanwhile.")
                // ── GPU event camera (DVS) ───────────────────────────────
                // A per-pixel log-intensity crossing detector (the ESIM model)
                // running as a compute pass on either the renderer's own
                // deterministic shade of the raster G-buffer or the final frame
                // (event_camera_source). Enabling it marks material samplers
                // dirty and, on the 'shaded' source, gates TAA jitter off (that
                // detector must not see jitter as scene motion), so flip it at
                // a CUT and give it a few frames to settle its per-pixel
                // reference — the first frame after enabling only latches the
                // reference and emits nothing.
                .def_property("event_camera_enabled",
                              [](PyVulkanRenderer& r) { return r.native().eventCameraEnabled(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setEventCameraEnabled(v); },
                              "GPU DVS event detector on/off. Costs nothing while off. Toggling\n"
                              "does a device-idle + image resize, so do it between shots, never\n"
                              "mid-sequence.")
                .def("set_event_camera_params",
                     [](PyVulkanRenderer& r, float threshold, float decay, float min_luma,
                        uint32_t max_events_per_pixel, uint32_t frame_time_us) {
                         VulkanRenderer::EventCameraParams p{};
                         p.threshold         = threshold;
                         p.decay             = decay;
                         p.minLuma           = min_luma;
                         p.maxEventsPerPixel = max_events_per_pixel;
                         p.frameTimeUs       = frame_time_us;
                         r.native().setEventCameraParams(p);
                     },
                     py::arg("threshold") = 0.15f, py::arg("decay") = 0.85f,
                     py::arg("min_luma") = 0.005f, py::arg("max_events_per_pixel") = 5u,
                     py::arg("frame_time_us") = 0u,
                     "Contrast threshold in log-intensity units (0.15 fires on almost any\n"
                     "edge, 0.30 only on hard ones), the visualisation's per-frame decay\n"
                     "toward mid-grey, the luma floor that stops log() exploding in the\n"
                     "shadows, the per-pixel event cap, and the microsecond clock for THIS\n"
                     "frame's sample.\n"
                     "\n"
                     "Drive `frame_time_us` EVERY frame from a monotone sim clock (a\n"
                     "wall-clock stamp is not reproducible). The detector remembers the\n"
                     "previous value and interpolates each event's timestamp linearly\n"
                     "between the two — the ESIM model — so a frame's events spread across\n"
                     "(previous, this] instead of sharing one stamp. Left at its default the\n"
                     "interval is empty and every event carries 0, an obviously-unstamped\n"
                     "stream rather than a plausible wrong one. The call only stores a\n"
                     "struct, so per-frame is cheap.")
                .def_property_readonly("event_camera_params",
                                       [](PyVulkanRenderer& r) {
                                           const auto p = r.native().eventCameraParams();
                                           py::dict d;
                                           d["threshold"]            = p.threshold;
                                           d["decay"]                = p.decay;
                                           d["min_luma"]             = p.minLuma;
                                           d["max_events_per_pixel"] = p.maxEventsPerPixel;
                                           d["frame_time_us"]        = p.frameTimeUs;
                                           return d;
                                       },
                                       "The detector's current parameters as a dict.")
                .def("set_event_camera_resolution",
                     [](PyVulkanRenderer& r, uint32_t width, uint32_t height) {
                         r.native().setEventCameraResolution(width, height);
                     },
                     py::arg("width"), py::arg("height"),
                     "Pin the sensor's native resolution (0, 0 tracks the swapchain).\n"
                     "Clamped to [16, swapchain]. A real DVS is coarse — 640x480 is\n"
                     "Prophesee Gen3/4 territory — and a coarser detector is also less\n"
                     "readback and less compute.")
                .def_property_readonly("event_camera_resolution",
                                       [](PyVulkanRenderer& r) { return r.native().eventCameraResolution(); },
                                       "(width, height) the detector is actually running at.")
                .def("read_event_camera_visualisation",
                     [](PyVulkanRenderer& r) {
                         const auto res = r.native().eventCameraResolution();
                         const auto w = static_cast<py::ssize_t>(res.first);
                         const auto h = static_cast<py::ssize_t>(res.second);
                         std::vector<unsigned char> rgba;
                         {
                             py::gil_scoped_release release;
                             rgba = r.native().readEventCameraVisualisation();
                         }
                         const size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
                         if (w <= 0 || h <= 0 || rgba.size() < need) {
                             return py::array_t<uint8_t>(std::vector<py::ssize_t>{0, 0});
                         }
                         py::array_t<uint8_t> arr({h, w});
                         auto* dst = arr.mutable_data();
                         // The accumulator is RGBA8 with the mono value replicated
                         // across RGB, and it is stored BOTTOM-UP (row 0 = bottom;
                         // the C++ demo feeds it straight to a sprite, whose V=0 is
                         // the bottom). Flip it so row 0 is the top of the image,
                         // matching read_pixels() and every AOV.
                         for (py::ssize_t y = 0; y < h; ++y) {
                             const unsigned char* src = rgba.data() +
                                     static_cast<size_t>(h - 1 - y) * static_cast<size_t>(w) * 4u;
                             for (py::ssize_t x = 0; x < w; ++x)
                                 dst[y * w + x] = src[x * 4];
                         }
                         return arr;
                     },
                     "The detector's accumulator image as (H, W) uint8 at the SENSOR\n"
                     "resolution, row 0 = top: 255 = positive (brightening) event,\n"
                     "0 = negative, 128 = no event, decaying back toward 128 at the\n"
                     "`decay` rate. Empty array while the event camera is off. Two\n"
                     "renderer frames of latency (it reads the oldest ring slot, which\n"
                     "the in-flight fences guarantee complete — no device wait).")
                .def("read_event_stream",
                     [](PyVulkanRenderer& r, size_t max_events) {
                         const auto res = r.native().eventCameraResolution();
                         const auto h   = static_cast<int64_t>(res.second);
                         std::vector<VulkanRenderer::Event> buf(max_events);
                         bool overflowed = false;
                         size_t n = 0;
                         {
                             py::gil_scoped_release release;
                             n = r.native().readEventStreamInto(buf.data(), buf.size(), &overflowed);
                         }
                         py::array_t<int64_t> arr({static_cast<py::ssize_t>(n), py::ssize_t(4)});
                         auto* dst = arr.mutable_data();
                         for (size_t i = 0; i < n; ++i) {
                             const auto& e = buf[i];
                             dst[i * 4 + 0] = static_cast<int64_t>(e.x);
                             // Same bottom-up -> top-down flip as the visualisation,
                             // so a stream coordinate indexes the image the sensor
                             // hands back.
                             dst[i * 4 + 1] = h > 0 ? h - 1 - static_cast<int64_t>(e.y)
                                                    : static_cast<int64_t>(e.y);
                             dst[i * 4 + 2] = static_cast<int64_t>(e.polarity);
                             dst[i * 4 + 3] = static_cast<int64_t>(e.t_us);
                         }
                         return py::make_tuple(arr, overflowed);
                     },
                     py::arg("max_events") = size_t(1000000),
                     "The sparse event stream of the last completed detector frame as\n"
                     "((N, 4) int64, overflowed): columns are x, y (image convention,\n"
                     "row 0 = top), polarity (+1 brightening / -1 darkening) and t_us.\n"
                     "`overflowed` is True when the GPU append list saturated and events\n"
                     "were dropped — the same failure mode a real sensor's readout has.\n"
                     "\n"
                     "t_us is sub-frame interpolated: log intensity is taken to ramp\n"
                     "linearly between two consecutive detector frames and each threshold\n"
                     "crossing is stamped where it crosses, so one frame's events span\n"
                     "(previous frame_time_us, this one] rather than sharing a value.\n"
                     "Rows come back sorted ascending by (t_us, y, x, polarity) — time\n"
                     "order like a real readout, and deterministic despite the GPU's\n"
                     "atomic append order being scheduler-dependent.")
                .def_property("events_only_mode",
                              [](PyVulkanRenderer& r) { return r.native().eventsOnlyMode(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setEventsOnlyMode(v); },
                              "Present the event visualisation INSTEAD of the shaded scene.\n"
                              "Leave it off if you also want read_pixels()/AOVs from the same\n"
                              "frames — the detector runs either way. Forces the 'shaded'\n"
                              "event_camera_source (no final frame exists to read).")
                .def_property("event_camera_source",
                              [](PyVulkanRenderer& r) -> std::string {
                                  switch (r.native().eventCameraSource()) {
                                      case VulkanRenderer::EventCameraSource::Final: return "final";
                                      default: return "shaded";
                                  }
                              },
                              [](PyVulkanRenderer& r, const std::string& v) {
                                  if (v == "shaded") r.native().setEventCameraSource(VulkanRenderer::EventCameraSource::Shaded);
                                  else if (v == "final") r.native().setEventCameraSource(VulkanRenderer::EventCameraSource::Final);
                                  else throw std::invalid_argument("event_camera_source: expected 'shaded' or 'final'");
                              },
                              "What the detector looks at. 'shaded' (default): a deterministic\n"
                              "Lambert proxy of the raster G-buffer — directional lights +\n"
                              "ambient + emissive, no specular / transmission / point lights /\n"
                              "GI. Noise-free and jitter-free (a static scene emits nothing),\n"
                              "but only silhouettes and diffuse texture fire: water glitter,\n"
                              "backlit sails and light flashes are invisible to it. 'final': the\n"
                              "presented frame — the same pixels read_pixels() returns, post\n"
                              "TAA / upscale / tonemap — box-averaged to the sensor resolution\n"
                              "(a DVS pixel integrates its photodiode area). Everything the\n"
                              "picture shows fires; it inherits the picture's temporal residue\n"
                              "(denoiser, auto-exposure drift) and TAA jitter stays on. A switch\n"
                              "while enabled re-latches the per-pixel reference on the next\n"
                              "frame (no burst). Ignored under events_only_mode.")
                // Per-frame CPU/GPU pass timings (milliseconds) — see
                // VulkanRenderer::FrameTimings. For perf triage from python.
                .def_property_readonly("frame_timings",
                                       [](PyVulkanRenderer& r) {
                                           const auto t = r.native().lastFrameTimings();
                                           py::dict d;
                                           d["shade_ms"] = t.pathTraceMs;
                                           d["denoise_ms"] = t.denoiseMs;
                                           d["taa_ms"] = t.taaMs;
                                           d["raster_gbuf_ms"] = t.rasterGbufMs;
                                           d["gbuf_resolve_ms"] = t.gbufResolveMs;
                                           d["shade_b_ms"] = t.shadeBMs;
                                           d["overlay_ms"] = t.overlayMs;
                                           d["dof_ms"] = t.dofMs;
                                           d["froxel_ms"] = t.froxelMs;
                                           // The Gaussian-splat pass and the three stages that
                                           // partition it (first splat cloud of the frame only).
                                           d["splat_ms"] = t.splatMs;
                                           d["splat_project_ms"] = t.splatProjectMs;
                                           d["splat_sort_ms"] = t.splatSortMs;
                                           d["splat_raster_ms"] = t.splatRasterMs;
                                           // ParticleField: the density scatter and the device emitter.
                                           d["particle_density_ms"] = t.particleDensityMs;
                                           d["particle_emit_ms"] = t.particleEmitMs;
                                           // Ocean / DisplacedMesh update, by stage (first displaced
                                           // mesh of the frame only): spectrum + IFFT, the vertex and
                                           // normal displacement, the foam accumulator, the BLAS refit.
                                           d["ocean_fft_ms"] = t.oceanFftMs;
                                           d["ocean_displace_ms"] = t.oceanDisplaceMs;
                                           d["ocean_foam_ms"] = t.oceanFoamMs;
                                           d["ocean_blas_ms"] = t.oceanBlasMs;
                                           // the shore: its maps when retaken, and its foam's source
                                           d["ocean_shore_ms"] = t.oceanShoreMs;
                                           d["ocean_wash_ms"] = t.oceanWashMs;
                                           // the wake field's step, and its ripples apart
                                           d["ocean_wake_ms"] = t.oceanWakeMs;
                                           d["ocean_ripples_ms"] = t.oceanRipplesMs;
                                           // thrown water (ParticleField.create_spray): its step, light and
                                           // depth order; its sprites' fill is in billboard_layer_ms
                                           d["spray_ms"] = t.sprayMs;
                                           // Half-res RT AO + bent normals (rtao.comp);
                                           // 0 unless deferred AO is enabled.
                                           d["rtao_ms"] = t.rtaoMs;
                                           // The half-res sun fog march (fog_march_half_res); 0 when off.
                                           d["fog_march_ms"] = t.fogMarchMs;
                                           // The half-res GI gather; 0 under Ray Reconstruction.
                                           d["gi_gather_ms"] = t.giGatherMs;
                                           // The fast mode's half-resolution rays (shadows, bounce light); 0 out of it.
                                           d["fast_light_ms"] = t.fastLightMs;
                                           // The net of light under a River; 0 without one, or without murk.
                                           d["river_net_ms"] = t.riverNetMs;
                                           // The primary's field billboards into the HDR sprite
                                           // layer (their fill); 0 without field billboards.
                                           d["billboard_layer_ms"] = t.billboardLayerMs;
                                           // The shadow-map pass (shadow_mode 'sm'); 0 otherwise.
                                           d["shadow_maps_ms"] = t.shadowMapsMs;
                                           // Virtualized geometry: cluster cull + triangle expansion
                                           // (the cluster draws are inside raster_gbuf_ms).
                                           d["cluster_cull_ms"] = t.clusterCullMs;
                                           d["instance_expand_ms"] = t.instanceExpandMs;
                                           // Staging (or interop-export) -> vertex/normal copies +
                                           // the batched BLAS refit, for every graduated CPU
                                           // deformer and every enable_vertex_interop mesh. This is
                                           // the column the interop path lands in.
                                           d["dyn_geom_refit_ms"] = t.dynGeomRefitMs;
                                           // The probe-GI round-robin update and the per-frame TLAS refit.
                                           d["probe_gi_ms"] = t.probeGiMs;
                                           d["tlas_refit_ms"] = t.tlasRefitMs;
                                           d["gpu_total_ms"] = t.gpuTotalMs;
                                           d["gpu_pass_sum_ms"] = t.gpuPassSumMs;
                                           d["cpu_ensure_scene_ms"] = t.cpuEnsureSceneMs;
                                           d["cpu_record_ms"] = t.cpuRecordMs;
                                           d["cpu_frame_ms"] = t.cpuFrameMs;
                                           // renderer.count_rays: the shade's ray queries by category.
                                           if (r.native().countRays()) {
                                               static constexpr const char* kRayKeys[7] = {
                                                       "rays_sun", "rays_soft_sun", "rays_translucency", "rays_fog",
                                                       "rays_gi", "rays_reflections", "rays_other"};
                                               double total = 0.0;
                                               for (size_t k = 0; k < t.rays.size(); ++k) {
                                                   d[kRayKeys[k]] = static_cast<double>(t.rays[k]);
                                                   total += static_cast<double>(t.rays[k]);
                                               }
                                               d["rays_total"] = total;
                                               d["shadow_alpha_tests"] = static_cast<double>(t.shadowAlphaTests);
                                           }
                                           return d;
                                       })
                // The render graph's per-pass GPU table for the last completed
                // frame — see VulkanRenderer::FrameTimings::passes. A list, not
                // more keys in frame_timings: a pass name repeats across views,
                // and frame_timings' consumers format every value as a float.
                .def_property_readonly("pass_timings",
                                       [](PyVulkanRenderer& r) {
                                           const auto t = r.native().lastFrameTimings();
                                           py::list rows;
                                           for (const auto& p : t.passes)
                                               rows.append(py::make_tuple(p.name, p.view, p.gpuMs));
                                           return rows;
                                       },
                                       "Per-pass GPU times of the last completed frame: a list of "
                                       "(name, view, gpu_ms) tuples in render-graph execution order, "
                                       "every view included (view 0 is the primary, otherwise the "
                                       "add_view handle). A row spans the pass and the barriers "
                                       "before it; rows meet rather than overlap, so their sum is "
                                       "the render graph's span and gpu_total_ms minus that sum is "
                                       "the work outside the graph (HUD passes, sprites, ImGui, "
                                       "present). The first and last rows, graph.entry and "
                                       "graph.exit, are the graph's boundary barriers. Empty when "
                                       "the device has no timestamps.")
                // ── Zero-copy mesh-vertex interop (CUDA -> Vulkan) ────────────
                // Export a mesh's position/normal buffers so an external GPU
                // producer (Warp, PhysX, torch) writes them in place, with no
                // host round trip. Pair with threepp.cuda_interop.VkInteropArray,
                // which does the CUDA-side import and hands back wp.arrays.
                .def("enable_vertex_interop",
                     [](PyVulkanRenderer& r, const Mesh& mesh, std::function<void()> on_frame,
                        bool validate, bool stable_correspondence) -> py::object {
                         const auto h = r.native().enableVertexInterop(mesh, std::move(on_frame),
                                                                       validate,
                                                                       stable_correspondence);
                         // Null handle = "not ready, or not on this device" —
                         // never an exception. Same None-when-not-ready contract
                         // as GLRenderer.gl_buffer_id, and the caller polls the
                         // same way: render once, then enable.
                         if (!h.posHandle) return py::none();
                         return py::make_tuple(
                                 py::make_tuple(reinterpret_cast<uintptr_t>(h.posHandle),
                                                h.posBytes),
                                 py::make_tuple(reinterpret_cast<uintptr_t>(h.nrmHandle),
                                                h.nrmBytes));
                     },
                     py::arg("mesh"), py::arg("on_frame"), py::arg("validate") = true,
                     py::arg("stable_correspondence") = true,
                     "Export mesh.geometry's position + normal buffers for a foreign GPU "
                     "producer and arm the per-frame device write that fills them.\n\n"
                     "Returns ((pos_handle, pos_bytes), (nrm_handle, nrm_bytes)) or None.\n\n"
                     "POLL IT: the renderer's record for a mesh is created on the frame the "
                     "mesh is first drawn, so this returns None until after the first "
                     "render() — call render() once, then enable.\n\n"
                     "FIXED-CAPACITY ALLOCATION, VARIABLE DRAW: a producer whose triangle count "
                     "varies allocates its maximum once and publishes the live count with "
                     "set_draw_range — the raster path clamps to the range, the BLAS is built "
                     "over [0, start + count), and the interop copies are trimmed to match, so "
                     "no degenerate tail is needed. Changing an attribute's "
                     "count after enabling DISABLES interop for that mesh (with a warning on "
                     "stderr) rather than tearing down memory CUDA has imported.\n\n"
                     "on_frame() runs INSIDE render(), once per frame while the mesh is "
                     "visible, post-fence and pre-record, and MUST BE SYNCHRONOUS: every "
                     "kernel writing the exported buffers has to have completed when it "
                     "returns (wp.synchronize_device(device) as the last statement). That host "
                     "ordering is the only thing sequencing the foreign write against the "
                     "frame that reads it — there is no shared semaphore.\n\n"
                     "The handles are OS handles owned by the RENDERER (Win32 NT handles on "
                     "Windows): import them, but never CloseHandle them from Python — "
                     "disable_vertex_interop / renderer teardown releases them. The layout is "
                     "tightly-packed float xyz (12-byte stride, wp.vec3), and *_bytes is the "
                     "ALLOCATION size, which may exceed count*12 — write only the real range.\n\n"
                     "validate=True (default) runs a GPU finiteness pass over the exported "
                     "positions each frame, rewriting non-finite vertices as degenerates. Leave "
                     "it on unless the producer is trusted: a NaN reaching the BLAS build is a "
                     "device-lost (GPU reset) on NVIDIA, not an error return.\n\n"
                     "stable_correspondence=True (default) means vertex i is the SAME surface "
                     "point every frame (a deforming fixed-topology mesh — cloth, a soft body); "
                     "per-vertex motion vectors then come from the previous frame's positions. "
                     "Pass False for a producer that RE-TRIANGULATES each frame (a marching-"
                     "cubes soup: one changed cell shifts every later vertex slot) — that "
                     "history is noise there, so the mesh reprojects as world-static and the "
                     "temporal passes (TAA/upscaler, reflection denoiser) stop flickering on "
                     "the regions that changed.")
                .def("disable_vertex_interop",
                     [](PyVulkanRenderer& r, const Mesh& mesh) {
                         // Drains the device — the exports may still be a
                         // transfer source for an in-flight frame — so this is a
                         // teardown call, not a per-frame one, and it releases
                         // the GIL for the stall like every other stalling def
                         // here. Dropping the Python callback happens inside:
                         // pybind11's func_handle re-acquires the GIL to destroy
                         // it, which is exactly why this file uses the
                         // std::function caster.
                         py::gil_scoped_release release;
                         r.native().disableVertexInterop(mesh);
                     },
                     py::arg("mesh"),
                     "Release the exports and return the mesh to the CPU attribute path. STOP "
                     "the foreign writes first — nothing here can wait on a CUDA stream. Close "
                     "the importing VkInteropArrays before calling this.")
                .def("set_stable_correspondence",
                     [](PyVulkanRenderer& r, const Mesh& mesh, bool stable) {
                         r.native().setStableCorrespondence(mesh, stable);
                     },
                     py::arg("mesh"), py::arg("stable"),
                     "enable_vertex_interop's stable_correspondence switch for the HOST "
                     "attribute path (update_attribute). stable=False for a mesh re-uploaded "
                     "every frame as a re-triangulated soup (marching cubes): its vertex slots "
                     "are not the same surface points frame to frame, so per-vertex motion "
                     "vectors are noise and the temporal passes boil wherever the soup "
                     "changed. The mesh then reprojects as world-static. Remembered per "
                     "geometry; may be called before the first render.")
                // ── Zero-copy FRAMES OUT (Vulkan -> CUDA) ─────────────────────
                // The reverse direction: the renderer publishes what it drew
                // into external-memory buffers a torch policy reads as tensors.
                // Pair with threepp.torch_frames.FrameTensors, which does the
                // CUDA import and the tensor wrapping.
                .def("enable_frame_interop", &PyVulkanRenderer::enable_frame_interop,
                     py::arg("view") = 0u,
                     py::arg("channels") = py::make_tuple("color", "depth"),
                     "Export this view's per-frame images as CUDA-importable buffers and arm "
                     "the device-to-device copies that fill them.\n\n"
                     "channels: any of 'color', 'depth', 'normal', 'motion', 'ids', 'albedo', "
                     "'splat_depth' (or FrameChannel values). view=0 is the primary; anything "
                     "else must be a live add_view handle.\n\n"
                     "Returns a list of dicts, one per EXPORTABLE channel — duplicates collapse "
                     "and unexportable ones are skipped ('splat_depth' while the AOV is "
                     "unallocated — neither set_splat_depth_aov nor the overlay-occlusion latch), "
                     "so match on the 'channel' key. Each dict carries handle, size_bytes, "
                     "width, height, bytes_per_pixel and (for 'color') bgra. An EMPTY list means "
                     "nothing could be exported: before the first render(), on a stale view "
                     "handle, or on a device with no external-memory extension (one line on "
                     "stderr) — the fallback is the read_* host readback path.\n\n"
                     "CALL IT AFTER THE FIRST render(): the exports are sized from the "
                     "G-buffer / swapchain extents, which exist only once a frame has run.\n\n"
                     "SYNC: render() -> sync_frame_interop() -> read the tensors -> next "
                     "render(). Host ordering is the only cross-API synchronization; there is "
                     "no shared semaphore. The buffers hold zeros until the next render() "
                     "copies into them. Inside canvas.animate, sync_frame_interop() ends the "
                     "frame: render a HUD or pane before it.\n\n"
                     "SINGLE-BUFFERED: the tensors are live views of renderer memory that the "
                     "next render() overwrites. Clone what you need to keep.\n\n"
                     "INVALIDATION: a resize, render_scale, gbuffer MSAA or splat_depth_aov "
                     "toggle, or removing the view DISABLES interop for that view (one warning "
                     "on stderr) rather than reallocating under a live import — re-enable and "
                     "re-import. The handles are OS handles owned by the RENDERER: import them, "
                     "never CloseHandle them from Python.")
                .def("disable_frame_interop", &PyVulkanRenderer::disable_frame_interop,
                     py::arg("view") = 0u,
                     "Release this view's frame-interop exports. Close the importing tensors "
                     "FIRST (FrameTensors.close() does both in the right order) — freeing the "
                     "Vulkan allocation under a live CUDA mapping reports as nothing at all.")
                .def("sync_frame_interop", &PyVulkanRenderer::sync_frame_interop,
                     "Block until the last submitted frame's interop copies have completed. "
                     "Waits ONE frame fence, not the whole device: a single queue signals "
                     "fences in submission order, so this retires every earlier frame too. "
                     "False before the first frame.")
                .def("frame_interop_active", &PyVulkanRenderer::frame_interop_active,
                     py::arg("view") = 0u,
                     "Is this view's frame interop still armed? False after an "
                     "invalidation (a resize, render_scale, ...) tore the exports down — "
                     "the one way to notice without reading stderr. FrameTensors.stale "
                     "is this, negated.")
                .def("read_gbuffer_aov_raw", &PyVulkanRenderer::read_gbuffer_aov_raw,
                     py::arg("aov"), py::arg("view") = 0u,
                     "The raw bytes of one G-buffer attachment of the last rendered frame as "
                     "(H, W, bytes_per_pixel) uint8, or None. Inside canvas.animate the read "
                     "ends the frame, as read_pixels() does. No decode: this is the host "
                     "readback the zero-copy frame-interop path is checked byte-for-byte "
                     "against. Applications want read_depth / read_instance_ids / "
                     "read_aovs_typed instead.")
                // ── Zero-copy GPU-particle interop (CUDA -> Vulkan) ───────────
                // The ParticleField sibling of enable_vertex_interop: export an
                // Ownership.Interop field's ONE positions allocation so a Warp /
                // PhysX / torch kernel writes ParticlePos in place. 16-byte
                // slots, i.e. wp.vec4 with no repack — simpler than the vertex
                // path's 12-byte stride. Pair with
                // threepp.cuda_interop.VkInteropArray.
                .def("enable_particle_field_interop",
                     [](PyVulkanRenderer& r, ParticleField& field,
                        std::function<void()> device_copy) -> py::object {
                         const auto h = r.native().enableParticleFieldInterop(
                                 field, std::move(device_copy));
                         // Empty handle = "not yet, or this device cannot export"
                         // — never an exception, same None-when-not-ready
                         // contract as enable_vertex_interop. On the
                         // cannot-export leg the field is left in
                         // host_fallback() and submit() becomes legal on it.
                         if (!h.osHandle) return py::none();
                         // Config.attributes appends TWO more entries rather
                         // than changing the shape of the first two: existing
                         // callers unpack h[0], h[1] and keep working, and a
                         // field with attributes can never import its positions
                         // without its colours because both come from one call.
                         if (!h.attrHandle)
                             return py::make_tuple(reinterpret_cast<uintptr_t>(h.osHandle),
                                                   h.sizeBytes);
                         return py::make_tuple(reinterpret_cast<uintptr_t>(h.osHandle),
                                               h.sizeBytes,
                                               reinterpret_cast<uintptr_t>(h.attrHandle),
                                               h.attrSizeBytes);
                     },
                     py::arg("field"), py::arg("device_copy"),
                     "Export an Ownership.Interop ParticleField's positions allocation and arm "
                     "the per-frame device-to-device copy that fills it.\n\n"
                     "Returns (os_handle, size_bytes) — or, when the field was created with "
                     "Config.attributes, (os_handle, size_bytes, attr_handle, attr_size_bytes): "
                     "the second allocation is the per-particle vec4 appearance buffer (rgb = "
                     "linear HDR radiance), imported and written exactly like the positions and "
                     "snapshotted by the same per-frame copy. Or None when the device has no "
                     "external-memory extension — in which case the field is left in "
                     "host_fallback() and submit() is legal on it, so the caller drops to the "
                     "HostRing path rather than failing.\n\n"
                     "CALL IT AFTER THE FIRST render(): the field's device state and this "
                     "renderer's field pass are both created on the frame the field is first "
                     "seen, so this returns None until then — render once, then enable.\n\n"
                     "device_copy() runs INSIDE render(), once per frame, pre-record, and MUST "
                     "BE SYNCHRONOUS (wp.copy(...) then wp.synchronize_device(device) as the "
                     "last statement, or cuMemcpyDtoDAsync + cuStreamSynchronize). That host "
                     "ordering is the only thing sequencing the foreign write against the frame "
                     "that reads it — there is no shared semaphore.\n\n"
                     "The handle is an OS handle owned by the RENDERER (a Win32 NT handle on "
                     "Windows): import it, but never CloseHandle it from Python. The layout is "
                     "ParticlePos — 16-byte xyzw slots, byte-identical to wp.vec4 and to "
                     "PxVec4 — and w < 0 is the DEAD sentinel every consumer tests. "
                     "size_bytes is the ALLOCATION size and may exceed capacity*16.\n\n"
                     "Liveness is the sim's job here: set_live_count(capacity) once and let the "
                     "kernel write w < 0 for dead slots. An Interop field forfeits "
                     "reproducibility and every emitter-derived feature (age fade, size taper, "
                     "colour ramp, surface landing) — it is positions, a radius and an "
                     "orientation set, and that is the whole model.")
                // ── Physical camera + photometric light units ─────────────────
                .def_property("physical_camera",
                              [](PyVulkanRenderer& r) { return r.native().physicalCamera(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setPhysicalCamera(v); },
                              "Derive exposure from aperture/shutter/ISO (EV100) instead of "
                              "tone_mapping_exposure; the HDR target is pre-exposed so 100k-lux "
                              "daylight survives fp16. Defaults = sunny-16 (f/16, 1/125 s, ISO "
                              "100). Pair with physical_light_units. Default off.")
                .def("set_camera_exposure",
                     [](PyVulkanRenderer& r, float aperture, float shutter, float iso) {
                         r.native().setCameraExposure(aperture, shutter, iso);
                     },
                     py::arg("aperture") = 16.f, py::arg("shutter") = 1.f / 125.f,
                     py::arg("iso") = 100.f,
                     "Camera exposure triplet (used while physical_camera is on): "
                     "f-number, shutter seconds, ISO.")
                .def_property("exposure_compensation",
                              [](PyVulkanRenderer& r) { return r.native().exposureCompensation(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setExposureCompensation(v); },
                              "EV compensation while physical_camera is on (+1 doubles brightness).")
                .def_property("physical_light_units",
                              [](PyVulkanRenderer& r) { return r.native().physicalLightUnits(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setPhysicalLightUnits(v); },
                              "Interpret light intensities photometrically: directional = lux "
                              "(sun ~100000), point/spot = lumens, rect/emissive = nits. Default off.")
                .def("set_rolling_shutter",
                     [](PyVulkanRenderer& r, bool enabled, float readout) {
                         VulkanRenderer::RollingShutter s;
                         s.enabled = enabled;
                         s.readout = readout;
                         r.native().setRollingShutter(s);
                     },
                     py::arg("enabled") = true, py::arg("readout") = 1.f,
                     "Rolling shutter: row y is read (y/(H-1) - 0.5) * readout frame intervals "
                     "from the rendered instant, so moving things lean and propellers bend. "
                     "readout is the row scan time as a fraction of the frame interval (0 = "
                     "global shutter). Gathered from one frame along its motion vectors: an "
                     "approximation that tears briefly at occlusion edges, and the sky (no "
                     "motion vectors) does not shear. The AOV readback applies the same "
                     "displacement, so labels stay on their pixels. Not applied to a 'fisheye' "
                     "lens. Headless, step the scene once per render(): a second frame of an "
                     "unchanged scene carries no motion. Default off.")
                .def_property_readonly("rolling_shutter",
                                       [](PyVulkanRenderer& r) {
                                           const auto s = r.native().rollingShutter();
                                           py::dict o;
                                           o["enabled"] = s.enabled;
                                           o["readout"] = s.readout;
                                           return o;
                                       },
                                       "Current rolling-shutter settings as a dict.")
                // ── Two-phase GPU occlusion culling ───────────────────────────
                .def_property("occlusion_culling",
                              [](PyVulkanRenderer& r) { return r.native().occlusionCulling(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setOcclusionCulling(v); },
                              "Two-phase GPU occlusion culling: hidden objects stop paying "
                              "raster cost (phase-2 same-frame recovery, no popping). Works "
                              "with gbuffer_msaa. Wins scale with occlusion (interiors, city "
                              "blocks). Default off.")
                // ── Depth of field (thin lens, post) ──────────────────────────
                .def_property("depth_of_field",
                              [](PyVulkanRenderer& r) { return r.native().depthOfField(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setDepthOfField(v); },
                              "Thin-lens bokeh on the HDR scene (before bloom/TAA). CoC comes "
                              "from the camera: set_camera_exposure's f-number (independent of "
                              "physical_camera), FOV-derived focal length, focus_distance. "
                              "Default off (zero cost).")
                .def_property("focus_distance",
                              [](PyVulkanRenderer& r) { return r.native().focusDistance(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setFocusDistance(v); },
                              "Focus plane distance in scene units/meters (default 10).")
                // ── White balance + colour grade (post composite) ─────────────
                .def("set_white_balance",
                     [](PyVulkanRenderer& r, float temperatureK, float tint) {
                         r.native().setWhiteBalance(temperatureK, tint);
                     },
                     py::arg("temperature") = 6500.f, py::arg("tint") = 0.f,
                     "Scene-illuminant white balance: Kelvin on the Planckian locus "
                     "(6500 = neutral = off), tint green(-)/magenta(+).")
                .def("set_color_grade",
                     [](PyVulkanRenderer& r, const Vector3& lift, const Vector3& gamma,
                        const Vector3& gain, float saturation, float contrast) {
                         VulkanRenderer::ColorGrade g;
                         g.lift = lift;
                         g.gamma = gamma;
                         g.gain = gain;
                         g.saturation = saturation;
                         g.contrast = contrast;
                         r.native().setColorGrade(g);
                     },
                     py::arg("lift") = Vector3(0, 0, 0), py::arg("gamma") = Vector3(1, 1, 1),
                     py::arg("gain") = Vector3(1, 1, 1), py::arg("saturation") = 1.f,
                     py::arg("contrast") = 1.f,
                     "Lift/gamma/gain wheels + saturation + contrast, baked into a 33^3 "
                     "LUT applied after the tone map. Defaults = identity = off.")
                // Denoiser toggle (SVGF à-trous + temporal accumulation). ON by
                // default. With it ON the deferred GI/AO is a stochastic ~1-spp gather
                // cleaned by the denoiser; OFF switches to the deterministic 64-ray AO
                // (noise-free, no GI colour, higher per-pixel cost).
                .def_property("denoise",
                              [](PyVulkanRenderer& r) { return r.native().denoise(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setDenoise(v); },
                              "Toggle the deferred denoiser (SVGF + temporal). Default on; while dlss runs, DLSS "
                              "Ray Reconstruction takes its place (dlss_ray_reconstruction). Off uses the "
                              "deterministic 64-ray AO (noise-free, no GI colour) and no Ray Reconstruction.")
                // Ray-traced env ambient-occlusion / 1-bounce diffuse GI. ON by
                // default. Off drops the per-pixel occlusion rays (flat ambient IBL).
                .def_property("overlay_color_grade",
                              [](PyVulkanRenderer& r) { return r.native().overlayColorGrade(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setOverlayColorGrade(v); },
                              "ParticleField sprites composited after the post stack take the white balance and "
                              "colour grade (set_white_balance, set_color_grade) as the frame does, so a sprite "
                              "lands where a graded surface colour would instead of flatter and greyer. That is "
                              "the field glow always, and the billboards on the built-in TAA path and on "
                              "secondary views. On the DLSS/FSR path the billboards are blended into the scene "
                              "before the tone map and always graded with it (ungraded over a solid-colour "
                              "background, like the background itself). "
                              "Off by default; changes nothing without a white balance or grade.")
                .def_property("overlay_depth_from_gbuffer",
                              [](PyVulkanRenderer& r) { return r.native().overlayDepthFromGbuffer(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setOverlayDepthFromGbuffer(v); },
                              "The depth the overlay passes (world sprites, overlay-layer and unlit transparent "
                              "meshes) test against comes from the G-buffer's depth, resampled by one fullscreen "
                              "triangle, instead of a second rasterization of the whole scene at display resolution "
                              "(one draw per visible entry: 1.1 ms of CPU and 0.95 ms of GPU a frame on a 265k-instance "
                              "forest). The resampled depth is at render scale and TAA-jittered, so an overlay drawn on "
                              "a surface can flicker against it: a scene with lines or wireframe materials keeps the "
                              "drawn depth regardless. Off by default.")
                .def_property("stochastic_tiling_integer_hash",
                              [](PyVulkanRenderer& r) { return r.native().stochasticTilingIntegerHash(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setStochasticTilingIntegerHash(v); },
                              "Stochastic tiling of the detail and terrain-band layers: an exact integer hash "
                              "per lattice vertex. The default float hash can give one vertex two offsets, and "
                              "the texture then steps along that lattice edge (hard straight lines at 0, 60 and "
                              "120 degrees). On removes the lines and redraws every offset, so the texture "
                              "placement of such a scene changes. Off by default.")
                .def_property_readonly("tlas_stats",
                                       [](PyVulkanRenderer& r) {
                                           const auto s = r.native().tlasStats();
                                           py::dict d;
                                           d["full_rebuilds"]       = s.fullRebuilds;
                                           d["drift_rebuilds"]      = s.driftRebuilds;
                                           d["updates"]             = s.updates;
                                           d["instances"]           = s.instances;
                                           d["structural_rebuilds"] = s.structuralRebuilds;
                                           d["slot_edits"]          = s.slotEdits;
                                           d["history_resets"]      = s.historyResets;
                                           d["environments_filtered"] = s.environmentsFiltered;
                                           d["records_pruned"]      = s.recordsPruned;
                                           d["textures_pruned"]     = s.texturesPruned;
                                           d["texture_slots_in_use"]   = s.textureSlotsInUse;
                                           d["texture_slot_fallbacks"] = s.textureSlotFallbacks;
                                           d["sprite_textures"]        = s.spriteTextures;
                                           d["screen_sprite_atlases"]  = s.screenSpriteAtlases;
                                           d["admissions_deferred"] = s.admissionsDeferred;
                                           d["admissions_landed"]   = s.admissionsLanded;
                                           d["swap_edits"]          = s.swapEdits;
                                           d["slot_pool_growths"]   = s.slotPoolGrowths;
                                           d["slot_capacity"]       = s.slotCapacity;
                                           d["slot_deltas"]         = s.slotDeltas;
                                           d["flat_checks"]         = s.flatChecks;
                                           d["versioned_deltas"]    = s.versionedDeltas;
                                           d["moving_entries"]      = s.movingEntries;
                                           return d;
                                       },
                                       "Scene build counters since the renderer was made: TLAS full builds and "
                                       "refits, the instance count of the latest one; drift_rebuilds (of the full "
                                       "builds, the ones made because instances had moved so far that the refitted "
                                       "tree cost the rays more than a new one); structural_rebuilds (the "
                                       "entry list re-derived behind a device drain: a skinned, displaced, "
                                       "morphed or tet mesh or a ParticleField added or removed, a mesh "
                                       "changing class), slot_edits (meshes added or removed, a GrassMesh "
                                       "among them, an InstancedMesh count changed, a first show, "
                                       "a geometry, material or texture swap: written into the entry slots in "
                                       "place, no "
                                       "drain) and history_resets (temporal histories wiped: a new environment, "
                                       "a resize, reset_temporal_history; never an object added or removed), "
                                       "environments_filtered (HDR environment textures filtered for the "
                                       "reflections; the previous one is kept, so going back to it does not "
                                       "count unless it was edited meanwhile), "
                                       "records_pruned and textures_pruned (geometries and textures that died, "
                                       "freed by a slot edit without a rebuild), texture_slots_in_use (of 2048), "
                                       "texture_slot_fallbacks (textures that found no slot and drew without "
                                       "their map), sprite_textures and screen_sprite_atlases (images held now "
                                       "for world-space Sprite, ParticleSprites and ParticleField billboard "
                                       "textures, and for screen-space Sprites; each goes when its texture is "
                                       "disposed of), admissions_deferred (meshes that arrived hidden and were "
                                       "admitted over the following frames), admissions_landed (of those, "
                                       "landed while still hidden), swap_edits (a geometry, material or "
                                       "texture swapped on a mesh, taken by a slot edit), "
                                       "slot_pool_growths (slot edits that outgrew the slot pool and grew "
                                       "it in place, no device wait), slot_capacity (the entries the "
                                       "pool holds now, see reserve_entry_slots), flat_checks (frames with nothing added, removed or "
                                       "swapped settled with no walk of the scene graph), versioned_deltas (slot deltas "
                                       "that visited only the subtrees whose structure moved), slot_deltas (slot edits "
                                       "taken edit-proportionally: only the nodes and spans that changed "
                                       "found and placed) and moving_entries (the entries the last frame "
                                       "treated as moving: moved, shown or hidden in the last 30 frames, their "
                                       "shadow, GI and reflection histories kept short; an instance-matrix "
                                       "edit counts only the instances whose matrix changed).")
                .def("reserve_entry_slots",
                     [](PyVulkanRenderer& r, uint32_t entries) { r.native().reserveEntrySlots(entries); },
                     py::arg("entries"),
                     "Size the slot pool (the entry-indexed GPU buffers stable entry slots write "
                     "into) for at least `entries` mesh entries, one per mesh and one per "
                     "InstancedMesh instance. A streamed world that knows how much it will hold at "
                     "once calls it before it streams: the first scene build lays the pool out at "
                     "that size, or the next slot edit grows it there, instead of growing as it "
                     "fills. Never shrinks the pool. tlas_stats['slot_capacity'] says what it "
                     "holds.")
                .def("admitted",
                     [](PyVulkanRenderer& r, const Object3D& mesh) { return r.native().admitted(mesh); },
                     py::arg("mesh"),
                     "Whether the mesh's admission has landed: it has renderer entries (its BLAS, its "
                     "textures uploaded, its rows written), so showing it is a flip of its visibility "
                     "and nothing more. A mesh added hidden with resident = True is admitted over the "
                     "frames after it was added; until this says True, showing it pays that admission "
                     "on the frame of the show. A streamed world shows a prefetched cell once its "
                     "meshes are admitted. False for a mesh the renderer holds no entries for (not "
                     "rendered yet, removed, or hidden before its first render without resident). As "
                     "of the last render().")
                .def_property("deferred_ao",
                              [](PyVulkanRenderer& r) { return r.native().deferredAO(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setDeferredAO(v); },
                              "Toggle ray-traced ambient occlusion / diffuse GI. Default on.")
                .def_property("downwash",
                              [](PyVulkanRenderer& r) { return r.native().downwash(); },
                              [](PyVulkanRenderer& r, std::shared_ptr<Downwash> d) { r.native().setDownwash(std::move(d)); },
                              "The rotor downwash (threepp.Downwash) the water (MeshStandardMaterial.ripples), every "
                              "GrassMesh and the Renderer-owned particle emitters react to, or None (the default). Read "
                              "every frame: move a jet by editing its Source.")
                .def_property("unlit_fog_scatter",
                              [](PyVulkanRenderer& r) { return r.native().unlitFogScatter(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setUnlitFogScatter(v); },
                              "Volumetric in-scatter on unlit surfaces (MeshBasicMaterial). Off by default: an "
                              "unlit pixel gets the fog's extinction and ambient scatter only, so a basic-material "
                              "tree behind sunlit haze reads as a cut-out. True adds the cloud layer, point-light "
                              "glow, spot beams and sun shafts in front of it, as lit surfaces get them.")
                .def_property("indirect_opaque_cutouts",
                              [](PyVulkanRenderer& r) { return r.native().indirectOpaqueCutouts(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setIndirectOpaqueCutouts(v); },
                              "The indirect rays and alpha-tested cutouts. False (the default): the GI bounce, the "
                              "probe sweep and the ambient-occlusion rays pass a cutout's transparent texels inside "
                              "their traversal, as the shadow ray, the reflections and the path tracer do, up to 8 "
                              "of them, and pay a material read, a UV fetch and a texture sample per texel passed. "
                              "True: they take the first cutout they meet as a hit, transparent texel or not, so "
                              "under a card tree's crown they see a closed roof (no sky, no bounce from the lit "
                              "leaves above, black occlusion) and a decal or cut-out sign darkens its whole square.")
                .def_property("fog_shadow_opaque_cutouts",
                              [](PyVulkanRenderer& r) { return r.native().fogShadowOpaqueCutouts(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setFogShadowOpaqueCutouts(v); },
                              "The volumetric sun march (shafts, aerial glow) traces a shadow ray at each of its 16 steps. True (the default) makes a fog shadow ray commit on its first hit, so an alpha-tested crown is an opaque blob to the fog: gaps between crowns still make the shafts, surface shadows keep their shapes, and a forest of card trees costs half the frame it did. False alpha-tests every cutout card the ray crosses, as the surface shadows do: exact, for a scene whose cutouts are sparse and large (a chain-link fence, a net, a railing) and would otherwise wall off the fog.")
                // World-space irradiance probe grid (DDGI-lite): multi-bounce GI, and
                // the switch from cosmetic to MEASURED ambient — enclosed interiors
                // stop being "lit with no light" (ungated ambient/env-specular) and
                // receive only what actually bounces in through openings. Default ON;
                // converges over a few dozen frames after enable/scene load.
                // The GPU-driven instance producers (plans/gpu-driven-instances.md
                // stages 1, 2, 4 and 5) as one switch: the expansion feeds the
                // other two, and an A/B on real content wants all of them.
                .def_property("gpu_instances",
                              [](PyVulkanRenderer& r) { return r.native().gpuDrawGeneration(); },
                              [](PyVulkanRenderer& r, bool v) {
                                  r.native().setGpuInstanceExpansion(v);
                                  r.native().setGpuDrawGeneration(v);
                                  r.native().setGpuTlasInstances(v);
                              },
                              "The instanced meshes' per-frame work on the GPU: their world matrices, G-buffer draw records (frustum cull included) and ray-tracing instances written by compute instead of the CPU, byte for byte the CPU's. Off by default; a script can A/B it on its own content.")
                // Virtualized geometry (clusters of up to 128 triangles with a hierarchy of simplified levels; the primary
                // view draws, per frame, the clusters in view at the level whose error is at most `virtualized_error_px`).
                .def_property("virtualized_geometry",
                              [](PyVulkanRenderer& r) { return r.native().virtualizedGeometry(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setVirtualizedGeometry(v); },
                              "Static opaque meshes (and instanced meshes) with enough triangles are cut into clusters with a hierarchy of simplified levels, built on worker threads, and the primary view draws only the clusters in its frustum, at the level whose error is at most virtualized_error_px: the triangles drawn follow the pixels, not the triangles in the scene. Until a mesh's hierarchy is built it draws the ordinary way. Secondary views, sensors, shadow maps and all rays keep the full-resolution mesh. Works with occlusion_culling and overlays; not with gpu_instances (virtualized_stats counts the frames drawn the ordinary way). On by default; False draws every mesh from its own triangles.")
                .def_property("triangle_view",
                              [](PyVulkanRenderer& r) { return r.native().triangleView(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setTriangleView(v); },
                              "Colour every triangle the primary view draws, in place of the materials' albedo (the lighting stays): a virtualized mesh shows the clusters' triangles, any other mesh its own. Off by default.")
                .def_property("virtualized_error_px",
                              [](PyVulkanRenderer& r) { return r.native().virtualizedErrorPx(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setVirtualizedErrorPx(v); },
                              "The error a virtualized mesh's drawn cluster may show, in pixels (default 1). 0 draws level 0 only: the triangles of the mesh itself, in cluster order.")
                .def_property("virtualized_min_triangles",
                              [](PyVulkanRenderer& r) { return r.native().virtualizedMinTriangles(); },
                              [](PyVulkanRenderer& r, unsigned int v) { r.native().setVirtualizedMinTriangles(v); },
                              "A mesh is virtualized when its triangles times its instances reach this number (default 20000) and it has at least 256 triangles.")
                .def_property("virtualized_cache_dir",
                              [](PyVulkanRenderer& r) { return r.native().virtualizedCacheDir(); },
                              [](PyVulkanRenderer& r, const std::string& v) { r.native().setVirtualizedCacheDir(v); },
                              "Where finished cluster hierarchies are kept between runs: one file per content hash, builder version and parameters, so a scene that comes back finds its hierarchies in milliseconds instead of building them. The user cache dir by default (THREEPP_VULKAN_CLUSTER_CACHE=<dir> moves it, =0 turns it off); '' turns it off. Applies to hierarchies started afterwards.")
                .def_property("virtualized_cache_limit_mb",
                              [](PyVulkanRenderer& r) { return r.native().virtualizedCacheLimitMb(); },
                              [](PyVulkanRenderer& r, unsigned int v) { r.native().setVirtualizedCacheLimitMb(v); },
                              "The most the cluster cache directory keeps, in megabytes (default 4096; 0 = no limit): when a hierarchy is written, and when the directory is first used, the oldest files are deleted until the rest fit (a file that is read counts as new). THREEPP_VULKAN_CLUSTER_CACHE_MB sets the starting value.")
                .def("prepare_textures",
                     [](PyVulkanRenderer& r, Object3D& object) { r.native().prepareTextures(object); }, py::arg("object"),
                     "Start on the textures of every mesh under `object` (mip chains and block compression, most of a first frame's time) on worker threads and return at once: for a scene that is loaded in parts, while the rest of it is still being made. The frame that first draws them takes them ready, or waits for what is left. A texture must not be edited before that frame.")
                .def("wait_for_virtualization",
                     [](PyVulkanRenderer& r) {
                         py::gil_scoped_release release;
                         r.native().waitForVirtualization();
                     },
                     "Block until every cluster hierarchy being built has landed (and been written to the cache), for tests and films that want the same picture every run. A frame never waits on its own.")
                .def_property_readonly("virtualized_stats",
                                       [](PyVulkanRenderer& r) {
                                           const auto s = r.native().virtualizedStats();
                                           py::dict d;
                                           d["hierarchies_built"] = s.hierarchiesBuilt;
                                           d["hierarchies_in_flight"] = s.hierarchiesInFlight;
                                           d["hierarchies_failed"] = s.hierarchiesFailed;
                                           d["cache_hits"] = s.cacheHits;
                                           d["runs_drawn"] = s.meshesDrawn;
                                           d["hierarchy_bytes"] = s.hierarchyBytes;
                                           d["scratch_bytes"] = s.scratchBytes;
                                           d["clusters_visible"] = s.clustersVisible;
                                           d["clusters_hidden"] = s.clustersHidden;
                                           d["triangles_drawn"] = s.trianglesDrawn;
                                           d["threads_culled"] = s.threadsCulled;
                                           d["list_overflows"] = s.listOverflows;
                                           d["ceiling_fallbacks"] = s.ceilingFallbacks;
                                           d["standard_frames"] = s.standardFrames;
                                           d["visibility_buffer"] = s.visibilityBuffer;
                                           d["build_seconds"] = s.buildSeconds;
                                           d["upload_seconds"] = s.uploadSeconds;
                                           return d;
                                       },
                                       "What virtualized geometry did: hierarchies built (cache_hits of them from the disk cache) / in flight / failed, runs of instances drawn from clusters, the memory the landed hierarchies hold now (hierarchy_bytes: one that was dropped or freed is not counted) and that of the pass's lists, and last frame's measurement (clusters kept, clusters left out because other things hide them, triangles drawn, (instance, cluster) pairs tested; one frame behind), list_overflows (frames the lists ran out), ceiling_fallbacks (frames whose cluster work passed what the cull addresses, 2^32 pairs or 2^22 runs, and were drawn the ordinary way), standard_frames (frames with hierarchies ready that drew the ordinary way all the same: gpu_instances, the frames after a ceiling fallback) and visibility_buffer (the last frame was drawn as one: first which triangle each pixel shows, then each pixel's surface once; it is where the view holds a triangle for every four pixels or more).")
                .def_property("cutout_ray_distance",
                              [](PyVulkanRenderer& r) { return r.native().cutoutRayDistance(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setCutoutRayDistance(v); },
                              "Beyond this distance from the camera an alpha-cutout surface (a leaf "
                              "card) is opaque to the rays that test cutouts (shadows, bounce light, ambient "
                              "occlusion, probes, reflections): the first card a ray meets stops it, with no "
                              "alpha test. What the camera sees of the surface itself keeps its holes. "
                              "0 (the default) is off.")
                .def_property("cutout_ray_cap",
                              [](PyVulkanRenderer& r) { return r.native().cutoutRayCap(); },
                              [](PyVulkanRenderer& r, unsigned int v) {
                                  r.native().setCutoutRayCap(v, r.native().cutoutRayCapFrom());
                              },
                              "A shadow ray counts as blocked once it has passed this many transparent "
                              "texels of alpha-cutout surfaces (leaf cards). 0 (the default) is off, "
                              "15 the most.")
                .def_property("cutout_ray_cap_from",
                              [](PyVulkanRenderer& r) { return r.native().cutoutRayCapFrom(); },
                              [](PyVulkanRenderer& r, float v) {
                                  r.native().setCutoutRayCap(r.native().cutoutRayCap(), v);
                              },
                              "The distance from the eye from which cutout_ray_cap holds (0 = "
                              "everywhere): nearer shadows are exact.")
                .def_property("sun_soft_distance",
                              [](PyVulkanRenderer& r) { return r.native().sunSoftDistance(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setSunSoftDistance(v); },
                              "Metres from the eye past which the soft sun's penumbra is not refined: "
                              "where its 3 probe rays disagree they return their mean instead of tracing "
                              "13 more, and the denoiser smooths it. 0 (the default) refines everywhere.")
                .def_property("fog_march_steps",
                              [](PyVulkanRenderer& r) { return r.native().fogMarchSteps(); },
                              [](PyVulkanRenderer& r, unsigned int v) { r.native().setFogMarchSteps(v); },
                              "The most shadow-traced steps a pixel takes in the sun's volumetric fog march "
                              "(the shafts through height fog), one ray each: 1 to 64, default 12. They stand "
                              "where the haze is, and a pixel with little haze before it takes fewer.")
                .def_property("fog_march_half_res",
                              [](PyVulkanRenderer& r) { return r.native().fogMarchHalfRes(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setFogMarchHalfRes(v); },
                              "Run the sun's fog march at half resolution in a pass of its own (frame_timings "
                              "fog_march_ms), each pixel blended with its reprojected history (about ten "
                              "frames, the sky's too), and upsampled by matching "
                              "each pixel's distance; a pixel with no match (the sky between leaves) marches "
                              "its own. Ray-traced shadows only. Off by default.")
                .def_property("fog_march_rt_range",
                              [](PyVulkanRenderer& r) { return r.native().fogMarchRtRange(); },
                              [](PyVulkanRenderer& r, float v) { r.native().setFogMarchRtRange(v); },
                              "Metres from the eye the fog march's traced steps cover (0, the default: "
                              "the whole leg). With a range they sit within it, where the shafts between "
                              "near trunks are, and 8 untraced steps take the rest of the leg, lit through "
                              "the shadow maps where they cover it, else unshadowed.")
                .def_property("count_rays",
                              [](PyVulkanRenderer& r) { return r.native().countRays(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setCountRays(v); },
                              "Count the deferred shade's ray queries per frame by category into "
                              "frame_timings (rays_sun, rays_soft_sun, rays_translucency, rays_fog, "
                              "rays_gi, rays_reflections, rays_other, rays_total) and the alpha-cutout tests "
                              "their shadow rays paid (shadow_alpha_tests). Off by default; off costs nothing, "
                              "on, each pixel counts its rays and adds them up once at the end.")
                // ReSTIR DI master toggle. ON by default because it is what makes
                // many-light and emissive-geometry scenes converge at 1 spp, and it
                // is the path the renderer is tuned and golden-tested against. A
                // scene with a handful of analytic lights and no emitters is paying
                // for convergence it does not need, and the legacy per-light NEE
                // loops are cheaper there — so this is a perf lever for simple
                // scenes as much as it is an A/B for triaging emitter-sampling artifacts.
                .def_property("restir_di",
                              [](PyVulkanRenderer& r) { return r.native().restirDIEnabled(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setRestirDIEnabled(v); },
                              "ReSTIR DI (resampled importance sampling of the emitters at\n"
                              "primary surfaces, no reuse across frames or pixels) for the\n"
                              "deferred shade's next-event estimation.\n"
                              "Default on. Off falls back to the legacy per-light NEE loops:\n"
                              "cheaper with a handful of lights, markedly noisier with many.")
                .def_property("probe_gi",
                              [](PyVulkanRenderer& r) { return r.native().probeGI(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setProbeGI(v); },
                              "Toggle the world-space irradiance probe grid (multi-bounce GI + "
                              "occlusion-correct ambient). Default ON; needs deferred_ao + "
                              "denoise on. Interiors read physically dark — pair with "
                              "auto_exposure or a raised tone_mapping_exposure. False restores "
                              "the legacy cosmetic ambient.")
                .def_property("probe_cascades",
                              [](PyVulkanRenderer& r) { return r.native().probeCascades(); },
                              [](PyVulkanRenderer& r, uint32_t v) { r.native().setProbeCascades(v); },
                              "Camera-centred probe cascades for a scene too large for one probe "
                              "grid (a harbour, a fjord). 0 (default): one grid fitted to the "
                              "scene's bounds, whatever its size. 1..4: a scene whose fit would "
                              "space probes more than 2 m apart gets that many windows around the "
                              "primary camera, 1, 4, 16 and 64 m apart. Every window is updated "
                              "every frame, so it costs frame time (about 1.7 ms for 3 on an RTX "
                              "4060 Laptop). Set it before the first frame. The env var "
                              "THREEPP_VK_PROBE_CASCADES, when set, takes precedence.")
                // One lighting term in place of the lit frame (VulkanRenderer::
                // setLightingView), by name, for teaching and debugging.
                .def_property(
                        "lighting_view",
                        [](PyVulkanRenderer& r) {
                            return std::string(lighting_view_names()[static_cast<int>(r.native().lightingView())]);
                        },
                        [](PyVulkanRenderer& r, const std::string& name) {
                            const auto& names = lighting_view_names();
                            for (int k = 0; k < static_cast<int>(names.size()); ++k) {
                                if (name == names[k]) {
                                    r.native().setLightingView(static_cast<VulkanRenderer::LightingView>(k));
                                    return;
                                }
                            }
                            throw py::value_error("lighting_view: one of 'final', 'direct_unshadowed', "
                                                  "'direct_temporal', 'direct', 'indirect_temporal', "
                                                  "'indirect', 'reflections', 'final_temporal'");
                        },
                        "One lighting term in place of the lit frame: 'final' (default), "
                        "'direct_unshadowed' (analytic direct light, no shadows), 'direct_temporal' "
                        "(times the shadow ratio accumulated over frames, before spatial filtering), "
                        "'direct' (times the denoised shadow ratio), 'indirect_temporal' (diffuse "
                        "bounce light accumulated over frames, before spatial filtering), 'indirect' "
                        "(denoised), 'reflections' (after the roughness blur), 'final_temporal' (the "
                        "lit frame before spatial filtering). Tone mapping and TAA "
                        "still run. Needs denoise on; primary view only.")
                .def(
                        "probe_grid",
                        [](PyVulkanRenderer& r) -> py::object {
                            float origin[3], spacing[3];
                            int dims[3];
                            if (!r.native().probeGrid(origin, spacing, dims)) return py::none();
                            std::vector<uint8_t> bytes;
                            if (!r.native().readProbeShDebug(bytes)) return py::none();
                            const py::ssize_t n = static_cast<py::ssize_t>(dims[0]) * dims[1] * dims[2];
                            py::array_t<float> sh({n, py::ssize_t(VulkanRenderer::kProbeShVecs), py::ssize_t(4)});
                            std::memcpy(sh.mutable_data(), bytes.data(),
                                        (std::min)(bytes.size(), static_cast<size_t>(sh.nbytes())));
                            py::dict d;
                            d["origin"]  = py::make_tuple(origin[0], origin[1], origin[2]);
                            d["spacing"] = py::make_tuple(spacing[0], spacing[1], spacing[2]);
                            d["dims"]    = py::make_tuple(dims[0], dims[1], dims[2]);
                            d["sh"]      = sh;
                            return d;
                        },
                        "The probe-GI grid as a dict: 'origin' (the first probe's world position), "
                        "'spacing', 'dims' (x, y, z), and 'sh', float32 (N, 5, 4): per probe the "
                        "SH-L1 irradiance rows L00, L1x, L1y, L1z (rgb) with validity, update count "
                        "and two statistics in column 3, then the sky openness (SH-L1 of 1 where a "
                        "ray reached the sky, 0 where it met something). Probe (i, j, k) is row i + "
                        "dims[0]*(j + dims[1]*k), at origin + (i, j, k)*spacing. None before the grid "
                        "is fitted. Full device sync.")
                // HDRI sun extraction: the env map's dominant bright disc is removed
                // from the glossy/rough PMREM mips (kills the bright "spec blob"
                // reflections) and re-injected as an analytic directional light with
                // RT shadows. Default on. NOTE: enclosed interiors lit only through
                // openings read darker (the old look leaked the sun into the ambient
                // everywhere, unshadowed); disable per scene if that ambient is wanted.
                .def_property("env_sun_extraction",
                              [](PyVulkanRenderer& r) { return r.native().envSunExtraction(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setEnvSunExtraction(v); },
                              "Extract the HDRI sun into an analytic light (default on). "
                              "Toggling rebuilds the environment on the next frame.")
                // ONE-SUN POLICY: 'auto' (default) injects the extracted sun only
                // while the scene has no visible DirectionalLight of its own (an
                // explicit scene light claims the sun role — otherwise the scene
                // gets TWO directional shadows); 'always' injects regardless;
                // 'off' disables extraction entirely (raw env, legacy spec blobs).
                .def_property("env_sun_policy",
                              [](PyVulkanRenderer& r) -> std::string {
                                  switch (r.native().envSunPolicy()) {
                                      case VulkanRenderer::EnvSunPolicy::Always: return "always";
                                      case VulkanRenderer::EnvSunPolicy::Off: return "off";
                                      default: return "auto";
                                  }
                              },
                              [](PyVulkanRenderer& r, const std::string& v) {
                                  if (v == "auto") r.native().setEnvSunPolicy(VulkanRenderer::EnvSunPolicy::Auto);
                                  else if (v == "always") r.native().setEnvSunPolicy(VulkanRenderer::EnvSunPolicy::Always);
                                  else if (v == "off") r.native().setEnvSunPolicy(VulkanRenderer::EnvSunPolicy::Off);
                                  else throw std::invalid_argument("env_sun_policy: expected 'auto', 'always' or 'off'");
                              },
                              "'auto' (a scene DirectionalLight claims the sun role), 'always', or 'off'.")
                .def_property_readonly("env_sun_found",
                                       [](PyVulkanRenderer& r) { return r.native().envSunFound(); },
                                       "True when the current environment has a detected sun disc.")
                .def_property_readonly("env_sun_direction",
                                       [](PyVulkanRenderer& r) {
                                           const auto d = r.native().envSunDirection();
                                           return std::array<float, 3>{d.x, d.y, d.z};
                                       },
                                       "Unit direction TOWARD the detected env sun (valid when env_sun_found). "
                                       "Use to align an explicit DirectionalLight with the HDRI.")
                .def_property_readonly("env_sun_color",
                                       [](PyVulkanRenderer& r) {
                                           const auto c = r.native().envSunColor();
                                           return std::array<float, 3>{c.x, c.y, c.z};
                                       },
                                       "Integrated sun-disc energy (linear RGB irradiance, valid when env_sun_found).")
                // MSAA G-buffer (1/2/4 samples, default 1 = off): kills the 1-spp
                // jittered-coverage edge flicker at the source — dominant-sample
                // resolve + coverage-blended edges (per-sample shading of the
                // geometry minority + sky blending). Rasterizes UNJITTERED when
                // > 1. VRAM cost ≈ samples× the raster attachments; 2 is the
                // recommended step for foliage/low-poly-heavy scenes.
                .def_property("gbuffer_msaa",
                              [](PyVulkanRenderer& r) { return r.native().gbufferMsaa(); },
                              [](PyVulkanRenderer& r, uint32_t s) { r.native().setGbufferMsaa(s); },
                              "G-buffer MSAA sample count (1, 2 or 4; default 1 = off). "
                              "Stabilizes silhouette/edge flicker in the deferred renderer.")
                // Sun angular radius (deg) → soft directional shadows (adaptive
                // multi-ray penumbra). 0 = hard single-ray shadow. Real sun ~0.27°.
                .def_property("sun_angular_radius",
                              [](PyVulkanRenderer& r) { return r.native().sunAngularRadius(); },
                              [](PyVulkanRenderer& r, float d) { r.native().setSunAngularRadius(d); },
                              "Directional-light angular radius in degrees for soft sun "
                              "shadows (default 0 = hard shadow; the real sun is about 0.27).")
                .def("set_size", &PyVulkanRenderer::set_size, py::arg("width"), py::arg("height"),
                     "Resize the renderer's framebuffer/swapchain — call this from "
                     "canvas.on_window_resize together with updating the camera aspect.")
                .def("set_viewport", &PyVulkanRenderer::set_viewport,
                     py::arg("x"), py::arg("y"), py::arg("width"), py::arg("height"))
                .def("set_scissor", &PyVulkanRenderer::set_scissor,
                     py::arg("x"), py::arg("y"), py::arg("width"), py::arg("height"))
                .def("set_scissor_test", &PyVulkanRenderer::set_scissor_test, py::arg("enabled"))
                .def("save_frame", &PyVulkanRenderer::save_frame, py::arg("scene"), py::arg("camera"), py::arg("path"),
                     "Render one frame of the scene as it is now and write it to path "
                     "(.png, .jpg or .bmp).")
                .def("size", &PyVulkanRenderer::size)
                // Volumetric fog: Henyey-Greenstein phase anisotropy of the ONE air
                // medium. Clamped to [-0.95, 0.95]. Takes effect whenever a medium is
                // present — scene.set_fog_exp2(...) OR set_height_fog (the whole froxel
                // volumetric path reads it, not just the homogeneous scene.fog case).
                // 0 = isotropic scattering, +0.9 = forward god-rays, -0.9 = back-scatter halo.
                .def_property("fog_anisotropy",
                              [](PyVulkanRenderer& r) { return r.native().getFogAnisotropy(); },
                              [](PyVulkanRenderer& r, float g) { r.native().setFogAnisotropy(g); })
                .def("set_deferred_volumetrics",
                     [](PyVulkanRenderer& r, float density, float anisotropy) {
                         r.native().setDeferredVolumetrics(density, anisotropy);
                     },
                     py::arg("density"), py::arg("anisotropy") = 0.55f,
                     "Spot lights' beams in clear air: ray-marched single scattering through a uniform thin haze. "
                     "density: the scattering coefficient (1/m), 0 = off, no cost. With scene.set_fog_exp2 the beams "
                     "appear by themselves; with set_height_fog alone they need this.")
                .def("deferred_volumetrics",
                     [](PyVulkanRenderer& r) { return r.native().deferredVolumetrics(); },
                     "(density, anisotropy) as last set.")
                // World-Y of the water surface — the clip plane the underwater
                // murk lives below, and (since the underwater shading pass) the
                // plane the AIR medium is clipped ABOVE. Also the gate every
                // submerged path is behind: unset (1e30, the default) means the
                // renderer has no waterline and nothing underwater-specific runs.
                .def("set_fog_water_surface_y",
                     [](PyVulkanRenderer& r, float y) { r.native().setFogWaterSurfaceY(y); },
                     py::arg("y"),
                     "World-Y of the water surface: murk applies below it, the air "
                     "medium above it. 1e30 (default) = no waterline.")
                // Underwater murk — a homogeneous absorption/tint medium clipped to
                // BELOW the water surface (fog_water_surface_y). Phase 2 decouples
                // this from scene.fog: scene.fog is the AIR medium (haze / god rays,
                // unclipped) and this is the SEPARATE below-water medium, so a scene
                // can hold clear air above the waterline and murk below. density =
                // sigma_t (1/m; 0 = off); color = inscatter tint.
                // chromatic = 0 is the scalar murk, and the call it always was.
                // Above 0 the extinction is per channel, derived from the colour
                // (VulkanRenderer::murkExtinctionFromColor), so that what is seen
                // through the water takes the water's hue with distance.
                .def("set_underwater_murk",
                     [](PyVulkanRenderer& r, float density, const Color& color, float chromatic) {
                         if (chromatic > 0.f)
                             r.native().setUnderwaterMurk(
                                     VulkanRenderer::murkExtinctionFromColor(density, color, chromatic), color);
                         else
                             r.native().setUnderwaterMurk(density, color);
                     },
                     py::arg("density"), py::arg("color") = Color(1.f, 1.f, 1.f), py::arg("chromatic") = 0.f,
                     "Enable underwater murk (below fog_water_surface_y). density = "
                     "sigma_t (1/m; 0 disables); color = inscatter tint. chromatic = 0 "
                     "extinguishes red, green and blue alike: what is under water dims and "
                     "keeps its hue. chromatic > 0 gives each channel its own extinction, "
                     "density * (max(color) / channel)^chromatic (at most 8 * density), so "
                     "the channel the colour holds most of keeps `density` and the others "
                     "die sooner: what is under water moves to the water's hue with "
                     "distance. 1 is a water that scatters all three alike.")
                // The per-channel form, with the three extinctions given outright.
                .def("set_underwater_murk",
                     [](PyVulkanRenderer& r, const Vector3& extinction, const Color& color) {
                         r.native().setUnderwaterMurk(extinction, color);
                     },
                     py::arg("extinction"), py::arg("color") = Color(1.f, 1.f, 1.f),
                     "Underwater murk with sigma_t per channel (1/m; red, green, blue). "
                     "Off unless all three are positive.")
                .def_property_readonly("underwater_murk_extinction",
                                       [](PyVulkanRenderer& r) { return r.native().underwaterMurkExtinction(); },
                                       "The murk's sigma_t per channel (1/m), as last set.")
                // The sky's light under water. 0 (the default) is what the renderer
                // has always done: the environment, AmbientLight and HemisphereLight
                // terms reach a submerged surface at full strength at any depth.
                .def_property("underwater_ambient_falloff",
                              [](PyVulkanRenderer& r) { return r.native().underwaterAmbientFalloff(); },
                              [](PyVulkanRenderer& r, float k) { r.native().setUnderwaterAmbientFalloff(k); },
                              "How fast the sky's light dies with depth under the murk: the environment, "
                              "AmbientLight and HemisphereLight terms of a submerged point are scaled by "
                              "exp(-falloff * sigma_t * depth) per channel, and what they lose is made up "
                              "by the water's own light (murk colour times the ambient light). 1 uses the "
                              "murk's extinction over the vertical distance to the surface; 0 (default) "
                              "leaves the ambient terms as they are at any depth.")
                .def_property("underwater_sprite_foreshortening",
                              [](PyVulkanRenderer& r) { return r.native().underwaterSpriteForeshortening(); },
                              [](PyVulkanRenderer& r, bool on) { r.native().setUnderwaterSpriteForeshortening(on); },
                              "ParticleField billboards under the murk, seen from a camera in the air, scaled by "
                              "the solid angle refraction leaves them (about cos i / cos t, on top of the Fresnel "
                              "loss at the crossing): motes just under the surface fade out toward the horizon "
                              "instead of sparkling on the water. True by default; False draws them at the full light of "
                              "their path length.")
                // Volumetric clouds — a far-field raymarched, wind-driven cloud
                // deck in the world-space shell [bottom_y, top_y], composited
                // over the sky and (depth-aware) in front of terrain. Lit by the
                // scene's DirectionalLight sun. Call set_clouds(...) to enable,
                // disable_clouds() to turn off (default off; off is free).
                .def("set_clouds",
                     [](PyVulkanRenderer& r, float coverage, float density,
                        float bottom_y, float top_y, const Vector3& wind, float evolve_speed) {
                         VulkanRenderer::CloudSettings s;
                         s.coverage    = coverage;
                         s.density     = density;
                         s.bottomY     = bottom_y;
                         s.topY        = top_y;
                         s.wind        = wind;
                         s.evolveSpeed = evolve_speed;
                         r.native().setClouds(s);
                     },
                     py::arg("coverage") = 0.45f, py::arg("density") = 1.0f,
                     py::arg("bottom_y") = 600.0f, py::arg("top_y") = 1400.0f,
                     py::arg("wind") = Vector3(8.f, 0.f, 2.f), py::arg("evolve_speed") = 1.0f,
                     "Enable the volumetric cloud layer. coverage 0..1 (0=clear, "
                     "1=overcast); density multiplier, 1 = a fair-weather cumulus; bottom_y/top_y the mean world Y of the "
                     "cloud bases and tops, which drift by up to 12 % of the layer's thickness; "
                     "wind m/s xz drift; evolve_speed shape churn rate.")
                .def("disable_clouds", [](PyVulkanRenderer& r) { r.native().setClouds(std::nullopt); },
                     "Turn the volumetric cloud layer off (default).")
                .def("spray_parcels",
                     [](PyVulkanRenderer& r, const ParticleField& f) { return r.native().sprayParcels(f); },
                     py::arg("field"),
                     "The parcels a spray (ParticleField.create_spray) had in the air two frames ago; 0 for any "
                     "other field.")
                .def("dump_memory_stats",
                     [](PyVulkanRenderer& r, const std::string& tag) { r.native().dumpMemoryStats(tag); },
                     py::arg("tag") = "python",
                     "Print the renderer's GPU memory report to stderr, prefixed with `tag`: each "
                     "heap's usage against its budget, then where the geometry buffers landed per "
                     "class (device-local, the BAR window, or system memory). Deforming geometry "
                     "(skinned, tet, grass) in the system-memory column means its deform pass "
                     "crosses PCIe every frame. THREEPP_VK_MEMDUMP=1 prints the same report after "
                     "init, after each structural scene build and at frame 8.")
                .def_property_readonly("gpu_memory",
                                       [](PyVulkanRenderer& r) {
                                           py::dict d;
                                           d["allocated_bytes"] = r.native().gpuAllocatedBytes();
                                           d["reserved_bytes"]  = r.native().gpuReservedBytes();
                                           return d;
                                       },
                                       "Device memory the renderer holds through its allocator, in "
                                       "bytes: allocated_bytes (every buffer, image and acceleration "
                                       "structure it created) and reserved_bytes (the memory blocks "
                                       "those live in, slack included). Cheap enough to read every frame.")
                // Fog medium PROFILE control (advanced). Phase 2: there is ONE air
                // medium. scene.set_fog_exp2(...) is the primary knob (density +
                // colour); set_height_fog is the ADVANCED control of that medium's
                // exponential height PROFILE (baseY / falloff) × wind-scrolled
                // noise, in the 0.25-512 m view froxels. PRECEDENCE: the PROFILE
                // (baseY/falloff/noise) always applies when set. DENSITY — an
                // explicit density > 0 here is the deliberate OVERRIDE and WINS
                // over scene.fog; density <= 0 is "profile-only" (scene.fog, or
                // the panel slider, supplies the density and this only shapes it).
                // The underwater murk is a SEPARATE medium (set_underwater_murk).
                .def("set_height_fog",
                     [](PyVulkanRenderer& r, float density, float base_y,
                        float falloff, float noise_amount, float top_noise,
                        float top_noise_scale, float top_noise_speed) {
                         VulkanRenderer::HeightFogSettings s;
                         s.density       = density;
                         s.baseY         = base_y;
                         s.falloff       = falloff;
                         s.noiseAmount   = noise_amount;
                         s.topNoise      = top_noise;
                         s.topNoiseScale = top_noise_scale;
                         s.topNoiseSpeed = top_noise_speed;
                         r.native().setHeightFog(s);
                     },
                     py::arg("density") = 0.02f, py::arg("base_y") = 0.0f,
                     py::arg("falloff") = 80.0f, py::arg("noise_amount") = 0.6f,
                     py::arg("top_noise") = 0.0f, py::arg("top_noise_scale") = 150.0f,
                     py::arg("top_noise_speed") = 4.0f,
                     "Enable near-field heterogeneous height fog. density = sigma_t "
                     "at base_y; base_y world-Y; falloff exponential height scale (m); "
                     "noise_amount 0=smooth..1=fully noise-modulated (froxels only). "
                     "top_noise > 0 displaces base_y by up to that many metres with a "
                     "drifting 3D noise of top_noise_scale-metre features, in the "
                     "surface fog and the sun's march at any distance; top_noise_speed "
                     "is its in-place evolution in m/s. The field drifts with the cloud wind.")
                .def("disable_height_fog", [](PyVulkanRenderer& r) { r.native().setHeightFog(std::nullopt); },
                     "Turn near-field height fog off (default).")
                // Automatic exposure (eye adaptation). When enabled the renderer
                // samples the scene's log-luma histogram each frame and adapts
                // toneMappingExposure automatically. toneMappingExposure is ignored
                // while auto_exposure is True.
                .def_property("auto_exposure",
                              [](PyVulkanRenderer& r) { return r.native().autoExposure(); },
                              [](PyVulkanRenderer& r, bool v) { r.native().setAutoExposure(v); },
                              "Toggle automatic exposure / eye adaptation (default off). "
                              "Drives tone-mapping exposure toward 18% gray for the scene's "
                              "weighted-average luminance. tone_mapping_exposure is ignored "
                              "while this is True.")
                // Hard restart of every temporal accumulator (TAA, the shade's
                // histories, fog and cloud accumulators, probe GI, ReSTIR,
                // occlusion visibility, the random sample index). For a capture
                // in a scene that streams (terrain tiles): let it settle, reset,
                // skip one frame, record — the frames are then replayable across
                // processes. Costs a few frames of temporal re-convergence.
                .def("reset_temporal_history",
                     [](PyVulkanRenderer& r) { r.native().resetTemporalHistory(); },
                     "Restart every temporal accumulator on every view; takes effect on the next "
                     "render(). After a streaming scene has settled: reset, skip one frame, then "
                     "record replayable frames.")
                .def("camera_cut",
                     [](PyVulkanRenderer& r) { r.native().cameraCut(); },
                     "The camera jumps with the next render() (a film cut, another seat): drop what is "
                     "remembered of the last picture, on every view. Unlike reset_temporal_history() it does "
                     "not wait for the device, and the light probes stay.")
                .def("set_auto_exposure_speed",
                     [](PyVulkanRenderer& r, float s) { r.native().setAutoExposureSpeed(s); },
                     py::arg("ev_per_second"),
                     "Adaptation speed in EV/s (default 2.0). Darkening is applied at 0.5× speed.")
                .def("set_auto_exposure_range",
                     [](PyVulkanRenderer& r, float lo, float hi) { r.native().setAutoExposureRange(lo, hi); },
                     py::arg("min_ev"), py::arg("max_ev"),
                     "EV clamp for auto-exposure relative to linear 1.0 (default -3 to +3).")
                // Raw beam-table lidar: ONE dispatch, ONE readback, any beam
                // set. This is what makes multi-pose scoring GPU-bound instead
                // of round-trip-bound: 12 poses as 12 PathTracedLidarSensor
                // scans is 12 tiny dispatches each followed by a synchronous
                // readback (~30% GPU); the same 48k beams as one table is one
                // trace. The sensor class remains the ergonomic path when the
                // beams follow a pose.
                .def("scan_lidar", [returns_to_dict](PyVulkanRenderer& r,
                                      py::array_t<float, py::array::c_style | py::array::forcecast> origins,
                                      py::array_t<float, py::array::c_style | py::array::forcecast> directions,
                                      const LidarParams& params) {
                    if (origins.ndim() != 2 || origins.shape(1) != 3 ||
                        directions.ndim() != 2 || directions.shape(1) != 3 ||
                        origins.shape(0) != directions.shape(0)) {
                        throw std::invalid_argument("origins and directions must both be (N, 3)");
                    }
                    const auto n = static_cast<size_t>(origins.shape(0));
                    std::vector<LidarBeam> beams(n);
                    const float* po = origins.data();
                    const float* pd = directions.data();
                    for (size_t i = 0; i < n; ++i) {
                        beams[i].origin.set(po[i * 3 + 0], po[i * 3 + 1], po[i * 3 + 2]);
                        beams[i].direction.set(pd[i * 3 + 0], pd[i * 3 + 1], pd[i * 3 + 2]);
                    }
                    std::vector<LidarReturn> out;
                    std::vector<LidarReturn> clean;
                    {
                        py::gil_scoped_release release;
                        r.native().scanLidar(beams, out, params,
                                             params.pairedCleanTrace ? &clean : nullptr);
                    }
                    py::dict d = returns_to_dict(out);
                    // The clean leg of a paired trace, as PathTracedLidarSensor.scan() adds it.
                    if (params.pairedCleanTrace) d["clean"] = returns_to_dict(clean);
                    return d;
                }, py::arg("origins"), py::arg("directions"), py::arg("params") = LidarParams{},
                   "Trace an arbitrary beam table in ONE dispatch: origins (N,3) + unit "
                   "directions (N,3) -> the same dict of numpy arrays as "
                   "PathTracedLidarSensor.scan(), row i belonging to beam i (x "
                   "samples_per_beam x max_returns when those are raised; return_no > 0 is "
                   "the real-return predicate), with the key 'clean' too when "
                   "params.paired_clean_trace is set. render() the scene once first. Use this "
                   "when the beams do not follow a single pose - e.g. scoring an object "
                   "from a ring of viewpoints in one round trip.");
        // The image-space camera model: tp.GLRenderer binds the same API
        // (bind_sensor_camera.hpp), with its own docstrings.
        static const threepp::pybind::SensorCameraDocs kVulkanSensorDocs{
                /*cameraIntrinsics*/
                "Pinhole intrinsics in RENDER-extent pixels (top-left "
                "origin, OpenCV convention) as a dict fx/fy/cx/cy/width/"
                "height. Pixel CENTRES are on integers, as in OpenCV and "
                "in the AOV arrays (array[v][u]): a centred camera has "
                "cx = (width - 1) / 2, cy = (height - 1) / 2. COLMAP / "
                "nerfstudio / 3D Gaussian splatting count from the pixel "
                "EDGE and want cx + 0.5, cy + 0.5. Derived from the "
                "camera's own film gauge and "
                "focal length -- set a real camera with "
                "`cam.film_gauge = 6.3; cam.set_focal_length(4.8)`. "
                "Valid after the first render.",
                /*setLensDistortion*/
                "OpenCV-compatible lens distortion. 'brown_conrady' takes cv2's "
                "(k1, k2, p1, p2, k3); 'fisheye' takes cv2.fisheye's (k1..k4). "
                "Applied to BOTH the displayed image and the AOV readback, so "
                "segmentation/depth labels stay aligned with the distorted pixels. "
                "'fisheye' renders the camera's own pinhole (sharp centre, the camera's "
                "fov sets the fisheye's focal length) plus up to four side views for the "
                "wider field, resampled per output ray: full resolution, past 90 degrees "
                "off axis, at roughly 1.7x (139 deg, 16:9) to 2.5x (180 deg) extra pixels. "
                "Default 'none' (pinhole, zero cost).",
                /*lensDistortion*/
                "Current lens distortion as a dict (see set_lens_distortion).",
                /*lensOverscan*/
                "Render the scene with the frustum widened by this factor so the "
                "lens warp has real geometry for the output corners instead of a "
                "clamped, smeared border. Barrel distortion (k1 < 0) needs it; "
                "1.15-1.3 covers typical wide lenses. Costs effective resolution "
                "(the same pixels cover a wider field). camera_intrinsics still "
                "reports the OUTPUT camera. Ignored for 'fisheye', whose wider "
                "field comes from side views. Default 1 (off).",
                /*setSensorNoise*/
                "Shot/read/dark-current/PRNU sensor noise, in ELECTRONS, applied after "
                "the temporal resolve (TAA would otherwise average it away). Noise scales "
                "with the ISO from set_camera_exposure, as on a real sensor. "
                "Deterministic: the same seed replays the same frames. Default off.",
                /*resetSensorNoise*/
                "Restart the noise sequence -- call on episode reset so two episodes with "
                "the same seed produce the same frames.",
                /*sensorNoise*/
                "Current sensor-noise settings as a dict.",
                /*setVignetting*/
                "Lens vignetting, applied in linear light before the sensor noise (a dimmer "
                "corner carries relatively more shot noise, as on a real sensor). natural: "
                "0..1 weight of the cos^4 law (1 = physical); mechanical: 0..1 fraction of "
                "the light the lens barrel clips at the farthest corner; radius: 0..1 "
                "normalised radius where that loss begins (1 = corner). Moves no pixel, so "
                "the AOV labels are unchanged. Default off.",
                /*vignetting*/
                "Current vignetting settings as a dict.",
                /*setChromaticAberration*/
                "Lateral (transverse) chromatic aberration: the red / blue image is magnified "
                "about the principal point by (1 + red) / (1 + blue) relative to green; typical "
                "lenses sit around +-0.001..0.004. Composes with the lens distortion and the "
                "fisheye. Green is untouched (bit-identical), and the AOV labels follow it. "
                "Default off.",
                /*chromaticAberration*/
                "Current chromatic-aberration settings as a dict.",
                /*setLensSoftness*/
                "The lens's blur over the whole picture, near and far alike: a Gaussian of standard "
                "deviation sigma, a fraction of the image height (0.001 = 1.1 px of 1080), so it looks "
                "the same at any resolution. 0.0005 is a sharp lens, 0.001 a small action camera's, "
                "0.002 an old or wet one; at most 0.003. In linear light and before the sensor noise, "
                "whose grain stays as fine as the pixels. Set sharpen_strength to 0 with it. The AOV labels are not softened."
                " Default off.",
                /*lensSoftness*/
                "Current lens-softness settings as a dict."};
        // PlotOverlay is bound by init_text, which runs first.
        auto overlayCls = py::reinterpret_borrow<py::class_<PlotOverlay>>(m.attr("PlotOverlay"));
        overlayCls.def("render", [](PlotOverlay& o, PyVulkanRenderer& r) {
            if (!r.inside_frame()) {
                throw std::runtime_error("PlotOverlay.render with a VulkanRenderer draws onto an open frame: call it, "
                                         "after renderer.render(scene, camera), inside canvas.animate or canvas.animate_once");
            }
            py::gil_scoped_release release;
            o.render(r.native());
        }, py::arg("renderer"));

        auto vkCls = py::reinterpret_borrow<py::class_<PyVulkanRenderer>>(m.attr("VulkanRenderer"));
        threepp::pybind::bindSensorCamera(vkCls, [](PyVulkanRenderer& r) -> VulkanRenderer& { return r.native(); },
                                          kVulkanSensorDocs);


        // ---- PathTracedLidarSensor (helpers/PathTracedLidarSensor.hpp) -------
        // The renderer's own lidar tracer (VulkanRenderer::scanLidar), surfaced
        // at last: LidarReturn/LidarParams/LidarModel have been bound as value
        // types since the start, but nothing on the Python side could fire
        // them — DepthSensor was the only scanner, and it cannot set fog,
        // detector threshold, laser power or reference range. Returns come
        // back as a dict of numpy arrays (returns_to_dict, above).
        py::class_<PathTracedLidarSensor, Object3D, Sensor,
                   std::shared_ptr<PathTracedLidarSensor>>(
                m, "PathTracedLidarSensor",
                "Path-traced LIDAR: fires beams through the renderer's own acceleration "
                "structure and returns full radiometric hits (position, normal, distance, "
                "intensity from the GPU back-scatter BRDF, stable instance id, return "
                "number/kind). Vulkan only; render() the scene at least once first so the "
                "TLAS exists.\n\n"
                "`params` (a threepp.LidarParams, mutated in place) exposes the whole LIDAR "
                "equation: max/min range, laser power, reference range, detector threshold, "
                "atmospheric extinction, multi-return through transmissive surfaces, beam "
                "divergence sampling, a dedicated water-column/dust medium, and the paired "
                "clean/degraded trace (see LidarParams).\n\n"
                "Beam convention matches DepthSensor: beams leave along the sensor's LOCAL "
                "-Z, and look_at() honours it -- look_at(target) turns the beams toward the "
                "target, exactly as it would for a camera. (Older releases aimed local +Z "
                "at the target instead; mirror-point workarounds now aim backwards.)")
                .def(py::init([](unsigned int h_res, unsigned int v_res, float max_range) {
                    return std::make_shared<PathTracedLidarSensor>(h_res, v_res, max_range);
                }), py::arg("h_res"), py::arg("v_res"), py::arg("max_range") = 100.f,
                    "Dense grid: h_res x v_res beams over the full sphere (debug / ground truth).")
                .def(py::init([](const LidarModel& model, float max_range) {
                    return std::make_shared<PathTracedLidarSensor>(model, max_range);
                }), py::arg("model"), py::arg("max_range") = 100.f,
                    "Real-sensor beam pattern, e.g. LidarModel.vlp16() / os1_64().")
                .def(py::init([](float fov_y, unsigned int width, unsigned int height, float max_range) {
                    return std::make_shared<PathTracedLidarSensor>(fov_y, width, height, max_range);
                }), py::arg("fov_y"), py::arg("width"), py::arg("height"), py::arg("max_range") = 100.f,
                    "Depth-camera mode: a pinhole grid down local -Z, same mounting as DepthSensor.")
                .def_readwrite("params", &PathTracedLidarSensor::params,
                               "LidarParams, live-tweakable between scans; mutate in place.")
                .def_readwrite("noise", &PathTracedLidarSensor::rangeNoise,
                               "Seeded RangeNoiseModel applied along each beam (default zero model: "
                               "the tracer's own range is already physical). Same replay contract as "
                               "DepthSensor.noise.")
                .def_property_readonly("beam_count", &PathTracedLidarSensor::beamCount)
                .def("scan", [returns_to_dict](PathTracedLidarSensor& self, PyVulkanRenderer& r) {
                    self.updateWorldMatrix(true, true);
                    std::vector<LidarReturn> out;
                    {
                        py::gil_scoped_release release;// blocks on the GPU trace + readback
                        self.scan(r.native(), out);
                    }
                    py::dict d = returns_to_dict(out);
                    // The clean leg of a paired trace rides along when requested —
                    // same beams, same RNG keys, particle medium off (see
                    // LidarParams.pairedCleanTrace).
                    if (!self.cleanReturns().empty()) d["clean"] = returns_to_dict(self.cleanReturns());
                    return d;
                }, py::arg("renderer"),
                   "One scan from the current pose -> dict of numpy arrays keyed position "
                   "(N,3), normal (N,3), distance, intensity, instance_id, return_no, "
                   "return_kind (all length N = beams x samples_per_beam x max_returns; "
                   "return_no > 0 is the 'real return' predicate). Adds key 'clean' when "
                   "params.paired_clean_trace is set. Call after render(); never during it.");

        py::class_<SonarSensor, Object3D, Sensor, std::shared_ptr<SonarSensor>>(
                m, "SonarSensor",
                "Forward-looking imaging sonar, ray-cast through the renderer's acceleration "
                "structure: a SonarModel fan traced as one dispatch and folded into a SonarImage "
                "(echo strength per beam and range bin, a max per bin so the picture is "
                "order-independent). Vulkan only; render() once before the first scan.\n\n"
                "The sonar sees what the tracer's TLAS holds. Author acoustic proxies on "
                "threepp.SENSOR_ONLY_LAYER (mesh.layers.set) with renderer.set_sensor_only_surfaces(True): a "
                "solid membrane for a net the camera renders as twine, a cage for a fish. "
                "`reflectivity` gives each stable instance id its echo strength (optical material "
                "is ignored). `params` is the tracer's LidarParams (max_returns > 1 lets sound pass "
                "a transmissive surface; the medium fields add water-column scatter).\n\n"
                "Forward is local -Z; look_at() aims the fan. `noise` perturbs ranges and `speckle` "
                "multiplies bins, both from seeded streams; both zero by default.")
                .def(py::init([](const SonarModel& model) { return std::make_shared<SonarSensor>(model); }),
                     py::arg("model") = SonarModel::Wide130())
                .def_readwrite("params", &SonarSensor::params, "LidarParams of the trace; mutate in place.")
                .def_readwrite("reflectivity", &SonarSensor::reflectivity, "SonarReflectivity; mutate in place.")
                .def_readwrite("noise", &SonarSensor::rangeNoise, "Seeded RangeNoiseModel on each ray's range.")
                .def_readwrite("speckle", &SonarSensor::speckle,
                               "Multiplicative speckle amplitude: each bin scales by a seeded uniform in [1-s, 1+s].")
                .def_property_readonly("model", &SonarSensor::model)
                .def_property_readonly("ray_count", &SonarSensor::rayCount)
                .def("set_attenuation", &SonarSensor::setAttenuation, py::arg("per_metre"))
                .def("set_incidence_floor", &SonarSensor::setIncidenceFloor, py::arg("floor"))
                .def("set_range_bins", &SonarSensor::setRangeBins, py::arg("bins"))
                .def("reset_noise", &SonarSensor::resetNoise)
                .def("scan", [](SonarSensor& self, PyVulkanRenderer& r) {
                    self.updateWorldMatrix(true, true);
                    SonarImage img;
                    {
                        py::gil_scoped_release release;
                        self.scan(r.native(), img);
                    }
                    return img;
                }, py::arg("renderer"),
                   "One scan from the current pose -> SonarImage. Blocks on the trace; call after render().")
                .def("scan_begin", [](SonarSensor& self, PyVulkanRenderer& r) {
                    self.updateWorldMatrix(true, true);
                    self.scanBegin(r.native());
                    return self.scanFired();
                }, py::arg("renderer"), "Fire this frame's scan; collect it with scan_collect on a later frame.")
                .def("scan_ready", [](const SonarSensor& self, PyVulkanRenderer& r) {
                    return self.scanReady(r.native());
                }, py::arg("renderer"))
                .def("scan_collect", [](SonarSensor& self, PyVulkanRenderer& r) -> py::object {
                    SonarImage img;
                    bool ok;
                    {
                        py::gil_scoped_release release;
                        ok = self.scanCollect(r.native(), img);
                    }
                    if (!ok) return py::none();
                    return py::cast(img);
                }, py::arg("renderer"), "The fired scan's SonarImage, or None when nothing was fired.")
                .def_property_readonly("scan_pending", &SonarSensor::scanFired)
                .def("last_returns", [returns_to_dict](const SonarSensor& self) {
                    return returns_to_dict(self.lastReturns());
                }, "Per-ray hits of the last scan as the scan_lidar dict layout, beam-major.")
                .def_property_readonly("last_origin", &SonarSensor::lastOrigin);

        py::class_<ImagingSonar, Object3D, Sensor, std::shared_ptr<ImagingSonar>>(
                m, "ImagingSonar",
                "Forward-looking multibeam imaging sonar on the ray tracer, with the acoustics done "
                "properly: the sonar equation (source level, spreading + Francois-Garrison absorption, "
                "Lambert + facet-glint backscatter), coherent beamforming through a tapered array "
                "(sidelobes, conical beams, speckle), the pulse's matched filter, volume reverberation, "
                "noise after the array gain, and sea-surface multipath. A SonarFrame carries the level, "
                "the display value and the ground-truth label of every (beam, bin).\n\n"
                "Forward is local -Z, the array along local X; look_at() aims it. `materials` maps stable "
                "instance ids to AcousticMaterial. Pipelined: ping_begin after render(), ping_collect on a "
                "later frame. Vulkan only; render() once before the first ping.")
                .def(py::init([](const ImagingSonarModel& model) { return std::make_shared<ImagingSonar>(model); }),
                     py::arg("model") = ImagingSonarModel::OculusM750d())
                .def_readwrite("model", &ImagingSonar::model,
                               "ImagingSonarModel; mutate in place. New fan geometry (fov, beams, beamwidths, taper, "
                               "sampling, seed) is re-baked at the next ping.")
                .def_readwrite("materials", &ImagingSonar::materials, "AcousticMaterials; mutate in place.")
                .def_readwrite("params", &ImagingSonar::params, "The tracer's LidarParams (set up for the sonar).")
                .def_readwrite("threads", &ImagingSonar::threads)
                .def("rebuild", &ImagingSonar::rebuild, "Re-bake the ray table and beam patterns from model's geometry.")
                .def_property_readonly("ray_count", &ImagingSonar::rayCount)
                .def_property_readonly("ping_count", &ImagingSonar::pingCount)
                .def("reset_noise", &ImagingSonar::resetNoise)
                .def("ping", [](ImagingSonar& self, PyVulkanRenderer& r) {
                    self.updateWorldMatrix(true, true);
                    SonarFrame f;
                    {
                        py::gil_scoped_release release;
                        self.ping(r.native(), f);
                    }
                    return f;
                }, py::arg("renderer"), "One ping from the current pose -> SonarFrame. Blocks on the trace.")
                .def("ping_begin", [](ImagingSonar& self, PyVulkanRenderer& r) {
                    self.updateWorldMatrix(true, true);
                    self.pingBegin(r.native());
                    return self.pingFired();
                }, py::arg("renderer"))
                .def("ping_ready", [](const ImagingSonar& self, PyVulkanRenderer& r) { return self.pingReady(r.native()); },
                     py::arg("renderer"))
                .def("ping_collect", [](ImagingSonar& self, PyVulkanRenderer& r) -> py::object {
                    SonarFrame f;
                    bool ok;
                    {
                        py::gil_scoped_release release;
                        ok = self.pingCollect(r.native(), f);
                    }
                    if (!ok) return py::none();
                    return py::cast(std::move(f));
                }, py::arg("renderer"), "The fired ping's SonarFrame, or None when nothing was fired.")
                .def("ping_collect_async", [](ImagingSonar& self, PyVulkanRenderer& r) {
                    py::gil_scoped_release release;
                    return self.pingCollectAsync(r.native());
                }, py::arg("renderer"),
                   "Take delivery of the trace and fold it on a worker thread; poll frame_ready, then take_frame().")
                .def_property_readonly("folding", &ImagingSonar::folding)
                .def_property_readonly("frame_ready", &ImagingSonar::frameReady)
                .def("take_frame", [](ImagingSonar& self) -> py::object {
                    SonarFrame f;
                    if (!self.takeFrame(f)) return py::none();
                    return py::cast(std::move(f));
                }, "The asynchronously folded SonarFrame, or None while it is still folding.")
                .def_property_readonly("ping_pending", &ImagingSonar::pingFired)
                .def("last_returns", [returns_to_dict](const ImagingSonar& self) {
                    return returns_to_dict(self.lastReturns());
                }, "Per-ray hits of the last ping (scan_lidar dict layout).")
                .def_property_readonly("last_origin", &ImagingSonar::lastOrigin);

        py::class_<MarineRadar, Object3D, Sensor, std::shared_ptr<MarineRadar>>(
                m, "MarineRadar",
                "A rotating marine navigation radar on the ray tracer: the radar equation per ray (NRL sea "
                "clutter on the rendered waves, per-material RCS, two-ray multipath over the sea, rain volume "
                "echoes and attenuation), coherent range profiles through the pulse's matched filter, the "
                "antenna's two-way azimuth pattern across slots, kTBF noise, and the operator's gain / sea / "
                "rain controls. `image` holds the last revolution.\n\n"
                "The node turns about local +Y (clockwise from above), bearing 0 = local -Z (the bow). Drive "
                "its sim clock (set_sim_time) and call update(renderer) once per frame after render().")
                .def(py::init([](const MarineRadarModel& model) { return std::make_shared<MarineRadar>(model); }),
                     py::arg("model") = MarineRadarModel::OpenArray4ft())
                .def_readwrite("model", &MarineRadar::model,
                               "MarineRadarModel; mutate in place. Geometry: a new range scale (range_bins, "
                               "min_range, max_range) rebuilds at the next update(); the rest takes rebuild().")
                .def_readwrite("materials", &MarineRadar::materials, "RadarMaterials; mutate in place.")
                .def_readwrite("weather", &MarineRadar::weather,
                               "The scene's shared Weather: assign the one the ocean is set from. The radar "
                               "keeps the object, not a copy, and reads it on every update(): its wind, fetch "
                               "and swell give the sea state, its rain cells the rain.")
                .def_readwrite("params", &MarineRadar::params)
                .def_readwrite("max_slots_per_batch", &MarineRadar::maxSlotsPerBatch)
                .def("rebuild", &MarineRadar::rebuild)
                .def("update", [](MarineRadar& self, PyVulkanRenderer& r) {
                    self.updateWorldMatrix(true, true);
                    py::gil_scoped_release release;
                    return self.update(r.native());
                }, py::arg("renderer"), "Collect, form the swept spokes, fire the next slots. Returns spokes formed.")
                .def_property_readonly("image", &MarineRadar::image, py::return_value_policy::reference_internal)
                .def_property_readonly("antenna_bearing_deg", &MarineRadar::antennaBearingDeg)
                .def_property_readonly("heading_deg", &MarineRadar::headingDeg)
                .def_property_readonly("rays_per_slot", &MarineRadar::raysPerSlot);

        // The layer an acoustic / sensor-only proxy opts into (VulkanRenderer::kSensorOnlyLayer):
        //     mesh.layers.set(threepp.SENSOR_ONLY_LAYER); renderer.set_sensor_only_surfaces(True)
        m.attr("SENSOR_ONLY_LAYER") = VulkanRenderer::kSensorOnlyLayer;
        m.attr("HAS_VULKAN") = true;
        // HAS_VULKAN says the backend was COMPILED IN; this says the machine can
        // actually load it. Distinct since the wheel began shipping Vulkan with a
        // delay-loaded loader: HAS_VULKAN is True everywhere the wheel installs,
        // vulkan_available() is False where no Vulkan runtime exists. (Driver /
        // GPU problems still surface as RuntimeError at construction — this only
        // answers whether the loader is present.)
        m.def("vulkan_available", [] { return vulkan_loader_present(); },
              "True when the Vulkan loader is present at runtime. HAS_VULKAN=True + "
              "vulkan_available()=False means the wheel carries the backend but this "
              "machine has no Vulkan runtime — use GLRenderer.");
        // HAS_FSR says the FSR upscaler was COMPILED IN (the Windows wheels, or a
        // source build with -DTHREEPP_WITH_FSR=ON). Whether it runs is decided
        // per renderer on the machine's GPU: VulkanRenderer.fsr_available.
        m.attr("HAS_FSR") = kHasFsr;
        // Same for DLSS (-DTHREEPP_WITH_DLSS=ON); VulkanRenderer.dlss_available
        // says whether NGX came up on this GPU.
        m.attr("HAS_DLSS") = kHasDlss;
        // The validation-layer tally behind the C++ CI gate
        // (threepp/renderers/vulkan/ValidationReport.hpp), so a pytest run
        // under THREEPP_VULKAN_VALIDATION=1 can assert a frame sequence
        // produced no spec violations. Counts are process-wide and never
        // reset; a per-phase delta is two readings subtracted.
        m.def("vulkan_validation_error_count",
              [] { return threepp::vulkan::validationErrorCount(); },
              "Validation-layer ERROR messages counted since process start. Always 0 "
              "unless the layer is active — check vulkan_validation_active() first, or "
              "a 'no errors' assertion passes vacuously.");
        m.def("vulkan_validation_active",
              [] { return threepp::vulkan::validationActive(); },
              "True once a renderer has actually installed the validation-layer "
              "messenger (layer requested via THREEPP_VULKAN_VALIDATION=1 or a debug "
              "build, AND found on the machine).");
        // Shader float arithmetic pinned NoContraction
        // (threepp/renderers/vulkan/NoContraction.hpp): process-wide, fixed at
        // the first renderer's first shader module.
        m.def("vulkan_set_no_contraction",
              [](bool enabled) { return threepp::vulkan::setNoContraction(enabled); },
              py::arg("enabled"),
              "Decorate every float arithmetic result in every shader module NoContraction "
              "(GLSL `precise`), so the rendered frame replays bit for bit across processes. "
              "Call before the first VulkanRenderer; overrides THREEPP_VK_NO_CONTRACTION. "
              "Returns False (and changes nothing) once modules exist with the other value.");
        m.def("vulkan_no_contraction",
              [] { return threepp::vulkan::noContraction(); },
              "Whether shader float arithmetic is (or will be, before the first renderer) "
              "decorated NoContraction.");
    }

    threepp::Renderer* py_vulkan_native_renderer(const py::handle& h) {
        if (py::isinstance<PyVulkanRenderer>(h)) {
            return &h.cast<PyVulkanRenderer&>().native();
        }
        return nullptr;
    }

}// namespace threepp_py

#else// THREEPP_PY_HAS_VULKAN not defined — GL-only build

namespace threepp_py {

    void init_vulkan(py::module_& m) {
        // Marker so Python can check availability:  threepp.HAS_VULKAN
        m.attr("HAS_VULKAN") = false;
        m.attr("HAS_FSR") = false;
        m.attr("HAS_DLSS") = false;
        m.def("vulkan_available", [] { return false; },
              "Always False in a GL-only build (HAS_VULKAN is False too).");
        m.def("vulkan_validation_error_count", [] { return 0u; },
              "Always 0 in a GL-only build.");
        m.def("vulkan_validation_active", [] { return false; },
              "Always False in a GL-only build.");
        m.def("vulkan_set_no_contraction", [](bool) { return false; }, py::arg("enabled"),
              "Always False in a GL-only build.");
        m.def("vulkan_no_contraction", [] { return false; },
              "Always False in a GL-only build.");
    }

    threepp::Renderer* py_vulkan_native_renderer(const py::handle&) { return nullptr; }

}// namespace threepp_py

#endif
