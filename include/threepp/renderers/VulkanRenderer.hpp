// Vulkan deferred renderer, built against the Vulkan SDK. Ray tracing is
// optional: with VK_KHR_ray_query (and the acceleration-structure and
// ray-tracing-pipeline extensions) it traces AO, GI, reflections and shadows;
// without them it runs as a raster renderer (rayTracingSupported()).
//
// Shades a clean, analytic, noise-free base from the raster material G-buffer
// (direct analytic lights + split-sum specular IBL + approximate diffuse IBL)
// plus ray-queried ambient occlusion / global illumination - interactive and
// noise-free, the default for synthetic-perception work.
//
// Owns (through pImpl) all of the Vulkan infrastructure: device/swapchain
// context, acceleration structures, scene build + visibility, material/geometry
// buffers, the raster G-buffer prepass, the deferred shade, and the bloom / TAA
// / overlay post-stack.
//
// Co-exists with GLRenderer; selected by the application when a Canvas is
// created with GraphicsAPI::Vulkan.

#ifndef THREEPP_VULKANRENDERER_HPP
#define THREEPP_VULKANRENDERER_HPP

#include "threepp/cameras/LensDistortion.hpp"
#include "threepp/cameras/SensorModel.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/helpers/LidarTypes.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/renderers/Renderer.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace threepp {

    class DisplacedMesh;
    class Downwash;
    class Mesh;
    class ParticleField;

    class VulkanRenderer: public Renderer {

    public:
        explicit VulkanRenderer(Canvas& canvas);

        ~VulkanRenderer() override;

        VulkanRenderer(const VulkanRenderer&) = delete;
        VulkanRenderer& operator=(const VulkanRenderer&) = delete;

        void render(Object3D& scene, Camera& camera) override;

        [[nodiscard]] WindowSize size() const override;
        void setSize(const std::pair<int, int>& size) override;

        // The actual surface (swapchain) size in PIXELS (differs from size() when
        // OS display scaling is not 100%). Use it for pixel-space math on
        // read-back frames.
        [[nodiscard]] WindowSize framebufferSize() const;

        // Pixel ratio is unsupported on the Vulkan backend: the swapchain is
        // sized in native device pixels, so getTargetPixelRatio() always
        // returns 1 and setPixelRatio() warns once and ignores the value.
        // Use setRenderScale for resolution scaling.
        [[nodiscard]] float getTargetPixelRatio() const override;
        void setPixelRatio(float value) override;

        void setViewport(const Vector4& v) override;
        void setViewport(int x, int y, int width, int height) override;

        void setScissor(const Vector4& v) override;
        void setScissor(int x, int y, int width, int height) override;
        void setScissorTest(bool boolean) override;

        void setClearColor(const Color& color, float alpha = 1) override;
        void getClearColor(Color& target) const override;
        [[nodiscard]] float getClearAlpha() const override;
        void setClearAlpha(float alpha) override;

        // Unsupported on the Vulkan backend (the deferred pipeline rewrites
        // every attachment each render()); warns once and returns.
        void clear(bool color = true, bool depth = true, bool stencil = true) override;

        // Offscreen render targets are unsupported (swapchain-only renderer).
        // getRenderTarget() returns nullptr (= default framebuffer, matching
        // three.js semantics); a non-null setRenderTarget() warns once and is
        // ignored — use readGBufferAOV/readRGBPixels for capture instead.
        RenderTarget* getRenderTarget() override;
        void setRenderTarget(RenderTarget* renderTarget, int activeCubeFace = 0, int activeMipmapLevel = 0) override;

        // The swapchain image of the most recent frame: tone-mapped RGB8, top-down,
        // framebufferSize()-shaped, with every overlay (HUD pass, sprites, ImGui)
        // that was recorded before the call.
        //
        // render() only records a frame; the Canvas frame-end callback submits
        // it. Called while that frame is still open (inside the animate body,
        // after render()), the readback finishes the frame first, so it returns
        // what was just rendered. That ends the frame for this iteration: render
        // a HUD pass BEFORE the readback, a later one is skipped with a one-time
        // hint. For a copy of the scene without overlays use readSceneRGBPixels().
        [[nodiscard]] std::vector<unsigned char> readRGBPixels() override;

        // A frame read back: tightly packed RGB, top-down, as readRGBPixels.
        struct Pixels {
            std::vector<unsigned char> rgb;
            int width  = 0;
            int height = 0;
        };

        // Readback one frame behind, as GLRenderer's. A call queues a copy of
        // the frame just rendered and returns the frame the previous call
        // queued (empty rgb the first time), so the GPU goes on drawing while
        // the caller works on the frame before: readRGBPixels() waits for the
        // GPU instead, and a film loop's CPU and GPU then take turns. The
        // pictures are the same ones. flushDeferredRGBPixels() returns the
        // frame still queued, after the last render. Reading with
        // readRGBPixels() in between is fine; it is not part of the ring.
        // Overlaps on a headless canvas only: a window's images belong to the
        // presentation engine between frames, so there the call still waits.
        // A scene with a foreign writer armed (enableVertexInterop, the soft
        // body and particle exports) should stay with readRGBPixels(): there
        // its wait is also what keeps that writer off a frame being drawn.
        [[nodiscard]] Pixels readRGBPixelsDeferred();
        [[nodiscard]] Pixels flushDeferredRGBPixels();

        // Save that same image to disk (.png/.jpg/.jpeg/.bmp), creating parent
        // dirs as needed. Wraps readRGBPixels(); call after render().
        void writeFramebuffer(const std::filesystem::path& filename) override;

        // Scene-only swapchain capture (post-TAA / pre-overlay) into a host-visible
        // staging buffer. readSceneRGBPixels() returns it without sprite/ImGui
        // overlays — what sensor pipelines need to avoid feedback-looping.
        //
        // Reading a rendered frame, here and below: inside canvas.animate()
        // render() has only recorded it, so the read finishes the frame first.
        // That ends it for this iteration: render a HUD or a scissored pane
        // before the read (a later scene render() starts a new frame).
        void setSceneCaptureEnabled(bool enabled);
        [[nodiscard]] bool sceneCaptureEnabled() const;
        [[nodiscard]] std::vector<unsigned char> readSceneRGBPixels();

        // ── G-buffer AOV readback (deferred / hybrid raster prepass) ──────
        // The raster G-buffer already computes high-precision per-pixel geometry
        // and material data every frame. readGBufferAOV copies one attachment
        // from the most recently rendered frame into `out` as its NATIVE GPU
        // format — no 8-bit swapchain round-trip, no id hashing — so ML / sensor
        // pipelines get lossless depth, normals, recoverable integer instance
        // ids and motion vectors. Call after render(); inside canvas.animate()
        // the read finishes the frame, as readRGBPixels() does.
        //
        // On success `out` is resized to width*height*bytesPerPixel (tightly
        // packed, row-major, top-left origin) and true is returned. Returns
        // false before the first frame or when the backend has no G-buffer.
        // width/height come back as the render-scaled G-buffer extent (see
        // setRenderScale), which may be smaller than framebufferSize().
        //
        // Per-AOV element layout (bytesPerPixel):
        //   Depth  (4)  1x float32 : reversed-Z NDC depth in [0,1] (1=near, 0=far)
        //   Normal (8)  4x float16 : world normal encoded n*0.5+0.5 in xyz, roughness in w
        //   Motion (8)  4x float16 : screen-space motion (prevNDC - currNDC) in xy, y UP (in rows
        //                  counted downwards it is -0.5 * height * y), prevDepth in z + w
        //   Ids    (16) 4x uint32  : x = instanceCustomIndex+1 (0 = sky/no-hit), y = meshId, z = flag bits
        //   Albedo (4)  4x unorm8  : linear base colour in rgb, metalness in a
        //   SplatDepth (4) 1x float32 : Gaussian-splat VIEW DISTANCE in world
        //                  units (positive, NOT reversed-Z NDC), 0 where no
        //                  splat cloud owns the pixel. Readable whenever the
        //                  AOV is ALLOCATED — setSplatDepthAov, or the
        //                  renderer's own overlay-occlusion latch, which turns
        //                  it on (as Median) the first frame a scene holds both
        //                  clouds and overlay content. Which statistic it
        //                  carries is setSplatDepthAov's mode, Median when the
        //                  latch is the only reason it exists.
        enum class GBufferAOV { Depth, Normal, Motion, Ids, Albedo, SplatDepth };
        [[nodiscard]] bool readGBufferAOV(GBufferAOV aov, std::vector<uint8_t>& out,
                                          int& width, int& height, int& bytesPerPixel);

        // The Depth AOV as PLANAR view-space depth: each pixel's distance along
        // `camera`'s viewing axis in scene units (not the length of its ray),
        // the cleared background as the far plane. `camera` is the one the
        // frame was rendered with: reverse-Z depth is hyperbolic in that
        // distance under a perspective projection and linear under an
        // orthographic one. `count` floats; `out` may be `depth`.
        static void decodeDepthAOV(const float* depth, std::size_t count, const Camera& camera, float* out);

        // Batched form: read SEVERAL attachments of the same frame with ONE
        // device wait, one command buffer (N copy regions) and one staging
        // allocation, instead of paying the full drain per AOV — the multi-AOV
        // dataset path calls this once per captured frame. `out` receives one
        // entry per readable requested AOV (duplicates collapsed, unreadable
        // ones — e.g. SplatDepth without setSplatDepthAov — omitted); match by
        // the entry's `aov` field, layouts exactly as documented above. Returns
        // false when nothing could be read at all.
        struct AOVReadback {
            GBufferAOV aov{};
            std::vector<uint8_t> data;
            int width = 0, height = 0, bytesPerPixel = 0;
        };
        [[nodiscard]] bool readGBufferAOVs(const std::vector<GBufferAOV>& aovs,
                                           std::vector<AOVReadback>& out);

        // ── ParticleField density volume readback (TEST / DEBUG) ─────────
        // Copy a ParticleField's world-space density volume back to the host as
        // raw FIXED-POINT sigma_t: `out` is resolution^3 uint32 in x-fastest
        // order, each value sigma_t * 4096 (12 fractional bits — see
        // shaders/particle_density.glsl for why that scale).
        //
        // This exists because the density representation's headline guarantee is
        // DETERMINISM — the volume is accumulated with integer atomics, whose
        // adds are associative, so the same particles produce the same bits
        // however the GPU orders them — and that guarantee is not checkable
        // through the rendered image, whose GI/ReSTIR/TAA are stochastic per
        // frame index by design. Reading the volume is what turns the claim into
        // an assertion.
        //
        // DRAINS THE DEVICE (vkDeviceWaitIdle) and allocates a staging buffer of
        // resolution^3 * 4 bytes. Not a per-frame call. Returns false when the
        // field has no volume (density representation off, or never rendered).
        [[nodiscard]] bool readParticleDensityVolume(const ParticleField& field,
                                                     std::vector<uint32_t>& out,
                                                     uint32_t& resolution);

        // ── Crest foam readback (TEST / AUDIT) ───────────────────────────
        // Copy a DisplacedMesh's crest-foam texture (Params::crestFoam,
        // foam_crest.comp; level 0) to the host: `out` is resolution^2 floats,
        // row-major, over one `tileSize` of the water's REST coordinates (a
        // texel is a water parcel, not a place). min(value, 1) is the covered
        // fraction the shade draws there; above 1 the foam is a closed sheet.
        // DRAINS THE DEVICE (vkDeviceWaitIdle) and allocates a staging buffer
        // of resolution^2 * 4 bytes. Not a per-frame call. Returns false when
        // the mesh has no crest foam (the switch never came on for it).
        [[nodiscard]] bool readOceanCrestFoam(const DisplacedMesh& mesh,
                                              std::vector<float>& out,
                                              uint32_t& resolution, float& tileSize);

        // ── Wake ripple readback (TEST / AUDIT) ──────────────────────────
        // Copy one wake patch's ripple slopes (wake_ripple.comp, mip 0) to
        // the host: `out` holds resolution^2 texels of 4 floats (slope x,
        // slope z, the sum of their squares, and the image's alpha, 0 unless
        // the ripples write their height there), row-major, texel (ix, iz) at world
        // (ix, iz) * period / resolution modulo `period`: the patch's small
        // sea is periodic and world-anchored, and is shown only through its
        // ripples' window (DisplacedMesh::WakePatch). Exists so the Kelvin
        // wake's angle and transverse wavelength can be measured headless
        // (examples/vulkan/audits/ocean_metrics.cpp --wake).
        //
        // DRAINS THE DEVICE. Not a per-frame call. Returns false when the
        // mesh has no ripples or `patch` is out of range.
        [[nodiscard]] bool readWakeRipples(const DisplacedMesh& mesh, uint32_t patch,
                                           std::vector<float>& out,
                                           uint32_t& resolution, float& period);

        // ── Wake field readback (TEST / AUDIT) ───────────────────────────
        // Copy one layer of the mesh's wake field (wake_field.comp) to the
        // host as its last step left it: `state` holds resolution^2 texels of
        // 4 floats (foam, aeration, turbulence in m/s, lane), `velocity` of 2
        // (the water's flow over the ground, world x and z, m/s), row-major.
        // Layers 0..patches-1 are the producers' patches (DisplacedMesh::
        // wakePatches); the shore's windows follow them. Exists so the sparse
        // step can be compared texel for texel with a step over every texel
        // (THREEPP_WAKE_DENSE; tests/renderers/VulkanWakeSparse_test.cpp).
        //
        // DRAINS THE DEVICE. Not a per-frame call. Returns false when the
        // mesh has no wake field or `layer` is out of range.
        [[nodiscard]] bool readWakeField(const DisplacedMesh& mesh, uint32_t layer,
                                         std::vector<float>& state, std::vector<float>& velocity,
                                         uint32_t& resolution);

        // ── GridSmoke solver state readback (TEST / AUDIT) ───────────────
        // Copy a grid-smoke field's solver state (ParticleField::GridSmoke) to
        // the host as the last rendered frame's steps left it. The state lives
        // on two grids over the field's box: the SMOKE's (density, temperature,
        // fuel, oxygen) has resolution^3 cells, the AIR's (everything else) has
        // flowResolution^3. Every cell array is in x-fastest order, cell
        // (i, j, k) at i + n * (j + n * k) with n its grid's, its centre at the
        // box minimum + (index + 0.5) cells of that grid on each axis (cells
        // need not be cubes). The velocity is on the air cells' FACES:
        // (n + 1)^3 entries of 3 in the same x-fastest order over n + 1 (n =
        // flowResolution), entry (i, j, k) holding u on the x face at the min
        // side of cell (i, j, k), v on its min y face and w on its min z face;
        // the faces of the box's max sides are the entries at n, and a component
        // whose face does not exist (u at j = n, say) is 0.
        //
        // Exists so the solver's claims (the projection leaves no divergence, a
        // sealed box keeps its smoke, a wall keeps its two sides apart, a
        // symmetric set-up stays symmetric) are measured headless instead of
        // judged from a picture (tests/renderers/VulkanGridSmoke_test.cpp).
        //
        // DRAINS THE DEVICE. Not a per-frame call. Returns false when the field
        // is not a grid smoke or its solver has not run yet.
        struct GridSmokeState {
            uint32_t           resolution     = 0;// smoke cells per axis
            uint32_t           flowResolution = 0;// air cells per axis
            std::vector<float> velocity;     // m/s, 3 per face texel, (n + 1)^3 of them (above), wind included
            std::vector<float> density;      // 1 per smoke cell
            std::vector<float> temperature;  // 1 per smoke cell
            std::vector<float> fuel;         // 1 per smoke cell: unburnt fuel
            std::vector<float> oxygenDeficit;// 1 per smoke cell: the share of its oxygen used (0 fresh, 1 none left)
            std::vector<float> expansion;    // 1/s, 1 per air cell: the gas the last step's burn released in it
            std::vector<float> pressure;     // 1 per air cell: the last step's pressure solve
            // 1/s, 1 per air cell: what the last step's pressure solve removed: the velocity's divergence BEFORE
            // its projection, less the expansion (the projection leaves div = expansion)
            std::vector<float> divergence;
            std::vector<float> solid;        // 1 per air cell: 1 where a collider or box covers it (not the floor)
            std::vector<float> solidVelocity;// m/s, 3 per air cell: that solid's own motion
        };
        [[nodiscard]] bool readGridSmoke(const ParticleField& field, GridSmokeState& out);

        // ── GridSmoke fire light (TEST / AUDIT) ──────────────────────────
        // The light a burning grid smoke threw on its surroundings in the last
        // rendered frame (ParticleField::GridSmoke::lightScale): its glow summed
        // on the device over each eighth of its box, which the renderer read
        // back to make the frame's lights, and which of the eighths became one.
        // Octant i is the upper half of the box along x when bit 0 of i is set,
        // along y with bit 1 and along z with bit 2 (the upper half of an odd
        // cell count the larger). The sum is the glow of the frame that used
        // the last frame's slot before it, kFramesInFlight (2) frames earlier,
        // since the readback never waits for the device: to compare it with
        // readGridSmoke, hold the field's clock still for a few frames first.
        //
        // Host only: no device work, no wait. Returns false when the field is
        // not a grid smoke, or no sum came back for the last frame (the field
        // does not glow, its light is off, or it has only just started).
        struct GridSmokeLight {
            struct Octant {
                // W/sr: the octant's emission (the glow the march draws,
                // DensityRepr::emissiveIntensity included) times its cells'
                // volume, summed. Its light's intensity is this times lightScale.
                Vector3 intensity;
                Vector3 centroid;    // world: the glow's luminance-weighted centre, where its light is
                float   spread = 0.f;// m: the glow's rms distance from the centroid
                bool    lit    = false;// it is one of the frame's lights
            };
            std::array<Octant, 8> octants{};
            uint32_t              lights = 0;// how many of the octants are lights
        };
        [[nodiscard]] bool readGridSmokeLight(const ParticleField& field, GridSmokeLight& out) const;

        // ── GridLiquid state ─────────────────────────────────────────────
        // What a grid-liquid field's solver left after the last rendered frame
        // (ParticleField::GridLiquid): its SURFACE, the signed distance to the
        // water on the cell centres (m, negative inside), which an application
        // meshes and draws; and, when asked, the particles and the grid, which
        // the tests measure. Cell (i, j, k) is entry i + rx (j + ry k), its
        // centre at boxMin + (i + 0.5, j + 0.5, k + 0.5) cellSize; face texel
        // (i, j, k) of `velocity` is entry i + (rx + 1) (j + (ry + 1) k), with
        // u on the cell's min x face, v on its min y face, w on its min z face
        // and the faces that held a velocity in the fourth (bits 0, 1, 2).
        //
        // DRAINS THE DEVICE: a film or a still can call it every frame, a game
        // cannot. Returns false when the field is not a grid liquid or its
        // solver has not run yet.
        struct GridLiquidState {
            std::array<int32_t, 3> resolution{};// cells per axis
            float                  cellSize = 0.f;// m
            Vector3                boxMin;
            uint32_t               particles = 0;// particle slots in use (dead ones included)
            std::vector<float>     surface;      // 1 per cell centre
            // The particles in their slots. The solver moves particles between slots as it runs, so slot i is not the
            // same particle in two reads.
            std::vector<float>     positions;    // 4 per particle (with readParticles): xyz, w < 0 for a dead one
            std::vector<float>     velocities;   // 3 per particle (with readParticles)
            std::vector<uint32_t>  cells;        // 1 per cell (with readGrid): 0 air, 1 water, 2 solid
            std::vector<float>     pressure;     // 1 per cell (with readGrid): times dt over the water's density
            std::vector<float>     divergence;   // 1 per cell (with readGrid): 1/s, before the last projection
            std::vector<float>     velocity;     // 4 per face texel (with readGrid), m/s
            // The water's push on each body the last frame that stepped used (the first of GridLiquid::bodies, in
            // order), as means over that frame's steps: the force (N) and its torque about the body's `pivot` (N m),
            // what the water beside the body gave up to it (GridLiquid's BODIES). A still body's buoyancy, a
            // propeller's thrust and the torque against its turn.
            std::vector<Vector3>   bodyForce, bodyTorque;
            // The water's push, over the same steps, on everything that is not a body (the box's walls and the other
            // solids): zero without a body in the box.
            Vector3                wallForce;
            // Where each body the water moves (GridLiquid::Body::mass) is at the end of the last frame that stepped:
            // its centre of mass, its turn from its start, its velocity and angular velocity (for a body the host
            // poses: its pivot at its start, unturned, still).
            std::vector<Vector3>    bodyPosition, bodyVelocity, bodyAngularVelocity;
            std::vector<Quaternion> bodyQuaternion;
        };
        // The parcels a spray (ParticleField::Spray) had in the air two frames ago; 0 for a field that is none. Free.
        [[nodiscard]] std::uint32_t sprayParcels(const ParticleField& field) const;
        // The state of a ParticleField::GridLiquid after the last render(), also in the same animate iteration: it
        // submits that frame first, as readRGBPixels() does. False for a field that is none.
        [[nodiscard]] bool readGridLiquid(const ParticleField& field, GridLiquidState& out,
                                          bool readParticles = false, bool readGrid = false);

        // ── Gaussian-splat depth AOV ─────────────────────────────────────
        // A splat cloud is composited by a compute tile rasterizer and is in no
        // acceleration structure, so it writes no G-buffer depth and every
        // ray-traced consumer — the RT sensors, reflections, shadows — passes
        // straight through it. The raster already accumulates the alpha-weighted
        // expected view distance per pixel (it is what makes the cloud's motion
        // vectors computable); this switch exports it.
        //
        // What Expected is: for each pixel a cloud owns, sum(dist * alpha * T) /
        // (1 - T) — the depth of the cloud's opacity centroid along that ray.
        // Only where accumulated coverage exceeds 0.5, because below that the
        // geometry behind the translucent fringe is the better answer; the rest
        // reads 0. Nearest cloud wins where several overlap.
        //
        // What Expected is NOT: a surface. The expected value sits behind the
        // visible front of a splat by roughly the cloud's own thickness along
        // the ray, so it localizes a wall well and a foliage canopy poorly. For
        // picking and for coarse occupancy it is the right number; for metric
        // ranging against thin structure it is biased, knowingly.
        //
        // Median is the unbiased-for-surfaces statistic: the view distance at
        // which accumulated transmittance crosses 0.5, interpolated between the
        // two splats that straddle the crossing. Same coverage gate, same
        // nearest-cloud-wins rule, same image — only the statistic changes, and
        // only for the AOV (motion vectors and per-splat fog keep using the
        // expected value they have always used). It is what depth fusion wants
        // (plans/splat-surface-bake.md).
        //
        // OFF by default and a SETUP knob: turning the AOV on or off
        // reallocates the render targets (a full-res r32f per frame in flight),
        // so set it once before the render loop rather than per frame. Changing
        // only the statistic is a per-frame flag and reallocates nothing.
        // Primary view only — splats are not drawn into secondary views at all.
        enum class SplatDepthMode { Off, Expected, Median };
        void setSplatDepthAov(SplatDepthMode mode);
        // Expected, the statistic every pre-mode caller got.
        void setSplatDepthAov(bool enabled);
        [[nodiscard]] bool splatDepthAov() const;
        [[nodiscard]] SplatDepthMode splatDepthAovMode() const;

        // ── Multi-view: N cameras per frame ──────────────────────────────
        // A camera rig — a robot's cameras, a multi-sensor capture setup —
        // wants several viewpoints of the SAME simulated instant. Rendering
        // them by calling render() N times gives N different instants and pays
        // N times for one scene. addView instead attaches a persistent extra
        // view: every render() then produces the primary AND every added view
        // from one scene build, in a single queue submission.
        //
        // Each view gets its own G-buffer, its own temporal history and its own
        // camera state, so one camera cutting or moving cannot smear another.
        // World-space work — acceleration structures, lights, materials,
        // textures, probe GI — is built once and shared.
        //
        // Object3D::layers: a view draws the objects that share a layer with
        // its own camera. The shared work takes in what ANY camera of the
        // frame sees: an object one view alone shows is in every view's
        // reflections, shadows and GI, and a lamp one of them has lights them
        // all. A SplatCloud and a ParticleField's volume are drawn on the same
        // rule.
        //
        // Views are PERSISTENT. addView is expensive (it drains the device and
        // allocates a full deferred chain, reporting the cost); rendering an
        // existing view every frame is not. Do not add and remove per frame.
        //
        // Secondary views are deliberately plainer than the primary: native
        // resolution with the built-in temporal resolve, no DLSS/FSR, no
        // occlusion culling, no UI overlay, no depth of field, no lens or
        // sensor model. They are measurement cameras, not the display.
        //
        // Returns a handle (> 0), or 0 if the view could not be created —
        // notably when render() has not run yet, since a view shares the
        // primary's render pass and pipelines.
        uint32_t addView(Camera& camera, int width, int height);
        // Destroys the view and frees everything it owns. Returns false for an
        // unknown handle. Handles are never reused, so a stale one is inert
        // rather than dangerous.
        bool removeView(uint32_t handle);
        // A paused view is not prepared or drawn, and costs nothing: for a
        // second camera nobody is looking at. It keeps its resources; its last
        // picture stays readable, and resuming is a cut (no history carried
        // across the gap). Returns false for an unknown handle.
        bool setViewPaused(uint32_t handle, bool paused);
        // Repoint a view at a different camera. Treated as a CUT: the view's
        // temporal history is dropped rather than reprojected across a
        // discontinuity that never happened in world space.
        bool setViewCamera(uint32_t handle, Camera& camera);
        // This view's most recent frame as tightly-packed RGB8, row-major,
        // TOP-LEFT origin — the same convention as readRGBPixels (the Vulkan
        // readback is already top-down; there is no flip). Empty on an unknown
        // handle. Reads the view's own colour image, never the swapchain. Inside
        // canvas.animate() it finishes the frame first, as readRGBPixels() does.
        [[nodiscard]] std::vector<unsigned char> readViewRGBPixels(uint32_t handle);
        // This view's picture, and with `ids` the Ids attachment of the same
        // frame, one call behind and without waiting for the GPU: the call
        // queues a copy of the frame just rendered and returns the copy the
        // previous call queued (empty the first time, or for an unknown handle).
        // readViewRGBPixels and readViewGBufferAOV stall until the device is
        // idle; a loop that feeds a network every frame should not. Inside
        // canvas.animate() it ends the frame first, as those do.
        struct ViewFrame {
            std::vector<unsigned char> rgb;  // tightly packed RGB8, top-down
            std::vector<std::uint32_t> ids;  // four a pixel, as GBufferAOV::Ids
            int width  = 0;
            int height = 0;
        };
        [[nodiscard]] ViewFrame readViewDeferred(uint32_t handle, bool ids = false);

        // The same for the picture on screen, for a detector that looks where
        // you look. armPrimaryCapture asks the next render() to keep a copy of
        // its picture (after the temporal resolve and the lens and sensor
        // stage, before overlays) and of its object ids, both scaled to
        // width x height on the GPU; takePrimaryCapture returns the oldest
        // finished one not yet taken (empty until there is one, a few frames
        // later). Nothing waits for the GPU. Needs a swapchain that can be
        // copied from, as readRGBPixels does; false otherwise.
        bool armPrimaryCapture(int width, int height, bool ids = true);
        [[nodiscard]] ViewFrame takePrimaryCapture();
        // Pixel size of a view's output, as passed to addView. False if unknown.
        bool viewSize(uint32_t handle, int& width, int& height) const;

        // Show this view inside the primary's frame, with its top-left corner
        // at (x, y) in window pixels. The view's image is already resolved, on
        // the device and in the swapchain's format, so this is a single image
        // copy in the frame's own command buffer — no readback, no upload, no
        // texture, and no second submission.
        //
        // 1:1 only: `width`/`height` must equal the size the view was added at,
        // and a mismatch draws NOTHING rather than a filtered rescale. A
        // secondary resamples an image the view's temporal resolve already
        // produced exactly once, and sizing the view to its rect costs nothing.
        // Pass a rect that runs off the window edge and it is clipped.
        //
        // Composited after the scene capture (which stays a clean picture of
        // the primary camera alone) and before the UI overlay, so ImGui and
        // screen-space sprites still draw on top of it. False on an unknown
        // handle.
        bool setViewDisplayRect(uint32_t handle, int x, int y, int width, int height);
        // Back to a measurement camera: still rendered, still readable, no
        // longer drawn into the frame.
        bool hideView(uint32_t handle);

        // readGBufferAOV for a specific view. Handle 0 means the primary, so
        // this is the general form and readGBufferAOV is the shorthand.
        //
        // This is what makes a multi-camera rig useful for training data rather
        // than just for looking at: every camera yields not only colour but
        // lossless depth and the Ids attachment, whose .y channel is a stable
        // per-object instance id and whose .z carries the 8-bit semantic class
        // (see setObjectInstanceId / setObjectClassId). One readback per camera
        // gives depth, instance segmentation and semantic segmentation ground
        // truth for the same simulated instant, from N viewpoints.
        //
        // A stale or unknown handle returns false rather than falling back to
        // the primary: labels attributed to the wrong camera are worse than no
        // labels. Same layout contract as readGBufferAOV — tightly packed,
        // row-major, top-left origin, native GPU format.
        [[nodiscard]] bool readViewGBufferAOV(uint32_t viewHandle, GBufferAOV aov,
                                              std::vector<uint8_t>& out,
                                              int& width, int& height, int& bytesPerPixel);

        // Batched per-view form — the implementation the two single-AOV reads
        // above are a batch-of-one of. Same contract as readGBufferAOVs.
        [[nodiscard]] bool readViewGBufferAOVs(uint32_t viewHandle,
                                               const std::vector<GBufferAOV>& aovs,
                                               std::vector<AOVReadback>& out);

        // ── Segmentation labels for the Ids AOV ──────────────────────────
        // The Ids attachment's .y channel is a STABLE per-object instance id,
        // auto-assigned on first draw (unlike .x, the per-frame visible index,
        // it survives add/remove/hide/LOD). setObjectInstanceId overrides it for
        // a specific object; setObjectClassId tags an object with an 8-bit
        // semantic class written to .z bits 8..15 — so a single readback yields
        // both instance- and semantic-segmentation ground truth. Both take
        // effect on the next render. instanceId is clamped to [0, 2^31-1] (the
        // lidar reports the same id as int32); the auto-assigned ones start at
        // kFirstOwnInstanceId. classId is clamped to [0, 255]. Keyed by
        // Object3D::id, so calling before the object is added to the scene is fine.
        void setObjectInstanceId(const Object3D& obj, uint32_t instanceId) override;
        void setObjectClassId(const Object3D& obj, uint32_t classId) override;
        // Both, decoded from the Ids AOV of the last frame (the primary view's,
        // whatever scene and camera are passed).
        bool readLabels(Object3D& scene, Camera& camera, LabelImage& out) override;

        // ── An emissive that glows but is not a light ─────────────────────
        // By default every emissive mesh is also a light: its triangles join
        // the emitter list that ReSTIR DI and the emitter NEE loops sample, a
        // shadow ray per sample, at every shaded point, reflection hit and
        // glass hit, and that list is rebuilt on the CPU whenever the mesh
        // moves or deforms. For a lamp that is the point. For a faint
        // self-glow spread over a great many small triangles it is all cost:
        // a pile of 600 glowing candies (259k triangles at emissive 0.18) spent
        // most of the frame on it. castsLight = false takes the object out of
        // that list. Its emissive still shows on its surface, in reflections
        // and through glass, and it still lights what is near it through the
        // diffuse GI bounce (a GI ray that lands on it keeps its emission),
        // but nothing samples it as a light. Keyed by Object3D::id like the
        // ids above, so it may be called before the object is added; takes
        // effect on the next render. castsLight = true restores the default.
        //
        // Shadows are separate: an emissive surface casts ray shadows like any
        // other, whatever this flag says. A lamp placed inside its own glowing
        // housing (a bulb, a lantern) needs Object3D::setRayCastShadow(false)
        // on the housing to shine out of it.
        void setEmissiveCastsLight(const Object3D& obj, bool castsLight);

        // ── GPU event camera (DVS) detector ───────────────────────────────
        struct EventCameraParams {
            float    threshold        = 0.15f;
            float    decay            = 0.85f;
            float    minLuma          = 0.005f;
            uint32_t maxEventsPerPixel = 5;
            uint32_t frameTimeUs       = 0u;
        };

        // 16-byte event record. Matches the GPU layout byte-for-byte.
        struct Event {
            uint32_t x;
            uint32_t y;
            int32_t  polarity;// +1 (bright) / -1 (dark)
            uint32_t t_us;
        };
        // What the detector looks at.
        //   Shaded — a deterministic Lambert proxy shaded from the raster
        //            G-buffer (event_shade.comp): directional lights + ambient
        //            + emissive, metalness-damped; no specular, shadows, GI,
        //            transmission or point/spot lights. Cheap and noise-free
        //            (raster jitter is gated off so a static scene emits
        //            nothing), but it only sees silhouettes and diffuse
        //            texture — water glitter, backlit cloth and light flashes
        //            do not fire. The default, and what eventsOnlyMode uses.
        //   Final  — the presented frame: post-TAA/upscale/tonemap, the same
        //            pixels readRGBPixels returns, box-averaged down to the
        //            sensor resolution (a DVS pixel integrates its photodiode
        //            area). Everything the picture shows fires, at the cost of
        //            inheriting the picture's temporal residue (denoiser,
        //            auto-exposure drift). Raster jitter stays ON (TAA resolves
        //            it). Ignored — Shaded is used — while eventsOnlyMode is
        //            on, since no final frame exists then.
        // Switching while enabled re-latches the per-pixel reference on the
        // next frame (which then emits nothing) instead of firing a
        // whole-frame burst on the proxy-vs-final luma jump. Flip it at a cut.
        enum class EventCameraSource { Shaded, Final };
        void setEventCameraEnabled(bool enabled);
        [[nodiscard]] bool eventCameraEnabled() const;
        void setEventCameraSource(EventCameraSource source);
        [[nodiscard]] EventCameraSource eventCameraSource() const;
        void setEventCameraParams(const EventCameraParams& params);
        [[nodiscard]] EventCameraParams eventCameraParams() const;
        [[nodiscard]] std::vector<unsigned char> readEventCameraVisualisation() const;
        size_t readEventCameraVisualisationInto(unsigned char* dst, size_t cap) const;
        void setEventCameraResolution(uint32_t width, uint32_t height);
        [[nodiscard]] std::pair<uint32_t, uint32_t> eventCameraResolution() const;
        size_t readEventStreamInto(Event* dst, size_t cap, bool* overflowed = nullptr) const;
        void setEventsOnlyMode(bool enabled);
        [[nodiscard]] bool eventsOnlyMode() const;

        void dispose() override;

        // ── Deterministic frame clock ─────────────────────────────────────
        // Pins every wall-clock read the frame path makes — the TAA's frame time,
        // the shade's animation timeSec, DLSS/FSR frame deltas, ocean foam
        // decay, deform timestamps, the cloud clock — to an app-supplied
        // simulation time. Call once per frame BEFORE render() with a
        // monotonically non-decreasing value; stepping it by a fixed dt makes
        // the rendered output replayable bit-for-bit across runs (raster AOVs
        // already are; the beauty frame additionally needs this because its
        // temporal passes otherwise depend on the real frame time).
        // Negative disables and returns to the wall clock (the default).
        // Sensor pipelines should drive this with the same sim clock that
        // stamps their measurements (see extras/sensors/Sensor.hpp).
        void setSimTime(double seconds) override;

        // Hard restart of every temporal accumulator, on every live view: the
        // TAA history, the reprojection validity of the deferred shade's
        // per-frame histories (GI, shadow, reflections, volumetric fog). The
        // next render() starts them from nothing, as the
        // first frame does. Meant for the start of a capture once a scene has
        // finished STREAMING: terrain tiles that land at run-dependent frames
        // put run-varying content into every history, and an exponential
        // average never returns to bit-equality within float precision, so a
        // replayable capture restarts the histories after the scene is stable.
        // Costs one frame of temporal convergence. Takes effect on the next
        // render().
        void resetTemporalHistory();

        // The camera jumps with the next render(): a film cut, another seat.
        // What the renderer remembers of the last picture is dropped on every
        // live view, without the wait for the device resetTemporalHistory()
        // has, so a cut costs no frame. What belongs to the world stays: the
        // light probes, the acceleration structures, the sample sequence.
        void cameraCut();
        [[nodiscard]] double simTime() const override;

        // Debug/audit readback of the temporal-resolve endpoints for the LAST
        // completed frame: `input` = the TAA input image (the shade → bloom →
        // post-composite product; BGRA8 at the render extent), `history` = the
        // history slot that frame wrote (RGBA16F at the output extent).
        // Splits "the shading diverged" from "the temporal resolve diverged"
        // in the determinism audit (examples/vulkan/audits/vulkan_aov_audit.cpp).
        // Full device sync per call — an audit instrument, not a capture path.
        // The TAA input is frame-local scratch whose memory later passes
        // reuse, so by the time a frame completes it holds their data; run
        // with THREEPP_VK_NO_ALIAS=1 to read the image itself.
        bool readTaaDebugImages(std::vector<uint8_t>& input, int& inW, int& inH,
                                std::vector<uint8_t>& history, int& histW, int& histH);

        // Same instrument one stage earlier: the linear-HDR scene image the
        // shade/denoise chain wrote this frame (bloom's sceneHdr; RGBA16F at
        // the render extent), BEFORE bloom and the post composite touch it.
        // taa.input diverging while sceneHdr is exact indicts bloom/post;
        // sceneHdr diverging under --no-denoise indicts the shade dispatch
        // itself. With DLSS or FSR drawing and bloom on, the image holds the
        // bloom's input after a frame instead: the upscaled picture, taken
        // down to this extent. Full device sync per call — audit instrument,
        // not capture.
        // sceneHdr shares its memory with images live outside the shade → post
        // stretch of the frame (the tail's scratch, the other frame-in-flight
        // slot's sceneHdr) and holds nothing after a frame: this returns false
        // unless THREEPP_VK_NO_ALIAS=1 gives it an allocation of its own.
        bool readSceneHdrDebug(std::vector<uint8_t>& hdr, int& w, int& h);

        // The finest split: FNV-1a hash of each deferred-shade temporal image
        // for the last completed frame — {indirect, momentsSq, reflect,
        // reflAux, shadowVis, directU}. The first name whose hash differs
        // between two same-seed runs is the pass the divergence enters at.
        // directU is the control: analytic direct light, no rays, no history —
        // if IT diverges the shade dispatch itself is non-deterministic.
        // Empty result before the first frame. Full device sync per call.
        // atrousA/B are frame-local scratch whose memory later passes reuse;
        // their hashes describe those passes' data unless the renderer runs
        // with THREEPP_VK_NO_ALIAS=1.
        std::vector<std::pair<std::string, uint64_t>> debugHashShadeImages();

        // Raw dump of the probe-GI SH-L1 store (kProbeCount × kProbeShVecs × vec4:
        // four of irradiance, one of sky openness) for byte-level divergence
        // forensics: which probe, which SH band, how large. With `depth`, the
        // Chebyshev depth store too (kProbeCount × kDepthTexels ×
        // packHalf2x16(mean, mean²)). Audit instrument; full device sync per
        // call.
        static constexpr uint32_t kProbeShVecs = 5;
        bool readProbeShDebug(std::vector<uint8_t>& sh, std::vector<uint8_t>* depth = nullptr);

        // ImGui integration handles (Vulkan types erased to void* / uint32_t).
        [[nodiscard]] void* nativeInstance() const;
        [[nodiscard]] void* nativePhysicalDevice() const;
        [[nodiscard]] void* nativeDevice() const;
        [[nodiscard]] void* nativeGraphicsQueue() const;
        [[nodiscard]] uint32_t graphicsQueueFamily() const;
        [[nodiscard]] uint32_t nativeSwapchainFormat() const;// cast to VkFormat
        [[nodiscard]] uint32_t imageCount() const;            // swapchain image count

        // Callback invoked once per frame inside the present render pass, after
        // the scene has been written. The argument is a VkCommandBuffer
        // (type-erased). Set null to disable.
        void setOverlayCallback(std::function<void(void*)> callback);

        // Inside Canvas::animate it draws into the frame render() has open, or
        // opens one of its own when nothing was rendered. Outside it, render() has
        // already finished the frame: on a headless canvas the interface is added
        // to that picture for the readback to come, in a window it comes too late.
        // With `last` it is kept for the end of the frame, after the overlay callback.
        void renderUi(const ui::DrawList& list, bool last = false) override;

        // Henyey-Greenstein anisotropy for the fog phase function. Clamped to
        // [-0.95, 0.95]. No effect when scene.fog is unset.
        void setFogAnisotropy(float g);
        [[nodiscard]] float getFogAnisotropy() const;

        // World-Y of the water surface. Bounds the underwater MURK
        // (setUnderwaterMurk) to the water column below this Y; the air fog
        // (scene.fog) is NOT clipped by it. Default 1e30 (no limit).
        void setFogWaterSurfaceY(float y);

        // Underwater murk — a homogeneous absorption/tint medium clipped to BELOW
        // setFogWaterSurfaceY (the water body's own attenuation). Phase 2 fog
        // unification decouples this from scene.fog: scene.fog is now the AIR
        // medium (haze / god rays, unclipped) and this is the SEPARATE below-water
        // medium, so a scene can hold clear air above the waterline and murk below
        // (the fjord). density = σ_t (1/m; 0 = off, the default); color = inscatter
        // tint. Pair it with setFogWaterSurfaceY to set the clip plane.
        void setUnderwaterMurk(float density, const Color& color);
        // The same medium with an extinction PER CHANNEL (1/m; red, green, blue).
        // The scalar form extinguishes all three alike, so what is seen through
        // the water is dimmed and keeps its hue. With red extinguished fastest,
        // as in any natural water, it moves to the water's own hue with distance,
        // on the view leg and on the sun's leg down to it. The colour the water
        // saturates to is unchanged (color times the ambient light). The murk is
        // off unless all three are positive.
        void setUnderwaterMurk(const Vector3& extinction, const Color& color);
        // density is the extinction of the clearest channel.
        [[nodiscard]] std::pair<float, Color> underwaterMurk() const;
        [[nodiscard]] Vector3 underwaterMurkExtinction() const;
        // A per-channel extinction from the murk colour: density for the channel
        // the colour holds most of, and density * (max / channel)^strength for the
        // other two (at most 8 times density). strength 1 is a water that
        // scatters all three channels alike and takes its colour from what it
        // absorbs; 0 gives the scalar murk.
        [[nodiscard]] static Vector3 murkExtinctionFromColor(float density, const Color& color, float strength = 1.f);

        // How fast the light of the sky dies with depth under the murk. The
        // environment, AmbientLight and HemisphereLight terms of a point under
        // the water surface are scaled by exp(-falloff * extinction * depth), per
        // channel, and what they lose is made up by the water's own light (the
        // murk colour times the ambient light, as the murk in-scatter), so that
        // a surface far down is lit by the water round it and not by a sky it
        // cannot see. 1 takes the murk's extinction over the vertical distance
        // to the surface; 0 (the default) leaves the ambient terms as they are
        // at any depth.
        void setUnderwaterAmbientFalloff(float falloff);
        [[nodiscard]] float underwaterAmbientFalloff() const;

        // ParticleField billboards under the murk, seen from a camera in the air.
        // A flat water surface seen at a slant squeezes what is under it toward
        // the horizon; a billboard is drawn round at the size its path length
        // gives it, and so shows more light than the mote sends (10 times at 5
        // degrees over the surface). On, a submerged sprite is scaled by the
        // solid angle refraction leaves it: about cos i / cos t, on top of the
        // Fresnel loss it already takes at the crossing. Motes just under the
        // surface then fade out toward the horizon instead of sparkling on the
        // water. On by default; off draws the sprite at the full light of its
        // path length, as the renderer did before 2026-10. No effect on a camera
        // under water or a sprite in the air.
        void setUnderwaterSpriteForeshortening(bool on);
        [[nodiscard]] bool underwaterSpriteForeshortening() const;

        // Render scale. The scene shade + hybrid raster G-buffer run at (swapchain
        // extent × scale); the temporal upscaler (DLSS, FSR or TAA) reconstructs
        // full resolution. Clamped to [0.25, 1.0]. Default 0.67. The G-buffer
        // readbacks (readGBufferAOV, cameraIntrinsics, frame interop) have the
        // scaled extent: set 1.0 to pair them pixel for pixel with the picture.
        // Issues a vkDeviceWaitIdle internally — not callable from inside
        // render().
        void setRenderScale(float scale);
        [[nodiscard]] float renderScale() const;

        // ── Orthographic camera: 3D view or 2D overlay? ──────────────────
        // An OrthographicCamera means two different things to this backend. By
        // default (false) a standalone render() with one is the HUD/2D path:
        // the scene's Sprites, Lines, Points and Meshes are drawn as flat
        // unlit fills over the swapchain — what an SVG layer or a screen-space
        // overlay wants, and what every 2D user of this renderer already gets.
        //
        // Set true when the ortho camera is a real 3D VIEW (an editor's axis
        // views, an isometric game camera). The frame then takes the same
        // deferred path a perspective camera does — G-buffer, analytic lights,
        // ray-traced shadows, GI, reflections, fog, tone mapping — so the two
        // projections shade identically instead of one falling back to flat
        // colour. Parallel rays are reconstructed per pixel, which costs one
        // uniform-branch in the shading passes and nothing when off.
        //
        // Only the STANDALONE render() call is affected. The HUD pattern (a
        // perspective render(), then a second render() with an ortho camera
        // over a HUD scene) still composes overlay-only onto the open frame
        // regardless of this flag. Depth of field is skipped under an ortho
        // camera: a parallel projection has no lens, so there is no circle of
        // confusion to compute.
        void setOrthographicSceneRendering(bool enabled);
        [[nodiscard]] bool orthographicSceneRendering() const;

        // ── AMD FidelityFX FSR 3.1 upscaler runtime toggle ───────────────
        // Only meaningful when built with -DTHREEPP_WITH_FSR (Windows/Vulkan) and
        // the FSR context created (fsrAvailable() == true); otherwise this is a
        // no-op and the built-in TAA temporal upsampler always runs. Frame-to-frame
        // switchable (no device idle) — flipping resets the temporal history so the
        // switched-to path doesn't inherit the other's accumulation. Default on.
        void setFsr(bool enabled);
        [[nodiscard]] bool fsr() const;          // FSR is the active upscaler now
        [[nodiscard]] bool fsrAvailable() const; // compiled in + context created

        // ── NVIDIA DLSS Super Resolution runtime toggle ──────────────────
        // Only meaningful when built with -DTHREEPP_WITH_DLSS (Windows/Vulkan)
        // and the NGX feature created on an RTX GPU (dlssAvailable() == true);
        // otherwise a no-op. DLSS OUTRANKS FSR when both are available and
        // enabled; setDlss(false) hands the frame back to FSR (if on) or the
        // built-in TAA. Frame-to-frame switchable — flipping resets the
        // temporal history. Default on.
        void setDlss(bool enabled);
        [[nodiscard]] bool dlss() const;          // DLSS is the active upscaler now
        [[nodiscard]] bool dlssAvailable() const; // compiled in + feature created

        // ── NVIDIA DLSS Ray Reconstruction runtime toggle ────────────────
        // A second NGX feature (nvngx_dlssd.dll) that denoises and upscales
        // in one evaluate, replacing DLSS Super Resolution's on the frames it
        // runs. Default on. Honoured only while DLSS runs (dlss() == true) and
        // the denoiser is on (denoise() == true: RR takes its place); the
        // feature is created on the next rendered frame, so
        // dlssRayReconstruction() turns true from then on. In place of the
        // deferred denoiser it takes one ray per denoised term (soft sun, GI,
        // emitters, reflections) with the shade's albedo, normal, roughness
        // and hit-distance guides; a frame with nothing noisy to denoise only
        // pays its resolve.
        // Known gap: dense, noisy foliage (a forest under a traced sun with
        // AO and GI) resolves about 9 % brighter than the mean of the input
        // RR was given, most in the darkest areas. The lift is inside the NGX
        // evaluate: its exposure scale, the MSAA G-buffer and the specular
        // guides were ruled out.
        // RR's output moves with every NGX DLL update: image baselines pin it
        // off with setDlssRayReconstruction(false).
        void setDlssRayReconstruction(bool enabled);
        [[nodiscard]] bool dlssRayReconstruction() const;          // RR is the DLSS evaluate now
        [[nodiscard]] bool dlssRayReconstructionAvailable() const; // driver + nvngx_dlssd.dll

        // ── Ray tracing ──────────────────────────────────────────────────
        // True when the device has inline ray queries and acceleration
        // structures (VK_KHR_ray_query + VK_KHR_acceleration_structure), and
        // THREEPP_VULKAN_NO_RT=1 did not force them off. When false the
        // renderer still draws every frame, as a raster renderer: the sun and
        // the shadowed lamps cast shadows from shadow maps (setShadowMode), GI
        // is sky and environment light only (no traced bounce, no probe grid),
        // reflections and refraction show the environment only (a reflected
        // surface is lit without shadows), as does what is seen through a
        // blended surface, RTAO is off, and the lidar sensor throws.
        [[nodiscard]] bool rayTracingSupported() const;

        // Builds, on worker threads, every deferred-shade permutation this
        // machine has built before and this renderer has not, and saves the
        // pipeline cache with all this renderer has compiled so far, as each is
        // finished and at the end (nothing is written when that has not changed
        // since the last save). The list of permutations is a text file beside
        // the cache in the temp directory
        // (threepp_pipeline_cache.<device>.shade_history.txt), kept across
        // shader builds. After a shader edit each permutation is the full
        // compile, up to minutes each on a laptop, and the first frame that
        // needs one otherwise pays it on the render thread; this pays them all
        // at once, in parallel. A permutation the cache holds takes about a
        // millisecond. maxThreads 0 is half the hardware threads, or fewer when
        // the free memory has no room for as many compiles (with ray tracing up
        // to 5 GB each, without 2 GB). Returns the number built.
        std::size_t prewarmShadePermutations(unsigned maxThreads = 0);

        // ── Fast mode ────────────────────────────────────────────────────
        // For high frame rates (a screen of 240 Hz): a ray or two a pixel, and no
        // denoiser. Off by default; switched at any time, and the frames go on as
        // they are until the kernels of the other mode are compiled (up to a
        // minute the first time, cached afterwards). While it is on:
        //   * the sun's shadows are found by one ray a pixel, averaged over the
        //     frames before and, in a shadow's soft edge, over the pixels round
        //     about that lie in it too. Those of the lamps with castShadow come
        //     from shadow maps. With setShadowMode(ShadowMaps) the sun has its
        //     maps too, cheaper in a scene of few triangles; with Off there are
        //     no shadows;
        //   * the shadows of every other light (lamps without a map, rect
        //     lights, glowing surfaces, a second sun, the first past its maps)
        //     come from a few rays at half resolution, averaged over up to 24
        //     frames; in fog the lamps have the maps' shadows alone. What the
        //     glowing surfaces give is summed over the whole of each (of more
        //     than 64 of them, those far off in groups, and their highlights as
        //     well), and the rays only tell how much of it is seen;
        //   * the light that surfaces send each other, and the AO
        //     (setDeferredAO), are found by one ray to every four pixels,
        //     averaged over up to 32 frames and with those round about on the
        //     same surface. What such a ray lands on has the probe grid's light
        //     (setProbeGI). The shade of what is narrower than those four
        //     pixels, a groove or the gap between two logs, is told from the
        //     depth picture at every pixel;
        //   * a metal, which shows nothing but what it reflects, traces one ray
        //     from every pixel, averaged over up to 16 frames and with those of
        //     the pixels round it as far as they reflect the same. What mirrors
        //     (a metal up to a roughness of 0.25, anything else that smooth where
        //     it is seen at a low angle) traces one as well, and glass and water
        //     their own; what water too far off to show its waves mirrors is
        //     averaged over up to 24 frames. Any other glossy surface (up to a
        //     roughness of 0.7) has a part of the rays above for its reflection,
        //     and the rest reflect the sky and the light round them;
        //   * the denoiser, ReSTIR DI and DLSS Ray Reconstruction, which clean the
        //     traced light's noise, do not run: DLSS Super Resolution takes the
        //     frame, or with setDlss(false) FSR or the built-in TAA, the cheapest.
        // The other settings keep what they were set to and hold again once it is
        // off. Without ray tracing (rayTracingSupported()) it changes nothing:
        // such a device's frames have no rays to save.
        void setFastMode(bool enabled);
        [[nodiscard]] bool fastMode() const;      // as set
        [[nodiscard]] bool fastModeActive() const;// what the last frame was drawn with

        // ── Shadows ──────────────────────────────────────────────────────
        // How the sun (directional light 0) and the point and spot lamps
        // shadow the surfaces the camera sees, the water, the fog and the lit
        // particles.
        //   RayTraced   a shadow ray per light per pixel, every lamp included,
        //               soft by the light's size. Needs ray query.
        //   ShadowMaps  rasterised depth maps, every frame, per view: the sun
        //               in cascades fitted to the view's camera
        //               (setShadowDistance, setShadowCascades), and the
        //               strongest lamps near the camera in maps of their own
        //               (setShadowedLamps). PCF-filtered as three.js r186.
        //               Cheaper than the rays; the edges are those of a
        //               filtered map. On a ray-tracing device, a point past the
        //               last cascade and a lamp without a map are traced.
        //   Off         no shadows.
        //   Auto        RayTraced where rayTracingSupported(), else ShadowMaps.
        // RayTraced on a device without ray query runs ShadowMaps. Default
        // Auto; THREEPP_VK_SHADOW_MODE=auto|rt|sm|off sets the starting value.
        // The maps replace the visibility at the shaded pixel only: a
        // reflection, a GI bounce or a probe ray is traced as before on a
        // ray-tracing device and unshadowed without one. Rect area lights
        // have no map (traced, or unshadowed without ray query).
        // Per light, LightShadow::bias (depth units of the map, negative =
        // toward the light, as three.js), normalBias (metres along the
        // receiver's normal; 0 = 1.5 texels of the map there), radius (PCF
        // radius in texels) and intensity are honoured, and the sun's map size
        // is its shadow->mapSize.x (2048 for the environment's sun). Casters are
        // everything a shadow ray would hit: Object3D::castShadow and
        // receiveShadow are not read, nor is the GL renderer's shadowMap()
        // configuration. THREEPP_VK_SHADOW_MAPSIZE=<n> caps every map's size.
        enum class ShadowMode { Auto, RayTraced, ShadowMaps, Off };
        void setShadowMode(ShadowMode mode);
        [[nodiscard]] ShadowMode shadowMode() const;      // as set
        [[nodiscard]] ShadowMode activeShadowMode() const;// what runs: never Auto
        // How far the sun's cascades reach from the camera, in metres. 0 (the
        // default) = the camera's far plane, clamped to [50, 2000].
        void setShadowDistance(float metres);
        [[nodiscard]] float shadowDistance() const;
        // Cascades over that distance, 1-4 (default 4).
        void setShadowCascades(uint32_t n);
        [[nodiscard]] uint32_t shadowCascades() const;
        // The sun's cascades keep the static casters' depth in a cache while
        // the camera stays within a margin of where they were drawn. By
        // default (0) any change to the static casters (a mesh that starts
        // or stops moving, is hidden or shown, a LOD crossfade handing over
        // the shadow) redraws them at once, which a scene whose LODs change
        // as the camera moves pays on every frame. With n > 0 a cascade
        // keeps such changes for up to n frames: a caster that joined the
        // static set is drawn over the cache meanwhile, but one that left it
        // still casts its old shadow there until the redraw (a mesh that
        // starts moving leaves its shadow behind for up to n frames; a LOD
        // level handing over to another at the same place does not show).
        // At most one cascade is redrawn for this per frame.
        void setShadowCacheStaleFrames(uint32_t frames);
        [[nodiscard]] uint32_t shadowCacheStaleFrames() const;
        // How many spot and point lamps get a shadow map per frame (defaults 4
        // and 8; at most 8 and 16). Only lamps with castShadow == true are
        // candidates (a shadowless lamp never pays for a map, which is the
        // scene drawn again into its faces every lit frame); among them the
        // lamps lit and in the camera's frustum are chosen once a frame from
        // the primary camera by power over the squared distance to the
        // camera, and a lamp keeps its map until a newcomer is twice as
        // strong. A lamp without a map casts NO shadow in ShadowMaps mode on a
        // device without ray query: its light passes through walls. A
        // secondary view uses the primary's lamp choice.
        void setShadowedLamps(uint32_t spots, uint32_t points);
        [[nodiscard]] uint32_t shadowedSpots() const;
        [[nodiscard]] uint32_t shadowedPoints() const;

        // Material-texture anisotropic filtering. Default AUTO (0), which is
        // 16× in EVERY mode — jittered or not. Pass 1..16 to force a fixed
        // level (1 = isotropic trilinear); 0 restores AUTO. Runtime-safe, and
        // also settable at startup with THREEPP_VK_ANISO=<n>.
        //
        // An earlier AUTO policy dropped to isotropic whenever the raster was
        // jittered (built-in TAA, DLSS, FSR), on the theory that re-sharpening
        // grazing-angle detail back to pixel frequency was the dominant carrier
        // of the "whole scene shimmers at a distance" residual. Later triage
        // attributed that shimmer to other sources; the isotropic fallback only
        // mip-blurred ground and facade textures at distance for no stability
        // gain, so it was withdrawn. setTextureAnisotropy(1) restores it.
        void setTextureAnisotropy(float aniso);
        [[nodiscard]] float textureAnisotropy() const;// the override; 0 = auto

        // Starts on the textures of every mesh under `object` (mip chains and block compression, most of a first
        // frame's time) on worker threads and returns at once: for a scene that is loaded in parts, while the rest of
        // it is still being made. The frame that first draws them takes them ready, or waits for what is left. A
        // texture must not be edited before that frame.
        void prepareTextures(Object3D& object);

        // Selects the demodulated filtered-lighting pipeline. Default ON.
        //   ON  — the stochastic 1-spp GI is cleaned by an SVGF variance-guided
        //         à-trous filter, direct shadows use a denoised soft-shadow
        //         visibility ratio, and the traced reflection is turned into a
        //         roughness-driven gloss by the reflection reconstruction pass.
        //   OFF — the inline DETERMINISTIC path: deterministic AO/GI, inline
        //         shadowed light loops, and SHARP mirror reflections (rough
        //         metals lose their gloss). This toggle therefore changes MATERIAL
        //         APPEARANCE, not just noise.
        // Intended as an A/B discriminator between the two shading paths, NOT a
        // quality/perf dial. Probe GI requires it ON. While DLSS runs, ON brings
        // in DLSS Ray Reconstruction in place of the filters
        // (setDlssRayReconstruction).
        void setDenoise(bool enabled);
        [[nodiscard]] bool denoise() const;

        // Per-NEE-sample firefly clamp used by the deferred highlight suppress.
        // Default 30.0; 0 disables (1e30 sentinel).
        void setFireflyClamp(float cap);
        [[nodiscard]] float fireflyClamp() const;

        // Angular RADIUS (degrees) of directional lights for the deferred
        // renderer's soft sun shadows: the primary shadow ray is jittered within
        // this cone, so thin occluders (slats, railings, foliage) cast a narrow
        // stable penumbra instead of a per-frame hard-shadow coin flip that TAA
        // cannot converge. The real sun subtends ~0.27°. Default 0: the exact
        // hard 1-ray shadow. With shadow maps (ShadowMode::ShadowMaps) it widens
        // the sun's PCF kernel by the penumbra of a caster 1 m above the
        // receiver; the maps' penumbra does not grow with the caster's height.
        void setSunAngularRadius(float degrees);
        [[nodiscard]] float sunAngularRadius() const;

        // ReSTIR DI master toggle: resampled importance sampling of the
        // emitters at primary surfaces (RIS over this frame's candidates, one
        // shadow ray; ReSTIR's temporal and spatial reuse are gone, as no gain
        // and an overshoot after every camera cut) for the deferred shade's
        // next-event estimation. ON by default — it is what makes many-light
        // and emissive-geometry scenes converge at 1 spp, so it is the path the
        // renderer is tuned and golden-tested against.
        // setRestirDIEnabled(false) bypasses the primary RIS branch and falls
        // back to the legacy per-light NEE loops: cheaper with a handful of
        // lights, markedly noisier with many, and a useful A/B when triaging an
        // emitter-sampling artifact.
        void setRestirDIEnabled(bool enabled);
        [[nodiscard]] bool restirDIEnabled() const;

        // Stochastic tiling of the detail and terrain-band layers
        // (MaterialWithDetailMap, MaterialWithTerrainMaps): give each lattice
        // vertex its random offset from an exact integer hash. The default float
        // hash can hand one vertex two different offsets in the two triangles
        // that share it, and the texture then steps along that lattice edge:
        // hard straight lines at 0, 60 and 120 degrees in world xz. On, the lines
        // are gone and every offset is a different random draw, so a scene with
        // these layers changes its texture placement. OFF by default until the
        // look is judged; affects nothing without those layers.
        void setStochasticTilingIntegerHash(bool enabled);
        [[nodiscard]] bool stochasticTilingIntegerHash() const;

        // Where ParticleField billboards or their glow are composited AFTER the
        // post stack, they take exposure and the tone map by hand, and the white
        // balance and the colour grade (setWhiteBalance, setColorGrade) do not
        // reach them unless this is on; then they get both, in the post stack's
        // order. That is the field glow on every path, and the billboards
        // themselves on the built-in TAA path and on secondary views. On the
        // DLSS/FSR path the billboards are blended into the scene before the
        // post composite and always take its white balance and grade, so this
        // switch does not apply to them there (over a solid-colour background,
        // which the post stack shows ungraded, they stay ungraded too). Changes nothing without a white
        // balance or grade; ParticleSprites and world sprites are not
        // covered. OFF by default.
        void setOverlayColorGrade(bool enabled);
        [[nodiscard]] bool overlayColorGrade() const;

        // The overlay passes (world sprites, overlay-layer and unlit transparent
        // meshes, lines, wireframes) depth-test against a depth buffer of their
        // own at display resolution. By default the scene is rasterized a second
        // time to fill it, one draw per visible entry: on a forest of 265k
        // instances that is 1.1 ms of CPU and 0.95 ms of GPU a frame for a
        // couple of glass panes (2026-11-01). On: the G-buffer's depth is
        // resampled into it instead (one fullscreen triangle), the form the
        // renderer already takes when only particle billboards want it. The
        // resampled depth is the render-scale, TAA-jittered one, so an overlay
        // drawn ON a surface (a wireframe over its mesh, a line along an edge)
        // can flicker against it: a scene with lines or wireframe materials
        // keeps the drawn depth whatever this says. OFF by default.
        void setOverlayDepthFromGbuffer(bool enabled);
        [[nodiscard]] bool overlayDepthFromGbuffer() const;

        // Cutout ray distance, in world units; 0 (the default) is off.
        // A shadow ray that crosses an alpha-cutout surface (a leaf card, a
        // grid) alpha-tests it in the shader, one round trip per surface
        // crossed: in a scene of card trees that is most of what the sun's
        // shadows cost. Beyond this distance from the camera such a surface
        // is opaque to visibility rays (shadow, emitter, probe): the first
        // card a ray meets blocks it. A far tree's shadow is then its cards'
        // outline, without the light between the leaves. What the camera sees
        // of the surface itself is unchanged, and so are reflections and GI
        // (their rays already take a cutout as solid).
        // An object counts as far when the whole of its bounds is; the
        // camera in question is the one render() is called with, for every
        // view of that frame. Re-evaluated as the camera moves, in steps of
        // 5 % of the distance. Takes effect at the next render().
        void setCutoutRayDistance(float metres);
        [[nodiscard]] float cutoutRayDistance() const;

        // Cutout ray cap; 0 (the default) is off, 15 the most.
        // The other answer to the same cost, per ray instead of per object: a
        // shadow ray is taken as blocked once it has passed this many
        // transparent texels of alpha-cutout surfaces. A ray that deep in
        // foliage is nearly always blocked further on, so the test stops
        // paying for it. Rays that cross fewer cutouts are exact: a crown's
        // sunlit top and a lone branch's shadow keep their leaves; what goes
        // is the light that finds its way through a whole crown. Applies to
        // the deferred path's direct-light shadow rays and needs no rebuild.
        // fromDistance (world units, 0 = everywhere, 1020 at most, in steps
        // of 4): the cap holds for what is shaded at least that far from the
        // eye. Nearer shadows are exact; it is at a few metres that a capped
        // shadow shows the cards' outlines. Takes effect at the next render().
        void setCutoutRayCap(unsigned int texels, float fromDistance = 0.f);
        [[nodiscard]] unsigned int cutoutRayCap() const;
        [[nodiscard]] float cutoutRayCapFrom() const;

        // The deferred shade's ray budget. Each knob's default renders as
        // before; all take effect at the next render().
        // Soft sun distance (metres, 0 = off, the default): past it from the
        // eye the soft sun's 3-ray penumbra probe, where its rays disagree,
        // returns their mean instead of tracing 13 more, and the denoiser
        // smooths the coarser penumbra. Nearer penumbrae are refined as before.
        void setSunSoftDistance(float metres);
        [[nodiscard]] float sunSoftDistance() const;
        // The sun's volumetric fog march (shafts through height fog): the most
        // shadow-traced steps a pixel takes (1 to 64, default 12) and the range
        // (metres from the eye, 0 = the whole leg, the default) they cover. The
        // steps stand where the haze is, and a pixel with little haze before it
        // takes fewer. With a range, the steps sit within it, where the shafts between
        // near trunks are, and 8 untraced steps take the rest of the leg,
        // lit through the shadow maps where they cover it, else unshadowed.
        void setFogMarchSteps(unsigned int steps);
        [[nodiscard]] unsigned int fogMarchSteps() const;
        void setFogMarchRtRange(float metres);
        [[nodiscard]] float fogMarchRtRange() const;
        // The fog march at half resolution (off by default): a pass of its own
        // marches a quarter of the pixels, blends each with its reprojected
        // history (about ten frames' worth, the sky's too), and the shade takes
        // each pixel's value from the half-res taps whose leg is as long as its
        // own; a pixel with no such tap (the sky in a gap between leaves)
        // marches its own. Ray-traced shadows only; with shadow maps the march
        // stays per pixel. Its cost is FrameTimings::fogMarchMs.
        void setFogMarchHalfRes(bool on);
        [[nodiscard]] bool fogMarchHalfRes() const;
        // Count the deferred shade's ray queries by category into
        // FrameTimings::rays (off by default; off costs nothing). Each pixel
        // adds its counts atomically, so the counted frames run a little slower.
        void setCountRays(bool on);
        [[nodiscard]] bool countRays() const;

        // Debug/harness stats for the graduated per-frame dynamic-geometry
        // path (a plain mesh whose attributes are rewritten + needsUpdate()ed
        // every frame graduates to a frame-cb BLAS refit after a short dirty
        // streak). Counters are cumulative since renderer construction. The
        // determinism audit asserts they MOVED — a scene that was supposed to
        // exercise the refit path but didn't would otherwise certify nothing.
        struct DynamicGeomStats {
            uint32_t graduated = 0;     // records promoted to the per-frame path
            uint64_t refitsRecorded = 0;// BLAS ops recorded into frame command buffers
            uint64_t fullRebuilds = 0;  // of those, periodic MODE_BUILD rebalances
            // Device-wide waits the in-place refresh took: only an edit of a
            // record without normals (and its prevVertex settle) drains;
            // every other edit records into the frame command buffer.
            uint64_t drains = 0;
            // GrassMesh wind deforms (with their BLAS refits) recorded: one per
            // shown field per frame within its distance gate; a hidden field
            // takes none, and its first frame shown again one (a prime).
            uint64_t grassDeforms = 0;
            // Of those, primes: the deform whose pose is also the field's
            // previous one (no motion drawn), taken by a field placed anew
            // (added, re-attached, its geometry swapped) or shown again.
            uint64_t grassPrimes = 0;
        };
        [[nodiscard]] DynamicGeomStats dynamicGeomStats() const;

        // Top-level acceleration structure build bookkeeping. Counters only —
        // nothing here feeds a decision. The distinction that matters to a
        // determinism audit is fullRebuilds vs updates: a MODE_BUILD re-derives
        // the TLAS from scratch and is free to order instances differently,
        // while a MODE_UPDATE refits the existing topology in place.
        struct TlasStats {
            uint64_t fullRebuilds = 0;// MODE_BUILD (structural + promoted refits)
            uint64_t updates = 0;     // MODE_UPDATE refits
            uint32_t instances = 0;   // instance count of the most recent build/update
            // Of the full rebuilds, the ones made because instances had moved so
            // far from where the last one found them that the refitted tree cost
            // the rays more than a new one: a pool whose rows went to other
            // places, or many instances on the move for a while.
            uint64_t driftRebuilds = 0;
            // Structural scene rebuilds (the entry list re-derived, every
            // descriptor and draw record new) behind a device drain: what the
            // slot path does not take (see slotEdits). Hiding or re-showing a
            // mesh is not one.
            uint64_t structuralRebuilds = 0;
            // Temporal history wipes, per view: the denoiser and reflection
            // histories, the fog and cloud
            // accumulators start over (a new environment, or a jump in its
            // intensity, rotation or background colour in one frame; a resize,
            // resetTemporalHistory, the first scene build). A fade or a turning
            // sky is not one. An entry added or removed is not one either:
            // surviving entries keep their history.
            uint64_t historyResets = 0;
            // HDR environment textures filtered for the reflections. The
            // previous one is kept filtered, so going back to it does not
            // count, unless it was edited meanwhile.
            uint64_t environmentsFiltered = 0;
            // Content changes taken as slot edits instead: meshes added or
            // removed, an InstancedMesh count changed, a mesh shown for the
            // first time, a geometry, material or texture swapped on a mesh,
            // each written into stable entry slots (rows of the entry index
            // space) with no device drain and no rebuild of the rows that did
            // not change. A change the slot path does not take (a skinned,
            // displaced, morphed or tet mesh or a ParticleField added or
            // removed, a mesh changing class) is still a structural rebuild; a
            // GrassMesh added, removed or swapped is a slot edit.
            uint64_t slotEdits = 0;
            // Of those, the edits the edit-proportional path took: the nodes
            // and spans that changed found and placed without walking or
            // matching the rest of the scene (THREEPP_VULKAN_NO_DELTA=1: none).
            uint64_t slotDeltas = 0;
            // Of those, the ones that moved no span (every new span an exact fit
            // or at the end): no pass over the span list at all.
            uint64_t slotDeltasInPlace = 0;
            // Frames whose scene had nothing added, removed or swapped
            // (Object3D::structureVersion) settled with no walk of the scene
            // graph, only its meshes' state; and slot deltas whose diff walk
            // visited only the subtrees whose structure version moved.
            uint64_t flatChecks = 0;
            uint64_t versionedDeltas = 0;
            // BLASes a slot edit built (its new geometries) and compacted once
            // their build had completed, a frame or two later, without a host
            // wait; the rebuild compacts its own in place.
            uint64_t asyncCompactions = 0;
            // Slot edits that outgrew the slot pool (the entry-indexed GPU
            // buffers, laid out at the last rebuild for 1.5x its entries, or
            // for reserveEntrySlots) and grew it in place: those buffers made
            // anew, the old ones kept for the frames in flight, no device wait
            // and no rebuild of the entries.
            uint64_t slotPoolGrowths = 0;
            // The entries the slot pool holds now (see reserveEntrySlots).
            uint32_t slotCapacity = 0;
            // The rows of the scene's entry list now (one per mesh, one per
            // InstancedMesh instance, free slots included), overlay meshes and
            // particle sprites aside.
            uint32_t entries = 0;
            // Records of geometries and images of textures that died, retired
            // by a slot edit (the structural rebuild prunes its own): what a
            // streamed world frees as it drops content.
            uint64_t recordsPruned = 0;
            uint64_t texturesPruned = 0;
            // Bindless material texture slots holding an image now (of 2048),
            // and the textures that found none and drew with no map (the
            // renderer prints "material texture slots exhausted" for each).
            uint32_t textureSlotsInUse = 0;
            uint64_t textureSlotFallbacks = 0;
            // Images held now for the textures of world-space Sprites,
            // ParticleSprites and ParticleField billboards, and for screen-space
            // (HUD) Sprites. Each goes when its Texture is disposed of.
            uint32_t spriteTextures = 0;
            uint32_t screenSpriteAtlases = 0;
            // Emissive instances whose light records were transformed anew, over
            // all walks of the emitters (an instance whose matrix, material,
            // geometry and map are as at the last walk keeps them: a playing
            // video redoes its own screen), and, with
            // THREEPP_VULKAN_EMITTER_CHECK=1, walks whose records differed from
            // a walk that keeps nothing.
            uint64_t emitterInstancesBuilt = 0;
            uint64_t emitterCheckMismatches = 0;
            // Meshes that arrived hidden (Object3D::resident) and were admitted
            // over the frames after their slot edit instead of on it (the BLAS
            // build, the textures' encode and upload): their slot edit only
            // placed them. Landed later with no visible change.
            uint64_t admissionsDeferred = 0;
            uint64_t admissionsLanded = 0;// of those, landed (shown before: admitted at the show)
            // A geometry, material or texture swapped on a mesh that stays,
            // taken by a slot edit (the mesh placed again with what it holds
            // now) instead of a structural rebuild.
            uint64_t swapEdits = 0;
            // The entries (one per mesh, one per InstancedMesh instance) the
            // last frame treated as moving: moved, shown or hidden within the
            // last 30 frames. Their shadow, GI and reflection histories are
            // kept short and they are redrawn into cached shadow maps each
            // frame. An instance-matrix edit counts only the instances whose
            // matrix changed.
            uint32_t movingEntries = 0;
        };
        [[nodiscard]] TlasStats tlasStats() const;

        // Size the slot pool (the entry-indexed GPU buffers stable entry slots
        // write into) for at least `entries` mesh entries, one per mesh and
        // one per InstancedMesh instance. A streamed world that knows how much
        // it will hold at once calls it before it streams: its pool is then
        // laid out at that size by the first scene build, or grown to it by
        // the next slot edit, instead of growing as it fills. A growth costs
        // no device wait, but makes those buffers and the TLAS anew. Never
        // shrinks the pool. A slot costs GPU memory whether used or not:
        // about 1 KB per frame in flight (chiefly its 624 B material
        // descriptor) plus its TLAS instance. Clamped to the device's TLAS
        // instance limit.
        void reserveEntrySlots(uint32_t entries);

        // Whether a mesh's admission has landed: it has renderer entries (its
        // BLAS, its textures uploaded, its rows written), so showing it is a
        // flip of its visibility and nothing more. A mesh added hidden with
        // Object3D::resident is admitted over the frames after its slot edit;
        // until this says true, showing it pays that admission on the frame of
        // the show. False for a mesh the renderer holds no entries for (not
        // rendered yet, removed, or hidden before its first render without
        // resident). As of the last render(); matched by Object3D::id.
        [[nodiscard]] bool admitted(const Object3D& mesh) const;

        // HDR bloom, added in linear HDR before the tone-map curve. 0 disables.
        void setBloomIntensity(float intensity);
        [[nodiscard]] float bloomIntensity() const;

        // Bloom bright-pass cutoff in linear-HDR luma.
        void setBloomThreshold(float threshold);
        [[nodiscard]] float bloomThreshold() const;

        // Bloom input clamp in linear-HDR luma. <= 0 disables.
        void setBloomClamp(float clampMax);
        [[nodiscard]] float bloomClamp() const;

        // Post-TAA RCAS sharpen strength. 0 disables.
        void setSharpenStrength(float amount);
        [[nodiscard]] float sharpenStrength() const;

        // Camera motion blur (after the temporal resolve, whether DLSS, FSR or
        // the TAA does it; per-pixel motion vectors incl. skinning/
        // deformation). Not in secondary views (addView). The value is the shutter open fraction of
        // the frame interval — 0.5 is the filmic 180° shutter, 1.0 a full
        // frame of smear. Above 1 (up to 4) the exposure is longer than a frame,
        // to keep a film camera's at a high frame rate: its 1/48 s is 1.25 at
        // 60 frames a second. 0 (default) disables the passes entirely.
        void setMotionBlur(float shutterFraction);
        [[nodiscard]] float motionBlur() const;

        // ── Physical camera exposure ─────────────────────────────────────
        // Derive exposure from real camera parameters instead of
        // toneMappingExposure:
        //   EV100 = log2(aperture²/shutter · 100/iso) − evCompensation
        //   exposure = 1 / (1.2 · 2^EV100)
        // Defaults (f/16, 1/125 s, ISO 100) are the sunny-16 daylight
        // setting: a 100,000 lux sun-lit scene lands at mid-gray. Pair with
        // setPhysicalLightUnits so intensities are real photometric units.
        // While enabled the renderer PRE-EXPOSES the HDR scene target
        // (stores are scaled by the exposure) so fp16 never overflows at
        // daylight magnitudes; bloomThreshold then operates on exposed
        // values (~1.0 = a few stops above mid-gray). toneMappingExposure
        // is ignored; the deferred renderer's auto-exposure composes on top
        // as EV compensation around the physical exposure. OFF by default.
        void setPhysicalCamera(bool enabled);
        [[nodiscard]] bool physicalCamera() const;

        // Camera exposure triplet (effective while physicalCamera is on):
        // aperture = f-number N, shutter in seconds, iso = sensitivity.
        void setCameraExposure(float aperture, float shutterSeconds, float iso);
        struct CameraExposure {
            float aperture;
            float shutterSeconds;
            float iso;
        };
        [[nodiscard]] CameraExposure cameraExposure() const;

        // Exposure compensation in EV (+1 doubles screen brightness);
        // effective while physicalCamera is on. Default 0.
        void setExposureCompensation(float ev);
        [[nodiscard]] float exposureCompensation() const;

        // ── Camera intrinsics readout ────────────────────────────────────
        // The pinhole intrinsics the renderer is currently projecting with,
        // in PIXELS of the render extent — the same pixel grid readGBufferAOV
        // returns, which under setRenderScale is smaller than
        // framebufferSize(). Origin is top-left, matching both the AOV
        // readback and OpenCV, so these drop straight into a projectPoints /
        // undistort call.
        //
        // Pixel CENTRES sit on integer coordinates, as in OpenCV and as in the
        // AOV arrays: array[row][col] is the pixel centred on (u, v) = (col, row),
        // the top-left pixel covers [-0.5, 0.5] and the image spans
        // [-0.5, W - 0.5]. A centred camera therefore has cx = (W - 1) / 2 and
        // cy = (H - 1) / 2, not W / 2 and H / 2. Formats that count from the
        // image's top-left EDGE instead (COLMAP, nerfstudio / NeRF
        // transforms.json, 3D Gaussian splatting: pixel i centred on i + 0.5)
        // want cx + 0.5 and cy + 0.5. fx and fy do not depend on the origin.
        //
        // There is no setter: the sensor and lens live on the camera, where
        // threepp already models them — set a real camera the real way,
        //   cam.filmGauge = 6.3f;        // sensor WIDTH in mm (1/2.3")
        //   cam.setFocalLength(4.8f);    // lens in mm  → drives fov
        // and this reports back the fx/fy/cx/cy an OpenCV calibration of that
        // camera would produce. The depth-of-field CoC reads the same film
        // gauge, so exposure, framing and defocus finally share one sensor.
        //
        // Valid after the first render(); zero-sized before it.
        // (threepp::CameraIntrinsics, cameras/SensorModel.hpp: GLRenderer
        // reports the same struct through the same formula.)
        using CameraIntrinsics = threepp::CameraIntrinsics;
        [[nodiscard]] CameraIntrinsics cameraIntrinsics() const;

        // ── Lens distortion ──────────────────────────────────────────────
        // Bend the image the way a real lens does, using the coefficients the
        // real lens was calibrated with. Models and conventions are OpenCV's
        // exactly (see cameras/LensDistortion.hpp), so the output of
        // cv::calibrateCamera — or a ROS camera_info — drops straight in:
        //
        //   LensDistortion d;
        //   d.model = LensModel::BrownConrady;
        //   d.k1 = -0.28f; d.k2 = 0.09f; d.p1 = 0.0006f;
        //   renderer.setLensDistortion(d);
        //
        // Applied to BOTH the displayed image and the sensor readback
        // (readGBufferAOV / readSceneRGBPixels), because a distorted colour
        // frame paired with undistorted depth/segmentation labels is worse
        // than no distortion at all. Integer AOVs (Ids) and depth resample
        // NEAREST — interpolating an instance id invents objects, and
        // interpolating depth across a silhouette invents surfaces.
        //
        // BORDER: the warp is a gather over what was actually rendered, and
        // the frustum still comes from the camera, so a pixel whose ideal ray
        // falls outside the rendered frame clamps to the frame edge and
        // smears. BARREL distortion (k1 < 0) is the case that hits this: it
        // maps scene points inward, so filling the output corners needs
        // content from OUTSIDE the rendered field (measured: k1 = -0.1 on a
        // 384x256 frame wants pixel (398, 265) at the corner). Pincushion
        // (k1 > 0) gathers inward and is unaffected. setLensOverscan() below
        // renders the wider field that makes those corners real.
        //
        // FISHEYE (LensModel::Fisheye) is assembled from several renders
        // instead of warped out of one (src/threepp/renderers/vulkan/LensRig.hpp).
        // The primary keeps the camera's own pinhole frustum, which has the
        // fisheye's centre focal length, so the middle of the frame is as sharp
        // as a plain render of that camera; up to four side views, looking
        // along the camera's right, left, down and up axes, cover the rest,
        // each cropped to the directions it owns and sized so it never has
        // fewer samples than the output pixels that read it. The sensor pass
        // resamples them (Catmull-Rom) per output ray, so the field is not
        // bound to the pinhole's: past 90 degrees off axis works (to ~170).
        // Configure it like the real lens: the camera's focal length (fov) is
        // the fisheye's, and the k1..k4 are cv2.fisheye's. The side views are
        // internal addView views with their own temporal history: the frame
        // costs about (1 + their pixels / the output's) plain frames (139
        // degrees across 16:9: 1.7x extra pixels; 180 degrees: 2.5x). They
        // render at setRenderScale like the primary and are resolved like it:
        // while the primary runs DLSS (and Ray Reconstruction) each side view
        // runs its own DLSS features, otherwise its TAA resolve upsamples it;
        // both with the primary's sharpening and motion blur. (FSR stays the
        // primary's: under FSR the side views take the TAA.) Changing
        // the camera's intrinsics or the canvas size re-lays them out, and
        // re-creates a view only when it must grow or has shrunk by a third.
        // The AOV readback composes the same views pixel for pixel: Depth is
        // the planar depth along the camera's own axis (0 = far at or beyond
        // 90 degrees, where there is none), Motion is in the primary's NDC.
        // Not in the side views: overlay lines/wireframe, Gaussian splats.
        //
        // OFF by default (LensModel::None) — zero cost, output unchanged.
        void setLensDistortion(const LensDistortion& distortion);
        [[nodiscard]] LensDistortion lensDistortion() const;

        // Render the scene with the frustum widened by this factor so the warp
        // has real geometry to gather into the output corners, instead of the
        // clamped, smeared edge described above. 1 (default) = off.
        //
        // This is the fix for the barrel-distortion border: 1.15-1.3 covers
        // typical wide-lens coefficients. The cost is rendering a wider field
        // at the same resolution, so effective detail drops by roughly the
        // factor (a 1.25 overscan renders 1.25x the field into the same
        // pixels). Only meaningful with a lens set; ignored otherwise, and
        // ignored for a fisheye, whose wider field comes from the side views
        // described above at full resolution.
        //
        // The widened frustum applies to EVERYTHING this frame — culling,
        // motion vectors and the G-buffer AOVs included — so colour and labels
        // keep describing one camera. cameraIntrinsics() still reports the
        // OUTPUT camera (the one you configured), not the widened one.
        void setLensOverscan(float factor);
        [[nodiscard]] float lensOverscan() const;

        // ── Image-sensor noise ───────────────────────────────────────────
        // Photon and electronic noise, applied last (post-TAA/upscale — see
        // below). Modelling ISO as pure exposure gain, which is all the
        // physical camera did on its own, gets the brightness of a high-ISO
        // frame right and the character of it completely wrong; this closes
        // that gap for synthetic training data.
        //
        // Parameters are in ELECTRONS, the sensor's own units, so a datasheet
        // is enough to configure one: full-well capacity sets where shot
        // noise sits relative to saturation, read noise is the floor, dark
        // current is thermal, PRNU is the fixed pattern burned into the
        // silicon. ISO gain (from setCameraExposure) divides the electron
        // count, so higher ISO really does get noisier, by the physics rather
        // than by a slider.
        //
        // Deterministic: the same seed replays the same noise, so an episode
        // is reproducible. resetSensorNoise() restarts the sequence.
        //
        // Applied AFTER the temporal resolve by necessity — TAA and the
        // upscalers average successive frames, so noise injected earlier is
        // quietly filtered back out and the sim reports a noise model it is
        // not producing.
        //
        // OFF by default — zero cost, output unchanged.
        // Members (cameras/SensorModel.hpp, shared with GLRenderer):
        //   enabled = false, fullWellElectrons = 20000 (saturation capacity),
        //   readNoiseElectrons = 3 (RMS floor), darkCurrentElectronsPerSec = 5
        //   (× the exposure time), prnuPercent = 0.5 (fixed-pattern gain
        //   sigma, %), seed = 1.
        using SensorNoise = threepp::SensorNoise;
        void setSensorNoise(const SensorNoise& noise);
        [[nodiscard]] SensorNoise sensorNoise() const;
        // Restart the noise sequence (call on episode reset so two episodes
        // with the same seed produce the same frames).
        void resetSensorNoise();

        // ── Vignetting ───────────────────────────────────────────────────
        // The light a real camera collects falls off toward the frame edge,
        // for two separate reasons, and a detector trained only on evenly lit
        // synthetic frames has never seen either:
        //
        //   * NATURAL vignetting, the cos^4 law: a ray theta off the optical
        //     axis meets an aperture foreshortened by cos(theta), travels
        //     1/cos(theta) farther (cos^2 by the inverse square), and lands
        //     on the sensor at an angle (another cos). A 70 degree lens on a
        //     4:3 sensor loses two thirds of the light in its corners.
        //     `natural` weights it: 1 is the physical law, 0 turns it off.
        //   * MECHANICAL vignetting: the lens barrel and hood clip the
        //     oblique bundles. Nothing is lost inside `radius` (0..1 of the
        //     distance from the principal point to the farthest corner), and
        //     the loss grows smoothly to `mechanical` (0..1) at that corner.
        //
        //   V = mix(1, cos^4(theta), natural) * (1 - mechanical * smoothstep(radius, 1, rho))
        //
        // Applied in LINEAR light, before the sensor noise, as on a real
        // sensor: the dimmer corner collects fewer electrons, so it carries
        // relatively more shot noise. theta is the angle at which the pixel
        // sees the exit pupil, taken at the focal length:
        //   tan^2(theta) = ((x - cx) / fx)^2 + ((y - cy) / fy)^2
        // in cameraIntrinsics() terms. That image-side angle is what the
        // cos^4 law is about, so it is the same for every lens model, the
        // distorted and the fisheye included. The labels need no change:
        // vignetting moves no pixel.
        //
        // OFF by default — zero cost, output unchanged.
        // Members (cameras/SensorModel.hpp, shared with GLRenderer):
        //   enabled = false, natural = 1 (weight of the cos^4 law, 0..1),
        //   mechanical = 0 (fraction lost at the corner, 0..1), radius = 0.5
        //   (normalised radius where that loss begins, 0..1).
        using Vignetting = threepp::Vignetting;
        void setVignetting(const Vignetting& vignetting);
        [[nodiscard]] Vignetting vignetting() const;

        // ── Lateral chromatic aberration ─────────────────────────────────
        // A real lens focuses each wavelength at a slightly different
        // magnification, so off-axis edges grow red and blue fringes that
        // widen toward the frame edge (lateral, or transverse, CA). The red
        // and blue images are magnified about the principal point by
        // (1 + red) and (1 + blue) relative to green; typical lenses sit
        // around +-0.001..0.004. Composes with the lens distortion (each
        // channel is distorted from its own magnified position) and the
        // fisheye.
        //
        // GREEN IS UNTOUCHED, bit for bit. The AOV labels follow green, the
        // channel a Bayer sensor samples twice as densely and the one a
        // luminance edge sits on, so the readback needs no change.
        //
        // OFF by default — zero cost, output unchanged.
        // Members (cameras/SensorModel.hpp, shared with GLRenderer):
        //   enabled = false, red = 0, blue = 0 (magnification relative to
        //   green, minus 1).
        using ChromaticAberration = threepp::ChromaticAberration;
        void setChromaticAberration(const ChromaticAberration& aberration);
        [[nodiscard]] ChromaticAberration chromaticAberration() const;

        // ── Lens softness ────────────────────────────────────────────────
        // No lens draws a point as a point: it spreads into a small spot, so
        // a photograph holds less contrast at the scale of a pixel than a
        // rendered picture does. A Gaussian of standard deviation `sigma`
        // over the whole picture, near and far alike (depth of field is the
        // blur that goes with distance), in linear light and before the
        // sensor noise, whose grain stays as fine as the pixels.
        //
        // sigma is a fraction of the image height, so the picture looks the
        // same at any resolution: 0.0005 is a sharp lens, 0.001 (1.1 px of
        // 1080) a small action camera's, 0.002 an old or wet one. The sharpen
        // (setSharpenStrength) works against it: set that to 0. Goes on what
        // the camera sees, lines and sprites too; ImGui and user overlays
        // stay sharp. The AOV labels are not softened.
        //
        // OFF by default — zero cost, output unchanged.
        // Members (cameras/SensorModel.hpp, shared with GLRenderer):
        //   enabled = false, sigma = 0.001 (0..0.003).
        using LensSoftness = threepp::LensSoftness;
        void setLensSoftness(const LensSoftness& softness);
        [[nodiscard]] LensSoftness lensSoftness() const;

        // ── Rolling shutter ──────────────────────────────────────────────
        // A CMOS sensor reads its rows one after another, so each row sees
        // the scene at a slightly different time: a passing car leans, a
        // spinning propeller bends, a camera panning fast shears the world.
        // `readout` is the time to scan all rows as a fraction of the frame
        // interval (0 = a global shutter). Row y is read at
        //   tau(y) = (y / (H - 1) - 0.5) * readout   frame intervals,
        // so the middle row is the rendered instant.
        //
        // An APPROXIMATION from one rendered frame and its motion vectors:
        // each pixel gathers from where its surface was, tau(y) earlier or
        // later, along that surface's motion. Exact for a surface moving
        // uniformly over a frame; at an occlusion edge the background a row
        // should reveal was never rendered, so it is borrowed from nearby
        // background (a short tear), and motion is linear within the frame
        // (a propeller's bend is right to first order). The gather searches
        // about 32 render pixels for a moving surface, so a displacement
        // beyond that (|motion| * readout / 2 at the top and bottom rows)
        // leaves that edge where it was rendered. The sky carries no motion
        // vectors, so it does not shear under a camera pan.
        //
        // The labels follow: readGBufferAOV applies the same displacement to
        // every AOV (nearest sampling), so ids and depth stay on the pixels
        // they describe. Not applied to the fisheye (LensModel::Fisheye):
        // its side views have their own motion vectors, which the gather
        // does not consult; a warning says so once. The zero-copy frame
        // exports (enableFrameInterop) carry the AOVs as rendered, without
        // the displacement: matched labels come from the host readback.
        //
        // OFF by default — zero cost, output unchanged.
        struct RollingShutter {
            bool  enabled = false;
            float readout = 1.f;// row scan time, in frame intervals; 0 = global shutter
        };
        void setRollingShutter(const RollingShutter& shutter);
        [[nodiscard]] RollingShutter rollingShutter() const;

        // ── Physical light units ─────────────────────────────────────────
        // When enabled, analytic light intensities are photometric:
        //   DirectionalLight.intensity = lux (sunlight ≈ 100,000)
        //   PointLight.intensity = lumens (candela = Φ/4π at upload)
        //   SpotLight.intensity  = lumens (Φ/π — Frostbite's convention:
        //                          brightness invariant under cone edits)
        //   RectAreaLight.intensity / emissive = nits (used as-is)
        // Default off: intensities keep the legacy arbitrary units.
        void setPhysicalLightUnits(bool enabled);
        [[nodiscard]] bool physicalLightUnits() const;

        // ── White balance + colour grade (post composite) ────────────────
        // Scene-illuminant white balance: temperatureK on the Planckian
        // locus (1667–25000 K; 6500 = neutral/D65 = off), tint shifts
        // green (−) / magenta (+), ±1 ≈ ±0.05 in CIE y. Bradford-adapted
        // to D65 in linear space before the tone curve.
        void setWhiteBalance(float temperatureK, float tint = 0.0f);
        // {temperatureK, tint} as last set (default {6500, 0} = neutral).
        [[nodiscard]] std::pair<float, float> whiteBalance() const;

        // Lift/gamma/gain colour wheels + saturation + contrast, applied to
        // the tone-mapped sRGB-encoded result via a 33³ LUT baked on the
        // CPU at set time (about 0.2 ms) and uploaded with the next frame:
        // nothing waits, so a grade may change every frame. Setting the
        // same grade again costs nothing. Defaults are identity = off.
        struct ColorGrade {
            Vector3 lift{0.f, 0.f, 0.f};  // adds toward shadows
            Vector3 gamma{1.f, 1.f, 1.f}; // mid-tone power (per channel)
            Vector3 gain{1.f, 1.f, 1.f};  // scales toward highlights
            float saturation = 1.f;
            float contrast   = 1.f;// pivot 0.5 (display-referred)
        };
        void setColorGrade(const ColorGrade& grade);

        // ── Depth of field (thin lens, post) ─────────────────────────────
        // Half-res near/far scatter-as-gather bokeh on the HDR scene before
        // bloom/TAA (defocused highlights still bloom). The circle of
        // confusion is CAMERA-derived, not a strength slider: aperture is
        // setCameraExposure's f-number (the aperture drives bokeh size even
        // while physicalCamera is off — exposure and DoF are independent
        // consumers of the same triplet), focal length comes from the
        // camera's vertical FOV on the camera's OWN sensor
        // (PerspectiveCamera::getFilmHeight — set filmGauge for anything
        // other than 35 mm film; see cameraIntrinsics), and the focus plane
        // sits at setFocusDistance. Wider aperture (smaller f-number) or a
        // longer lens (narrower FOV) → shallower depth of field, as on a
        // real camera; a SMALLER sensor at the same framing → deeper depth
        // of field, also as on a real camera (which is why phone cameras
        // need to fake it). OFF by default (zero cost).
        void setDepthOfField(bool enabled);
        [[nodiscard]] bool depthOfField() const;

        // Focus plane distance in scene units/meters (default 10).
        void setFocusDistance(float meters);
        [[nodiscard]] float focusDistance() const;

        // ── Two-phase GPU occlusion culling ──────────────────────────────
        // Splits the raster G-buffer into: draw last frame's visible set →
        // build a farthest-depth pyramid from it → test every object's
        // world AABB on the GPU → draw only the newly visible. Hidden
        // objects stop paying vertex/fragment cost entirely, with no
        // popping: a wrongly-skipped object is caught by the test and drawn
        // in phase 2 of the SAME frame (camera cuts cost one slow frame,
        // never a wrong one). Deformers (skinned/displaced/soft-body) always
        // draw — their CPU-side bounds are stale. Works with setGbufferMsaa
        // (the depth pyramid reduces the raw MS attachment's samples). Wins
        // scale with how much geometry is actually hidden (interiors, city
        // blocks, walls); scenes with little occlusion pay two small compute
        // dispatches + a depth-pyramid build. OFF by default. Ignored while
        // split-screen scissor is active.
        void setOcclusionCulling(bool enabled);
        [[nodiscard]] bool occlusionCulling() const;

        // ── PhysX soft-body zero-copy interop (CUDA → Vulkan) ────────────────
        struct SoftBodyInteropHandle {
            void*  osHandle  = nullptr;
            size_t sizeBytes = 0;
        };
        SoftBodyInteropHandle enableSoftBodyInterop(const Mesh& mesh, std::function<void()> deviceCopy);
        void disableSoftBodyInterop(const Mesh& mesh);

        // ── GPU-particle zero-copy interop (CUDA → Vulkan), plan F6 ──────────
        // Export an Ownership::Interop ParticleField's positions allocation and
        // arm the per-frame device-to-device copy that fills it. Import the
        // returned handle once (CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32 /
        // _OPAQUE_FD, CUDA_EXTERNAL_MEMORY_DEDICATED — the export is a dedicated
        // allocation) and copy straight out of the sim: for PhysX PBD that is
        // PxParticleBuffer::getPositionInvMasses(), and ParticlePos is
        // byte-identical to PxVec4, so it is one cuMemcpyDtoD with no repack.
        //
        // `deviceCopy` runs once per frame inside render(), before recording,
        // and MUST be synchronous (cuMemcpyDtoDAsync + cuStreamSynchronize) —
        // that host ordering is what sequences the foreign write against the
        // frame that reads it, in the absence of a shared semaphore.
        //
        // CALL IT AFTER THE FIRST render(): the field's device state and this
        // renderer's field pass are both created on the frame the field is
        // first seen. Same polling pattern as enableSoftBodyInterop; a null
        // handle means "not yet, or not on this device".
        //
        // Returns {} when the device has no external-memory extension. The
        // field is then in ParticleField::hostFallback() and wants submit(),
        // and the renderer has said so on stderr.
        struct ParticleFieldInteropHandle {
            void*  osHandle  = nullptr;
            size_t sizeBytes = 0;
            // Config::attributes: the field's per-particle vec4 appearance
            // buffer, exported by the SAME call and with the same layout (rgb =
            // linear HDR radiance, a reserved). Null when the field was created
            // without attributes. It is handed out here rather than through a
            // second entry point so that a field can never end up in a state
            // where the positions imported and the colours did not — the two
            // allocations are created together and exported together.
            void*  attrHandle    = nullptr;
            size_t attrSizeBytes = 0;
        };
        ParticleFieldInteropHandle enableParticleFieldInterop(ParticleField& field,
                                                              std::function<void()> deviceCopy);

        // ── Mesh-vertex zero-copy interop (CUDA → Vulkan) ────────────────────
        // Export a plain Mesh's BLAS position + normal buffers and arm the
        // per-frame device-to-device copy that fills them, so an external GPU
        // producer (NVIDIA Warp, PhysX, torch) can write `position`/`normal` in
        // place with no host round trip. Import the returned handles once
        // (CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32 / _OPAQUE_FD,
        // CUDA_EXTERNAL_MEMORY_DEDICATED) and write straight into them; the
        // layout is tightly-packed float xyz, i.e. a 12-byte stride, NOT the
        // vec4-padded layout the soft-body tet path uses.
        //
        // What the renderer does with them: the exports are copy SOURCES that
        // no shader ever binds. Each frame the renderer runs `deviceCopy`, then
        // copies posBytes/nrmBytes into the mesh's own BLAS buffers and refits
        // the BLAS. It has to be a copy rather than a buffer substitution
        // because five of the seven consumers of a mesh's vertex buffer reach
        // it by device address, and an exported dedicated allocation cannot
        // carry one (it is allocated without VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT).
        //
        // `deviceCopy` runs once per frame inside render(), post-fence and
        // pre-record, and MUST be synchronous (e.g. wp.synchronize_device(), or
        // cuMemcpyDtoDAsync + cuStreamSynchronize) — that host ordering is what
        // sequences the foreign write against the frame that reads it, in the
        // absence of a shared semaphore.
        //
        // `validate` (default true) runs a small compute pass over the exported
        // positions before the copy, rewriting non-finite vertices into
        // zero-area degenerates. It replaces the CPU finiteness scan that
        // guards every other route into a BLAS build and cannot run here (the
        // host attribute array is stale under interop). Leave it on unless the
        // producer is trusted: a NaN reaching vkCmdBuildAccelerationStructures
        // is VK_ERROR_DEVICE_LOST on NVIDIA — a GPU reset, not an error return.
        //
        // CALL IT AFTER THE FIRST render(): the mesh's BlasRecord is created on
        // the frame the mesh is first seen. Same polling pattern as
        // enableSoftBodyInterop; a null handle means "not yet, or not on this
        // device", never an exception.
        //
        // FIXED-CAPACITY ALLOCATION, VARIABLE DRAW. A producer whose triangle
        // count varies allocates for its maximum once and publishes the live
        // count with `BufferGeometry::setDrawRange`: the raster path clamps to
        // the range, the BLAS is built over [0, start + count), and the interop
        // copies are trimmed to match. No zero-area degenerate tail is needed —
        // that was the contract before the mesh path honoured drawRange.
        // Changing the attribute *counts* after enabling still tears the
        // BLAS record down (and with it the allocation the foreign API imported),
        // so the renderer disables interop for that mesh with a warning instead.
        struct VertexInteropHandle {
            void*  posHandle = nullptr;
            size_t posBytes  = 0;
            void*  nrmHandle = nullptr;
            size_t nrmBytes  = 0;
        };
        // REGISTRATION-TIME call, not a per-frame one: arming (and disarming)
        // pays a device drain plus a full structural scene rebuild on the next
        // frame — toggling it per frame would stall the renderer hard. And
        // never call it from inside another mesh's deviceCopy callback: enable
        // may replace a blasCache record while the frame that invoked the
        // callback is iterating records, which is a use-after-free, not a
        // wrong picture.
        // stableCorrespondence: leave true when vertex i is the same surface
        // point every frame (a deforming fixed-topology mesh) — per-vertex
        // motion vectors then come from the previous frame's positions. Pass
        // FALSE for a producer that re-triangulates each frame (a marching-
        // cubes soup: one changed cell shifts every later vertex slot), where
        // that history is noise: the mesh then reprojects as world-static and
        // the temporal passes (TAA/upscaler, reflection denoiser) stop
        // flickering on the regions that changed.
        VertexInteropHandle enableVertexInterop(const Mesh& mesh,
                                                std::function<void()> deviceCopy,
                                                bool validate = true,
                                                bool stableCorrespondence = true);
        // Release the exports and return the mesh to the normal CPU-driven
        // attribute path. The caller must have stopped (or never started) the
        // foreign writes into the exported memory first.
        void disableVertexInterop(const Mesh& mesh);

        // The stableCorrespondence switch above, for the HOST attribute path:
        // a mesh whose position attribute is re-uploaded every frame by
        // update_attribute as a re-triangulated soup (marching cubes, where one
        // changed cell shifts every later vertex slot) has no per-vertex
        // history either, and without this its per-vertex motion vectors are
        // noise wherever the triangle count changed upstream -- the temporal
        // passes then reproject from the wrong places and the disturbed region
        // (and everything emitted after it) boils. stable = false makes the
        // mesh reproject as world-static, exactly like an interop soup.
        // Remembered per geometry, so it may be called before the first render
        // and survives the record being rebuilt; stable = true undoes it.
        void setStableCorrespondence(const Mesh& mesh, bool stable);

        // ── Frame zero-copy interop (Vulkan → CUDA), "frames out" ────────────
        // The reverse direction of enableVertexInterop: instead of a foreign
        // producer writing geometry the renderer reads, the renderer publishes
        // what it just DREW into external-memory buffers a foreign consumer
        // reads. A vision-observation RL policy, an on-GPU dataset writer or a
        // learned post-process gets the frame as a device pointer, with no
        // staging buffer, no host memcpy and no vkDeviceWaitIdle — the three
        // costs readGBufferAOVs pays per call.
        //
        // What it is, mechanically: one exported TRANSFER_DST buffer per
        // requested channel, and one vkCmdCopyImageToBuffer per channel
        // recorded into the frame's OWN command buffer, at the point in the
        // frame where the source image is final (the scene-capture point for
        // Color, after every G-buffer consumer for the AOVs). No shader binds
        // the exports; they are copy destinations and nothing else. A frame
        // with no armed view records nothing extra at all.
        //
        // Channels. Color is the scene image — post-TAA, pre-overlay, the same
        // picture readSceneRGBPixels captures — in the SWAPCHAIN's format for
        // the primary and in the view's own colorTarget (same format) for a
        // secondary. `bgra` says which byte order that format is, since the
        // surface may not offer B8G8R8A8_UNORM and the context falls back. The
        // rest are the raster G-buffer attachments, byte-for-byte the images
        // readGBufferAOV copies, with the element layouts documented there:
        //   Color      (4)  4x unorm8  : bgra when `bgra`, else rgba
        //   Depth      (4)  1x float32 : reversed-Z NDC depth (1=near, 0=far)
        //   Normal     (8)  4x float16 : n*0.5+0.5 in xyz, roughness in w
        //   Motion     (8)  4x float16 : NDC motion in xy, prevDepth in z
        //   Ids        (16) 4x uint32  : visible index+1, meshId, flags|class
        //   Albedo     (4)  4x unorm8  : linear base colour in rgb, metal in a
        //   SplatDepth (4)  1x float32 : splat view distance; needs setSplatDepthAov
        // Rows are TIGHTLY PACKED (bufferRowLength 0), row-major, top-left
        // origin — an export is exactly width*height*bytesPerPixel of image,
        // and `sizeBytes` is the ALLOCATION size, which the driver may round up
        // past that. No conversion, no tonemapping, no lens warp and no
        // rolling-shutter displacement: the AOV HOST readback warps its output
        // when a lens or a rolling shutter is set (readViewGBufferAOVs) and
        // this path deliberately does not, because the warp is a CPU
        // resample. Exports carry the pinhole G-buffer as rendered; a lensed
        // or rolling-shutter pipeline that needs matched labels stays on the
        // host path.
        enum class FrameChannel { Color, Depth, Normal, Motion, Ids, Albedo, SplatDepth };

        struct FrameInteropExport {
            FrameChannel channel{};
            void*    osHandle = nullptr;// renderer-owned NT handle / fresh fd,
            size_t   sizeBytes = 0;     // same rules as VertexInteropHandle
            uint32_t width = 0, height = 0, bytesPerPixel = 0;
            bool     bgra = false;// Color only: the swapchain is B8G8R8A8
        };

        // REGISTRATION-TIME call, after the first render(): the G-buffer and
        // the swapchain images are allocated by then and their extents are what
        // the exports are sized from. Returns one entry per exportable
        // requested channel — duplicates collapse, unreadable channels are
        // SKIPPED rather than failing the batch (SplatDepth without
        // setSplatDepthAov; Color on a surface without TRANSFER_SRC swapchain
        // usage), so match entries by their `channel` field. An EMPTY vector
        // means nothing could be exported at all: before the first render, on a
        // stale view handle, or on a device without the external-memory
        // extension — in which case one line says so on stderr and the fallback
        // is the readGBufferAOVs host path everyone already has.
        //
        // The buffers hold zeros until the next render() copies into them.
        //
        // Re-enabling a view that is already armed frees its buffers and makes
        // new ones: release the old imports first, then import the new handles.
        //
        // Import the handles once with CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32 /
        // _OPAQUE_FD and CUDA_EXTERNAL_MEMORY_DEDICATED (the exports are
        // dedicated allocations) — python/threepp/cuda_interop.py does exactly
        // that, and threepp.torch_frames wraps it as torch tensors.
        std::vector<FrameInteropExport> enableFrameInterop(uint32_t viewHandle,
                                                           const std::vector<FrameChannel>& channels);
        // Release this view's exports. Windows NT handles are closed here, so
        // the consumer must have released its imports FIRST — freeing the
        // Vulkan allocation under a live CUDA mapping reports as nothing at all.
        // Unknown or unarmed handles are a no-op. Inside canvas.animate() it
        // finishes the open frame first: that frame copies into these buffers.
        void disableFrameInterop(uint32_t viewHandle);

        // Is this view's frame interop still armed? The one way a consumer
        // learns about an invalidation (below) without reading stderr: a false
        // here means the exports it imported are dead and the tensors built on
        // them describe memory the renderer no longer writes.
        [[nodiscard]] bool frameInteropActive(uint32_t viewHandle) const;

        // Block until the most recently submitted frame — and therefore the
        // copies recorded at its tail — has completed on the GPU. This waits
        // ONE frame fence, not vkDeviceWaitIdle: submissions on a single
        // VkQueue signal fences in submission order, so retiring the last frame
        // retires every earlier one too. The frame loop waits the same fence
        // again later, and a fence wait is idempotent, so this costs nothing
        // beyond the wait itself. Returns false before the first frame. Inside
        // canvas.animate() the frame render() recorded is not submitted yet, so
        // with anything armed this finishes it first (a read, as above).
        bool syncFrameInterop();

        // ── Sync contract (the mirror of enableVertexInterop's) ──────────────
        // Host ordering is the ONLY cross-API synchronization here, direction
        // reversed: render() → syncFrameInterop() → read the tensors → next
        // render(). There is no shared timeline semaphore (deliberately out of
        // scope; see plans/frame-interop-torch.md).
        //
        // SINGLE-BUFFERED. The exports are one allocation per channel, not a
        // ring: the tensors are live views of the renderer's own memory and the
        // next render() overwrites them in place. A consumer that needs to keep
        // a frame — a replay buffer, an async training batch — clones it
        // (tensor.clone()) while the fence is still held. Reading during a
        // render() that is in flight is torn data, intermittently, by
        // construction, exactly as skipping wp.synchronize_device() is on the
        // inbound path.
        //
        // ── Invalidation ─────────────────────────────────────────────────────
        // Anything that REALLOCATES the source images — a window resize,
        // setRenderScale, setGbufferMsaa, toggling setSplatDepthAov, removing
        // the view — destroys the images the exports copy from. The rule is the
        // one vertex interop uses for an attribute-count change: the renderer
        // DISABLES frame interop for that view, with one line on stderr, rather
        // than reallocating under a live foreign import. The consumer notices
        // (its next enableFrameInterop returns fresh handles) and re-imports.
        // No silent reallocation under an import, ever. Fixed-size secondary
        // views and fixed-size headless windows are the supported steady state,
        // and are what the ML use cases actually run.

        // Hybrid-mode raster overlay: post-TAA wireframe / Line / layer-tagged
        // meshes drawn over the shaded image, depth-tested against the raster
        // G-buffer. -1 (default) disables layer selection.
        void setOverlayLayer(int channel);
        [[nodiscard]] int overlayLayer() const;

        // ── Sensor-only surfaces ─────────────────────────────────────────
        // Geometry the SENSORS may perceive and the camera may not. A surface
        // baked out of a Gaussian-splat scan (threepp::splats::bakeSurface) is
        // the case this exists for: the splat rasterizer already draws that
        // scan in the picture, so the mesh must return lidar ranges and depth
        // WITHOUT appearing next to the cloud it approximates.
        //
        // A mesh opts in by enabling kSensorOnlyLayer (splats::makeSensorMesh
        // does it for a baked surface); Layers::enableAll() asks for every
        // camera and not for this. From then on, unconditionally: the
        // primary view never rasterizes it, no radiance trace — reflection,
        // refraction, shadow, GI, emissive NEE — has it in its cull mask, and
        // it does not move the GI probe grid. What setSensorOnlySurfaces(true)
        // then adds is PERCEPTION: scanLidar's beams hit it, and the secondary
        // views that ASK for it (setViewSensorSurfaces) rasterize it. OFF, the
        // default, its TLAS instance carries mask 0 and nothing at all sees
        // it — a scene that never opts in senses and renders exactly as it did
        // before the feature existed.
        //
        // This bool is the scene master. On the RASTER side it is necessary
        // and not sufficient: see setViewSensorSurfaces. On the LIDAR side it
        // is the whole decision, because a beam list is already a per-consumer
        // choice — whoever calls scanLidar asked for those beams.
        static constexpr unsigned kSensorOnlyLayer = 31u;
        void setSensorOnlySurfaces(bool enabled);
        [[nodiscard]] bool sensorOnlySurfaces() const;

        // ── Overlays exempt from splat occlusion ─────────────────────────
        // An overlay (wireframe mesh, Line/LineSegments, Points) that ENABLES
        // this layer draws BEFORE the splat depth stamp: it is depth-tested
        // against scene geometry only, and a Gaussian-splat cloud never
        // occludes it. For an overlay that IS a picture of a splat surface —
        // the editor's baked-surface preview hugs the cloud's front within a
        // voxel by construction — this is the only stable choice: the stamp
        // is re-expressed from the jittered splat raster's depth AOV, so at a
        // grazing view from a distance both its coverage gate and its depth
        // wobble per frame by more than the gap between the preview and the
        // cloud, and any depth test between the two flickers (measured, see
        // doc/vulkan_splats.md). ENABLE the bit (Layers::enable), do not
        // set it exclusively — the object still needs its camera layer.
        // Ordinary overlays should not use this: a grid behind a cloud is
        // behind it, and this layer would put it on top.
        static constexpr unsigned kSplatUnoccludedOverlayLayer = 30u;

        // Per-view raster permission for sensor-only surfaces. OFF by default,
        // for every view, because "secondary" does not mean "sensor": an RGB
        // camera preview (CameraSensor) and an editor viewport pane are
        // addView views too, and a bake shell standing untextured in front of
        // the splats it approximates is a defect in both. A DEPTH consumer —
        // one reading GBufferAOV::Depth off this view — is the caller that
        // should turn it on.
        //
        // A view rasterizes the surface only if this is set AND the scene
        // called setSensorOnlySurfaces(true). Raster state only: it takes
        // effect on the next render and invalidates nothing. False for an
        // unknown handle, and for handle 0 — the primary never draws sensor
        // surfaces at all.
        //
        // A view that serves BOTH RGB and depth for one sensor cannot have it
        // both ways; leave it off (the picture stays correct) and read depth
        // from a lidar scan or a second view.
        bool setViewSensorSurfaces(uint32_t handle, bool enabled);
        [[nodiscard]] bool viewSensorSurfaces(uint32_t handle) const;

        // Per-view temporal anti-aliasing switch. ON by default for every
        // view. OFF: the view rasterizes unjittered and its resolve writes the
        // current frame alone, so the output is the shade's
        // plain centre read: no history, no sub-pixel lag. Meant for sensor
        // views scored against sub-pixel ground truth (under TAA, at full
        // render scale, a moving edge lies up to about 0.2 px off the model
        // and strays by as much from frame to frame). It costs the
        // anti-aliasing: silhouettes alias and thin detail shimmers. Handle 0
        // is the primary; there the switch is honoured only while no
        // upscaler (DLSS, FSR) is active, because both reconstruct from the
        // jitter. Takes effect on the next frame; false for an unknown handle.
        bool setViewTaa(uint32_t handle, bool enabled);
        [[nodiscard]] bool viewTaa(uint32_t handle) const;

        // Per-view permission to rasterize SplatClouds. OFF by default, for
        // every view: the splat pass was primary-only until this existed, and
        // the reason was cost, not correctness. The radix sort scales with
        // SPLAT COUNT rather than view size, so an opted-in view is a second
        // full sort — trivial on a 60k-splat object scan (~0.3 ms), ~8-13 ms on
        // a 5M-splat town whatever the sensor's resolution. Which views can
        // afford that is the caller's call, which is why this is per view.
        //
        // On, the view composites the clouds with the SAME deterministic
        // compute rasterizer the primary uses, at the same point in its frame
        // (linear HDR, before its bloom/tonemap/TAA tail) — an RGB CameraSensor
        // pointed at a scan sees the scan. It draws the ranges the app set
        // (SplatCloud::setSubmitRanges), and the finest level, whole, of a
        // cloud that has a table of levels: there the ranges are what
        // splats::selectLod chose for the primary camera, and the chunks
        // outside that camera's picture are not among them.
        //
        // The splat depth AOV stays primary-only (a secondary view's AOV image
        // is 1x1), and so does the debug checksum. False for an unknown handle,
        // and for handle 0 — the primary always draws splats. At most
        // three views may hold the flag at once; a fourth is refused on stderr
        // and renders without splats. Takes effect at the next frame boundary.
        bool setViewSplats(uint32_t handle, bool enabled);
        [[nodiscard]] bool viewSplats(uint32_t handle) const;

        // Day-1 / debug visualization: blit one G-buffer channel to the swapchain.
        //   0 = off, 1 = normal, 2 = motion, 3 = instance id, 4 = albedo
        void setHybridDebugView(int view);
        [[nodiscard]] int hybridDebugView() const;

        // One lighting term in place of the lit frame, for teaching and
        // debugging what each stage contributes. The denoiser's recombine
        // writes it into the linear-HDR image, so tone mapping, TAA and the
        // rest of the post chain still run; the sky and background are left
        // as they are. Needs setDenoise(true) (the default); with the
        // denoiser off every view shows the lit frame. Primary view only.
        enum class LightingView {
            Final = 0,        // the lit frame (default)
            DirectUnshadowed, // analytic direct light with no shadows: exact, no rays
            DirectTemporal,   // direct light × the shadow ratio accumulated over frames, before spatial filtering
            Direct,           // direct light × the denoised shadow ratio
            IndirectTemporal, // diffuse bounce light accumulated over frames, before spatial filtering
            Indirect,         // diffuse bounce light, denoised
            Reflections,      // traced specular reflections after the roughness-guided blur
            FinalTemporal     // the lit frame with its shadow, bounce and reflection terms as the
                              // temporal accumulation left them, before spatial filtering
        };
        // The *Temporal views skip the spatial filters and their history
        // feedback while they are shown, so the accumulation runs on its own;
        // after resetTemporalHistory() the next frame shows the estimate of
        // that single frame.
        void setLightingView(LightingView view);
        [[nodiscard]] LightingView lightingView() const;

        // The probe-GI grid (ProbeGI): probe (i, j, k) sits at
        // origin + (i, j, k) · spacing, and its SH-L1 coefficients are at index
        // i + dims[0] · (j + dims[1] · k) of readProbeShDebug's store. False
        // before the grid has been fitted to a scene. With setProbeCascades,
        // a scene too large for one grid gets camera-centred cascades
        // instead; this reports the finest one, whose window follows the
        // camera and whose slots are toroidally addressed (ProbeGI.hpp), so
        // the index above is then the window coordinate modulo dims.
        bool probeGrid(float origin[3], float spacing[3], int dims[3]) const;

        // ── Path-traced LIDAR scanner ─────────────────────────────────────
        // Synchronously trace beams against the same TLAS, evaluate a back-scatter
        // LIDAR equation at the first hit, and return per-beam tuples. Submits its
        // own command buffer + fence and blocks until results come back.
        //
        // `cleanResults`, with LidarParams::pairedCleanTrace set, additionally
        // receives the SAME beams traced with the ParticleField density medium
        // switched off — the ground-truth degradation reference. Same layout,
        // same length; pair row i with row i and call lidarDegradation().
        // Without the flag it is left empty and the trace is unchanged.
        void scanLidar(const std::vector<LidarBeam>& beams,
                       std::vector<LidarReturn>& results,
                       const LidarParams& params = {},
                       std::vector<LidarReturn>* cleanResults = nullptr);

        // The same scan, PIPELINED — fire on one frame, take delivery on a
        // later one. Use this from a frame loop; scanLidar() above is for a
        // caller with no frame to keep (a test, an offline capture).
        //
        // Blocking on a readback does not cost the trace, it costs every frame
        // already queued on the GPU: the fence sits behind them. Measured on an
        // RTX 4070 at two frames in flight, a 1.2 ms VLP-16 trace cost a 28 ms
        // stall — a hitch a 10 Hz sensor delivers ten times a second. So:
        //
        //   const int scan = scanLidarBegin(beams, params);// frame N: submits
        //   ...render frame N, present...
        //   if (scanLidarReady(scan))            // frame N+1: poll, no wait
        //       scanLidarCollect(scan, results); // a memcpy by now
        //
        // Results are therefore one frame old, which is the pose the beams
        // were actually fired from — a sensor's own latency, not an error.
        //
        // The handle keeps several sensors independent: a rig with a LIDAR and
        // a depth camera both due on the same frame each get their own slot, so
        // which frame a sensor scans on never depends on what else is in the
        // scene. 16 scans may be outstanding at once; beyond that Begin
        // returns kNoLidarScan and the caller retries next frame. On a
        // non-Vulkan renderer there is no equivalent, which is why LidarSensor
        // keeps the synchronous path for raster backends.
        static constexpr int kNoLidarScan = -1;
        [[nodiscard]] int scanLidarBegin(const std::vector<LidarBeam>& beams,
                                         const LidarParams& params = {});
        // Whether that dispatch has finished. A fence poll, never a wait;
        // false for a handle that is not outstanding.
        [[nodiscard]] bool scanLidarReady(int handle) const;
        // Whether there is still a scan to collect for the handle, ready or
        // not. A finished scan nobody collected gives its place to a new one
        // when all are taken; whoever still waits for it learns that here.
        [[nodiscard]] bool scanLidarOutstanding(int handle) const;
        // Take delivery, waiting if it somehow has not finished. False when the
        // handle is not outstanding, in which case `results` is left empty.
        // `cleanResults` takes the paired clean leg, as in scanLidar above.
        bool scanLidarCollect(int handle, std::vector<LidarReturn>& results,
                              std::vector<LidarReturn>* cleanResults = nullptr);

        // ── Path trace of the current view ──────────────────────────────────
        // A progressive path trace over the scene the frame renders — the
        // same TLAS, materials, textures, lights, environment, emitters and
        // fog the deferred shade reads, from the primary camera — accumulated
        // across render() calls and read back as a picture. A feature of this
        // renderer, not a renderer: the frame on screen is untouched, and the
        // trace costs one compute dispatch per render() while a session is
        // active. Needs rayTracingSupported().
        //
        // The one-liner, for a reference still of what the window shows:
        //
        //   renderer.pathTraceToFile(scene, camera, "shot.png", 2048);
        //
        // which traces 2048 samples per pixel and writes the picture through
        // the renderer's own display transform (the frame's exposure and
        // toneMapping). The session form, for a loop of your own:
        //
        //   renderer.pathTraceBegin({.samplesPerFrame = 16, .maxBounces = 6});
        //   while (renderer.pathTraceSamples() < 1024) renderer.render(scene, camera);
        //   renderer.pathTraceReadRGB(rgb, w, h);// tone-mapped 8-bit, or
        //   renderer.pathTraceRead(hdr, w, h);   // averaged linear floats
        //   renderer.pathTraceStop();
        //
        // The picture is the window's extent, whatever the render scale,
        // unless PathTraceParams gives it a width and height of its own,
        // which may be larger than the window or the screen can be (a 4K
        // still from a 1080p window). A picture of another shape keeps the
        // camera's vertical field. One render() traces a band of rows with no
        // more pixels than the render extent, so a pass over a picture of four
        // times those pixels takes four render() calls (three for the window's
        // at the default render scale) and pathTraceSamples() counts whole
        // passes (pathTraceProgress() counts the rows of the pass in progress
        // too).
        //
        // Sky light through openings: the trace learns from its own bounce
        // rays that reach the sky where each part of the scene sees it, and
        // from a session's second pass on it also aims a light ray that way,
        // weighted against the bounce rays, so the picture converges to the
        // same result. A room lit by the sky through a door or a window
        // converges several times sooner (about three times at equal time
        // on a boathouse lit through its door). The guide holds about 75 MB
        // of GPU memory from the renderer's first session on.
        //
        // It is an offline tool: spend samples. Measured on an RTX 4060 laptop
        // at 640x400 with 6 bounces, 528 samples per pixel took 0.5 s. One
        // dispatch traces samplesPerFrame paths per pixel and must stay well
        // under the OS's GPU timeout (about 2 s on Windows), so raise the
        // per-frame count with the extent in mind: 32 at 1080p is ~0.3 s.
        //
        // The picture converges only over a still scene: pin the sim time and
        // keep the camera and the lights where they are. A
        // change of the window's extent restarts the accumulation (with no
        // extent of the session's own). The samples average over whatever
        // the scene does between render() calls, so motion blur is the
        // scene stepped through the shutter interval while it accumulates
        // (camera, objects and deformation alike); setMotionBlur, the
        // frame's post filter, is not read.
        //
        // What the trace models: the surface the raster G-buffer shades
        // (albedo, roughness, metalness and emissive maps, normal maps,
        // per-vertex colours, the detail layer and the terrain bands) under
        // Lambert + GGX, with sheen, clearcoat and foliage translucency as a
        // transmission lobe; dielectric transmission with ior, thin-walled
        // and Beer-Lambert attenuation; the analytic lights (the sun as a
        // cone of setSunAngularRadius) and emissive meshes as area lights (a
        // RectAreaLight is one, through its emissive quad); AmbientLight and
        // HemisphereLight as light from every direction a bounce escapes in
        // (the hemisphere's sky above its axis, its ground below);
        // the camera's lens as the frame forms its image (setLensDistortion
        // traced through, so a barrel lens's corners are real without
        // overscan; setDepthOfField as a thin lens of setCameraExposure's
        // f-number focused at setFocusDistance); the background (its
        // blurriness and intensity, and the procedural star field) on a
        // camera miss and the environment on any other;
        // the air medium (scene.fog and setHeightFog) on every leg as the
        // frame fogs its camera leg, with the sun's in-scatter traced to the
        // shadows of the scene, and the point and spot lights' beams in it
        // and in setDeferredVolumetrics's clear-air density, shadowed where the
        // frame's beam march is not; the ParticleField density volumes; the
        // underwater murk below the water surface (a submerged surface lit
        // by the refracted sun, the column lit by lamps over it); an ocean
        // surface as a water interface with its fine-cascade chop, its wake
        // (calm lane, boil, ripples, foam and aeration) and the lamps' glints;
        // and the cloud layer, which also shadows the sun. Alpha-blended
        // surfaces are hit with the probability of their alpha; shadow rays
        // follow the frame's occlusion mask (no blended, transmissive or
        // camera-attached caster). pathTraceReadRGB goes through the frame's
        // exposure (auto exposure's or the physical camera's when on), white
        // balance and colour grade, not its bloom, sensor noise or motion
        // blur. Not modelled:
        // iridescence, the ocean's whitecap foam, billboard particles (rain).
        struct PathTraceParams {
            uint32_t samplesPerFrame = 8;  // camera paths per pixel per render()
            uint32_t maxBounces      = 6;  // scattering events after the primary hit (<= 64)
            float    fireflyClamp    = 0.f;// per-sample luminance cap, 0 = off (biased, quieter)
            uint32_t width           = 0;  // the picture's extent; 0 = the window's extent
            uint32_t height          = 0;  // (at most 65535 rows)
            // A dome port about the lens (radius in m; 0 = none): a glass
            // hemisphere centred on it, as an underwater camera housing has,
            // bends no ray from its centre, so each camera ray starts where it
            // leaves the dome, in whatever medium is there. With the camera at
            // the waterline the lower part of the picture starts in the sea
            // and the upper in the air: the over-under picture. The frame does
            // not draw it.
            float    domePort        = 0.f;
        };
        // The forms without PathTraceParams are overloads, not `= {}`
        // defaults: GCC forms a nested class's default member initializers
        // only once the outermost class is complete, so inside VulkanRenderer
        // `{}` cannot yet make a PathTraceParams (see FireEffect::create).
        //
        // Start (or restart) a session. Throws std::runtime_error without
        // ray query support. A renderer's first session compiles the trace's
        // pipeline: about 10 s where the driver has not cached it (RTX 5080),
        // a fraction of a second afterwards.
        void pathTraceBegin();
        void pathTraceBegin(const PathTraceParams& params);
        void pathTraceStop();
        [[nodiscard]] bool pathTraceActive() const;
        // Samples per pixel accumulated over the whole picture so far.
        [[nodiscard]] uint32_t pathTraceSamples() const;
        // The same with the band pass in progress counted by its share of
        // the rows: rises with every render() that traces.
        [[nodiscard]] double pathTraceProgress() const;
        // The averaged picture so far: linear RGB, three floats per pixel,
        // top row first, at the session's extent. Drains the device. False
        // before the first pass is in.
        bool pathTraceRead(std::vector<float>& rgb, int& w, int& h);
        // The same picture through the display transform the frame goes
        // through (white balance, the frame's exposure, toneMapping, sRGB,
        // the colour grade; not the bloom): three bytes per pixel, top row
        // first. Resolved on the GPU; drains the device.
        bool pathTraceReadRGB(std::vector<unsigned char>& rgb, int& w, int& h);
        // Blocking form: begin, render() until `samples` per pixel are in,
        // read, stop. False when no frame added samples (a debug view, or no
        // ray query) or the read failed.
        bool pathTrace(Object3D& scene, Camera& camera, uint32_t samples,
                       std::vector<float>& rgb, int& w, int& h);
        bool pathTrace(Object3D& scene, Camera& camera, uint32_t samples,
                       std::vector<float>& rgb, int& w, int& h,
                       const PathTraceParams& params);
        // The blocking form to a file: trace `samples` per pixel and write
        // the tone-mapped picture as .png / .jpg / .bmp (by extension).
        // Throws on a write failure; false when no frame added samples.
        bool pathTraceToFile(Object3D& scene, Camera& camera, const std::filesystem::path& file,
                             uint32_t samples = 1024);
        bool pathTraceToFile(Object3D& scene, Camera& camera, const std::filesystem::path& file,
                             uint32_t samples, const PathTraceParams& params);

        // Per-frame timings (milliseconds). See FrameTimings.
        struct FrameTimings {
            float pathTraceMs    = 0.f;// deferred shade compute
            float denoiseMs      = 0.f;// deferred SVGF denoise passes
            float taaMs          = 0.f;// TAA resolve compute
            float rasterGbufMs   = 0.f;// raster G-buffer prepass
            float gbufResolveMs  = 0.f;// MSAA dominant-sample resolve (0 unless setGbufferMsaa > 1)
            float shadeBMs       = 0.f;// MSAA dispatch B: per-sample edge shading (0 unless setGbufferMsaa > 1)
            float overlayMs      = 0.f;// hybrid overlay depth + draw
            float dofMs          = 0.f;// thin-lens depth of field (0 unless setDepthOfField)
            float froxelMs       = 0.f;// froxel volumetrics: inject + integrate (0 unless a medium is active)
            float splatMs        = 0.f;// Gaussian-splat tile rasterizer (0 unless the scene has a SplatCloud)
            // The three stages inside splatMs, for the FIRST splat cloud of the
            // frame only (see TimingPass). They partition the pass: per-splat
            // work, the sort, and the tile composite — which is the split that
            // decides whether an optimisation belongs in front of the sort or
            // behind it.
            float splatProjectMs = 0.f;// project + cull + prefix sum + expand
            float splatSortMs    = 0.f;// the radix passes and their scans
            float splatRasterMs  = 0.f;// tile ranges + composite
            // GPU per-instance world-matrix expansion (0 unless
            // setGpuInstanceExpansion and the scene has instanced geometry).
            float instanceExpandMs = 0.f;
            // ParticleField density scatter — the clear + per-particle splat
            // into the world-space density volume (0 unless a ParticleField in
            // the scene has DensityRepr enabled with live particles). Recorded
            // once per frame however many cameras look at the dust.
            float particleDensityMs = 0.f;
            // ParticleField device emitter — the closed-form position +
            // prevPosition write for every Ownership::Renderer field (0 unless
            // the scene has one with live particles). Like the scatter above it
            // is recorded once per frame however many cameras look at the field,
            // and it is the ENTIRE per-frame cost of such a field: there is no
            // CPU counterpart to pair it with.
            float particleEmitMs = 0.f;
            // Ocean / DisplacedMesh per-frame update, split into its four
            // stages (0 unless the scene has a DisplacedMesh; first displaced
            // mesh of the frame only): the cascade spectrum + IFFT chains, the
            // water_displace vertex/normal dispatch, the world-foam
            // accumulator, and the in-place BLAS refit/rebuild.
            float oceanFftMs      = 0.f;
            float oceanDisplaceMs = 0.f;
            float oceanFoamMs     = 0.f;
            float oceanBlasMs     = 0.f;
            // The ocean's shore (first displaced mesh only): its maps where a
            // window moved or the scene changed, and the foam it lays this step.
            float oceanShoreMs    = 0.f;
            float oceanWashMs     = 0.f;// the water along the shores near the camera, ahead of the ocean's displacement
            // The ocean's wake field (first displaced mesh only): its step
            // (each producer's tiles, then advect, correct, settle over every
            // live layer: a producer's listed tiles, a shore window whole),
            // and apart from it the ripples' spectral step and mips.
            float oceanWakeMs     = 0.f;
            float oceanRipplesMs  = 0.f;
            // Thrown water (ParticleField::Spray): every spray's step, light and depth order; its sprites' fill is in
            // billboardLayerMs.
            float sprayMs         = 0.f;
            // Per-frame TLAS refit recorded on the frame command buffer
            // (0 on frames with no refit).
            float tlasRefitMs     = 0.f;
            // Per-frame dynamic-geometry refit on the frame command buffer:
            // staging (or interop-export) → vertex/normal copies, the
            // vertex→prevVertex motion snapshot, and the batched BLAS refit, for
            // every graduated CPU deformer and every enableVertexInterop mesh.
            // 0 on frames where none of them changed. Skinned / tet / displaced /
            // grass deformers are NOT in here — they record their own dispatches
            // and BLAS work elsewhere, and only the ocean's is bracketed.
            float dynGeomRefitMs  = 0.f;
            // Half-res RT ambient occlusion + bent normals (rtao.comp).
            // 0 unless setDeferredAO is on (the pass is only dispatched then).
            float rtaoMs          = 0.f;
            // The half-res sun fog march (setFogMarchHalfRes); 0 while it is off.
            float fogMarchMs      = 0.f;
            // The diffuse GI gather at half resolution, a pass of its own wherever
            // the SVGF denoiser runs. 0 under DLSS Ray Reconstruction, where the
            // shade gathers at every pixel.
            float giGatherMs      = 0.f;
            // The fast mode's rays at half resolution, for the lights no shadow map
            // answers and the bounce light (setFastMode); 0 out of it.
            float fastLightMs     = 0.f;
            // The net of light the sun throws through a River on what lies in it,
            // in a scene with setUnderwaterMurk; 0 without either.
            float riverNetMs      = 0.f;
            // The primary's ParticleField billboards drawn into the billboard
            // HDR layer: the sprites' fill (plus the layer's depth copy and
            // splat stamp when they run). 0 without field billboards. Their
            // composite is inside the post composite (DLSS/FSR) or overlayMs.
            float billboardLayerMs = 0.f;
            // World-space probe-GI update (probe_update.comp) plus its
            // prev-store snapshot copy. 0 unless probe GI is enabled. Recorded
            // once per frame for all views — the dispatch is primary-only — so
            // this is the frame's whole probe cost, not a per-view share.
            float probeGiMs       = 0.f;
            // The shadow-map pass (setShadowMode ShadowMaps): the sun's cascades
            // and the lamps' maps, rasterised. 0 in the other modes. The
            // primary view's; a secondary view's pass is in gpuTotalMs.
            float shadowMapsMs    = 0.f;
            // Virtualized geometry: the cluster cull, the triangle expansion and the draw commands (the pass
            // ahead of the G-buffer; the cluster draws themselves are in rasterGbufMs). 0 without virtualized meshes.
            float clusterCullMs   = 0.f;
            // GPU execution SPAN of the whole submitted command buffer — not a sum
            // of the fields above, and not busy time. It covers the passes that
            // have no timestamp bracket at all (skinned/tet/grass deformers,
            // bloom/post, RCAS, cluster build, cloud march, auto-exposure,
            // particle light, ImGui/present transition) and every secondary view, whose
            // bracket timestamps are suppressed; `passes` below has a row for
            // each of them. Read against cpuFrameMs to tell "the CPU
            // is the wall" from "the CPU is waiting".
            float gpuTotalMs     = 0.f;
            // The bracketed passes, summed over a DISJOINT set (the three splat
            // sub-stages are excluded — they partition splatMs; the sensor-image
            // pass is included even though it has no field of its own).
            // gpuTotalMs - gpuPassSumMs is GPU work invisible to the brackets.
            float gpuPassSumMs   = 0.f;
            float cpuEnsureSceneMs = 0.f;// ensureSceneBuilt
            float cpuRecordMs      = 0.f;// recording the frame command buffer, begin to end
            float cpuFrameMs       = 0.f;// total render() wall time
            // setCountRays: the deferred shade's ray queries in the last
            // completed frame, by category: sun (the surface's direct light),
            // soft sun (the penumbra probe and refinement), translucency, fog
            // (the sun march), GI (gather, bounces and their shadow rays),
            // reflections (with refraction and their hits), other. All 0 while
            // counting is off.
            std::array<uint32_t, 7> rays{};
            // ...and the alpha-cutout texture tests the shadow rays' candidate
            // hits paid (a far alpha-tested caster's cost shows here).
            uint32_t shadowAlphaTests = 0;

            // One row per render-graph pass of the frame, in execution order,
            // every view included. A row is the GPU span from the point the
            // pass's barriers are recorded to the end of its work, so a pass
            // carries the barriers it needed; both ends are stamped after all
            // earlier work has completed, so consecutive rows meet rather than
            // overlap and their sum is the span of the graph. Two rows open and
            // close it, "graph.entry" and "graph.exit": the graph's boundary
            // barriers. `view` is 0 for the primary and the addView handle for
            // a secondary; the record tail after the views (scene capture,
            // frame interop, event camera, composite) is the primary's. Names
            // are the graph's pass names, the same THREEPP_LOG=vulkan.rendergraph:trace prints, and a
            // name repeats across views. Nothing outside the graph has a row:
            // the screen-space sprite overlay, HUD render() calls, ImGui and the
            // present transition are gpuTotalMs minus the rows' sum. Empty when
            // the device has no timestamps. A row and the bracket field for the
            // same pass are not the same number: the bracket opens at
            // TOP_OF_PIPE (stamped as the front end reaches it, while earlier
            // work may still be running) and excludes the pass's barriers; the
            // row includes the barriers and begins once earlier work is done.
            struct PassTiming {
                std::string name;
                uint32_t    view  = 0;
                float       gpuMs = 0.f;
            };
            std::vector<PassTiming> passes;
        };
        [[nodiscard]] FrameTimings lastFrameTimings() const;

        // ── Rotor downwash ────────────────────────────────────────────────────

        // The jets and ring sources the water (MeshStandardMaterial::ripples),
        // every GrassMesh and the Renderer-owned ParticleField emitters react
        // to (scenes/Downwash.hpp). Read every frame, so moving a source is an
        // edit of its fields, nothing more. nullptr (the default) = none, and
        // every frame renders as it did before the feature existed.
        void setDownwash(std::shared_ptr<Downwash> downwash);
        [[nodiscard]] std::shared_ptr<Downwash> downwash() const;

        // ── Deferred shading knobs ────────────────────────────────────────────

        // Volumetric in-scatter on unlit surfaces (MeshBasicMaterial). OFF by
        // default: an unlit pixel gets the medium's extinction and ambient
        // scatter only, so a basic-material tree behind sunlit haze reads as a
        // cut-out. On, the unlit branch adds the same per-pixel terms the lit
        // and water branches do (cloud layer, clustered point-light glow, spot
        // beams, sun shafts), and pays their marches on those pixels.
        void setUnlitFogScatter(bool enabled);
        [[nodiscard]] bool unlitFogScatter() const;

        // The volumetric sun march (shafts, aerial glow) traces a shadow ray at
        // each of its steps. ON by default, a fog shadow ray commits on its
        // first hit, so an alpha-tested crown is an opaque blob to the fog; gaps
        // between crowns still make the shafts, and surface shadows keep their
        // exact leaf shapes (80 card spruces in fog: 23.8 -> 11.8 ms per frame).
        // Off, those rays alpha-test every cutout card they cross, as the surface
        // shadows do: exact, and what a scene wants when its cutouts are sparse
        // and large (a chain-link fence, a net, a railing), which on would turn
        // into a solid wall for the fog.
        void setFogShadowOpaqueCutouts(bool enabled);
        [[nodiscard]] bool fogShadowOpaqueCutouts() const;

        // The indirect rays and alpha-tested cutouts. OFF by default: the GI
        // bounce, the probe sweep and the ambient-occlusion rays pass a cutout's
        // transparent texels inside their traversal, as the shadow ray, the
        // reflections and the path tracer do, up to kIndirectCutoutPassMax (8)
        // of them, and pay the material read, UV fetch and texture sample per
        // texel passed (a miss being cheaper than a hit, a canopy's shade pass
        // came out faster). On, they take the first cutout they meet as a hit,
        // transparent texel or not: under a card tree's crown a closed roof (no
        // sky, no bounce from the lit leaves above, black occlusion), and round
        // a decal or a cut-out sign the whole quad's square, darkened and tinted
        // by the texels the camera does not see.
        void setIndirectOpaqueCutouts(bool enabled);
        [[nodiscard]] bool indirectOpaqueCutouts() const;

        // Ray-traced env ambient-occlusion / GI. ON by default — soft RT AO/GI
        // (costs occlusion rays; paired with setDenoise, also on by default, to keep
        // the 1-spp gather noise-free). Turn OFF to drop the per-pixel ray cost, or
        // if occlusion-testing the IBL makes a bright HDRI look like it casts shadows.
        void setDeferredAO(bool enabled);
        [[nodiscard]] bool deferredAO() const;

        // Material displacementMap: Vulkan displaces the positions once, where
        // the mesh's geometry is built, so the raster and every ray see the
        // same surface (GL offsets them in the vertex shader). Only the
        // vertices a mesh has move unless pixelEdge > 0: then the edges near
        // the focus are split until none is longer than pixelEdge output
        // pixels (nor than minEdge metres) where the map's relief would show.
        // The focus is the camera of the first frame, or of the frame after
        // refineDisplacement(); a moving camera keeps it until then. Changing
        // either knob, or refining, rebuilds the displaced meshes. pixelEdge
        // 0 (the default) is off; minEdge defaults to 0.01. Not for an
        // InstancedMesh, or a geometry with groups or a partial draw range.
        void setDisplacementDetail(float pixelEdge, float minEdge);
        [[nodiscard]] float displacementPixelEdge() const;
        [[nodiscard]] float displacementMinEdge() const;
        void refineDisplacement();
        // With the limit (the default), only the edges in the focus camera's
        // view (plus a 15 % margin) get that detail; the rest aim for 8 times
        // longer edges, a coarse ring around and behind the camera.
        void setDisplacementFrustumLimit(bool enabled);
        [[nodiscard]] bool displacementFrustumLimit() const;

        // World-space irradiance probe grid (DDGI-lite) — multi-bounce diffuse
        // GI for the deferred gather. A 32×16×32 grid of SH-L1 probes is fitted
        // to the scene AABB and refreshed round-robin (2048 probes × 64 rays
        // per frame, ~sub-ms); the stochastic GI gather then adds each hit's
        // probe irradiance, supplying the bounce-2..∞ + through-the-opening
        // sky light a 1-bounce gather cannot.
        // It ALSO switches the deferred ambient model from cosmetic to
        // MEASURED: scene ambient is gated by the gather's real sky visibility,
        // the rough split-sum env specular gets probe-derived specular
        // occlusion, and hits seen in mirrors and through glass take probe
        // irradiance, plus the ambient and hemisphere lights times the sky
        // openness the probes measured there, instead of the ungated
        // env+ambient fill. Enclosed interiors therefore stop being "lit with
        // no light" — they go properly dark and receive only what bounces in
        // through actual openings (e.g. the Sponza ground-floor corridors);
        // pair with setAutoExposure for interior scenes.
        // ON by default (≈ neutral outdoors; ~0.3 ms probe update). Requires
        // setDeferredAO(true) + setDenoise(true) (the probe term rides the
        // denoised GI channel); the cache converges over a few dozen frames
        // after scene load. setProbeGI(false) restores the legacy cosmetic
        // ambient (ungated env/ambient fill, no multi-bounce).
        void setProbeGI(bool enabled);
        [[nodiscard]] bool probeGI() const;

        // Camera-centred probe cascades for a scene too large for one grid.
        // The probe grid is one 32×16×32 box fitted to the scene's bounds; in
        // a harbour or a fjord that puts probes hundreds of metres apart, and
        // quays, hulls and everything under a roof get sky times occlusion
        // and no bounce. With count >= 1, a scene whose fit would space
        // probes more than 2 m apart gets that many windows around the
        // primary camera instead, 1, 4, 16 and 64 m apart (3 covers
        // 512×256×512 m); a scene one grid covers keeps the scene fit.
        // OFF by default (0): every window is updated every frame and the
        // shade taps two of them, about 1.7 ms a frame for three on an
        // RTX 4060 Laptop at 1600×900 in vulkan_ocean. count is clamped to
        // 4. The first call that raises the count reallocates the probe
        // stores (about 10 MB a window); call it before the first frame, or
        // accept one device drain. The env var THREEPP_VK_PROBE_CASCADES
        // (0..4), when set, takes precedence over this call.
        void setProbeCascades(uint32_t count);
        // The count in effect: the last setProbeCascades, or the env var's.
        [[nodiscard]] uint32_t probeCascades() const;

        // Volumetric SPOT-light beams: ray-marched single scattering through a
        // uniform thin haze. `density` is the scattering coefficient σ (1/m; 0 =
        // off, no cost); `anisotropy` is the Henyey-Greenstein g.
        void setDeferredVolumetrics(float density, float anisotropy = 0.55f);
        // {density, anisotropy} as last set.
        [[nodiscard]] std::pair<float, float> deferredVolumetrics() const;

        // ── Volumetric clouds (Nubis/HZD-style far-field cloud layer) ────────
        // A raymarched, wind-driven, procedurally-shaped cloud deck occupying
        // the world-space shell [bottomY, topY], composited over the sky (and,
        // depth-aware, in front of terrain). Density is analytic Perlin-Worley
        // noise (no baked assets), remapped by coverage, shaped by a height
        // gradient and eroded by detail — the classic Decima recipe. Lit by the
        // scene's claimed sun (one-sun policy) with a Beer light-march + powder
        // term + dual-lobe Henyey-Greenstein phase, and by env ambient. nullopt
        // = off (default), and off is free (image-identical to no clouds).
        struct CloudSettings {
            float coverage    = 0.45f;         // 0 = clear sky, 1 = overcast
            float density     = 1.0f;          // 1 = as thick as a fair-weather cumulus; a multiplier
            float bottomY     = 600.0f;        // mean cloud base (world Y, m); bases and tops drift
            float topY        = 1400.0f;       // mean cloud top    by up to 12 % of topY - bottomY
            Vector3 wind{8.0f, 0.0f, 2.0f};    // m/s xz drift (y ignored)
            float evolveSpeed = 1.0f;          // shape churn rate
        };
        void setClouds(const std::optional<CloudSettings>& settings);
        [[nodiscard]] std::optional<CloudSettings> clouds() const;

        // ── Fog medium PROFILE control (advanced) ────────────────────────────
        // Phase 2 fog unification: there is ONE air-fog medium. `scene.fog` is
        // the primary knob — present, it supplies the medium DENSITY (FogExp2
        // density / linear-Fog span) and COLOUR, and the volumetrics run
        // automatically. setHeightFog is the ADVANCED control of that same
        // medium's PROFILE: an exponential height falloff (baseY / falloff) ×
        // wind-scrolled 3D noise, evaluated inside the 0.25–512 m view froxels.
        //
        // DENSITY PRECEDENCE (the PROFILE — baseY/falloff/noiseAmount — always
        // applies when setHeightFog is set):
        //   • setHeightFog density > 0 → the deliberate ADVANCED OVERRIDE: it WINS
        //     over scene.fog (so an explicit ground-mist density holds even while a
        //     scene sets scene.fog per frame).
        //   • setHeightFog density <= 0 → "profile-only": scene.fog supplies the
        //     density (keeping a live Fog-density slider effective in scenes that
        //     drive scene.fog every frame), setHeightFog only shapes the profile.
        //   • setHeightFog absent → scene.fog's density drives the medium with a
        //     near-uniform default profile (baseY 0, huge falloff ≈ homogeneous).
        //   • neither present → no air medium.
        //
        // The froxels run HETEROGENEOUS whenever a medium exists: per-slice
        // density, a froxel sun in-scatter term (1 RT shadow ray + a short
        // self-shadow march) for [0, 512 m], and the per-pixel march for the far
        // tail. NOTE the froxel medium is the height-fog profile ONLY: the
        // setClouds layer is integrated by the far cloud march over the WHOLE ray,
        // so the two volumes split by phenomenon — no cloud/froxel hand-off. The
        // underwater murk is a SEPARATE medium (setUnderwaterMurk). nullopt = the
        // default near-uniform profile (no explicit height falloff).
        struct HeightFogSettings {
            float density     = 0.02f;// σ_t at baseY; > 0 OVERRIDES scene.fog,
                                      // <= 0 = profile-only (scene.fog's density)
            float baseY       = 0.0f;
            float falloff     = 80.0f;// exponential height scale (m)
            float noiseAmount = 0.6f; // 0 = smooth analytic, 1 = fully noise-modulated
            // A noise-displaced fog top. noiseAmount above reaches the froxels
            // only (the clustered-light glow inside 512 m); the surface
            // extinction and the sun's march integrate the smooth profile. With
            // topNoise > 0 those two shift baseY by up to ±topNoise metres from
            // a filamentary 3D noise whose largest features are topNoiseScale
            // metres (finer octaves ride on them), sampled at
            // the far end of each leg (the surface point; each step of the sun
            // march), at any distance. The field drifts with the cloud wind
            // (CloudSettings::wind, {8, 0, 2} m/s while setClouds is unset) and
            // changes in place at topNoiseSpeed m/s. The base height of a leg is
            // the one at its far end, not an integral of the noise along it.
            // Sky pixels, particles, splats and the path tracer keep the
            // undisplaced baseY. 0 = off (default), and off costs nothing.
            float topNoise      = 0.0f;  // peak displacement of baseY (m)
            float topNoiseScale = 150.0f;// feature size (m)
            float topNoiseSpeed = 4.0f;  // in-place evolution (m/s through the field)
        };
        void setHeightFog(const std::optional<HeightFogSettings>& settings);
        [[nodiscard]] std::optional<HeightFogSettings> heightFog() const;

        // Procedural star field on SKY pixels — hash-based points in direction
        // space, pixel-crisp at any resolution/FOV. 0 disables; ~1.0 = night sky.
        void setDeferredStarfield(float intensity);
        [[nodiscard]] float deferredStarfield() const;

        // HDRI sun extraction. The environment map's dominant compact bright
        // source (the sun) is removed from the PMREM's glossy / rough mips at
        // upload — a ~10⁴:1 disc cannot be Monte-Carlo prefiltered smoothly and
        // shows up as bright blocky "spec blobs" in reflections — and its exact
        // energy can be re-injected as an analytic directional light: a sharp
        // correct sun highlight (the ONLY sun reflection), soft RT shadows
        // (setSunAngularRadius), GI bounce and volumetric shafts. The sky
        // background and true mirror lookups (env mip 0) keep the visible disc.
        //
        // ONE-SUN POLICY — a scene must not end up with the sun twice. Scenes
        // authored for raster renderers add an explicit DirectionalLight as the
        // sun stand-in (raster can't shadow from an env map); an extractor that
        // ALSO injects the env's sun would then light and shadow the scene with
        // two suns (the reported double-shadow). So:
        //   Auto (default) — extract (clamp the glossy mips) always; INJECT the
        //     analytic sun only while the scene has NO visible DirectionalLight.
        //     If the artist provided a sun light, theirs owns direct sun +
        //     shadow (the raster/three.js convention) and the env supplies
        //     sky/ambience only. Exactly one sun in every renderer.
        //   Always — extract AND inject regardless of scene lights (a scene
        //     that genuinely wants the env sun PLUS extra directional lights).
        //   Off — no extraction at all: raw env in every mip (legacy; the HDRI
        //     sun prefilters into blocky spec blobs), nothing injected.
        // Auto↔Always applies next frame; Off toggles force an env re-upload.
        // The enum now lives on Renderer (the GL raster path implements the same
        // policy); the alias keeps every `VulkanRenderer::EnvSunPolicy::…`
        // spelling in the editor, the imgui settings panel, the bindings and the
        // examples compiling unchanged.
        using EnvSunPolicy = Renderer::EnvSunPolicy;
        void setEnvSunPolicy(EnvSunPolicy policy) override;
        [[nodiscard]] EnvSunPolicy envSunPolicy() const override;

        // Back-compat shim: true → Auto, false → Off.
        void setEnvSunExtraction(bool enabled);
        [[nodiscard]] bool envSunExtraction() const;

        // The measured env sun (valid while envSunFound()): unit direction
        // TOWARD the sun and the disc's integrated energy Σ L·dΩ (linear RGB
        // irradiance). Use to ALIGN an explicit DirectionalLight with the HDRI
        // (e.g. so a raster renderer's shadow direction matches the sky).
        [[nodiscard]] bool envSunFound() const override;
        [[nodiscard]] Vector3 envSunDirection() const override;
        [[nodiscard]] Vector3 envSunColor() const override;

        // ── Automatic exposure (eye adaptation) ──────────────────────────────
        // When enabled the renderer samples the log2-luma histogram of the
        // rendered frame each tick and drives toneMappingExposure toward the
        // value that maps the scene's weighted-average luminance to 18% gray,
        // using an asymmetric EMA (fast constriction, slow dilation).
        // toneMappingExposure is IGNORED while auto-exposure is active.
        void setAutoExposure(bool enabled);
        [[nodiscard]] bool autoExposure() const;

        // EV per second for brightness adaptation (default 2.0).
        // Dilation (scene-darkens) is applied at 0.5× this speed.
        void setAutoExposureSpeed(float evPerSecond);
        [[nodiscard]] float autoExposureSpeed() const;

        // Exposure clamp in EV relative to 1.0 (default -3 to +3 EV).
        // E.g. setAutoExposureRange(-2, 4) limits to 0.25× .. 16× exposure.
        void setAutoExposureRange(float minEV, float maxEV);

        // ── Raster G-buffer MSAA (edge/silhouette anti-flicker) ─────────────
        // Rasterizes the material G-buffer at `samples` (1, 2, or 4) per
        // pixel instead of 1, then resolves each pixel to the majority-
        // covering surface (dominant-sample pick, not a box/average blend —
        // averaging normals/ids/depth across a silhouette produces nonsense).
        // Targets the source of the 1-spp jittered-coverage edge flicker
        // (leaf canopies, low-poly rock fields shimmering on a STATIC
        // camera): sample coverage is exact and far more temporally stable
        // than a single jittered point sample. Default 1 = today's path,
        // byte-identical output, zero extra cost. Reallocates render-extent
        // resources (render pass + pipelines + MS images) — same
        // vkDeviceWaitIdle / deferred-apply-mid-frame contract as
        // setRenderScale; safe to call from inside the user's animate
        // lambda. VRAM cost is real (roughly samples× the G-buffer's raster
        // attachments); 2 is the recommended quality step, 4 for maximum
        // stability.
        void setGbufferMsaa(uint32_t samples);
        [[nodiscard]] uint32_t gbufferMsaa() const;

        // ── Gaussian-splat determinism hook (test-only) ─────────────────────
        // Enables order-independent hashes over the splat pass's own buffers:
        // out[0] = the sorted key array, out[1] = the sorted payload array,
        // out[2] = the composited pixels, out[3] = the expanded (splat, tile)
        // pair count. Two frames rendered from the same camera must produce
        // the same four numbers, and if they do not, the tile expansion or the
        // radix sort is order-dependent — which is the failure the prefix-sum
        // expansion exists to prevent, and the reason sensor goldens can be
        // trusted at all.
        //
        // Hashing the pass's OWN buffers rather than the framebuffer is the
        // point: a pixel comparison downstream also has to survive TAA jitter
        // and the denoiser's temporal state, neither of which is on trial.
        //
        // splatDebugChecksum() drains the device. Off by default; both the
        // extra dispatches and the per-pixel atomic cost real time. Returns
        // false when no splat cloud was drawn. (THREEPP_VK_SPLAT_CHECKSUM=1
        // turns the same hashes on from the environment, plus two invariant
        // assertions printed to stderr.)
        void setSplatDebugChecksum(bool enabled);
        [[nodiscard]] bool splatDebugChecksum(std::uint64_t out[4]) const;

        // How many splat clouds hold GPU buffers right now. A test surface for
        // the eviction contract — a deleted cloud's ~1.2 GB (at 5M splats) must
        // actually leave the device once its last referencing frame drains, and
        // VRAM itself is not assertable from a test. 0 when no splat pass exists.
        [[nodiscard]] std::size_t splatResidentClouds() const;

        // The splat pass's shared-scratch high-water, in splats. The other half
        // of the eviction test surface: "deleting the scan released its ~700 MB
        // of sort scratch" is a VRAM claim, and this is the assertable form.
        [[nodiscard]] std::size_t splatScratchSplats() const;

        // ── The splat reflection volume (plans/splat-volume-reflections.md) ──
        // Each resident cloud is voxelized once, at upload, into an rgba16f
        // medium that reflection legs march. These three are its test surface,
        // in the same style as the two above.
        //
        //   splatVolumeBytes()      resident volume VRAM; 0 once the clouds are
        //                           evicted, and 0 under THREEPP_VK_SPLATVOL_OFF
        //   splatVolumeGeneration() bumped when the SET of baked volumes changes
        //   splatVolumeHash(out)    out[0] = FNV-1a of every volume's texels,
        //                           out[1] = texels hashed, out[2] = texels a
        //                           splat actually reached. The bake accumulates
        //                           with integer atomics precisely so this is
        //                           reproducible; DRAINS THE DEVICE and copies
        //                           the whole volume back, so it is a test call.
        [[nodiscard]] std::uint64_t splatVolumeBytes() const;
        [[nodiscard]] std::uint64_t splatVolumeGeneration() const;
        void splatVolumeHash(std::uint64_t out[3]) const;

        // Device memory the renderer holds through its allocator, in bytes
        // (every buffer, image and acceleration structure it created).
        // transientImageBytes(): of that, the memory frame-local scratch
        // images share (render targets that live within one part of the
        // frame share memory with each other), and what the same images
        // would take with an allocation each. Both 0 under
        // THREEPP_VK_NO_ALIAS=1, which gives each its own allocation.
        [[nodiscard]] std::uint64_t gpuAllocatedBytes() const;
        // The device memory blocks the allocator holds those allocations in,
        // in bytes: what the process takes from the heaps, slack included.
        [[nodiscard]] std::uint64_t gpuReservedBytes() const;
        void transientImageBytes(std::uint64_t& shared, std::uint64_t& unshared) const;
        // Prints the allocator's memory report to stderr, prefixed with `tag`:
        // the heaps' usage against budget, then where the geometry buffers
        // landed per class (device-local, the BAR window, or system memory),
        // the same report THREEPP_VK_MEMDUMP=1 prints after init, after each
        // structural scene build and at frame 8.
        void dumpMemoryStats(const std::string& tag = "app") const;

        // Render-graph diagnostics counted since this renderer was created, in
        // the manner of vulkan::validationErrorCount(): a pass that declared one
        // image in two layouts, and aliased frame-local images whose uses
        // overlap (memory assigned to both while both are live). Each is a bug
        // in the renderer's own pass declarations or span assignment, not in
        // the scene, so the expected value is 0 and tests assert it.
        // Counted per occurrence (a defect present every frame adds one per
        // frame); each distinct message is also printed to stderr once.
        // No reset: a caller wanting a per-phase figure subtracts two readings.
        [[nodiscard]] std::uint32_t renderGraphDiagnosticCount() const;
        // The distinct messages behind that count, in the order first seen.
        [[nodiscard]] std::vector<std::string> renderGraphDiagnostics() const;

        // ── GPU per-instance world matrices ───────────────────────────────────
        // A compute pass (instance_expand.comp) that recomputes, per
        // InstancedMesh span, the world matrix the CPU bakes into every
        // instance's scene entry: world = mesh.matrixWorld * instanceMatrix[i].
        //
        // Two consumers read it: the GPU draw records (setGpuDrawGeneration)
        // and the GPU TLAS instances (setGpuTlasInstances), both below and
        // both needing this on. Without either it costs an instance-matrix
        // upload and a dispatch (about 1 ms of wall time at 85k instances) and
        // saves nothing. OFF by default, as they are; on its own it serves to
        // A/B that cost or to run instanceExpandCheck.
        void setGpuInstanceExpansion(bool enabled);
        [[nodiscard]] bool gpuInstanceExpansion() const;

        // Test/debug hook: read the compute pass's output back and compare it
        // against the CPU's per-instance matrices, over every instanced span of
        // the frame last rendered. `mismatches` counts entries whose 16 floats
        // are not BITWISE identical — the multiply is spelled out on both sides
        // in the same order precisely so that 0 is the achievable answer, and a
        // non-zero maxAbsDiff with mismatches == 0 is impossible by
        // construction. False when the pass is off or the scene has no
        // instanced geometry.
        //
        // FINALIZES the in-flight frame and then DRAINS THE DEVICE: render()
        // leaves the command buffer open (the present is deferred to the canvas
        // frame-end callback), so reading the output before closing it would
        // compare this frame's CPU matrices against last frame's GPU ones —
        // equal only when nothing moved, i.e. exactly when the check proves
        // nothing.
        struct InstanceExpandCheck {
            std::size_t spans           = 0;// instanced spans on the GPU path
            std::size_t entriesCompared = 0;
            std::size_t mismatches      = 0;// bitwise-unequal matrices
            float       maxAbsDiff      = 0.f;
            std::uint32_t maxUlpDiff    = 0;// worst element, in float steps
        };
        bool instanceExpandCheck(InstanceExpandCheck& out);

        // ── GPU draw records ──────────────────────────────────────────────────
        // A compute pass (draw_gen.comp) that writes the G-buffer draw records
        // (DrawInfo + indirect command, frustum cull included) of instanced
        // meshes from the world matrices the expansion above produced, instead
        // of the CPU writing one per visible instance every frame the camera or
        // the instances move. Stage 2 of plans/gpu-driven-instances.md. Takes
        // the primary view's static InstancedMeshes (LOD crossfades included),
        // on frames without occlusion culling; the rest stays on the CPU.
        // OFF by default; needs setGpuInstanceExpansion(true).
        void setGpuDrawGeneration(bool enabled);
        [[nodiscard]] bool gpuDrawGeneration() const;
        // Test/debug: while on, the CPU also builds the records the compute
        // pass writes, and drawGenCheck compares them, byte for byte, over the
        // frame last rendered: DrawInfo of every instance the CPU draws, and the
        // command of every instance (vertex count 0 exactly where the CPU culls).
        // FINALIZES the in-flight frame and DRAINS THE DEVICE, as
        // instanceExpandCheck does. False when nothing was generated.
        void setGpuDrawGenerationCheck(bool keep);
        struct DrawGenCheck {
            std::size_t spans              = 0;// instanced spans written by compute
            std::size_t records            = 0;// their records
            std::size_t drawInfoMismatches = 0;// visible instances whose DrawInfo differs
            std::size_t cmdMismatches      = 0;// commands that differ (vertex range, instance, record)
            std::size_t cullMismatches     = 0;// drawn by one side and culled by the other
        };
        bool drawGenCheck(DrawGenCheck& out);

        // ── Virtualized geometry ──────────────────────────────────────────────
        // Static opaque meshes (and instanced meshes) with enough triangles are cut into clusters of at most 128
        // triangles with a hierarchy of simplified levels above them (utils/ClusterBuilder.hpp), built on worker
        // threads from the geometry's host arrays, and the PRIMARY view draws, per frame, the clusters in its
        // frustum at the level whose error is at most setVirtualizedErrorPx pixels (cluster_cull.comp): the
        // triangles drawn follow the pixels, not the triangles in the scene. Until a mesh's hierarchy is built it
        // draws the ordinary way, and the swap happens between frames. Secondary views, sensors, shadow maps and all
        // rays keep the full-resolution mesh, so what a ray hits is what the screen shows to within the error.
        // Clusters that other things hide are left out where many are in view: the G-buffer is then drawn in two phases, as
        // with setOcclusionCulling, which is the other meshes' switch and not needed for it. Overlays (lines, sprites, overlay meshes) are tested against the G-buffer's depth. Not used with
        // the GPU draw generation (setGpuDrawGeneration); a frame drawn the ordinary way for that, or for another
        // reason, is counted in VirtualizedStats::standardFrames.
        //
        // A geometry with a float attribute "detail" keeps its triangles so many times farther away where a vertex has
        // more than 1 of it. Corridors::shape gives the ground under a road that: asphalt lies a hand above it, and a
        // pixel of error far away is more.
        //
        // On by default; false draws every mesh from its own triangles, as without it.
        void setVirtualizedGeometry(bool enabled);
        [[nodiscard]] bool virtualizedGeometry() const;
        // Colours every triangle the primary view draws, its own colour, in place of the materials' albedo; the
        // lighting stays. For looking at what is drawn: a virtualized mesh shows the clusters' triangles, any other
        // mesh its own. Off by default.
        void setTriangleView(bool enabled);
        [[nodiscard]] bool triangleView() const;
        // The error a drawn cluster may show, in pixels; 0 draws level 0 only (the triangles of the mesh itself).
        void setVirtualizedErrorPx(float px);
        [[nodiscard]] float virtualizedErrorPx() const;
        // A mesh takes part when its triangles times its instances reach this (and it has at least 256).
        void setVirtualizedMinTriangles(std::uint32_t triangles);
        [[nodiscard]] std::uint32_t virtualizedMinTriangles() const;
        // Where finished hierarchies are kept between runs (one file per content hash, builder version and parameters;
        // a scene that comes back finds its hierarchies in milliseconds instead of building them). The user cache dir
        // by default; "" turns the cache off. Applies to hierarchies started afterwards.
        void setVirtualizedCacheDir(const std::string& dir);
        [[nodiscard]] std::string virtualizedCacheDir() const;
        // The most the cache directory keeps, in MB (default 4096; 0 = no limit): when a hierarchy is written, and
        // when the directory is first used, the cache's oldest files are deleted until the rest fit (a file read
        // counts as new). A hierarchy is written once it has landed, never when the geometry was edited under its
        // build.
        void setVirtualizedCacheLimitMb(std::uint32_t mb);
        [[nodiscard]] std::uint32_t virtualizedCacheLimitMb() const;
        // Block until every hierarchy being built has landed (and the draw uses it): for tests and films, which want
        // the same picture every run. A frame never waits on its own.
        void waitForVirtualization();
        struct VirtualizedStats {
            std::uint32_t hierarchiesBuilt = 0;     // landed so far
            std::uint32_t hierarchiesInFlight = 0;
            std::uint32_t hierarchiesFailed = 0;
            std::uint32_t cacheHits = 0;            // of the landed ones, how many came from the disk cache
            std::uint32_t meshesDrawn = 0;          // spans drawn from clusters last frame
            std::uint64_t hierarchyBytes = 0;       // device memory the landed hierarchies hold now (not those dropped or freed)
            std::uint64_t scratchBytes = 0;         // the pass's lists
            std::uint64_t clustersVisible = 0;      // last frame's measurement (one frame behind)
            std::uint64_t clustersHidden = 0;       // in view, and left out because other things hide them
            std::uint64_t trianglesDrawn = 0;
            std::uint64_t threadsCulled = 0;        // (instance, cluster) pairs the cull tested
            std::uint32_t listOverflows = 0;        // frames the lists ran out, since the start
            std::uint32_t ceilingFallbacks = 0;     // frames drawn the ordinary way because their cluster work passed what the cull addresses
            std::uint32_t standardFrames = 0;       // frames with hierarchies ready that drew the ordinary way all the same (the GPU
                                                    // draw generation, a ceiling fallback's standard frames), since the start
            bool visibilityBuffer = false;          // the last frame was drawn as one: first which triangle each pixel shows, then
                                                    // each pixel's surface once. It is where the view holds a triangle for every
                                                    // four pixels or more, on a device with VK_KHR_fragment_shader_barycentric
            double buildSeconds = 0.0;              // summed builder time of the landed hierarchies
            double uploadSeconds = 0.0;
        };
        [[nodiscard]] VirtualizedStats virtualizedStats() const;

        // ── GPU TLAS instances ────────────────────────────────────────────────
        // A compute pass (tlas_gen.comp) that writes the ray-tracing instance
        // descriptors of instanced meshes from the expansion's world matrices,
        // instead of the CPU refilling one per instance every frame anything in
        // the scene moves. Stage 5 of plans/gpu-driven-instances.md. Takes
        // static InstancedMeshes without a cutout ray distance (crossfades
        // included). OFF by default; needs
        // setGpuInstanceExpansion.
        void setGpuTlasInstances(bool enabled);
        [[nodiscard]] bool gpuTlasInstances() const;
        // Under setGpuDrawGenerationCheck the CPU also builds those instances,
        // and tlasGenCheck compares them byte for byte over the frame last
        // rendered whose TLAS was refit. Finalizes the frame and drains the
        // device. False when no instance was generated.
        struct TlasGenCheck {
            std::size_t spans      = 0;
            std::size_t instances  = 0;
            std::size_t mismatches = 0;// instances whose 64 bytes differ
        };
        bool tlasGenCheck(TlasGenCheck& out);

        // Test/debug, for InstancedMesh::sway: the GPU's shear rows of the last
        // frame against the CPU reference of the same formula, and the TLAS
        // instances the sway patched against the entries' rest transforms
        // sheared by those rows. Finalizes the frame and drains the device.
        // False when no mesh sways.
        struct InstanceSwayCheck {
            std::size_t entries          = 0;// swaying entries compared
            std::size_t instances        = 0;// their TLAS instances compared (0 without ray query)
            float       maxShearDiff     = 0.f;// shear per metre above the foot
            float       maxShear         = 0.f;// the largest shear compared against
            float       maxTransformDiff = 0.f;// TLAS transform elements (m)
        };
        bool instanceSwayCheck(InstanceSwayCheck& out);

    private:
        // The one implementation struct, defined in vulkan/VulkanCoreImpl.hpp
        // and opaque to callers of this header.
        struct Impl;
        std::unique_ptr<Impl> pimpl_;

        [[nodiscard]] Impl* core() const { return pimpl_.get(); }
    };

}// namespace threepp

#endif//THREEPP_VULKANRENDERER_HPP
