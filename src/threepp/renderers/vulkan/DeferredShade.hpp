// DeferredShade — deferred lighting pass used by VulkanRenderer.
//
// Reads the material G-buffer (normal+roughness, albedo+metalness, depth, IDs)
// produced by the raster prepass and shades a clean, analytic, noise-free base
// (direct analytic lights + split-sum specular IBL + approximate diffuse IBL)
// straight into the BloomPass sceneHdr image. The existing bloom + TAA tail
// then finishes the frame the same way regardless of the shading stage
// upstream of it — only the surface-shading stage differs between renderer
// configurations.
//
// This pass owns no images: it writes BloomPass::sceneHdrView(frame), the
// same linear-HDR target every shading stage writes into. It uses its own
// focused descriptor layout, keeping its footprint independent of the rest
// of the renderer.

#ifndef THREEPP_VULKAN_DEFERRED_SHADE_HPP
#define THREEPP_VULKAN_DEFERRED_SHADE_HPP

#include "threepp/renderers/vulkan/VulkanResources.hpp"
#include "threepp/renderers/vulkan/RenderGraph.hpp"
#include "threepp/renderers/vulkan/SpirvReflect.hpp"
#include "threepp/renderers/vulkan/shaders/vulkan_shared.h"// ShadePush

#include <vulkan/vulkan.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class DeferredShade {

    public:
        // retire: where a buffer goes that a recording outgrows. The frames in flight
        // may still use it.
        DeferredShade(VulkanContext& ctx, uint32_t framesInFlight, RetireBufferFn retire);
        ~DeferredShade();
        DeferredShade(const DeferredShade&) = delete;
        DeferredShade& operator=(const DeferredShade&) = delete;

        // Per-frame inputs. The UBO buffers are stable; the G-buffer views and
        // sceneHdr views change on resize and the env view/sampler change when
        // the scene environment is rebuilt — call rewriteDescriptors again in
        // any of those cases (idempotent).
        struct DescriptorWriteInputs {
            const VkBuffer*    cameraUbo  = nullptr;// [framesInFlight] viewInverse/projInverse
            const VkBuffer*    lightsUbo  = nullptr;// [framesInFlight] GpuLightsUbo (scalar)
            VkImageView        envView    = VK_NULL_HANDLE;// prefiltered PMREM mip chain
            VkSampler          envSampler = VK_NULL_HANDLE;
            const VkImageView* gbufNormal = nullptr;// [framesInFlight]
            const VkImageView* gbufDepth  = nullptr;// [framesInFlight] (depth-aspect view)
            const VkImageView* gbufIds    = nullptr;// [framesInFlight] (usampler2D)
            const VkImageView* gbufAlbedo = nullptr;// [framesInFlight]
            const VkImageView* gbufUv     = nullptr;// [framesInFlight] (.rg = UV, emissive-map sample)
            const VkImageView* gbufMotion = nullptr;// [framesInFlight] (.rg = NDC motion, GI reproject)
            const VkImageView* indirect   = nullptr;// [framesInFlight] GI accumulator / denoiser scratch (storage+sampled)
            const VkImageView* momentsSq  = nullptr;// [framesInFlight] SVGF E[L²] accumulator (storage+sampled, ping-pong like indirect)
            const VkImageView* atrousA    = nullptr;// [framesInFlight] SVGF à-trous ping-pong A (storage)
            const VkImageView* atrousB    = nullptr;// [framesInFlight] SVGF à-trous ping-pong B (storage)
            const VkImageView* reflect    = nullptr;// [framesInFlight] sharp mirror-ray reflection radiance (storage)
            const VkImageView* reflAux    = nullptr;// [framesInFlight] reflection-denoiser auxiliary (storage+sampled, ping-pong like reflect)
            // Denoised direct-shadow channel (bindings 43-47): shadow-ratio
            // accumulator (ping-ponged like indirect), the unshadowed analytic
            // direct sum the recombine multiplies by the filtered ratio, and
            // the ratio's own rg16f à-trous ping-pong pair.
            const VkImageView* shadowVis     = nullptr;// [framesInFlight] storage+sampled (prev fif read)
            const VkImageView* directU       = nullptr;// [framesInFlight] storage
            const VkImageView* shadowAtrousA = nullptr;// [framesInFlight] storage (rg16f)
            const VkImageView* shadowAtrousB = nullptr;// [framesInFlight] storage (rg16f)
            // Per-pixel demodulation colour for the GI recombine (binding 77):
            // what the filtered diffuse irradiance is multiplied by (base
            // diffuse colour, the sheen lobe's share, the env-specular share).
            const VkImageView* demodColor    = nullptr;// [framesInFlight] storage (rgba16f)
            const VkImageView* sceneHdr   = nullptr;// [framesInFlight] output (storage)
            // Scene fog (homogeneous medium) — the per-frame UBO
            // (GpuFogUbo: sigmaT/enabled/color/anisotropy/waterSurfaceY).
            const VkBuffer*    fogBuf     = nullptr;// [framesInFlight]
            VkDeviceSize       fogRange   = 0;
            VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;// shared scene TLAS (shadow + reflection rays)
            const VkBuffer*    materialBuf = nullptr;// [framesInFlight] MaterialDesc[] (emissive)
            const VkBuffer*    geomDescBuf = nullptr;// [framesInFlight] GeometryDesc[] (reflection-hit normals/UVs; ringed for lean patches)
            const VkDescriptorImageInfo* materialTex = nullptr;// bindless array (reflection-hit textures)
            uint32_t           materialTexCount = 0;          // == kMaxMaterialTextures
            const VkBuffer*    emissiveTriBuf = nullptr;// [framesInFlight] EmTri[] (emissive NEE)
            // Ocean textures (thin-shell water branch). Single shared handles —
            // 1×1 dummies when no DisplacedMesh is in the scene (the tile-size
            // push constants gate sampling).
            VkImageView        oceanFineView    = VK_NULL_HANDLE;// FFT fine-cascade height
            VkSampler          oceanFineSampler = VK_NULL_HANDLE;
            VkImageView        oceanMidView     = VK_NULL_HANDLE;// the middle cascade's slope moments (binding 110)
            VkSampler          oceanMidSampler  = VK_NULL_HANDLE;
            // Crest foam (bindings 91, 92): the foam texture over the water's
            // rest coordinates (GENERAL) and the foam photograph
            // (SHADER_READ_ONLY), or a stand-in for each in the same layout.
            VkImageView        oceanCrestFoamView      = VK_NULL_HANDLE;
            VkSampler          oceanCrestFoamSampler   = VK_NULL_HANDLE;
            VkImageView        crestFoamPatternView    = VK_NULL_HANDLE;
            VkSampler          crestFoamPatternSampler = VK_NULL_HANDLE;
            // The wave climate's map (binding 93, ocean_climate.glsl), or the
            // foam dummy, in the layout it is in.
            VkImageView        oceanClimateView    = VK_NULL_HANDLE;
            VkSampler          oceanClimateSampler = VK_NULL_HANDLE;
            VkImageLayout      oceanClimateLayout  = VK_IMAGE_LAYOUT_GENERAL;
            VkImageView        oceanWakeView    = VK_NULL_HANDLE;// wake-field state (2D array), or its 1x1 dummy
            VkSampler          oceanWakeSampler = VK_NULL_HANDLE;
            VkImageView        oceanRippleView    = VK_NULL_HANDLE;// its ripples' slopes (2D array, mipped), or the dummy
            VkSampler          oceanRippleSampler = VK_NULL_HANDLE;
            // 64×64 R8 void-and-cluster blue-noise tile (the renderer's shared
            // blueNoiseImage) — dithers the stochastic GI hemisphere directions.
            // Sampled through gbufSampler_ (NEAREST is correct: the shader
            // computes exact texel-center UVs).
            VkImageView        blueNoise = VK_NULL_HANDLE;
            // World-space irradiance probe grid (ProbeGI, bindings 36/37/54).
            // Always valid — ProbeGI allocates all three at construction; the
            // grid UBO's `enabled` flag gates all sampling when probe GI is off.
            VkBuffer           probeShBuf    = VK_NULL_HANDLE;// SH-L1 store
            const VkBuffer*    probeGridUbo  = nullptr;       // [framesInFlight]
            VkBuffer           probeDepthBuf = VK_NULL_HANDLE;// Chebyshev depth store
            VkImageView        probeDepthAtlas = VK_NULL_HANDLE;// the same as a texture, GENERAL (binding 100)
            // Raster camera UBOs (binding 57, forward jittered VP + prevVP) —
            // cloud_march.comp's temporal reprojection reads rcam.prevVP.
            const VkBuffer*    rasterCamUbo = nullptr;        // [framesInFlight]
            // MSAA raw raster attachments (bindings 38-42) — only meaningful
            // when setGbufferMsaa > 1; pass a 1x1 dummy MS view/sampler set
            // otherwise (same "always bound, harmlessly unused" convention
            // as the ocean/foam dummies above). Consumed only by dispatch B
            // (shadeMode==1).
            const VkImageView* gbufNormalMS = nullptr;// [framesInFlight]
            const VkImageView* gbufDepthMS  = nullptr;// [framesInFlight]
            const VkImageView* gbufIdsMS    = nullptr;// [framesInFlight]
            const VkImageView* gbufAlbedoMS = nullptr;// [framesInFlight]
            const VkImageView* gbufUvMS     = nullptr;// [framesInFlight]
            // Clustered lights (bindings 48/49): per-cell index grid written
            // by recordClusterBuild + the full power-sorted point/spot light
            // list (GpuClusterLight[], no 8-per-type cap).
            const VkBuffer*    clusterGrid   = nullptr;// [framesInFlight] storage (device-local)
            const VkBuffer*    clusterLights = nullptr;// [framesInFlight] storage (host-visible)
            // Froxel volumetrics (bindings 50-53): the per-froxel in-scatter
            // accumulator (3D, ping-ponged across fif for the temporal EMA)
            // and the front-to-back-integrated LUT the shade samples.
            const VkImageView* froxelScatter = nullptr;// [framesInFlight] storage+sampled 3D
            const VkImageView* froxelLut     = nullptr;// [framesInFlight] storage+sampled 3D
            // Volumetric clouds (binding 58) — the per-frame GpuCloudUbo
            // (enabled/coverage/density/bottomY/topY/evolveSpeed/timeSec/wind).
            // Always bound (tiny); clouds.enabled == 0 makes the march a no-op.
            const VkBuffer*    cloudUbo   = nullptr;// [framesInFlight]
            VkDeviceSize       cloudRange = 0;
            // Half-res cloud march (bindings 59-63) — the per-FIF cloud
            // in-scatter/transmittance image (rgba16f) + its rg16f aux
            // (mean-depth/history), each ping-ponged across frames-in-flight
            // for the temporal reprojection. Always bound (small); the march
            // is only dispatched when clouds are enabled.
            const VkImageView* cloudColor = nullptr;// [framesInFlight] rgba16f half-res
            const VkImageView* cloudAux   = nullptr;// [framesInFlight] rg16f half-res
            // Cloud shadow map (bindings 64/65) — 512² R8 top-down cloud
            // transmittance, per FIF, regenerated each frame.
            const VkImageView* cloudShadow = nullptr;// [framesInFlight] r8 512²
            // The cloud panorama (bindings 103-105), ping-ponged for its history.
            const VkImageView* cloudSky = nullptr;// [framesInFlight] rgba16f
            // Half-res RTAO (bindings 72-76) — the per-FIF AO+bent-normal image
            // (rgba16f) + its rgba16f aux (histLen/E[ao²]/near-field ao/skyVis),
            // each ping-ponged across frames-in-flight for the temporal
            // reprojection. Always bound (small); the pass is only dispatched
            // when AO is enabled.
            const VkImageView* rtao    = nullptr;// [framesInFlight] rgba16f half-res
            const VkImageView* rtaoAux = nullptr;// [framesInFlight] rgba16f half-res
            // setFogMarchHalfRes (84 storage, 85 prev, 86 sampled): the half-res
            // sun march, (rgb, leg length), ping-ponged like rtao.
            const VkImageView* fogHalf = nullptr;// [framesInFlight] rgba16f half-res
            // The half-res GI gather (106, 107, storage): this frame's half-res GI rays, the
            // light (rgba16f) and the direction it came from (rgba8 snorm).
            const VkImageView* giHalf    = nullptr;// [framesInFlight] half-res
            const VkImageView* giHalfDir = nullptr;// [framesInFlight] half-res
            // Its guide (108 storage, 109 prev): where each tile's light has come
            // from lately, 16x16 directions a tile, ping-ponged like rtao.
            const VkImageView* giGuide   = nullptr;// [framesInFlight] r16f, 16x16 texels a tile of 16x16 pixels
            // DLSS Ray Reconstruction's guides (87-90, storage, written by
            // the shade's kRayRecon permutation): diffuse albedo (rgba8),
            // specular albedo (rgba16f), normal + roughness (rgba16f) and
            // specular hit distance (r16f). 1x1 images while RR is off.
            const VkImageView* rrDiffuseAlbedo  = nullptr;// [framesInFlight]
            const VkImageView* rrSpecularAlbedo = nullptr;// [framesInFlight]
            const VkImageView* rrNormalRough    = nullptr;// [framesInFlight]
            const VkImageView* rrHitDist        = nullptr;// [framesInFlight]
            // ParticleField density volumes (bindings 67/68) — plan §3.3. A
            // FIXED-SIZE array of r32ui 3D images sampled by the froxel passes
            // through mediumExtinction, plus the small std140 UBO that says
            // where in the world each one sits. Always bound: unused slots get
            // the renderer's 1×1×1 dummy, so a scene with no dust is still a
            // complete descriptor set. Shared across views by construction —
            // the volume is world-anchored so K cameras cost one scatter.
            const VkImageView* particleDensity    = nullptr;// [kMaxDensityFields]
            // The r16f mirrors (binding 69), LINEAR-sampled by the shade's
            // per-pixel dust march. Same count and same dummy-fill contract.
            const VkImageView* particleDensityLin = nullptr;// [kMaxDensityFields]
            // A solved volume's temperature in kelvin (binding 99, r16f,
            // LINEAR), which its glow reads instead of the height ramp; the
            // r16f dummy in every other slot. Same count and contract.
            const VkImageView* particleDensityTemp = nullptr;// [kMaxDensityFields]
            VkDescriptorImageInfo cloudShapeNoise{}; // the cloud layer's noise volumes (bindings 101, 102),
            VkDescriptorImageInfo cloudDetailNoise{};// each with its own sampler and layout
            uint32_t           particleDensityCount = 0;    // == kMaxDensityFields
            const VkBuffer*    particleDensityUbo = nullptr;// [framesInFlight]
            // Splat reflection volumes (bindings 70/71) —
            // plans/splat-volume-reflections.md. A SECOND, parallel table to
            // the density one above: a fixed-size array of rgba16f 3D images
            // SplatPass baked once per cloud, LINEAR-sampled by svLeg on the
            // water/glass reflection legs, plus the std140 UBO carrying each
            // one's world→UVW matrix and conservative world AABB. Same
            // always-bound / dummy-fill contract, and world-anchored the same
            // way — the handles are shared by every view, and only the shade's
            // flags bit 12 differs per view (splats stay invisible to sensors).
            const VkImageView* splatVolume      = nullptr;// [kMaxSplatVolumes]
            uint32_t           splatVolumeCount = 0;      // == kMaxSplatVolumes
            const VkBuffer*    splatVolumeUbo   = nullptr;// [framesInFlight]
            // The view's shadow maps (bindings 80-83, ShadowMapPass): the
            // sun's cascades and the spot maps (D32 2D arrays), the point
            // cubes (D32 cube array), all in DEPTH_STENCIL_READ_ONLY, and the
            // GpuShadowMapsUbo. 1x1 dummies and a zeroed UBO when the view has
            // no live maps.
            const VkImageView* shadowCascades = nullptr;// [framesInFlight]
            const VkImageView* shadowSpots    = nullptr;// [framesInFlight]
            const VkImageView* shadowPoints   = nullptr;// [framesInFlight]
            const VkBuffer*    shadowUbo      = nullptr;// [framesInFlight]
            // The water's mirror view (bindings 94-98, the no-ray-query
            // water's reflection): its GpuWaterMirrorUbo and its G-buffer, in
            // the layouts the raster leaves them in. For a view without one,
            // the all-zero block and the view's own G-buffer.
            const VkBuffer*    waterMirrorUbo    = nullptr;// [framesInFlight]
            const VkImageView* waterMirrorNormal = nullptr;// [framesInFlight]
            const VkImageView* waterMirrorDepth  = nullptr;// [framesInFlight] (depth-aspect view)
            const VkImageView* waterMirrorIds    = nullptr;// [framesInFlight] (usampler2D)
            const VkImageView* waterMirrorAlbedo = nullptr;// [framesInFlight]
        };
        // onlyFrame >= 0 rewrites just that frame-in-flight slot's set (the
        // caller has fence-proven that slot is idle — used by the per-FIF
        // deferred-descriptor refresh that replaced material-texture-swap
        // vkDeviceWaitIdle stalls). onlyFrame < 0 rewrites every slot (legal
        // only after a device drain: scene build, resize).
        void rewriteDescriptors(const DescriptorWriteInputs& in, int onlyFrame = -1);

        // Rebind just the emissive-triangle buffer (binding 12) for one frame —
        // the emissive buffer grows in the per-frame path, so call this when it
        // reallocates (ProbeGI and PathTracer have the same call for their sets).
        void rewriteEmissive(uint32_t frame, VkBuffer emissiveTriBuf);

        // Bindings 80-83 alone for one frame slot: the view's maps when its
        // shadow pass goes live, the dummies when it stops (a mode switch, a
        // map reallocation). The slot must be idle (called after its fence).
        void rewriteShadowMaps(uint32_t frame, VkImageView cascades, VkImageView spots,
                               VkImageView points, VkBuffer ubo);

        // Everything the deferred-shade dispatch needs, filled by NAME at the
        // call site (a 24-argument positional list is a silent-swap trap).
        // The bools become pc.flags bits; the rest map 1:1 onto the shared
        // ShadePush block (vulkan_shared.h). The caller is responsible for
        // making the G-buffer visible to COMPUTE (the raster G-buffer render
        // pass declares a COMPUTE consumer dependency) and for the sceneHdr
        // write→read barrier (BloomPass::recordDispatch's leading barrier).
        struct DispatchParams {
            uint32_t width  = 0;// deferred render extent (== G-buffer extent)
            uint32_t height = 0;
            uint32_t envMipCount = 1;// PMREM mips — roughness→mip for specular IBL
            bool shadows = true;
            bool ao      = true;// RT env-visibility (AO/GI)
            uint32_t frameCounter  = 0;
            uint32_t emissiveCount = 0;
            float emissiveTotalPower = 0.f;
            float fireflyClamp       = 0.f;
            float oceanFineTileSize  = 0.f;
            bool  oceanChopNormals   = false;// chop normals on this frame: oceanFineHeight is a ChopMoments chain
            float oceanFoamTileSize  = 0.f;
            float oceanWindTheta     = 0.f;
            float oceanPlume         = 0.f;
            bool  oceanCrestFoam     = false;// crest foam on this frame: bindings 91 and 92 are live
            bool  riverNet           = false;// recordRiverNet ran for this frame: the light under a river
            bool  oceanWaveReflections = false;// the water's mirror ray sees the column of a wave it dives into
            // The wave climate (spec constant 12): bit 0 the fine cascade's
            // per-pixel slope by the map (needs the chop normals), bit 1 the
            // crest foam's levels by it (needs the crest foam). 0 = none.
            uint32_t oceanClimate    = 0u;
            bool denoise  = true;
            bool restirDI = false;
            float volDensity    = 0.f;
            float volAniso      = 0.f;
            float starIntensity = 0.f;
            // Camera WORLD motion this frame (m, radians) — the reflection
            // history policy needs it because a chase-cam surface (sunroof on
            // a followed car) is screen-stationary (motion vectors ~0) while
            // its view-dependent reflection content slides.
            float camDeltaLen = 0.f;
            float camRotAngle = 0.f;
            // Wall-clock seconds (frame-rate independent) — foam-noise drift.
            float timeSec = 0.f;
            // tan of the directional-light angular RADIUS — jitters the
            // primary sun-shadow ray within that cone (0 = hard 1-ray shadow).
            float sunTanHalfAngle = 0.f;
            // setGbufferMsaa's sample count (1/2/4) → pc.flags bits 5-6 so
            // dispatch A can weight complex pixels by their dominant-cluster
            // fraction; 1 = no weighting, MS G-buffer bindings unused. Also
            // picks the shade pipeline: each sample count is its own
            // specialization (see shadeKey).
            uint32_t gbufMsaaSamples = 1;
            // 0 = dispatch A (always). 1 = dispatch B, the MSAA per-sample
            // edge-shading pass — only when gbufMsaaSamples > 1, AFTER
            // dispatch A and a compute→compute barrier (B reads A's write).
            uint32_t shadeMode = 0;
            // Whether dispatch B WILL run this frame — dispatch A reserves
            // the geometry-minority coverage weight only then (flags bit 7);
            // otherwise it folds that weight into the dominant surface.
            bool shadeBActive = false;
            // # lights in the cluster buffer — the shade's analytic split
            // reads its cell's list when > 0 (the caller must have recorded
            // recordClusterBuild + a compute barrier first).
            uint32_t clusterLightCount = 0;
            bool froxelsActive = false;// froxel LUT valid this frame (flags bit 8)
            // The temporal histories were cleared since the previous frame,
            // so the previous G-buffer slot must not be reprojected against
            // (flags bit 13): every temporal path starts fresh this frame.
            bool historyStale = false;
            // ShadePush::historyCap: set while the environment moves.
            float historyCap = 0.f;
            // setUnlitFogScatter (flags bit 28): the unlit branch adds the
            // same per-pixel volumetric terms the lit and water branches do
            // (cloud layer, froxel glow, spot beams, sun shafts). Off, an
            // unlit pixel gets the medium's extinction and ambient only.
            bool unlitScatter = false;
            // setFogShadowOpaqueCutouts (flags bit 29): the volumetric sun march's
            // shadow rays commit on the first hit instead of alpha-testing every
            // cutout card they cross. Off = exact, as the surface shadows. The
            // renderer's default is on; this field is filled every frame.
            bool fogShadowOpaqueCutouts = false;
            // setFogMarchHalfRes (flags bit 30): fog_march.comp marched the sun's
            // fog at half resolution this frame (recordFogMarch, before this
            // dispatch); the shade upsamples it instead of marching per pixel.
            bool fogHalf = false;
            // setCutoutRayCap (flags bits 16-19): a shadow ray counts as
            // blocked after this many transparent cutout texels; 0 = off.
            uint32_t cutoutRayCap = 0u;
            // ...for shading points at least this far from the eye (flags
            // bits 20-27, in 4 m steps, so 1020 m at most); 0 = everywhere.
            float cutoutRayCapFrom = 0.f;
            // setIndirectOpaqueCutouts (flags bit 31 SET when this is false):
            // the GI bounce and the AO rays take the first cutout they meet
            // as the hit instead of alpha-testing its texels. The renderer's
            // default is off (LightingState); this field is filled every frame.
            bool indirectOpaqueCutouts = false;
            // ClusterPass: pixels the raster surface of a virtualized mesh may sit off the triangles the rays trace (the
            // BLAS keeps level 0); 0 = none, no cluster draw this frame. The shade casts the pixel's own ray over what that
            // error may show to find the traced surface and shades (and draws) from where it meets it; a ray that meets
            // none lifts the ray origins by 1.5 x that error (cluster_snap.glsl).
            float lodTolerancePx = 0.f;
            // Float-bits of the pre-exposure baked into every sceneHdr store
            // (physical camera keeps 100k lux in fp16). 0x3F800000 = legacy 1.
            uint32_t preExpBits = 0x3F800000u;
            // DISPLAY-referred solid background (the composite bypass restores
            // it verbatim) — the sky store skips the pre-exposure so sky and
            // geometry share one value domain (flags bit 10; without it any
            // DoF/bloom mixing into sky pixels is amplified 1/preExposure at
            // the bypass → white silhouette rims).
            bool bgIsSolidColor = false;
            // A ParticleField density volume is live this frame (flags bit 11).
            // Gates applyParticleFog's per-pixel march — on every scene without
            // dust the term is an early return, not merely a multiply by 1.
            bool particleDensity = false;
            // A baked splat reflection volume is live this frame (flags bit 12).
            // Gates the svLeg marches on the water and glass reflection legs.
            //
            // PRIMARY VIEW ONLY. The descriptors are world-anchored and shared
            // across views harmlessly (exactly like the density table), but the
            // FLAG is what turns the march on, and doc/vulkan_splats.md's scope
            // wall says splats are invisible to the RT sensors and that
            // secondary views skip the pass rather than paint splats into an
            // AOV nobody asked for. A sensor's water reflection suddenly showing
            // a cloud would be a silent scope change — so the caller clears this
            // for every secondary view (VulkanRenderer.cpp, addSceneDispatchPasses).
            bool splatVolume = false;
            // Probe GI is live this frame (the grid UBO's `enabled`). The shader
            // reads the UBO; this copy only picks the pipeline permutation when
            // THREEPP_VK_SHADE_SPEC_PROBE specializes the probe gate.
            bool probeGi = false;
            // This view's shadow maps are live (ShadowMode::ShadowMaps): the
            // shade's kShadowMaps permutation (constant_id 3).
            bool shadowMaps = false;
            // No rect area light and no emissive triangle in the frame: the
            // shade's kSceneBare permutation (constant_id 10), on a headless
            // canvas (see shadeKey).
            bool sceneBare = false;
            // The emitter list is one that light points are drawn over: with
            // rayRecon they are (emitter_points.comp), and the shade is its
            // kLightPoints permutation (constant_id 14).
            // 2: and it has more lamps than the light table holds.
            uint32_t lightPoints = 0u;
            // The pixel classes the scene's materials give beside the sky and the
            // plain ones (1u << kShadeClassWater, 1u << kShadeClassSpecial).
            uint32_t classes = 0u;
            // The kRayBudget* features whose knobs are on (vulkan_shared.h):
            // the shade's kRayBudget permutation (constant_id 4).
            uint32_t rayBudget = 0;
            // This dispatch feeds DLSS Ray Reconstruction: the shade's
            // kRayRecon permutation (constant_id 5), raw channels and guides.
            bool rayRecon = false;
            // A lighting view other than Final is shown (setLightingView):
            // flags bit 4. Its filter reads every pixel's diffuse irradiance,
            // so the shade skips none of it.
            bool lightingViewShown = false;
            // The shade's kGiHalf permutation (constant_id 13),
            // which shares out the rays gi_gather.comp traced this frame
            // (recordGiGather, before this dispatch) instead of gathering per
            // pixel. It reads them only with `ao` and the denoiser on. Never with
            // rayRecon.
            bool giHalf = false;
            // The fast mode's frame (setFastMode): the sky and the plain surfaces
            // are drawn by kernels that trace no ray, water whose rays meet
            // nothing by one that only casts them, and the rest (mirrors, special
            // surfaces, the other water) by the others' kFastMode permutation
            // (constant_id 15; flags bit 9 for the sort). Without the denoiser and
            // ReSTIR DI.
            bool fast = false;
            // In the fast mode, where no shadow map holds the sun's shadows: a ray
            // at every pixel finds them, ahead of the shade's kernels
            // (fast_sun.comp, fast_sun_even.comp, recorded by recordDispatch).
            bool sunRays = false;
        };
        // Dispatch the deferred shade over the render extent.
        void recordDispatch(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p);
        // What a switch changes in the frames after it. Those not given stay as the
        // last frame had them.
        struct Switch {
            std::optional<uint32_t> msaaSamples{};
            std::optional<bool>     rayRecon{};
            std::optional<bool>     giHalf{};
            std::optional<bool>     shadowMaps{};
            std::optional<bool>     fast{};
        };
        // Whether the frames after it could be drawn without waiting for a compile.
        // False: the kernels they need are compiling on worker threads, and the
        // caller keeps drawing as before. Always true where nothing compiles in the
        // background, and before the first frame, which compiles what it needs on
        // its own.
        [[nodiscard]] bool switchReady(const Switch& to);
        // The sun's fog march at half resolution with temporal accumulation
        // (fog_march.comp), for the shade dispatch `p` describes (its flags,
        // extent and frame; p.fogHalf set). Record before that dispatch, as its
        // own graph pass (Stage::FogMarch). Not without ray query.
        void recordFogMarch(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p);
        [[nodiscard]] bool fogMarchAvailable() const { return fogMarchPipe_ != VK_NULL_HANDLE; }
        // The net of light under running water (river_net.comp): the sun's rays
        // through a river's ripples, counted where they arrive, in a map that the
        // shade's submerged points look up. Its own graph pass (Stage::RiverNet),
        // ahead of every other that shades. Not without ray query.
        void recordRiverNet(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p);
        [[nodiscard]] bool riverNetAvailable() const { return riverNetPipe_ != VK_NULL_HANDLE; }
        // The diffuse GI gather at half resolution (gi_gather.comp), for the shade
        // dispatch `p` describes (its flags, extent and frame; p.giHalf set). Record before that dispatch, as its own graph pass
        // (Stage::GiGather). Its pipeline comes from switchReady or is built at the
        // first call. Not without ray query.
        void recordGiGather(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p) { recordHalfRes(cb, frame, giGather_, p); }
        [[nodiscard]] bool giGatherAvailable() const { return giGather_.mod != VK_NULL_HANDLE; }
        // The fast mode's light that no shadow map answers, at half resolution
        // (fast_light.comp, then fast_light_even.comp), for the shade dispatch `p`
        // describes (p.fast set). As recordGiGather, with Stage::FastLight.
        void recordFastLight(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p);

        // Clustered light culling: one thread per cluster cell tests every
        // light's cull sphere against the cell's view-space AABB and writes
        // the per-cell index list (cluster_build.comp). Record BEFORE the
        // shade dispatch with a compute→compute barrier between them; skip
        // when lightCount == 0 (the shade's cluster loop is count-gated).
        void recordClusterBuild(VkCommandBuffer cb, uint32_t frame,
                                uint32_t lightCount,
                                uint32_t width, uint32_t height, bool lampGrid);

        // Froxel volumetric lighting: inject (per-froxel in-scatter — RT sun
        // shafts + clustered lights, temporal EMA) + integrate (front-to-back
        // LUT), with the inject→integrate barrier inside. Record AFTER
        // recordClusterBuild's barrier (inject reads the cluster grid) and
        // BEFORE the shade dispatch, with a compute→compute barrier after
        // (the shade samples the LUT). Only when the medium is active; pass
        // froxelsActive=true to recordDispatch the same frame. inject false: no
        // lamp and no dust, the integrate pass alone (the air's sky openness).
        void recordFroxels(VkCommandBuffer cb, uint32_t frame,
                           uint32_t width, uint32_t height,
                           float volDensity, float volAniso,
                           uint32_t frameCounter,
                           float camDeltaLen, float camRotAngle,
                           uint32_t clusterLightCount, bool historyStale, bool inject);

        // Half-resolution volumetric cloud march (cloud_march.comp). One
        // dispatch over the HALF render extent that writes the cloud
        // in-scatter/transmittance image the full-res shade upsamples, with a
        // temporal reprojection EMA against the previous frame's result. Record
        // BEFORE the shade dispatch (and after the froxel barrier) with a
        // compute→compute barrier after (the shade samples cloudColor). Only
        // dispatch when clouds are enabled — off = free / image-identical.
        // width/height = the FULL render extent (the shader derives half res).
        void recordCloudMarch(VkCommandBuffer cb, uint32_t frame,
                              uint32_t width, uint32_t height, uint32_t envMipCount,
                              uint32_t frameCounter,
                              float camDeltaLen, float camRotAngle, bool historyStale, float historyCap);

        // Cloud shadow map (cloud_shadow.comp): a 512² top-down cloud
        // transmittance field regenerated each frame. Record BEFORE the froxel
        // pass (the froxel sun term samples it) and the shade, with a
        // compute→compute barrier after. Only dispatch when clouds are on.
        void recordCloudShadow(VkCommandBuffer cb, uint32_t frame, uint32_t frameCounter);

        // The cloud layer as a panorama around the camera (cloud_sky.comp), read
        // by the shade's reflections and the sky past glass. Record before the
        // shade, only when clouds are on. historyFrames: how many frames of this
        // same deck the other slot's image averages, 0 to start over.
        void recordCloudSky(VkCommandBuffer cb, uint32_t frame, uint32_t envMipCount, uint32_t frameCounter,
                            uint32_t historyFrames);

        // Half-resolution ray-traced ambient occlusion + bent normals
        // (rtao.comp). One dispatch over the HALF render extent that writes the
        // AO + bent-normal image the full-res shade upsamples for its ambient/
        // spec-occlusion + bent-normal probe/env diffuse indirect, with a
        // temporal reprojection EMA against the previous frame's result. Record
        // AFTER the probe-GI update (shares the TLAS) and BEFORE the shade
        // dispatch, with a compute→compute barrier after (the shade samples
        // rtao). Only dispatch when AO is enabled. width/height = the FULL
        // render extent (the shader derives half res).
        // lodTolPx: what the shade has (DispatchParams::lodTolerancePx): the AO rays of a pixel drawn from a cluster cut
        // start on the surface they are traced against, as the shade's do.
        void recordRtao(VkCommandBuffer cb, uint32_t frame,
                        uint32_t width, uint32_t height,
                        uint32_t frameCounter, bool cutoutTest, bool historyStale,
                        float camDeltaLen, float lodTolPx);

        // Particle billboard lighting (particle_light.comp): one thread per
        // live overlay particle evaluates the deferred light field at the
        // particle's world center (sun × RT shadow × cloud shadow, clustered
        // point/spot lights, probe/env ambient) + the camera→particle fog leg,
        // writing 2×vec4 per particle into the caller-owned output SSBO the
        // billboard vertex shader reads. Record AFTER the shade dispatch (its
        // barriers already made the TLAS/cluster/froxel/cloud/probe inputs
        // compute-visible); the caller owns the output-write → vertex-read
        // barrier. ioSet = a set of particleIoLayout() {centers, lightOut}
        // written by the caller (buffers are the caller's, fixed at creation).
        void recordParticleLight(VkCommandBuffer cb, uint32_t frame,
                                 VkDescriptorSet ioSet,
                                 uint32_t count, uint32_t centerBase,
                                 uint32_t clusterLightCount,
                                 bool froxelsActive, uint32_t envMipCount,
                                 bool shadowMaps);

        // Layout of the particle IO set (binding 0 = readonly centers SSBO,
        // binding 1 = writeonly light/fog result SSBO) — the caller allocates
        // and writes its sets from this.
        [[nodiscard]] VkDescriptorSetLayout particleIoLayout() const { return particleIoLayout_; }

        // Filter the demodulated lighting channels and COMPOSITE them into
        // sceneHdr. Two pipelines run back to back over the same descriptor set:
        //   • giFilterPipe_   — SVGF variance-guided à-trous over the demodulated
        //     diffuse GI (binding 16) + the co-filtered soft-shadow visibility
        //     ratio, then recombine blur(GI)·demodColor + directU×R̃ into sceneHdr.
        //   • reflFilterPipe_ — separable roughness-guided gloss reconstruction
        //     of the 1-mirror-ray reflection (binding 25), then recombine.
        // Both recombines carry fog extinction, MSAA coverage weighting, and
        // pre-exposure. Run AFTER recordDispatch (same descriptor set); the
        // caller inserts a compute→compute barrier between them.
        // gbufMsaaSamples/shadeBActive mirror recordDispatch: the recombine
        // weights its GI/reflection adds by the geometry coverage at MSAA
        // complex pixels (must match how the shade pass split the weights).
        // preExpBits: the recombine's sceneHdr adds bake the same
        // pre-exposure the shade stored with (0x3F800000 = 1.0f = legacy).
        // lightingView: VulkanRenderer::LightingView as an integer (0 = the
        // lit frame). 2, 4 and 7 (before spatial filtering) run a single
        // unfiltered recombine pass with no history feedback.
        void recordFilterAndComposite(VkCommandBuffer cb, uint32_t frame,
                                      uint32_t width, uint32_t height,
                                      uint32_t gbufMsaaSamples = 1,
                                      bool shadeBActive = false,
                                      uint32_t preExpBits = 0x3F800000u,
                                      uint32_t lightingView = 0u);

        // ── Render-graph declarations ────────────────────────────────────────
        // Every record* above binds this frame's shared descriptor set (the
        // particle light also its IO set as set 1). What a stage can touch is
        // what its pipeline's shaders use of that set, reflected from their
        // SPIR-V, so each stage declares exactly that — no hand-written list.
        // The barriers BETWEEN a stage's own dispatches (froxel inject →
        // integrate, the à-trous chain) stay inside the record* functions.
        enum class Stage { Shade, FilterComposite, ClusterBuild, Froxels, CloudMarch, CloudShadow, CloudSky, Rtao, ParticleLight, FogMarch, GiGather, FastLight, RiverNet, Count };
        void declare(rg::RenderGraph& graph, rg::PassBuilder& pass, Stage stage, uint32_t frame,
                     VkDescriptorSet particleIoSet = VK_NULL_HANDLE) const;

        // Builds every shade permutation in this machine's shade history (see
        // shadeHistory_) that matches this instance's module and masks and is
        // not built yet, on up to maxThreads worker threads (0: half the
        // hardware threads, or fewer when the free memory has no room for as
        // many). One the pipeline cache holds takes about a millisecond; one it
        // does not is the full compile, which otherwise the first frame that
        // needs it pays on the render thread. The cache is saved after each
        // compile but the last, which is the caller's to save. Returns how many
        // it built. Does nothing under THREEPP_VULKAN_PIPELINE_STATS, which
        // bypasses the cache.
        std::size_t prewarmPermutations(unsigned maxThreads = 0);

    private:
        VulkanContext& ctx_;
        uint32_t       framesInFlight_;

        VkSampler             gbufSampler_  = VK_NULL_HANDLE;// nearest (texelFetch ignores it)
        VkSampler             lutSampler_   = VK_NULL_HANDLE;// LINEAR clamp — froxel LUT trilinear sampling
        VkSampler             shadowSampler_ = VK_NULL_HANDLE;// shadow maps: LINEAR compare, border = nothing cast
        VkDescriptorSetLayout dsLayout_     = VK_NULL_HANDLE;
        VkPipelineLayout      pipeLayout_   = VK_NULL_HANDLE;
        // The shade is a set of specialization permutations, built on first use
        // (see shadeKey). The mask always holds the MSAA sample-count bits,
        // so the default path has one pipeline per sample count in use; the
        // THREEPP_VK_SHADE_* knobs read at construction add diagnostics to it.
        uint32_t              specMask_     = 0;    // kShadeSpecMsaa | THREEPP_VK_SHADE_SPEC_MASK
        bool                  specProbe_    = false;// THREEPP_VK_SHADE_SPEC_PROBE
        // Kept for the lazy creates: one a pixel class (kShadeClass*), the first for
        // any pixel, and the plain pixels' bounce ray (kShadeKernelTrace). Only the
        // first without ray query. The second row: the fast mode's own, for the
        // classes that have one there.
        std::array<std::array<VkShaderModule, kShadeKernelCount>, 2> shadeMods_{};
        // The key bits each module has a use for (see classKey).
        std::array<std::array<uint64_t, kShadeKernelCount>, 2> shadeKeyBits_{};
        // The row that class `cls` of a frame of `key` is drawn from.
        [[nodiscard]] uint32_t shadeRow(uint64_t key, uint32_t cls) const;
        [[nodiscard]] VkShaderModule shadeModule(uint64_t key) const;
        std::vector<std::pair<uint64_t, VkPipeline>> shadePerms_;// key -> permutation
        // The frame's key, as the kernel that shades any pixel has it.
        [[nodiscard]] uint64_t shadeKey(uint32_t flags, const DispatchParams& p) const;
        // The key of class `cls`'s kernel for a frame of `key`: without the switches
        // its module has no use for, so one of them builds only what has it.
        [[nodiscard]] uint64_t classKey(uint64_t key, uint32_t cls) const;

        // THE SHADE BY PIXEL CLASS (kShadeClass*, vulkan_shared.h): shade_sort.comp puts
        // every tile of pixels of one class on that class's list, and every other pixel
        // on its own class's, 64 together, and a kernel for the class draws the list.
        // Not at more than one sample a pixel, nor without ray query: there one kernel
        // shades them all.
        [[nodiscard]] bool sortsPixels(const DispatchParams& p) const;
        void recordSorted(VkCommandBuffer cb, uint32_t frame, const DispatchParams& p, ShadePush push);
        // The kernels a frame of `key` with these classes is drawn by, a bit each:
        // theirs, and under Ray Reconstruction the plain pixels' bounce ray.
        [[nodiscard]] static uint32_t kernelsFor(uint64_t key, uint32_t classes);
        // What to draw each of those with now. Those that must be compiled for that
        // are, side by side.
        std::array<VkPipeline, kShadeKernelCount> classPipelines(uint64_t key, uint32_t classes);
        // On a canvas that shows its frames: a class the scene has not got yet is
        // built behind them, so that the first glass or water stops nothing. One that
        // comes before its kernel is ready waits for the rest of the compile.
        void buildAhead(uint64_t key, uint32_t classes);
        // The frame's light points are drawn beside the sort, for the kernels that
        // read them.
        [[nodiscard]] bool drawsLightPoints(const DispatchParams& p) const { return p.rayRecon && p.lightPoints != 0u && sortsPixels(p); }
        VkPipeline sortPipe_  = VK_NULL_HANDLE;// shade_sort.comp
        VkPipeline lightPointsPipe_ = VK_NULL_HANDLE;// emitter_points.comp
        Buffer     sort_{};                    // its lists (shade_class.glsl's ShadeSortBuf)
        RetireBufferFn retire_;

        VkPipeline createShadePipeline(uint64_t key);
        // The create itself. It reads only the module, the layout, the masks
        // and the context's pipeline caches (internally synchronised), so
        // several threads may call it at once (prewarmPermutations does). One
        // no cache can serve is compiled into compiledCache(), and says so
        // before it starts.
        VkPipeline buildShadePipeline(uint64_t key) const;
        // The same without compiling: VK_NULL_HANDLE when no cache serves it.
        VkPipeline cachedShadePipeline(uint64_t key) const;
        // A create's bookkeeping, on the calling thread: the history line, the
        // timing line and the pipeline statistics.
        void noteShadePipeline(uint64_t key, VkPipeline perm, double ms, bool background = false);
        // Builds `keys` on up to `threads` threads and adds them. `saveEach`: the
        // cache goes to disk after every one but the last.
        void buildShadePipelines(const std::vector<uint64_t>& keys, unsigned threads, bool saveEach);
        // The kernel that shades any pixel, for a frame of `want`.
        VkPipeline resolveShadePipeline(uint64_t want);
        // The pipeline to draw class `cls` of a frame of `key` with now: its own, or
        // while a worker compiles that the closest one. None: it must be compiled here.
        VkPipeline readyShadePipeline(uint64_t key, uint32_t cls);
        // Whether something built draws class `cls` of a frame of `key`; if not, a
        // worker is on it (see switchReady).
        bool kernelReady(uint64_t key, uint32_t cls);
        [[nodiscard]] VkPipeline findShadePipeline(uint64_t key) const;
        // The built kernel closest to it that draws class `cls` of a frame of `key`.
        [[nodiscard]] VkPipeline standInShadePipeline(uint64_t key, uint32_t cls) const;
        bool compileInBackground(uint64_t key, const char* meanwhile);
        // The memory `key`'s compile may take, in MB.
        [[nodiscard]] uint32_t compileMB(uint64_t key) const;
        // The free memory has room for that beside what the worker compiles. With
        // nothing under way what a frame asks for always starts; `ahead`: none does yet.
        [[nodiscard]] bool roomToCompile(uint64_t key, bool ahead) const;
        void takeFinished();// the worker's, into shadePerms_
        void addShadePipeline(uint64_t key, VkPipeline perm);
        void reportFailed(uint64_t key, const std::exception_ptr& error);
        [[nodiscard]] bool hasFailed(uint64_t key) const;
        // shadeMods_, the half-res kernels' modules, pipeLayout_ and dsLayout_, which a background
        // compile holds too: destroyed with the last holder.
        std::shared_ptr<const void> shadeHandles_;
        std::optional<uint64_t> wantedKey_;// the last frame's
        uint32_t wantedClasses_ = 0u;      // and the classes it drew, if its pixels can be sorted
        bool water_ = false;// the last frame had an ocean (see standInShadePipeline)
        VkPipeline boundShade_ = VK_NULL_HANDLE;// dispatch A's, which B reuses
        std::vector<uint64_t> pending_;         // keys this instance gave the worker
        std::vector<uint64_t> failed_;          // failed there: built on this thread, which reports it
        // <blob stem><suffix> beside the pipeline cache; empty without one.
        std::filesystem::path shadeCacheSidecar(const char* suffix) const;
        // Every permutation this machine has built, in <blob stem>.shade_history.txt:
        // one "<module> <spec mask> <spec probe> <key>" line (module "rt" or
        // "nort", the rest hex), whatever the shader build. It outlives a
        // shader edit and a cold or compacted cache, because it records keys,
        // not what the blob holds: it is the list prewarmPermutations rebuilds
        // after the build changes. Never pruned; deleting the file forgets the
        // keys.
        struct ShadeHistoryEntry {
            bool     rt    = false;
            uint32_t mask  = 0;
            uint32_t probe = 0;
            uint64_t key   = 0;
            bool operator==(const ShadeHistoryEntry&) const = default;
        };
        bool shadeModuleRt_      = false;// shadeMods_ are the ray-query modules
        bool shadeHistoryLoaded_ = false;
        std::vector<ShadeHistoryEntry> shadeHistory_;
        void loadShadeHistory();
        void recordShadeHistory(uint64_t key);
        VkPipeline            giFilterPipe_ = VK_NULL_HANDLE;// SVGF GI + shadow-ratio filter + recombine
        VkPipeline            reflFilterPipe_ = VK_NULL_HANDLE;// reflection gloss reconstruction + recombine
        VkPipeline            clusterPipe_  = VK_NULL_HANDLE;// clustered light culling (cluster_build.comp)
        VkPipeline            froxelInjectPipe_    = VK_NULL_HANDLE;// froxel in-scatter (froxel_inject.comp)
        VkPipeline            froxelIntegratePipe_ = VK_NULL_HANDLE;// froxel LUT integrate (froxel_integrate.comp)
        VkPipeline            cloudMarchPipe_      = VK_NULL_HANDLE;// half-res cloud march (cloud_march.comp)
        VkPipeline            cloudShadowPipe_     = VK_NULL_HANDLE;// cloud shadow map (cloud_shadow.comp)
        VkPipeline            cloudSkyPipe_        = VK_NULL_HANDLE;// cloud panorama (cloud_sky.comp)
        VkPipeline            rtaoPipe_            = VK_NULL_HANDLE;// half-res ray-traced AO + bent normals (rtao.comp)
        VkPipeline            fogMarchPipe_        = VK_NULL_HANDLE;// half-res sun fog march (fog_march.comp)
        VkPipeline            riverNetPipe_        = VK_NULL_HANDLE;// river_net.comp
        Buffer                riverNet_{};                          // its map (river_net.glsl's RiverNetBuf)
        // A kernel that traces rays ahead of the shade's (gi_gather.comp and
        // fast_light.comp at half resolution, fast_sun.comp at every pixel and
        // fast_metal.comp at every pixel of a metal), or takes such rays together
        // (the fast_*_even.comp): its module, kept for the pipeline, which is
        // built on first use.
        struct RayKernel {
            const char*    name;
            uint64_t       job;// the worker's key for it
            VkShaderModule mod  = VK_NULL_HANDLE;
            VkPipeline     pipe = VK_NULL_HANDLE;
        };
        // No shade variant's key has these bits.
        RayKernel giGather_{"gi_gather", 1ull << 63u};
        RayKernel fastLight_{"fast_light", 1ull << 62u};
        RayKernel fastSun_{"fast_sun", 1ull << 61u};
        RayKernel fastLightEven_{"fast_light_even", 1ull << 58u};
        RayKernel fastSunEven_{"fast_sun_even", 1ull << 55u};
        RayKernel fastMetal_{"fast_metal", 1ull << 63u | 1u};
        RayKernel fastMetalEven_{"fast_metal_even", 1ull << 63u | 2u};
        std::array<RayKernel*, 6> fastKernels() {
            return {&fastLight_, &fastSun_, &fastLightEven_, &fastSunEven_, &fastMetal_, &fastMetalEven_};
        }
        // The pipeline is built, or takes a compile on this thread after all.
        // False while it compiles on a worker thread, which the first call starts.
        bool rayKernelReady(RayKernel& k);
        VkPipeline rayKernelPipeline(RayKernel& k);
        void recordHalfRes(VkCommandBuffer cb, uint32_t frame, RayKernel& k, const DispatchParams& p);
        // The fast mode's sun, its rays or what they come to (`k`): every pixel. The set is bound.
        void recordFastSun(VkCommandBuffer cb, RayKernel& k, const DispatchParams& p, ShadePush push);
        bool sunRaysBefore_ = false;// the last frame's dispatch A had sunRays: there is a history of them
        // What the fast mode's metals reflect, its rays or what they come to (`k`): the metals' lists where the pixels are
        // sorted, else the whole view. The set is bound.
        void recordMetal(VkCommandBuffer cb, RayKernel& k, const DispatchParams& p, ShadePush push);
        bool metalRaysBefore_ = false;// as sunRaysBefore_
        // The ShadePush the shade, the fog march and the half-res kernels push for dispatch `p`.
        [[nodiscard]] ShadePush shadePush(const DispatchParams& p) const;
        // Particle billboard lighting (particle_light.comp) — set 0 is the
        // shared deferred set, set 1 the caller's particle IO buffers.
        VkDescriptorSetLayout particleIoLayout_    = VK_NULL_HANDLE;
        VkPipelineLayout      particlePipeLayout_  = VK_NULL_HANDLE;
        VkPipeline            particleLightPipe_   = VK_NULL_HANDLE;
        VkDescriptorPool      descPool_     = VK_NULL_HANDLE;
        std::vector<VkDescriptorSet> sets_;// [framesInFlight]

        // Pool sizes derived from the descriptor-set-layout bindings in
        // createPipeline (summed per type × framesInFlight), consumed by
        // createDescriptorPool. Deriving them from the single binding table
        // means they can't desync from it — replaces the old hand-summed counts.
        std::vector<VkDescriptorPoolSize> poolSizes_;

        // Reflected bindings per Stage (see declare), from the same SPIR-V the
        // pipelines are built from.
        std::vector<SpirvBinding> refl_[static_cast<int>(Stage::Count)];

        void createPipeline();
        void createDescriptorPool();
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_DEFERRED_SHADE_HPP
