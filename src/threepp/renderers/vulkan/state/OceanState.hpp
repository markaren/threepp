// OceanState: one of the state groups VulkanRenderer::Impl inherits (VulkanCoreImpl.hpp).
// Owns the ocean surface bindings the shade reads: fine height and foam fields, crest foam, climate, wake and
// ripple views, and the foam detail and crest-pattern images.
//
// The members, their comments and their relative order are as they were in Impl;
// Impl's methods and the VulkanCore*.cpp TUs reach them unqualified, as before.
#ifndef THREEPP_VULKAN_STATE_OCEANSTATE_HPP
#define THREEPP_VULKAN_STATE_OCEANSTATE_HPP

#include "StateCommon.hpp"

namespace threepp::vulkan::impl {

    struct OceanState {
        // Ocean fine-cascade normal-map source (deferred shade ocean binding).
        // Default 1×1 dummy R32F, replaced with the active DisplacedMesh's
        // cascade-2 height image when one is in the scene. deferred_shade.comp
        // samples this on the ocean (transmissive DisplacedMesh) at world-space XZ via
        // finite differences to perturb the macro normal — adds sub-mesh
        // chop detail (FFT cells finer than the 1 m mesh resolves).
        Image2D oceanFineHeightDummy{};
        VkImageView oceanFineHeightView   = VK_NULL_HANDLE;// either dummy or cascade-2 view
        VkSampler   oceanFineHeightSampler = VK_NULL_HANDLE;
        float       oceanFineTileSize     = 0.f;          // 0 disables sampling in shader
        float       oceanWaveScale        = 1.f;          // its params.waveScale (the path tracer's fine slope)
        bool        oceanChopNormals      = false;        // binding 13 is a ChopMoments chain and it is on this frame
        // The middle cascade's slope moments (binding 110), or the fine dummy:
        // the shade takes from them the waves the patch mesh drops with
        // distance (ocean_seen.glsl). The tile is 0 while there are none.
        VkImageView oceanMidMomentsView    = VK_NULL_HANDLE;
        VkSampler   oceanMidMomentsSampler = VK_NULL_HANDLE;
        float       oceanMidTileSize       = 0.f;

        // A 1×1 R32F stand-in for the ocean's sampled inputs (crest foam,
        // wave climate) while no DisplacedMesh provides them.
        Image2D oceanFoamDummy{};
        // What the crest foam's texture covers of the ocean's rest coordinates
        // (m a side; DisplacedMesh::crestFoamExtent). 0 = no ocean.
        float       oceanFoamTileSize = 0.f;
        float       oceanWindTheta    = 0.f;// that ocean's params.windTheta
        float       oceanPlume        = 0.f;// the share of the deep water a fresh breaker's bubbles hide
        // Crest foam (deferred shade bindings 91 and 92): the live ocean's
        // foam texture over its rest coordinates (water::CrestFoam), or the
        // foam dummy, and the foam photograph old foam opens against, uploaded
        // the first time an ocean turns the feature on (the foam detail tile
        // stands in until then). oceanCrestFoam: on this frame, the shade's spec constant 8.
        VkImageView oceanCrestFoamView    = VK_NULL_HANDLE;
        VkSampler   oceanCrestFoamSampler = VK_NULL_HANDLE;
        bool        oceanCrestFoam        = false;
        // DisplacedMesh::Params::waveReflections on this frame (the shade's
        // spec constant 9): the water's mirror ray shades water it meets.
        bool        oceanWaveReflections  = false;
        // The wave climate (DisplacedMesh::WaveClimate; deferred binding 93):
        // the live ocean's map, or the foam dummy, with the layout it is in.
        // oceanClimate: the shade's spec constant 12, bit 0 the map is on this
        // frame, bit 1 its crest foam keeps the climate's levels.
        VkImageView   oceanClimateView    = VK_NULL_HANDLE;
        VkSampler     oceanClimateSampler = VK_NULL_HANDLE;
        VkImageLayout oceanClimateLayout  = VK_IMAGE_LAYOUT_GENERAL;
        uint32_t      oceanClimate        = 0u;
        Image2D     crestFoamPatternImage{};
        // The wake field's state images (deferred shade binding 78): the live
        // ocean's, or WakeFieldPipeline's 1x1 dummy. The shade samples it only
        // through the patch table the ocean's GeometryDesc::foamAddress names.
        VkImageView oceanWakeView = VK_NULL_HANDLE;
        // Its ripples' slopes (binding 79), or the same dummy.
        VkImageView oceanRippleView = VK_NULL_HANDLE;

        // ── The water's mirror view (no ray query; VulkanCoreMirror.cpp) ───
        // Without ray query the water's reflection ray has no scene to hit.
        // The mirror view is the primary camera reflected about the water's
        // rest plane, a G-buffer-only view (no shade, no post) rasterised
        // before the primary's shade with everything under the plane clipped
        // away; the water's reflection marches its depth. Handle in views_
        // (0 = none), the extent it was made at, its camera.
        uint32_t                           waterMirrorView_ = 0u;
        VkExtent2D                         waterMirrorExt_{0, 0};
        std::unique_ptr<PerspectiveCamera> waterMirrorCam_;
        // The plane (n, d) in the world, n up out of the water, as the
        // vertex shaders take it (RasterCameraData::clipPlane).
        float waterMirrorPlane_[4]{};
        // Deferred binding 94 (GpuWaterMirrorUbo): the mirror camera and
        // whether its G-buffer is live this frame, per frame in flight, for
        // the primary's shade; every other view's set names the all-zero one.
        using GpuWaterMirrorUbo = vulkan::impl::GpuWaterMirrorUbo;
        std::array<Buffer, kFramesInFlight> waterMirrorUbos_{};
        Buffer                              waterMirrorUboOff_{};
        // The camera the frame renders (beginDeferredFrame sets it around
        // the primary's build): addWaterMirrorPasses mirrors it.
        Camera* waterMirrorSrc_ = nullptr;

        // Tileable foam detail texture (deferred shade foam binding).
        // R = micro bubble brightness (three value-noise octaves matching the
        // old procedural micro look over a 4 m world mapping), G = ridged
        // lace/filament pattern (12 m mapping). Baked once at startup with a
        // full mip chain — replaces the per-pixel procedural noise octaves in
        // the foam shading: a sampled texture is band-limited at distance (no
        // shimmer under TAA) and 2 fetches replace ~20 hash evaluations.
        Image2D foamDetailImage{};
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_STATE_OCEANSTATE_HPP
