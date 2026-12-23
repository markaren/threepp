// LodFadeState: one of the state groups VulkanRenderer::Impl inherits (VulkanCoreImpl.hpp).
// Owns the dithered LOD crossfade: the per-entry fade words and the buffers the GPU producers read them from.
//
// The members, their comments and their relative order are as they were in Impl;
// Impl's methods and the VulkanCore*.cpp TUs reach them unqualified, as before.
#ifndef THREEPP_VULKAN_STATE_LODFADESTATE_HPP
#define THREEPP_VULKAN_STATE_LODFADESTATE_HPP

#include "StateCommon.hpp"

namespace threepp::vulkan::impl {

    struct LodFadeState {
        // The per-entry LOD fade words (entryLodFade_) for the GPU producers:
        // the DrawInfo flag bits and the TLAS mask of a crossfading instance.
        // Per frame-in-flight, host-mapped, re-sent when lodFadeVersion_ moved:
        // the spans whose words changed since that slot's last upload
        // (lodFadeDirty_, as motionDirty_ does for the motion matrices), whole
        // after a rebuild, a slot edit or growth. Bound by the sets
        // prepareDrawGen / prepareTlasGen rewrite every frame, so growth is a
        // plain swap.
        std::array<DescDirtyRanges, kFramesInFlight> lodFadeDirty_{};

        std::array<Buffer, kFramesInFlight> lodFadeBuffers_{};
        std::array<uint32_t, kFramesInFlight> lodFadeUploaded_{};
        std::array<size_t, kFramesInFlight> lodFadeUploadedCount_{};
        uint32_t lodFadeVersion_ = 1;

        // Dithered LOD crossfade (Mesh::setFade, InstancedMesh::setFadeAt).
        // One word per entry in the high-half layout of vulkan_shared.h
        // (kLodFade*), 0 for no fade: buildIndirectDrawData ORs it into
        // DrawInfo.flags, where gbuffer.frag dithers against it. The rest of
        // the renderer (TLAS masks, shadow-map casters, overlay occluders)
        // asks lodFadeCasts, so a crossfading pair is ONE level to them.
        // Kept beside the entries rather than in the MaterialDescs: fades
        // change every frame of a transition on scattered instances, and a
        // 4-byte word beats re-flushing 624-byte descs range by range.
        std::vector<uint32_t> entryLodFade_;
        // The fade pair (InstancedMesh::instanceFade) each entry's word was
        // packed from, bit for bit: an edit is known by its first and last row
        // only, and the rows between them that did not change are told by this
        // compare, eight bytes a row, instead of being packed again.
        // kFadePairNone: not packed yet.
        static constexpr uint64_t kFadePairNone = ~uint64_t(0);
        std::vector<uint64_t> entryFadePair_;
        // Bumped whenever an entry's lodFadeCasts flips, so the cached static
        // shadow cascades (shadowStaticHash) redraw with the other level.
        uint32_t lodFadeCastEpoch_ = 0;
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_STATE_LODFADESTATE_HPP
