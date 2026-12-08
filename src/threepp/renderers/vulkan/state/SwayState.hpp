// SwayState: one of the state groups VulkanRenderer::Impl inherits (VulkanCoreImpl.hpp).
// Owns the swaying instanced meshes (InstancedMesh::sway, Scene::wind): which spans sway, their entries'
// inputs, the wind of this frame and the last, and what each frame slot and the TLAS were written from
// (VulkanCoreSway.cpp; SwayPass.hpp).
#ifndef THREEPP_VULKAN_STATE_SWAYSTATE_HPP
#define THREEPP_VULKAN_STATE_SWAYSTATE_HPP

#include "StateCommon.hpp"

#include "threepp/renderers/vulkan/SwayPass.hpp"

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

namespace threepp::vulkan::impl {

    struct SwayState {
        // A swaying InstancedMesh span as its entries' inputs were last written.
        // A mesh whose sway is removed stays here with nothing to lean by (its
        // TLAS rows are then written at rest) until its entries move.
        struct SwaySpan {
            uint32_t      first = 0, count = 0;
            unsigned int  instMatVersion = ~0u;
            std::array<float, 16> meshWorld{};
            InstanceSway  params{};
            float         padStrength = 0.f;// the strongest wind the bounds were widened for
            float         pad         = 0.f;// EntrySpan::swayPad
            bool          seen        = false;
        };

        // Made on first use (its rows buffer or dummy row is bound by every raster set).
        std::unique_ptr<vulkan::SwayPass> swayPass_;
        std::unordered_map<uint32_t, SwaySpan> swaySpans_;// by Mesh::id
        std::vector<vulkan::sway::Input>       swayInputs_;// the entries' inputs, in lockstep with them
        DescDirtyRanges                        swayDirty_; // what the GPU's copy of them lacks
        std::vector<uint32_t> swayBits_;                // the entries that lean
        uint64_t              swayInputsSerial_ = 1;    // bumped when an input row changes
        vulkan::sway::Globals swayGlobals_{};
        bool     swayHaveLast_ = false;                 // swayGlobals_ is the last frame's wind
        bool     swayMoving_   = false;                 // this frame's wind differs from the last's
        // Entries whose rows were written anew this frame in a blowing wind.
        std::vector<uint32_t> swayPoseBits_;
        bool                  swayPoseChanged_ = false;
        // What each slot's rows, and the TLAS, were written from (0: nothing).
        std::array<uint64_t, kFramesInFlight> swaySlotSig_{};
        uint64_t swayTlasSig_      = 0;
        uint32_t swayRowDispatch_  = 0;                 // this frame's: rows to write (0: they stand)
        uint32_t swayTlasPatch_    = 0;                 // this frame's: TLAS instances to patch
        uint32_t swayLastRowSlot_  = 0;                 // for instanceSwayCheck: the slot last written,
        uint32_t swayLastTlasSlot_ = ~0u;               // and the one the TLAS was last patched in
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_STATE_SWAYSTATE_HPP
