// BlasBuildPool: device memory for the static BLASes that are built only to be
// compacted.
//
// A static BLAS is built at its full size, copied into storage of its compacted
// size, and freed (UploadState::blasCompact_). In the memory blocks shared with
// textures and vertex buffers the freed ones leave holes that little else fits
// in: some 200 MB reserved and unused after loading Bistro. Here they get blocks
// of their own, which go back to the driver once every structure in them is gone.
// A structure whose compaction is passed over stays here for as long as it lives.
#ifndef THREEPP_VULKAN_BLASBUILDPOOL_HPP
#define THREEPP_VULKAN_BLASBUILDPOOL_HPP

#include "VulkanResources.hpp"

#include <cstdint>
#include <mutex>
#include <source_location>

namespace threepp::vulkan {

    class BlasBuildPool {

    public:
        // Storage for an acceleration structure of `size` bytes, freed with
        // destroyBuffer like any other. Any thread. Takes ordinary memory when
        // the pool cannot be made or has none left.
        Buffer create(VmaAllocator alloc, VkDevice device, VkDeviceSize size,
                      std::source_location where = std::source_location::current());

        // Returns the blocks if nothing is left in them. VMA keeps one empty
        // block for as long as its pool exists, so the pool itself goes.
        void releaseIfEmpty(VmaAllocator alloc);

        // Once a frame: the same, once kIdleFrames have passed since the last
        // create. Meshes that stream in one after the other share the blocks.
        void frame(VmaAllocator alloc);

        // The blocks held now, in bytes; 0 without a pool. For the memory report.
        [[nodiscard]] VkDeviceSize reservedBytes(VmaAllocator alloc) const;

        // Teardown: every buffer made here has been destroyed.
        void destroy(VmaAllocator alloc);

    private:
        static constexpr uint32_t kIdleFrames = 60;

        void releaseLocked(VmaAllocator alloc);

        // Held across an allocation too: the render thread drops the pool while
        // workers may be about to allocate from it.
        mutable std::mutex mutex_;
        VmaPool            pool_       = VK_NULL_HANDLE;
        uint32_t           idleFrames_ = 0;
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_BLASBUILDPOOL_HPP
