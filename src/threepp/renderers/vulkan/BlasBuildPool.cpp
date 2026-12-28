#include "BlasBuildPool.hpp"

namespace threepp::vulkan {

    namespace {
        constexpr VkBufferUsageFlags kStorageUsage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }

    Buffer BlasBuildPool::create(VmaAllocator alloc, VkDevice device, VkDeviceSize size,
                                 std::source_location where) {
        std::lock_guard<std::mutex> lock(mutex_);
        idleFrames_ = 0;
        if (pool_ == VK_NULL_HANDLE) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size  = size;
            bci.usage = kStorageUsage;
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            VmaPoolCreateInfo pci{};// block size and count as the allocator's own
            if (vmaFindMemoryTypeIndexForBufferInfo(alloc, &bci, &aci, &pci.memoryTypeIndex) != VK_SUCCESS ||
                vmaCreatePool(alloc, &pci, &pool_) != VK_SUCCESS)
                pool_ = VK_NULL_HANDLE;
        }
        return createBuffer(alloc, device, size, kStorageUsage, VMA_MEMORY_USAGE_AUTO, 0, pool_, where);
    }

    void BlasBuildPool::releaseIfEmpty(VmaAllocator alloc) {
        std::lock_guard<std::mutex> lock(mutex_);
        releaseLocked(alloc);
    }

    void BlasBuildPool::frame(VmaAllocator alloc) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pool_ == VK_NULL_HANDLE || ++idleFrames_ < kIdleFrames) return;
        idleFrames_ = 0;
        releaseLocked(alloc);
    }

    VkDeviceSize BlasBuildPool::reservedBytes(VmaAllocator alloc) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pool_ == VK_NULL_HANDLE) return 0;
        VmaStatistics s{};
        vmaGetPoolStatistics(alloc, pool_, &s);
        return s.blockBytes;
    }

    void BlasBuildPool::destroy(VmaAllocator alloc) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pool_ != VK_NULL_HANDLE) vmaDestroyPool(alloc, pool_);
        pool_ = VK_NULL_HANDLE;
    }

    void BlasBuildPool::releaseLocked(VmaAllocator alloc) {
        if (pool_ == VK_NULL_HANDLE) return;
        VmaStatistics s{};
        vmaGetPoolStatistics(alloc, pool_, &s);
        if (s.allocationCount != 0) return;
        vmaDestroyPool(alloc, pool_);
        pool_ = VK_NULL_HANDLE;
    }

}// namespace threepp::vulkan
