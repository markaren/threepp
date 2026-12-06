// ClusterPass — virtualized geometry in the primary view's G-buffer (plans/virtualized-geometry.md).
//
// A static mesh with a cluster hierarchy (utils/ClusterBuilder.hpp, uploaded as two device buffers: the 64-byte
// cluster headers and the triangles' vertex ids) is not drawn from its index range. Each frame, for the runs of
// DrawInfo records buildIndirectDrawData hands over (records [recordFirst, recordFirst + count) all drawing one
// hierarchy):
//   1. cluster_cull.comp    one thread per (instance, cluster): keep the cluster when it is in the frustum and is
//                           the cluster of its group the view wants (error in pixels against tau);
//   2. cluster_args.comp    the visible count becomes an indirect dispatch;
//   3. cluster_expand.comp  one workgroup per visible cluster: its triangles, compacted into one triangle list per
//                           cull-mode bucket (record index + three vertex ids, 16 bytes);
//   4. cluster_finalize.comp the three counts become draw commands;
// and the G-buffer pass draws each bucket with ONE vkCmdDrawIndirect on the cluster pipeline: gbuffer_indirect.vert
// compiled with CLUSTER_MODE, which pulls the triangle from the list and then does what it always did, so ids,
// motion and materials are the standard path's by construction.
//
// Scratch (visible list, triangle lists, counters) is one set shared by the frames in flight: the render graph's
// entry barrier orders a frame's first pass after everything the queue held. What the host writes each frame (the
// runs, the view's numbers) is per frame in flight. The lists' capacities grow when a frame reports it ran out
// (counted on the device, read back by the next frame to use the slot), and the pass says so (overflowed()) so the
// caller can raise tau meanwhile.
#ifndef THREEPP_VULKAN_CLUSTER_PASS_HPP
#define THREEPP_VULKAN_CLUSTER_PASS_HPP

#include "threepp/renderers/vulkan/RenderGraph.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace threepp::vulkan {

    class VulkanContext;

    class ClusterPass {
    public:
        // Mirrors of the shaders' structs (scalar layout).
        struct Run {
            uint64_t clusterAddr;
            uint64_t indexAddr;
            uint32_t recordFirst;
            uint32_t count;
            uint32_t clusterCount;
            uint32_t workBase;
            uint32_t bucket;
            float bounds[4];// the mesh's bounding sphere in object space: centre xyz, radius (0 = unknown)
        };
        static_assert(sizeof(Run) == 56, "cluster pass Run drift");

        struct Params {
            float planes[24];// six planes: xyz normal, w constant
            float eyeK[4];   // eye, pixels per world unit at distance 1
            float lod[4];    // tau, near, orthographic, the fraction of an object's size on screen its tolerance may be
            uint32_t limits[4];// visible list capacity, triangle capacity per bucket, the tolerance's floor (float bits)
        };
        static_assert(sizeof(Params) == 144, "cluster pass Params drift");

        struct Counters {
            uint32_t visible;
            uint32_t triCount[3];
            uint32_t overflowClusters;
            uint32_t overflowTriangles;
            uint32_t pad[2];
            uint32_t expandArgs[4];
            uint32_t draws[3][4];
        };
        static_assert(sizeof(Counters) == 96, "cluster pass Counters drift");
        static constexpr VkDeviceSize kExpandArgsOffset = 32;
        static constexpr VkDeviceSize kDrawsOffset = 48;

        // What the last frame to use a slot did, read back from the device.
        struct Usage {
            uint64_t visibleClusters = 0;
            uint64_t triangles = 0;       // drawn, summed over the buckets
            uint64_t demandTriangles = 0; // asked for in the busiest bucket, drawn or not (the lists' capacity is per bucket)
            uint64_t overflowClusters = 0;
            uint64_t overflowTriangles = 0;
            uint32_t runs = 0;
            uint64_t work = 0;            // threads the cull ran
            bool valid = false;
        };

        // What the cull can address: its dispatch domain is 32 bits (the sum over the runs of instances times clusters) and
        // a visible cluster's run is packed into 22 bits of its list entry. A frame past either cannot be drawn from
        // clusters; the caller checks fits() on the runs it is about to hand over, before the records they stand for lose
        // their commands, and draws the frame the ordinary way instead (prepareFrame refuses it as well).
        [[nodiscard]] static uint64_t maxWork();
        [[nodiscard]] static uint64_t maxRuns();
        [[nodiscard]] static bool fits(uint64_t work, uint64_t runs) { return work <= maxWork() && runs <= maxRuns(); }

        ClusterPass(VulkanContext& ctx, uint32_t framesInFlight, RetireBufferFn retire);
        ~ClusterPass();
        ClusterPass(const ClusterPass&) = delete;
        ClusterPass& operator=(const ClusterPass&) = delete;

        // Post-fence, pre-record (descriptor sets of this slot are free to rewrite). `runs` need workBase not set:
        // it is filled here. `drawInfo` is the primary view's DrawInfo buffer of this slot. Returns false when there
        // is nothing to cull (no runs): record() and the draws are then skipped.
        // needTriangles / needClusters: what this frame can need at most (the lists grow to hold it before the cull runs,
        // so the frame that asks for more than the last one did is not the one that overflows), capped by the caller at
        // 8 triangles a pixel and half as many clusters as pixels; a frame that asks for more than the lists hold, or
        // for more than they can grow to, overflows and loses clusters until tau has been raised (overflowed());
        // 0 = no hint.
        bool prepareFrame(uint32_t frame, std::vector<Run>& runs, VkBuffer drawInfo, Params params,
                          uint64_t needTriangles = 0, uint64_t needClusters = 0);

        void record(VkCommandBuffer cb, uint32_t frame);
        // record()'s accesses, and what the G-buffer pass then reads.
        void declare(rg::RenderGraph& g, rg::PassBuilder& pass, uint32_t frame) const;
        void declareDraw(rg::RenderGraph& g, rg::PassBuilder& pass) const;

        // The G-buffer pass's draws: the cull-mode bucket's command (its slot of the triangle buffer: the buckets with
        // runs take consecutive slots) and where the triangle lists are.
        [[nodiscard]] VkBuffer drawBuffer() const { return counters_.handle; }
        [[nodiscard]] bool bucketHasRuns(uint32_t bucket) const { return bucketSlot_[bucket] >= 0; }
        [[nodiscard]] VkDeviceSize drawOffset(uint32_t bucket) const {
            return kDrawsOffset + VkDeviceSize(bucketSlot_[bucket] < 0 ? 0 : bucketSlot_[bucket]) * 16u;
        }
        [[nodiscard]] VkDeviceAddress triangleAddress() const { return tris_.address; }
        [[nodiscard]] uint32_t visibleCapacity() const { return visibleCap_; }
        [[nodiscard]] uint32_t triangleCapacity() const { return triCap_; }
        [[nodiscard]] bool active() const { return active_; }

        // The slot's usage as the frame that used it last left it; call post-fence, before prepareFrame (it also
        // decides whether the lists grow for this frame).
        Usage collectUsage(uint32_t frame);
        // The lists ran out on some frame since the last call: raise tau until they have grown.
        [[nodiscard]] bool overflowed() const { return overflowSeen_; }
        void clearOverflow() { overflowSeen_ = false; }
        [[nodiscard]] const Usage& lastUsage() const { return last_; }
        // A frame with no cluster work: what lastUsage() reports is zero from here until a frame that has some is read.
        void clearLastUsage() { last_ = {}; }
        [[nodiscard]] uint64_t scratchBytes() const;

    private:
        VulkanContext& ctx_;
        uint32_t framesInFlight_;
        RetireBufferFn retire_;

        struct Stage {
            VkDescriptorSetLayout dsLayout = VK_NULL_HANDLE;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            VkPipeline pipe = VK_NULL_HANDLE;
            std::vector<VkDescriptorSet> sets;// [fif]
        };
        Stage cull_, args_, expand_, finalize_;
        VkDescriptorPool pool_ = VK_NULL_HANDLE;

        std::vector<Buffer> runBufs_;    // [fif] host-mapped Run[]
        std::vector<Run*> runPtrs_;
        std::vector<Buffer> paramBufs_;  // [fif] host-mapped Params
        std::vector<Params*> paramPtrs_;
        std::vector<Buffer> readback_;   // [fif] host-visible copy of the counters
        std::vector<Usage> pending_;     // [fif] what the frame that used the slot asked for
        Buffer counters_, visible_, tris_;// device-local scratch, one set
        uint32_t visibleCap_ = 0, triCap_ = 0;
        uint32_t wantVisibleCap_ = 0, wantTriCap_ = 0;
        uint32_t runCount_ = 0, groupsX_ = 0, groupsY_ = 0;
        uint64_t totalWork_ = 0;
        uint32_t bucketRuns_ = 0;
        uint32_t triSlots_ = 1;          // cull-mode buckets the triangle buffer holds lists for
        int bucketSlot_[3] = {-1, -1, -1};// the slot each cull-mode bucket's list has this frame, or -1
        bool active_ = false;
        bool overflowSeen_ = false;
        Usage last_;

        void createStage(Stage& s, const uint32_t* spv, size_t spvBytes, uint32_t bindings, uint32_t pushBytes, const char* name);
        void allocateScratch();
    };

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_CLUSTER_PASS_HPP
