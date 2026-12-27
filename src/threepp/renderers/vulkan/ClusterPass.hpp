// ClusterPass — virtualized geometry in the primary view's G-buffer (plans/virtualized-geometry.md).
//
// A static mesh with a cluster hierarchy (utils/ClusterBuilder.hpp, uploaded as two device buffers: the 64-byte
// cluster headers and the triangles' vertex ids) is not drawn from its index range. Each frame, for the runs of
// DrawInfo records buildIndirectDrawData hands over (records [recordFirst, recordFirst + count) all drawing one
// hierarchy):
//   1. cluster_cull.comp    one thread per (instance, cluster): keep the cluster when it is in the frustum and is
//                           the cluster of its group the view wants (error in pixels against tau);
//   2. cluster_args.comp    the visible count becomes the indirect dispatches;
//   3. cluster_chunks.comp  one workgroup per 128 visible clusters: their places in one triangle list per cull-mode bucket,
//                           and the commands that draw them;
//   4. cluster_expand.comp  one workgroup per visible cluster: its triangles, as 16-bit indices in which the triangles that
//                           share a vertex share an index (cluster_lists.glsl), 6 bytes a triangle;
// What other things hide is left out, in two phases, when the caller hands over a depth pyramid (Pyramid): the cull sets
// aside the clusters that the depth the LAST frame left hides, the G-buffer pass draws the rest, the pyramid is built anew
// from that, and recordSecond tests the ones set aside again (cluster_recheck.comp) and runs steps 2 to 4 for those that
// are not hidden after all, which a second G-buffer pass draws. The first test is a guess and costs a second draw when it
// is wrong; only the second one leaves a cluster out.
// And the G-buffer pass draws each bucket with ONE vkCmdDrawIndexedIndirectCount on the cluster pipeline:
// gbuffer_indirect.vert compiled with CLUSTER_MODE, which finds the vertex id by way of the visible list and then does what
// it always did, so ids, motion and materials are the standard path's by construction.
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

#include <array>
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
            float swayPad;  // how far, in object units, a swaying mesh leans past its rest pose (EntrySpan::swayPad)
        };
        static_assert(sizeof(Run) == 56, "cluster pass Run drift");

        // The camera a depth pyramid was drawn with (cluster_hiz.glsl). valid 0: there is none, nothing is hidden by it.
        struct HizView {
            float view[16];// world to view space
            float proj[4]; // xy: the projection's scale, zw: its offset in NDC, the jitter included
            float depth[4];// clip z = x * view z + y; z: 1 = orthographic; w: 1 = valid
            float size[4]; // level 0 in texels, levels
        };
        static_assert(sizeof(HizView) == 112, "cluster pass HizView drift");

        struct Params {
            float planes[24];// six planes: xyz normal, w constant
            float eyeK[4];   // eye, pixels per world unit at distance 1
            float lod[4];    // tau, near, orthographic, the fraction of an object's size on screen its tolerance may be
            uint32_t limits[4];// visible list capacity, 1 = every triangle has its own three vertices (the triangle view), the
                               // tolerance's floor (float bits), capacity of the list of clusters set aside
            uint32_t triCap[4];  // per cull-mode bucket: the triangles its list holds,
            uint32_t triFirst[4];// and where that list starts in the triangle buffer
            HizView hiz[2];  // the last frame's depth pyramid's camera, this frame's (prepareFrame fills them)
        };
        static_assert(sizeof(Params) == 400, "cluster pass Params drift");

        struct Counters {
            uint32_t visible;
            uint32_t triCount[3];
            uint32_t overflowClusters;
            uint32_t overflowTriangles;
            uint32_t setAside;    // clusters the last frame's depth hides
            uint32_t visibleFirst;// of `visible`, the first phase's
            uint32_t drawCount[2][3];// the commands of each phase's buckets
            uint32_t padding;     // of triCount, the places that only make a cluster's number of them even
            uint32_t unused;
            uint32_t expandArgs[4];
            uint32_t chunkArgs[4];
            uint32_t recheckArgs[4];
        };
        static_assert(sizeof(Counters) == 112, "cluster pass Counters drift");
        static constexpr VkDeviceSize kDrawCountOffset = 32;
        static constexpr VkDeviceSize kExpandArgsOffset = 64;// up to here a frame starts from 0
        static constexpr VkDeviceSize kChunkArgsOffset = 80;
        static constexpr VkDeviceSize kRecheckArgsOffset = 96;

        // The depth pyramid of the two phases (HiZPyramid), for prepareFrame.
        struct Pyramid {
            VkImageView view = VK_NULL_HANDLE;   // all its levels, GENERAL
            VkSampler sampler = VK_NULL_HANDLE;
            VkImageView standIn = VK_NULL_HANDLE;// a 1x1 image in GENERAL, bound where there is no pyramid to read yet
            HizView last{};                      // the camera it was last built with; valid 0: not built yet, or let go of
            HizView now{};                       // this frame's
            bool twoPhase = false;               // the frame is drawn in two phases, and builds the pyramid between them
        };

        // What the last frame to use a slot did, read back from the device.
        struct Usage {
            uint64_t visibleClusters = 0;
            uint64_t hiddenClusters = 0;  // in view and wanted, left out because other things hide them
            uint64_t triangles = 0;       // drawn, summed over the buckets
            double triangleLoad = 0.0;    // the fullest bucket's triangles asked for, drawn or not, against its list's capacity
            uint64_t overflowClusters = 0;
            uint64_t overflowTriangles = 0;
            uint32_t runs = 0;
            uint64_t work = 0;            // threads the cull ran
            bool valid = false;
        };

        // What the cull can address: its dispatch domain is 32 bits (the sum over the runs of instances times clusters) and
        // the run of a cluster set aside is packed into 22 bits of its list entry. A frame past either cannot be drawn from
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
        // needTriangles (per cull-mode bucket) / needClusters: what this frame can need at most (the lists grow to hold it
        // before the cull runs, so the frame that asks for more than the last one did is not the one that overflows),
        // capped by the caller at 8 triangles a pixel and half as many clusters as pixels; a frame that asks for more than
        // the lists hold, or for more than they can grow to, overflows and loses clusters until tau has been raised
        // (overflowed()); 0 = no hint. `pyramid`: the two phases; its standIn and sampler are needed on every frame.
        bool prepareFrame(uint32_t frame, std::vector<Run>& runs, VkBuffer drawInfo, Params params, const Pyramid& pyramid,
                          const std::array<uint64_t, 3>& needTriangles = {}, uint64_t needClusters = 0);
        // A frame with no cluster work.
        void skipFrame() { active_ = twoPhase_ = false; }

        void record(VkCommandBuffer cb, uint32_t frame);
        // The second phase (twoPhase()): after the pyramid has been built from the first one's depth, outside a render
        // pass. Orders itself after record() and after the draws, and what it writes before the draws that follow.
        void recordSecond(VkCommandBuffer cb, uint32_t frame);
        [[nodiscard]] bool twoPhase() const { return active_ && twoPhase_; }
        // record()'s accesses, and what the G-buffer pass then reads.
        void declare(rg::RenderGraph& g, rg::PassBuilder& pass, uint32_t frame) const;
        void declareDraw(rg::RenderGraph& g, rg::PassBuilder& pass) const;

        // The G-buffer pass's draws: a cull-mode bucket's triangles of one phase. The caller has bound the pipeline and pushed
        // visibleAddress(), the cluster vertex shader's one constant.
        [[nodiscard]] bool bucketHasRuns(uint32_t bucket) const { return (bucketRuns_ >> bucket & 1u) != 0u; }
        void draw(VkCommandBuffer cb, uint32_t bucket, bool second) const;
        [[nodiscard]] VkDeviceAddress visibleAddress() const { return visible_.address; }
        [[nodiscard]] uint32_t visibleCapacity() const { return visibleCap_; }
        [[nodiscard]] uint64_t triangleCapacity() const { return uint64_t(triCap_[0]) + triCap_[1] + triCap_[2]; }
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
        Stage cull_, recheck_, args_, chunk_, expand_;
        VkDescriptorPool pool_ = VK_NULL_HANDLE;

        std::vector<Buffer> runBufs_;    // [fif] host-mapped Run[]
        std::vector<Run*> runPtrs_;
        std::vector<Buffer> paramBufs_;  // [fif] host-mapped Params
        std::vector<Params*> paramPtrs_;
        std::vector<Buffer> readback_;   // [fif] host-visible copy of the counters
        std::vector<Usage> pending_;     // [fif] what the frame that used the slot asked for
        Buffer counters_, visible_, aside_, tris_;// device-local scratch, one set
        Buffer chunks_, commands_;                // per 128 places of the visible list: where its triangles start, its draws
        uint32_t asideCap_ = 0;
        bool twoPhase_ = false;
        uint32_t visibleCap_ = 0, wantVisibleCap_ = 0;
        // Per cull-mode bucket, 0 until it has had runs: the lists lie behind one another in the triangle buffer.
        std::array<uint32_t, 3> triCap_{}, wantTriCap_{};
        uint32_t runCount_ = 0, groupsX_ = 0, groupsY_ = 0;
        uint64_t totalWork_ = 0;
        uint32_t bucketRuns_ = 0;// bit b: cull-mode bucket b has runs this frame
        bool active_ = false;
        bool overflowSeen_ = false;
        Usage last_;

        // `buffers` storage buffers from binding 0, then the pyramid's image when it has one.
        void createStage(Stage& s, const uint32_t* spv, size_t spvBytes, uint32_t buffers, bool pyramid, uint32_t pushBytes,
                         const char* name);
        void recordDraws(VkCommandBuffer cb, uint32_t frame, uint32_t phase);
        void recordReadback(VkCommandBuffer cb, uint32_t frame);
        void allocateScratch();
    };

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_CLUSTER_PASS_HPP
