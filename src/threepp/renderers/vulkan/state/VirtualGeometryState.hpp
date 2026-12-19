// VirtualGeometryState: one of the state groups VulkanRenderer::Impl inherits (VulkanCoreImpl.hpp).
// Owns virtualized geometry: the switches, the cluster pass, the builder jobs that make a static
// geometry's cluster hierarchy off the render thread, and the numbers they report.
// See ClusterPass.hpp, utils/ClusterBuilder.hpp and VulkanCoreClusters.cpp.
#ifndef THREEPP_VULKAN_STATE_VIRTUALGEOMETRYSTATE_HPP
#define THREEPP_VULKAN_STATE_VIRTUALGEOMETRYSTATE_HPP

#include "StateCommon.hpp"

#include "../ClusterErrorBoost.hpp"
#include "../ClusterPass.hpp"
#include "threepp/utils/ClusterBuilder.hpp"

#include <chrono>
#include <future>

namespace threepp::vulkan::impl {

    struct VirtualGeometryState {
        // setVirtualizedGeometry.
        bool vgeoEnabled_ = true;
        // The error a view may show, in pixels (setVirtualizedErrorPx); 0 draws every cluster of level 0.
        float vgeoErrorPx_ = 1.0f;
        // A mesh is virtualized when its triangles x instances reach this (and it has at least 256).
        uint32_t vgeoMinTriangles_ = 20000;

        std::unique_ptr<vulkan::ClusterPass> clusterPass_;
        // The primary's frame has cluster work: the pass was prepared with runs, and the G-buffer pass draws them.
        bool clustersDrawThisFrame_ = false;
        // Enough clusters are in view for leaving out the hidden ones to pay for the depth pyramid and the second pass
        // (prepareClusterPass, from what the last frames asked for).
        bool vgeoTwoPhase_ = false;
        // The camera the depth pyramid (OcclusionState::occlHiz_) was last built with, and which pyramid that was
        // (HiZPyramid::generation): what the next frame's first phase tests its clusters against. depth[3] 0 = none.
        vulkan::ClusterPass::HizView vgeoHizBuilt_{};
        uint64_t vgeoHizBuiltGeneration_ = 0;
        // tau multiplier while the lists run out (a triangle budget), back down to 1 as they have room, not below the last
        // one that fitted (ClusterErrorBoost.hpp).
        vulkan::ClusterErrorBoost vgeoBoost_;
        // The error (pixels) the cluster cut may show this frame, since the BLAS traces level 0 while the G-buffer shows
        // the cut: the shade and the AO pass look for the traced surface along a pixel's own ray within what it may show
        // (cluster_snap.glsl), the overlay depth is pushed back by it. 0 when no cluster draw happens.
        float vgeoRayLiftPx_ = 0.0f;
        uint32_t vgeoOverflowFrames_ = 0;  // frames the lists ran out, since the start
        // Frames with hierarchies ready that drew the ordinary way all the same, since the start (VirtualizedStats), and
        // whether that has been said yet (once).
        uint32_t vgeoStandardFrames_ = 0;
        bool vgeoStandardSaid_ = false;
        // A frame whose cluster work passed what the cull can address (ClusterPass::fits) is built again without clusters,
        // and the frames after it up to vgeoStandardUntil_ (frameSerial_) are not tried with them. vgeoOverLimit_ is the
        // episode: said once, over when a build with clusters fits again.
        uint64_t vgeoStandardUntil_ = 0;
        bool vgeoOverLimit_ = false;
        uint32_t vgeoCeilingFallbacks_ = 0;// times it happened, since the start
        size_t vgeoRunsLastFrame_ = 0;     // runs of records drawn from clusters, last frame

        // The disk cache of finished hierarchies (utils/ClusterBuilder.hpp: one file per content hash, builder version and
        // parameters); empty = no cache. Default: the user cache dir; THREEPP_VULKAN_CLUSTER_CACHE=<dir> moves it, =0 turns it off.
        std::string vgeoCacheDir_;
        // The most the cache directory keeps (cluster::trimCache: oldest files go first); 0 = no limit.
        // THREEPP_VULKAN_CLUSTER_CACHE_MB and setVirtualizedCacheLimitMb.
        uint64_t vgeoCacheLimitBytes_ = 4ull << 30;

        // What a worker hands back: the hierarchy, whether it came from the cache instead of being built, and its cache
        // key (0 = none: no cache, or it was read from it).
        struct VgeoBuilt {
            cluster::Hierarchy h;
            bool fromCache = false;
            uint64_t key = 0;
        };
        // Builder jobs, one per geometry in flight. The snapshot of the arrays lives in the job's lambda.
        struct VgeoJob {
            const BufferGeometry* key = nullptr;   // the blasCache key
            std::weak_ptr<BufferGeometry> live;
            uint64_t recSerial = 0;                // the record it was started for (BlasRecord::serial)
            unsigned int geomVersion = 0;
            std::string cacheDir;                  // where it is to be kept once it has landed
            std::future<VgeoBuilt> result;
            std::chrono::steady_clock::time_point started;
        };
        std::vector<VgeoJob> vgeoJobs_;
        uint64_t vgeoScanSpansVersion_ = ~0ull;    // spansVersion_ at the last scan for new work
        bool vgeoRescan_ = true;
        // The frame from which a geometry that was edited may be looked at again (0 = none waits): the scan runs then.
        uint64_t vgeoRetryFrame_ = 0;
        // The draw build met a landed hierarchy its geometry has outgrown: the next pump scans, which retires it (and
        // frees its memory) and, once the geometry has been quiet, builds a new one.
        mutable bool vgeoStaleSeen_ = false;
        uint32_t vgeoReady_ = 0;                   // records with a hierarchy uploaded now (clusterState 2)

        // The disk cache is written after a hierarchy has landed (a build that went stale leaves no file), by one
        // background thread that takes what has queued up; an item with no hierarchy only trims the directory.
        struct VgeoWrite {
            std::string dir;
            uint64_t key = 0;
            std::shared_ptr<const cluster::Hierarchy> h;
        };
        std::vector<VgeoWrite> vgeoWriteQueue_;
        std::future<void> vgeoWriter_;
        std::string vgeoTrimmedDir_;               // the directory the start-up trim ran on

        struct VgeoTotals {
            uint32_t built = 0;                    // hierarchies landed
            uint32_t failed = 0;                   // refused or stale
            uint32_t cacheHits = 0;                // landed from the disk cache instead of being built
            uint64_t hierarchyBytes = 0;           // device memory the landed ones hold now
            uint64_t trianglesIndexed = 0;         // level-0 triangles they stand for
            double buildSeconds = 0.0;             // summed builder wall time
            double landSeconds = 0.0;              // upload time on the render thread
        };
        VgeoTotals vgeoTotals_;
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_STATE_VIRTUALGEOMETRYSTATE_HPP
