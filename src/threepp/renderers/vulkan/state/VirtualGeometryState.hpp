// VirtualGeometryState: one of the state groups VulkanRenderer::Impl inherits (VulkanCoreImpl.hpp).
// Owns virtualized geometry: the switches, the cluster pass, the builder jobs that make a static
// geometry's cluster hierarchy off the render thread, and the numbers they report.
// See ClusterPass.hpp, utils/ClusterBuilder.hpp and VulkanCoreClusters.cpp.
#ifndef THREEPP_VULKAN_STATE_VIRTUALGEOMETRYSTATE_HPP
#define THREEPP_VULKAN_STATE_VIRTUALGEOMETRYSTATE_HPP

#include "StateCommon.hpp"

#include "../ClusterPass.hpp"
#include "threepp/utils/ClusterBuilder.hpp"

#include <chrono>
#include <future>

namespace threepp::vulkan::impl {

    struct VirtualGeometryState {
        // setVirtualizedGeometry (THREEPP_VULKAN_NO_CLUSTERS=1 starts it off; the A/B lever on this branch).
        bool vgeoEnabled_ = true;
        // The error a view may show, in pixels (setVirtualizedErrorPx); 0 draws every cluster of level 0.
        float vgeoErrorPx_ = 1.0f;
        // A mesh is virtualized when its triangles x instances reach this (and it has at least 256).
        uint32_t vgeoMinTriangles_ = 20000;
        // Hierarchies built with simplification (levels above 0). Off: level 0 only, every cluster a root.
        bool vgeoSimplify_ = true;

        std::unique_ptr<vulkan::ClusterPass> clusterPass_;
        // The primary's frame has cluster work: the pass was prepared with runs, and the G-buffer pass draws them.
        bool clustersDrawThisFrame_ = false;
        // tau multiplier while the lists run out (a triangle budget), decaying back to 1.
        float vgeoTauBoost_ = 1.0f;
        // The error (pixels) the cluster cut may show this frame: what the shade lifts its ray origins by, since the
        // BLAS traces level 0 while the G-buffer shows the cut. 0 when no cluster draw happens.
        float vgeoRayLiftPx_ = 0.0f;
        uint32_t vgeoOverflowFrames_ = 0;  // frames the lists ran out, since the start
        size_t vgeoRunsLastFrame_ = 0;     // runs of records drawn from clusters, last frame

        // The disk cache of finished hierarchies (utils/ClusterBuilder.hpp: one file per content hash, builder version and
        // parameters); empty = no cache. Default: the user cache dir; THREEPP_VULKAN_CLUSTER_CACHE=<dir> moves it, =0 turns it off.
        std::string vgeoCacheDir_;

        // What a worker hands back: the hierarchy, and whether it came from the cache instead of being built.
        struct VgeoBuilt {
            cluster::Hierarchy h;
            bool fromCache = false;
        };
        // Builder jobs, one per geometry in flight. The snapshot of the arrays lives in the job's lambda.
        struct VgeoJob {
            const BufferGeometry* key = nullptr;   // the blasCache key
            std::weak_ptr<BufferGeometry> live;
            const BlasRecord* rec = nullptr;       // the record it was started for
            unsigned int geomVersion = 0;
            std::future<VgeoBuilt> result;
            std::chrono::steady_clock::time_point started;
        };
        std::vector<VgeoJob> vgeoJobs_;
        uint64_t vgeoScanSpansVersion_ = ~0ull;    // spansVersion_ at the last scan for new work
        bool vgeoRescan_ = true;
        uint32_t vgeoReady_ = 0;                   // records with a hierarchy uploaded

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
