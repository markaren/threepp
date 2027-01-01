// DeformState: one of the state groups VulkanRenderer::Impl inherits (VulkanCoreImpl.hpp).
// Owns GPU deformation recorded into the frame: the skinning and tet-skinning pipelines and the per-frame
// deform, refit and resync queues.
//
// The members, their comments and their relative order are as they were in Impl;
// Impl's methods and the VulkanCore*.cpp TUs reach them unqualified, as before.
#ifndef THREEPP_VULKAN_STATE_DEFORMSTATE_HPP
#define THREEPP_VULKAN_STATE_DEFORMSTATE_HPP

#include "StateCommon.hpp"

namespace threepp::vulkan::impl {

    struct DeformState {
        // List of SkinnedMeshState pointers whose bones changed this frame.
        // ensureSceneBuilt populates this (uploads bone matrices to the GPU
        // buffer); the frame graph's "deform.skin" pass consumes it by recording
        // the skinning dispatch + BLAS rebuild into the frame command buffer
        // (recordSkinnedDeforms, which clears it).
        std::vector<SkinnedMeshState*> pendingSkinnedRebuilds_;

        std::vector<TetMeshState*> pendingTetRebuilds_;

        // Morphed (unskinned) meshes whose blended pose is not on the GPU yet:
        // queued by refreshMorphedBlas, uploaded and their BLASes built by
        // recordMorphUploads (the "deform.morph" pass, or at once before a
        // structural rebuild builds its TLAS). Keyed by mesh and looked up in
        // morphedMeshStates when recorded, so an entry outlives a frame that
        // never records and one whose state was pruned is skipped.
        std::vector<const Mesh*> pendingMorphUploads_;

        // GrassMesh deforms queued in ensureSceneBuilt, recorded into the frame
        // command buffer by the frame graph's "deform.grass" pass (no blocking
        // submit), which clears it — same pattern as pendingSkinnedRebuilds_.
        std::vector<std::pair<GrassMesh*, GrassMeshState*>> pendingGrassDeforms_;
        // Grass fields this frame's slot edit placed (new, or attached again):
        // their deform runs, but like every entry the structural rebuild
        // places they carry no moved bit on that frame (a moved bit is a
        // shorter history for thirty frames). Cleared with the deform queue.
        std::vector<const Mesh*> grassPlacedThisFrame_;

        // Graduated per-frame dynamic plain meshes (BlasRecord::perFrameDynamic)
        // whose attributes changed this frame — staging upload + GPU copy +
        // batched BLAS refit recorded into the frame cb by
        // recordDynamicGeomRefits, same pattern as pendingSkinnedRebuilds_.
        // Cleared there.
        std::vector<vulkan::impl::GeomRefreshOp> pendingDynamicGeomRefits_;
        // Graduated records whose first CLEAN frame follows a dirty run —
        // recordDynamicGeomRefits copies vertex→prevVertex once so their
        // motion vectors collapse back to zero (frame-cb twin of the
        // prevVertexResyncPending pass).
        std::vector<vulkan::impl::BlasRecord*> pendingDynamicPrevResyncs_;
        // The geometries whose blasCache record has a resync pending, of either
        // kind (noteResync): resyncPrevVertices goes over these and not every
        // record. By key, since a record can go while it waits.
        std::vector<const BufferGeometry*> resyncGeoms_;

        // enqueueVertexInterop has something to find: a record was made, armed
        // or disarmed, or a draw range moved, since it last looked, or a record
        // is armed (those are queued every frame).
        bool interopScanDue_ = true;

        // DisplacedMesh (FFT water) deforms queued in ensureSceneBuilt and
        // recorded into the frame command buffer by the "deform.water" pass — the
        // same no-mid-frame-submit pattern as pendingGrassDeforms_. The float
        // is the elapsed-seconds timestamp captured at stage time (drives the
        // dynamic spectrum). The old path recorded the FFT→displace→BLAS chain
        // into a one-shot and BLOCKED on its completion every frame — a full
        // CPU⇄GPU sync whose stall scaled with everything already in flight
        // (tens of ms on large scenes). CPU height-field mirrors now read the
        // readback buffers at stage time instead (one frame late).
        std::vector<std::tuple<DisplacedMesh*, DisplacedMeshState*, float>> pendingDisplacedDeforms_;
        // Where this frame's camera is (world): the ocean's patches
        // (DisplacedMesh::Lod) are laid round it. Set by scanDeformers.
        Vector3 oceanLodEye_{};
        // The water's frame in the world (the ocean mesh's +Y and +X; a Z-up
        // world turns them), for the shade's level-water tests and the plane
        // it lays the fine cascade on (GpuFogUbo::waterUp, waterX). Set by
        // scanDeformers.
        Vector3 oceanWaterUp_{0.f, 1.f, 0.f};
        Vector3 oceanWaterX_{1.f, 0.f, 0.f};
        // The same mesh's origin (its rest plane passes through it), and
        // whether the scene has a displaced water mesh at all: the water's
        // mirror view (no ray query) mirrors about that plane.
        Vector3 oceanWaterOrigin_{};
        bool    oceanPresent_ = false;
        // That ocean's shore depth (WakeFieldPipeline, its shore windows), for
        // the ground the sea wets (ocean_shore_wet.glsl). 0 without one, and for
        // a water that is not Y-up (the windows lie along world x and z).
        VkDeviceAddress oceanShoreAddr_ = 0;
        // ... and its patch mesh's table this frame (updateOceanLod), 0 before
        // the first one.
        VkDeviceAddress oceanLodAddr_ = 0;

        // ── GPU skinning compute pipeline ──────────────────────────────────
        // Replaces the cpuSkin() loop. One dispatch per skinned mesh per
        // frame when bones change, recorded into the main per-frame command
        // buffer alongside the BLAS rebuild. Frees the CPU thread from
        // the synchronous per-vertex linear-blend math + blocking BLAS
        // submit (was ~10 ms / frame on stormtrooper-density meshes).
        //
        // Pipeline + descriptor pool live in vulkan/SkinningPipeline.{hpp,cpp};
        // per-mesh descriptor sets (state->skinDescSet) live in SkinnedMeshState.
        std::unique_ptr<vulkan::SkinningPipeline> skinning_;
        // GPU tetrahedral-skinning pipeline for PhysX soft bodies (mirrors skinning_).
        std::unique_ptr<vulkan::TetSkinningPipeline> tetSkinning_;
        // SoftMesh's solver: made with the first one a scene shows.
        std::unique_ptr<vulkan::SoftMeshSolver> softMeshes_;
        struct SoftBody {
            MeshOwner             owner;
            vulkan::SoftMeshState state;
        };
        std::unordered_map<const Mesh*, std::unique_ptr<SoftBody>> softBodies_;
        // River's, likewise.
        std::unique_ptr<vulkan::RiverSolver> rivers_;
        // And Hair's.
        std::unique_ptr<vulkan::HairSolver> hairs_;

        VkDeviceSize deformHostBytes_ = 0;
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_STATE_DEFORMSTATE_HPP
