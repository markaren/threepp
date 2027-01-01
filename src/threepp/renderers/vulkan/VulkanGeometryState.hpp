// VulkanGeometryState — the per-mesh GPU state the Vulkan renderer keeps
// alongside each geometry (BLAS records, the deform-on-GPU states, the
// descriptor-table mirrors) plus the automatic-LOD machinery's job/result
// types. Split out of VulkanCoreImpl.hpp; each struct is aliased back into
// VulkanRenderer::Impl at its original spot so every reference site — Impl's
// own methods and the VulkanCore*.cpp TUs — is unchanged.
//
// Declaration order matters here: SkinnedMeshState / TetMeshState /
// MorphedMeshState / DisplacedMeshState / GrassMeshState and GeomRefreshOp all
// hold a BlasRecord, so BlasRecord stays first.

#ifndef THREEPP_VULKAN_GEOMETRY_STATE_HPP
#define THREEPP_VULKAN_GEOMETRY_STATE_HPP

#include "VulkanImplCommon.hpp"
#include "VulkanResources.hpp"
#include "SkinningPipeline.hpp"
#include "HairSolver.hpp"
#include "RiverSolver.hpp"
#include "SoftMeshSolver.hpp"
#include "TetSkinningPipeline.hpp"
#include "WakeFieldPipeline.hpp"

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/renderers/vulkan/water/OceanFFT.hpp"
#include "threepp/renderers/vulkan/water/OceanLod.hpp"
#include "threepp/textures/Texture.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace threepp::vulkan::impl {

    // The revision (BufferAttribute::revision) of each attribute a BlasRecord
    // holds a buffer for, as of its last upload: another one after an edit, and
    // after the attribute was replaced by a new one, whose own version starts
    // over at 0. 0 for an attribute the geometry does not have.
    // BlasRecord::geomVersion (all of them in one) says THAT something changed;
    // this says WHICH buffers an in-place refresh must re-upload. Filled by
    // VulkanRenderer::Impl::attrVersionsOf.
    struct AttrVersions {
        unsigned int position = 0;
        unsigned int normal = 0;
        unsigned int uv = 0;
        unsigned int uv2 = 0;
        unsigned int color = 0;
        unsigned int index = 0;
        // Which position and normal attribute they were: only an edit of the
        // same one may go up by its updateRange.
        std::uint64_t positionId = 0;
        std::uint64_t normalId = 0;
    };

    // The attributes a BLAS record and a mesh fingerprint track, as untyped
    // pointers: only `revision()` is read off them, and the typed getter returns
    // null for narrowed (compressAttributes) attributes, which would silently
    // drop their edits. This is the one list: geomVersionOf, attrVersionsOf and
    // the lean diff's cached pointers (MeshFingerprint::attrs) all read it, so
    // an attribute added here is counted by all three. A hand-kept copy of it
    // in the lean diff missed color, and later uv2 (VulkanAttributeEdit_test).
    struct GeomAttrRefs {
        const BufferAttribute* position = nullptr;
        const BufferAttribute* normal = nullptr;
        const BufferAttribute* uv = nullptr;
        const BufferAttribute* uv2 = nullptr;
        const BufferAttribute* color = nullptr;
        const BufferAttribute* index = nullptr;

        static GeomAttrRefs of(const BufferGeometry& g) {
            GeomAttrRefs r;
            r.position = g.getAttribute("position");
            r.normal = g.getAttribute("normal");
            r.uv = g.getAttribute("uv");
            r.uv2 = g.getAttribute("uv2");
            r.color = g.getAttribute("color");
            r.index = g.getIndex();
            return r;
        }

        [[nodiscard]] AttrVersions versions() const {
            AttrVersions v;
            if (position) v.position = position->revision();
            if (normal) v.normal = normal->revision();
            if (uv) v.uv = uv->revision();
            if (uv2) v.uv2 = uv2->revision();
            if (color) v.color = color->revision();
            if (index) v.index = index->revision();
            if (position) v.positionId = position->id;
            if (normal) v.normalId = normal->id;
            return v;
        }

        // All of them in one: says THAT something changed (BlasRecord::geomVersion,
        // MeshFingerprint::geomVersion). Not their sum, in which two attributes
        // that trade places, or are replaced together, could cancel out.
        [[nodiscard]] unsigned int combinedVersion() const {
            const AttrVersions v = versions();
            unsigned int h = 0;
            for (const unsigned int x : {v.position, v.normal, v.uv, v.uv2, v.color, v.index}) {
                h = (std::rotl(h, 13) ^ x) * 0x9E3779B1u;
            }
            return h;
        }
    };

    // The material maps a mesh fingerprint compares: a swap of any of them is
    // STRUCTURAL. Held as shared_ptr, not raw pointers, so the comparison
    // cannot be fooled by an allocator recycling a freed Texture's address for
    // a new one: the held pointer keeps the previous Texture alive, and ==
    // compares get(). Filled by VulkanRenderer::Impl::texSetOf. (occlusion was
    // once missing: an aoMap swap neither rebuilt nor got this protection, and
    // its dead predecessor's address could hit a stale textureCache slot.)
    struct MaterialTexSet {
        std::shared_ptr<Texture> albedo;
        std::shared_ptr<Texture> roughness;
        std::shared_ptr<Texture> metalness;
        std::shared_ptr<Texture> normal;
        std::shared_ptr<Texture> transmission;
        std::shared_ptr<Texture> clearcoat;
        std::shared_ptr<Texture> clearcoatRoughness;
        std::shared_ptr<Texture> emissive;
        std::shared_ptr<Texture> occlusion;
        std::shared_ptr<Texture> alpha;

        bool operator==(const MaterialTexSet&) const = default;
    };

    // Per-geometry BLAS + the buffers that back its build inputs. Vertex /
    // index / normal / uv buffers are kept alive past the build so the
    // ray-query hit fetches (hit_fetch.glsl) read them via buffer-reference
    // pointers. `uv.handle == VK_NULL_HANDLE` for geometries without a UV
    // attribute; the matching GeometryDesc.uvAddress is then 0 and a hit
    // treats the surface as untextured.
    struct BlasRecord {
        // Unique to this record, and never reused (its address is: a replaced record's successor often takes the same
        // place): what a cluster hierarchy built for it checks when it lands.
        uint64_t serial = nextSerial();
        static uint64_t nextSerial() {
            static std::atomic<uint64_t> next{0};
            return ++next;
        }
        VkAccelerationStructureKHR as = VK_NULL_HANDLE;
        Buffer storage;
        Buffer vertex;
        Buffer index;// .handle == VK_NULL_HANDLE for non-indexed geometry
        // Ray-tracing proxy topology (DisplacedMesh::rtProxyCells): when set,
        // the acceleration structure is built and refit over THESE uint32
        // indices, a coarser grid over the same vertex buffer, and every ray
        // hit's GeometryDesc names them (gl_PrimitiveID resolves against the
        // array the AS was built from). The raster keeps `index`.
        Buffer   rtIndex;
        uint32_t rtIndexCount = 0;
        uint32_t vertexCount = 0;
        uint32_t indexCount  = 0;
        // .handle == VK_NULL_HANDLE for a static geometry without usable normals.
        Buffer normal;
        // Built without normals (none, or not one a vertex): the mesh is shaded
        // by the normals of its triangles. A record whose normals the device
        // writes has the buffer all the same, zeros where the geometry gave none.
        bool flatNormals = false;
        Buffer uv;   // .handle == VK_NULL_HANDLE if geometry has no "uv"
        // Second UV set ("uv2", glTF TEXCOORD_1), tightly-packed float, read
        // by the G-buffer's aoMap lookup only (DrawInfo::uv2Addr). .handle ==
        // VK_NULL_HANDLE when the geometry has no "uv2".
        Buffer uv2;
        // Per-vertex RGB color (BufferGeometry "color" attribute, itemSize 3).
        // .handle == VK_NULL_HANDLE when the geometry has no usable "color".
        // Surfaced to the raster via DrawInfo::colorAddr, gated on the
        // material's vertexColors flag at fill time (GeometryDesc keeps that
        // decision as kGeomFlagVertexColor).
        Buffer color;
        // Which of the optional attribute buffers hold PACKED data instead
        // of tightly-packed float, and whether the index buffer is uint16:
        // kPacked* (shaders/vulkan_shared.h; normal oct-snorm16x2, uv
        // unorm16x2, color unorm8x4, each 4 B/vertex). Set by buildBlasFor
        // for static geometry only; deforming records (skinned / tet /
        // displaced / grass / morphed) stay float because their compute
        // passes rewrite these buffers every frame. Mirrored to
        // GeometryDesc::flags (shifted, see kGeomFlagPackedShift) and
        // DrawInfoGpu::packedAttrs; shaders branch per fetch.
        uint32_t packedMask = 0;
        // An ocean's whose uv buffer holds where its water lies (kDrawRestUv; syncOceanCrestFoam).
        bool restUv = false;
        // True for FFT-displaced ocean meshes — gates world-space foam +
        // thin-shell water shading downstream (surfaced to the shaders via
        // GeometryDesc::foamAddress, now a 0/1 flag). Replaces a per-vertex
        // foam buffer that used to live on the BLAS but was never read for
        // its contents — only its non-null address served as this marker.
        bool isOceanSurface = false;
        // An ocean with a wake field: the device address of its patch table
        // (WakeFieldPipeline::State::tableAddress), which is what
        // GeometryDesc::foamAddress then carries in place of the bare 1.
        VkDeviceAddress oceanWakeTable = 0;
        // Previous-frame vertex positions, allocated for the records that are
        // rewritten every frame (skinned, displaced, tet, grass, morphed,
        // interop) and for a static one from its first in-place edit on
        // (ensurePrevVertex). Used by the hybrid raster prepass to compute
        // per-vertex motion vectors (skinned/displaced surfaces deform
        // each frame; the rigid-body motionMat alone produces zero motion
        // and ghosts under TAA + the deferred shade's temporal
        // accumulation). A record without one is drawn with .vertex as its
        // previous positions too, so its motion is its transform's alone.
        Buffer prevVertex;
        VkDeviceAddress address = 0;
        // Liveness tag: detects dangling-pointer reuse when a BufferGeometry
        // is destroyed (model unloaded) and the C++ allocator hands the
        // same address to a different geometry. Pruned in ensureSceneBuilt.
        std::weak_ptr<BufferGeometry> liveCheck;
        // Attribute-version snapshot at build time. When the user mutates
        // vertex data in-place and calls needsUpdate(), the composite
        // version changes and the BLAS is refreshed (in-place rebuild if
        // counts match, full evict+rebuild if topology changed).
        unsigned int geomVersion = 0;
        // The material displacementMap this record's positions were displaced
        // by (Impl::DisplacementSpec::signature; 0 = the geometry's own
        // positions), and the object-space box those positions span, which
        // every bounds reader takes in place of the geometry's own
        // (Impl::boundsOf).
        uint64_t dispSig = 0;
        float    dispMin[3] = {0.f, 0.f, 0.f};
        float    dispMax[3] = {0.f, 0.f, 0.f};
        // Per-attribute versions behind geomVersion, stamped wherever it is.
        // Every upload compares against these: positions and normals feed the
        // BLAS, but a refresh that left uv, color or index out (they froze at
        // the first upload) also left the raster and ray hits reading the old
        // values while geomVersion said the record was current.
        AttrVersions attrVersions{};
        // BufferGeometry::drawRange snapshot, compared every frame by the
        // enqueue loop in ensureSceneBuilt. drawRange is not covered by any
        // BufferAttribute version, so without this the DrawInfo skip
        // signature would reuse commands built for a stale range.
        // Initialised to BufferGeometry's own default so an ordinary mesh
        // never takes the bump. (int, not uint: DrawRange members are int.)
        int lastDrawStart = 0;
        int lastDrawCount = std::numeric_limits<int>::max() / 2;
        // The primitive count the current AS was last built with. MODE_UPDATE
        // is only legal against an identical count, so a drawRange change
        // forces MODE_BUILD — the AS was sized for full capacity, which the
        // spec allows to be built with any smaller count.
        uint32_t blasBuiltPrims = 0;
        // The flags of that build. An update must carry its source build's
        // flags, and a record can change its preferred flags across paths
        // (interop wants PREFER_FAST_BUILD, the CPU routes FAST_TRACE) — a
        // mismatch forces MODE_BUILD to re-establish the lineage.
        VkBuildAccelerationStructureFlagsKHR blasBuiltFlags = 0;
        // `as` lives in storage of its compacted size (a static record, see
        // buildBlasFor). Too small for any rebuild: a compacted record that
        // turns dynamic is reallocated first (refreshGeomBlasBatch).
        bool compacted = false;
        // `storage` was sized for the max of BOTH flag lineages
        // (PREFER_FAST_TRACE and PREFER_FAST_BUILD size queries), so a
        // per-frame interop rebuild may legally take FAST_BUILD. Set by
        // buildBlasFor for interop-marked geometries only — the lineages
        // are different BVH formats with different footprints, and
        // building the one the storage was not sized for overruns the
        // structure (see recordDynamicGeomRefits). enableVertexInterop
        // consults it to decide whether an already-unpacked record still
        // needs the drain + rebuild that re-sizes the storage.
        bool storageFitsFastBuild = false;
        // The refit's live FAST_BUILD fits-check failed once and said so on
        // stderr; don't repeat it every frame (recordDynamicGeomRefits).
        bool fastBuildDeniedWarned = false;
        // Persistent scratch buffer for per-frame refit. Sized to
        // buildScratchSize on first use (which is always >= updateScratchSize),
        // reused every frame to avoid the create+destroy pair that once
        // dominated the refresh's cost. Empty until the first
        // refreshGeomBlasBatch; cleaned up in deinit / prune paths.
        Buffer blasScratch{};
        VkDeviceSize blasScratchSize = 0;
        // Per-frame BLAS-refit state — same pattern as SkinnedMeshState /
        // DisplacedMeshState. refreshGeomBlas refits via MODE_UPDATE for 63
        // of every 64 frames; the periodic full rebuild keeps the BVH
        // balanced under sustained geometry mutation (PhysX soft bodies).
        uint32_t blasRefitCounter = 0;
        static constexpr uint32_t kBlasFullRebuildInterval = 64;
        // Position-buffer byte size, captured at build, for the prevVertex
        // re-sync copy below.
        VkDeviceSize vbBytes = 0;
        // Set when refreshGeomBlasBatch snapshots OLD positions into
        // prevVertex on an in-place vertex update. The change frame
        // correctly reports old→new motion; the NEXT clean frame we re-sync
        // prevVertex := vertex so a now-static re-rolled mesh returns to
        // prevVertex == vertex (zero motion), matching initial-build
        // geometry. Without this, prevVertex stays frozen at the pre-update
        // positions and the mesh emits a constant bogus per-vertex motion
        // vector every frame → persistent denoiser/TAA history rejection
        // (runtime-updated geometry stays noisy / visibly shakes).
        bool prevVertexResyncPending = false;

        // ── Virtualized geometry (ClusterPass, utils/ClusterBuilder.hpp) ─────
        // The cluster hierarchy of this static geometry, built off the render
        // thread from the host arrays the record was built from and uploaded
        // when ready: the 64-byte cluster headers and the triangles' vertex
        // ids in cluster order (a copy: the index buffer above is the BLAS's
        // and the hit fetch's). A mesh draws from them in the primary view
        // while clusterState is 2 and clusterGeomVersion is the record's.
        // 0 not decided, 1 build in flight, 2 ready, 3 refused for good.
        Buffer       clusterHeaders;
        Buffer       clusterIndices;
        uint32_t     clusterCount = 0;
        uint32_t     clusterLod0 = 0;
        uint32_t     clusterTriangles = 0;
        uint32_t     clusterInputTriangles = 0;// the geometry's own triangles (level 0)
        uint64_t     clusterBytes = 0;// device memory of the two buffers while the hierarchy is counted (state 2)
        float        clusterBounds[4] = {0.f, 0.f, 0.f, 0.f};// the mesh's bounding sphere in object space: centre xyz, radius
        uint8_t      clusterState = 0;
        unsigned int clusterGeomVersion = 0;
        // Edits that outran a build: a hierarchy that landed stale or was dropped counts one, a fresh landing takes one
        // back, and the next build waits (kSettleFrames << count) frames from the one that found out. A geometry
        // that is still being edited waits anyway (lastDirtyFrame, below).
        uint8_t      clusterStale = 0;
        uint64_t     clusterNotBefore = 0;// frameSerial_

        // ── Per-frame dynamic residency (graduated CPU deformers) ───
        // A plain mesh whose attributes are rewritten + needsUpdate()ed
        // EVERY frame (Flock's merged bird mesh, CPU trails) used to pay
        // the occasional-edit price every frame: one device-wide drain
        // plus two submit+wait one-shots (refreshGeomBlasBatch). After
        // kDynamicGraduationStreak consecutive dirty frames the record
        // graduates to the residency the skinned/displaced/grass
        // deformers already have — staging upload + GPU copy + BLAS
        // refit recorded into the frame command buffer, zero drains
        // (recordDynamicGeomRefits). Graduation is one-way for the
        // record's lifetime; a topology change destroys the record and
        // its replacement starts cold.
        uint64_t lastDirtyFrame = 0;// frameSerial_ of the latest geom-dirty frame
        uint32_t dirtyStreak = 0;   // consecutive dirty frames ending at lastDirtyFrame
        bool perFrameDynamic = false;
        static constexpr uint32_t kDynamicGraduationStreak = 3;
        // Host-visible staging for the graduated path: kFramesInFlight
        // slots of dynStagingSlotBytes (positions then normals, in the
        // buffer's own — possibly packed — format). Slot `currentFrame`
        // is written on the CPU at record time, i.e. past that slot's
        // fence wait, so the write can never race the GPU copy a still-
        // in-flight frame issued from the same slot.
        Buffer dynStaging{};
        VkDeviceSize dynStagingSlotBytes = 0;
        // The graduated path snapshots vertex→prevVertex on every dirty
        // frame; the first CLEAN frame afterwards re-syncs prevVertex to
        // the settled positions (same shake-forever failure mode as
        // prevVertexResyncPending above) — recorded into the frame cb,
        // never through the draining host-side resync pass.
        bool dynPrevResyncPending = false;

        // ── Zero-copy vertex interop (enableVertexInterop) ──────────
        // A foreign device producer (CUDA: Warp, PhysX, torch) fills these
        // EXPORTED allocations, and recordDynamicGeomRefits copies them into
        // rec.vertex / rec.normal at head of frame.
        //
        // The copy is the design — ParticleField F6's shape
        // rather than the soft-body swap's. `vertex` has seven consumers,
        // five of them by DEVICE ADDRESS (the bindless raster pull's
        // DrawInfo::posAddr, the BLAS build/refit input, GeometryDesc::
        // vertexAddress in the ray-query hits and lidar's closest-hit, the prev-frame
        // fallbacks) — and createExternalBuffer allocates its dedicated
        // memory WITHOUT VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, so an
        // exported buffer can never carry one. Substituting the export FOR
        // rec.vertex is therefore not merely awkward, it is invalid. The
        // export stays a STORAGE|TRANSFER_SRC copy source that nothing binds,
        // exactly as ParticleFieldPass::kExternalPositionUsage argues, and
        // every downstream address keeps pointing at the same VMA allocation
        // it always did. Cost: one device→device copy per attribute per frame.
        //
        // Second, independent reason to prefer the copy here: under the swap
        // the foreign write would land in a buffer a BLAS BUILD reads, where a
        // torn or non-finite read is VK_ERROR_DEVICE_LOST rather than one
        // blended sim step.
        vulkan::ExternalBuffer posExt{};// positions  — sized to vertex.size
        vulkan::ExternalBuffer nrmExt{};// normals    — sized to normal.size
        // The producer's synchronous device write, invoked once per frame
        // post-fence / pre-record in recordDynamicGeomRefits (the same
        // contract as TetMeshState::tetPosExternalCopy and ParticleField's
        // deviceCopy: it MUST have completed when it returns).
        std::function<void()> externalCopy;
        bool interop = false;
        // An interop record whose producer is the renderer's own pass (a GridLiquid's surface mesh, marked by its
        // userData "threepp.gpuSurface"): it writes vertex/normal by address before the per-frame rebuild, so there
        // are no exports, no copy into them and no sanitize. Stamped by buildBlasFor from gpuSurfaceGeoms_.
        bool interopInternal = false;
        // The producer declared (enableVertexInterop stableCorrespondence =
        // false) that vertex id i is NOT the same surface point from frame to
        // frame — a re-triangulated soup (marching cubes: one changed cell
        // shifts every later slot), not a deforming fixed-topology mesh. Then
        // prevVertex (indexed by vertex id) can't track a stable world point
        // and per-vertex motion is noise, so the motion-vector consumers are
        // pointed at the current buffer instead and the geometry reprojects
        // as world-static — the same treatment (and rationale) as the ocean's
        // adaptive warp; see the DrawInfo::prevPosAddr selection in the draw
        // build. The per-frame vertex→prevVertex snapshot is skipped as dead
        // work.
        bool interopWorldStatic = false;
        // W4: run the GPU sanitize dispatch over posExt before the copy into
        // rec.vertex. The CPU finiteness scan that guards every other BLAS
        // build path reads the host attribute array, which under interop is
        // stale or empty — this is its replacement, and it is ON by default
        // because a non-finite position reaching a BLAS build is a device
        // reset, not a warning. Producers that have earned the trust can turn
        // it off for the dispatch back.
        bool interopValidate = true;
        // Descriptor set naming posExt for that dispatch (one per record,
        // allocated from VertexSanitizePipeline's pool at enable time).
        VkDescriptorSet sanitizeDS = VK_NULL_HANDLE;
    };


    // The mesh a per-mesh deform state below belongs to. Those maps are keyed
    // by the mesh's ADDRESS and their liveCheck follows the GEOMETRY, which a
    // clone shares with its template: a freed clone's state (megabytes of
    // buffers and a BLAS) used to live on until the template's geometry died,
    // and a new mesh the allocator put at the dead one's address adopted it.
    // With the mesh shared-owned (Mesh::create, every Python mesh) the
    // structural rebuild's prune frees the state with the mesh; a mesh the
    // caller owns some other way has no weak reference to take, and its state
    // goes with the geometry as before.
    struct MeshOwner {
        std::weak_ptr<const Object3D> ref;
        bool tracked = false;

        void bind(const Object3D& mesh) {
            ref     = mesh.weak_from_this();
            tracked = !ref.expired();
        }
        [[nodiscard]] bool gone() const { return tracked && ref.expired(); }
    };

    // Per-SkinnedMesh deformed-geometry BLAS. Unlike static meshes, skinned
    // meshes can't share BLAS even when they share BufferGeometry — each
    // instance has its own pose. Vertex/normal buffers are overwritten with
    // GPU-skinned (and morphed) positions/normals each frame the bones or the
    // morph weights change; the BLAS is then rebuilt in-place against the
    // same AS handle (and storage) so its address — and the TLAS reference
    // to it — remain valid. prevBoneMats, prevBindInverse and prevInfluences
    // are the dirty-detection keys (memcmp against the current
    // Skeleton::boneMatrices, SkinnedMesh::bindMatrixInverse and
    // morphTargetInfluences).
    struct SkinnedMeshState {
        std::unique_ptr<BlasRecord> blas;
        std::vector<float> prevBoneMats;
        std::array<float, 16> prevBindInverse{};
        std::weak_ptr<BufferGeometry> liveCheck;
        MeshOwner owner;// the mesh itself (see MeshOwner)

        // GPU skinning input buffers — populated once at ensureSkinnedBlas
        // time and reused every frame. Output is the BLAS's own vertex /
        // normal buffer (overwritten by the compute dispatch).
        Buffer baseVertex   {};// vec3<float>, count = vertexCount
        Buffer baseNormal   {};// vec3<float>, count = vertexCount
        Buffer skinIndex    {};// vec4<float>, count = vertexCount
        Buffer skinWeight   {};// vec4<float>, count = vertexCount
        // Bone matrices buffer layout: [bindMatrix, bindMatrixInverse,
        // bones[0]...bones[N-1]] as mat4s. Host-visible so the per-frame
        // upload is a small memcpy. bindMatrix is written once at
        // allocation; bindMatrixInverse and the bones[..] portion are
        // rewritten every frame.
        //
        // A RING, not one buffer, and that is the whole fix for skinned
        // animation juddering on Vulkan while GL ran smooth at the same 60
        // FPS: the memcpy happens in ensureSceneBuilt, which runs BEFORE
        // renderFrame waits on this frame's fence, so a single buffer gets
        // overwritten while an earlier frame's skinning dispatch is still
        // reading it — that frame skins with the wrong pose and the motion
        // shows one pose twice, then jumps. refreshSkinnedBlas advances
        // boneSlot once per frame and writes only that slot;
        // recordSkinnedDeforms dispatches with the matching descriptor set.
        // See SkinningPipeline::kBoneSlots for why it is +1 deep.
        static constexpr uint32_t kBoneSlots = vulkan::SkinningPipeline::kBoneSlots;
        static_assert(kBoneSlots >= kFramesInFlight + 1,
                      "bone-matrix ring must cover all in-flight frames plus the one being recorded");
        std::array<Buffer, kBoneSlots> boneMatrices {};
        uint32_t boneSlot = 0;// slot written this frame (advanced by refreshSkinnedBlas)

        // Morph targets, blended before the skin in bind space (skinning.comp,
        // three.js's order). Empty for a mesh without them: its sets then
        // name SkinningPipeline::placeholderBuffer and every dispatch pushes
        // morphActiveCount = 0.
        //
        // morphDelta: each target's relative deltas over the vertex range it
        // touches, six floats per vertex (position xyz, normal xyz),
        // device-local, uploaded once. morphRanges[t] places target t in it
        // (`base` in units of six floats; lo == hi for a target that moves
        // nothing, which is never listed).
        struct MorphRange {
            uint32_t base = 0, lo = 0, hi = 0;
        };
        Buffer morphDelta {};
        std::vector<MorphRange> morphRanges;
        // The targets whose weight is non-zero this frame, one uvec4 each
        // (base, lo, hi, weight bits), written by refreshSkinnedBlas into the
        // slot the bone matrices go to, for the same reason the bone matrices
        // are a ring. morphActiveCount is what it wrote there.
        std::array<Buffer, kBoneSlots> morphActive {};
        uint32_t morphActiveCount = 0;
        // The dirty-detection key for the weights (memcmp against the mesh's
        // morphTargetInfluences), as prevBoneMats is for the pose.
        std::vector<float> prevInfluences;
        // Set by refreshSkinnedBlas. recordSkinnedDeforms snapshots
        // vertex -> prevVertex only on frames the pose changed, so on the
        // first still frame prevVertex still holds the pose before the last
        // step and the per-vertex motion of that step would persist until the
        // next move. The deformer scan queues one vertex -> prevVertex copy
        // (pendingDynamicPrevResyncs_) on that first clean frame and clears
        // this.
        bool prevResyncPending = false;
        uint32_t vertexCount    = 0;
        uint32_t boneCount      = 0;
        uint32_t primitiveCount = 0;// for per-frame BLAS rebuild
        bool     indexed        = false;
        // Per-mesh descriptor sets wiring all of the above + the BLAS
        // output buffers into the skinning pipeline's set 0. One per ring
        // slot; identical except for binding 4, the bone-matrix buffer.
        std::array<VkDescriptorSet, kBoneSlots> skinDescSet {};
        // Persistent scratch buffer for BLAS rebuild. Sized at the
        // first ensureSkinnedBlas, reused every frame. Avoids per-frame
        // alloc/free that was the original oneshot cost.
        Buffer blasScratch {};
        VkDeviceSize blasScratchSize = 0;
        // Per-frame BLAS-refit state. Same pattern as DisplacedMeshState:
        // initial AS is BUILD (buildBlasFor) with ALLOW_UPDATE, then per-
        // frame refits via MODE_UPDATE for 63 of every 64 frames. Periodic
        // full rebuild keeps the BVH quality from drifting under large
        // articulated pose changes. Skinned-mesh vertex movement is
        // typically larger frame-to-frame than ocean displacement, so the
        // periodic rebuild matters more here.
        uint32_t blasRefitCounter = 0;
        static constexpr uint32_t kBlasFullRebuildInterval = 64;
    };

    // Per-Mesh tet-skinned (PhysX soft body) deformed BLAS. Like SkinnedMesh,
    // each body has its own pose so it can't share a BLAS. The static tet
    // bindings (tetIndex/tetWeight/restInv*) + rest normals are uploaded once;
    // the per-frame collision-tet positions are re-uploaded from the soft body's
    // tet texture each frame, then tet_skinning.comp blends the full-res visual
    // into the BLAS vertex/normal buffers and the BLAS is refit in place.
    struct TetMeshState {
        std::unique_ptr<BlasRecord> blas;
        std::weak_ptr<BufferGeometry> liveCheck;
        MeshOwner owner;// the mesh itself (see MeshOwner)
        // Static per-vertex inputs (uploaded once at ensureTetBlas).
        Buffer tetIndex   {};// vec4<float> — 4 tet-vertex indices
        Buffer tetWeight  {};// vec4<float> — barycentric weights
        Buffer baseNormal {};// vec3<float> — rest normals
        Buffer restInv0   {};// vec3<float> — baked Dr^-1 column 0
        Buffer restInv1   {};// vec3<float> — baked Dr^-1 column 1
        Buffer restInv2   {};// vec3<float> — baked Dr^-1 column 2
        // Per-frame collision-tet world positions (vec4/texel), re-uploaded each
        // frame from the soft body's tet texture image. Ring-buffered (one
        // buffer + descriptor set per slot): the host write in refreshTetBlas
        // happens before renderFrame's fence wait, so kFramesInFlight prior
        // frames may still be reading — a single buffer would get overwritten
        // mid-flight and consecutive displayed frames would skin with the same
        // physics state (duplicate-then-skip judder). refreshTetBlas advances
        // tetPosSlot once per frame; recordTetDeforms dispatches with that
        // slot's descriptor set.
        static constexpr uint32_t kTetPosSlots = vulkan::TetSkinningPipeline::kPosSlots;
        static_assert(kTetPosSlots >= kFramesInFlight + 1,
                      "tetPos ring must cover all in-flight frames plus the one being recorded");
        std::array<Buffer, kTetPosSlots> tetPos {};
        uint32_t tetPosSlot = 0;// slot written this frame (advanced by refreshTetBlas)
        VkDeviceSize tetPosBytes = 0;
        // Zero-copy interop (enableSoftBodyInterop): when tetPosExt holds a
        // buffer, it replaces the tetPos ring as the shader's binding-6 source
        // (rewritten in every slot's set) and tetPosExternalCopy (a CUDA
        // device→device copy registered by the PhysX glue) replaces the CPU
        // upload in refreshTetBlas.
        vulkan::ExternalBuffer tetPosExt {};
        std::function<void()>  tetPosExternalCopy;
        uint32_t vertexCount    = 0;
        uint32_t primitiveCount = 0;
        bool     indexed        = false;
        std::array<VkDescriptorSet, kTetPosSlots> tetDescSet {};
        // A SoftMesh: its solver's state (DeformState::softBodies_ has it: a body
        // that is cut outgrows its geometry, and this with it, and goes on
        // moving). It writes blas->vertex and ->normal itself (SoftMeshSolver),
        // and none of the tet inputs above exist.
        vulkan::SoftMeshState* soft = nullptr;
        // What a blade laid bare of it (softmesh::Inside), a mesh of its own:
        // the body, whose solver writes this one's buffers too.
        const Mesh* insideOf = nullptr;
        uint32_t softVersion = 0;// the surface the index, uv and color buffers have
        std::array<Buffer, kTetPosSlots> surface {};// a changed one, on its way there
        uint32_t surfaceSlot = 0;
        bool     surfaceDue = false;
        // A River: the same, and blas->uv and ->uv2 besides (RiverSolver).
        std::unique_ptr<vulkan::RiverState> river;
        uint32_t stillFrames = 0;// in a row that a River was not asked to run
        // Hair: its strands' ribbons, in blas->vertex and ->normal (HairSolver).
        std::unique_ptr<vulkan::HairState> hair;
        Buffer blasScratch {};
        VkDeviceSize blasScratchSize = 0;
        uint32_t blasRefitCounter = 0;
        static constexpr uint32_t kBlasFullRebuildInterval = 64;
    };

    // Per-Mesh morphed-geometry BLAS. Two meshes sharing the same
    // BufferGeometry can have different morphTargetInfluences, so each
    // morphed mesh gets its own BLAS (same principle as SkinnedMesh).
    // prevInfluences is the dirty-detection key (memcmp).
    struct MorphedMeshState {
        std::unique_ptr<BlasRecord> blas;
        std::vector<float> prevInfluences;
        std::vector<float> blendedPositions;
        std::vector<float> blendedNormals;
        std::weak_ptr<BufferGeometry> liveCheck;
        MeshOwner owner;// the mesh itself (see MeshOwner)
    };

    // Per-DisplacedMesh: BLAS (rebuilt-in-place each frame, same scheme as
    // SkinnedMesh) plus up to three FFT cascades (Phillips/Dynamic/IFFT
    // per cascade). The water_displace.comp pass reads the spatial-domain
    // output images of all enabled cascades and writes positions+normals
    // into the BLAS vertex/normal buffers. Cascades cover disjoint k-bands
    // (band-passed via Phillips kMin/kMax) so the surface gains real
    // multi-scale wave detail without double-counting energy.
    struct DisplacedMeshState {
        std::unique_ptr<BlasRecord> blas;
        struct Cascade {
            std::unique_ptr<water::PhillipsSpectrum> phillips;
            std::unique_ptr<water::DynamicSpectrum>  dyn;
            std::unique_ptr<water::IFFT>             ifft;
            bool  phillipsRecorded = false;
            float tileSize = 0.f;            // 0 = cascade not in use
        };
        std::array<Cascade, 3> cascades;
        uint32_t cascadeMask = 0;            // bit i set = cascade i enabled
        // Chop normals (DisplacedMesh::Params::chopNormals): the finest
        // cascade's slope-moment mip chain, the deferred shade's per-pixel
        // surface, and the OCEAN_CHOP displace set. Both null until the mesh
        // first turns the feature on (VulkanRenderer::Impl::syncOceanChop).
        std::unique_ptr<water::ChopMoments> chopMoments;
        // The same of cascade 1 on the patch mesh, whose cells drop its waves
        // with distance: the shade puts back what they dropped (ocean_seen.glsl).
        std::unique_ptr<water::ChopMoments> midMoments;
        VkDescriptorSet displaceChopDS = VK_NULL_HANDLE;
        uint32_t chopFineIdx = 0;            // the finest enabled cascade (feeds chopMoments)
        bool     chopOn      = false;        // on this frame (resolved by syncOceanChop)
        bool     drawn       = true;         // in the scene and shown this frame: only such an ocean takes the shade's
                                             // ocean inputs (VulkanRenderer::Impl::shareOceanInputs)
        // Crest foam (DisplacedMesh::Params::crestFoam): the foam texture over
        // the water's rest coordinates and its pass. Null until the mesh first
        // turns the feature on with the chop normals on (it reads their
        // derivative fields); resolved with them, by syncOceanChop.
        std::unique_ptr<water::CrestFoam> crestFoam;
        bool     crestFoamOn = false;        // on this frame
        // DisplacedMesh::Params::shortWaves as the cascades were built: the
        // 1 -> 2 hand-off wavelength (m), 0 = the historical split.
        float    shortWaveHandoff = 0.f;
        // Short waves as geometry: mipped copies of the middle cascade's
        // height, displacement, slope and jacDiag (in that order), which the
        // chop displace set binds in place of the cascade's own images so
        // that every vertex reads them at its own spacing. Null without
        // shortWaves or until the chop normals first come on.
        std::unique_ptr<water::FieldMips> c1Mips;
        bool     crestFoamC1Band = false;// the foam pass reads cascade 1's mipped copies (Params::foldFoam)
        // The wave climate (DisplacedMesh::WaveClimate): its map with the
        // header row (ocean_climate.glsl), SHADER_READ_ONLY_OPTIMAL, uploaded
        // when the mesh's map version changes; null while it has none.
        Image2D  climateImage{};
        uint64_t climateVersion = 0;
        float    climateBanked  = -1.f;// the shortWaveBankedMss its header row holds
        double   crestFoamPrevTimeSec = -1.0;// its previous pass, for the decay step (-1 = none yet)
        double   crestFoamLastSec = -1e30;  // when it last laid foam (Params::foamAmount > 0)
        bool     crestFoamCleared = false;  // its texture has been made (clear) by a first pass
        bool     crestFoamWindSet = false;   // its photograph has been laid along the wind (OceanState::oceanWindTheta)
        // Wind + fetch actually baked into the cascades' h0 spectra. When
        // dm.params drifts from these, recordDisplacedDeform rewrites the
        // Phillips params and re-dispatches the (normally one-shot) h0
        // pass — the per-cascade noise images persist, so the wave field
        // MORPHS smoothly into the new sea state instead of jumping.
        float appliedWindSpeed = 0.f;
        float appliedWindTheta = 0.f;
        float appliedFetch     = 0.f;
        // Bound waves: cascades 0 and 1's mean wavenumbers (rad/m) for the
        // second-order harmonic, valid until the sea state changes.
        float boundKm[2]       = {0.f, 0.f};
        bool  boundKmValid     = false;
        // Params::shortWaveSpectrum: the finest cascade's unresolved short-
        // wave slope variance (PhillipsSpectrum::unresolvedShortWaveMss),
        // banked into the chop moments; recomputed with the sea state.
        float shortWaveBankedMss = 0.f;
        bool  shortWaveBankValid = false;
        float appliedSwell[4] = {0.f, 0.f, 0.f, 0.f};// height, period, theta, spread
        water::OceanImage scratchA;          // RG32F IFFT scratch, shared across cascades (sequential dispatch); null when every cascade's IFFT is on the shared path
        VkDescriptorSet displaceDS = VK_NULL_HANDLE;
        uint32_t vertexCount = 0;
        // Grid topology + rest extents (rectangular grids supported; a
        // square is just gridDimX == gridDimZ). Validated at init:
        // gridDimX · gridDimZ == vertexCount. Rest positions are
        // reconstructed from these in water_displace.comp.
        uint32_t gridDimX   = 0;
        uint32_t gridDimZ   = 0;
        float    planeSizeX = 0.f;
        float    planeSizeZ = 0.f;
        // Per-cascade height readback for CPU-side wave sampling (boat
        // hydrodynamics, pitch/roll from multi-scale wave slope, etc.).
        // Host-mapped RG32F buffers of textureSize²·8 bytes, populated
        // after every IFFT pass via vkCmdCopyImageToBuffer — a RING of
        // kFramesInFlight per cascade, indexed [cascade][currentFrame]:
        // the frame recorded in slot s copies into slot s, and the mirror
        // (mirrorDisplacedHeightfields, run right after the frame-begin
        // vkWaitForFences(inFlight[currentFrame])) reads slot currentFrame
        // — the copy the slot's previous occupant recorded kFramesInFlight
        // frames ago, which that fence proves complete. ONE buffer shared
        // by the frames in flight was memcpy'd while the GPU could still be
        // copying into it, so sampleHeight() returned a field whose age
        // (and tearing) depended on how far the GPU had got: one frame old
        // when the host was slow, two or a torn mix of both flat out.
        // Allocated lazily on the first frame that records the copies
        // (sampleHeight()'s sticky opt-in), so scenes that never query
        // wave height pay no memory for it; null handles until then.
        Buffer    heightReadback[3][kFramesInFlight] = {};
        // Host-visible staging for DisplacedMesh::externalCascades (height,
        // displacement, then the chop normals' two derivative fields:
        // dim²·32 bytes), one per frame in flight; allocated on first use.
        Buffer    externalStaging[3][kFramesInFlight] = {};
        // Per-cascade readback texture dimension. Cascades can run at
        // different FFT resolutions — each cascade's readback buffer is
        // sized to its own dim²·16 bytes: the height image (RG32F) at
        // offset 0, then the horizontal-displacement image (RG32F) at
        // dim²·8. sampleHeight() needs both to invert x = q + D(q).
        uint32_t  heightReadbackDim[3] = {0, 0, 0};
        // Per-slot: true once a command buffer that copies into slot s has
        // been recorded (a frame cb, or the synchronous first-build
        // one-shot). The copies are gated on the sampleHeight() opt-in, so
        // an unwritten slot holds uninitialized VMA memory — mirroring it
        // would hand garbage heights to buoyancy for a frame; the mirror
        // skips it and keeps the last good field instead.
        bool      heightReadbackWritten[kFramesInFlight] = {};
        // Per-slot: the cascades (bit i = cascade i) whose fields the host
        // supplied (DisplacedMesh::externalCascades) when slot s's copy was
        // recorded. The mirror gives those no bound harmonic, as the displace
        // pass drew none on them.
        uint32_t  heightReadbackExternal[kFramesInFlight] = {};
        // The shore's depth for sampleHeight (DisplacedMesh::shoreDepth),
        // under the same opt-in and ring: a slot a frame in flight holding a
        // copy of the shore's depth buffer, whole when the depth it holds is
        // older than the last one laid (WakeFieldPipeline::State::depthLaid),
        // else its header alone (the sea's statistics, every step); the lay
        // each slot's depths are of, and the one the mesh's mirror holds.
        Buffer    shoreReadback[kFramesInFlight] = {};
        uint32_t  shoreReadbackLaid[kFramesInFlight] = {};
        uint32_t  shoreMirrorLaid = 0;
        std::weak_ptr<BufferGeometry> liveCheck;
        MeshOwner owner;// the mesh itself (see MeshOwner)
        // Per-frame BLAS-refit state. The initial AS is built (buildBlasFor)
        // with ALLOW_UPDATE, so subsequent per-frame refreshes can use
        // MODE_UPDATE (refit) instead of full BUILD — typically 3-10× faster
        // for the same triangle count. AS quality degrades over many refits;
        // force a full rebuild every kBlasFullRebuildInterval frames.
        uint32_t  blasRefitCounter = 0;          // frames since last full BUILD
        static constexpr uint32_t kBlasFullRebuildInterval = 64;

        // The patch mesh (DisplacedMesh::Lod; lodSlots 0 = the grid). Each
        // frame the renderer selects the patches (water/OceanLod.hpp), keeps
        // every patch that stays in its slot, gives a new one a free slot
        // (the nearest the structure holds, else the lowest: the ray-tracing
        // structure is built over the slots up to the last one in use), and
        // uploads the frame's table: the header (the eye and the hull foci
        // of this dispatch and the last), then a vec4 a slot (x, z, spacing,
        // state: 0 park it, 1 kept, 2 new this frame, 3 parked already).
        uint32_t lodSlots = 0;
        bool     lodShore = false;// a waterline is near: the finest levels are laid for it (updateOceanLod)
        // The last selection, in the tree's order (Patch::at) under lodRoot,
        // and the slot of each: the next one is matched against it in one pass
        // over the two, some thousands of patches each.
        std::vector<water::lod::Patch> lodPatches, lodSelected;// (the second: the one being made)
        std::vector<uint32_t> lodSlotOf, lodSelectedSlot;
        water::lod::Root lodRoot;
        std::vector<uint32_t> lodPatchIn;         // per slot: 1 + the patch it holds, 0 none (updateOceanLod's own)
        std::vector<std::array<float, 4>> lodHome;// per slot: x, z, spacing (0 = never used), parked
        std::array<Buffer, kFramesInFlight> lodTable{};
        float lodPrev[4] = {0.f, 0.f, 0.f, 0.f};                   // the last dispatch's eye: x, z, height, valid
        std::array<float, 4 * 8> lodPrevFoci{};
        uint32_t lodPrevFocusCount = 0;
        uint32_t lodChangedSinceBuild = 0;// slots handed to new patches since the last full BUILD
        uint32_t lodActiveSlots = 0;      // one past the last slot in use
        uint32_t lodRtSlots = 0;          // the slots the ray-tracing structure holds (as built)
        // The cascades read at each vertex's spacing: mipped copies of
        // cascades 0 and 2 (cascade 1's is c1Mips), bound in the chop set.
        std::unique_ptr<water::FieldMips> c0Mips, c2Mips;

        // Per-mesh vessel buffer: the active vessels' footprints
        // (vulkan::OceanHullGpu, kMaxVessels of them), rewritten from
        // dm.vesselHull(i) every frame. A RING of kFramesInFlight indexed by
        // currentFrame: the poses change every frame, and the frame still in
        // flight must keep reading its own. Allocated on the first frame with
        // an active vessel, never reallocated; null handles until then.
        static constexpr uint32_t kMaxVessels     = 8;// = DisplacedMesh::kMaxVessels (asserted at the upload)
        // The vessels, then the holes (DisplacedMesh::kMaxHoles of them).
        static constexpr VkDeviceSize kVesselHullBytes  = (kMaxVessels + 3u) * 52u;// vulkan::OceanHullGpu
        Buffer    vesselBuffer[kFramesInFlight] = {};
        // The holes' surfaces (DisplacedMesh::Hole::heights): this frame's slot of a ring, rewritten each frame a hole
        // has one, grown (in that slot only) when a frame's maps need more than it holds.
        Buffer    holeMapBuffer[kFramesInFlight] = {};

        // The wake field (DisplacedMesh::WakeField), when the mesh had one
        // switched on as the renderer first saw it; null otherwise.
        std::unique_ptr<vulkan::WakeFieldPipeline::State> wake;
        // Grid lines the ray-tracing proxy keeps one of (rtProxyCells; 1 =
        // the full grid is traced): water_displace reads the wake field's
        // ripple heights at the proxy's spacing.
        uint32_t rtStride = 1;
    };

    // ── GrassMesh (GPU wind-deformed foliage) ────────────────────────
    // Same deform-on-GPU + BLAS-refit-in-place pattern as DisplacedMesh,
    // but FFT-free: a wind compute shader bends each blade vertex from an
    // immutable rest pose. The whole grass field is ONE mesh → one BLAS →
    // one TLAS instance, so animating it is a cheap per-frame BLAS/TLAS
    // refit instead of the O(all-instances) TLAS rebuild an animated
    // InstancedMesh would force.
    struct GrassMeshState {
        std::unique_ptr<BlasRecord> blas;
        Buffer   restPos{};   // immutable rest xyz (device addr, host-written once)
        Buffer   heightFrac{};// per-vertex height fraction (device addr)
        uint32_t vertexCount = 0;
        std::weak_ptr<BufferGeometry> liveCheck;
        MeshOwner owner;// the mesh itself (see MeshOwner)
        uint32_t blasRefitCounter = 0;
        static constexpr uint32_t kBlasFullRebuildInterval = 64;
        // blas->prevVertex holds the pose BEFORE the last wind step (the
        // motion-vector base), so it differs from blas->vertex. Set by each
        // deform; the first frame without one (time frozen does not count:
        // that deform runs and rewrites the same pose, so prev == vertex already;
        // this is the distance-gated freeze) copies vertex -> prevVertex once
        // and clears it, so a field that stops swaying reports zero motion.
        bool prevResyncPending = false;
        // A field the slot path admitted: its first deform runs in the frame
        // (no blocking one-shot), even where the distance gate would freeze
        // it, and copies the pose it writes into prevVertex as the
        // synchronous prime does, so its first frame reports no motion.
        bool primePending = false;
        // A hidden field takes no deform and no BLAS refit (no ray hits it, no
        // raster draws it). Set on a frame it skipped; its first frame shown
        // again is then a prime: the wind of that frame, with no motion from
        // the pose it was left in.
        bool skippedHidden = false;
        // The blades' height, field-local m, for the downwash's lean (a blade
        // is bent about its base, and the shader sees one vertex at a time):
        // GrassMesh::Params::bladeHeight when set, else estimated once from
        // the rest pose as the slope of y over heightFrac (the terrain under
        // the blades does not correlate with the height fraction, so it
        // drops out of the slope).
        float bladeHeight = 0.f;
        // The last deform bent the field under a downwash jet: it deforms
        // again whatever the distance gate says, until a deform without one
        // has put it back.
        bool downwashBent = false;
    };

    // One record per BLAS entry: a ray hit indexes it by
    // gl_InstanceCustomIndexEXT, the raster passes by the draw's instance.
    // Layout matches GeometryDesc in shaders/geometry_desc.glsl (scalar), and
    // the word offsets in shaders/vulkan_shared.h (kGeomDesc*), which
    // VulkanCoreImpl.hpp pins to this struct.
    struct GeometryDesc {
        VkDeviceAddress vertexAddress;// positions, used for per-pixel tangent derivation
        VkDeviceAddress normalAddress;
        VkDeviceAddress indexAddress;
        VkDeviceAddress uvAddress;// 0 == no UV attribute
        VkDeviceAddress foamAddress;// 0 == no foam attribute (per-vertex float, written by water_displace.comp)
        // The entry's InstancedMesh::instanceColor, (1,1,1) for a plain mesh
        // or an instanced one that never set a colour. Every shader reads an
        // entry's material through entryMat, which multiplies the record's
        // albedo by this (three.js multiplies the diffuse colour per
        // instance). Here, not in the record, so the material table holds
        // one record per Material: a forest tints every tree. The same
        // single float multiply the host used to fold into a per-entry desc,
        // so the albedo is the same to the bit. These twelve bytes held a
        // vertex-colour address (now colorAddress, at the end) and the
        // indexed word (kGeomFlagIndexed).
        float instanceColor[3];
        // kGeomFlag* (shaders/vulkan_shared.h, where both languages take the
        // bits from): the sticky moved flag stamped per frame by the loop in
        // VulkanCoreFrame.cpp, BlasRecord::packedMask shifted up past it, the
        // ray-tracing proxy flag, the glow-only flag, the indexed and
        // vertex-colour flags. The ray hits read
        // their triangles through kGeomFlagPackedIndex16 (gfetchTri,
        // lidar.rchit), so a bit that is wrong there is vertices fetched at
        // fused or halved indices, far out of bounds in the first case (a
        // device loss, and no validation message). Glow-only sat on that bit
        // until 2026-10-09.
        //
        // Bits 9..31 (kGeomFlagMaterialMask) are the entry's record in the
        // material table (Impl::matTable_): every shader that reads a
        // MaterialDesc reaches it as mats[flags >> kGeomFlagMaterialShift].
        // The table holds one record per Material, not one per entry, so a
        // streamed cell of a thousand instances of one material adds a
        // thousand indices here and at most one record there. 0 is the
        // all-zero record that an entry without a material (an overlay, a
        // tombstone, a span still being admitted) reads. In this word rather
        // than a field of its own.
        uint32_t flags;
        // The per-vertex colour buffer when kGeomFlagVertexColor is set (the
        // material asked for vertexColors and the geometry has a "color"
        // attribute): unorm8x4 per vertex under kGeomFlagPackedColor, tight
        // float xyz otherwise. Without the flag the "uv2" buffer (float xy),
        // 0 without one: running water's velocity, for the path tracer
        // (ptRunningWater). Read at a ray hit by the path tracer
        // (path_trace_surface.glsl) and the deferred shade and probes
        // (hit_fetch.glsl), which multiply the hit's albedo by it the way
        // gbuffer.frag does the raster's. Last, after `flags`, so the word offsets the
        // shaders index by (kGeomDescColorWord, kGeomDescFlagsWord) do not
        // depend on it.
        VkDeviceAddress colorAddress;
    };

    // Per-entry fingerprint used to detect scene changes between frames.
    // We capture the surface state ray tracing actually consumes:
    //   - mesh / geometry / material identity (covers add/remove/swap)
    //   - effective worldMatrix 16 floats (covers transform animation
    //     AND per-instance setMatrixAt; the matrix already incorporates
    //     mesh->matrixWorld * instanceMatrix[i] for InstancedMesh)
    //   - PBR scalars (covers material slider tweaks)
    // Instance count change shows up as currFp.size() mismatch, forcing
    // structural rebuild — correct since each instance is its own TLAS slot.
    struct MeshFingerprint {
        const void* mesh;
        const void* geom;
        const void* mat;
        // Process-unique ids of the three objects above (Object3D::id,
        // BufferGeometry::id, Material::id), compared WITH the pointers. The
        // pointers alone cannot tell a live object from a new one the allocator
        // placed at a dead one's address, and a mesh, geometry and material that
        // are freed and recreated between two frames (a rebuilt scene, a replaced
        // model) come back at the same addresses with the same version 0.
        // Measured with a furnace that built a fresh sphere per case: the entry
        // matched, and the PREVIOUS case's roughness went on being rendered. The
        // textures below get the same protection by holding the shared_ptr; that
        // is not available for the mesh, which the traversal hands over as a
        // plain reference and which need not be shared_ptr-owned at all.
        unsigned int meshId = 0;
        unsigned int geomId = 0;
        unsigned int matId  = 0;
        unsigned int matVersion = 0;// Material::version() — bumped by needsUpdate(),
                                    // KHR_animation_pointer, etc. Lets us skip the
                                    // 8 texture-of dynamic_casts + materialFromMesh
                                    // (~21 dynamic_casts/mesh) when nothing on the
                                    // material has changed since last frame.
        unsigned int geomVersion = 0;// GeomAttrRefs::combinedVersion of the geometry
        MaterialTexSet tex;// a map swapped on the same material
        uint32_t instanceIndex;// 0 for non-instanced; distinguishes sub-instances
        // TLAS membership. An overlay flip (e.g. material.wireframe toggled)
        // keeps every pointer above identical but adds/removes this entry's
        // TLAS instance, so it must classify as STRUCTURAL: a MODE_UPDATE
        // refit with a different instance count than the TLAS's last build
        // is invalid (VUID-vkCmdBuildAccelerationStructuresKHR) and corrupts
        // traversal — observed as a ray-query hang → 2 s TDR → device lost.
        bool overlay = false;
        // MeshEntry::classBits(). A change (bones bound to a SkinnedMesh, a
        // move to the sensor-only layer) takes the structural build.
        uint8_t classBits = 0;
        std::array<float, 16> matrix{};
        std::array<float, 15> pbr{};// VulkanRenderer::Impl::pbrKeyOf
        // TYPED views + attribute-pointer cache for the snapshot lean diff
        // (the void* fields above are compare-only). attrVersion gates the
        // cached attribute pointers: while BufferGeometry::
        // attributesVersion() is unchanged, the attribute map still holds
        // the same objects, so the raw pointers cannot dangle and the
        // composite geomVersion is direct version reads instead of
        // string-keyed map lookups per entry per frame.
        const Material* matTyped = nullptr;
        BufferGeometry* geomTyped = nullptr;
        unsigned int attrVersion = ~0u;
        GeomAttrRefs attrs;
    };

    // Per-frame refresh op for a plain (non-skinned/non-displaced/non-morphed)
    // dynamic geometry whose BufferAttribute versions just bumped. Batched
    // through refreshGeomBlasBatch so N soft bodies cost 2 GPU submits
    // total, not 2N.
    struct GeomRefreshOp {
        const BufferGeometry* geom;
        BlasRecord*           rec;
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_GEOMETRY_STATE_HPP
