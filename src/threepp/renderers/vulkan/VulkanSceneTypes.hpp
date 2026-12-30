// VulkanSceneTypes — the records the Vulkan renderer derives from the scene
// graph once per frame: the entry list (one item per TLAS instance), the
// traversal snapshot that lets a static scene skip re-deriving it, the
// line/sprite/particle side lists, and the small cache-value types. Split out
// of VulkanCoreImpl.hpp; each struct is aliased back into VulkanRenderer::Impl
// at its original spot so every reference site — Impl's own methods and the
// VulkanCore*.cpp TUs — is unchanged.

#ifndef THREEPP_VULKAN_SCENE_TYPES_HPP
#define THREEPP_VULKAN_SCENE_TYPES_HPP

#include "VulkanResources.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/interfaces.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/textures/Texture.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace threepp::vulkan::impl {

    // Cache value: (weak_ptr liveness tag, bindless slot, uploaded version).
    // The weak_ptr lets ensureSceneBuilt prune entries when a Texture is
    // destroyed (so a future Texture* address-collision doesn't read stale
    // GPU data). `version` is the Texture::version() at last upload; when it
    // changes (setData + needsUpdate on a DataTexture), refreshDirtyMaterialTextures
    // re-uploads the slot in place so live texture edits are honoured.
    struct CachedTexture {
        std::weak_ptr<Texture> ref;
        uint32_t slot = 0;
        unsigned int version = 0;
    };

    // Unit of work for ray tracing: a single TLAS instance. A regular Mesh
    // expands to one MeshEntry; an InstancedMesh expands to N entries (one
    // per sub-instance) all sharing the same Mesh*/BLAS but with distinct
    // worldMatrix = mesh->matrixWorld * instanceMatrix[i].
    // MeshEntry::rayShadowState bits. Far: beyond Object3D::rayShadowDistance;
    // Near: nearer than rayShadowFrom (both: no shadow or GI ray sees it).
    // Proxy: wholly beyond rayShadowFrom, so it casts on either side of a LOD
    // crossfade. CastOn / CastOff: Object3D::rayCastShadow. StandIn:
    // rayShadowStandIn, it goes on casting when its LOD fade takes it out.
    inline constexpr uint8_t kRayShadowFar   = 1u;
    inline constexpr uint8_t kRayShadowNear  = 2u;
    inline constexpr uint8_t kRayShadowProxy = 4u;
    inline constexpr uint8_t kRayCastOn      = 8u;
    inline constexpr uint8_t kRayCastOff     = 16u;
    inline constexpr uint8_t kRayStandIn     = 32u;

    struct MeshEntry {
        Mesh*    mesh;
        std::array<float, 16> worldMatrix;
        uint32_t instanceIndex;// 0 for non-instanced
        // Hybrid overlay flag: wireframe-flagged material OR mesh.layers
        // includes the configured overlayLayer_. Excluded from TLAS,
        // raster G-buffer, and emissive-tri NEE so the traced/rasterized
        // scene can't see/shadow them; drawn instead by the post-TAA
        // overlay pass.
        bool     isOverlay = false;
        // ParticleSprites billboard mesh (material name == kParticleMaterialName).
        // Implies isOverlay (so all the scene-exclusion guards apply), but is
        // drawn by the dedicated billboard particle pass — NOT the wireframe/
        // basic overlay-mesh loop, which would render its un-expanded quads as
        // zero-area triangles. The overlay-mesh loop skips on this flag.
        bool     isParticle = false;
        // threepp::Windscreen. Implies isOverlay, and is drawn after the rest
        // of the overlay content by the WindscreenPass. The one overlay that
        // keeps its entry while hidden, as a mesh does.
        bool     isWindscreen = false;
        // The mesh was hidden at run time (Object3D::visible or
        // material()->visible false) after it had entries: the entry keeps
        // its slot, so the TLAS instance set, the descriptor rings and every
        // index stay put, and showing it again is just as cheap. Ray mask 0
        // (no ray hits it), culled from every raster view, no emitter. A mesh
        // hidden before it was ever shown has no entry at all, as before,
        // unless it is Object3D::resident: then it has its entries, hidden,
        // from its first expansion. Mirrors EntrySpan::hidden (a per-mesh
        // fact).
        bool     hidden = false;
        // Geometry rigidly parented UNDER a Camera — a first-person
        // viewmodel (hands, weapon, cockpit). Rasterized and shaded like
        // any other mesh, and still visible to primary/radiance traces
        // (cullMask 0xFF), but tagged kRayMaskNoShadow in the TLAS so no
        // occlusion query can see it: a viewmodel that casts sun shadows
        // paints floating hands and a gun on the floor next to the player.
        // Resolved by an ancestor walk at full expansion (a reparent is a
        // structure change ⇒ full re-expansion, so it can't go stale).
        // NOTE: castShadow can't drive this — it defaults to FALSE on
        // Object3D and no loader sets it, so honouring the flag in the RT
        // path would delete the shadows of every loaded scene.
        bool     camAttached = false;
        // Mesh on VulkanRenderer::kSensorOnlyLayer: geometry the SENSORS may
        // perceive and the camera may not (a surface baked from a splat scan —
        // threepp::splats::bakeSurface). Never rasterized into the primary
        // view and never in a radiance trace's cull mask; rasterized into
        // secondary views and hit by the lidar's rays only once
        // setSensorOnlySurfaces(true) opts the scene in, before which its TLAS
        // instance carries mask 0 and nothing at all can see it.
        bool     sensorOnly = false;
        // Cached type probes. Resolved once per Mesh in ensureSceneBuilt's
        // traverseVisible callback (before the InstancedMesh fork so an
        // N-instance mesh costs 3 dynamic_casts, not 3·N). Consumers
        // (resolveBlasForEntry, recordRasterGbufPass, TLAS refit, bone /
        // displaced / morph dirty-detection) read these flags instead of
        // casting every frame.
        bool     isSkinned   = false;
        bool     isDisplaced = false;
        bool     isGrass     = false;// GPU wind-deformed grass field
        bool     isMorphed   = false;
        bool     isTet       = false;
        // threepp::ParticleField — a whole particle field (up to millions of
        // particles) as ONE entry. Its span has inst == nullptr and count == 1,
        // and its world AABB is NOT derivable on the CPU (the positions are on
        // the device), so it is never frustum-culled at entry granularity and
        // carries the occlusion "always draw" bit, exactly like the deformers.
        bool     isParticleField = false;
        // VulkanRenderer::enableVertexInterop is armed on this mesh's geometry
        // (BlasRecord::interop). It belongs beside the deformer flags for the
        // same reason isParticleField does, and for the STRONGER of the two
        // reasons: a foreign device producer owns the positions, so the host
        // `position` array — which is what every CPU bounds computation reads —
        // describes a shape that is not on screen. Not merely stale like a
        // skinned mesh's rest AABB, but arbitrary: a producer is free to leave
        // the host array at the origin, or at y=-50, or empty. Both CPU-bounds
        // culls therefore treat an interop entry the way they treat a deformer.
        //
        // Refreshed on the structural rebuild that enable/disableVertexInterop
        // force, exactly as isMorphed is (see the snapshot note below) — the
        // snapshot fast path never recomputes it.
        bool     isVertexInterop = false;
        // Its material's displacementMap displaces the record's positions
        // (Impl::noteDisplacement): the slot paths decline it, the geometry-
        // edit refresh rebuilds it whole.
        bool     isDisplacementMapped = false;
        bool     isInstanced = false;// entry came from an InstancedMesh expansion
                                     // (the snapshot fast path recomputes its world
                                     // matrix as matrixWorld * getMatrixAt(i))
        // (The frustum-cull bit used to live here. It is now
        //  ViewContext::inFrustum, indexed in lockstep with
        //  lastVisibleEntries_, because the answer depends on WHICH CAMERA
        //  is asking and an entry is shared by all of them. Read it through
        //  viewCulled(i).)
        // Cutout ray distance (setCutoutRayDistance): this entry's cutout
        // material is forced opaque for rays, its bounds being farther from
        // the camera than the distance. Written by classifyCutoutFar (lean
        // frames) and the full rebuild's instance loop, read by both TLAS
        // instance fills. Resets to false on a full re-expansion, which
        // un-classifies (cutoutRayClassified_) so the bits are re-derived.
        bool     rayFarOpaque = false;
        // Ray shadow level of detail (Object3D::rayShadowDistance, rayShadowFrom,
        // rayShadowStandIn, rayCastShadow as the span resolves them): kRay* bits,
        // written by classifyRayShadow, read by both TLAS fills (tlasRayMask,
        // entryRayMask).
        uint8_t  rayShadowState = 0;
        // Per-mesh facts derived ONCE at full expansion, so the per-frame
        // loops read them without a dynamic_cast or a shared_ptr deref per
        // entry.
        //   emissiveMat — cached MaterialWithEmissive cast (material
        //     POINTER swaps force a full expansion). VALUES are read live,
        //     so an emissive that turns on later (dusk-driven lantern
        //     intensity) is picked up, cast-free.
        //   geomKey — blasCache key (geometry pointer swaps force a full
        //     expansion). Also the key the between-frame calls match a
        //     geometry's entries by, without following `mesh` (see
        //     VulkanRenderer::Impl::lastVisibleEntries_).
        //   boundsCenter/boundsRadius — object-space bounding sphere;
        //     radius 0 ⇒ unknown. boundsDirty: an in-place geometry edit
        //     since the expansion (set by the geom-dirty detection); the
        //     delta walk then records the node anew.
        bool boundsDirty = false;
        const MaterialWithEmissive* emissiveMat = nullptr;
        const BufferGeometry* geomKey = nullptr;
        float boundsCenter[3] = {0.f, 0.f, 0.f};
        float boundsRadius = 0.f;

        // What the structural compare reads of the entry's kind, as bits: which
        // vertex records it is drawn and traced from, and which views and rays
        // see it.
        uint8_t classBits() const {
            return static_cast<uint8_t>((isSkinned ? 1u : 0u) | (isDisplaced ? 2u : 0u) | (isGrass ? 4u : 0u) |
                                        (isMorphed ? 8u : 0u) | (isTet ? 16u : 0u) | (sensorOnly ? 32u : 0u) |
                                        (camAttached ? 64u : 0u));
        }
    };

    // ── Scene-structure SNAPSHOT (ensureSceneBuilt fast path) ────────────
    // One node per traverseVisible visit from the last full expansion, in
    // visit order. ensureSceneBuilt first REPLAYS the traversal comparing
    // only cheap invariants (object/geometry/material pointers + the flags
    // that route classification); when the whole sequence matches, last
    // frame's entries + fingerprints are reused with refreshed matrices and
    // live version reads instead of being re-derived (the per-mesh
    // dynamic_cast storm + texture lookups + allocations cost ~9 ms/frame
    // on Bistro's ~1500 meshes — on a completely STATIC scene). Any
    // mismatch anywhere falls back to the full expansion, so correctness
    // never depends on the snapshot: worst case we rebuild, exactly like
    // every frame did before. three.js polling semantics are preserved —
    // transform/material/geometry mutations are still picked up by the
    // value/version diffs every frame; no user-side notification calls.
    // KNOWN EDGE (accepted as rare-as-asset-restructuring): morph
    // attributes ADDED to an already-seen geometry keep the cached
    // isMorphed=false until any structural change rebuilds the snapshot
    // (position/normal additions ARE detected via the flag bits below).
    struct SnapNode {
        Object3D* obj = nullptr;
        // obj->parent when recorded: the next expansion reuses this node's
        // record only while its whole parent chain is the one it was.
        Object3D* parent = nullptr;
        // Process-unique ids of obj, its geometry and its material, compared
        // alongside the pointers. A pointer alone cannot tell the object it was
        // recorded from apart from a NEW one the allocator placed at the dead
        // one's address, and everything below leans on "same address ⇒ same
        // object": the typed views would be the wrong type, and the recycled
        // material's parameters would never be read. Replacing a mesh (or
        // rebuilding a scene) frees and allocates same-sized objects back to
        // back, which is exactly when addresses repeat.
        // Left 0 where there is no geometry / material: the pointer compare
        // already separates null from non-null, so the id only has to decide
        // between two objects at one address.
        unsigned int objId  = 0;
        unsigned int geomId = 0;
        unsigned int matId  = 0;
        // Typed views of obj, resolved by the full pass's dynamic_casts.
        // Object3D is a VIRTUAL base, so the replay walk cannot
        // static_cast down — it reuses these instead (same object at the
        // same address ⇒ same dynamic type ⇒ pointers still valid).
        Mesh*          mesh = nullptr;
        InstancedMesh* inst = nullptr;
        Line*          line = nullptr;
        Points*        pts  = nullptr;
        LOD*           lod  = nullptr;// kSnapLod nodes: replay walk re-runs level selection
        const void* geom = nullptr;               // mesh/line/points geometry
        BufferGeometry* geomB = nullptr;          // typed view of geom (attributesVersion reads)
        const Material* mat = nullptr;            // mesh material
        const MaterialWithWireframe* wf = nullptr;// cached cast of mat (same object ⇒ still valid)
        const MeshBasicMaterial* basic = nullptr; // cached cast of mat (kSnapUiBlend replay reads)
        int32_t instCount = -1;                   // InstancedMesh count; -1 = plain Mesh
        // The EntrySpan this mesh node produced (-1: none). A visibility flip
        // of such a node toggles EntrySpan::hidden in place.
        int32_t spanIndex = -1;
        uint32_t flags = 0;                       // kind(2b) | attr/wire/overlay/tet bits
        // BufferGeometry::attributesVersion() at record time. Unchanged ⇒
        // no attribute was added/replaced/removed ⇒ the hasPos/hasNorm
        // flag bits are still valid WITHOUT re-doing the string-keyed
        // hasAttribute lookups (2/mesh/frame — ~1 ms on Bistro).
        unsigned int attrVer = 0;
        // One past the last node of this node's subtree, in the snapshot's
        // pre-order: the edit-proportional walk (diffSceneWalk) finds a child
        // among its parent's old children, and skips a removed subtree, by
        // these ranges. 0 = not recorded (a snapshot the diff walk declines).
        uint32_t subtreeEnd = 0;
        // obj->structureVersion() when recorded (diffSceneWalk copies a subtree
        // whose version has not moved), and the parent's index in the snapshot
        // (-1: the root), for flatSnapshotCheck's effective visibility.
        uint64_t ver = 0;
        int32_t parentIdx = -1;
    };

    struct BlasRecord;

    // What the draw build (buildIndirectDrawData) derives about a mesh before
    // its first record: the BLAS record whose buffers it draws, the bits and
    // the depth bias its material gives, its object-space box, its draw
    // range, cull mode and blend-decal sense, and its two ids. A plain mesh
    // is a run of its own, so on a frame where anything moves every mesh paid
    // that derivation: two virtual calls with shared_ptr copies, the
    // BLAS-cache and stable-id lookups and its material's fields, some 80 ns
    // a mesh. Kept on the mesh's span from one build to the next, written by
    // the primary view's build only (it runs before the other views prepare,
    // which only read). Good while the entry's fingerprint shows the mesh,
    // geometry and material it was derived from, at the versions it read,
    // and drawFactsEpoch_ has not moved (a structural rebuild, a drawRange
    // edit, a record swapped under a geometry, an id override). Never kept
    // for what the build reads per frame by design: deformers, particle
    // fields, vertex interop, displacement-mapped geometry.
    struct DrawFacts {
        uint64_t epoch = 0;// drawFactsEpoch_ when derived; 0: none
        unsigned int meshId = 0, geomId = 0, matId = 0, matVersion = 0, geomVersion = 0;// the fingerprint's then
        const BlasRecord* rec = nullptr;
        uint32_t matFlags = 0u;// double-sided / texture-animated bits
        float polyOff = 0.f;
        uint32_t drawStart = 0u, drawCount = 0xFFFFFFFFu;
        float center[3]{}, half[3]{};
        VkCullModeFlags wantCull = VK_CULL_MODE_BACK_BIT;
        uint32_t stableId = 0u;
        uint16_t classId = 0u;
        bool vtxColor = false, isDecal = false, boundsValid = false;
        bool holes = false;// a material with an alpha test
        bool clusterMat = false;// Impl::clusterMaterial of the entries' record
        bool idsKnown = false;// stableId and classId as the primary's build met them
        bool occlBitKnown = false;
        uint32_t occlBit = 0u;// a plain mesh's occlCullBitFor
    };

    // One contiguous run of entries sharing a single source Mesh: an
    // InstancedMesh expansion (count() entries) or a single-entry span for a
    // plain mesh. Rebuilt at every FULL expansion, in entry order; the
    // snapshot fast path guarantees the structure is unchanged on lean
    // frames, so spans stay aligned with lastVisibleEntries_.
    //
    // Purpose: every per-frame loop over the entry list used to pay per-MESH
    // costs per INSTANCE (a 100k-grain InstancedMesh re-read its material
    // version, geometry versions, blasCache slot and emissive cast 100k times
    // a frame — measured ~0.3-4 µs/instance across the loops). All per-mesh
    // facts those loops consult now live here, so they cost O(spans), and the
    // remaining per-entry work (matrix refresh, TLAS instance fill, draw
    // fill, cull tests) runs only for spans whose inputs actually changed.
    struct EntrySpan {
        Mesh*          mesh = nullptr;
        InstancedMesh* inst = nullptr;// typed view resolved at expansion; null = plain mesh
        uint32_t first = 0;           // first entry index in lastVisibleEntries_
        uint32_t count = 0;
        unsigned int meshId = 0;      // mesh->id at expansion (dangling-pointer guard)
        bool hidden = false;          // see MeshEntry::hidden
        // A hidden mesh new to the renderer (Object3D::resident) whose slot
        // edit placed it without its assets: no BLAS record yet, default rows.
        // pumpHiddenAdmissions starts its textures' encodes and its field's
        // prep on worker threads, a few a frame (prepStarted), lands them over
        // the following frames and clears this; shown before that, the span
        // is placed again with today's synchronous admission.
        bool admitPending = false;
        bool prepStarted = false;
        // The frustum cull reads the members from `mesh` to here of every span
        // in the scene, every frame: one cache line. localBoundsValid is for
        // localCenter, localHalf and localRadius below.
        bool  localBoundsValid = false;
        // Span-wide world AABB: union of the entries' world bounding spheres,
        // recomputed whenever the span's matrices are refreshed. Lets the
        // frustum cull answer fully-inside / fully-outside once per span and
        // fall back to per-entry sphere tests only on partial intersection.
        float aabbMin[3]{}, aabbMax[3]{};
        bool  aabbValid = false;
        // Matrix change detection. A span's entry world matrices are a pure
        // function of (mesh->matrixWorld, instanceMatrix contents); the lean
        // path refreshes them ONLY when one of these moved. instanceMatrix
        // edits are detected by BufferAttribute::version — i.e. the user must
        // call instanceMatrix()->needsUpdate() after setMatrixAt, exactly the
        // contract the GL backend's attribute upload already requires.
        std::array<float, 16> meshWorld{};// mesh->matrixWorld at last refresh
        unsigned int instMatVersion = ~0u;// instanceMatrix()->version at last refresh
        // instanceColor state last folded into this span's MaterialDescs.
        // Same contract as instMatVersion: setColorAt + instanceColor()->
        // needsUpdate(). The attribute pointer is tracked too because
        // InstancedMesh creates it lazily on the first setColorAt. Left at
        // the defaults by the expansion; the full rebuild records it, and the
        // diff records it when it patches the descs.
        const FloatBufferAttribute* instColorAttr = nullptr;
        unsigned int instColorVersion = ~0u;
        // The geometry's drawRange at the last lean diff, which no version covers.
        DrawRange drawRange{};
        // The LOD fade source last packed into entryLodFade_ for this span
        // (refreshLodFades): InstancedMesh::instanceFade() pointer + version,
        // and the mesh-wide Mesh::fade / fadeComplement. fadeAny: some entry
        // of the span carries a fade word, so the TLAS fill must ask per entry.
        // fadeKnown is false on a span fresh from an expansion, which a lean
        // diff may still follow: its words are re-packed whatever the source.
        bool fadeKnown = false;
        // The scene build (sceneBuildSerial_) whose fade refresh found the span
        // laid out anew. What changed in its rows on that frame came with the
        // layout, and no meshMovedBits_ or drawRowFlagBits_ bit names it
        // (SpanDrawCache reads all its rows again).
        uint64_t laidOutSerial = 0;
        const FloatBufferAttribute* fadeAttr = nullptr;
        unsigned int fadeVersion = ~0u;
        float meshFade = 1.f;
        bool meshFadeComplement = false;
        bool fadeAny = false;
        bool movedThisFrame = false;     // set by the lean refresh; consumed by
                                          // the diff, motion matrices and TLAS refit
        // With movedThisFrame: only the instance matrices moved, not the
        // mesh's own transform. The refresh then marked the entries whose
        // world matrix changed in meshMovedBits_ itself, and the diff leaves
        // the rest of the span unmarked: an InstancedMesh used as a pool of
        // slots (a forest's level meshes, re-sent whole when one slot changes
        // owner) keeps its other instances out of the moved-sticky state, and
        // so their shadow, GI and reflection histories and their static
        // shadow-cache casters.
        bool instancesMoved = false;
        // The rows [rowsLo, rowsHi) the last refresh of an instance-matrix edit
        // went through (InstancedMesh::matrixRowsSince): the whole span when the
        // edits' rows were not known, when the count changed since rowsCount,
        // or when the mesh's own transform moved. The motion matrices read it.
        uint32_t rowsLo = 0, rowsHi = 0;
        uint32_t rowsCount = ~0u;
        bool rowsRanged = false;          // this frame's refresh took [rowsLo, rowsHi) alone (consumed by the motion pass)
        // The instance rows as the last refresh read them (count x 16 floats),
        // kept from the first edit the mesh did not record (setMatrixAt and a
        // bare needsUpdate(), or rows written into the array): the next such
        // edit is compared with it row by row, so only the rows that changed
        // are refreshed. rawVersion: instMatVersion when the copy was taken; a
        // copy not taken at the last refresh is not compared with.
        std::vector<float> rawRows;
        unsigned int rawVersion = ~0u;
        // The cull bounds still current but for the rows [cullLo, cullHi)
        // (cullPartial; refreshSpanCullBounds re-boxes their blocks only).
        // Anything else that clears aabbValid clears cullPartial with it.
        bool cullPartial = false;
        uint32_t cullLo = 0, cullHi = 0;
        // Rows whose motion block may be non-identity, or whose previous matrix
        // is held at an earlier pose, [motionLo, motionHi), valid while
        // motionCount == count (computeAndUploadMotionMatrices).
        uint32_t motionLo = 0, motionHi = 0;
        uint32_t motionCount = ~0u;
        // How many of the span's packed fade words are non-zero (fadeAny is
        // fadeNonZero > 0), so a fade edit's rows alone are re-packed.
        uint32_t fadeNonZero = 0;
        // True while the motionMat scratch holds non-identity blocks for this
        // span, or previous matrices are held (set when a moved span writes real
        // deltas; the next static frame resets both once and clears this).
        bool motionNonIdentity = false;
        // Chunked world AABBs (fixed-size runs of entries) for large instanced
        // spans, rebuilt together with the span AABB. The frustum cull
        // classifies a whole chunk at a time and runs per-entry tests only
        // for chunks that straddle the frustum. min/max packed as [0..2]/[3..5].
        std::vector<std::array<float, 6>> chunkAabbs;
        // The same over kCullBlock rows, the level under a chunk: a pool's rows
        // hold whole map cells, so a block is a cell or a part of one where a
        // chunk is several, and most blocks answer for all their rows.
        std::vector<std::array<float, 6>> blockAabbs;
        // Each instance's world bounding sphere (centre, radius), derived with
        // chunkAabbs: the per-instance frustum test reads these 16 bytes
        // instead of the entry's matrix.
        std::vector<std::array<float, 4>> cullSpheres;
        // Object-space bounds of the shared geometry (box + enclosing-sphere
        // radius), cached at expansion for the per-entry Arvo transform /
        // sphere tests. Invalidated (localBoundsValid=false) when the
        // geometry is edited in place, re-derived lazily.
        float localCenter[3]{}, localHalf[3]{};
        float localRadius = 0.f;
        // A swaying span (InstancedMesh::sway, VulkanCoreSway.cpp): how far,
        // in object units, its geometry can lean past those bounds. Every cull
        // widens them by it; set and kept by syncSway, 0 on a span that stands.
        float swayPad = 0.f;
        // Object3D::rayShadowDistance / rayShadowFrom as the mesh resolves them
        // (its own, else its nearest ancestor's; classifyRayShadow).
        float  rayShadowDist = 0.f;
        float  rayShadowFrom = 0.f;
        uint8_t rayCastBits  = 0;    // kRayCastOn / kRayCastOff from Object3D::rayCastShadow, kRayStandIn from rayShadowStandIn
        // Its rows in the TLAS instance array at the last lean fill (base ~0:
        // none) and the signature of what they were made from.
        uint32_t tlasInstBase  = ~0u;
        uint32_t tlasInstCount = 0;
        uint64_t tlasSig       = 0;
        bool     tlasVolatile  = false;// its row count changed once: placed after the stable spans
        bool   rayShadowLive = false;// a knob set, or entry states left from one
        // Stable entry slots (VulkanCoreSlots.cpp): a FREE span is a run of
        // entry slots no mesh owns. It is hidden, its entries are hidden and
        // its mesh is the renderer's tombstone, so every loop that already
        // skips a hidden span skips it; it pushes no TLAS instance. A freed run
        // is PARKED until frame serial parkedUntil: a readback of a frame still
        // in flight maps its entry indices through the current entries, and a
        // parked slot then names the tombstone, never an unrelated mesh.
        bool isFree = false;
        uint64_t parkedUntil = 0;
        // On a span the expansion walk built, never on a live one: the walk
        // pushed only this InstancedMesh's first entry (it already has slots,
        // and the slot path derives any rows it adds itself); `count` is still
        // the instance count. A walk the full rebuild consumes has none.
        bool rowsDeferred = false;
        // fitProbeGridToScene's unions of this span's entry world boxes, one
        // per kProbeChunk entries (min [0..2], max [3..5]; an empty chunk has
        // min > max), the first probeChunksValid of them current: all are
        // dropped by a matrix refresh or a geometry edit (wherever aabbValid
        // is), and a count change drops the chunks from the one it touches on.
        // min / max are exact, so the union of the chunks is the per-entry
        // walk's box bit for bit, and a re-fit after a slot edit costs
        // O(chunks), not O(entries).
        static constexpr uint32_t kProbeChunk = 512;
        std::vector<std::array<float, 6>> probeChunks;
        uint32_t probeChunksValid = 0;
        // Its matrices changed since the probe grid was last laid out: the
        // fit's decision whether the scene changed leaves it out (a mover is
        // somewhere else every frame; see fitProbeGridToScene).
        bool probeMoved = false;
        // The draw build's facts about the mesh (DrawFacts above). A span
        // made new starts without; a slot edit moves them with the span.
        DrawFacts drawFacts;
    };

    // An entry across two builds. The mesh's id is part of it: a mesh freed and
    // another allocated at its address in between is another entry, and must
    // not take over the dead one's motion history.
    struct EntryKey {
        const Mesh*  mesh;
        unsigned int meshId;
        uint32_t     instanceIndex;
        bool operator==(const EntryKey& o) const noexcept {
            return mesh == o.mesh && meshId == o.meshId && instanceIndex == o.instanceIndex;
        }
    };
    struct EntryKeyHash {
        size_t operator()(const EntryKey& k) const noexcept {
            const auto h1 = std::hash<const void*>{}(k.mesh);
            const auto h2 = std::hash<uint64_t>{}((uint64_t(k.meshId) << 32) | k.instanceIndex);
            return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
        }
    };

    // The animated attributes of one particle geometry, as one frame slot
    // binds them (see ParticleGeomRec).
    struct ParticleAnimSet {
        Buffer position;// vec3 — particle centers (all 4 quad verts equal)
        Buffer normal;  // vec3 — {size, angle, opacity}
        Buffer color;   // vec3 — RGB
        unsigned int version = ~0u;// pos+normal+color composite version held
    };

    // Per-BufferGeometry vertex/index buffers for particle billboards. Particles
    // own these buffers directly — they never build a BLAS. uv + index are
    // static (uploaded once). The animated attributes (position/normal/color)
    // follow the vulkan::LineCacheEntry scheme: one set while the geometry is
    // unchanged since its first upload; on its first change that set is
    // retired and each frame in flight gets its own, written only while that
    // frame slot is recorded, past its fence wait. One set rewritten in place
    // let the previous frame's draw read a half-written buffer (a tear between
    // old and new particles when the GPU is the bottleneck).
    struct ParticleGeomRec {
        std::vector<ParticleAnimSet> anim;// 1 while static, frames-in-flight once changed
        Buffer   uv;   // vec2 — corner offset
        Buffer   index;// uint32
        uint32_t indexCount  = 0;
        uint32_t vertexCount = 0;
        // The uv and index attributes the two buffers were written from, by
        // BufferAttribute::revision().
        uint32_t uvVersion = 0;
        uint32_t indexVersion = 0;
        std::weak_ptr<BufferGeometry> liveCheck;

        // The set frame slot `frame` binds.
        [[nodiscard]] const ParticleAnimSet& animFor(uint32_t frame) const {
            return anim.size() == 1 ? anim[0] : anim[frame];
        }
    };

    // Per-Texture sampled image for particle textures. Keyed on the raw
    // Texture* (the ShaderMaterial uniform holds no shared_ptr), so the
    // texture's dispose event (its destructor, or dispose()) sets `dead`:
    // the entry is then stale for a new Texture at the same address, and the
    // per-frame sweep retires its image. The callback holds only the flag, so
    // it reaches nothing of the renderer whichever of the two dies first.
    struct ParticleTexRec {
        Image2D      image{};
        unsigned int version = ~0u;
        uint32_t     width   = 0;
        uint32_t     height  = 0;
        std::shared_ptr<std::atomic<bool>> dead;
        Subscription onDispose;
    };

    // Per-frame snapshot of visible world-space sprites, rebuilt each
    // perspective frame by collectWorldSprites() (sprites move/spawn/expire
    // constantly, so this is a fresh walk, not snapshot-cached).
    struct WorldSpriteEntry {
        std::array<float, 16> world;
        std::array<float, 4>  color;   // rgb + opacity
        Vector2               center;
        float                 rotation = 0.f;
        const Texture*        tex = nullptr;
    };

    // Per-Line scene snapshot, refreshed in ensureSceneBuilt alongside
    // lastVisibleEntries_. Lives only for the overlay record's draw
    // loop — neither the deferred shade nor the raster G-buffer touches this.
    struct LineEntry {
        // For Line / LineSegments the `line` pointer is the object; for
        // Points entries it is null and `points` holds the object instead.
        // Keeping a single entry struct (rather than a separate
        // PointEntry) avoids duplicating the overlay walk + geometry
        // upload paths, since both topologies share the same vertex
        // buffer layout (position + optional color).
        Line*    line;
        Points*  points;
        std::array<float, 16> worldMatrix;
        bool     isSegments; // true → LINE_LIST, false → LINE_STRIP (ignored when isPoints)
        bool     isPoints;   // true → POINT_LIST topology, overrides the line topology
    };

    struct OcclBitRange { uint32_t base; uint32_t capacity; };

    // A run of the primary view's DrawInfo records that draw one cluster hierarchy this frame (virtualized
    // geometry, ClusterPass): records [recordFirst, recordFirst + count), and the device addresses of the
    // hierarchy's cluster headers and vertex ids. bucket: the cull mode's bucket (0 back, 1 front, 2 none).
    struct ClusterRunSpec {
        uint64_t clusterAddr = 0;
        uint64_t indexAddr = 0;
        uint32_t recordFirst = 0;
        uint32_t count = 0;
        uint32_t clusterCount = 0;
        uint32_t bucket = 0;
        uint32_t lod0Triangles = 0;// the hierarchy's level-0 triangles: what one instance keeps at most (tau 0)
        uint32_t lod0Clusters = 0;
        float bounds[4] = {0.f, 0.f, 0.f, 0.f};// the mesh's bounding sphere in object space: centre xyz, radius
        float swayPad = 0.f;// EntrySpan::swayPad: the cluster culls widen their spheres by it
    };

    // The groups the G-buffer's draws are sorted into, each one indirect call: by cull mode (back, front, none), the blend
    // decals, and by cull mode again the materials with holes, which are only apart from the first three in a frame drawn
    // by triangle (VisibilityPass).
    inline constexpr int kDrawGroups = 7, kDecalGroup = 3, kHolesGroup = 4;

    // Per-cull-mode dispatch span into indirectCmdBuffers[frame].
    struct DrawGroup {
        VkCullModeFlags cullMode = VK_CULL_MODE_BACK_BIT;
        uint32_t        offset   = 0;// first cmd index (cmd-buffer-relative)
        uint32_t        count    = 0;
    };

}// namespace threepp::vulkan::impl

#endif// THREEPP_VULKAN_SCENE_TYPES_HPP
