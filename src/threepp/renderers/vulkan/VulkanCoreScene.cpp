#include "VulkanCoreImpl.hpp"
#include "SceneBuildFrame.hpp"

#include "CpuPar.hpp"
#include "VulkanCpuPhaseProf.hpp"

#include "threepp/core/Assert.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Windscreen.hpp"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <limits>
#include <optional>
#include <typeindex>
#include <utility>
#include <unordered_map>

#if !defined(THREEPP_NO_SIMD) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define THREEPP_CULL_SSE2
#include <emmintrin.h>
#endif

namespace threepp {

namespace {

    // A hair material's (MaterialWithHair) foliage translucency when it sets none:
    // light through the hair, a glow at its back-lit edges (times its hair share).
    constexpr float kHairTranslucency = 0.25f;

    // Whether a per-mesh deform state still fits what its mesh draws: the same
    // geometry, with the vertex and index counts its buffers and structure were
    // sized from. A mesh given another geometry while the old one lives on
    // elsewhere would otherwise keep the state, and its next refresh write the
    // new vertices into the old buffers.
    template<class State>
    bool deformStateMatches(const State& st, const Mesh& mesh) {
        const auto geom = mesh.geometry();
        if (!geom || !st.blas || st.liveCheck.lock() != geom) return false;
        const auto* pos = geom->template getAttribute<float>("position");
        const auto* idx = geom->getIndex();
        return pos && st.blas->vertexCount == static_cast<uint32_t>(pos->count()) &&
               st.blas->indexCount == (idx ? static_cast<uint32_t>(idx->count()) : 0u);
    }

    // BufferGeometry::drawRange against the one `rec` was drawn and built with,
    // which it takes: whether it moved. No attribute version covers it, and
    // what is made of it (draw records, the BLAS) is the caller's to renew.
    bool takeDrawRange(vulkan::impl::BlasRecord& rec, const BufferGeometry& geom) {
        const auto& dr = geom.drawRange;
        if (rec.lastDrawStart == dr.start && rec.lastDrawCount == dr.count) return false;
        rec.lastDrawStart = dr.start;
        rec.lastDrawCount = dr.count;
        return true;
    }

    // Pre-order walk over the scene graph, as Object3D::traverseVisible, but a
    // hidden node's subtree is entered too, a LOD's hidden levels included: a
    // mesh hidden at run time keeps its entries (MeshEntry::hidden), and the
    // walk must reach it, under a hidden group or level too (a LOD's level
    // switch is then a flip). f(node, effectivelyVisible, underLod) returns
    // whether the node is a LOD. A mesh with several materials is followed by
    // the parts f made for it (vulkan::MaterialParts), then by its children.
    template<class F>
    void walkSceneGraph(Object3D& o, bool parentVisible, bool underLod, const vulkan::MaterialParts& parts, F& f) {
        const bool vis = parentVisible && o.visible;
        const bool isLod = f(o, vis, underLod);
        if (const auto* list = parts.find(o))
            for (Object3D* p : *list) walkSceneGraph(*p, vis, underLod, parts, f);
        for (Object3D* c : o.children) walkSceneGraph(*c, vis, underLod || isLod, parts, f);
    }

    // The same walk, calling post(node) once its subtree is done (the
    // expansion stamps SnapNode::subtreeEnd with it).
    template<class F, class P>
    void walkSceneGraph(Object3D& o, bool parentVisible, bool underLod, const vulkan::MaterialParts& parts, F& f, P& post) {
        const bool vis = parentVisible && o.visible;
        const bool isLod = f(o, vis, underLod);
        if (const auto* list = parts.find(o))
            for (Object3D* p : *list) walkSceneGraph(*p, vis, underLod, parts, f, post);
        for (Object3D* c : o.children) walkSceneGraph(*c, vis, underLod || isLod, parts, f, post);
        post(o);
    }

    // The casts the expansion walk asks of a node and of its material, answered
    // once per dynamic type: typeid is a vtable read, while a dynamic_cast
    // through Object3D's virtual base that fails walks the whole hierarchy
    // (about 0.1 us, and a plain mesh failed about fifteen of them per walk).
    // Only a cast the type is known to pass is still made, for its pointer.
    enum NodeKind : uint32_t {
        kNodeLod = 1u << 0,
        kNodeLine = 1u << 1,
        kNodeLineSegments = 1u << 2,
        kNodePoints = 1u << 3,
        kNodeMesh = 1u << 4,
        kNodeInstanced = 1u << 5,
        kNodeSplat = 1u << 6,
        kNodeSky = 1u << 7,
        kNodeSkinned = 1u << 8,
        kNodeDisplaced = 1u << 9,
        kNodeGrass = 1u << 10,
        kNodeField = 1u << 11,
        kNodeCamera = 1u << 12,
        kNodeLight = 1u << 13,
        kNodeSprite = 1u << 14,
        kNodeWindscreen = 1u << 15,
        kNodeSoft = 1u << 16,
    };
    // Kinds that hold no entry, shown or hidden: the passes that draw them, or
    // are lit by them, take them from the scene census every frame.
    constexpr uint32_t kNodeNoEntries = kNodeCamera | kNodeLight | kNodeSprite;

    uint32_t nodeKind(Object3D& o) {
        static thread_local std::unordered_map<std::type_index, uint32_t> kinds;
        const std::type_index t(typeid(o));
        if (auto it = kinds.find(t); it != kinds.end()) return it->second;
        uint32_t k = 0u;
        if (dynamic_cast<LOD*>(&o)) k |= kNodeLod;
        if (auto* line = dynamic_cast<Line*>(&o)) {
            k |= kNodeLine;
            if (dynamic_cast<LineSegments*>(line)) k |= kNodeLineSegments;
        }
        if (dynamic_cast<Points*>(&o)) k |= kNodePoints;
        if (auto* m = dynamic_cast<Mesh*>(&o)) {
            k |= kNodeMesh;
            if (dynamic_cast<InstancedMesh*>(m)) k |= kNodeInstanced;
            if (dynamic_cast<SplatCloud*>(m)) k |= kNodeSplat;
            if (dynamic_cast<Sky*>(m)) k |= kNodeSky;
            if (dynamic_cast<SkinnedMesh*>(m)) k |= kNodeSkinned;
            if (dynamic_cast<DisplacedMesh*>(m)) k |= kNodeDisplaced;
            if (dynamic_cast<GrassMesh*>(m)) k |= kNodeGrass;
            if (dynamic_cast<ParticleField*>(m)) k |= kNodeField;
            if (dynamic_cast<Windscreen*>(m)) k |= kNodeWindscreen;
            if (dynamic_cast<SoftMesh*>(m) || dynamic_cast<softmesh::Inside*>(m) || dynamic_cast<River*>(m) || dynamic_cast<Hair*>(m)) k |= kNodeSoft;
        }
        if (dynamic_cast<Camera*>(&o)) k |= kNodeCamera;
        if (dynamic_cast<Light*>(&o)) k |= kNodeLight;
        if (dynamic_cast<Sprite*>(&o)) k |= kNodeSprite;
        kinds.emplace(t, k);
        return k;
    }

    // Whether a mesh (of that nodeKind) is drawn by its parts, one per material.
    // Not a mesh whose vertices come from somewhere else than its attributes,
    // or one another pass draws: those keep their first material.
    bool drawnByParts(uint32_t kind, const Mesh& m) {
        if (m.numMaterials() < 2u) return false;
        constexpr uint32_t whole = kNodeSplat | kNodeSky | kNodeDisplaced | kNodeGrass | kNodeField | kNodeWindscreen | kNodeSoft;
        if ((kind & whole) != 0u) return false;
        const auto first = m.material();
        return !(first && first->tetSkinning) && m.userData.count("threepp.gpuSurface") == 0;
    }

    enum MaterialKind : uint32_t {
        kMatWireframe = 1u << 0,
        kMatBasic = 1u << 1,
        kMatEmissive = 1u << 2,
        kMatDisplacement = 1u << 3,// MaterialWithDisplacementMap: may carry a displacementMap
    };

    uint32_t materialKind(const Material& m) {
        static thread_local std::unordered_map<std::type_index, uint32_t> kinds;
        const std::type_index t(typeid(m));
        if (auto it = kinds.find(t); it != kinds.end()) return it->second;
        uint32_t k = 0u;
        if (dynamic_cast<const MaterialWithWireframe*>(&m)) k |= kMatWireframe;
        if (dynamic_cast<const MeshBasicMaterial*>(&m)) k |= kMatBasic;
        if (dynamic_cast<const MaterialWithEmissive*>(&m)) k |= kMatEmissive;
        if (dynamic_cast<const MaterialWithDisplacementMap*>(&m)) k |= kMatDisplacement;
        kinds.emplace(t, k);
        return k;
    }

    // A SkinnedMesh with bones has a posed BLAS of its own. One without a
    // skeleton, or with a skeleton of no bones, is built and traced as a plain
    // mesh. The expansion records which (SceneState::kSnapPosed, and from it
    // MeshEntry::isSkinned), so the structural build and the TLAS fill agree on
    // which instances there are.
    bool hasSkeletonBones(const SkinnedMesh& sm) {
        return sm.skeleton && !sm.skeleton->bones.empty();
    }

    // A Line's or a Points' entry: what the overlay pass draws it from.
    vulkan::impl::LineEntry lineEntryOf(Object3D& o, Line* line, Points* pts) {
        vulkan::impl::LineEntry le{};
        le.line       = line;
        le.points     = pts;
        le.isSegments = line != nullptr && (nodeKind(o) & kNodeLineSegments) != 0u;
        le.isPoints   = pts != nullptr;
        std::memcpy(le.worldMatrix.data(), o.matrixWorld->elements.data(), 64);
        return le;
    }

    // One mesh node's span and its entries, appended to `built`: `proto` holds
    // what every row shares (the mesh, its class and its caches), `localHalf`
    // the half extents of its object-space box (null: it has none). The
    // expansion and the record reuse both build a node through here. With
    // `deferRows` only an InstancedMesh's first row is pushed; the slot path
    // derives the rest. `proto` is scratch: its row fields are overwritten.
    inline vulkan::impl::EntrySpan emitMeshSpan(std::vector<vulkan::impl::MeshEntry>& built,
                                         vulkan::impl::MeshEntry& proto, InstancedMesh* inst,
                                         const Vector3* localHalf, bool boundsValid, bool deferRows) {
        Mesh* m = proto.mesh;
        const Matrix4& meshWorld = *m->matrixWorld;
        vulkan::impl::EntrySpan sp{};
        sp.mesh = m;
        sp.first = static_cast<uint32_t>(built.size());
        sp.meshId = m->id;
        sp.hidden = proto.hidden;
        // Expansion frames hand every span fresh matrices; leaving the flag set
        // keeps the motion-matrix build computing real deltas (vs the remapped
        // prev worlds) on rebuild frames — a spawn burst must not blank the
        // movers' motion vectors for a frame.
        sp.movedThisFrame = true;
        sp.meshWorld = {};
        std::memcpy(sp.meshWorld.data(), meshWorld.elements.data(), 64);
        sp.localRadius = proto.boundsRadius;
        if (localHalf) {
            sp.localCenter[0] = proto.boundsCenter[0];
            sp.localCenter[1] = proto.boundsCenter[1];
            sp.localCenter[2] = proto.boundsCenter[2];
            sp.localHalf[0]   = localHalf->x;
            sp.localHalf[1]   = localHalf->y;
            sp.localHalf[2]   = localHalf->z;
            sp.localBoundsValid = boundsValid;
        }
        if (inst && inst->count() > 0) {
            sp.inst           = inst;
            sp.instMatVersion = inst->instanceMatrix()->version;
            // so that the first edit already goes by the rows it recorded
            sp.rowsCount      = static_cast<uint32_t>(inst->count());
            // Read the instance matrices straight off the attribute rather than
            // through getMatrixAt. The loop stops at count(), and setCount()
            // clamps count() to the buffer capacity that getMatrixAt
            // range-checks against, so that check can only ever pass here; the
            // assert keeps it in debug builds in case the invariant is ever
            // broken upstream.
            const auto& instArr = inst->instanceMatrix()->array();
            THREEPP_ASSERT(instArr.size() >= inst->count() * 16u);
            proto.isInstanced = true;
            Matrix4 instMat;
            Matrix4 world;
            const size_t jEnd = deferRows ? size_t(1) : inst->count();
            for (size_t j = 0; j < jEnd; ++j) {
                std::memcpy(instMat.elements.data(), instArr.data() + j * 16u, 64);
                world.multiplyMatrices(meshWorld, instMat);
                proto.instanceIndex = static_cast<uint32_t>(j);
                std::memcpy(proto.worldMatrix.data(), world.elements.data(), 64);
                built.push_back(proto);
            }
            sp.count = static_cast<uint32_t>(inst->count());
            sp.rowsDeferred = deferRows;
        } else {
            proto.instanceIndex = 0u;
            std::memcpy(proto.worldMatrix.data(), meshWorld.elements.data(), 64);
            built.push_back(proto);
            sp.count = 1u;
        }
        return sp;
    }

}// namespace

// The displacement a plain static mesh's material asks for, or nothing:
// a displacementMap with a CPU image, on a geometry with the normals and
// uv it moves along and reads at (see Impl::DisplacementSpec). Deformers
// own their vertex buffers and are left as they are.
bool VulkanRenderer::Impl::displacementSpecOf(Mesh& m, bool morphed, DisplacementSpec& d) const {
            if (morphed) return false;
            if (nodeKind(m) & (kNodeSkinned | kNodeDisplaced | kNodeGrass | kNodeField | kNodeSplat | kNodeSky | kNodeSoft))
                return false;
            const auto mat = m.material();
            if (!mat || !(materialKind(*mat) & kMatDisplacement) || mat->tetSkinning) return false;
            const auto* dm = dynamic_cast<const MaterialWithDisplacementMap*>(mat.get());
            if (!dm || !dm->displacementMap) return false;
            const auto geom = m.geometry();
            if (!geom || !geom->hasAttribute("normal") || !geom->hasAttribute("uv")) return false;
            Texture& tex = *dm->displacementMap;
            if (tex.matrixAutoUpdate) tex.updateMatrix();
            d = DisplacementSpec{};
            d.geom = geom;
            d.map = dm->displacementMap;
            d.scale = dm->displacementScale;
            d.bias = dm->displacementBias;
            std::copy(tex.matrix.elements.begin(), tex.matrix.elements.end(), d.uvTransform.begin());
            d.wrapS = tex.wrapS;
            d.wrapT = tex.wrapT;
            d.nearest = tex.magFilter == Filter::Nearest;
            // Refined (EdgeRefine) when the knob is on and the geometry is drawn
            // whole by one transform: an InstancedMesh has no one distance to
            // the focus, and groups / a draw range name the geometry's own
            // indices, which the refinement renumbers.
            d.refine = dispPixelEdge_ > 0.f && !(nodeKind(m) & kNodeInstanced) && geom->groups.empty() &&
                       geom->drawRange.start == 0 && geom->drawRange.count >= std::numeric_limits<int>::max() / 2;// BufferGeometry's default: all
            if (d.refine) {
                d.edge = dispCamera_;
                const auto& w = m.matrixWorld->elements;
                std::copy(w.begin(), w.end(), d.edge.world.begin());
                const float sx = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                const float sy = std::sqrt(w[4] * w[4] + w[5] * w[5] + w[6] * w[6]);
                const float sz = std::sqrt(w[8] * w[8] + w[9] * w[9] + w[10] * w[10]);
                d.edge.reach = d.reach() * std::max({sx, sy, sz});
                d.edge.pixelEdge = dispPixelEdge_;
                d.edge.minEdge = dispMinEdge_;
                d.edge.frustum = dispFrustum_;
            }
            // FNV-1a over everything the displaced positions depend on.
            uint64_t h = 1469598103934665603ull;
            const auto mix = [&h](const void* p, size_t n) {
                const auto* c = static_cast<const unsigned char*>(p);
                for (size_t i = 0; i < n; ++i) h = (h ^ c[i]) * 1099511628211ull;
            };
            const Texture* tp = &tex;
            const unsigned int ver = tex.version();
            const unsigned int dims[2] = {tex.image().width(), tex.image().height()};
            const int modes[3] = {static_cast<int>(d.wrapS), static_cast<int>(d.wrapT), d.nearest ? 1 : 0};
            mix(&tp, sizeof(tp));
            mix(&ver, sizeof(ver));
            mix(dims, sizeof(dims));
            mix(&d.scale, sizeof(d.scale));
            mix(&d.bias, sizeof(d.bias));
            mix(d.uvTransform.data(), sizeof(float) * d.uvTransform.size());
            mix(modes, sizeof(modes));
            if (d.refine) {
                mix(&dispRefineEpoch_, sizeof(dispRefineEpoch_));
                mix(&d.edge.pixelEdge, sizeof(d.edge.pixelEdge));
                mix(&d.edge.minEdge, sizeof(d.edge.minEdge));
                mix(&d.edge.frustum, sizeof(d.edge.frustum));
            }
            d.signature = h | 1u;// never 0: 0 means "not displaced"
            return true;
        }

const VulkanRenderer::Impl::DisplacementSpec* VulkanRenderer::Impl::noteDisplacement(Mesh& m) {
            const BufferGeometry* g = m.geometry().get();
            DisplacementSpec spec;
            if (!displacementSpecOf(m, isMorphedMesh(m), spec)) {
                // Its material no longer displaces: the spec goes if this mesh
                // set it (another mesh sharing the geometry may have).
                if (const auto it = geomDisplacement_.find(g);
                    it != geomDisplacement_.end() && it->second.owner == &m && it->second.ownerId == m.id)
                    geomDisplacement_.erase(it);
                return nullptr;
            }
            spec.owner = &m;
            spec.ownerId = m.id;
            auto& slot = geomDisplacement_[g];
            if (slot.signature != 0u && slot.signature != spec.signature && slot.geom.lock().get() == g) {
                THREEPP_LOG_ONCE(vulkan::kLogDisplacement, Warn) << "one geometry is drawn with two different displacementMaps; "
                                                                    "the last mesh walked displaces it for both";
            }
            slot = std::move(spec);
            return &slot;
        }

bool VulkanRenderer::Impl::displacementChanged(Mesh& m) {
            const auto mat = m.material();
            if (geomDisplacement_.empty() && (!mat || !(materialKind(*mat) & kMatDisplacement))) return false;
            const BufferGeometry* g = m.geometry().get();
            DisplacementSpec spec;
            const bool has = displacementSpecOf(m, isMorphedMesh(m), spec);
            const uint64_t now = has ? spec.signature : 0u;
            // A mesh that shares the geometry and does not displace it has no
            // say while the one that does is another (noteDisplacement).
            if (!has) {
                if (const auto it = geomDisplacement_.find(g);
                    it != geomDisplacement_.end() && (it->second.owner != &m || it->second.ownerId != m.id))
                    return false;
            }
            // Against what the record was built with: geomDisplacement_ may
            // already hold this frame's spec, noted by a walk that recorded
            // the mesh anew.
            const auto rit = blasCache.find(g);
            const uint64_t built = rit != blasCache.end() ? rit->second->dispSig : displacementSignatureOf(g);
            if (now == built) return false;
            if (has) {
                spec.owner = &m;
                spec.ownerId = m.id;
                geomDisplacement_[g] = std::move(spec);
            }
            else geomDisplacement_.erase(g);
            return true;
        }

void VulkanRenderer::Impl::captureDisplacementFocus(Camera& camera) {
            // Where this build renders from, and what one output pixel spans
            // there: an angle under a perspective camera, a length under an
            // orthographic one.
            camera.updateMatrixWorld();
            Vector3 eye;
            eye.setFromMatrixPosition(*camera.matrixWorld);
            vulkan::ScreenEdgeTest& c = dispCamera_;
            c.eye = {eye.x, eye.y, eye.z};
            const auto& vi = camera.matrixWorldInverse.elements;
            std::copy(vi.begin(), vi.end(), c.view.begin());
            const float h = static_cast<float>(std::max(1u, ctx->swapchainExtent().height));
            c.pixelAngle = c.orthoPixel = c.halfX = c.halfY = 0.f;
            if (auto* pc = camera.as<PerspectiveCamera>()) {
                c.halfY = std::tan(0.5f * pc->getEffectiveFOV() * math::DEG2RAD);
                c.halfX = c.halfY * pc->aspect;
                c.pixelAngle = 2.f * c.halfY / h;
            } else if (auto* oc = camera.as<OrthographicCamera>()) {
                const float z = std::max(oc->zoom, 1e-6f);
                c.halfX = 0.5f * (oc->right - oc->left) / z;
                c.halfY = 0.5f * (oc->top - oc->bottom) / z;
                c.orthoPixel = 2.f * c.halfY / h;
            }
        }

uint32_t VulkanRenderer::Impl::materialStateBits(const Material* mat, const MaterialWithWireframe* wf,
                                                 const MeshBasicMaterial* basic) {
            uint32_t bits = 0u;
            const bool wire = wf && wf->wireframe;
            if (wire) bits |= kSnapWire;
            if (!mat) return bits;
            if (mat->tetSkinning && mat->tetTexture != nullptr) bits |= kSnapTet;
            // Unlit transparent untextured mesh → raster overlay routing (see
            // kSnapUiBlend). Textured basics (a map or an alphaMap) stay
            // traced — the overlay fill pipelines have no sampler. Vertex-colored ones route too, via
            // the overlayMeshColoredPipelines / line-geometry-cache path
            // (drawOverlayMesh); before that path existed they stayed in the
            // G-buffer and rendered opaque, ignoring transparent/opacity.
            if (!wire && basic && basic->transparent && !basic->map && !basic->alphaMap) bits |= kSnapUiBlend;
            // ParticleSprites billboard mesh — detected by the unique material-name
            // marker (cheap: a length-mismatch reject for the empty-named common
            // case). Routed to the dedicated billboard pass and excluded from the
            // traced/rasterized scene.
            if (mat->name == kParticleMaterialName) bits |= kSnapParticle;
            // material()->visible == false (see recordSceneNode). [[#mat-visible]]
            if (!mat->visible) bits |= kSnapMatHidden;
            return bits;
        }

uint32_t VulkanRenderer::Impl::nodeStateBits(const Object3D& o, const Mesh* mesh, uint32_t kinds) const {
            uint32_t bits = layersShown(o, cameraLayers_) ? 0u : kSnapMatHidden;
            if (overlayLayer_ >= 0 && layerOptIn(o, static_cast<unsigned>(overlayLayer_))) bits |= kSnapOverlay;
            // A windscreen is never traced or rasterized into the G-buffer: the
            // overlay pass draws it over the finished picture (WindscreenPass).
            if ((kinds & kSnapWindscreen) != 0u) bits |= kSnapOverlay;
            if (layerOptIn(o, VulkanRenderer::kSensorOnlyLayer)) bits |= kSnapSensorOnly;
            if ((kinds & kSnapSkinned) != 0u && hasSkeletonBones(static_cast<const SkinnedMesh&>(*mesh))) bits |= kSnapPosed;
            return bits;
        }

uint32_t VulkanRenderer::Impl::snapMeshFlags(Mesh& m, const SnapNode& sn) const {
            uint32_t fl = kSnapKindMesh;
            if (sn.geomB) {
                if (sn.geomB->hasAttribute("position")) fl |= kSnapHasPos;
                if (sn.geomB->hasAttribute("normal")) fl |= kSnapHasNorm;
            }
            const uint32_t kind = nodeKind(m);
            if ((kind & kNodeSkinned) != 0u) fl |= kSnapSkinned;
            if ((kind & kNodeWindscreen) != 0u) fl |= kSnapWindscreen;
            return fl | materialStateBits(sn.mat, sn.wf, sn.basic) | nodeStateBits(m, &m, fl);
        }

bool VulkanRenderer::Impl::hadEntriesBefore(SceneWalkOut& w, const Mesh& mesh) {
            // Meshes that had entries before this walk, by address and id
            // (eligible spans only, see MeshEntry::hidden): hidden now, they
            // keep their entries, hidden, so a visibility toggle is no
            // structural change. Built when the walk meets the first hidden mesh.
            if (!w.shownBeforeBuilt) {
                w.shownBeforeBuilt = true;
                for (const auto& s : entrySpans_) {
                    const MeshEntry& e0 = lastVisibleEntries_[s.first];
                    if ((e0.isOverlay && !e0.isWindscreen) || e0.isParticleField) continue;
                    w.shownBefore.emplace(s.mesh, s.meshId);
                }
            }
            const auto it = w.shownBefore.find(&mesh);
            return it != w.shownBefore.end() && it->second == mesh.id;
        }

// An invisible parent hides its whole subtree: no entry under it except a
// mesh that keeps its own hidden ones (walkSceneGraph), matching three.js /
// GLRenderer. Plain `traverse` would leak children of hidden groups into the
// scene/overlay passes. Pushes exactly one SnapNode.
void VulkanRenderer::Impl::recordSceneNode(SceneWalkOut& w, Object3D& o, bool vis, bool underLod,
                                           Camera& camera) {
            // A hidden mesh has entries, hidden, when it had them before or
            // Object3D::resident asks for them up front (so its first show is
            // the same in-place flip as any later one). A LOD's level keeps the
            // entries it had (a switch back is a flip); resident does not apply
            // under a LOD.
            const auto entriesWhileHidden = [&](const Mesh& mesh, bool ul) {
                return (!ul && mesh.resident) || hadEntriesBefore(w, mesh);
            };
            SnapNode sn{};
            sn.obj = &o;
            sn.objId = o.id;
            sn.parent = o.parent;
            // three.js parity — LOD level selection (GLRenderer::
            // projectObject runs lod.update(camera) as it projects).
            // traverseVisible is PRE-ORDER: this LOD's children are
            // visited after this callback, so the rest of this walk
            // already sees the level picked for this frame's camera.
            // Recorded with a typed view + kSnapLod so the replay walk
            // re-runs the selection cast-free (Object3D is a virtual
            // base — the replay cannot static_cast down).
            const uint32_t kind = nodeKind(o);
            if (kind & kNodeLod) {
                auto* lod = dynamic_cast<LOD*>(&o);
                if (lod->autoUpdate && vis) lod->update(camera);
                sn.lod   = lod;
                sn.flags = kSnapKindOther | kSnapLod;
                w.snap.push_back(sn);
                return;
            }
            // Line / LineSegments: never part of the traced/rasterized
            // scene, always overlay.
            // Collected before the Mesh dispatch so subclasses don't
            // accidentally route through the Mesh path.
            if ((kind & kNodeLine) && vis) {
                auto* line = dynamic_cast<Line*>(&o);
                auto geom = line->geometry();
                sn.flags = kSnapKindLine;
                sn.line  = line;
                sn.geom  = geom.get();
                sn.geomB = geom.get();
                if (geom) sn.geomId = geom->id;
                if (geom) sn.attrVer = geom->attributesVersion();
                const bool matHidden = (line->material() && !line->material()->visible) || !layersShown(*line, primaryLayers_);
                if (matHidden) sn.flags |= kSnapMatHidden;
                if (!matHidden && geom && geom->hasAttribute("position")) {
                    sn.flags |= kSnapHasPos;
                    w.lines.push_back(lineEntryOf(*line, line, nullptr));
                }
                w.snap.push_back(sn);
                return;// Lines aren't Meshes; nothing more to do
            }
            // Points (point clouds) — never part of the traced/rasterized
            // scene, always rasterise as POINT_LIST in the overlay pass.
            // Shares the same geometry cache as Line via the
            // BufferGeometry* key.
            if ((kind & kNodePoints) && vis) {
                auto* pts = dynamic_cast<Points*>(&o);
                auto geom = pts->geometry();
                sn.flags = kSnapKindPoints;
                sn.pts   = pts;
                sn.geom  = geom.get();
                sn.geomB = geom.get();
                if (geom) sn.geomId = geom->id;
                if (geom) sn.attrVer = geom->attributesVersion();
                const bool matHidden = (pts->material() && !pts->material()->visible) || !layersShown(*pts, primaryLayers_);
                if (matHidden) sn.flags |= kSnapMatHidden;
                if (!matHidden && geom && geom->hasAttribute("position")) {
                    sn.flags |= kSnapHasPos;
                    w.lines.push_back(lineEntryOf(*pts, nullptr, pts));
                }
                w.snap.push_back(sn);
                return;
            }
            auto* m = (kind & kNodeMesh) ? dynamic_cast<Mesh*>(&o) : nullptr;
            // Several materials: its parts are met next (walkSceneGraph), and
            // hold the entries. Hidden and not made yet, they wait.
            const bool byParts = m && drawnByParts(kind, *m);
            if (byParts && (vis || entriesWhileHidden(*m, underLod) || materialParts_.find(*m))) {
                materialParts_.sync(*m);
                sn.mesh  = m;
                sn.flags = kSnapKindOther | kSnapParts;
                w.snap.push_back(sn);
                return;
            }
            if (m && !byParts) materialParts_.forget(*m);// it has one material again
            // Hidden: kind Other, pointer identity only, unless it has
            // entries while hidden (see entriesWhileHidden above).
            if (!m || (!vis && !entriesWhileHidden(*m, underLod))) {
                w.snap.push_back(sn);// kind Other: pointer identity only
                return;
            }
            // Hybrid overlay (raster-only) classification. Wireframe-
            // flagged materials and overlay-layer membership both route
            // the mesh to the post-TAA raster overlay pass and exclude
            // it from the traced/rasterized scene (TLAS, raster G-buffer,
            // emissive NEE). The scene render can't see/shadow overlay
            // meshes — they're pure debug visuals.
            const MaterialWithWireframe* wf = nullptr;
            if (auto mat = m->material(); mat && (materialKind(*mat) & kMatWireframe)) {
                wf = dynamic_cast<MaterialWithWireframe*>(mat.get());
            }
            auto* inst = (kind & kNodeInstanced) ? dynamic_cast<InstancedMesh*>(m) : nullptr;
            sn.mesh      = m;
            sn.inst      = inst;
            sn.geom      = m->geometry().get();
            sn.geomB     = m->geometry().get();
            sn.mat       = m->material().get();
            sn.geomId    = sn.geomB ? sn.geomB->id : 0u;
            sn.matId     = sn.mat ? sn.mat->id : 0u;
            sn.wf        = wf;
            sn.basic     = sn.mat && (materialKind(*sn.mat) & kMatBasic)
                                   ? dynamic_cast<const MeshBasicMaterial*>(sn.mat)
                                   : nullptr;
            sn.instCount = inst ? static_cast<int32_t>(inst->count()) : -1;
            sn.flags     = snapMeshFlags(*m, sn);
            // material()->visible == false: record the full mesh node (so a
            // re-show is caught by the replay walk) but build no entries, so
            // the TLAS / raster G-buffer / overlay / emissive NEE never see it.
            // Unless it has entries while hidden (entriesWhileHidden):
            // hidden either way, it has them, hidden (MeshEntry::hidden).
            // [[#mat-visible]]
            const bool matHidden = (sn.flags & kSnapMatHidden) != 0u;
            if (sn.geomB) sn.attrVer = sn.geomB->attributesVersion();
            w.snap.push_back(sn);
            const size_t snIdx = w.snap.size() - 1;
            const bool hidden = !vis || matHidden;
            if (hidden && !entriesWhileHidden(*m, underLod)) return;
            // No instances: nothing to draw, as on GL. The node keeps the count
            // it was recorded with, so a setCount records it anew.
            if (inst && inst->count() == 0) return;
            // SplatClouds are composited by the compute tile rasterizer
            // (SplatPass), not by the G-buffer. The unit quad they carry is
            // a GL-backend implementation detail — it has no normals and
            // describes no surface — so it is recorded in the snapshot (an
            // add/remove still invalidates the scene) and then dropped
            // before any entry, BLAS or TLAS instance is built from it.
            if (kind & kNodeSplat) return;
            // A threepp::Sky is the environment, not a mesh. Its dome is a
            // 1000 m box carrying a ShaderMaterial no deferred path shades;
            // as a mesh it sealed the scene in a dark room — the box's
            // inside on every pixel, every sun and GI ray stopped by it.
            // Noted for the env refresh (refreshEnvTextureFromScene bakes
            // it, vulkan/SkyBake) and dropped here, as a SplatCloud is.
            if (kind & kNodeSky) {
                w.snap[snIdx].flags |= kSnapNoDelta;
                if (!hidden) skySeen_ = dynamic_cast<Sky*>(m);// a resident hidden one gets this far
                return;
            }
            auto geom = m->geometry();
            if (!geom || !geom->hasAttribute("position")) return;
            // Particle billboard meshes are excluded from the traced/
            // rasterized scene exactly like overlays (kSnapParticle folds
            // into isOverlay so every
            // `if (en.isOverlay) continue;` guard applies) but carry their
            // own isParticle flag so the billboard pass claims them and the
            // overlay-mesh loop skips them.
            const bool isParticle = (sn.flags & kSnapParticle) != 0u;
            const bool isOverlay = (sn.flags & (kSnapWire | kSnapOverlay | kSnapParticle | kSnapUiBlend)) != 0u;
            // Sensor-only geometry (kSensorOnlyLayer): still a full scene
            // entry — BLAS, descs, TLAS instance — because the lidar reads
            // those tables. Only the raster views it reaches and the ray
            // masks that include it differ.
            const bool sensorOnly = (sn.flags & kSnapSensorOnly) != 0u;
            // One-shot type probes: an N-instance InstancedMesh pays them
            // once (nodeKind), not N times — and on snapshot-match frames
            // not at all (the cached entry flags are reused). Consumed by
            // raster pass loops, resolveBlasForEntry, TLAS refit, and
            // dirty-detection.
            const bool isSkinned   = (w.snap[snIdx].flags & kSnapPosed) != 0u;
            const bool isDisplaced = (kind & kNodeDisplaced) != 0u;
            const bool isGrass     = (kind & kNodeGrass) != 0u;
            // A ParticleField expands to exactly one entry whatever its
            // capacity — the property the type exists to provide. It is
            // classified here rather than dropped like SplatCloud because it
            // must reach the entry list: it is the field's one entry that
            // carries the world matrix, the entry index the FieldDesc
            // publishes as instanceCustomIndex, and (from phase 1) the one
            // indirect draw. Its Mesh geometry is a zero-area placeholder
            // (see ParticleField.cpp), so the machinery below builds it a
            // harmless one-triangle BLAS and one desc slot apiece, and the
            // field draws no pixels until a representation is switched on.
            ParticleField* particleField = (kind & kNodeField) ? dynamic_cast<ParticleField*>(m) : nullptr;
            const bool isParticleField = (particleField != nullptr);
            // Their passes read no MeshEntry::hidden: hidden, they have no
            // entries, and to hide or show them re-expands the scene. A
            // windscreen's does (prepareWindscreens): it is hidden, shown and
            // removed in place, as a mesh is, so a car's glass comes and goes
            // with the view without a new list.
            const bool isWindscreen = (kind & kNodeWindscreen) != 0u;
            const bool reExpands    = (isOverlay && !isWindscreen) || isParticleField;
            if (reExpands) w.snap[snIdx].flags |= kSnapNoDelta;
            if (hidden && reExpands) return;
            const bool isMorphed   = isMorphedMesh(*m);
            // Tet-skinned PhysX soft body — detected via the material flag set by
            // SoftBody::enableGpuSkinning() (which also carries the per-frame tet
            // texture and the static tetIndex/tetWeight/tetRestInv* attributes).
            // Mutually exclusive with the other deformers. A SoftMesh takes the
            // same path, with its own solver in place of the skinning.
            const bool isTet = !isSkinned && !isDisplaced && !isGrass && !isMorphed &&
                               ((kind & kNodeSoft) != 0u ||
                                (m->material() && m->material()->tetSkinning &&
                                 m->material()->tetTexture != nullptr));
            // Zero-copy vertex interop (enableVertexInterop). One blasCache
            // probe per MESH, not per instance — the same budget the type
            // probes above spend, and for the same payoff: the two
            // CPU-bounds culls read a bool instead of hashing per entry.
            bool isVertexInterop = false;
            if (!isSkinned && !isDisplaced && !isGrass && !isMorphed && !isTet &&
                !isParticleField) {
                if (auto ig = m->geometry()) {
                    auto ic = blasCache.find(ig.get());
                    isVertexInterop = (ic != blasCache.end() && ic->second->interop);
                }
            }
            // Cached once per Mesh, shared by every instance entry (see the
            // MeshEntry field doc).
            const MaterialWithEmissive* emissiveMat = nullptr;
            if (auto mat = m->material(); mat && (materialKind(*mat) & kMatEmissive)) {
                emissiveMat = dynamic_cast<MaterialWithEmissive*>(mat.get());
            }
            if (!geom->boundingBox) geom->computeBoundingBox();
            Vector3 boundsCenter;
            float boundsRadius = 0.f;
            if (geom->boundingBox) {
                boundsCenter = geom->boundingBox->getCenter();
                boundsRadius = geom->boundingBox->getSize().length() * 0.5f;
            }
            // A material displacementMap (noteDisplacement): the record's
            // positions move by up to its reach, so the bounds below grow by
            // it.
            const DisplacementSpec* disp = noteDisplacement(*m);
            // The record's own box once it is built for this spec (boundsOf);
            // before that, the geometry's grown by the spec's reach.
            Box3 dispBox;
            bool dispExact = false;
            float dispReach = 0.f;
            if (disp) {
                if (const auto rit = blasCache.find(geom.get());
                    rit != blasCache.end() && rit->second->dispSig == disp->signature)
                    dispExact = boundsOf(*geom, dispBox);
                if (dispExact) {
                    boundsCenter = dispBox.getCenter();
                    boundsRadius = dispBox.getSize().length() * 0.5f;
                } else {
                    dispReach = disp->reach();
                    boundsRadius += dispReach;
                }
            }
            // First-person viewmodel probe: is this mesh parented under a
            // Camera? Such geometry sits at the eye and must not occlude
            // (see MeshEntry::camAttached / kRayMaskNoShadow). One ancestor
            // walk per Mesh per full expansion.
            bool camAttached = false;
            for (auto* p = m->parent; p; p = p->parent) {
                if (nodeKind(*p) & kNodeCamera) {
                    camAttached = true;
                    break;
                }
            }
            MeshEntry proto{};
            proto.mesh            = m;
            proto.isOverlay       = isOverlay;
            proto.isParticle      = isParticle;
            proto.isWindscreen    = isWindscreen;
            proto.isSkinned       = isSkinned;
            proto.isDisplaced     = isDisplaced;
            proto.isGrass         = isGrass;
            proto.isMorphed       = isMorphed;
            proto.isTet           = isTet;
            proto.isVertexInterop = isVertexInterop;
            proto.isDisplacementMapped = disp != nullptr;
            proto.isParticleField = isParticleField;
            proto.camAttached     = camAttached;
            proto.sensorOnly      = sensorOnly;
            proto.hidden          = hidden;
            proto.emissiveMat     = emissiveMat;
            proto.geomKey         = geom.get();
            proto.boundsCenter[0] = boundsCenter.x;
            proto.boundsCenter[1] = boundsCenter.y;
            proto.boundsCenter[2] = boundsCenter.z;
            proto.boundsRadius    = boundsRadius;
            Vector3 half;
            if (geom->boundingBox) {
                half = (dispExact ? dispBox.getSize() : geom->boundingBox->getSize()) * 0.5f;
                half.addScalar(dispReach);
            }
            const bool deferRows = inst && inst->count() > 0 && w.lazyRows && hadEntriesBefore(w, *m);
            // A displacementMap record not built yet: the reach-grown box
            // stands in, and the next cull re-derives the exact one.
            EntrySpan sp = emitMeshSpan(w.built, proto, inst, geom->boundingBox ? &half : nullptr,
                                        !disp || dispExact, deferRows);
            if (deferRows) w.anyRowsDeferred = true;
            if (isParticleField) {
                // The placeholder geometry's bounds describe a point at the
                // field's origin and say nothing about where the particles
                // are, so publish "no bounds" rather than a wrong box. The
                // frustum cull default-includes the span on the same flag.
                sp.localBoundsValid = false;
                sp.localRadius      = 0.f;
                sp.aabbValid        = false; sp.cullPartial = false;
                w.fields.emplace_back(particleField, sp.first);
            }
            // A visibility flip of this mesh is applied in place by the
            // replay walk (setSpanHidden); the other overlays and fields
            // re-expand.
            if (!reExpands) {
                w.snap[snIdx].spanIndex = static_cast<int32_t>(w.spans.size());
            }
            w.spans.push_back(sp);
            // Room to grow (VulkanCoreSlots.cpp): an InstancedMesh whose
            // count can rise is laid out with free slots after it, so a
            // setCount is a slot edit in place and not a move.
            if (!slotsDisabled() && !w.lazyRows && !isOverlay && !isParticle) {
                const uint32_t slack = slotSlackFor(sp, sp.count);
                if (slack > 0u) {
                    const uint32_t first = static_cast<uint32_t>(w.built.size());
                    w.built.resize(w.built.size() + slack, slotFreeEntry());
                    w.spans.push_back(slotFreeSpan(first, slack, 0u));
                }
            }
        }

bool VulkanRenderer::Impl::snapNodeUnchanged(const SnapNode& sn, Object3D& o, bool vis, bool underLod,
                                             Camera& camera, bool& flip, SnapFlip& f) {
            flip = false;
            const uint32_t kind = sn.flags & kSnapKindMask;
            const bool isLod = (sn.flags & kSnapLod) != 0u;
            // Recorded under a LOD or not: the walk enters the same subtrees.
            // Object3D::resident changed: the expansion decides which
            // hidden meshes have entries.
            if (((sn.flags & kSnapUnderLod) != 0u) != underLod ||
                ((sn.flags & kSnapResident) != 0u) != o.resident)
                return false;
            // Its effective visibility flipped. Only a mesh with entries
            // flips in place (below); any other node re-expands: a group's
            // own flip, a line, a mesh hidden before it was ever shown (no
            // entries yet, unless Object3D::resident), anything under a
            // LOD.
            const bool visFlip = ((sn.flags & kSnapHidden) != 0u) == vis;
            if (kind == kSnapKindOther) {
                if (visFlip) return false;
                // Several materials still, and the parts as they were: a new
                // list or another geometry in one is a change.
                if ((sn.flags & kSnapParts) != 0u)
                    return drawnByParts(nodeKind(o), *sn.mesh) && !materialParts_.sync(*sn.mesh);
                // LOD parity (see the full pass): re-run level selection
                // every frame. Pre-order walk ⇒ the mutation lands before
                // this LOD's children are visited, so a level switch flips
                // a child's visibility under the LOD ⇒ a changed child ⇒ the
                // re-expansion picks up the new level's meshes.
                if (isLod && vis && sn.lod->autoUpdate) sn.lod->update(camera);
                return true;// otherwise pointer identity is all we need
            }
            // Same object at the same address ⇒ same dynamic type — the
            // typed pointers recorded by the full pass are still valid, so
            // the walk pays zero dynamic_casts. attributesVersion()
            // unchanged ⇒ the hasPos/hasNorm flag bits are still valid
            // without re-doing the string-keyed attribute lookups.
            if (kind == kSnapKindLine || kind == kSnapKindPoints) {
                auto geom = sn.line ? sn.line->geometry() : sn.pts->geometry();
                auto matL = sn.line ? sn.line->material() : sn.pts->material();
                const bool matHidden = (matL && !matL->visible) || !layersShown(o, primaryLayers_);
                return !(visFlip || geom.get() != sn.geom || (geom && geom->id != sn.geomId) ||
                         (sn.geomB && sn.geomB->attributesVersion() != sn.attrVer) ||
                         matHidden != ((sn.flags & kSnapMatHidden) != 0u));
            }
            Mesh* m = sn.mesh;
            if (m->numMaterials() > 1u && drawnByParts(nodeKind(o), *m)) return false;// it had one
            {
                const auto geomNow = m->geometry();
                const auto matNow = m->material();
                if (geomNow.get() != sn.geom || matNow.get() != sn.mat ||
                    (geomNow && geomNow->id != sn.geomId) ||
                    (matNow && matNow->id != sn.matId))
                    return false;
            }
            // An attribute added/replaced/removed: the full pass re-derives.
            if (sn.geomB && sn.geomB->attributesVersion() != sn.attrVer) return false;
            // A texture swapped on its material (a bumped version and a map
            // that is not the one its rows hold): the full pass, whose slot
            // edit places the mesh again. Only read on a version bump; a
            // values-only change stays on this path (the lean diff).
            if (sn.spanIndex >= 0 && sn.mat && static_cast<size_t>(sn.spanIndex) < entrySpans_.size()) {
                const MeshFingerprint& fp0 = prevSceneFingerprint[entrySpans_[sn.spanIndex].first];
                if (sn.mat->version() != fp0.matVersion && texSetOf(*m) != fp0.tex)
                    return false;
            }
            // The state no version covers — plain reads, no lookups. The
            // pointed-to material is alive (the mesh holding it just
            // compared equal) and its dynamic type is fixed. A material
            // hidden or shown is a flip, below; anything else is a change.
            const uint32_t state = materialStateBits(sn.mat, sn.wf, sn.basic) | nodeStateBits(o, sn.mesh, sn.flags);
            if (((state ^ sn.flags) & ((kSnapMaterialState & ~kSnapMatHidden) | kSnapNodeState)) != 0u)
                return false;
            if (sn.instCount >= 0 &&
                sn.inst->count() != static_cast<size_t>(sn.instCount))
                return false;
            // nullptr ⇒ no material ⇒ treated as visible. [[#mat-visible]]
            const bool matHidden = (state & kSnapMatHidden) != 0u;
            if (visFlip || matHidden != ((sn.flags & kSnapMatHidden) != 0u)) {
                if (sn.spanIndex < 0) return false;
                // A span whose hidden admission has not landed has no record
                // and default rows: flipped visible in place it would draw
                // nothing until the pump lands it (a hole where a staged
                // terrain tile swaps in). Its first show takes the full
                // path, whose slot edit admits it as a visible mesh.
                if (vis && !matHidden && static_cast<size_t>(sn.spanIndex) < entrySpans_.size() &&
                    entrySpans_[sn.spanIndex].admitPending)
                    return false;
                flip = true;
                f.hidden = !vis;
                f.matHidden = matHidden;
            }
            return true;
        }

bool VulkanRenderer::Impl::sceneSnapshotMatches(Object3D& scene, Camera& camera) {
            if (!sceneBuilt_ || sceneSnapshot_.empty()) return false;
            if (prevSceneFingerprint.size() != lastVisibleEntries_.size()) return false;
            size_t cur = 0;
            bool ok = true;
            // Visibility flips of meshes that have entries, applied in place once
            // the WHOLE walk matched: a mismatch further on takes the full
            // re-expansion, which must see the entries as they were.
            static thread_local std::vector<SnapFlip> flips;
            flips.clear();
            auto visit = [&](Object3D& o, bool vis, bool underLod) -> bool {
                if (!ok) return false;
                // Address AND id: see SnapNode. `o` is live, so reading its id is
                // safe whatever used to be at this address.
                if (cur >= sceneSnapshot_.size() || sceneSnapshot_[cur].obj != &o ||
                    sceneSnapshot_[cur].objId != o.id) {
                    ok = false;
                    return false;
                }
                const size_t snIdx = cur;
                const SnapNode& sn = sceneSnapshot_[cur++];
                bool flip = false;
                SnapFlip f;
                if (!snapNodeUnchanged(sn, o, vis, underLod, camera, flip, f)) {
                    ok = false;
                    return false;
                }
                if (flip) {
                    f.snIdx = snIdx;
                    flips.push_back(f);
                }
                return (sn.flags & kSnapKindMask) == kSnapKindOther && (sn.flags & kSnapLod) != 0u;
            };
            walkSceneGraph(scene, true, false, materialParts_, visit);
            ok = ok && cur == sceneSnapshot_.size();
            if (ok) {
                for (const SnapFlip& f : flips) {
                    SnapNode& sn = sceneSnapshot_[f.snIdx];
                    sn.flags = (sn.flags & ~(kSnapHidden | kSnapMatHidden)) |
                               (f.hidden ? kSnapHidden : 0u) | (f.matHidden ? kSnapMatHidden : 0u);
                    setSpanHidden(static_cast<size_t>(sn.spanIndex), f.hidden || f.matHidden);
                }
            }
            return ok;
        }

bool VulkanRenderer::Impl::diffSceneWalk(Object3D& scene, Camera& camera, SceneDelta& d, bool useVersions) {
            THREEPP_CPUPROF("scene.3a_diffWalk");
            const auto& old = sceneSnapshot_;
            // A snapshot whose subtree ranges were not recorded, or of another
            // scene, or fingerprints not of the entries (the replay walk's own
            // precondition: snapNodeUnchanged reads them): the full expansion.
            if (prevSceneFingerprint.size() != lastVisibleEntries_.size()) return false;
            if (old.empty() || old[0].obj != &scene || old[0].objId != scene.id ||
                old[0].subtreeEnd != static_cast<uint32_t>(old.size()))
                return false;
            d.snap.reserve(old.size() + 64u);
            SceneWalkOut w{d.built, d.lines, d.spans, d.fields, d.snap};
            w.lazyRows = false;// a span recorded anew has every row
            diffSceneNode(d, w, scene, true, false, 0, -1, useVersions, camera);
            return !d.fallback && d.changed && d.fields.empty();
        }

void VulkanRenderer::Impl::listLines() {
            lastVisibleLines_.clear();
            for (const SnapNode& sn : sceneSnapshot_) {
                // kSnapHasPos: positions to draw, and a material that shows.
                const uint32_t kind = sn.flags & kSnapKindMask;
                if ((kind != kSnapKindLine && kind != kSnapKindPoints) || (sn.flags & kSnapHasPos) == 0u) continue;
                lastVisibleLines_.push_back(lineEntryOf(*sn.obj, sn.line, sn.pts));
            }
        }

void VulkanRenderer::Impl::diffSceneRemoved(SceneDelta& d, size_t first, size_t end) {
            const auto& old = sceneSnapshot_;
            for (size_t k = first; k < end && !d.fallback; ++k) {
                const SnapNode& sn = old[k];
                // Under a LOD the expansion keeps no hidden level's entries: the
                // full path decides what a level switch leaves.
                if (sn.flags & kSnapNoDelta) {
                    d.fallback = true;
                    return;
                }
                if (sn.spanIndex >= 0) d.removed.push_back(static_cast<uint32_t>(sn.spanIndex));
            }
            if (end > first) d.changed = true;
        }

void VulkanRenderer::Impl::diffSceneNode(SceneDelta& d, SceneWalkOut& w, Object3D& o, bool parentVis,
                                         bool underLod, int64_t oldIdx, int32_t parentNewIdx, bool useVersions,
                                         Camera& camera) {
            if (d.fallback) return;
            const auto& old = sceneSnapshot_;
            const bool vis = parentVis && o.visible;
            const size_t newIdx = d.snap.size();
            bool isLod = false;
            bool kept = false;
            if (oldIdx >= 0) {
                const SnapNode& sn = old[static_cast<size_t>(oldIdx)];
                bool flip = false;
                SnapFlip f;
                // Under the parent it was recorded under (a moved node is a new
                // one here and a removed one there), and unchanged by the replay's
                // own test.
                if (sn.parent == o.parent && snapNodeUnchanged(sn, o, vis, underLod, camera, flip, f)) {
                    d.snap.push_back(sn);
                    if (flip) {
                        f.snIdx = newIdx;
                        d.flips.push_back(f);
                    }
                    isLod = (sn.flags & kSnapKindMask) == kSnapKindOther && (sn.flags & kSnapLod) != 0u;
                    kept = true;
                } else {
                    // Changed: recorded anew below; its span (if any) goes.
                    if (sn.flags & kSnapNoDelta) {
                        d.fallback = true;
                        return;
                    }
                    if (sn.spanIndex >= 0) d.removed.push_back(static_cast<uint32_t>(sn.spanIndex));
                }
            }
            if (!kept) {
                d.changed = true;
                const size_t spans0 = d.spans.size();
                recordSceneNode(w, o, vis, underLod, camera);
                SnapNode& rec = d.snap[newIdx];
                if (rec.flags & kSnapNoDelta) {
                    d.fallback = true;
                    return;
                }
                // The bits the expansion's visitRecord adds.
                if (!vis) rec.flags |= kSnapHidden;
                if (underLod) rec.flags |= kSnapUnderLod;
                if (o.resident) rec.flags |= kSnapResident;
                isLod = (rec.flags & kSnapLod) != 0u;// its children sit under it
                if (d.spans.size() != spans0) {
                    // One span, named by its node (an overlay's is not: kSnapNoDelta).
                    if (d.spans.size() != spans0 + 1u || rec.spanIndex != static_cast<int32_t>(spans0)) {
                        d.fallback = true;
                        return;
                    }
                    d.spanSnap.push_back(static_cast<uint32_t>(newIdx));
                }
                // A mesh with a span placed again with as many instances: what it
                // holds changed (a geometry, material or map swapped).
                if (oldIdx >= 0 && rec.spanIndex >= 0) {
                    const SnapNode& sn = old[static_cast<size_t>(oldIdx)];
                    if (sn.spanIndex >= 0 && sn.instCount == rec.instCount) ++d.swaps;
                }
            }
            d.snap[newIdx].ver = o.structureVersion();
            d.snap[newIdx].parentIdx = parentNewIdx;
            const bool entered = true;// a LOD's hidden levels too (walkSceneGraph)
            // Its old children: the nodes after it up to its subtree's end, each
            // child's subtree skipped by its own range.
            size_t oc = 0, oend = 0;
            if (oldIdx >= 0) {
                oc = static_cast<size_t>(oldIdx) + 1u;
                oend = old[static_cast<size_t>(oldIdx)].subtreeEnd;
            }
            if (entered) {
                const bool childUnderLod = underLod || isLod;
                // A mesh's parts first, as walkSceneGraph has them.
                const auto* parts = materialParts_.find(o);
                const size_t partCount = parts ? parts->size() : 0u;
                for (size_t ci = 0; ci < partCount + o.children.size(); ++ci) {
                    Object3D* c = ci < partCount ? (*parts)[ci] : o.children[ci - partCount];
                    int64_t m = -1;
                    if (oc < oend) {
                        if (old[oc].obj == c && old[oc].objId == c->id) {
                            m = static_cast<int64_t>(oc);
                        } else {
                            // Further along: the old children before it are gone.
                            for (size_t k = old[oc].subtreeEnd; k < oend; k = old[k].subtreeEnd) {
                                if (old[k].subtreeEnd <= k) {
                                    d.fallback = true;
                                    return;
                                }
                                if (old[k].obj == c && old[k].objId == c->id) {
                                    m = static_cast<int64_t>(k);
                                    break;
                                }
                            }
                            if (m >= 0) diffSceneRemoved(d, oc, static_cast<size_t>(m));
                        }
                    }
                    if (m >= 0) oc = old[static_cast<size_t>(m)].subtreeEnd;
                    if (useVersions && m >= 0 && c->structureVersion() == old[static_cast<size_t>(m)].ver) {
                        // Nothing added, removed or swapped below it since: its
                        // nodes as they were, at their new place (indices
                        // shifted). Flags a plain field changes are settled by
                        // flatSnapshotCheck once the delta is applied.
                        const auto from = static_cast<size_t>(m), end = static_cast<size_t>(old[from].subtreeEnd);
                        const auto at = static_cast<int64_t>(d.snap.size());
                        const int64_t shift = at - static_cast<int64_t>(from);
                        d.snap.insert(d.snap.end(), old.begin() + static_cast<std::ptrdiff_t>(from),
                                      old.begin() + static_cast<std::ptrdiff_t>(end));
                        for (size_t k = static_cast<size_t>(at); k < d.snap.size(); ++k) {
                            SnapNode& cp = d.snap[k];
                            cp.subtreeEnd = static_cast<uint32_t>(static_cast<int64_t>(cp.subtreeEnd) + shift);
                            cp.parentIdx = k == static_cast<size_t>(at)
                                                   ? static_cast<int32_t>(newIdx)
                                                   : static_cast<int32_t>(cp.parentIdx + shift);
                        }
                        continue;
                    }
                    diffSceneNode(d, w, *c, vis, childUnderLod, m, static_cast<int32_t>(newIdx), useVersions, camera);
                    if (d.fallback) return;
                }
            }
            // The old children this walk did not meet (all of them when it does
            // not enter the node).
            if (oc < oend) diffSceneRemoved(d, oc, oend);
            d.snap[newIdx].subtreeEnd = static_cast<uint32_t>(d.snap.size());
        }

void VulkanRenderer::Impl::deltaWalkCheck(Object3D& scene, Camera& camera) {
            // A full recording of the scene as it is now, every node anew,
            // compared node for node with the snapshot and spans the delta left.
            std::vector<MeshEntry> built;
            std::vector<LineEntry> lines;
            std::vector<EntrySpan> spans;
            std::vector<std::pair<ParticleField*, uint32_t>> fields;
            std::vector<SnapNode> snap;
            SceneWalkOut w{built, lines, spans, fields, snap};
            w.lazyRows = false;
            std::vector<size_t> open;
            auto visit = [&](Object3D& o, bool vis, bool underLod) -> bool {
                recordSceneNode(w, o, vis, underLod, camera);
                SnapNode& rec = snap.back();
                rec.ver = o.structureVersion();
                rec.parentIdx = open.empty() ? -1 : static_cast<int32_t>(open.back());
                if (!vis) rec.flags |= kSnapHidden;
                if (underLod) rec.flags |= kSnapUnderLod;
                if (o.resident) rec.flags |= kSnapResident;
                open.push_back(snap.size() - 1);
                return (rec.flags & kSnapLod) != 0u;
            };
            auto post = [&](Object3D&) {
                snap[open.back()].subtreeEnd = static_cast<uint32_t>(snap.size());
                open.pop_back();
            };
            walkSceneGraph(scene, true, false, materialParts_, visit, post);
            uint64_t bad = 0;
            const auto mismatch = [&](const char* what, size_t k) {
                if (bad++ < 8) THREEPP_LOGF(vulkan::kLogScene, Warn, "slot delta differs from a full walk: %s %zu", what, k);
            };
            if (snap.size() != sceneSnapshot_.size()) mismatch("node count", snap.size());
            for (size_t k = 0; k < std::min(snap.size(), sceneSnapshot_.size()); ++k) {
                const SnapNode& a = snap[k];
                const SnapNode& b = sceneSnapshot_[k];
                // A plain node's own hidden bit is only the replay's (its
                // descendants' flips are what draw): flatSnapshotCheck leaves it
                // for a node no mesh, line or LOD sits under.
                const uint32_t mask =
                        ((a.flags & kSnapKindMask) == kSnapKindOther && (a.flags & kSnapLod) == 0u) ? ~kSnapHidden : ~0u;
                if (a.obj != b.obj || a.objId != b.objId || a.parent != b.parent || a.subtreeEnd != b.subtreeEnd ||
                    (a.flags & mask) != (b.flags & mask) || a.geom != b.geom || a.mat != b.mat ||
                    a.instCount != b.instCount || a.ver != b.ver || a.parentIdx != b.parentIdx) {
                    if (bad < 8)
                        THREEPP_LOGF(vulkan::kLogScene, Warn, "  node %zu: obj %d flags %x/%x ver %llu/%llu parent %d/%d "
                                     "end %u/%u span %d/%d",
                                     k, int(a.obj == b.obj), a.flags, b.flags, static_cast<unsigned long long>(a.ver),
                                     static_cast<unsigned long long>(b.ver), a.parentIdx, b.parentIdx, a.subtreeEnd,
                                     b.subtreeEnd, a.spanIndex, b.spanIndex);
                    mismatch("node", k);
                    continue;
                }
                if ((a.spanIndex < 0) != (b.spanIndex < 0)) {
                    mismatch("node's span", k);
                    continue;
                }
                if (a.spanIndex < 0) continue;
                const EntrySpan& sa = spans[static_cast<size_t>(a.spanIndex)];
                if (static_cast<size_t>(b.spanIndex) >= entrySpans_.size()) {
                    mismatch("span index", k);
                    continue;
                }
                const EntrySpan& sb = entrySpans_[static_cast<size_t>(b.spanIndex)];
                if (sb.isFree || sa.mesh != sb.mesh || sa.meshId != sb.meshId || sa.count != sb.count ||
                    sa.hidden != sb.hidden || sa.inst != sb.inst)
                    mismatch("span", k);
                else if (lastVisibleEntries_[sb.first].mesh != sb.mesh || lastVisibleEntries_[sb.first].hidden != sb.hidden)
                    mismatch("span's first row", k);
            }
        }

bool VulkanRenderer::Impl::versionsDisabled() {
            static const bool off = vulkan::env::flag("THREEPP_VULKAN_NO_VERSIONS");
            return off;
        }

bool VulkanRenderer::Impl::flatSnapshotCheck(Object3D& scene, Camera& camera) {
            if (versionsDisabled()) return false;
            auto& snap = sceneSnapshot_;
            if (!sceneBuilt_ || snap.empty() || snap[0].obj != &scene || snap[0].objId != scene.id ||
                snap[0].ver != scene.structureVersion())
                return false;
            if (prevSceneFingerprint.size() != lastVisibleEntries_.size()) return false;
            THREEPP_CPUPROF("scene.2b_flatCheck");
            // Visibility is a flip, applied per node below; the rest of a
            // material's state is read once per material.
            constexpr uint32_t kMatBits = kSnapMaterialState & ~kSnapMatHidden;
            const auto routingOf = [](const SnapNode& sn) {
                return materialStateBits(sn.mat, sn.wf, sn.basic) & kMatBits;
            };
            if (flatWatchGen_ != snapshotGen_) {
                // Meshes, lines, points, LOD nodes, and every node recorded
                // hidden: a mesh hidden before it was ever shown is recorded as
                // a plain node (no entries), and its show is a placement.
                // The version each material's maps were last compared at.
                std::unordered_map<const Material*, unsigned int> compared;
                for (const FlatMaterial& fm : flatMats_) compared.emplace(fm.mat, fm.version);
                flatWatch_.clear();
                flatParts_.clear();
                std::unordered_set<const Object3D*> withParts;
                flatMats_.clear();
                flatGeoms_.clear();
                std::unordered_map<const Material*, size_t> matAt;
                std::unordered_set<const BufferGeometry*> geomSeen;
                for (uint32_t k = 0; k < snap.size(); ++k) {
                    const SnapNode& sn = snap[k];
                    const uint32_t kind = sn.flags & kSnapKindMask;
                    if (sn.flags & kSnapParts) {
                        flatParts_.push_back(k);
                        withParts.insert(sn.obj);
                    }
                    if (kind == kSnapKindOther && (sn.flags & (kSnapLod | kSnapHidden)) == 0u) continue;
                    flatWatch_.push_back(k);
                    if (sn.geomB && geomSeen.insert(sn.geomB).second) flatGeoms_.emplace_back(sn.geomB, sn.attrVer);
                    if (kind != kSnapKindMesh || !sn.mat) continue;
                    auto [it, fresh] = matAt.emplace(sn.mat, flatMats_.size());
                    if (fresh) {
                        // Moved since, or new: compared below (no version is
                        // its own complement).
                        const unsigned int v = sn.mat->version();
                        const auto cIt = compared.find(sn.mat);
                        flatMats_.push_back({sn.mat, k, sn.flags & kMatBits, cIt != compared.end() && cIt->second == v ? v : ~v, {}});
                    }
                    FlatMaterial& fm = flatMats_[it->second];
                    // A delta may have just recorded one mesh of a material
                    // that changed this frame, and the others are behind it.
                    if ((sn.flags & kMatBits) != fm.bits) return false;
                    if (sn.spanIndex >= 0) fm.nodes.push_back(k);
                }
                flatWatchGen_ = snapshotGen_;
                if (!materialParts_.empty()) materialParts_.retain(withParts, frameSerial_);
            }
            // The parts of the meshes with several materials, before their
            // nodes are tested. A new list or geometry is a change of
            // structure below the mesh, for the walk that follows to enter.
            bool partsRemade = false;
            for (const uint32_t k : flatParts_) {
                if (!materialParts_.sync(*snap[k].mesh)) continue;
                snap[k].mesh->structureChanged();
                partsRemade = true;
            }
            if (partsRemade) return false;
            if (!materialParts_.empty()) materialParts_.sweep(frameSerial_);
            // Per geometry: an attribute added, replaced or removed. (The version
            // lies beside the draw range.) Here and below the objects to come
            // are asked for ahead: a scene of some thousands of them is more
            // than the cache keeps from one frame to the next.
            for (size_t i = 0; i < flatGeoms_.size(); ++i) {
                if (i + 24u < flatGeoms_.size()) prefetch(&flatGeoms_[i + 24u].first->drawRange);
                if (flatGeoms_[i].first->attributesVersion() != flatGeoms_[i].second) return false;
            }
            // Per material: its routing, and a map swapped (a moved version,
            // then the replay's own test on each of its meshes).
            for (size_t i = 0; i < flatMats_.size(); ++i) {
                FlatMaterial& fm = flatMats_[i];
                if (routingOf(snap[fm.first]) != fm.bits) return false;
                const unsigned int v = fm.mat->version();
                if (v == fm.version) continue;
                // texSetOf reads nothing but the mesh's material, which is the
                // same one for every mesh here: one texture-of walk (nine
                // virtual material() calls and casts) per edited material,
                // not one per mesh that draws with it.
                const Material* tsMat = nullptr;
                MaterialTexSet ts;
                for (const uint32_t k : fm.nodes) {
                    const SnapNode& sn = snap[k];
                    if (static_cast<size_t>(sn.spanIndex) >= entrySpans_.size()) return false;
                    const MeshFingerprint& fp0 = prevSceneFingerprint[entrySpans_[sn.spanIndex].first];
                    const Mesh& m = *sn.mesh;
                    if (v == fp0.matVersion) continue;
                    if (const Material* live = m.material().get(); live != tsMat) {
                        ts    = texSetOf(m);
                        tsMat = live;
                    }
                    if (ts != fp0.tex) return false;
                }
                fm.version = v;
            }
            flatVis_.assign(snap.size(), int8_t(-1));
            // The plain nodes whose hidden bit moved (applied with the flips).
            static thread_local std::vector<std::pair<uint32_t, bool>> groupFlips;
            static thread_local std::vector<SnapFlip> flips;
            static thread_local std::vector<uint32_t> chain;
            groupFlips.clear();
            flips.clear();
            // A node's effective visibility: its own flag and its ancestors',
            // each ancestor read once a frame.
            const auto effVis = [&](uint32_t k) -> bool {
                chain.clear();
                int32_t j = static_cast<int32_t>(k);
                while (j >= 0 && flatVis_[static_cast<size_t>(j)] < 0) {
                    chain.push_back(static_cast<uint32_t>(j));
                    j = snap[static_cast<size_t>(j)].parentIdx;
                }
                bool v = j < 0 ? true : flatVis_[static_cast<size_t>(j)] != 0;
                for (size_t c = chain.size(); c-- > 0;) {
                    const uint32_t n = chain[c];
                    v = v && snap[n].obj->visible;
                    flatVis_[n] = v ? 1 : 0;
                    const SnapNode& sn = snap[n];
                    if (n != k && (sn.flags & kSnapKindMask) == kSnapKindOther && (sn.flags & kSnapLod) == 0u &&
                        ((sn.flags & kSnapHidden) != 0u) == v)
                        groupFlips.emplace_back(n, !v);
                }
                return v;
            };
            for (size_t w = 0; w < flatWatch_.size(); ++w) {
                const uint32_t k = flatWatch_[w];
                if (w + 12u < flatWatch_.size()) prefetch(&snap[flatWatch_[w + 12u]].obj->visible);
                const SnapNode& sn = snap[k];
                Object3D& o = *sn.obj;
                const bool vis = effVis(k);
                const uint32_t kind = sn.flags & kSnapKindMask;
                if (((sn.flags & kSnapResident) != 0u) != o.resident) return false;
                const bool visFlip = ((sn.flags & kSnapHidden) != 0u) == vis;
                if (kind == kSnapKindOther) {
                    // A node recorded hidden, or a LOD. A group (a LOD's level)
                    // shown or hidden is its descendants' flips, which their own
                    // nodes carry, and a sprite or a lamp has none to place. (As
                    // a scene change, a muzzle flash re-fitted the probe grid.)
                    // A mesh recorded with no entries, or a LOD, takes the
                    // replay.
                    if (visFlip) {
                        if ((sn.flags & kSnapLod) != 0u ||
                            ((nodeKind(o) & ~kNodeNoEntries) != 0u && (sn.flags & kSnapParts) == 0u))
                            return false;
                        groupFlips.emplace_back(k, !vis);
                    }
                    if ((sn.flags & kSnapLod) != 0u && vis && sn.lod->autoUpdate) sn.lod->update(camera);
                    continue;
                }
                if (kind != kSnapKindMesh) {
                    // A line or points (few): the replay's own test.
                    bool flip = false;
                    SnapFlip f;
                    if (!snapNodeUnchanged(sn, o, vis, (sn.flags & kSnapUnderLod) != 0u, camera, flip, f) || flip)
                        return false;
                    continue;
                }
                const uint32_t nodeState = nodeStateBits(o, sn.mesh, sn.flags);
                if (((nodeState ^ sn.flags) & kSnapNodeState) != 0u) return false;
                if (sn.instCount >= 0 && sn.inst->count() != static_cast<size_t>(sn.instCount)) return false;
                const bool matHidden = (sn.mat && !sn.mat->visible) || (nodeState & kSnapMatHidden) != 0u;
                if (!visFlip && matHidden == ((sn.flags & kSnapMatHidden) != 0u)) continue;
                // Hidden or shown: a flip of its span, as the replay's (a LOD's
                // level switch too); a span whose admission has not landed is
                // shown by a placement.
                if (sn.spanIndex < 0) return false;
                if (vis && !matHidden && static_cast<size_t>(sn.spanIndex) < entrySpans_.size() &&
                    entrySpans_[sn.spanIndex].admitPending)
                    return false;
                SnapFlip f;
                f.snIdx = k;
                f.hidden = !vis;
                f.matHidden = matHidden;
                flips.push_back(f);
            }
            // A LOD's update() may do more than show another level. A geometry
            // it swapped is the walk's to find: rows filled with the new one
            // beside the old one's buffers lose the device.
            if (snap[0].ver != scene.structureVersion()) return false;
            for (const auto& [n, hidden] : groupFlips)
                snap[n].flags = hidden ? (snap[n].flags | kSnapHidden) : (snap[n].flags & ~kSnapHidden);
            for (const SnapFlip& f : flips) {
                SnapNode& sn = snap[f.snIdx];
                sn.flags = (sn.flags & ~(kSnapHidden | kSnapMatHidden)) | (f.hidden ? kSnapHidden : 0u) |
                           (f.matHidden ? kSnapMatHidden : 0u);
                setSpanHidden(static_cast<size_t>(sn.spanIndex), f.hidden || f.matHidden);
            }
            return true;
        }

void VulkanRenderer::Impl::setSpanHidden(size_t spanIndex, bool hidden) {
            EntrySpan& sp = entrySpans_[spanIndex];
            if (sp.hidden == hidden) return;
            sp.hidden = hidden;
            const size_t lastW = (size_t(sp.first) + sp.count - 1) >> 5;
            if (lastW >= meshMovedBits_.size()) meshMovedBits_.resize(lastW + 1, 0u);
            for (uint32_t i = sp.first; i < sp.first + sp.count; ++i) {
                lastVisibleEntries_[i].hidden = hidden;
                // Its pixels' history is the other state's: reproject + reject.
                meshMovedBits_[i >> 5] |= (1u << (i & 31u));
            }
            hiddenFlippedThisFrame_ = true;
            // Shown: the probe grid was fitted without it (the fit skips hidden
            // entries), so re-fit, as a structural show did. The grid's
            // hysteresis keeps it when the bounds barely move.
            if (!hidden) probeGridDirty_ = true;
        }

// One mapping, then only the ranges the host actually patched. Shared by both
// desc rings because they differ in nothing but element type: entries-indexed
// arrays whose per-slot pending set is a DescDirtyRanges. The whole-array
// fallback stays one memcpy of everything — a structural rebuild has no smaller
// truth to tell.
namespace {
    // `Dirty` is always Impl::DescDirtyRanges, and it is a DEDUCED parameter
    // rather than that spelled-out type for an access reason: this is a
    // NON-MEMBER, so unlike every `T VulkanRenderer::Impl::f()` below it gets no
    // access grant to VulkanRenderer's private nested Impl. GCC defers a
    // template's access checks to instantiation and re-runs them from the
    // instantiation context — namespace scope — and rejects it there ("'struct
    // VulkanRenderer::Impl' is private within this context"); MSVC and Clang
    // check once at the declaration and let it through. Deducing the type keeps
    // the private name out of namespace scope altogether. Both call sites are
    // Impl members a few lines down, so nothing else can supply it.
    template<typename T, typename Dirty>
    void uploadDescRanges(VmaAllocator alloc, const vulkan::Buffer& buf,
                          const std::vector<T>& src,
                          const Dirty& dirty) {
        if (dirty.whole) {
            vulkan::uploadHostVisible(alloc, buf, src.data(), src.size() * sizeof(T));
            return;
        }
        void* mapped = nullptr;
        vulkan::check(vmaMapMemory(alloc, buf.alloc, &mapped),
                      "vmaMapMemory(uploadDescRanges)");
        for (auto [first, last] : dirty.ranges) {
            // Clamp rather than assert: a shrink between mark and flush goes
            // through a structural rebuild, which sets `whole`, so this is only
            // belt and braces — but it makes a range list unable to overrun the
            // buffer no matter who marked it.
            if (last > src.size()) last = static_cast<uint32_t>(src.size());
            if (first >= last) continue;
            const VkDeviceSize off = VkDeviceSize(first) * sizeof(T);
            const VkDeviceSize n = VkDeviceSize(last - first) * sizeof(T);
            std::memcpy(static_cast<uint8_t*>(mapped) + off, src.data() + first, n);
            // Per range. VMA widens a non-coherent flush to nonCoherentAtomSize
            // itself, which can only ever publish neighbouring bytes that are
            // already coherent — a flush publishes host writes and invalidates
            // nothing, so a wider range is never wrong.
            vulkan::check(vmaFlushAllocation(alloc, buf.alloc, off, n),
                          "vmaFlushAllocation(uploadDescRanges)");
        }
        vmaUnmapMemory(alloc, buf.alloc);
    }
}// namespace

// A genuine addition, not a split: scene.8_matDescPatch times the HOST-side
// re-derivation inside ensureSceneBuilt and contains no device copy. The copy is
// here, on the other side of the fence wait, and was in no counter at all.
//
// It used to be whole-array: entries-indexed at 608 B/entry, so ONE changed
// material re-sent every entry's MaterialDesc, to every frame-in-flight slot —
// 47.7 MB and 2.8 ms per frame at 78.4k grains, for the two belt meshes whose
// scrolling texture bumps their material version. Then it sent the entry ranges
// ensureSceneBuilt patched, which were still one desc per entry of a changed or
// streamed-in mesh. Now the array is the material table (one record per
// material), and the ranges are the records that changed.
void VulkanRenderer::Impl::flushMaterialDescsIfDirty(uint32_t frame) {
            THREEPP_CPUPROF("frame.I_uploadMatDesc");
            auto& dirty = matDescsDirty_[frame];
            if (!dirty.any()) return;
            if (matTable_.empty() ||
                materialDescsBuffers[frame].handle == VK_NULL_HANDLE) {
                dirty.clear();
                return;
            }
            uploadDescRanges(ctx->allocator(), materialDescsBuffers[frame],
                             matTable_, dirty);
            dirty.clear();
        }

// Same shape, 64 B/entry. Dirtied per ENTRY by the frame.B_movedSticky walk on a
// 0↔1 sticky transition, and per range by a lean patch — but the
// copy lands here, outside those phases, so it needs its own key.
void VulkanRenderer::Impl::flushGeometryDescsIfDirty(uint32_t frame) {
            THREEPP_CPUPROF("frame.I2_uploadGeomDesc");
            auto& dirty = geomDescsDirty_[frame];
            if (!dirty.any()) return;
            if (geomDescsCached_.empty() ||
                geometryDescsBuffers[frame].handle == VK_NULL_HANDLE) {
                dirty.clear();
                return;
            }
            uploadDescRanges(ctx->allocator(), geometryDescsBuffers[frame],
                             geomDescsCached_, dirty);
            dirty.clear();
        }

// The world bounds the frustum cull classifies a span by (cullEntriesAgainst-
// Frustum): derived lazily, here, after a matrix refresh, an in-place count
// change or a geometry edit cleared them. The shadow fit reads them too
// (fitShadowMaps' reach, buildShadowDrawData's bounded casters), so before
// culls and fits run at once (THREEPP_VK_CPU_TASKS / _VIEWS) the spans are
// boxed up front, serially (boxSpansForCull), and every one of them only
// reads. False: the span has no bounds (no geometry), and is kept whole.
bool VulkanRenderer::Impl::refreshSpanCullBounds(EntrySpan& sp) {
            auto& entries = lastVisibleEntries_;
            // Lazily (re-)derive the shared object-space bounds — cleared
            // when the geometry is edited in place.
            if (!sp.localBoundsValid) {
                auto geom = sp.mesh->geometry();
                if (!geom) return false;// keep(true)
                Box3 box;// the record's box: a displacementMap's moved positions
                if (!boundsOf(*geom, box)) return false;// keep(true)
                const Vector3 c = box.getCenter();
                const Vector3 h = box.getSize() * 0.5f;
                sp.localCenter[0] = c.x; sp.localCenter[1] = c.y; sp.localCenter[2] = c.z;
                sp.localHalf[0]   = h.x; sp.localHalf[1]   = h.y; sp.localHalf[2]   = h.z;
                sp.localRadius    = h.length();// enclosing-sphere radius
                sp.localBoundsValid = true;
                sp.aabbValid = false; sp.cullPartial = false;
                if (sp.rayCastBits & vulkan::impl::kRayStandIn) rayShadowClassified_ = false;// for standInSize_
            }
            // Lazily recompute the span's world AABB after a matrix
            // refresh. A single-entry span gets the EXACT world box (Arvo
            // transform — identical to the old 8-corner result); an
            // instanced span gets the union of world sphere centers
            // dilated by radius x max scale (conservative).
            // The per-instance spheres follow the count (an in-place setCount).
            if (sp.count > 1 && sp.cullSpheres.size() != sp.count) { sp.aabbValid = false; sp.cullPartial = false; }
            // Blocks [b0, b1) of an instanced span boxed: their rows' world
            // spheres, and round each block's centers a box dilated by radius x
            // block max scale. In chunks of blocks (CpuPar.hpp), which share
            // nothing; the boxes are joined after, in order.
            const auto boxBlocks = [&](uint32_t b0, uint32_t b1) {
                const float*   lc     = sp.localCenter;
                const uint32_t n      = b1 - b0;
                const unsigned chunks = vulkan::par::chunksFor(std::min(sp.count, b1 * kCullBlock) - b0 * kCullBlock);
                vulkan::par::run(chunks, [&](unsigned c) {
                    const uint32_t end = b0 + static_cast<uint32_t>(uint64_t(n) * (c + 1u) / chunks);
                    for (uint32_t bk = b0 + static_cast<uint32_t>(uint64_t(n) * c / chunks); bk < end; ++bk) {
                        const uint32_t j0 = bk * kCullBlock;
                        const uint32_t j1 = std::min(sp.count, j0 + kCullBlock);
                        float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
                        float mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
                        float maxScaleSq = 0.f;
                        for (uint32_t j = j0; j < j1; ++j) {
                            const float* M = entries[sp.first + j].worldMatrix.data();
                            const float cx = M[0]*lc[0] + M[4]*lc[1] + M[8]*lc[2] + M[12];
                            const float cy = M[1]*lc[0] + M[5]*lc[1] + M[9]*lc[2] + M[13];
                            const float cz = M[2]*lc[0] + M[6]*lc[1] + M[10]*lc[2] + M[14];
                            mn[0] = std::min(mn[0], cx); mx[0] = std::max(mx[0], cx);
                            mn[1] = std::min(mn[1], cy); mx[1] = std::max(mx[1], cy);
                            mn[2] = std::min(mn[2], cz); mx[2] = std::max(mx[2], cz);
                            const float s0 = M[0]*M[0] + M[1]*M[1] + M[2]*M[2];
                            const float s1 = M[4]*M[4] + M[5]*M[5] + M[6]*M[6];
                            const float s2 = M[8]*M[8] + M[9]*M[9] + M[10]*M[10];
                            const float sMax = std::max(s0, std::max(s1, s2));
                            maxScaleSq = std::max(maxScaleSq, sMax);
                            sp.cullSpheres[j] = {cx, cy, cz, (sp.localRadius + sp.swayPad) * std::sqrt(sMax)};
                        }
                        const float r = (sp.localRadius + sp.swayPad) * std::sqrt(maxScaleSq);
                        auto& bb = sp.blockAabbs[bk];
                        for (int k = 0; k < 3; ++k) {
                            bb[k]     = mn[k] - r;
                            bb[k + 3] = mx[k] + r;
                        }
                    }
                });
            };
            // A row edit (refreshSpanMatrices' ranged refresh) left the bounds
            // current but for rows [cullLo, cullHi): their blocks are boxed
            // again, the chunks holding them re-joined, and the span box
            // joined from the chunks. Min and max are exact, so this is the
            // whole walk's result bit for bit.
            if (!sp.aabbValid && sp.cullPartial && sp.count > 1) {
                sp.cullPartial = false;
                const uint32_t nChunks = (sp.count + kCullChunk - 1u) / kCullChunk;
                const uint32_t nBlocks = (sp.count + kCullBlock - 1u) / kCullBlock;
                if (sp.chunkAabbs.size() == nChunks && sp.blockAabbs.size() == nBlocks &&
                    sp.cullSpheres.size() == sp.count && sp.cullLo < sp.cullHi) {
                    const uint32_t b0 = std::min(sp.cullLo, sp.count) / kCullBlock;
                    const uint32_t b1 = std::min((std::min(sp.cullHi, sp.count) + kCullBlock - 1u) / kCullBlock, nBlocks);
                    if (b0 < b1) {
                        drawStatsOut().cullBoxedRows += std::min(sp.count, b1 * kCullBlock) - b0 * kCullBlock;
                        boxBlocks(b0, b1);
                    }
                    const uint32_t perChunk = kCullChunk / kCullBlock;
                    const uint32_t c0 = b0 / perChunk, c1 = std::min((b1 + perChunk - 1u) / perChunk, nChunks);
                    for (uint32_t c = c0; c < c1; ++c) {
                        auto& cb = sp.chunkAabbs[c];
                        cb = {FLT_MAX, FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
                        for (uint32_t bk = c * perChunk; bk < std::min((c + 1u) * perChunk, nBlocks); ++bk) {
                            const auto& bb = sp.blockAabbs[bk];
                            for (int k = 0; k < 3; ++k) {
                                cb[k]     = std::min(cb[k], bb[k]);
                                cb[k + 3] = std::max(cb[k + 3], bb[k + 3]);
                            }
                        }
                    }
                    float smn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
                    float smx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
                    for (const auto& cb : sp.chunkAabbs)
                        for (int k = 0; k < 3; ++k) {
                            smn[k] = std::min(smn[k], cb[k]);
                            smx[k] = std::max(smx[k], cb[k + 3]);
                        }
                    for (int k = 0; k < 3; ++k) { sp.aabbMin[k] = smn[k]; sp.aabbMax[k] = smx[k]; }
                    sp.aabbValid = true;
                }
            }
            if (!sp.aabbValid) {
                const float* lc = sp.localCenter;
                if (sp.count == 1) {
                    const float* M = entries[sp.first].worldMatrix.data();
                    const float cx = M[0]*lc[0] + M[4]*lc[1] + M[8]*lc[2] + M[12];
                    const float cy = M[1]*lc[0] + M[5]*lc[1] + M[9]*lc[2] + M[13];
                    const float cz = M[2]*lc[0] + M[6]*lc[1] + M[10]*lc[2] + M[14];
                    const float ex = sp.localHalf[0] + sp.swayPad, ey = sp.localHalf[1] + sp.swayPad,
                                ez = sp.localHalf[2] + sp.swayPad;
                    const float hx = std::abs(M[0])*ex + std::abs(M[4])*ey + std::abs(M[8])*ez;
                    const float hy = std::abs(M[1])*ex + std::abs(M[5])*ey + std::abs(M[9])*ez;
                    const float hz = std::abs(M[2])*ex + std::abs(M[6])*ey + std::abs(M[10])*ez;
                    sp.aabbMin[0] = cx - hx; sp.aabbMin[1] = cy - hy; sp.aabbMin[2] = cz - hz;
                    sp.aabbMax[0] = cx + hx; sp.aabbMax[1] = cy + hy; sp.aabbMax[2] = cz + hz;
                } else {
                    // Chunked accumulation: one AABB per kCullBlock-entry
                    // run (union of world sphere centers dilated by
                    // radius x block max scale), one per kCullChunk-entry
                    // run as the union of its blocks, and the span AABB as
                    // the union of the chunks.
                    const uint32_t nChunks = (sp.count + kCullChunk - 1u) / kCullChunk;
                    const uint32_t nBlocks = (sp.count + kCullBlock - 1u) / kCullBlock;
                    drawStatsOut().cullBoxedRows += sp.count;
                    sp.chunkAabbs.assign(nChunks, {FLT_MAX, FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX});
                    sp.blockAabbs.resize(nBlocks);
                    sp.cullSpheres.resize(sp.count);
                    float smn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
                    float smx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
                    boxBlocks(0u, nBlocks);
                    for (uint32_t bk = 0; bk < nBlocks; ++bk) {
                        const auto& bb = sp.blockAabbs[bk];
                        auto& cb = sp.chunkAabbs[bk * kCullBlock / kCullChunk];
                        for (int k = 0; k < 3; ++k) {
                            cb[k]     = std::min(cb[k], bb[k]);
                            cb[k + 3] = std::max(cb[k + 3], bb[k + 3]);
                            smn[k] = std::min(smn[k], bb[k]);
                            smx[k] = std::max(smx[k], bb[k + 3]);
                        }
                    }
                    for (int k = 0; k < 3; ++k) { sp.aabbMin[k] = smn[k]; sp.aabbMax[k] = smx[k]; }
                }
                sp.aabbValid = true;
            }
            return true;
        }

// Every span a cull walk boxes, boxed now: the spans neither hidden nor kept
// whole by their kind (the deformers, overlays, fields, interop meshes) nor
// grass, which the cull bounds per entry. The same refresh the walk makes, so
// the bounds a fit reads are the ones the serial order (cull, then fit) left.
void VulkanRenderer::Impl::boxSpansForCull() {
            if (lastVisibleEntries_.empty()) return;
            for (auto& sp : entrySpans_) {
                const bool stale = !sp.localBoundsValid || !sp.aabbValid ||
                                   (sp.count > 1 && sp.cullSpheres.size() != sp.count);
                if (!stale || sp.hidden) continue;
                const MeshEntry& e0 = lastVisibleEntries_[sp.first];
                if (e0.isOverlay || e0.isSkinned || e0.isDisplaced || e0.isMorphed || e0.isTet ||
                    e0.isParticleField || e0.isVertexInterop || e0.isGrass)
                    continue;
                refreshSpanCullBounds(sp);
            }
        }

void VulkanRenderer::Impl::takeCameraLayers(const Camera& camera) {
            primaryLayers_ = camera.layers.mask();
            cameraLayers_  = primaryLayers_;
            // The lens rig's faces and the water mirror look with the primary's.
            for (const auto& v : views_) {
                if (!v->secondary || !v->camera || v->pendingDestroy || v->paused || v->lensRigFace || v->waterMirror) continue;
                cameraLayers_ |= v->camera->layers.mask();
            }
        }

// Whether the view's cull would walk the spans this frame: false when its
// results still hold (same frustum, same draw inputs, same GPU-cull split).
// A camera that sees less than the scene holds asks each mesh for its layers,
// which no version covers: it walks every frame.
bool VulkanRenderer::Impl::cullWouldWalk(const Matrix4& vp, bool gpuCull, uint32_t cameraLayers) const {
            const ViewContext& v = view();
            return !(v.cullValidVersion == drawInputsVersion_ && v.cullGpuSpans == gpuCull &&
                     v.cameraLayers == cameraLayers && (cameraLayers_ & ~cameraLayers) == 0u &&
                     v.inFrustum.size() == lastVisibleEntries_.size() &&
                     std::memcmp(v.prevCullVp, vp.elements.data(), 64) == 0);
        }
bool VulkanRenderer::Impl::cullWouldWalk(Camera& camera) const {
            if (lastVisibleEntries_.empty()) return false;
            Matrix4 vp;
            vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
            return cullWouldWalk(vp, drawGenCullsOnGpu(), camera.layers.mask());
        }

void VulkanRenderer::Impl::cullEntriesAgainstFrustum(Camera& camera) {
            THREEPP_CPUPROF("frame.C_frustumCull");
            if (lastVisibleEntries_.empty()) return;
            // Results land in THIS view's array, never on the shared entry —
            // see ViewContext::inFrustum for why that distinction is load-
            // bearing. Default-include on grow so a freshly added view draws
            // everything for the one frame before its first cull.
            auto& cull = view().inFrustum;
            // Combine projection * matrixWorldInverse to extract the world-
            // space frustum (Three.js convention; Camera::updateMatrixWorld
            // already ran in updateCameraUbo this frame).
            Matrix4 vp;
            vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
            // Same frustum + same scene inputs as the last cull ⇒ inFrustum
            // already holds the right answer — skip the walk entirely. (The
            // sticky-only drawInputsVersion_ bumps re-run it for ~30 frames
            // after motion stops; harmless.)
            // Stage 4: a span draw_gen.comp writes is culled per instance there,
            // from this frame's planes; here it keeps its span-level answer.
            const bool gpuCull = drawGenCullsOnGpu();
            const uint32_t layers = camera.layers.mask();
            if (!cullWouldWalk(vp, gpuCull, layers)) return;
            // Entries only another view's camera sees are among the scene's.
            const bool layered = (cameraLayers_ & ~layers) != 0u;
            DrawStats& stats = drawStatsOut();
            ++stats.cullWalks;
            cull.assign(lastVisibleEntries_.size(), uint8_t{1});
            Frustum frustum;
            frustum.setFromProjectionMatrix(vp);
            const auto& planes = frustum.planes();
            auto& entries = lastVisibleEntries_;
            bool anyGpuCulled = false;
            // A box against the planes `mask` names: 0 fully outside one of
            // them, 2 inside them all, else 1 with `mask` left naming the ones
            // it straddles, the only planes that can reject anything in it.
            float pl[6][4];
            for (int k = 0; k < 6; ++k) {
                pl[k][0] = planes[k].normal.x;
                pl[k][1] = planes[k].normal.y;
                pl[k][2] = planes[k].normal.z;
                pl[k][3] = planes[k].constant;
            }
            const auto classify = [&pl](const float* mn, const float* mx, uint32_t& mask) {
                uint32_t straddled = 0u;
                for (uint32_t m = mask; m != 0u; m &= m - 1u) {
                    const int k = std::countr_zero(m);
                    const float* P = pl[k];
                    // p-vertex (corner at max signed distance) below the plane
                    // ⇒ the whole box is outside.
                    const float px = P[0] > 0 ? mx[0] : mn[0];
                    const float py = P[1] > 0 ? mx[1] : mn[1];
                    const float pz = P[2] > 0 ? mx[2] : mn[2];
                    if (P[0]*px + P[1]*py + P[2]*pz + P[3] < 0) return 0;
                    // n-vertex below ⇒ the box straddles this plane.
                    const float qx = P[0] > 0 ? mn[0] : mx[0];
                    const float qy = P[1] > 0 ? mn[1] : mx[1];
                    const float qz = P[2] > 0 ? mn[2] : mx[2];
                    if (P[0]*qx + P[1]*qy + P[2]*qz + P[3] < 0) straddled |= 1u << k;
                }
                mask = straddled;
                return straddled != 0u ? 1 : 2;
            };

            // Per SPAN. The old per-entry loop paid a shared_ptr geometry()
            // fetch plus an 8-corner Box3::applyMatrix4 (with per-point
            // perspective divides) per instance per frame — ~12 ms at 115k
            // static instances. Now: one span-level AABB classify answers
            // fully-outside / fully-inside for the whole run, and only spans
            // that straddle the frustum pay a per-entry test (a world-sphere
            // test — conservative vs the old box test, so it can only KEEP
            // more, never cull more).
            const std::vector<uint32_t>& firsts = spanKinds_.first;
            for (size_t s = 0; s < entrySpans_.size(); ++s) {
                if (s + 12u < firsts.size()) {// what the ones to come are asked
                    prefetch(&entrySpans_[s + 12u], &entrySpans_[s + 12u].aabbValid);
                    prefetch(&entries[firsts[s + 12u]].isOverlay, &entries[firsts[s + 12u]].isVertexInterop);
                }
                EntrySpan& sp = entrySpans_[s];
                MeshEntry& e0 = entries[sp.first];
                // Hidden at run time (MeshEntry::hidden): drawn in no view. On
                // layers this camera has none of: not in this one.
                if (sp.hidden || (layered && !sp.isFree && sp.mesh && !layersShown(*sp.mesh, layers))) {
                    std::fill_n(cull.begin() + sp.first, sp.count, uint8_t{0});
                    continue;
                }
                // Default-include conservative cases — they always draw (the
                // assign(1) above already covers them). Deformers (skinned/
                // displaced/morphed/tet) because their cached local AABB
                // doesn't reflect the per-frame deformed extents; frustum-
                // culling them risks popping a still-on-screen body out of
                // the gbuffer.
                // ParticleField joins the deformers for a stronger reason than
                // theirs: its particles live on the device, so the CPU has no
                // bound to test at all — not a stale one, none. A field is never
                // frustum-culled at entry granularity; per-particle culling, if
                // it is ever wanted, belongs in the expansion shader.
                // enableVertexInterop meshes join for the ParticleField reason,
                // not the deformer one: the shape on screen is whatever a foreign
                // CUDA producer wrote into the exported buffer this frame, and the
                // host `position` array these bounds are derived from was last
                // meaningful (if ever) at build time. A producer writing an
                // in-view triangle while its host array sits at y=-50 rendered
                // NOTHING before this line existed — the span's world AABB was
                // 50 m below the camera and the whole entry was culled out of the
                // G-buffer. NB threepp's Object3D::frustumCulled does not help:
                // the Vulkan backend never reads it (it is a GL-renderer flag),
                // so this exemption list IS the only opt-out that exists here.
                if (e0.isOverlay || e0.isSkinned || e0.isDisplaced || e0.isMorphed ||
                    e0.isTet || e0.isParticleField || e0.isVertexInterop)
                    continue;
                if (e0.isGrass) {
                    // Grass CAN be frustum-culled: unlike the other deformers, its
                    // deformed extent has a tight provable bound. The CPU position
                    // attribute is the rest pose; grass_wind.comp displaces each
                    // vertex by windDir·bend with |bend| ≤ 0.85·windStrength, so the
                    // rest AABB dilated by windStrength conservatively encloses every
                    // swayed pose (windDir is ~unit). Test THAT box normally — this
                    // is what lets a large tiled meadow cull its off-screen tiles.
                    // (The tile still stays in the TLAS for shadows/reflections/GI;
                    // inFrustum only gates the raster G-buffer draw.)
                    for (uint32_t j = 0; j < sp.count; ++j) {
                        const size_t ci = size_t(sp.first) + j;
                        Box3 worldAabb;
                        if (!grassSwayWorldAabb(entries[ci], worldAabb)) continue;// keep
                        cull[ci] = frustum.intersectsBox(worldAabb) ? uint8_t{1} : uint8_t{0};
                    }
                    continue;
                }
                // The span's world bounds, brought up to date (the shared
                // object-space ones too); none to be had keeps it whole.
                if (!refreshSpanCullBounds(sp)) continue;
                // Span-level classify: 0 = fully outside, 2 = fully inside,
                // 1 = straddles (per-entry tests decide).
                uint32_t spanPlanes = 0x3Fu;
                const int cls = classify(sp.aabbMin, sp.aabbMax, spanPlanes);
                if (cls == 0) {
                    std::fill(cull.begin() + sp.first, cull.begin() + sp.first + sp.count, uint8_t{0});
                    continue;
                }
                if (cls == 2 || sp.count == 1) continue;// keep(1) — single spans were classified exactly
                // Straddling, and culled per instance on the GPU: kept whole.
                if (gpuCull && drawGenEligibleRecord(sp)) {
                    anyGpuCulled = true;
                    continue;
                }
                // Straddling instanced span: classify chunk AABBs first, the
                // blocks of a straddling chunk next, and per-entry world-sphere
                // tests only for straddling blocks, against the planes they
                // straddle (a box inside a plane has every row inside it).
                for (uint32_t ch = 0; ch < sp.chunkAabbs.size(); ++ch) {
                    const auto& cb = sp.chunkAabbs[ch];
                    uint32_t chunkPlanes = spanPlanes;
                    const int ccls = classify(cb.data(), cb.data() + 3, chunkPlanes);
                    const uint32_t j0 = ch * kCullChunk;
                    const uint32_t j1 = std::min(sp.count, j0 + kCullChunk);
                    ++stats.cullChunks;
                    if (ccls == 0) {
                        std::fill(cull.begin() + sp.first + j0, cull.begin() + sp.first + j1, uint8_t{0});
                        continue;
                    }
                    if (ccls == 2) continue;// whole chunk stays visible
                    for (uint32_t b0 = j0; b0 < j1; b0 += kCullBlock) {
                        const auto& bb = sp.blockAabbs[b0 / kCullBlock];
                        uint32_t blockPlanes = chunkPlanes;
                        const int bcls = classify(bb.data(), bb.data() + 3, blockPlanes);
                        const uint32_t b1 = std::min(sp.count, b0 + kCullBlock);
                        ++stats.cullBlocks;
                        if (bcls == 0) {
                            std::fill(cull.begin() + sp.first + b0, cull.begin() + sp.first + b1, uint8_t{0});
                            continue;
                        }
                        if (bcls == 2) continue;// whole block stays visible
                        stats.cullRowsTested += b1 - b0;
                        int rowPlanes[6];
                        int nPlanes = 0;
                        for (uint32_t m = blockPlanes; m != 0u; m &= m - 1u) rowPlanes[nPlanes++] = std::countr_zero(m);
                        uint32_t j = b0;
#ifdef THREEPP_CULL_SSE2
                        // Four rows at once and no branch on the answer: which
                        // side of a straddled plane a row falls on is a coin
                        // toss, and the mispredictions were most of this loop.
                        // The same sums in the same order as the scalar test.
                        uint8_t* rowOut = cull.data() + sp.first;
                        for (; j + 4u <= b1; j += 4u) {
                            const float* s = sp.cullSpheres[j].data();
                            __m128 cx = _mm_loadu_ps(s), cy = _mm_loadu_ps(s + 4);
                            __m128 cz = _mm_loadu_ps(s + 8), r = _mm_loadu_ps(s + 12);
                            _MM_TRANSPOSE4_PS(cx, cy, cz, r);
                            const __m128 negR = _mm_sub_ps(_mm_setzero_ps(), r);
                            __m128 keep = _mm_castsi128_ps(_mm_set1_epi32(-1));
                            for (int k = 0; k < nPlanes; ++k) {
                                const float* P = pl[rowPlanes[k]];
                                const __m128 d = _mm_add_ps(
                                        _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_set1_ps(P[0]), cx), _mm_mul_ps(_mm_set1_ps(P[1]), cy)),
                                                   _mm_mul_ps(_mm_set1_ps(P[2]), cz)),
                                        _mm_set1_ps(P[3]));
                                keep = _mm_and_ps(keep, _mm_cmpnlt_ps(d, negR));
                            }
                            const int bits = _mm_movemask_ps(keep);
                            rowOut[j]      = static_cast<uint8_t>(bits & 1);
                            rowOut[j + 1u] = static_cast<uint8_t>((bits >> 1) & 1);
                            rowOut[j + 2u] = static_cast<uint8_t>((bits >> 2) & 1);
                            rowOut[j + 3u] = static_cast<uint8_t>((bits >> 3) & 1);
                        }
#endif
                        for (; j < b1; ++j) {
                            const size_t ci = size_t(sp.first) + j;
                            // The world sphere the AABB pass derived (EntrySpan::cullSpheres).
                            const auto& s = sp.cullSpheres[j];
                            const float cx = s[0], cy = s[1], cz = s[2], r = s[3];
                            uint8_t vis = 1;
                            for (int k = 0; k < nPlanes; ++k) {
                                const float* P = pl[rowPlanes[k]];
                                if (P[0]*cx + P[1]*cy + P[2]*cz + P[3] < -r) { vis = 0; break; }
                            }
                            cull[ci] = vis;
                        }
                    }
                }
            }

            // Track whether the results changed — buildIndirectDrawData's
            // skip signature depends on the camera only through these bits.
            auto& prev = view().prevInFrustum;
            if (prev.size() != cull.size() ||
                std::memcmp(prev.data(), cull.data(), cull.size()) != 0) {
                ++view().cullVersion;
                prev = cull;
            } else if (anyGpuCulled && std::memcmp(view().prevCullVp, vp.elements.data(), 64) != 0) {
                // ...except where the GPU culls: there the planes are the input,
                // so a moved camera regenerates the records.
                ++view().cullVersion;
            }
            // Stamp the recompute gate: these results stay valid until the
            // frustum or the scene draw inputs change.
            view().cullValidVersion = drawInputsVersion_;
            view().cullGpuSpans = gpuCull;
            view().cameraLayers = layers;
            std::memcpy(view().prevCullVp, vp.elements.data(), 64);
        }

void VulkanRenderer::Impl::ensureSceneBuilt(Object3D& scene, Camera& camera) {
            ++sceneBuildSerial_;
            // The whole scene build, every phase below included (the profiler
            // is flat: a nested phase adds to this key too).
            THREEPP_CPUPROF("scene.0_total");
            takeCameraLayers(camera);
            cutSoftBodies();
            // The locals the phases share (SceneBuildFrame.hpp).
            SceneBuildFrame sb;
            prepareSceneBuild(sb, scene, camera);
            matchSceneSnapshot(sb, scene, camera);
            refreshSceneEntries(sb, scene, camera);
            settleLeanEntries(sb);
            blasRefsChanged_ = false;
            captureRayCamera(sb, camera);
            diffLeanEntries(sb);
            fingerprintEntries(sb);
            scanDeformers(sb, camera);
            if (!updateSceneInPlace(sb)) {
                // A lean frame brought last frame's fingerprints up to date in
                // place and made none of its own. Without them the rebuild
                // would drop every entry's motion reference, and the next
                // frame, with nothing to compare, rebuild once more.
                if (sb.leanOk) sb.currFp = prevSceneFingerprint;
                rebuildScene(sb, camera);
            }
            // A particle field's proxy is no mesh's geometry, so no diff sees
            // setMeshRepr replace it: its record is looked for here, whatever
            // path the build took (a lookup when it has one).
            for (const auto& [field, entryIndex] : particleFields_) ensureCachedBlas(field->meshRepr().geometry);
            // The materials the entries draw now are the ones the next frames
            // read for edits.
            watchTableMaterials(scene);
        }

// The soft bodies with a blade at them are cut before anything looks at their
// geometry. Where such a body is now is read from the last frame the GPU has
// finished. The wait for it is the one this frame begins with in any case.
void VulkanRenderer::Impl::cutSoftBodies() {
            if (softBodies_.empty()) return;
            THREEPP_CPUPROF("scene.0c_cutSoftBodies");
            for (auto& [mesh, body] : softBodies_) {
                if (body->owner.gone() || tetMeshStates.find(mesh) == tetMeshStates.end()) continue;
                softMeshes_->cut(*body->state.mesh, body->state, [this] {
                    check(vkWaitForFences(ctx->device(), 1, &inFlight[currentFrame], VK_TRUE, UINT64_MAX), "vkWaitForFences(cut)");
                });
            }
        }

// The build's opening: the displacement focus and epoch, the deform queues the last
// frame left behind, the async one-shots that finished, the scene's (and a parentless
// camera's) world matrices, live material texture edits, and this build's per-entry
// bit masks and flags cleared.
// Needs: nothing. Leaves: sb.dispEpochNow (read by the lean diff and the generic
// compare); world matrices current for every phase below.
void VulkanRenderer::Impl::prepareSceneBuild(SceneBuildFrame& sb, Object3D& scene, Camera& camera) {
            auto& dispEpochNow = sb.dispEpochNow;
            // displacementMap refinement: the focus, taken once (and again after
            // refineDisplacement), and whether this build re-checks every
            // displaced entry's spec (the epoch moved, see dispPixelEdge_).
            if (dispFocusPending_) {
                captureDisplacementFocus(camera);
                dispFocusPending_ = false;
            }
            dispEpochNow = std::exchange(dispEpochPending_, false);
            // Deform work is queued here and recorded by the same frame. A frame
            // that never recorded (beginDeferredFrame gave up on an out-of-date
            // swapchain, a resize or a minimised window) leaves its queue behind,
            // and those Displaced/GrassMesh pointers may be freed by now and
            // their states pruned by this build: drop it. A skinned pose that
            // was never skinned is marked changed (its states are still alive,
            // only a structural rebuild below frees one), so it is redone.
            for (auto* st : pendingSkinnedRebuilds_) st->prevBoneMats.clear();
            pendingSkinnedRebuilds_.clear();
            pendingTetRebuilds_.clear();// re-queued every frame
            // The slot path's async batches that have finished.
            if (!asyncOneShots_.empty()) reapAsyncOneShots(/*deviceIdle=*/false);
            blasBuildPool_.frame(ctx->allocator());
            pendingDisplacedDeforms_.clear();// dirty every frame
            pendingGrassDeforms_.clear();
            grassPlacedThisFrame_.clear();
            // The graduated geometries' refits and prevVertex resyncs go the same
            // way, or this build would queue a record a second time (two builds of
            // one BLAS with one scratch in one command buffer), and one freed by
            // the rebuild below would be named by a dead pointer. Neither is
            // found again by itself, so each is armed again, on what is still
            // alive (the queues' pointers are not read). An edit was found
            // against the fingerprint, which now holds its version: the rows of
            // that geometry are made to differ, and the next build finds it (an
            // interop mesh queues every frame anyway). A resync's flag was
            // cleared when it was queued, and is raised again.
            if (!pendingDynamicGeomRefits_.empty()) {
                std::unordered_set<const void*> edited;
                for (const GeomRefreshOp& op : pendingDynamicGeomRefits_) edited.insert(op.geom);
                for (MeshFingerprint& fp : prevSceneFingerprint)
                    if (edited.count(fp.geom)) fp.geomVersion -= 1u;
                pendingDynamicGeomRefits_.clear();
            }
            if (!pendingDynamicPrevResyncs_.empty()) {
                const auto dropped = [this](const BlasRecord* r) {
                    return std::find(pendingDynamicPrevResyncs_.begin(), pendingDynamicPrevResyncs_.end(), r) !=
                           pendingDynamicPrevResyncs_.end();
                };
                for (auto& [geom, rec] : blasCache)
                    if (dropped(rec.get())) noteResync(geom, rec->dynPrevResyncPending);
                for (auto& [_, st] : skinnedMeshStates)
                    if (st->blas && dropped(st->blas.get())) st->prevResyncPending = true;
            }
            pendingDynamicPrevResyncs_.clear();
            // force=false (matching GLRenderer): with
            // updateMatrix()'s change-detection early-out, only subtrees whose
            // transforms actually moved pay the world-matrix multiplies — a
            // forced pass re-multiplied every node every frame (several
            // ms/frame on Bistro's node count, static or not).
            {
                THREEPP_CPUPROF("scene.1_updateMatrixWorld");
                if (versionsDisabled()) scene.updateMatrixWorld();
                else matrixWalk_.update(scene);
            }
            // A parentless camera (the common case — not add()ed to the scene)
            // is untouched by the scene's updateMatrixWorld, but the LOD level
            // selection below reads camera.matrixWorld. Same guard as
            // GLRenderer::render; change-detected early-out ⇒ ~free.
            if (!camera.parent) camera.updateMatrixWorld();

            // Honour live edits to already-uploaded material textures (e.g. a
            // DataTexture re-baked via setData + needsUpdate). Cheap version
            // scan; only re-uploads + rewrites descriptors when something changed.
            refreshDirtyMaterialTextures();
            // And live edits to material values and maps, as the GL renderer
            // shows them: a changed material is needsUpdate()d here, before
            // the snapshot checks and diffs below read the versions.
            pollMaterialEdits(scene);

            std::fill(meshMovedBits_.begin(), meshMovedBits_.end(), 0u);
            std::fill(drawRowFlagBits_.begin(), drawRowFlagBits_.end(), 0u);
            std::fill(entryPlacedBits_.begin(), entryPlacedBits_.end(), 0u);
            hiddenFlippedThisFrame_ = false;
            slotsEditedThisFrame_ = false;

        }

// Decides whether this frame can reuse last frame's entries (the snapshot fast path):
// the flat check when no structure version moved, else the replay walk.
// Needs: world matrices (prepareSceneBuild). Leaves: sb.snapLean.
void VulkanRenderer::Impl::matchSceneSnapshot(SceneBuildFrame& sb, Object3D& scene, Camera& camera) {
            auto& snapLean = sb.snapLean;
            // SNAPSHOT FAST PATH: replay the last expansion's traversal against
            // cheap invariants. On a match (the overwhelmingly common frame —
            // including matrix-only motion like a driving car or URDF joints),
            // skip the expansion AND the fingerprint re-derivation entirely:
            // reuse last frame's entries/fingerprints, refresh world matrices
            // and version numbers from the live objects, and fall into the
            // SAME diff + non-structural tail below. Mutations are still
            // caught: matrices by the memcmp diff, material/geometry edits by
            // their version reads, structure/visibility/texture-routing
            // changes by the snapshot walk itself (mismatch ⇒ full path).
            // Ahead of it, when nothing in the scene was added, removed or
            // swapped (Object3D::structureVersion): no walk at all, only the
            // nodes a plain field can change (flatSnapshotCheck).
            snapLean = flatSnapshotCheck(scene, camera);
            if (snapLean) ++tlasStats_.flatChecks;
            static const bool flatCheck = vulkan::env::flag("THREEPP_VULKAN_WALK_CHECK");
            if (snapLean && flatCheck) deltaWalkCheck(scene, camera);
            // A moved structure version: something was added, removed or
            // swapped, which the replay walk can only find to fail on.
            const bool structureMoved = !versionsDisabled() && sceneBuilt_ && !sceneSnapshot_.empty() &&
                                        sceneSnapshot_[0].obj == &scene &&
                                        sceneSnapshot_[0].ver != scene.structureVersion();
            if (!snapLean && !structureMoved) {
                THREEPP_CPUPROF("scene.2_snapshotMatch");
                snapLean = sceneSnapshotMatches(scene, camera);
            }
        }

// Brings the entry list up to date. A lean frame refreshes the spans' and lines'
// world matrices in place; otherwise the edit-proportional slot delta is tried and,
// when it does not take the change, the full expansion runs (expandSceneEntries).
// Either structural branch then bumps the snapshot version and, when it placed or
// removed entries, the probe-grid, surface-bake and cutout ones.
// Needs: sb.snapLean. Leaves: lastVisibleEntries_, entrySpans_, the snapshot.
void VulkanRenderer::Impl::refreshSceneEntries(SceneBuildFrame& sb, Object3D& scene, Camera& camera) {
            const auto& snapLean = sb.snapLean;
            if (snapLean) {
                THREEPP_CPUPROF("scene.3_leanMatrixRefresh");
                // Per SPAN: a span's entry world matrices are a pure function
                // of (mesh->matrixWorld, instanceMatrix contents). Neither
                // moved ⇒ every entry matrix is bit-identical to last frame ⇒
                // skip the span entirely — the old per-entry recompute paid
                // getMatrixAt + a 4x4 multiply per instance per frame on
                // fully static fields. instanceMatrix edits are version-gated
                // (setMatrixAt + needsUpdate(), the same contract the GL
                // backend's attribute upload requires).
                refreshSpanMatrices();
                for (auto& le : lastVisibleLines_) {
                    const Object3D* src = le.line ? static_cast<const Object3D*>(le.line)
                                                  : static_cast<const Object3D*>(le.points);
                    std::memcpy(le.worldMatrix.data(), src->matrixWorld->elements.data(), 64);
                }
            } else {
            // The edit-proportional path first (diffSceneWalk, trySlotDelta):
            // when it takes the change, the full expansion below is skipped.
            bool deltaApplied = false;
            // Whether the change placed or removed entries. A delta of nothing
            // but nodes that hold none (a sprite, a lamp, a group) did not.
            bool entriesChanged = true;
            // Whether there is a line or a points to list again after a delta.
            bool anyLines = !lastVisibleLines_.empty();
            if (sceneBuilt_ && !slotsDisabled() && !deltaDisabled()) {
                // Only the subtrees whose structure version moved are visited
                // (when the scene's own did: otherwise the change is in a node's
                // state, which only a complete diff finds).
                const bool useVersions = !versionsDisabled() && !sceneSnapshot_.empty() &&
                                         sceneSnapshot_[0].obj == &scene &&
                                         sceneSnapshot_[0].ver != scene.structureVersion();
                SceneDelta delta;
                const auto holdsEntries = [](const SceneDelta& d) { return !d.spans.empty() || !d.removed.empty(); };
                deltaApplied = diffSceneWalk(scene, camera, delta, useVersions) && trySlotDelta(delta);
                anyLines = anyLines || !delta.lines.empty();
                if (deltaApplied) entriesChanged = holdsEntries(delta);
                if (deltaApplied && useVersions) ++tlasStats_.versionedDeltas;
                if (deltaApplied && useVersions && !flatSnapshotCheck(scene, camera)) {
                    // A state change inside a subtree the versions skipped: the
                    // replay (flips) or one complete diff. When neither takes
                    // it, the full expansion below does, over the rows the
                    // delta left: its structural branch starts them over (see
                    // slotsEditedThisFrame_ there).
                    if (!sceneSnapshotMatches(scene, camera)) {
                        SceneDelta again;
                        deltaApplied = diffSceneWalk(scene, camera, again, false) && trySlotDelta(again);
                        anyLines = anyLines || !again.lines.empty();
                        entriesChanged = entriesChanged || !deltaApplied || holdsEntries(again);
                    }
                }
                static const bool deltaCheck = vulkan::env::flag("THREEPP_VULKAN_WALK_CHECK");
                if (deltaApplied && deltaCheck) deltaWalkCheck(scene, camera);
                // Lines and points added, removed or moved: a list of their own.
                if (deltaApplied && anyLines) listLines();
            }
            if (!deltaApplied) {
            expandSceneEntries(scene, camera);
            }// !deltaApplied
            ++snapshotGen_;
            // All of this is derived from the entries. With the entries as they
            // were it stands, and re-fitting the grid would cost: the fit takes
            // in whatever is in flight, and a grid that comes out different
            // clears every probe (about 10 ms that frame).
            if (entriesChanged) {
                probeGridDirty_ = true;// scene structure changed → re-fit the probe grid
                // ...and re-bake every ParticleField surface height map (F5). The
                // set of things a flake can land on is exactly what just changed,
                // and this is the trigger the plan names ("the same trigger as
                // entry rebuild"). Cheap: it bumps a counter, and only the fields
                // that actually use a map pay for a re-trace.
                if (particleFieldPass_) particleFieldPass_->invalidateSurfaceBakes();
                cutoutRayClassified_ = false;// the fresh entries' rayFarOpaque bits are all reset
            }
            }// !snapLean
        }

// The full expansion: walks the scene into fresh entries, lines, spans and fields
// (reusing last walk's nodes on lazy walks), optionally re-walks without reuse to
// compare, then hands the result to the slot editor or, when it declines, lays the
// entries out anew (walking again in full when the first walk was lazy).
// Needs: refreshSceneEntries found no lean frame and no applicable delta.
// Leaves: the new entries/spans/lines/fields and the snapshot.
void VulkanRenderer::Impl::expandSceneEntries(Object3D& scene, Camera& camera) {
            THREEPP_CPUPROF_NAMED(profExpand, "scene.3b_fullExpansion");
            // Expand the visible scene into one MeshEntry per TLAS instance.
            // Regular meshes contribute one entry; an InstancedMesh contributes
            // count() entries each with worldMatrix = matrixWorld * instanceMat[i].
            std::vector<MeshEntry> built;
            std::vector<LineEntry> builtLines;
            std::vector<EntrySpan> builtSpans;
            // A rebuild almost always lands within a few entries of the last
            // one — a rebuild fires on any add/remove/visibility toggle, which
            // in an editor or a streaming world is routine, not rare. The
            // members below are not moved-from until the very end of this
            // block, so they still hold the previous frame's counts here.
            // Without this a six-figure instanced scene grows from capacity 0
            // through ~17 reallocations, copying ~2N MeshEntry (~128 B each).
            // Capacity only — nothing is appended here, so entry ORDER, which
            // indexes the TLAS and the descriptor rings, is untouched.
            built.reserve(lastVisibleEntries_.size());
            builtLines.reserve(lastVisibleLines_.size());
            builtSpans.reserve(entrySpans_.size());
            // (field, its entry index). Rebuilt only here: a field appearing or
            // disappearing is a structural change, so the snapshot fast path
            // can't reach a frame where this list is stale.
            std::vector<std::pair<ParticleField*, uint32_t>> builtFields;
            // The last walk's nodes, kept for this one to reuse (reuseNode).
            prevSceneSnapshot_.swap(sceneSnapshot_);
            sceneSnapshot_.clear();
            sceneSnapshot_.reserve(prevSceneSnapshot_.size());
            // Re-found below if a visible Sky is still in the scene; a Sky
            // added, removed or toggled is a structural change, so the
            // snapshot fast path never serves a frame where this is stale.
            skySeen_ = nullptr;
            // The walk's outputs, and its record of a node (recordSceneNode).
            SceneWalkOut w{built, builtLines, builtSpans, builtFields, sceneSnapshot_};
            // Lazy rows (VulkanCoreSlots.cpp): an InstancedMesh that already
            // has slots gets its first entry only, the one the slot path reads
            // its per-mesh facts from (the slot path derives any entry it adds
            // itself). A walk the structural rebuild consumes is never lazy: if
            // the slot path declines, the walk runs again in full below.
            w.lazyRows = sceneBuilt_ && !slotsDisabled();
            bool& lazyRows = w.lazyRows;
            bool& anyRowsDeferred = w.anyRowsDeferred;
            const auto recordNode = [&](Object3D& o, bool vis, bool underLod) {
                recordSceneNode(w, o, vis, underLod, camera);
            };
            // Reuse. A mesh node the last walk recorded, under the parent chain
            // it had, that passes the replay walk's unchanged-node test, gives
            // this walk the same snapshot node, span and first entry recordNode
            // would derive, from what the last walk derived: its class (type,
            // routing and material bits, all compared), its exemption and camera
            // attachment (the same ancestors), with the inputs that move without
            // a structural change read live (world matrices, bounds, the instance
            // count, the interop record). Everything else is recorded anew: other
            // kinds, overlays, fields, a visibility flip, a dirty LOD sphere.
            // Lazy walks only (a walk the rebuild consumes records everything).
            static const bool walkCheck = vulkan::env::flag("THREEPP_VULKAN_WALK_CHECK");
            bool reuseNodes = lazyRows && !prevSceneSnapshot_.empty();
            // The last walk's node for each node met: this walk meets them in
            // the same pre-order wherever nothing changed, so a cursor into the
            // last snapshot finds each with no hashing; the index by address is
            // built only at the first node not where the cursor expects it (a
            // subtree added or removed), and the cursor resyncs on it. Was a
            // hash map of every node rebuilt and probed on every edit, plus a
            // hash set for the stable ancestors (the chain below): ~6 ms an edit
            // frame on a GeoScene pack's scene graph.
            size_t prevCursor = 0;
            bool prevIndexBuilt = false;
            // The walk's current chain of ancestors (pre-order: a node's parent
            // is on it), each with whether it is stable.
            struct WalkAncestor {
                const Object3D* obj;
                bool stable;
            };
            std::vector<WalkAncestor> walkChain;
            if (reuseNodes) walkChain.reserve(64);
            const auto prevNodeOf = [&](const Object3D& o) -> const SnapNode* {
                size_t idx = prevSceneSnapshot_.size();
                if (prevCursor < prevSceneSnapshot_.size() && prevSceneSnapshot_[prevCursor].obj == &o) {
                    idx = prevCursor;
                } else {
                    if (!prevIndexBuilt) {
                        prevIndexBuilt = true;
                        prevSnapIndex_.clear();
                        prevSnapIndex_.reserve(prevSceneSnapshot_.size());
                        for (uint32_t k = 0; k < prevSceneSnapshot_.size(); ++k)
                            prevSnapIndex_.emplace(prevSceneSnapshot_[k].obj, k);
                    }
                    if (const auto it = prevSnapIndex_.find(&o); it != prevSnapIndex_.end()) idx = it->second;
                }
                if (idx >= prevSceneSnapshot_.size()) return nullptr;
                prevCursor = idx + 1;
                const SnapNode& p = prevSceneSnapshot_[idx];
                return p.objId == o.id ? &p : nullptr;
            };
            const auto reuseNode = [&](const SnapNode& sn, Object3D& o, bool vis, bool underLod) -> bool {
                if ((sn.flags & kSnapKindMask) != kSnapKindMesh || sn.spanIndex < 0) return false;
                if (((sn.flags & kSnapUnderLod) != 0u) != underLod ||
                    ((sn.flags & kSnapResident) != 0u) != o.resident ||
                    ((sn.flags & kSnapHidden) != 0u) == vis)
                    return false;
                Mesh* m = sn.mesh;
                if (m->numMaterials() > 1u && drawnByParts(nodeKind(o), *m)) return false;
                const auto geom = m->geometry();
                const auto mat = m->material();
                if (geom.get() != sn.geom || mat.get() != sn.mat || (geom && geom->id != sn.geomId) ||
                    (mat && mat->id != sn.matId))
                    return false;
                if (!geom || geom->attributesVersion() != sn.attrVer || !geom->boundingBox) return false;
                // The state no version covers, as the replay reads it.
                const uint32_t state = materialStateBits(sn.mat, sn.wf, sn.basic) | nodeStateBits(o, sn.mesh, sn.flags);
                if (((state ^ sn.flags) & (kSnapMaterialState | kSnapNodeState)) != 0u) return false;
                const bool matHidden = (state & kSnapMatHidden) != 0u;
                InstancedMesh* inst = sn.inst;
                if (inst && (inst->count() != static_cast<size_t>(sn.instCount) || inst->count() == 0u)) return false;
                if (static_cast<size_t>(sn.spanIndex) >= entrySpans_.size()) return false;
                const EntrySpan& os = entrySpans_[static_cast<size_t>(sn.spanIndex)];
                if (os.isFree || os.mesh != m || os.meshId != m->id || os.count == 0u) return false;
                const MeshEntry& oe = lastVisibleEntries_[os.first];
                if (oe.isOverlay || oe.isParticleField || oe.boundsDirty) return false;
                // A displacementMap mesh, before or now, is recorded anew,
                // which widens its bounds.
                if (oe.isDisplacementMapped || noteDisplacement(*m)) return false;
                const bool hidden = !vis || matHidden;

                SnapNode nsn = sn;
                nsn.spanIndex = static_cast<int32_t>(builtSpans.size());
                sceneSnapshot_.push_back(nsn);

                const Vector3 boundsCenter = geom->boundingBox->getCenter();
                bool isVertexInterop = false;
                if (!oe.isSkinned && !oe.isDisplaced && !oe.isGrass && !oe.isMorphed && !oe.isTet) {
                    auto ic = blasCache.find(geom.get());
                    isVertexInterop = (ic != blasCache.end() && ic->second->interop);
                }
                MeshEntry proto{};
                proto.mesh            = m;
                proto.isOverlay       = oe.isOverlay;
                proto.isParticle      = oe.isParticle;
                proto.isSkinned       = oe.isSkinned;
                proto.isDisplaced     = oe.isDisplaced;
                proto.isGrass         = oe.isGrass;
                proto.isMorphed       = oe.isMorphed;
                proto.isTet           = oe.isTet;
                proto.isVertexInterop = isVertexInterop;
                proto.camAttached     = oe.camAttached;
                proto.sensorOnly      = oe.sensorOnly;
                proto.hidden          = hidden;
                proto.emissiveMat     = oe.emissiveMat;
                proto.geomKey         = geom.get();
                proto.boundsCenter[0] = boundsCenter.x;
                proto.boundsCenter[1] = boundsCenter.y;
                proto.boundsCenter[2] = boundsCenter.z;
                proto.boundsRadius    = geom->boundingBox->getSize().length() * 0.5f;
                const Vector3 half = geom->boundingBox->getSize() * 0.5f;
                const EntrySpan sp = emitMeshSpan(built, proto, inst, &half, true, inst != nullptr);
                if (inst) anyRowsDeferred = true;
                builtSpans.push_back(sp);
                return true;
            };
            // Each node's subtree end (SnapNode::subtreeEnd): the walk's stack of
            // the nodes whose subtrees are open.
            std::vector<size_t> snapOpen;
            const auto postRecord = [&](Object3D&) {
                sceneSnapshot_[snapOpen.back()].subtreeEnd = static_cast<uint32_t>(sceneSnapshot_.size());
                snapOpen.pop_back();
            };
            auto visitRecord = [&](Object3D& o, bool vis, bool underLod) -> bool {
                bool reused = false;
                if (reuseNodes) {
                    const SnapNode* prev = prevNodeOf(o);
                    while (!walkChain.empty() && walkChain.back().obj != o.parent) walkChain.pop_back();
                    const bool parentStable =
                            o.parent == nullptr || (!walkChain.empty() && walkChain.back().stable);
                    // Stable: met last time under the same parent, itself stable.
                    const bool stable = prev && prev->parent == o.parent && parentStable;
                    if (stable) reused = reuseNode(*prev, o, vis, underLod);
                    walkChain.push_back({&o, stable});
                }
                if (!reused) recordNode(o, vis, underLod);// pushes exactly one SnapNode
                SnapNode& rec = sceneSnapshot_.back();
                rec.ver = o.structureVersion();
                rec.parentIdx = snapOpen.empty() ? -1 : static_cast<int32_t>(snapOpen.back());
                snapOpen.push_back(sceneSnapshot_.size() - 1);
                if (!vis) rec.flags |= kSnapHidden;
                if (underLod) rec.flags |= kSnapUnderLod;
                if (o.resident) rec.flags |= kSnapResident;
                return (rec.flags & kSnapLod) != 0u;
            };
            walkSceneGraph(scene, true, false, materialParts_, visitRecord, postRecord);
            profExpand.stop();
            if (reuseNodes && walkCheck) {
                // The same walk without reuse, compared node for node.
                auto snapA = std::move(sceneSnapshot_);
                auto builtA = std::move(built);
                auto spansA = std::move(builtSpans);
                auto linesA = std::move(builtLines);
                auto fieldsA = std::move(builtFields);
                auto skyA = skySeen_;
                const bool deferredA = anyRowsDeferred;
                sceneSnapshot_.clear();
                built.clear();
                builtSpans.clear();
                builtLines.clear();
                builtFields.clear();
                skySeen_ = nullptr;
                anyRowsDeferred = false;
                reuseNodes = false;
                walkSceneGraph(scene, true, false, materialParts_, visitRecord, postRecord);
                uint64_t bad = 0;
                const auto mismatch = [&](const char* what, size_t k) {
                    if (bad++ < 8) THREEPP_LOGF(vulkan::kLogScene, Warn, "walk reuse differs: %s %zu", what, k);
                };
                // Field by field: copies leave padding undefined, and a span
                // carries vectors.
                const auto sameSnap = [](const SnapNode& a, const SnapNode& b) {
                    return a.obj == b.obj && a.parent == b.parent && a.objId == b.objId && a.geomId == b.geomId &&
                           a.matId == b.matId && a.mesh == b.mesh && a.inst == b.inst && a.line == b.line &&
                           a.pts == b.pts && a.lod == b.lod && a.geom == b.geom && a.geomB == b.geomB &&
                           a.mat == b.mat && a.wf == b.wf && a.basic == b.basic && a.instCount == b.instCount &&
                           a.spanIndex == b.spanIndex && a.flags == b.flags && a.attrVer == b.attrVer;
                };
                const auto sameRow = [](const MeshEntry& a, const MeshEntry& b) {
                    return a.mesh == b.mesh && a.worldMatrix == b.worldMatrix && a.instanceIndex == b.instanceIndex &&
                           a.isOverlay == b.isOverlay && a.isParticle == b.isParticle && a.hidden == b.hidden &&
                           a.camAttached == b.camAttached && a.sensorOnly == b.sensorOnly &&
                           a.isSkinned == b.isSkinned && a.isDisplaced == b.isDisplaced && a.isGrass == b.isGrass &&
                           a.isMorphed == b.isMorphed && a.isTet == b.isTet && a.isParticleField == b.isParticleField &&
                           a.isVertexInterop == b.isVertexInterop && a.isInstanced == b.isInstanced &&
                           a.isDisplacementMapped == b.isDisplacementMapped &&
                           a.rayFarOpaque == b.rayFarOpaque && a.boundsDirty == b.boundsDirty &&
                           a.emissiveMat == b.emissiveMat && a.geomKey == b.geomKey &&
                           std::memcmp(a.boundsCenter, b.boundsCenter, sizeof(a.boundsCenter)) == 0 &&
                           a.boundsRadius == b.boundsRadius;
                };
                const auto sameSpan = [](const EntrySpan& a, const EntrySpan& b) {
                    return a.mesh == b.mesh && a.inst == b.inst && a.first == b.first && a.count == b.count &&
                           a.meshId == b.meshId && a.hidden == b.hidden && a.meshWorld == b.meshWorld &&
                           a.instMatVersion == b.instMatVersion && a.instColorVersion == b.instColorVersion &&
                           a.fadeKnown == b.fadeKnown && a.movedThisFrame == b.movedThisFrame &&
                           a.instancesMoved == b.instancesMoved &&
                           a.aabbValid == b.aabbValid &&
                           std::memcmp(a.localCenter, b.localCenter, sizeof(a.localCenter)) == 0 &&
                           std::memcmp(a.localHalf, b.localHalf, sizeof(a.localHalf)) == 0 &&
                           a.localRadius == b.localRadius && a.localBoundsValid == b.localBoundsValid &&
                           a.isFree == b.isFree && a.rowsDeferred == b.rowsDeferred &&
                           a.chunkAabbs.size() == b.chunkAabbs.size() && a.probeChunks.size() == b.probeChunks.size();
                };
                if (snapA.size() != sceneSnapshot_.size()) mismatch("snapshot size", snapA.size());
                for (size_t k = 0; k < std::min(snapA.size(), sceneSnapshot_.size()); ++k)
                    if (!sameSnap(snapA[k], sceneSnapshot_[k])) mismatch("snapshot node", k);
                if (builtA.size() != built.size()) mismatch("row count", builtA.size());
                for (size_t k = 0; k < std::min(builtA.size(), built.size()); ++k)
                    if (!sameRow(builtA[k], built[k])) mismatch("row", k);
                if (spansA.size() != builtSpans.size()) mismatch("span count", spansA.size());
                for (size_t k = 0; k < std::min(spansA.size(), builtSpans.size()); ++k)
                    if (!sameSpan(spansA[k], builtSpans[k])) mismatch("span", k);
                if (linesA.size() != builtLines.size()) mismatch("line count", linesA.size());
                if (fieldsA != builtFields) mismatch("fields", fieldsA.size());
                if (skyA != skySeen_) mismatch("sky", 0);
                if (deferredA != anyRowsDeferred) mismatch("deferred rows", 0);
                sceneSnapshot_ = std::move(snapA);
                built = std::move(builtA);
                builtSpans = std::move(spansA);
                builtLines = std::move(linesA);
                builtFields = std::move(fieldsA);
                skySeen_ = skyA;
                anyRowsDeferred = deferredA;
                reuseNodes = true;
            }
            // Stable entry slots (VulkanCoreSlots.cpp): meshes added or
            // removed, a count changed or a first show are written into the
            // entry slots in place, and the frame goes on as a lean one.
            if (trySlotEdit(built, builtSpans, builtFields)) {
                lastVisibleLines_ = std::move(builtLines);
            } else {
            if (lazyRows) {
                // The structural rebuild reads every entry: walk again, in
                // full and with the room to grow laid out.
                THREEPP_CPUPROF("scene.3b_fullExpansion");
                lazyRows = false;
                reuseNodes = false;
                anyRowsDeferred = false;
                built.clear();
                builtLines.clear();
                builtSpans.clear();
                builtFields.clear();
                sceneSnapshot_.clear();
                skySeen_ = nullptr;
                walkSceneGraph(scene, true, false, materialParts_, visitRecord, postRecord);
            }
            // The same entries as before with some hidden or shown is no
            // structural change (the fingerprints match), but the TLAS masks,
            // culls, draw records and emitters must re-read the flags.
            if (built.size() == lastVisibleEntries_.size()) {
                for (size_t i = 0; i < built.size(); ++i) {
                    if (built[i].hidden == lastVisibleEntries_[i].hidden) continue;
                    const size_t w = i >> 5;
                    if (w >= meshMovedBits_.size()) meshMovedBits_.resize(w + 1, 0u);
                    meshMovedBits_[w] |= (1u << (i & 31u));
                    hiddenFlippedThisFrame_ = true;
                    if (!built[i].hidden) probeGridDirty_ = true;// shown: see setSpanHidden
                }
            }
            // The entries are laid out anew: whatever a slot delta did to the
            // rows earlier in this build is superseded, and the frame is the
            // structural one the fingerprint compare below finds it to be. A
            // versioned delta that applied, whose state check then failed and
            // whose complete diff found nothing to apply (a group hidden in
            // the same frame as a removal elsewhere), reaches here with the
            // flag set; left set, it made the frame lean, the lean diff read
            // the old fingerprints by the new spans' rows, and every entry
            // after the removed one drew with its neighbour's material record
            // (the M350 at Trollstigen, 2026-11-03).
            slotsEditedThisFrame_ = false;
            // What the old spans knew of their meshes' motion goes over to the
            // new ones: a rebuild is no reason for the probe fit to count a
            // mover as standing (fitProbeGridToScene).
            {
                std::unordered_map<const Mesh*, unsigned int> movers;
                for (const auto& sp : entrySpans_)
                    if (sp.probeMoved && !sp.isFree) movers.emplace(sp.mesh, sp.meshId);
                if (!movers.empty()) {
                    for (auto& sp : builtSpans) {
                        const auto it = movers.find(sp.mesh);
                        if (it != movers.end() && it->second == sp.meshId) sp.probeMoved = true;
                    }
                }
            }
            lastVisibleEntries_ = std::move(built);
            lastVisibleLines_   = std::move(builtLines);
            entrySpans_         = std::move(builtSpans);
            spansLaidOut();
            particleFields_     = std::move(builtFields);
            }
        }

// A slot edit makes the frame lean from here on (its untouched spans refreshed);
// a lean frame then lands the hidden meshes' admissions and the pending stable ids.
// Needs: refreshSceneEntries. Leaves: sb.snapLean final for this build.
void VulkanRenderer::Impl::settleLeanEntries(SceneBuildFrame& sb) {
            auto& snapLean = sb.snapLean;
            // A slot edit left entries, spans and fingerprints in the shape a
            // lean frame starts from: from here on this frame IS one, with the
            // spans it did not touch refreshed and diffed as on any other.
            if (slotsEditedThisFrame_) {
                snapLean = true;
                THREEPP_CPUPROF("scene.3_leanMatrixRefresh");
                refreshSpanMatrices();
            }
            // Hidden meshes' admissions that are ready land here, on a frame
            // that ends lean (never ahead of a structural rebuild, whose old
            // spans may name meshes that are gone). VulkanCoreSlots.cpp.
            if (snapLean) {
                pumpHiddenAdmissions();
                if (hiddenFlippedThisFrame_) stableIdsPending_ = true;
                refreshPendingStableIds();
            }

        }

// The camera position for the cutout ray distance, and the entries' ray-shadow LOD
// states for this camera, before either TLAS fill reads them.
// Leaves: sb.rayCamPos, sb.rayShadowChanged.
void VulkanRenderer::Impl::captureRayCamera(SceneBuildFrame& sb, Camera& camera) {
            auto& rayCamPos = sb.rayCamPos;
            auto& rayShadowChanged = sb.rayShadowChanged;
            // Camera position for the cutout ray distance (setCutoutRayDistance):
            // read by the lean path's classifyCutoutFar and by the full
            // rebuild's instance loop.
            {
                Vector3 p;
                p.setFromMatrixPosition(*camera.matrixWorld);
                rayCamPos[0] = p.x;
                rayCamPos[1] = p.y;
                rayCamPos[2] = p.z;
            }
            // Ray shadow LOD: the entries' states for this camera, before
            // either TLAS fill reads them (the matrices are this frame's).
            rayShadowChanged = classifyRayShadow(rayCamPos);

        }

// Sizes the per-entry change bits and, on a lean frame, diffs the cached
// fingerprints against the live objects per span (material, geometry and matrix
// changes), updating them in place; a texture swap clears leanOk so the full
// fingerprint path decides.
// Needs: sb.snapLean, sb.dispEpochNow. Leaves: sb.leanOk, the change flags, the
// per-entry geometry/material dirty bits.
namespace {

    // The lines the lean diff compares, asked for some spans ahead: a mesh's
    // fingerprint first, then, once that is here, what it points to.
    void prefetchFingerprint(const vulkan::impl::MeshFingerprint* fp) {
        prefetch(&fp->matVersion);
        prefetch(&fp->matTyped, &fp->attrs.index);
    }
    void prefetchCompared(const vulkan::impl::MeshFingerprint* fp) {
        if (fp->geomTyped) prefetch(&fp->geomTyped->drawRange);
        for (const BufferAttribute* a : {fp->attrs.position, fp->attrs.normal, fp->attrs.uv, fp->attrs.uv2, fp->attrs.color, fp->attrs.index})
            if (a) prefetch(&a->version);
    }

}// namespace

void VulkanRenderer::Impl::diffLeanEntries(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            const auto& dispEpochNow = sb.dispEpochNow;
            const auto& snapLean = sb.snapLean;
            auto& structuralSame = sb.structuralSame;
            auto& matricesSame = sb.matricesSame;
            auto& materialValuesSame = sb.materialValuesSame;
            auto& geomDirtyAny = sb.geomDirtyAny;
            auto& entryGeomDirty = sb.entryGeomDirty;
            auto& leanOk = sb.leanOk;
            // Change flags shared by the LEAN in-place diff and the generic
            // compare loop below — exactly one of the two fills them.
            entryGeomDirty.reset(entries.size());
            sb.matDirtyRuns.clear();

            // LEAN IN-PLACE DIFF: prevSceneFingerprint IS this frame's
            // fingerprint state — diff against the live objects and update it
            // directly instead of copying it into currFp (the copy refcounted
            // 8 shared_ptr<Texture> per entry: ~24k atomics/frame on Bistro's
            // textured materials, measured as the largest remaining cost).
            // Per entry: matrix memcmp, a material-version read through the
            // cached typed pointer, and the composite geometry version through
            // the attribute-pointer cache (attributesVersion() gates its
            // validity — zero string lookups). A bumped material version
            // re-derives that entry's textures FIRST and only commits its
            // updates when they are unchanged; a texture swap aborts to the
            // full fingerprint + compare path (which classifies it STRUCTURAL)
            // with every already-committed entry still holding verified-
            // correct values.
            if (snapLean) {
                THREEPP_CPUPROF("scene.5_leanDiff");
                leanOk = true;
                // Per SPAN: material version, texture set, and geometry
                // versions are per-MESH facts — read them once per span
                // instead of once per instance (the per-entry loop paid a
                // material-version read + four attribute-version reads per
                // instance per frame). Matrix change comes straight from the
                // span refresh above (fp.matrix was updated there in the same
                // pass). Per-entry writes remain only for spans that changed.
                // An edited material's texture set and pbr key, once per
                // material: both read only the mesh's material, and a shared
                // material edited is as many spans as meshes draw with it,
                // seldom next to each other. Filled on edit frames only.
                struct EditedMaterial {
                    MaterialTexSet       tex;
                    std::array<float, 15> pbr;
                };
                std::optional<std::unordered_map<const Material*, EditedMaterial>> edited;
                const size_t spans = entrySpans_.size();
                for (size_t s = 0; s < spans; ++s) {
                    if (!leanOk) break;
                    // Ahead: the fingerprint, then what it points to.
                    if (s + 16u < spans) prefetchFingerprint(prevSceneFingerprint.data() + entrySpans_[s + 16u].first);
                    if (s + 8u < spans && entrySpans_[s + 8u].count != 0u)
                        prefetchCompared(prevSceneFingerprint.data() + entrySpans_[s + 8u].first);
                    EntrySpan& sp = entrySpans_[s];
                    MeshFingerprint& fp0 = prevSceneFingerprint[sp.first];
                    const bool xfmChanged = sp.movedThisFrame;
                    bool matChanged = false;
                    const unsigned int matVer = fp0.matTyped ? fp0.matTyped->version() : 0u;
                    if (matVer != fp0.matVersion) {
                        Mesh* m = sp.mesh;
                        if (!edited) edited.emplace();
                        auto [it, fresh] = edited->try_emplace(m->material().get());
                        if (fresh) it->second = {texSetOf(*m), pbrKeyOf(materialFromMesh(*m))};
                        if (it->second.tex != fp0.tex) {
                            leanOk = false;// texture swap = STRUCTURAL — full path decides
                            break;
                        }
                        matChanged = true;
                        const std::array<float, 15>& pbr = it->second.pbr;
                        for (uint32_t j = 0; j < sp.count; ++j) {
                            auto& fp = prevSceneFingerprint[sp.first + j];
                            fp.matVersion = matVer;
                            fp.pbr = pbr;
                        }
                    }
                    BufferGeometry* g = fp0.geomTyped;
                    const unsigned int av = g->attributesVersion();
                    if (av != fp0.attrVersion) {// attribute added/replaced/removed — re-cache
                        const GeomAttrRefs attrs = GeomAttrRefs::of(*g);
                        for (uint32_t j = 0; j < sp.count; ++j) {
                            auto& fp = prevSceneFingerprint[sp.first + j];
                            fp.attrVersion = av;
                            fp.attrs = attrs;
                        }
                    }
                    // No version covers the draw range: it is compared here, where
                    // the geometry is read anyway (enqueueVertexInterop acts on it).
                    if (g->drawRange.start != sp.drawRange.start || g->drawRange.count != sp.drawRange.count) {
                        sp.drawRange    = g->drawRange;
                        interopScanDue_ = true;
                    }
                    const unsigned int gv = fp0.attrs.combinedVersion();// = geomVersionOf(*g)
                    const bool geomChanged = (gv != fp0.geomVersion);
                    // A material edit that moved its displacementMap re-displaces
                    // the geometry (see the generic compare).
                    const bool dispMoved = (matChanged || (dispEpochNow && entries[sp.first].isDisplacementMapped)) &&
                                           !entries[sp.first].isParticle && displacementChanged(*sp.mesh);
                    if (geomChanged || dispMoved) {
                        for (uint32_t j = 0; j < sp.count; ++j)
                            prevSceneFingerprint[sp.first + j].geomVersion = gv;
                        // Particle billboard meshes mutate their attributes every
                        // frame but own no BLAS — flagging geomDirty would fire a
                        // per-frame vkDeviceWaitIdle for a refit that skips them
                        // anyway (blasCache miss). The billboard pass re-uploads
                        // their vertex cache itself, version-gated.
                        if (!entries[sp.first].isParticle) {
                            geomDirtyAny = true;
                            for (uint32_t j = 0; j < sp.count; ++j) {
                                entryGeomDirty.set(sp.first + j);
                                entries[sp.first + j].boundsDirty = true;
                            }
                            // boundingBox invalidation — mirrors the generic loop.
                            if (auto gg = sp.mesh->geometry()) gg->boundingBox.reset();
                            sp.localBoundsValid = false;
                            sp.aabbValid = false; sp.cullPartial = false;
                            sp.probeChunksValid = 0;
                        }
                    }
                    if (xfmChanged) matricesSame = false;// fp.matrix refreshed with the span above
                    if (matChanged) {
                        materialValuesSame = false;
                        sb.matDirtyRuns.emplace_back(sp.first, sp.count);
                    }
                    // An instance-matrix edit alone marked its own entries
                    // (refreshSpanMatrices, EntrySpan::instancesMoved).
                    if ((xfmChanged && !sp.instancesMoved) || matChanged || geomChanged) {
                        const size_t lastW = (size_t(sp.first) + sp.count - 1) >> 5;
                        if (lastW >= meshMovedBits_.size()) meshMovedBits_.resize(lastW + 1, 0u);
                        for (uint32_t i = sp.first; i < sp.first + sp.count; ++i)
                            meshMovedBits_[i >> 5] |= (1u << (i & 31u));
                    }
                }
                if (!leanOk) {
                    // Partial in-place updates are all verified-correct values;
                    // reset the flags and let the full fingerprint + compare
                    // re-derive and classify (texture swap ⇒ structural rebuild).
                    structuralSame = true;
                    matricesSame = true;
                    materialValuesSame = true;
                    geomDirtyAny = false;
                    entryGeomDirty.reset(entries.size());
                }
            }
        }

// The full path's per-entry fingerprints (when the lean diff did not settle the
// frame), copied from last frame's where nothing about the entry moved.
// Needs: sb.leanOk. Leaves: sb.currFp.
void VulkanRenderer::Impl::fingerprintEntries(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            auto& currFp = sb.currFp;
            const auto& leanOk = sb.leanOk;

            // Per-entry fingerprint construction (full path only — the lean
            // path diffed prev's fingerprints in place above). Hot path on big
            // static scenes (Bistro): when mesh + mat + geom pointers all match
            // prev frame AND mat->version() also matches, the 8 texture-of
            // lookups and materialFromMesh (~21 dynamic_casts/mesh) all return
            // identical results — copy them straight from
            // prevSceneFingerprint[i] and only refresh the world matrix.
            if (!leanOk) {
            THREEPP_CPUPROF("scene.5b_fingerprint");
            currFp.resize(entries.size());
            const bool prevValid = sceneBuilt_ && prevSceneFingerprint.size() == entries.size();
            // Per-Material memo for the slow (non-fast-path) branch: the nine
            // texture-of lookups + materialFromMesh are a pure function of the
            // mesh's Material* and dominate a structural rebuild when instanced
            // geometry shares one material across hundreds of entries. Cache the
            // derived texture pointers + PBR floats and reuse them per material.
            struct FpMatDerived {
                MaterialTexSet tex;
                std::array<float, 15> pbr;
            };
            std::unordered_map<const Material*, FpMatDerived> fpMemo;
            for (size_t i = 0; i < entries.size(); ++i) {
                const MeshEntry& en = entries[i];
                Mesh* m = en.mesh;
                auto matSp = m->material();
                const Material* matPtr = matSp.get();
                const unsigned int matVer = matPtr ? matPtr->version() : 0u;
                const void* geomPtr = m->geometry().get();
                const unsigned int geomVer = geomVersionOf(*m->geometry());

                MeshFingerprint& fp = currFp[i];
                bool fastPath = false;
                if (prevValid) {
                    const auto& p = prevSceneFingerprint[i];
                    if (p.mesh == m && p.mat == matPtr && p.geom == geomPtr &&
                        p.meshId == m->id && p.geomId == m->geometry()->id &&
                        p.matId == (matPtr ? matPtr->id : 0u) &&
                        p.instanceIndex == en.instanceIndex &&
                        p.matVersion == matVer && p.geomVersion == geomVer) {
                        // Texture pointers + pbr live on the material; matVersion
                        // unchanged means none of them moved. Copy everything from
                        // prev, then overwrite matrix (transform can change without
                        // bumping mat version — Object3D xfm is independent) and
                        // the overlay flag (entries were just re-expanded; a flag
                        // flip is exactly what the structural compare must see).
                        fp = p;
                        fp.matrix = en.worldMatrix;
                        fp.overlay = en.isOverlay;
                        fp.classBits = en.classBits();
                        fastPath = true;
                    }
                }

                if (!fastPath) {
                    fp.mesh = m;
                    fp.geom = geomPtr;
                    fp.mat  = matPtr;
                    fp.meshId = m->id;
                    fp.geomId = m->geometry()->id;
                    fp.matId  = matPtr ? matPtr->id : 0u;
                    fp.matVersion = matVer;
                    fp.geomVersion = geomVer;
                    fp.matTyped  = matPtr;
                    fp.geomTyped = m->geometry().get();
                    fp.attrVersion = fp.geomTyped->attributesVersion();
                    fp.attrs = GeomAttrRefs::of(*fp.geomTyped);
                    const Material* matKey = matPtr;
                    auto memoIt = fpMemo.find(matKey);
                    if (memoIt == fpMemo.end()) {
                        FpMatDerived d{texSetOf(*m), pbrKeyOf(materialFromMesh(*m))};
                        memoIt = fpMemo.emplace(matKey, std::move(d)).first;
                    }
                    const FpMatDerived& d = memoIt->second;
                    fp.tex           = d.tex;
                    fp.instanceIndex = en.instanceIndex;
                    fp.overlay       = en.isOverlay;
                    fp.classBits     = en.classBits();
                    fp.matrix        = en.worldMatrix;
                    fp.pbr           = d.pbr;
                }
            }
            }// !leanOk (fingerprint re-derivation)
        }

// The deformer scans: per-entry dirty bits for skinned poses, displaced and grass
// meshes and morph influences; a lean frame folds them into the moved bits and
// the *DirtyAny flags here.
// Needs: the entries, sb.leanOk. Leaves: the entry*Dirty bits and, lean, the flags.
void VulkanRenderer::Impl::scanDeformers(SceneBuildFrame& sb, Camera& camera) {
            // The ocean's patches (DisplacedMesh::Lod) lie round this frame's camera.
            oceanLodEye_.setFromMatrixPosition(*camera.matrixWorld);
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            // The water's frame: the +Y and +X of the ocean whose fine cascade
            // the shade reads (the first displaced mesh without that), the
            // world's without one.
            {
                Vector3 up(0.f, 1.f, 0.f), ax(1.f, 0.f, 0.f), origin;
                bool exact = false, any = false;
                VkDeviceAddress shore = 0, lod = 0;
                for (const uint32_t s : spanKinds_.displaced) {
                    if (exact) break;
                    const auto& sp = entrySpans_[s];
                    const auto& w = entries[sp.first].worldMatrix;
                    const Vector3 x(w[0], w[1], w[2]), y(w[4], w[5], w[6]);
                    if (!(x.lengthSq() > 0.f) || !(y.lengthSq() > 0.f)) continue;
                    const auto it = displacedStates.find(static_cast<const DisplacedMesh*>(entries[sp.first].mesh));
                    const DisplacedMeshState* st = it != displacedStates.end() ? it->second.get() : nullptr;
                    exact = st && oceanFineHeightView != VK_NULL_HANDLE && st->cascades[st->chopFineIdx].dyn &&
                            st->cascades[st->chopFineIdx].dyn->ht().view == oceanFineHeightView;
                    if (exact || !any) {
                        up.copy(y).normalize();
                        ax.copy(x).normalize();
                        origin.set(w[12], w[13], w[14]);
                        shore = st && st->wake && up.y > 0.999f ? st->wake->shoreDepthAddress() : 0;
                        lod   = st ? st->lodTable[currentFrame].address : 0;
                    }
                    any = true;
                }
                oceanWaterUp_     = up;
                oceanWaterX_      = ax;
                oceanWaterOrigin_ = origin;
                oceanPresent_     = any;
                oceanShoreAddr_   = shore;
                oceanLodAddr_     = lod;
            }
            auto& bonesDirtyAny = sb.bonesDirtyAny;
            auto& displacedDirtyAny = sb.displacedDirtyAny;
            auto& grassDirtyAny = sb.grassDirtyAny;
            auto& morphDirtyAny = sb.morphDirtyAny;
            const auto& leanOk = sb.leanOk;
            auto& entryBonesDirty = sb.entryBonesDirty;
            auto& entryDisplacedDirty = sb.entryDisplacedDirty;
            auto& entryGrassDirty = sb.entryGrassDirty;
            auto& entryMorphDirty = sb.entryMorphDirty;

            // Per-entry bone-dirty bits. SkinnedMesh poses change without
            // touching the SkinnedMesh's worldMatrix, so the matrix-fingerprint
            // misses them. We compare current Skeleton::boneMatrices against
            // the cached prevBoneMats for each known SkinnedMesh; first-time
            // skinned meshes mark dirty so the structural-rebuild path skins
            // before its first ray trace. Gated on the cached isSkinned flag
            // so non-skinned entries skip the type probe entirely.
            entryBonesDirty.reset(entries.size());
            // A deforming mesh's draw range, on the record of its own (a shared
            // record's: enqueueVertexInterop). Its next refresh rebuilds the
            // BLAS for it.
            const auto rangeMoved = [this](const auto& st, const Mesh& m) {
                const auto geom = m.geometry();
                if (!st.blas || !geom || !takeDrawRange(*st.blas, *geom)) return false;
                ++drawInputsVersion_;
                ++drawFactsEpoch_;
                return true;
            };
            // Hair draws as many of its strands as this view has a use for.
            for (const uint32_t s : spanKinds_.tet) {
                auto* hair = dynamic_cast<Hair*>(entries[entrySpans_[s].first].mesh);
                if (!hair) continue;
                hair->impl()->look(*hair, camera, static_cast<float>(renderExtent().height));
                if (const auto it = tetMeshStates.find(hair); it != tetMeshStates.end()) rangeMoved(*it->second, *hair);
            }
            {
            THREEPP_CPUPROF("scene.6_deformerScans");
            // Deformer kinds are per-MESH: each scan goes over the spans of its
            // own (SpanKinds).
            for (const uint32_t s : spanKinds_.skinned) {
                const auto& sp = entrySpans_[s];
                for (size_t i = sp.first; i < size_t(sp.first) + sp.count; ++i) {
                auto* sm = static_cast<SkinnedMesh*>(entries[i].mesh);
                auto stIt = skinnedMeshStates.find(sm);
                if (stIt == skinnedMeshStates.end()) {
                    entryBonesDirty.set(i);
                    continue;
                }
                if (rangeMoved(*stIt->second, *sm)) {
                    entryBonesDirty.set(i);
                    continue;
                }
                sm->skeleton->update();
                const auto& bm = sm->skeleton->boneMatrices;
                // The mesh's own place counts too: a mesh moved without its
                // bones stays where they hold it, which takes the new inverse.
                if (bm.size() != stIt->second->prevBoneMats.size() ||
                    std::memcmp(bm.data(), stIt->second->prevBoneMats.data(),
                                bm.size() * sizeof(float)) != 0 ||
                    stIt->second->prevBindInverse != sm->bindMatrixInverse.elements) {
                    entryBonesDirty.set(i);
                    continue;
                }
                // A face that talks while the body stands still: its morph
                // weights alone re-skin it (skinning.comp blends them first).
                if (!stIt->second->morphRanges.empty()) {
                    const auto& inf  = sm->morphTargetInfluences();
                    const auto& prev = stIt->second->prevInfluences;
                    if (inf.size() != prev.size() ||
                        std::memcmp(inf.data(), prev.data(), inf.size() * sizeof(float)) != 0) {
                        entryBonesDirty.set(i);
                    }
                }
                }
            }
            }

            // DisplacedMesh — intrinsically dirty every frame (FFT spectrum
            // advances continuously). Same per-entry-bool pattern as bones,
            // routed through the cached isDisplaced flag instead of a fresh
            // dynamic_cast every frame.
            entryDisplacedDirty.reset(entries.size());
            for (const uint32_t s : spanKinds_.displaced) {
                const auto& sp = entrySpans_[s];
                for (uint32_t j = 0; j < sp.count; ++j) entryDisplacedDirty.set(sp.first + j);
            }

            // GrassMesh — intrinsically dirty every frame (wind advances) UNLESS
            // the field is frozen by the distance gate (params.maxAnimDistance).
            // A frozen (far) field is NOT dirty ⇒ it is not queued for a wind
            // dispatch/BLAS refit, not folded into grassDirtyAny, and not marked
            // moved — it holds its last displaced pose. It STILL stays in the TLAS
            // (culling never touches the TLAS), so off-screen/ranged grass keeps
            // casting shadows and appearing in reflections/GI. Grass keeps no
            // prevVertex buffer, so a skipped frame reports zero per-vertex motion
            // exactly like an animated frame — no TAA ghosting from the freeze.
            entryGrassDirty.reset(entries.size());
            {
                THREEPP_CPUPROF("scene.6_deformerScans");
                // Camera world position (translation column of matrixWorld).
                const auto& cw = camera.matrixWorld->elements;
                const Vector3 camPos(cw[12], cw[13], cw[14]);
                for (const uint32_t s : spanKinds_.grass) {
                    const auto& sp = entrySpans_[s];
                    // A field the slot path admitted takes its first deform here.
                    // One whose state was built for a geometry it no longer draws
                    // (swapped, its new state still to be admitted) takes none.
                    // A hidden one takes none (grassWantsDeform).
                    auto* gm = static_cast<GrassMesh*>(entries[sp.first].mesh);
                    const auto stIt = grassStates.find(gm);
                    if (stIt == grassStates.end() || stIt->second->liveCheck.lock() != gm->geometry()) continue;
                    for (uint32_t j = 0; j < sp.count; ++j) {
                        const size_t i = size_t(sp.first) + j;
                        if (grassWantsDeform(*stIt->second, entries[i].hidden, grassShouldAnimate(entries[i], camPos)))
                            entryGrassDirty.set(i);
                    }
                }
            }

            // Morphed meshes — dirty when morphTargetInfluences changed.
            // Skinned meshes that also carry morph targets are handled by the
            // bone path above (skinning.comp blends the targets before the
            // skin, and the scan there compares their weights too) so we skip
            // them here. Both predicates come from the cached fingerprint
            // flags; the getMorphAttributes hash lookup + SkinnedMesh
            // dynamic_cast used to run for every entry every frame.
            entryMorphDirty.reset(entries.size());
            {
            THREEPP_CPUPROF("scene.6_deformerScans");
            for (const uint32_t s : spanKinds_.morphed) {
                const auto& sp = entrySpans_[s];
                if (entries[sp.first].isSkinned) continue;
                for (size_t i = sp.first; i < size_t(sp.first) + sp.count; ++i) {
                Mesh* m = entries[i].mesh;
                auto mIt = morphedMeshStates.find(m);
                if (mIt == morphedMeshStates.end()) {
                    entryMorphDirty.set(i);
                    continue;
                }
                if (rangeMoved(*mIt->second, *m)) {
                    entryMorphDirty.set(i);
                    continue;
                }
                auto* morphObj = m->as<ObjectWithMorphTargetInfluences>();
                if (!morphObj) continue;
                const auto& inf = morphObj->morphTargetInfluences();
                const auto& prev = mIt->second->prevInfluences;
                if (inf.size() != prev.size() ||
                    std::memcmp(inf.data(), prev.data(), inf.size() * sizeof(float)) != 0) {
                    entryMorphDirty.set(i);
                }
                }
            }
            }

            // LEAN path: the deformer dirty bits (bones / displaced / morph)
            // come from the scans above — fold them into the moved-bits mask
            // and the *DirtyAny flags exactly like the generic loop does.
            if (leanOk) {
                THREEPP_CPUPROF("scene.6_deformerScans");
                const SpanKinds& kinds = spanKinds_;
                for (const auto* list : {&kinds.skinned, &kinds.displaced, &kinds.grass, &kinds.morphed})
                for (const uint32_t s : *list) {
                    const auto& sp = entrySpans_[s];
                    const auto& e0 = entries[sp.first];
                    const bool placedNow = e0.isGrass && !grassPlacedThisFrame_.empty() &&
                                           std::find(grassPlacedThisFrame_.begin(), grassPlacedThisFrame_.end(),
                                                     sp.mesh) != grassPlacedThisFrame_.end();
                    for (size_t i = sp.first; i < size_t(sp.first) + sp.count; ++i) {
                        const bool b = entryBonesDirty[i];
                        const bool d = entryDisplacedDirty[i];
                        const bool gr = entryGrassDirty[i];
                        const bool mo = entryMorphDirty[i];
                        if (!(b || d || gr || mo)) continue;
                        if (b) bonesDirtyAny = true;
                        if (d) displacedDirtyAny = true;
                        if (gr) grassDirtyAny = true;
                        if (mo) morphDirtyAny = true;
                        if (placedNow) continue;
                        const size_t w = i >> 5;
                        if (w >= meshMovedBits_.size()) meshMovedBits_.resize(w + 1, 0u);
                        meshMovedBits_[w] |= (1u << (i & 31u));
                    }
                }
            }
        }

// The non-structural update: when the scene was built before and the fingerprints
// line up, classifies the change; with no structural change it queues the deformer
// refreshes, the geometry and prevVertex refreshes, patches the material table and
// refits the TLAS in place, and the build is finished.
// Returns true when the build is finished; false when the full rebuild must run (a
// structural change, or a geometry whose vertex or index count changed).
// Needs: every phase above.
bool VulkanRenderer::Impl::updateSceneInPlace(SceneBuildFrame& sb) {
            auto& currFp = sb.currFp;
            const auto& structuralSame = sb.structuralSame;
            const auto& matricesSame = sb.matricesSame;
            const auto& materialValuesSame = sb.materialValuesSame;
            const auto& bonesDirtyAny = sb.bonesDirtyAny;
            const auto& displacedDirtyAny = sb.displacedDirtyAny;
            const auto& grassDirtyAny = sb.grassDirtyAny;
            const auto& tetDirtyAny = sb.tetDirtyAny;
            const auto& geomDirtyAny = sb.geomDirtyAny;
            const auto& morphDirtyAny = sb.morphDirtyAny;
            const auto& leanOk = sb.leanOk;
            // Continuous-motion fast path: when only the per-mesh matrices
            // changed (everything else — topology, materials, textures —
            // matches), refit the TLAS in place and let the deferred shade's
            // ray-query reproject.
            // We only have to detect the matrix-only case ahead of time;
            // motion matrices themselves are computed each frame in
            // renderFrame so we can defer the host write past the fence wait.
            // (entries IS lastVisibleEntries_ — cached in place, both paths.)
            if (sceneBuilt_ && (leanOk || currFp.size() == prevSceneFingerprint.size())) {
                compareFingerprints(sb);
                pollInstanceColors(sb);
                if (structuralSame) {
                    queueDeformerRefits(sb);
                    refreshTetMeshes(sb);
                    // Geometries whose prevVertex was re-snapshotted (to OLD
                    // positions) this frame. The prevVertex re-sync pass below
                    // must SKIP these so their legitimate change-frame deformation
                    // motion survives — they settle on the next clean frame.

                    enqueueVertexInterop(sb);
                    if (refreshDirtyGeometry(sb)) return false;
                    queueSkinnedPrevResyncs(sb);
                    resyncPrevVertices(sb);
                    collectInstanceClassChanges(sb);
                    patchMaterialDescs(sb);
                    refitTlasInPlace(sb);
                    // Anything that reached one of the change branches above
                    // reshapes the DrawInfo/indirect content — invalidate the
                    // per-view indirect skip caches. A fully quiet frame (the
                    // common static case) leaves the version untouched.
                    if (!matricesSame || !materialValuesSame || geomDirtyAny ||
                        bonesDirtyAny || displacedDirtyAny || grassDirtyAny ||
                        tetDirtyAny || morphDirtyAny || blasRefsChanged_) {
                        ++drawInputsVersion_;
                    }
                    // Update prevSceneFingerprint so later frames compare
                    // against this frame's state, not stale. (The lean path
                    // diffed + updated prevSceneFingerprint in place.)
                    if (!leanOk) prevSceneFingerprint = std::move(currFp);
                    return true;
                }
            }
            return false;
        }

// The generic compare (full path only; the lean diff filled the flags itself):
// classifies each entry's change as structural, matrix, material values, deformer
// or geometry data, sets the per-entry bits and the moved bits, and mirrors the
// geometry-dirty invalidation onto the spans.
// Needs: sb.currFp, the deformer bits. Leaves: the change flags.
void VulkanRenderer::Impl::compareFingerprints(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            const auto& dispEpochNow = sb.dispEpochNow;
            auto& currFp = sb.currFp;
            auto& structuralSame = sb.structuralSame;
            auto& matricesSame = sb.matricesSame;
            auto& materialValuesSame = sb.materialValuesSame;
            auto& bonesDirtyAny = sb.bonesDirtyAny;
            auto& displacedDirtyAny = sb.displacedDirtyAny;
            auto& grassDirtyAny = sb.grassDirtyAny;
            auto& geomDirtyAny = sb.geomDirtyAny;
            auto& morphDirtyAny = sb.morphDirtyAny;
            auto& entryGeomDirty = sb.entryGeomDirty;
            const auto& leanOk = sb.leanOk;
            auto& entryBonesDirty = sb.entryBonesDirty;
            auto& entryDisplacedDirty = sb.entryDisplacedDirty;
            auto& entryGrassDirty = sb.entryGrassDirty;
            auto& entryMorphDirty = sb.entryMorphDirty;
            // Four classes of change:
            //   structural    — pointers (mesh/geom/mat/textures): full rebuild.
            //   matrices      — per-mesh world matrices: TLAS refit + bit set.
            //   materialVals  — pbr floats (KHR_animation_pointer animates colors,
            //                   roughness, etc): re-upload matDescs in place + bit set.
            //   geomData      — same BufferGeometry pointer but attribute version
            //                   bumped (user mutated vertices in-place): re-upload
            //                   data + in-place BLAS rebuild + TLAS refit. Falls
            //                   through to structural if vertex/index count changed.
            // Splitting matters: KHR_animation_pointer changes pbr every frame
            // without changing any pointer or texture. Lumping it under
            // structural caused a full rebuild every frame, which reset
            // the gbuf+sampleIndex globally and froze accumulation
            // scene-wide.
            // The LEAN path already filled the change flags in its in-place
            // diff; only the full path runs the generic compare here.
            if (!leanOk) {
            THREEPP_CPUPROF("scene.5c_genericCompare");
            for (size_t i = 0; i < currFp.size(); ++i) {
                const auto& a = currFp[i];
                const auto& b = prevSceneFingerprint[i];
                if (a.mesh != b.mesh || a.geom != b.geom || a.mat != b.mat ||
                    // Same addresses, different objects (see MeshFingerprint):
                    // STRUCTURAL, so the rebuild's liveCheck prune drops the
                    // dead objects' GPU resources before anything is looked
                    // up by those addresses again.
                    a.meshId != b.meshId || a.geomId != b.geomId || a.matId != b.matId ||
                    // TLAS membership flip (wireframe/overlay toggled) — the
                    // instance set changed, so a refit would MODE_UPDATE with
                    // a different instance count than the last build (spec
                    // violation → corrupt TLAS → traversal hang). Rebuild.
                    a.overlay != b.overlay || a.tex != b.tex || a.classBits != b.classBits) {
                    THREEPP_LOGF(vulkan::kLogScene, Debug, "full rebuild: %s '%s'",
                                 a.mesh != b.mesh || a.meshId != b.meshId   ? "another mesh"
                                 : a.geom != b.geom || a.geomId != b.geomId ? "another geometry on"
                                 : a.mat != b.mat || a.matId != b.matId     ? "another material on"
                                 : a.tex != b.tex                           ? "another texture on"
                                 : a.overlay != b.overlay                   ? "overlay toggled on"
                                                                            : "another class of",
                                 lastVisibleEntries_[i].mesh ? lastVisibleEntries_[i].mesh->name.c_str() : "");
                    structuralSame = false;
                    break;
                }
                const bool xfmChanged   = std::memcmp(a.matrix.data(), b.matrix.data(), sizeof(a.matrix)) != 0;
                // matVersion catches changes the pbr float-array doesn't —
                // notably KHR_texture_transform animation (rotation/offset/
                // scale of a texture). PropertyBinding bumps Material::version
                // on every setMaterialProperty hit, so this fires whenever
                // anything on the material has been touched even if the
                // PBR floats themselves didn't move.
                const bool matChanged   = std::memcmp(a.pbr.data(),    b.pbr.data(),    sizeof(a.pbr))    != 0
                                          || a.matVersion != b.matVersion;
                const bool bonesChanged = entryBonesDirty[i];
                const bool dispChanged  = entryDisplacedDirty[i];
                const bool grassChanged = entryGrassDirty[i];
                const bool geomChanged  = (a.geomVersion != b.geomVersion);
                const bool morphChanged = entryMorphDirty[i];
                if (xfmChanged) matricesSame = false;
                if (matChanged) {
                    materialValuesSame = false;
                    const auto at = static_cast<uint32_t>(i);
                    if (!sb.matDirtyRuns.empty() && sb.matDirtyRuns.back().first + sb.matDirtyRuns.back().second == at)
                        ++sb.matDirtyRuns.back().second;
                    else
                        sb.matDirtyRuns.emplace_back(at, 1u);
                }
                // A material edit that moved its displacementMap (map, scale,
                // bias, transform; Material::needsUpdate) re-displaces the
                // geometry: the refresh below then rebuilds its record whole.
                const bool dispMoved = (matChanged || (dispEpochNow && entries[i].isDisplacementMapped)) &&
                                       !entries[i].isParticle && displacementChanged(*entries[i].mesh);
                if (bonesChanged) bonesDirtyAny = true;
                if (dispChanged)  displacedDirtyAny = true;
                if (grassChanged) grassDirtyAny = true;
                // Particle billboard meshes mutate attributes every frame but
                // own no BLAS; never flag them geomDirty (would fire a per-
                // frame vkDeviceWaitIdle for a refit that skips them). The
                // billboard pass re-uploads their vertex cache itself.
                if ((geomChanged || dispMoved) && !entries[i].isParticle) {
                    geomDirtyAny = true;
                    entryGeomDirty.set(i);
                    entries[i].boundsDirty = true;
                    // Invalidate the cached boundingBox so the next
                    // cullEntriesAgainstFrustum recomputes it from the
                    // current positions. Without this, plain meshes with
                    // in-place vertex updates (PhysX soft bodies) keep
                    // the rest-pose AABB and get culled out by the raster
                    // pass once the body settles outside that stale box —
                    // gbuffer ends up with sky at those pixels and the
                    // hybrid deferred shade renders the background through them.
                    if (auto g = entries[i].mesh->geometry()) {
                        g->boundingBox.reset();
                    }
                }
                if (morphChanged) morphDirtyAny = true;
                // All flavors of change invalidate this pixel's history —
                // share the same per-mesh bit. Reproject+halve FC for any
                // of: matrix shift, pbr shift, pose deformation, ocean
                // surface displacement, geometry data mutation, morph blend.
                if (xfmChanged || matChanged || bonesChanged || dispChanged || geomChanged || morphChanged) {
                    const size_t w = i >> 5;
                    if (w >= meshMovedBits_.size()) meshMovedBits_.resize(w + 1, 0u);
                    meshMovedBits_[w] |= (1u << (i & 31u));
                }
            }
            // The lean diff invalidates span bounds itself; the generic
            // compare above only fills per-entry bits — mirror the geom-
            // dirty invalidation onto the spans (the expansion snapshotted
            // local bounds BEFORE the edit was detected).
            if (geomDirtyAny) {
                for (auto& sp : entrySpans_) {
                    if (sp.first < entryGeomDirty.size() && entryGeomDirty[sp.first]) {
                        sp.localBoundsValid = false;
                        sp.aabbValid = false; sp.cullPartial = false;
                        sp.probeChunksValid = 0;
                    }
                }
            }
            }
        }

// Instance colours, which no fingerprint sees: polled per span and routed through
// the material-values patch.
// Leaves: sb.materialValuesSame, sb.matDirtyRuns and moved bits for changed spans.
void VulkanRenderer::Impl::pollInstanceColors(SceneBuildFrame& sb) {
            auto& materialValuesSame = sb.materialValuesSame;
            // Instance colors live in the entries' GeometryDescs (see
            // setGeomInstanceColor), but no fingerprint sees them: they are
            // neither a material version nor a geometry attribute. Poll
            // the attribute per span and route a change through the
            // material-values patch. Only consumed when structuralSame; a
            // structural rebuild re-derives every desc and re-records.
            for (const uint32_t s : spanKinds_.instanced) {
                auto& sp = entrySpans_[s];
                const FloatBufferAttribute* col = sp.inst->instanceColor();
                const unsigned int colVer = col ? col->version : ~0u;
                if (col == sp.instColorAttr && colVer == sp.instColorVersion) continue;
                sp.instColorAttr    = col;
                sp.instColorVersion = colVer;
                materialValuesSame = false;
                const size_t lastW = (size_t(sp.first) + sp.count - 1) >> 5;
                if (lastW >= meshMovedBits_.size()) meshMovedBits_.resize(lastW + 1, 0u);
                sb.matDirtyRuns.emplace_back(sp.first, sp.count);
                for (uint32_t i = sp.first; i < sp.first + sp.count; ++i) meshMovedBits_[i >> 5] |= (1u << (i & 31u));
            }
        }

// No structural change: re-skins the posed skinned meshes, queues the displaced and
// grass deforms and refreshes the morphed BLASes whose dirty flags are set.
// Needs: the deformer bits and flags.
void VulkanRenderer::Impl::queueDeformerRefits(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            const auto& bonesDirtyAny = sb.bonesDirtyAny;
            const auto& displacedDirtyAny = sb.displacedDirtyAny;
            const auto& grassDirtyAny = sb.grassDirtyAny;
            const auto& morphDirtyAny = sb.morphDirtyAny;
            auto& entryBonesDirty = sb.entryBonesDirty;
            auto& entryDisplacedDirty = sb.entryDisplacedDirty;
            auto& entryGrassDirty = sb.entryGrassDirty;
            auto& entryMorphDirty = sb.entryMorphDirty;
            if (bonesDirtyAny) {
                THREEPP_CPUPROF("scene.6b_bonesQueue");
                // Re-skin every SkinnedMesh whose pose changed and
                // rebuild its BLAS in place. The BLAS handle/address
                // stays valid, but the BLAS's wrapping AABB grows when
                // a pose pushes vertices outside the previous extents
                // — the TLAS caches that AABB at build/refit time, so
                // without a TLAS refit rays get culled before they
                // reach the BLAS, clipping the silhouette.
                for (size_t i = entryBonesDirty.next(0); i < entries.size(); i = entryBonesDirty.next(i + 1u)) {
                    auto* sm = static_cast<SkinnedMesh*>(entries[i].mesh);
                    auto stIt = skinnedMeshStates.find(sm);
                    if (stIt == skinnedMeshStates.end()) continue;
                    // A state that no longer fits its mesh's geometry (here and
                    // in the queues below) is left alone until a structural
                    // rebuild's prune replaces it.
                    if (!deformStateMatches(*stIt->second, *sm)) continue;
                    refreshSkinnedBlas(*sm, *stIt->second);
                }
            }
            if (displacedDirtyAny) {
                THREEPP_CPUPROF("scene.6b_displacedQueue");
                // Queue each DisplacedMesh water update (FFT chain →
                // water_displace.comp → BLAS rebuild in place); the
                // chain is recorded into the frame command buffer by
                // the "deform.water" pass — NO blocking one-shot submit
                // (the old drain stalled the CPU on all in-flight GPU
                // work, tens of ms on large scenes). The CPU height-
                // field mirror is NOT taken here: this runs before the
                // frame's fence wait, while the frames in flight may
                // still be copying into the readback — beginDeferredFrame
                // mirrors the queued meshes right after vkWaitForFences,
                // from the readback slot that fence proves complete.
                const float now = static_cast<float>(frameNowSec());
                std::vector<std::pair<DisplacedMesh*, DisplacedMeshState*>> drawn;
                for (const uint32_t s : spanKinds_.displaced) {
                    const auto& e = entries[entrySpans_[s].first];
                    if (e.hidden) continue;
                    auto*      dm   = static_cast<DisplacedMesh*>(e.mesh);
                    const auto stIt = displacedStates.find(dm);
                    if (stIt != displacedStates.end() && deformStateMatches(*stIt->second, *dm))
                        drawn.emplace_back(dm, stIt->second.get());
                }
                shareOceanInputs(drawn);
                for (size_t i = entryDisplacedDirty.next(0); i < entries.size(); i = entryDisplacedDirty.next(i + 1u)) {
                    auto* dm = static_cast<DisplacedMesh*>(entries[i].mesh);
                    // A hidden sea nobody asks the height of rests: no FFT, no
                    // shore, no BLAS (2 ms). It runs on from the clock the
                    // frame it is shown again.
                    if (entries[i].hidden && !dm->wantsHeightReadback) continue;
                    auto stIt = displacedStates.find(dm);
                    if (stIt == displacedStates.end() || !deformStateMatches(*stIt->second, *dm)) continue;
                    syncOceanChop(*dm, *stIt->second);
                    pendingDisplacedDeforms_.emplace_back(dm, stIt->second.get(), now);
                    ++dm->frameTick;
                }
            }
            if (grassDirtyAny) {
                THREEPP_CPUPROF("scene.6b_grassQueue");
                // Queue each GrassMesh deform; the grass_wind dispatch +
                // BLAS refit are recorded into the frame command buffer
                // by the "deform.grass" pass (no blocking submit), mirroring
                // the skinned-mesh path. One mesh = one TLAS instance.
                for (size_t i = entryGrassDirty.next(0); i < entries.size(); i = entryGrassDirty.next(i + 1u)) {
                    auto* gm = static_cast<GrassMesh*>(entries[i].mesh);
                    auto stIt = grassStates.find(gm);
                    if (stIt == grassStates.end()) continue;
                    pendingGrassDeforms_.emplace_back(gm, stIt->second.get());
                    ++gm->frameTick;
                }
            }
            if (morphDirtyAny) {
                THREEPP_CPUPROF("scene.6b_morphQueue");
                std::unordered_set<Mesh*> refreshed;
                for (size_t i = entryMorphDirty.next(0); i < entries.size(); i = entryMorphDirty.next(i + 1u)) {
                    Mesh* m = entries[i].mesh;
                    if (!refreshed.insert(m).second) continue;
                    auto mIt = morphedMeshStates.find(m);
                    if (mIt == morphedMeshStates.end() || !deformStateMatches(*mIt->second, *m)) continue;
                    refreshMorphedBlas(*m, *mIt->second);
                }
            }
        }

// Tet-skinned soft bodies: one refresh per mesh per frame, flagged as motion.
// Leaves: sb.tetDirtyAny.
void VulkanRenderer::Impl::refreshTetMeshes(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            auto& tetDirtyAny = sb.tetDirtyAny;
            // Tet-skinned soft bodies (PhysX) deform every frame — re-upload
            // their collision-tet positions, queue the GPU skin + BLAS refit,
            // and flag motion for reprojection/TAA like the other deformers.
            // At most one refresh per mesh per frame: refreshTetBlas advances
            // the tetPos write ring, whose depth only covers the in-flight
            // frames if it moves once per submission.
            std::unordered_set<Mesh*> tetRefreshed;
            for (const uint32_t s : spanKinds_.tet) {
                const auto& sp = entrySpans_[s];
                for (size_t i = sp.first; i < size_t(sp.first) + sp.count; ++i) {
                    if (!tetRefreshed.insert(entries[i].mesh).second) continue;
                    auto tIt = tetMeshStates.find(entries[i].mesh);
                    if (tIt == tetMeshStates.end() || !deformStateMatches(*tIt->second, *entries[i].mesh)) continue;
                    if (takeDrawRange(*tIt->second->blas, *entries[i].mesh->geometry())) ++drawFactsEpoch_;
                    refreshTetBlas(*entries[i].mesh, *tIt->second);
                    tetDirtyAny = true;
                    const size_t w = i >> 5;
                    if (w >= meshMovedBits_.size()) meshMovedBits_.resize(w + 1, 0u);
                    meshMovedBits_[w] |= (1u << (i & 31u));
                }
            }
        }

// The unconditional per-frame enqueue of armed vertex-interop records, with each
// plain entry's isVertexInterop and drawRange snapshot refreshed per span.
// Leaves: sb.interopDirtyAny; geometry-dirty bits for a changed draw range.
void VulkanRenderer::Impl::enqueueVertexInterop(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            auto& geomDirtyAny = sb.geomDirtyAny;
            auto& entryGeomDirty = sb.entryGeomDirty;
            auto& interopDirtyAny = sb.interopDirtyAny;
            // ── Zero-copy vertex interop: the UNCONDITIONAL enqueue ──
            // Everything else on this path is gated on the composite
            // BufferAttribute version (geomVersionOf, entryGeomDirty). A
            // foreign device producer bumps none of those — it writes
            // GPU memory the host never sees — so an interop record would
            // read "clean" forever, its BLAS would never refit, and the
            // ray-traced view (shadows, reflections, GI, lidar) would
            // quietly diverge from the rasterized one while the picture
            // looked fine. Same reasoning, same answer as the tet path
            // pushing pendingTetRebuilds_ every frame regardless.
            //
            // The scan finds nothing on a frame when no record is armed, none
            // was made or armed or disarmed since the last one
            // (interopScanDue_) and no geometry's draw range moved (the lean
            // diff compares them and raises the same flag).
            if (hiddenFlippedThisFrame_ || slotsEditedThisFrame_ || !sb.leanOk) interopScanDue_ = true;
            if (!interopScanDue_) return;
            interopScanDue_ = false;
            if (!blasCache.empty()) {
                std::unordered_set<const BufferGeometry*> interopEnqueued;
                // One plain entry: its isVertexInterop, its record's drawRange
                // snapshot, and an armed interop's per-frame enqueue. True when it
                // tore its mesh's interop down (fixed capacity broken).
                const auto plainEntry = [&](size_t i) -> bool {
                    if (entries[i].isSkinned || entries[i].isDisplaced ||
                        entries[i].isGrass || entries[i].isTet) return false;
                    const BufferGeometry* geomKey = entries[i].mesh->geometry().get();
                    auto cIt = blasCache.find(geomKey);
                    // Refresh MeshEntry::isVertexInterop in place, every
                    // frame, for every plain entry — set and clear. This
                    // is what lets the flag be trusted without
                    // a structural rebuild behind it: arming interop
                    // changes no pointer, matrix, material or attribute
                    // version, so no fingerprint diff can see it, and the
                    // snapshot fast path reuses last frame's MeshEntry
                    // objects verbatim. Deriving it here — on the
                    // canonical entry list, before cullEntriesAgainstFrustum
                    // and buildIndirectDrawData run later this frame —
                    // makes it live in both paths and stale in neither.
                    // BufferGeometry::drawRange is not covered by any
                    // BufferAttribute version, so a set_draw_range-only
                    // frame would sail through the DrawInfo skip
                    // signature with commands built for the OLD range.
                    // Compare against the record's snapshot here — the
                    // same always-runs loop that refreshes
                    // isVertexInterop — and bump drawInputsVersion_ on change:
                    // new DrawInfo inputs must (EntrySpan contract).
                    // A non-interop record ALSO gets the geom-dirty
                    // flags: its BLAS holds the old span, and the
                    // refresh-op collection below runs the canonical
                    // fix (drained rebuild for an occasional change,
                    // graduation to the frame-cb refit for a mesh that
                    // animates its range every frame). Interop records
                    // need neither — their unconditional per-frame
                    // enqueue reads drawRange at record time.
                    if (cIt != blasCache.end()) {
                        auto& r0 = *cIt->second;
                        if (takeDrawRange(r0, *geomKey)) {
                            ++drawInputsVersion_;
                            ++drawFactsEpoch_;// the kept draw ranges (no version shows it)
                            if (!r0.interop && r0.as != VK_NULL_HANDLE) {
                                geomDirtyAny = true;
                                entryGeomDirty.set(i);
                            }
                        }
                    }
                    const bool iop = (cIt != blasCache.end() && cIt->second->interop);
                    entries[i].isVertexInterop = iop;
                    if (!iop) return false;
                    interopScanDue_ = true;// queued every frame
                    auto& rec = *cIt->second;

                    // Interop requires FIXED-CAPACITY geometry: the
                    // fullRebuild path destroys rec.vertex on any count
                    // change, and with it the exported allocation a
                    // foreign API has already imported — an OS handle
                    // that keeps working while pointing at freed memory.
                    // Tear the interop down HERE instead, so the exports
                    // are released deliberately and the application is
                    // told, rather than losing them inside a rebuild that
                    // has no idea they existed.
                    auto* posAttr = entries[i].mesh->geometry()->getAttribute<float>("position");
                    auto* idxAttr = entries[i].mesh->geometry()->getIndex();
                    const uint32_t curVtx = posAttr ? static_cast<uint32_t>(posAttr->count()) : 0u;
                    const uint32_t curIdx = idxAttr ? static_cast<uint32_t>(idxAttr->count()) : 0u;
                    if (posAttr && (curVtx != rec.vertexCount || curIdx != rec.indexCount)) {
                        THREEPP_LOG(vulkan::kLogInterop, Warn) << "vertex interop: geometry changed "
                                     "topology (" << rec.vertexCount << " -> " << curVtx
                                  << " verts) - interop needs fixed-capacity geometry, so "
                                     "it is being DISABLED for this mesh. Allocate for the "
                                     "maximum triangle count once and write degenerates "
                                     "for the unused tail.";
                        disableVertexInterop(*entries[i].mesh);
                        return true;
                    }
                    if (!interopEnqueued.insert(geomKey).second) return false;

                    pendingDynamicGeomRefits_.push_back({geomKey, &rec});
                    rec.lastDirtyFrame = frameSerial_;
                    noteResync(geomKey, rec.dynPrevResyncPending);
                    interopDirtyAny = true;
                    // The surface deforms every frame, so its pixels'
                    // temporal history is invalid every frame — same bit
                    // the tet loop above stamps for the same reason.
                    const size_t w = i >> 5;
                    if (w >= meshMovedBits_.size()) meshMovedBits_.resize(w + 1, 0u);
                    meshMovedBits_[w] |= (1u << (i & 31u));
                    return false;
                };
                // Walked per SPAN, not per entry: a span is one mesh's entries (an
                // InstancedMesh's instances), so the record lookup and the drawRange
                // compare answer the same for all of them, and in an entry walk only
                // the span's first entry can act — after it the record's drawRange
                // snapshot is current and interopEnqueued is per geometry. The rest
                // take the first's isVertexInterop. The entry walk did a blasCache
                // hash lookup per instance: 2.0 to 2.4 ms a frame, still or moving,
                // at about 100k instances in 4k meshes (pine-forest's orbit,
                // scratch/orbitperf). A span whose first entry tore interop down walks
                // its rest entry by entry, as before; spans that do not tile the
                // entries (the slot editor keeps them contiguous) fall back to the walk.
                THREEPP_CPUPROF("scene.6c_interopSpans");
                const bool spansTile = !entrySpans_.empty() &&
                        size_t(entrySpans_.back().first) + entrySpans_.back().count == entries.size();
                if (!spansTile) {
                    for (size_t i = 0; i < entries.size(); ++i) plainEntry(i);
                } else {
                    for (const auto& sp : entrySpans_) {
                        if (sp.count == 0) continue;
                        const size_t i0 = sp.first, end = i0 + sp.count;
                        const auto& e0 = entries[i0];
                        // deformer flags are per mesh: the span's first entry speaks for it
                        if (e0.isSkinned || e0.isDisplaced || e0.isGrass || e0.isTet) continue;
                        if (plainEntry(i0)) {
                            for (size_t i = i0 + 1; i < end; ++i) plainEntry(i);
                            continue;
                        }
                        if (sp.count == 1) continue;
                        const auto cIt = blasCache.find(e0.mesh->geometry().get());
                        const bool iop = cIt != blasCache.end() && cIt->second->interop;
                        // The rest hold the first's answer already unless the record's
                        // interop state moved since the last frame: two reads, not a
                        // write per entry (a MeshEntry a cache line each, the writes
                        // alone were 0.6 ms a frame at 167k entries, 2026-11-01).
                        if (entries[i0 + 1].isVertexInterop != iop || entries[end - 1].isVertexInterop != iop)
                            for (size_t i = i0 + 1; i < end; ++i) entries[i].isVertexInterop = iop;
                    }
                }
            }

        }

// Re-uploads geometries whose attribute versions changed: through the frame command
// buffer where it can, else drained and refreshed in place here.
// Returns true when a vertex or index count changed: the full rebuild must run.
// Leaves: sb.geomRefreshedThisFrame.
bool VulkanRenderer::Impl::refreshDirtyGeometry(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            const auto& geomDirtyAny = sb.geomDirtyAny;
            auto& entryGeomDirty = sb.entryGeomDirty;
            auto& geomRefreshedThisFrame = sb.geomRefreshedThisFrame;
            if (geomDirtyAny) {
                THREEPP_CPUPROF("scene.6d_geomDirtyScan");
                // Re-upload vertex data for geometries whose
                // BufferAttribute versions changed and rebuild their
                // BLAS in-place. If any geometry changed its vertex or
                // index count (topology change), we can't reuse the
                // old buffers — fall through to the full structural
                // rebuild instead.
                //
                // ensureSceneBuilt runs in render() BEFORE renderFrame
                // waits on inFlight[currentFrame], so up to
                // kFramesInFlight prior frames may still be reading
                // rec.vertex/normal/index via closest_hit's
                // GeometryDesc.vertexAddress fetches (and the hybrid
                // raster gbuffer pass binds the same buffer as a
                // vertex buffer). Memcpying into those buffers
                // mid-flight is a device-lost on NVIDIA. Drain
                // everything device-wide before mutating shared BLAS
                // buffers. Only a record without normals takes that drain.
                // Every other edit, the first included, records its
                // upload + refit into the frame cb via
                // recordDynamicGeomRefits, ordered behind the in-flight
                // frames on the queue: an edit every few frames (a rut
                // ribbon written every third frame) used to drain on
                // every write, 10 to 17 ms each, because it never made
                // three frames in a row. Build the op lists first,
                // decide after.
                bool topologyChanged = false;
                std::unordered_set<const BufferGeometry*> refreshedGeoms;
                std::vector<GeomRefreshOp> refreshOps;
                for (size_t i = entryGeomDirty.next(0); i < entries.size(); i = entryGeomDirty.next(i + 1u)) {
                    // A soft body's shape is its nodes', whatever its vertices
                    // say (PhysxSoftBody writes them too).
                    if (entries[i].isTet) continue;
                    // A record of the mesh's own, made from the vertices
                    // edited: the rebuild makes it again (its prune).
                    if (entries[i].isSkinned || entries[i].isMorphed) {
                        topologyChanged = true;
                        THREEPP_LOGF(vulkan::kLogScene, Debug, "full rebuild: the vertices of '%s' changed in number or kind",
                                     entries[i].mesh ? entries[i].mesh->name.c_str() : "");
                        break;
                    }
                    if (entries[i].isDisplaced) continue;
                    if (entries[i].isGrass)     continue;

                    const BufferGeometry* geomKey = entries[i].mesh->geometry().get();
                    if (refreshedGeoms.count(geomKey)) continue;

                    auto cIt = blasCache.find(geomKey);
                    if (cIt == blasCache.end()) continue;
                    auto& rec = *cIt->second;
                    // Already enqueued unconditionally above, and its
                    // host attributes are stale by definition — letting
                    // it fall through here would double-enqueue it and,
                    // worse, take the host-pack branch that overwrites
                    // the producer's data with those stale arrays.
                    if (rec.interop) continue;

                    auto* posAttr = entries[i].mesh->geometry()->getAttribute<float>("position");
                    auto* idxAttr = entries[i].mesh->geometry()->getIndex();
                    if (!posAttr) continue;

                    const uint32_t curVtx = static_cast<uint32_t>(posAttr->count());
                    const uint32_t curIdx = idxAttr ? static_cast<uint32_t>(idxAttr->count()) : 0u;
                    // A narrowed (compressAttributes) normal that changed: the
                    // in-place refresh uploads float normals only, and the
                    // rebuild widens it.
                    const BufferGeometry& g = *entries[i].mesh->geometry();
                    const bool narrowNormalEdited = g.hasAttribute("normal") && !g.getAttribute<float>("normal") &&
                                                    attrVersionsOf(g).normal != rec.attrVersions.normal;
                    // A displacementMap record, or one that should now be:
                    // the in-place refits upload the geometry's own
                    // positions, so it is rebuilt whole (buildBlasFor
                    // displaces).
                    if (rec.dispSig != 0u || displacementSignatureOf(geomKey) != 0u ||
                        curVtx != rec.vertexCount || curIdx != rec.indexCount ||
                        !refreshFitsPacking(rec, *entries[i].mesh->geometry()) || narrowNormalEdited) {
                        topologyChanged = true;
                        THREEPP_LOGF(vulkan::kLogScene, Debug, "full rebuild: the vertices of '%s' changed in number or kind",
                                     entries[i].mesh ? entries[i].mesh->name.c_str() : "");
                        break;
                    }

                    // Streak accounting for graduation: a record dirty
                    // kDynamicGraduationStreak frames in a row is a
                    // per-frame CPU deformer (Flock's merged birds, a
                    // rewritten trail), not an occasional edit, and
                    // keeps a staging ring for the rest of its life
                    // instead of a staging buffer per edit.
                    rec.dirtyStreak = (frameSerial_ - rec.lastDirtyFrame <= 1)
                            ? rec.dirtyStreak + 1u
                            : 1u;
                    rec.lastDirtyFrame = frameSerial_;

                    // None for a record without normals (flatNormals).
                    auto* nrmAttr = rec.flatNormals ? nullptr : entries[i].mesh->geometry()->getAttribute<float>("normal");
                    // An attribute put in another's place: its updateRange
                    // says what was written in it, not what differs from the
                    // one these buffers hold.
                    if (posAttr->id != rec.attrVersions.positionId) posAttr->updateRange.count = -1;
                    if (nrmAttr && nrmAttr->id != rec.attrVersions.normalId) nrmAttr->updateRange.count = -1;
                    // The frame-cb route uploads float normals: a narrowed
                    // one, unchanged, stays as it is on the other route.
                    const bool frameRoute = nrmAttr != nullptr || rec.flatNormals;
                    if (!frameRoute) {
                        // Diagnostics (THREEPP_VK_DRAW_STATS): which edits drain the device.
                        static const bool logDrains = vulkan::env::integer("THREEPP_VK_DRAW_STATS").value_or(0) > 0;
                        static std::unordered_set<const void*> logged;
                        if (logDrains && logged.insert(geomKey).second)
                            THREEPP_LOGF(vulkan::kLogDrawStats, Info, "drained edit: mesh '%s', %u verts, narrowed normals",
                                         entries[i].mesh->name.c_str(), rec.vertexCount);
                    }
                    if (frameRoute) {
                        if (!rec.perFrameDynamic &&
                            rec.dirtyStreak >= BlasRecord::kDynamicGraduationStreak) {
                            // Graduate: allocate the staging ring, one
                            // slot per frame in flight, each holding
                            // positions then normals in the buffers'
                            // own (possibly packed) formats.
                            const VkDeviceSize nrmBytes = !nrmAttr ? 0u
                                    : (rec.packedMask & kPackedNormal)
                                    ? VkDeviceSize(rec.vertexCount) * sizeof(uint32_t)
                                    : VkDeviceSize(nrmAttr->array().size()) * sizeof(float);
                            rec.dynStagingSlotBytes = rec.vbBytes + nrmBytes;
                            rec.dynStaging = createBuffer(
                                    ctx->allocator(), ctx->device(),
                                    rec.dynStagingSlotBytes * kFramesInFlight,
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VMA_MEMORY_USAGE_AUTO,
                                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                            rec.perFrameDynamic = true;
                            ++dynGeomStats_.graduated;
                            // Settling now happens through the frame cb
                            // — the draining host-side resync pass must
                            // never touch this record again.
                            rec.prevVertexResyncPending = false;
                            THREEPP_LOG(vulkan::kLogGeometry, Debug) << "geometry ("
                                      << rec.vertexCount << " verts) dirty "
                                      << rec.dirtyStreak
                                      << " frames in a row - graduated to the "
                                         "per-frame dynamic path (staging ring, "
                                         "frame-cb refit)";
                        }
                        // A record still in its static storage (built
                        // without ALLOW_UPDATE, or compacted) moves to
                        // updatable storage now, before this frame's TLAS
                        // fill reads its address. So does a record whose
                        // draw range has grown past what its structure was
                        // created for: the refit builds the live count, and
                        // a marching-cubes surface that gains triangles at
                        // every rebuild (spot_slam's SLAM surface) used to
                        // build past the end of its storage, which was
                        // VK_ERROR_DEVICE_LOST at the next submit or a
                        // neighbouring vertex buffer drawn as a fan of
                        // garbage (2026-10-18). moveToUpdatableBlasStorage
                        // is a no-op for an updatable record that still
                        // fits. The old pair is retired: earlier frames in
                        // flight still trace it.
                        // A record without a structure (a geometry only
                        // overlay meshes draw) has nothing to move.
                        if (ctx->rayQuerySupported() && rec.as != VK_NULL_HANDLE &&
                            moveToUpdatableBlasStorage(rec, updatableBlasSize(rec, *entries[i].mesh->geometry()),
                                                       /*retireOld=*/true)) {
                            rec.blasBuiltFlags = 0;// the next build is a MODE_BUILD
                        }
                        // Settles through the frame cb (dynPrevResyncPending);
                        // the draining host-side resync pass stays out.
                        rec.prevVertexResyncPending = false;
                        noteResync(geomKey, rec.dynPrevResyncPending);
                        ensurePrevVertex(rec);
                        pendingDynamicGeomRefits_.push_back({geomKey, &rec});
                    } else {
                        refreshOps.push_back({geomKey, &rec});
                    }
                    refreshedGeoms.insert(geomKey);
                }
                if (topologyChanged) {
                    // Vertex/index count changed — can't reuse BLAS
                    // buffers. Fall through to the full structural
                    // rebuild path below, and drop any dynamic ops
                    // queued this pass: the rebuild destroys + re-admits
                    // their records from current CPU data (their
                    // geomVersion is only stamped at record time, so
                    // the version mismatch guarantees the re-admit).
                    pendingDynamicGeomRefits_.clear();
                    return true;
                }
                if (!refreshOps.empty()) {
                    THREEPP_CPUPROF("scene.6x_geomRefreshDrain");
                    check(vkDeviceWaitIdle(ctx->device()), "vkDeviceWaitIdle (pre-BLAS-refresh)");
                    ++dynGeomStats_.drains;
                    refreshGeomBlasBatch(refreshOps);
                    for (const auto& op : refreshOps) geomRefreshedThisFrame.insert(op.geom);
                }
            }

            return false;
        }

// A skinned rig that stopped this frame: one vertex -> prevVertex copy queued.
void VulkanRenderer::Impl::queueSkinnedPrevResyncs(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            auto& entryBonesDirty = sb.entryBonesDirty;
            // A rig that stopped this frame: recordSkinnedDeforms
            // snapshots vertex -> prevVertex only for pending states,
            // so prevVertex still holds the pose before the last step.
            // One vertex -> prevVertex copy (recordDynamicGeomRefits,
            // the deform.dynGeom pass, which the graph orders before
            // deform.skin; a resyncing state is not pending this frame)
            // collapses its motion to zero, as for a graduated record.
            for (const uint32_t s : spanKinds_.skinned) {
                const auto& sp = entrySpans_[s];
                for (size_t i = sp.first; i < size_t(sp.first) + sp.count; ++i) {
                    if (entryBonesDirty[i]) continue;
                    auto stIt = skinnedMeshStates.find(static_cast<SkinnedMesh*>(entries[i].mesh));
                    if (stIt == skinnedMeshStates.end()) continue;
                    SkinnedMeshState& st = *stIt->second;
                    if (!st.prevResyncPending || !st.blas) continue;
                    st.prevResyncPending = false;
                    pendingDynamicPrevResyncs_.push_back(st.blas.get());
                }
            }

        }

// The prevVertex re-sync of plain meshes that stopped being edited (drained), and
// the frame-cb resync of graduated records.
// Needs: sb.geomRefreshedThisFrame.
void VulkanRenderer::Impl::resyncPrevVertices(SceneBuildFrame& sb) {
            const auto& geomRefreshedThisFrame = sb.geomRefreshedThisFrame;
            // ── prevVertex re-sync ──────────────────────────────────
            // A plain mesh updated in place (e.g. a re-rolled terrain)
            // keeps prevVertex frozen at its PRE-update positions once it
            // stops being geom-dirty: refreshGeomBlasBatch's Phase B only
            // runs on the change frame. The G-buffer VS then reads a stale
            // inPrevPos every subsequent frame → a constant nonzero motion
            // vector on a static surface → the denoiser/TAA reject history
            // forever → the mesh stays noisy and visibly shakes. One frame
            // after the update settles (the record is no longer refreshed
            // this frame) we copy vertex → prevVertex so motion collapses
            // back to zero, exactly like initial-build static geometry.
            // Skinned/displaced/tet own their own every-frame snapshot and
            // never enter refreshGeomBlasBatch, so they are untouched.
            {
                THREEPP_CPUPROF("scene.6e_resyncScan");
                std::vector<BlasRecord*> resyncRecs;
                size_t waiting = 0;
                for (size_t k = 0; k < resyncGeoms_.size(); ++k) {
                    const BufferGeometry* geomKey = resyncGeoms_[k];
                    const auto recIt = blasCache.find(geomKey);
                    if (recIt == blasCache.end()) continue;
                    BlasRecord* rec = recIt->second.get();
                    // Graduated records settle through the frame cb — a
                    // drain here would defeat the whole path. The first
                    // CLEAN frame after a dirty run records one
                    // vertex→prevVertex copy in recordDynamicGeomRefits
                    // and motion collapses to zero, same contract as
                    // the host-side pass below.
                    if (rec->perFrameDynamic || rec->dynPrevResyncPending) {
                        if (rec->dynPrevResyncPending &&
                            rec->lastDirtyFrame != frameSerial_) {
                            pendingDynamicPrevResyncs_.push_back(rec);
                            rec->dynPrevResyncPending = false;
                        }
                        if (rec->dynPrevResyncPending || rec->prevVertexResyncPending) resyncGeoms_[waiting++] = geomKey;
                        continue;
                    }
                    if (!rec->prevVertexResyncPending) continue;
                    // Re-snapshotted this frame → keep its change-frame
                    // motion; settle on the next clean frame instead.
                    if (geomRefreshedThisFrame.count(geomKey)) {
                        resyncGeoms_[waiting++] = geomKey;
                        continue;
                    }
                    resyncRecs.push_back(rec);
                }
                resyncGeoms_.resize(waiting);
                if (!resyncRecs.empty()) {
                    THREEPP_CPUPROF("scene.6y_prevResyncDrain");
                    // Same in-flight hazard as the refresh above: prior
                    // frames may still read prevVertex as a vertex buffer,
                    // so drain device-wide before overwriting it.
                    check(vkDeviceWaitIdle(ctx->device()),
                          "vkDeviceWaitIdle (pre-prevVertex-resync)");
                    ++dynGeomStats_.drains;
                    VkCommandBuffer cb = beginOneShot();
                    for (BlasRecord* rec : resyncRecs) {
                        if (rec->prevVertex.handle != VK_NULL_HANDLE && rec->vbBytes > 0) {
                            VkBufferCopy region{};
                            region.size = rec->vbBytes;
                            vkCmdCopyBuffer(cb, rec->vertex.handle,
                                            rec->prevVertex.handle, 1, &region);
                        }
                        rec->prevVertexResyncPending = false;
                    }
                    endAndSubmitOneShot(cb, "prevVertex resync");
                }
            }

        }

// What forces the TLAS fill even without motion: compacted BLASes, hidden or shown
// entries and slot edits (a full build), and LOD fade changes (a refit).
// Leaves: sb.instClassChanged, sb.rayMasksChanged.
void VulkanRenderer::Impl::collectInstanceClassChanges(SceneBuildFrame& sb) {
            auto& instClassChanged = sb.instClassChanged;
            // Material patch FIRST, then the TLAS fill: the fill derives each
            // instance's ray mask and FORCE_OPAQUE flag from the table, so
            // it must read THIS frame's materials. A patched entry whose
            // visibility class flipped (a blinker crossing the emitter threshold,
            // opacity dropping below 1) sets instClassChanged, which forces the
            // fill even on a frame with no motion, and a full build.
            // A BLAS compacted (compactAsync) or rebuilt for vertex interop
            // since the last fill: every instance of it re-referenced, a full
            // build.
            if (blasRereferenced_) {
                blasRereferenced_ = false;
                instClassChanged = true;
            }
            if (hiddenFlippedThisFrame_ || slotsEditedThisFrame_) {
                // Hidden or shown in place: new ray masks (a full TLAS
                // build, like any class change), every view's cull and
                // draw records, and the emitter walk. A slot edit is the
                // same event with instances added or removed.
                instClassChanged = true;
                ++drawInputsVersion_;
                cachedEmissiveEntryCount_ = static_cast<size_t>(-1);
            }
            // LOD fades: new words re-record the draws.
            {
                THREEPP_CPUPROF("scene.6f_lodFades");
                const LodFadeChange fc = refreshLodFades(false);
                if (fc.words) ++drawInputsVersion_;
                // Which rays meet a crossfade's side is in the instance's
                // mask, which a refit may change (the instance definitions
                // are what an update updates). Its rows are marked; a forest
                // on the move had one or two flip on every frame, and each
                // was a full build.
                if (fc.masks) sb.rayMasksChanged = true;
            }
        }

// The material-values patch: re-derives the dirty entries' material records and
// instance colours, flagging class and emitter changes.
// Needs: sb.matDirtyRuns. Leaves: sb.instClassChanged.
void VulkanRenderer::Impl::patchMaterialDescs(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            const auto& materialValuesSame = sb.materialValuesSame;
            auto& instClassChanged = sb.instClassChanged;
            if (!materialValuesSame) {
                THREEPP_CPUPROF("scene.8_matDescPatch");
                // Material-values-only update: rebuild MaterialDescs into
                // the host-side cache, mark every per-frame slot dirty,
                // and let renderFrame flush after the next fence wait.
                // Pointers and textures haven't changed, so slot count
                // and texture indices stay valid; only the pbr floats
                // need to flow through. The old single-buffer path called
                // vkDeviceWaitIdle here on every animated-pbr frame —
                // stalling the whole device just to memcpy a few KB.
                // Multi-buffered: this frame's slot is safe to write
                // post-fence; the other slot gets flushed when its turn
                // comes around (it's still serving the previous frame's
                // in-flight RT trace right now).
                // The table is per material: a changed material
                // rewrites its record once, and an entry whose instance
                // colour changed rewrites the colour in its GeometryDesc.
                // Overlay/skipped entries keep record 0.
                // TARGETED PATCH: only entries whose material version
                // actually bumped (matDirtyRuns) get their MaterialDesc
                // re-derived. materialFromMesh is a ~25-dynamic_cast walk
                // (plus each albedoTexOf/…/occlusionTexOf is another typed
                // probe + shared_ptr churn); re-deriving EVERY entry here
                // turned a single brake-light / blinker emissive toggle into
                // an O(scene) stall — tens of ms once InstancedMesh foliage
                // expands the scene to tens of thousands of entries, firing
                // several times a second while a blinker ticks. The table
                // already holds correct values for every unchanged entry (it
                // survives matrix-only frames untouched), and a changed
                // material keeps its pointer + textures (a texture swap aborts
                // to the full structural rebuild), so its dedup index stays
                // valid. Full fallback only if the cache size somehow doesn't
                // match (never on the fast path that reaches here).
                const bool patchMatDescs = geomDescsCached_.size() == entries.size();
                if (!patchMatDescs) {
                    // Every entry re-derived below into a fresh table;
                    // every entry's index and every record dirty.
                    geomDescsCached_.resize(entries.size());
                    for (GeometryDesc& gd : geomDescsCached_) setGeomMatIdx(gd, 0u);
                    matTableReset();
                    markGeomDescsWhole();
                }
                matTableBeginPass();
                // One-entry memo of the material's desc. A dirty instanced span is
                // N consecutive entries sharing one Material, and an
                // instance-color edit dirties all of them; without the
                // memo each re-runs materialFromMesh + the texture-of
                // walk. Patch mode only: the memoised desc is valid for
                // every entry of the same Material.
                const Material* memoMat = nullptr;
                MaterialDesc memoMd{};
                // ...and every desc built this pass, by material: the meshes
                // of an edited shared material are seldom next to each other
                // in the entry list, and each miss of the one-entry memo
                // rebuilt the same desc (~25 casts and the texture walk).
                std::optional<std::unordered_map<const Material*, MaterialDesc>> builtDescs;
                const auto patchEntry = [&](size_t i) {
                    const MeshEntry& en = entries[i];
                    if (en.isOverlay) return;// raster-overlay only — no MaterialDesc
                    Mesh* m = en.mesh;
                    const Material* mat = m->material().get();
                    if (patchMatDescs && mat != memoMat && builtDescs) {
                        if (const auto it = builtDescs->find(mat); it != builtDescs->end()) {
                            memoMat = mat;
                            memoMd  = it->second;
                        }
                    }
                    if (!(patchMatDescs && memoMat && mat == memoMat)) {
                        MaterialDesc md = buildMaterialDesc(*m);
                        memoMat = mat;
                        memoMd  = md;
                        if (patchMatDescs) {
                            if (!builtDescs) builtDescs.emplace();
                            builtDescs->insert_or_assign(mat, md);
                        }
                    }
                    // Compared against the record being replaced; on the
                    // full fallback that is record 0, so assume a change.
                    const MaterialDesc& was = entryMat(i);
                    const MaterialDesc& md = memoMd;
                    if (!patchMatDescs ||
                        tlasInstanceFlags(was) != tlasInstanceFlags(md) ||
                        alphaMaskGroup(was) != alphaMaskGroup(md))
                        instClassChanged = true;
                    // A material that turns opaque is one a cluster draw takes: the scan comes back for its geometry.
                    if (!patchMatDescs || (clusterMaterial(md) && !clusterMaterial(was))) vgeoRescan_ = true;
                    // The emitter walk's inputs, copied verbatim from the
                    // same MaterialWithEmissive fields it reads. A change
                    // re-walks: this is how an entry that BECOMES an
                    // emitter (and so is in no emitter mask) gets found.
                    if (!patchMatDescs || was.emissiveIntensity != md.emissiveIntensity ||
                        was.emissive[0] != md.emissive[0] || was.emissive[1] != md.emissive[1] ||
                        was.emissive[2] != md.emissive[2] || was.emissiveTexIndex != md.emissiveTexIndex ||
                        std::memcmp(was.uvTransformEmissive, md.uvTransformEmissive,
                                    sizeof(md.uvTransformEmissive)) != 0)
                        cachedEmissiveEntryCount_ = static_cast<size_t>(-1);
                    // The record is rewritten (and its range dirtied) once
                    // per pass however many entries share it; the entry's
                    // GeometryDesc when it lands on another record or its
                    // instance color changed.
                    setEntryMat(i, matTableSlot(mat, memoMd, *m));
                    if (patchMatDescs) lastVisibleCullMode_[i] = cullModeOf(entryMat(i));
                    {
                        GeometryDesc& gd = geomDescsCached_[i];
                        float was[3];
                        std::memcpy(was, gd.instanceColor, sizeof(was));
                        setGeomInstanceColor(gd, en);
                        if (std::memcmp(was, gd.instanceColor, sizeof(was)) != 0)
                            markGeomDescsDirty(static_cast<uint32_t>(i));
                    }
                };
                if (patchMatDescs) {
                    // Only the entries of the changed materials: one material
                    // edited every frame (running water's clock) had this read
                    // all 358k entries of a planted scene to find the two that
                    // draw it, 2.7 ms.
                    for (const auto& [first, count] : sb.matDirtyRuns)
                        for (uint32_t j = 0; j < count; ++j) patchEntry(size_t(first) + j);
                } else {
                    for (size_t i = 0; i < entries.size(); ++i) patchEntry(i);
                    markMatDescsWhole();
                }
                if (!patchMatDescs || lastVisibleCullMode_.size() != geomDescsCached_.size()) cacheCullFlags();
            }
        }

// The cutout ray distance and ray-shadow classes, then the TLAS fill: without ray
// query only the GeometryDescs follow the LOD levels; with it the instance rows are
// rewritten (in place where the layout holds) and the refit is staged.
// Needs: the material table patched, sb.instClassChanged, sb.rayCamPos.
void VulkanRenderer::Impl::refitTlasInPlace(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            const auto& rayCamPos = sb.rayCamPos;
            const auto& rayShadowChanged = sb.rayShadowChanged;
            const auto& matricesSame = sb.matricesSame;
            const auto& bonesDirtyAny = sb.bonesDirtyAny;
            const auto& displacedDirtyAny = sb.displacedDirtyAny;
            const auto& grassDirtyAny = sb.grassDirtyAny;
            const auto& tetDirtyAny = sb.tetDirtyAny;
            const auto& geomDirtyAny = sb.geomDirtyAny;
            const auto& morphDirtyAny = sb.morphDirtyAny;
            const auto& interopDirtyAny = sb.interopDirtyAny;
            auto& instClassChanged = sb.instClassChanged;
            // Cutout ray distance: after the material patch (it reads
            // the material table). A flipped bit changes an instance's
            // flags, which is a class change like any other.
            THREEPP_CPUPROF_NAMED(profCutout, "scene.8b_cutoutFar");
            if (classifyCutoutFar(rayCamPos)) instClassChanged = true;
            profCutout.stop();
            if (rayShadowChanged) instClassChanged = true;
            // ...or the rows strayed so far by now that a new tree pays
            // (TlasDrift.hpp), though none of them moves this frame.
            const bool tlasRowsStale = !matricesSame || bonesDirtyAny || displacedDirtyAny || grassDirtyAny || tetDirtyAny || geomDirtyAny || morphDirtyAny || interopDirtyAny || blasRefsChanged_ || instClassChanged || sb.rayMasksChanged || tlasDrift_.due(pendingTlasInstances_.size());
            // No ray query: no TLAS, so no instances to fill.
            if (tlasRowsStale && ctx->rayQuerySupported()) {
                THREEPP_CPUPROF("scene.7_tlasRefitFill");
                // TLAS refit: needed when instance transforms change
                // (matricesSame=false) AND when any skinned BLAS was
                // just rebuilt — the TLAS's per-instance wrapped AABB
                // is recomputed from the current BLAS extents on
                // refit, picking up pose-deformed silhouettes that
                // would otherwise be clipped by the stale TLAS AABB.
                // BLAS handles + buffer addresses are unchanged so
                // geomDescs / matDescs stay valid; we just rewrite the
                // tlasInstancesBuffer in place and call MODE_UPDATE.
                // Persistent scratch (swapped with pendingTlasInstances_
                // below) so both vectors keep their capacity — a fresh
                // ~5 MB allocation per moving frame at 100k instances
                // otherwise.
                // The array persists across fills (pendingTlasInstances_):
                // with the same layout as the last fill, a span whose
                // inputs did not change (spanTlasSig) keeps its rows and
                // only the others are rewritten in place, and only those
                // ranges are uploaded (tlasInstDirty_). A city of static
                // pools no longer pays 64 B a row whenever one car moves.
                // A span whose rows moved (a count change, a span turning
                // GPU-written) and every span after it are rewritten from
                // there (tlasAppendFrom); spans whose count has changed
                // once go last (EntrySpan::tlasVolatile), so a pool that
                // grows and shrinks moves only its fellow movers' rows.
                auto& instances = pendingTlasInstances_;
                // Stage 5: instanced spans whose instances tlas_gen.comp
                // appends after these (the expansion's world matrices).
                const bool tlasGenOn = gpuTlasGen_ && gpuInstanceExpand_ && tlasGen_ && instExpand_ &&
                                       ctx->rayQuerySupported();
                // THREEPP_VK_TLAS_FILL_INPLACE=0: every fill from empty (A/B).
                static const bool tlasFillInPlaceOn = vulkan::env::flag("THREEPP_VK_TLAS_FILL_INPLACE", true);
                if (tlasRowDirty_.size() != (entries.size() + 31u) / 32u) {
                    tlasRowDirty_.assign((entries.size() + 31u) / 32u, 0u);
                    tlasFillValid_ = false;// bits from another layout
                }
                bool tlasInPlace = tlasFillInPlaceOn && tlasFillValid_ &&
                                   tlasFillEntryCount_ == entries.size() && tlasFillGenOn_ == tlasGenOn &&
                                   !gpuDrawGenCheck_ && instances.size() <= entries.size();
                // Nor was any span laid out anew, hidden, shown, given another
                // mask or flags, or a BLAS that moved: a row can then differ
                // only where a bit names it (a moved mesh's bits are all set),
                // so the fill goes to those spans and leaves the others unread.
                // One car moving in a town of 3500 meshes cost 0.7 ms.
                bool tlasMovedOnly = tlasInPlace && !tlasGenOn && tlasFillSpansVersion_ == spansVersion_ &&
                                     !instClassChanged && !blasRefsChanged_;
                auto& tlasOrder = tlasSpanOrder_;
                constexpr size_t kTlasRunGap = 32u;// rewritten rows this close upload as one range
                const auto tlasRowsWritten = [&](size_t first, size_t count) {
                    for (auto& d : tlasInstDirty_) d.mark(static_cast<uint32_t>(first), static_cast<uint32_t>(count));
                    tlasDrift_.placed(first, count);
                };
            tlasFillPass:
                if (!tlasInPlace) {
                    tlasMovedOnly = false;
                    instances.clear();
                    instances.reserve(entries.size());
                }
                if (tlasMovedOnly) {
                    listMovedTlasSpans(tlasOrder);
                } else {
                    // Stable spans first, in entry order, then the volatile ones.
                    tlasOrder.clear();
                    tlasOrder.reserve(entrySpans_.size());
                    for (uint32_t s = 0; s < entrySpans_.size(); ++s)
                        if (!entrySpans_[s].tlasVolatile) tlasOrder.push_back(s);
                    for (uint32_t s = 0; s < entrySpans_.size(); ++s)
                        if (entrySpans_[s].tlasVolatile) tlasOrder.push_back(s);
                }
                const bool tlasFromEmpty = !tlasInPlace;
                size_t tlasAppendFrom = SIZE_MAX;
                size_t tlasCursor = 0;
                tlasGenSpans_.clear();
                tlasGenWork_ = 0;
                if (gpuDrawGenCheck_) tlasGenExpected_.clear();
                // instanceCustomIndex == entry index (matches the entries-
                // indexed geomDescs/matDescs built in the full rebuild);
                // overlay/skipped entries push no instance, exactly as
                // their geomDescs/matDescs slots are left default.
                //
                // Per SPAN: the BLAS resolve and visibility mask are per-MESH
                // — one lookup per span, not one per instance. Per-entry work
                // is the transform write.
                for (const uint32_t tlasSpanIdx : tlasOrder) {
                    auto& sp = entrySpans_[tlasSpanIdx];
                    // Its rows at the last fill; reset, so a span that
                    // leaves below without rows carries none.
                    const uint32_t prevTlasBase  = sp.tlasInstBase;
                    const uint32_t prevTlasCount = sp.tlasInstCount;
                    const uint64_t prevTlasSig   = sp.tlasSig;
                    sp.tlasInstBase  = ~0u;
                    sp.tlasInstCount = 0;
                    sp.tlasSig       = 0;
                    if (tlasMovedOnly) tlasCursor = prevTlasBase;// its rows are where they were
                    const MeshEntry& e0 = entries[sp.first];
                    if (e0.isOverlay) continue;// raster-overlay only
                    VkGeometryInstanceFlagsKHR spanFlags =
                            VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
                    // A cutout caster's far entries are force-opaque
                    // (setCutoutRayDistance; the bits are classifyCutoutFar's).
                    bool spanCutout = false;
                    const MaterialDesc* cmd = nullptr;
                    if (sp.first < geomDescsCached_.size()) {
                        cmd = &entryMat(sp.first);
                        spanFlags = tlasInstanceFlags(*cmd);
                        spanCutout = cutoutRayDistance_ > 0.f && cutoutCaster(*cmd);
                    }
                    // Same visibility-group rule as the full rebuild,
                    // from the span's first entry.
                    const uint8_t spanMask = tlasRayMask(e0, cmd, sp.hidden);
                    const bool isDeformer = e0.isSkinned ||
                                            e0.isDisplaced || e0.isGrass || e0.isTet || e0.isMorphed;
                    BlasRecord* rec = nullptr;
                    VkDeviceAddress blas0 = 0;
                    if (!isDeformer) {
                        const BufferGeometry* geomKey = e0.mesh->geometry().get();
                        auto it = blasCache.find(geomKey);
                        if (it == blasCache.end()) continue;// shouldn't happen on transform-only
                        rec = it->second.get();
                        blas0 = rec->address;
                    }
                    // Stage 5: one span-level descriptor instead of a
                    // per-instance fill.
                    bool sinkTlas = false;
                    if (tlasGenOn && sp.inst && !sp.isFree && !isDeformer && rec && !spanCutout &&
                        blas0 != 0) {
                        vulkan::TlasGen::SpanDesc d{};
                        d.blasAddress = blas0;
                        d.firstEntry  = sp.first;
                        d.count       = sp.count;
                        d.workBase    = tlasGenWork_;
                        d.maskWord    = static_cast<uint32_t>(spanMask) << 24 |
                                        (sp.rayCastBits & vulkan::impl::kRayStandIn ? 1u : 0u);
                        d.flagsWord   = static_cast<uint32_t>(spanFlags) << 24;
                        d.rayShadowDist = sp.rayShadowDist;
                        d.rayShadowFrom = sp.rayShadowFrom;
                        std::copy(e0.boundsCenter, e0.boundsCenter + 3, d.center);
                        d.radius = e0.boundsRadius;
                        tlasGenSpans_.push_back(d);
                        tlasGenWork_ += sp.count;
                        if (!gpuDrawGenCheck_) continue;
                        sinkTlas = true;// check mode: the loop builds the reference
                    }
                    // Deformers are rewritten every fill (their BLAS moves under them).
                    const uint64_t tlasSig = isDeformer ? 0ull
                            : spanTlasSig(sp, spanMask, spanFlags, spanCutout, rec, blas0);
                    if (tlasMovedOnly && (prevTlasBase == ~0u || (!isDeformer && prevTlasCount != sp.count))) {
                        // It had none, or another number of them: every span's turn again.
                        tlasInPlace = false;
                        goto tlasFillPass;
                    }
                    if (tlasInPlace && !sinkTlas &&
                        (prevTlasBase != tlasCursor || (!isDeformer && prevTlasCount != sp.count))) {
                        // This span's rows moved: it and the rest are written anew from here.
                        if (prevTlasBase != ~0u && prevTlasCount != sp.count) sp.tlasVolatile = true;
                        instances.resize(tlasCursor);
                        tlasInPlace = false;
                        tlasAppendFrom = tlasCursor;
                    }
                    // Same span facts as last fill: only the rows a bit names.
                    const bool tlasRowsOnly = tlasInPlace && !sinkTlas && tlasSig != 0ull &&
                                              tlasSig == prevTlasSig && prevTlasCount == sp.count;
                    const size_t tlasSpanBase = tlasInPlace ? tlasCursor : instances.size();
                    // What its rows' places change in the strain on the tree.
                    const float tlasReach2 = vulkan::TlasDrift::reach2(e0.boundsCenter, e0.boundsRadius);
                    int64_t tlasDriftChange = 0;
                    size_t tlasWrite = tlasSpanBase;
                    size_t tlasRunFirst = 0, tlasRunEnd = 0;// rows rewritten, coalesced for the upload
                    // No bit in the span's words: none of its rows changed.
                    // A plain span with rows enough to share (all of them on
                    // a rewrite, else the ones a bit names): written in chunks
                    // (CpuPar.hpp), each row from its entry alone, the runs of
                    // rewritten rows joined after in order. The serial loop
                    // below is the reference; this writes the same bytes to
                    // the same rows and marks the same ranges.
                    const bool tlasPlain = !sinkTlas && !isDeformer && rec;
                    const unsigned tlasChunks =
                            tlasPlain ? vulkan::par::chunksFor(tlasRowsOnly ? movedRowsOf(sp) : sp.count) : 1u;
                    if (tlasRowsOnly && !tlasRowsChangedIn(sp.first, sp.count)) tlasWrite += sp.count;
                    else if (tlasChunks > 1u &&
                             (!tlasInPlace || tlasSpanBase + sp.count <= size_t(prevTlasBase) + prevTlasCount)) {
                        if (!tlasInPlace) instances.resize(tlasSpanBase + sp.count);
                        if (tlasChunkRuns_.size() < tlasChunks) tlasChunkRuns_.resize(tlasChunks);
                        tlasChunkDrift_.assign(tlasChunks, 0);
                        vulkan::par::run(tlasChunks, [&](unsigned c) {
                            auto& runs = tlasChunkRuns_[c];
                            runs.clear();
                            int64_t drift = 0;
                            const auto j0 = static_cast<uint32_t>(uint64_t(sp.count) * c / tlasChunks);
                            const auto j1 = static_cast<uint32_t>(uint64_t(sp.count) * (c + 1u) / tlasChunks);
                            for (uint32_t j = j0; j < j1; ++j) {
                                const size_t i = size_t(sp.first) + j;
                                if (tlasRowsOnly) {
                                    if ((i & 31u) == 0u && j + 32u <= j1 && tlasWordBits(i >> 5) == 0u) {
                                        j += 31u;
                                        continue;
                                    }
                                    if (!tlasRowChanged(i)) continue;
                                }
                                const MeshEntry& en     = entries[i];
                                VkAccelerationStructureInstanceKHR& inst = instances[tlasSpanBase + j];
                                inst                                     = {};
                                copyTlasTransform(inst.transform, en.worldMatrix);
                                inst.instanceCustomIndex = static_cast<uint32_t>(i);
                                inst.mask = entryRayMask(spanMask, en, sp.fadeAny ? entryLodFade_[i] : 0u);
                                inst.instanceShaderBindingTableRecordOffset = 0;
                                inst.flags = (spanCutout && en.rayFarOpaque)
                                                     ? (spanFlags | VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR)
                                                     : spanFlags;
                                inst.accelerationStructureReference = blas0;
                                const size_t at = tlasSpanBase + j;
                                drift += tlasDrift_.place(at, en.worldMatrix.data(), tlasReach2);
                                if (runs.empty() || at > runs.back().second + kTlasRunGap) runs.emplace_back(at, at + 1u);
                                else runs.back().second = at + 1u;
                            }
                            tlasChunkDrift_[c] = drift;
                        });
                        for (const int64_t d : tlasChunkDrift_) tlasDriftChange += d;
                        if (tlasInPlace)
                            for (unsigned c = 0; c < tlasChunks; ++c)
                                for (const auto& [first, end] : tlasChunkRuns_[c]) {
                                    if (tlasRunEnd > tlasRunFirst && first > tlasRunEnd + kTlasRunGap) {
                                        tlasRowsWritten(tlasRunFirst, tlasRunEnd - tlasRunFirst);
                                        tlasRunEnd = tlasRunFirst;
                                    }
                                    if (tlasRunEnd == tlasRunFirst) tlasRunFirst = first;
                                    tlasRunEnd = end;
                                }
                        tlasWrite = tlasSpanBase + sp.count;
                    }
                    else for (uint32_t j = 0; j < sp.count; ++j) {
                        const size_t i = size_t(sp.first) + j;
                        if (tlasRowsOnly && (i & 31u) == 0u && j + 32u <= sp.count) {
                            // A whole word of rows none of whose bits is set:
                            // all 32 kept, as the row test below would.
                            if (tlasWordBits(i >> 5) == 0u) {
                                tlasWrite += 32u;
                                j += 31u;
                                continue;
                            }
                        }
                        if (tlasRowsOnly && !tlasRowChanged(i)) {
                            ++tlasWrite;
                            continue;
                        }
                        const MeshEntry& en = entries[i];
                        VkDeviceAddress blasAddr = 0;
                        if (en.isSkinned) {
                            auto* sm = static_cast<SkinnedMesh*>(en.mesh);
                            auto smIt = skinnedMeshStates.find(sm);
                            if (smIt == skinnedMeshStates.end()) continue;
                            blasAddr = smIt->second->blas->address;
                        } else if (en.isDisplaced) {
                            auto* dm = static_cast<DisplacedMesh*>(en.mesh);
                            auto dmIt = displacedStates.find(dm);
                            if (dmIt == displacedStates.end()) continue;
                            blasAddr = dmIt->second->blas->address;
                        } else if (en.isGrass) {
                            auto* gm = static_cast<GrassMesh*>(en.mesh);
                            auto gIt = grassStates.find(gm);
                            if (gIt == grassStates.end()) continue;
                            blasAddr = gIt->second->blas->address;
                        } else if (en.isTet) {
                            auto tIt = tetMeshStates.find(en.mesh);
                            if (tIt == tetMeshStates.end()) continue;
                            blasAddr = tIt->second->blas->address;
                        } else if (en.isMorphed) {
                            auto mIt = morphedMeshStates.find(en.mesh);
                            if (mIt == morphedMeshStates.end()) continue;
                            blasAddr = mIt->second->blas->address;
                        } else {
                            blasAddr = blas0;
                        }
                        VkAccelerationStructureInstanceKHR inst{};
                        copyTlasTransform(inst.transform, en.worldMatrix);
                        inst.instanceCustomIndex = static_cast<uint32_t>(i);
                        inst.mask = entryRayMask(spanMask, en, sp.fadeAny ? entryLodFade_[i] : 0u);
                        inst.instanceShaderBindingTableRecordOffset = 0;
                        inst.flags = (spanCutout && en.rayFarOpaque)
                                             ? (spanFlags | VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR)
                                             : spanFlags;
                        inst.accelerationStructureReference = blasAddr;
                        if (sinkTlas) {
                            tlasGenExpected_.push_back(inst);
                            continue;
                        }
                        if (tlasInPlace) {
                            if (tlasWrite >= size_t(prevTlasBase) + prevTlasCount) {
                                tlasDrift_.add(tlasDriftChange);// the rows placed so far keep what they were given
                                tlasInPlace = false;
                                goto tlasFillPass;
                            }
                            // Runs a few rows apart upload as one range.
                            if (tlasRunEnd > tlasRunFirst && tlasWrite > tlasRunEnd + kTlasRunGap) {
                                tlasRowsWritten(tlasRunFirst, tlasRunEnd - tlasRunFirst);
                                tlasRunEnd = tlasRunFirst;
                            }
                            if (tlasRunEnd == tlasRunFirst) tlasRunFirst = tlasWrite;
                            instances[tlasWrite] = inst;
                            tlasRunEnd = tlasWrite + 1u;
                        } else {
                            instances.push_back(inst);
                        }
                        tlasDriftChange += tlasDrift_.place(tlasWrite, en.worldMatrix.data(), tlasReach2);
                        ++tlasWrite;
                    }
                    if (sinkTlas) continue;
                    tlasDrift_.add(tlasDriftChange);
                    if (tlasInPlace) {
                        if (tlasWrite != size_t(prevTlasBase) + prevTlasCount) {
                            tlasInPlace = false;
                            goto tlasFillPass;
                        }
                        if (tlasRunEnd > tlasRunFirst) tlasRowsWritten(tlasRunFirst, tlasRunEnd - tlasRunFirst);
                    }
                    sp.tlasInstBase  = static_cast<uint32_t>(tlasSpanBase);
                    sp.tlasInstCount = static_cast<uint32_t>(tlasWrite - tlasSpanBase);
                    sp.tlasSig       = tlasSig;
                    tlasCursor       = tlasWrite;
                }
                // Rows left past the last span's (the layout shrank): dropped.
                if (tlasInPlace && !tlasMovedOnly && tlasCursor != instances.size()) instances.resize(tlasCursor);
                static const bool tlasRowCheck = vulkan::env::flag("THREEPP_VULKAN_WALK_CHECK");
                if (tlasMovedOnly && tlasRowCheck) checkTlasRows();
                if (tlasFromEmpty) {
                    for (auto& d : tlasInstDirty_) d.markWhole();
                    tlasDrift_.placed(0u, instances.size());
                } else if (tlasAppendFrom != SIZE_MAX && instances.size() > tlasAppendFrom) {
                    tlasRowsWritten(tlasAppendFrom, instances.size() - tlasAppendFrom);
                }
                std::fill(tlasRowDirty_.begin(), tlasRowDirty_.end(), 0u);// consumed
                tlasFillValid_       = true;
                tlasFillEntryCount_  = entries.size();
                tlasFillSpansVersion_ = spansVersion_;
                tlasFillGenOn_       = tlasGenOn;
                ++drawStats_.tlasFills;
                drawStats_.tlasRows += instances.size();
                if (tlasFromEmpty) {
                    ++drawStats_.tlasFullFills;
                    drawStats_.tlasRewritten += instances.size();
                } else {
                    for (const auto& r : tlasInstDirty_[currentFrame].ranges) drawStats_.tlasRewritten += r.second - r.first;
                }
                // Stage the refit; the frame graph's "tlas" pass records it into
                // the frame cb after the deformable BLAS rebuilds (no drain).
                // The GPU spans go after the CPU's instances; a new split
                // is a full build.
                pendingTlasGpuInstances_ = tlasGenWork_;
                tlasGenActive_ = tlasGenWork_ > 0u;
                uint64_t partition = 0;
                if (tlasGenActive_) {
                    partition = 1469598103934665603ull ^ instances.size();
                    for (auto& d : tlasGenSpans_) {
                        d.instBase = static_cast<uint32_t>(instances.size()) + d.workBase;
                        partition = (partition ^ ((uint64_t(d.firstEntry) << 32) | d.count)) * 1099511628211ull;
                    }
                    if (gpuDrawGenCheck_) {
                        tlasGenExpectedFrame_ = currentFrame;
                        tlasGenExpectedBase_  = static_cast<uint32_t>(instances.size());
                    }
                }
                const bool splitChanged = partition != tlasGenPartition_;
                tlasGenPartition_ = partition;
                // A class flip rebuilds rather than updates: whether an
                // update may change instance flags is not worth betting a
                // traversal on, and it only happens on the flip frame.
                // A deformer refit (bones, displaced, grass, tet, morph) keeps
                // every BLAS handle, so the TLAS is UPDATED; a geometry change
                // or a moved BLAS re-references BLASes and rebuilds.
                pendingTlasFullBuild_ = geomDirtyAny || blasRefsChanged_ || instClassChanged || splitChanged;
                // An update keeps the tree's shape: instances far from where it
                // was built want another (TlasDrift.hpp).
                if (!pendingTlasFullBuild_ && tlasDrift_.due(instances.size())) {
                    pendingTlasFullBuild_ = true;
                    ++tlasStats_.driftRebuilds;
                }
                pendingTlasRefit_ = true;
            }
            tlasDrift_.frame();
        }

// The structural rebuild: drains the device and prunes dead resources, admits every
// entry (BLAS records, descs, instances), builds the TLAS, uploads the desc tables,
// remaps the per-entry history by identity and grows the entry-indexed buffers.
// Needs: every phase above; updateSceneInPlace did not finish the build.
void VulkanRenderer::Impl::rebuildScene(SceneBuildFrame& sb, Camera& camera) {
            interopScanDue_ = true;// records are made anew below
            pruneDeadSceneResources();
            // admitRebuildEntries opens a batch that buildRebuildTlas flushes.
            const OneShotBatchScope batch(*this);
            admitRebuildEntries(sb, camera);
            buildRebuildTlas(sb);
            uploadRebuildDescs(sb);
            remapEntryHistory(sb);
            resizeEntryBuffers(sb);
        }

// R0: the device drain and the teardown of the old TLAS and desc buffers, then the
// prune of every cache entry whose object is gone.
void VulkanRenderer::Impl::pruneDeadSceneResources() {
            // The rebuild's phases, siblings under THREEPP_CPU_PHASE_PROFILE
            // (the per-event cost VulkanEntryChurn_test reports, broken down).
            THREEPP_CPUPROF_NAMED(rbDrain, "scene.R0_drainPrune");
            // Structural change — invalidate the emissive-tri cache so next
            // frame's buildAndUploadEmissiveTris does a full walk regardless
            // of whether entries.size() happens to match.
            cachedEmissiveEntryCount_ = static_cast<size_t>(-1);

            // Tear down anything in-flight references the old AS / scene-desc
            // buffers via a descriptor set. vkDeviceWaitIdle is the simplest
            // safe choice here; rebuilds are rare so the stall is acceptable.
            //
            // NOTE (retire-queue migration): this drain was deliberately LEFT as
            // a full device wait. Unlike the per-resource swaps that moved to the
            // frame-serial retire queue (material/env textures, particle + sprite
            // caches), the structural teardown below frees EIGHT heterogeneous
            // resource classes as one unit — raw VkImageView + vmaDestroyImage
            // pairs (scratchA), Win32 external buffers, descriptor-set
            // pool frees, and the bindless texture-SLOT reclamation
            // (freeTextureSlots / retiredTextureSlots_) which may REUSE a freed
            // slot within this same rebuild. The retire queue models only
            // Buffer/Image2D/AS, and the drain can't be partially lifted, so a
            // drain-free rebuild needs deeper restructuring. Kept as waitIdle.
            if (sceneBuilt_) {
                vkDeviceWaitIdle(ctx->device());
                // Device idle ⇒ reclaim anything the frame-serial queue is
                // holding (e.g. material textures retired earlier this frame)
                // rather than carry it across the rebuild. Safe: fully drained.
                flushRetireQueue();
                reapAsyncOneShots(/*deviceIdle=*/true);
                if (tlas) {
                    ctx->rt().destroyAccelerationStructure(ctx->device(), tlas, nullptr);
                    tlas = VK_NULL_HANDLE;
                }
                destroyBuffer(ctx->allocator(), tlasBuffer);
                for (auto& b : tlasInstancesBuffers) { destroyBuffer(ctx->allocator(), b); b = {}; }
                for (auto& b : geometryDescsBuffers) {
                    destroyBuffer(ctx->allocator(), b);
                    b = {};
                }
                for (auto& b : materialDescsBuffers) {
                    destroyBuffer(ctx->allocator(), b);
                    b = {};
                }
                tlasBuffer = {};

                // Prune stale cache entries whose underlying objects have been
                // destroyed (typical on model swap). Keeping them risks an
                // address-collision: a fresh BufferGeometry / Texture allocated
                // at the same C++ address would silently match the old cache
                // entry and reuse the wrong GPU resource.
                for (auto it = blasCache.begin(); it != blasCache.end(); ) {
                    if (it->second->liveCheck.expired()) {
                        auto& rec = it->second;
                        // The dynamic-geometry queues name records by pointer
                        // until their frame is recorded (as pruneFreedAssets).
                        pendingDynamicGeomRefits_.erase(
                                std::remove_if(pendingDynamicGeomRefits_.begin(), pendingDynamicGeomRefits_.end(),
                                               [r = rec.get()](const GeomRefreshOp& op) { return op.rec == r; }),
                                pendingDynamicGeomRefits_.end());
                        pendingDynamicPrevResyncs_.erase(
                                std::remove(pendingDynamicPrevResyncs_.begin(), pendingDynamicPrevResyncs_.end(), rec.get()),
                                pendingDynamicPrevResyncs_.end());
                        // destroyBlasRecord, not a hand-rolled subset — this copy
                        // had already drifted (it missed dynStaging) and would
                        // have leaked the interop exports too.
                        destroyBlasRecord(*rec);
                        // Drop the force-unpacked mark with the geometry it names.
                        // Same address-collision hazard this whole prune exists
                        // for: the allocator can hand a fresh BufferGeometry the
                        // dead one's address, and a stale mark would then quietly
                        // un-pack an unrelated mesh.
                        forceUnpackedGeoms_.erase(it->first);
                        worldStaticGeoms_.erase(it->first);// same hazard, same fix
                        gpuSurfaceGeoms_.erase(it->first);
                        it = blasCache.erase(it);
                    } else {
                        ++it;
                    }
                }
                // Displacement specs of dead geometries go too (the spec holds
                // its map alive); a live geometry's is looked up through the
                // same weak test (displacementSignatureOf, buildBlasFor).
                for (auto it = geomDisplacement_.begin(); it != geomDisplacement_.end();) {
                    if (it->second.geom.expired()) it = geomDisplacement_.erase(it);
                    else ++it;
                }
                // The per-mesh deform states go with their geometry OR their
                // mesh (MeshOwner): a freed clone's state, keyed by an address
                // the allocator may hand the next mesh, while the template
                // keeps the shared geometry alive. So does one that no longer
                // fits the mesh this build draws (deformStateMatches): the
                // entry loop after this prune builds it again. A key is read
                // only for a mesh drawn now: another may name a freed mesh.
                std::unordered_set<const Mesh*> drawnDeformers;
                for (const MeshEntry& e : lastVisibleEntries_)
                    if (e.mesh && (e.isSkinned || e.isTet || e.isDisplaced || e.isMorphed)) drawnDeformers.insert(e.mesh);
                const auto stale = [&](const Mesh* m, const auto& st) {
                    return drawnDeformers.count(m) != 0u && !deformStateMatches(st, *m);
                };
                // Or whose vertices were edited since it was made from them: a
                // skinned or morphed mesh's (refreshDirtyGeometry).
                const auto outdated = [&](const Mesh* m, const auto& st) {
                    return stale(m, st) ||
                           (drawnDeformers.count(m) != 0u && st.blas->geomVersion != geomVersionOf(*m->geometry()));
                };
                for (auto it = skinnedMeshStates.begin(); it != skinnedMeshStates.end(); ) {
                    if (it->second->liveCheck.expired() || it->second->owner.gone() || outdated(it->first, *it->second)) {
                        // This frame's deform queues may name it (a rebuild
                        // after the deformer scan queued its refresh).
                        pendingSkinnedRebuilds_.erase(std::remove(pendingSkinnedRebuilds_.begin(), pendingSkinnedRebuilds_.end(),
                                                                  it->second.get()),
                                                      pendingSkinnedRebuilds_.end());
                        pendingDynamicPrevResyncs_.erase(std::remove(pendingDynamicPrevResyncs_.begin(),
                                                                     pendingDynamicPrevResyncs_.end(), it->second->blas.get()),
                                                         pendingDynamicPrevResyncs_.end());
                        destroyBuffer(ctx->allocator(), it->second->baseVertex);
                        destroyBuffer(ctx->allocator(), it->second->baseNormal);
                        destroyBuffer(ctx->allocator(), it->second->skinIndex);
                        destroyBuffer(ctx->allocator(), it->second->skinWeight);
                        destroyBuffer(ctx->allocator(), it->second->morphDelta);
                        for (auto& slot : it->second->boneMatrices) {
                            destroyBuffer(ctx->allocator(), slot);
                        }
                        for (auto& slot : it->second->morphActive) {
                            destroyBuffer(ctx->allocator(), slot);
                        }
                        destroyBuffer(ctx->allocator(), it->second->blasScratch);
                        // destroyBlasRecord, not a hand-rolled subset — the
                        // manual copy here missed rec->color + rec->blasScratch.
                        if (it->second->blas) destroyBlasRecord(*it->second->blas);
                        // Return every ring slot's descriptor set to the pool,
                        // else they leak across remove/re-add cycles and the
                        // next allocateMeshDescriptorSet eventually hits
                        // VK_ERROR_OUT_OF_POOL_MEMORY.
                        for (auto& ds : it->second->skinDescSet) {
                            if (ds == VK_NULL_HANDLE) continue;
                            skinning_->freeMeshDescriptorSet(ds);
                            ds = VK_NULL_HANDLE;
                        }
                        it = skinnedMeshStates.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = tetMeshStates.begin(); it != tetMeshStates.end(); ) {
                    if (it->second->liveCheck.expired() || it->second->owner.gone() || stale(it->first, *it->second)) {
                        pendingTetRebuilds_.erase(std::remove(pendingTetRebuilds_.begin(), pendingTetRebuilds_.end(),
                                                              it->second.get()),
                                                  pendingTetRebuilds_.end());
                        destroyBuffer(ctx->allocator(), it->second->tetIndex);
                        destroyBuffer(ctx->allocator(), it->second->tetWeight);
                        destroyBuffer(ctx->allocator(), it->second->baseNormal);
                        destroyBuffer(ctx->allocator(), it->second->restInv0);
                        destroyBuffer(ctx->allocator(), it->second->restInv1);
                        destroyBuffer(ctx->allocator(), it->second->restInv2);
                        for (auto& slot : it->second->tetPos) destroyBuffer(ctx->allocator(), slot);
                        vulkan::destroyExternalBuffer(ctx->device(), it->second->tetPosExt);
                        for (auto& slot : it->second->surface) destroyBuffer(ctx->allocator(), slot);
                        if (it->second->river) rivers_->destroy(*it->second->river);
                        if (it->second->hair) hairs_->destroy(*it->second->hair);
                        destroyBuffer(ctx->allocator(), it->second->blasScratch);
                        // destroyBlasRecord, not a hand-rolled subset — the
                        // manual copy here missed rec->color + rec->blasScratch.
                        if (it->second->blas) destroyBlasRecord(*it->second->blas);
                        for (auto& ds : it->second->tetDescSet) {
                            if (ds == VK_NULL_HANDLE) continue;
                            tetSkinning_->freeMeshDescriptorSet(ds);
                            ds = VK_NULL_HANDLE;
                        }
                        it = tetMeshStates.erase(it);
                    } else {
                        ++it;
                    }
                }
                // A soft body's motion goes with it, or with its last surface if that is not drawn now: one that has
                // outgrown its geometry is given another below.
                for (auto it = softBodies_.begin(); it != softBodies_.end();) {
                    if (it->second->owner.gone() || (tetMeshStates.count(it->first) == 0u && drawnDeformers.count(it->first) == 0u)) {
                        softMeshes_->destroy(it->second->state);
                        it = softBodies_.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = displacedStates.begin(); it != displacedStates.end(); ) {
                    if (it->second->liveCheck.expired() || it->second->owner.gone() || stale(it->first, *it->second)) {
                        auto& st = it->second;
                        pendingDisplacedDeforms_.erase(
                                std::remove_if(pendingDisplacedDeforms_.begin(), pendingDisplacedDeforms_.end(),
                                               [p = st.get()](const auto& d) { return std::get<1>(d) == p; }),
                                pendingDisplacedDeforms_.end());
                        // The shade's ocean inputs may name this state's images.
                        // Those die with the state, so the inputs must fall back
                        // to the stand-ins before the all-slots descriptor
                        // rewrite later in this build — otherwise it writes
                        // destroyed VkImageViews into live sets (VUID 02996),
                        // and the ICD dereferencing the dead handle is the
                        // load-dependent access violation.
                        releaseOceanInputs(*st);
                        if (st->climateImage.view != VK_NULL_HANDLE)
                            destroyImage2D(ctx->allocator(), ctx->device(), st->climateImage);
                        oceanWaveReflections = false;// the next ocean's sync sets it again
                        if (st->wake) wakeField_->destroyState(*st->wake);
                        if (st->blas) destroyBlasRecord(*st->blas);
                        if (st->scratchA.view  != VK_NULL_HANDLE) vkDestroyImageView(ctx->device(), st->scratchA.view, nullptr);
                        if (st->scratchA.image != VK_NULL_HANDLE) vmaDestroyImage(ctx->allocator(), st->scratchA.image, st->scratchA.alloc);
                        // Host-side state buffers — same set the renderer
                        // teardown destroys; missing them here leaked the
                        // readback trio + vessel SSBOs on every scene
                        // switch that removed an ocean (VUID 05137).
                        for (auto& ring : st->heightReadback)
                            for (auto& b : ring) destroyBuffer(ctx->allocator(), b);
                        for (auto& b : st->shoreReadback) destroyBuffer(ctx->allocator(), b);
                        for (auto& ring : st->externalStaging) for (auto& b : ring) destroyBuffer(ctx->allocator(), b);
                        for (auto& b : st->vesselBuffer) destroyBuffer(ctx->allocator(), b);
                        for (auto& b : st->holeMapBuffer) destroyBuffer(ctx->allocator(), b);
                        for (auto& b : st->lodTable) destroyBuffer(ctx->allocator(), b);
                        // PhillipsSpectrum / DynamicSpectrum / IFFT destructors
                        // run on unique_ptr reset.
                        it = displacedStates.erase(it);
                    } else {
                        ++it;
                    }
                }
                // destroyBlasRecord, not a list of its buffers: the list here
                // missed the refit scratch, the colour and the RT index, so every
                // field or morphed mesh the rebuild dropped leaked them.
                for (auto it = grassStates.begin(); it != grassStates.end(); ) {
                    if (it->second->liveCheck.expired() || it->second->owner.gone()) {
                        auto& st = it->second;
                        if (st->blas) destroyBlasRecord(*st->blas);
                        destroyBuffer(ctx->allocator(), st->restPos);
                        destroyBuffer(ctx->allocator(), st->heightFrac);
                        it = grassStates.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = morphedMeshStates.begin(); it != morphedMeshStates.end(); ) {
                    if (it->second->liveCheck.expired() || it->second->owner.gone() || outdated(it->first, *it->second)) {
                        if (auto& rec = it->second->blas) destroyBlasRecord(*rec);
                        it = morphedMeshStates.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = textureCache.begin(); it != textureCache.end(); ) {
                    if (it->second.ref.expired()) {
                        const uint32_t slot = it->second.slot;
                        if (slot < materialTextures.size()) {
                            destroyImage2D(ctx->allocator(), ctx->device(), materialTextures[slot]);
                            materialTextures[slot] = {};
                            freeTextureSlots.push_back(slot);
                        }
                        it = textureCache.erase(it);
                    } else {
                        ++it;
                    }
                }
                // Slots retired by ensureMaterialTexture's stale-hit guard: the
                // cache entry is already gone (so the loop above can't see
                // them); destroy the orphaned images here — same drained
                // context — and return the slots to the free list.
                for (const uint32_t slot : retiredTextureSlots_) {
                    if (slot < materialTextures.size() && materialTextures[slot].view) {
                        destroyImage2D(ctx->allocator(), ctx->device(), materialTextures[slot]);
                        materialTextures[slot] = {};
                        freeTextureSlots.push_back(slot);
                    }
                }
                retiredTextureSlots_.clear();
            }

            rbDrain.stop();
        }

// R1: sizes the slot pool, then admits every entry: its BLAS record (deformer states
// included), its TLAS instance, GeometryDesc and material record.
// Needs: sb.rayCamPos. Leaves: sb.instances, sb.geomDescs.
void VulkanRenderer::Impl::admitRebuildEntries(SceneBuildFrame& sb, Camera& camera) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            const auto& rayCamPos = sb.rayCamPos;
            auto& instances = sb.instances;
            auto& geomDescs = sb.geomDescs;
            THREEPP_CPUPROF_NAMED(rbLoop, "scene.R1_entryLoop");
            // The slot pool the edits until the next structural rebuild write
            // into (VulkanCoreSlots.cpp): every entry-indexed GPU buffer this
            // build makes is sized for it. 1.5x and not 2x: three ring slots
            // of every entry-indexed array. The material table is sized by
            // materials instead (below).
            slotCapacity_ = std::max<uint32_t>({1024u, static_cast<uint32_t>(entries.size() + entries.size() / 2u),
                                                reservedSlots_});
            instances.reserve(entries.size());
            // geomDescs are ENTRIES-indexed: one slot per entry, with
            // overlay/skipped entries left default (material record 0, the
            // all-zero desc, as their per-entry MaterialDesc used to be). This makes
            // gl_InstanceCustomIndexEXT == the entry index, so the raster gbuffer
            // id, RT gbuffer id, motionMat and meshMovedBits all live in ONE index
            // space. (Previously these were filtered/contiguous, so any overlay or
            // skipped entry shifted the filtered index away from the entry index —
            // corrupting gbuffer.frag's material/normal-map lookup and the
            // deferred shade's motionMat[] / isMeshMoved() reads for every
            // mesh after the skip.)
            // Dummy slots are never referenced: skipped entries get no TLAS
            // instance and are not drawn in the gbuffer (both skip on isOverlay).
            geomDescs.resize(entries.size());
            // The material table afresh, in entry order: a rebuild compacts it.
            matTableReset();
            matTableBuilding_ = true;
            // Same index space, same lifetime — see entryStableIds_. Filled in
            // the geomDescs loop below so a skipped/overlay entry keeps the 0
            // its dummy slot already means.
            entryStableIds_.assign(entries.size(), 0u);
            stableIdsPending_ = true;
            // LOD fade words for the new entry order, before the instance loop
            // below derives the ray masks from them.
            refreshLodFades(true);

            // Per-Material MaterialDesc memo. materialFromMesh + the nine
            // texture-of lookups are a ~24-dynamic_cast/entry walk that is a
            // PURE function of the mesh's Material* (nothing mesh- or instance-
            // specific), yet this loop runs once per TLAS instance. Instanced
            // vegetation multiplies one material across hundreds of entries, so
            // a structural rebuild used to re-derive ~4400 identical descs. Cache
            // the fully-resolved desc (asset idx + bindless texture indices + UV
            // transforms — all Material*-invariant within a rebuild) and reuse
            // it for every later instance of the same material. The first miss
            // still runs ensureMaterialTexture so the bindless slot is allocated;
            // later hits reuse the slot index it returned.
            std::unordered_map<const Material*, MaterialDesc> matDescMemo;
            // The new textures' CPU half on worker threads, all of them from
            // here on: the loop below takes each when it comes to its material.
            if (!syncAdmission()) {
                std::unordered_set<const Material*> asked;
                for (const MeshEntry& en : entries) {
                    if (!en.mesh || en.isOverlay || en.isParticle || en.isParticleField) continue;
                    if (asked.insert(en.mesh->material().get()).second) queueTextures(*en.mesh);
                }
            }

            // Admit every new static geometry (BLAS build) + albedo texture
            // upload through ONE batched submit instead of a queue drain apiece
            // — a burst of tile splits otherwise serialises a dozen
            // vkQueueWaitIdles into this frame. Batching is (re-)armed at the top
            // of every iteration and flushed just before each deformer branch
            // (whose FFT/skin/wind refit submits its own readback-bearing command
            // buffers that must run immediately) and once more before buildTlas.
            // The geometries some traced entry draws this build. A geometry
            // drawn only by overlay meshes (a wireframe, an overlay-layer
            // panel, a UI blend) gets a record without an acceleration
            // structure below: no ray meets an overlay, it is never a TLAS
            // instance, so its structure was build time at admission, a refit
            // per edit and device memory for nothing — spot_slam's wireframe
            // marching-cubes surface, 600k vertices rebuilt every 3 s, until
            // 2026-10-18. One insert per mesh, not per instance: an
            // InstancedMesh's entries are contiguous.
            std::unordered_set<const BufferGeometry*> tracedGeoms;
            for (size_t i = 0; i < entries.size(); ++i) {
                const MeshEntry& e0 = entries[i];
                if (e0.isOverlay || !e0.mesh) continue;
                if (i > 0 && entries[i - 1].mesh == e0.mesh) continue;
                tracedGeoms.insert(e0.mesh->geometry().get());
            }

            // Every mesh's displacement as it is now, noted before any record
            // is compared with it: a frame can get here with the walk having
            // recorded only some meshes anew, and the compare stops at its
            // first structural difference. From nothing: a mesh that displaced
            // its geometry may be gone, and others still draw it.
            geomDisplacement_.clear();
            for (size_t i = 0; i < entries.size(); ++i) {
                MeshEntry& e0 = entries[i];
                if (i > 0 && entries[i - 1].mesh == e0.mesh) {
                    e0.isDisplacementMapped = entries[i - 1].isDisplacementMapped;
                    continue;
                }
                const auto mat = e0.mesh ? e0.mesh->material() : nullptr;
                e0.isDisplacementMapped =
                        mat && (materialKind(*mat) & kMatDisplacement) && noteDisplacement(*e0.mesh) != nullptr;
            }

            const auto isQueued = [](const auto& queue, const auto* st) {
                return std::find(queue.begin(), queue.end(), st) != queue.end();
            };
            const auto isQueuedPair = [](const auto& queue, const auto* st) {// (mesh, state, ...)
                return std::any_of(queue.begin(), queue.end(), [&](const auto& q) { return std::get<1>(q) == st; });
            };
            // A pose refreshed here moved its pixels, as on the other paths.
            const auto markMoved = [this](size_t i) {
                const size_t w = i >> 5;
                if (w >= meshMovedBits_.size()) meshMovedBits_.resize(w + 1, 0u);
                meshMovedBits_[w] |= (1u << (i & 31u));
            };
            for (size_t i = 0; i < entries.size(); ++i) {
                beginOneShotBatch();// (re)arm; idempotent if a batch is already open
                const MeshEntry& en = entries[i];
                Mesh* m = en.mesh;
                // Particle billboard meshes own their vertex buffers in the
                // dedicated billboard pass — they need no BLAS and never enter
                // the TLAS. Skip before the geometry-keyed build so we don't
                // allocate (or per-frame refit) an AS for them.
                if (en.isParticle) continue;
                // A free slot (VulkanCoreSlots.cpp): no record, no instance,
                // the default descs.
                if (slotTombstone_ && m == slotTombstone_.get()) continue;
                const BufferGeometry* geomKey = m->geometry().get();

                // The ParticleField MeshRepr proxy is nobody's Mesh geometry —
                // the field carries the zero-area placeholder as its own — so
                // nothing else in this walk would ever upload it, and the
                // particle raster pass pulls its vertices bindlessly. Cached
                // and evicted exactly like any other static geometry; the
                // field's OWN entry keeps the placeholder, which is what keeps
                // its BLAS and TLAS instance harmless (phase 1 particles do not
                // cast traced shadows — that is the §4 AABB BLAS).
                if (en.isParticleField) {
                    ensureCachedBlas(static_cast<ParticleField*>(m)->meshRepr().geometry);
                }

                // Deformer BLAS priming (skinned skin compute, ocean FFT
                // displace, grass wind refit) submits its own command buffers
                // with barriers/readbacks that must execute now — never fold
                // them into the tile-admit batch. Flush what's queued; the next
                // iteration re-arms for the following static entries.
                if (en.isSkinned || en.isDisplaced || en.isGrass || en.isTet || en.isMorphed) {
                    flushOneShotBatch();
                }

                // Skinned meshes get a per-instance deformed BLAS rather than
                // sharing the geometry-keyed cache. Two SkinnedMeshes loaded
                // from the same glTF can share BufferGeometry but never share
                // a pose, so they must not share a BLAS. DisplacedMesh follows
                // the same per-instance BLAS rule (each ocean mesh has its
                // own FFT cascade and its own continuously-rewritten vertex
                // buffer).
                BlasRecord* recPtr = nullptr;
                auto* sm = en.isSkinned ? static_cast<SkinnedMesh*>(m) : nullptr;
                if (sm) {
                    auto* st = ensureSkinnedBlas(*sm);
                    if (!st) continue;
                    recPtr = st->blas.get();
                    // A pose that moved: into this frame, as below for the
                    // ocean. A state made just now queued its own.
                    if (sb.entryBonesDirty[i]) {
                        if (!isQueued(pendingSkinnedRebuilds_, st)) refreshSkinnedBlas(*sm, *st);
                        markMoved(i);
                    }
                } else if (en.isDisplaced) {
                    auto* dm = static_cast<DisplacedMesh*>(m);
                    const bool existed = displacedStates.count(dm) > 0;
                    auto* st = ensureDisplacedState(*dm);
                    if (!st) continue;
                    recPtr = st->blas.get();
                    if (existed) {
                        // Existing ocean on a structural rebuild: refresh through
                        // the FRAME command buffer (no blocking one-shot), exactly
                        // as the non-structural deformer path does — a full FFT +
                        // BLAS refit as a synchronous one-shot stalls the CPU on
                        // every tile swap. The "deform.water" pass refits it, and
                        // the TLAS behind it (buildRebuildTlas), before the shade
                        // trace, and beginDeferredFrame mirrors the height field
                        // after the fence wait, as on the per-frame path.
                        // Unless the update this rebuild took over from queued it.
                        if (!isQueuedPair(pendingDisplacedDeforms_, st)) {
                            syncOceanChop(*dm, *st);
                            pendingDisplacedDeforms_.emplace_back(dm, st, static_cast<float>(frameNowSec()));
                            ++dm->frameTick;
                        }
                    } else {
                        // First creation: prime synchronously so the very first
                        // TLAS build + ray-trace see the displaced surface, not
                        // the rest grid.
                        refreshDisplacedBlas(*dm, *st, static_cast<float>(frameNowSec()));
                    }
                } else if (en.isGrass) {
                    auto* gm = static_cast<GrassMesh*>(m);
                    // A state built for a geometry the field no longer draws (a
                    // swap, the old geometry alive elsewhere): behind this
                    // rebuild's device wait, freed and built again.
                    if (const auto sIt = grassStates.find(gm);
                        sIt != grassStates.end() && sIt->second->liveCheck.lock() != gm->geometry()) {
                        if (sIt->second->blas) destroyBlasRecord(*sIt->second->blas);
                        destroyBuffer(ctx->allocator(), sIt->second->restPos);
                        destroyBuffer(ctx->allocator(), sIt->second->heightFrac);
                        grassStates.erase(sIt);
                    }
                    const bool existed = grassStates.count(gm) > 0;
                    auto* st = ensureGrassState(*gm);
                    if (!st) continue;
                    recPtr = st->blas.get();
                    if (existed) {
                        // Existing grass: defer the wind refit to the frame cb
                        // (same rationale as the ocean above) — but honour the
                        // distance-gated freeze so a structural rebuild triggered
                        // by unrelated scene churn (e.g. terrain LOD tile swaps as
                        // the camera roams the valley) doesn't wake every frozen
                        // far field. recPtr already keeps the field in the TLAS.
                        // A hidden field takes none (grassWantsDeform).
                        const auto& cw = camera.matrixWorld->elements;
                        const Vector3 camPos(cw[12], cw[13], cw[14]);
                        if (grassWantsDeform(*st, en.hidden, grassShouldAnimate(en, camPos)) &&
                            !isQueuedPair(pendingGrassDeforms_, st)) {
                            pendingGrassDeforms_.emplace_back(gm, st);
                            ++gm->frameTick;
                        }
                    } else {
                        // Prime the BLAS with the first wind pose before the first trace.
                        refreshGrassBlas(*gm, *st, static_cast<float>(frameNowSec()));
                    }
                } else if (en.isTet) {
                    auto* st = ensureTetBlas(*m);
                    if (!st) continue;
                    recPtr = st->blas.get();
                    if (!isQueued(pendingTetRebuilds_, st)) refreshTetBlas(*m, *st);
                    markMoved(i);
                } else if (en.isMorphed) {
                    auto* st = ensureMorphedBlas(*m);
                    if (!st) continue;
                    recPtr = st->blas.get();
                    if (sb.entryMorphDirty[i]) {
                        if (!isQueued(pendingMorphUploads_, m)) refreshMorphedBlas(*m, *st);
                        markMoved(i);
                    }
                } else {
                    const bool traced = ctx->rayQuerySupported() && tracedGeoms.count(geomKey) != 0;
                    auto it = blasCache.find(geomKey);
                    // A record replaced because its geometry changed hands its edit frame and its cluster back-off to the
                    // new one (a surface rebuilt every frame is replaced every frame: virtualized geometry builds nothing
                    // for it until it has been quiet for a while).
                    bool replacedByEdit = false;
                    uint64_t replacedNotBefore = 0;
                    uint8_t replacedStale = 0;
                    if (it != blasCache.end()) {
                        const unsigned int curVer = geomVersionOf(*m->geometry());
                        // A geometry marked for the unpacked rebuild whose record
                        // is still packed. Belt and braces: enableVertexInterop
                        // rebuilds inline behind a drain, so in practice a marked
                        // geometry is already unpacked by the time it gets here.
                        // This catches any future path that manages to build a
                        // packed record for a marked geometry anyway — the
                        // failure mode it prevents (a producer writing float xyz
                        // into an snorm16x4 normal buffer) is silent garbage, not
                        // a crash, so it is worth one integer test per rebuild.
                        // Self-clearing: the replacement has packedMask == 0.
                        const bool packedMismatch =
                                (it->second->packedMask != 0u) &&
                                forceUnpackedGeoms_.count(geomKey) != 0;
                        // Displaced by another displacementMap spec than now (or
                        // newly, or no longer): the same evict-and-rebuild.
                        const bool dispMismatch = it->second->dispSig != displacementSignatureOf(geomKey);
                        // Its BLAS built for another draw range, which no
                        // version covers: the refit that takes a new one on
                        // other frames (refreshDirtyGeometry) has not run.
                        const bool rangeMismatch = !it->second->interop && !blasHoldsDrawRange(*it->second, *geomKey);
                        if (it->second->geomVersion != curVer || packedMismatch || dispMismatch || rangeMismatch) {
                            auto& old = it->second;
                            if (old->interop) {
                                // A CPU edit to a SIDE attribute (color / uv /
                                // index contents — counts are fixed: the interop
                                // enqueue loop above tears interop down on any
                                // count change before this runs) bumped the
                                // composite version under an armed interop
                                // registration. Legitimate: the producer owns
                                // position/normal, the CPU still owns the rest.
                                // Evicting here would be three bugs at once —
                                // free exports a foreign API holds imports of,
                                // leave pendingDynamicGeomRefits_ (filled
                                // earlier this pass) dangling at the freed
                                // record, and rebuild from host position arrays
                                // that are stale by contract, freezing the mesh
                                // at whatever the CPU last saw. Transplant
                                // instead: build the replacement from host data
                                // (which is exactly how the fresh color/uv/index
                                // contents get uploaded), move the interop
                                // machinery across, and re-point the pending
                                // refit — this same frame's recorded refit then
                                // overwrites vertex/normal from the exports, so
                                // the stale host positions are never presented.
                                auto fresh = buildBlasFor(*m->geometry(), /*allowPacked=*/true, /*updatable=*/false);
                                // >=, not ==: createExternalBuffer reports the
                                // ALLOCATION size, which the allocator pads up
                                // (30752 for a 30744-byte request), so equality
                                // spuriously fails for any vertex count whose
                                // byte size is not 16-aligned. The requirement
                                // is only that the export can source the full
                                // head-of-frame copy into the new buffers.
                                const bool fits = fresh &&
                                        fresh->vertexCount == old->vertexCount &&
                                        fresh->indexCount == old->indexCount &&
                                        fresh->vertex.size <= old->posExt.size &&
                                        fresh->normal.size <= old->nrmExt.size;
                                if (fits) {
                                    fresh->liveCheck = m->geometry();
                                    fresh->posExt = old->posExt;
                                    old->posExt = {};
                                    fresh->nrmExt = old->nrmExt;
                                    old->nrmExt = {};
                                    fresh->externalCopy = std::move(old->externalCopy);
                                    old->externalCopy = nullptr;
                                    fresh->sanitizeDS = old->sanitizeDS;
                                    old->sanitizeDS = VK_NULL_HANDLE;
                                    fresh->interopValidate = old->interopValidate;
                                    fresh->interop = true;
                                    old->interop = false;
                                    fresh->perFrameDynamic = true;
                                    destroyBlasRecord(*old);// interop fields cleared above
                                    BlasRecord* freshPtr = fresh.get();
                                    it->second = std::move(fresh);
                                    for (auto& op : pendingDynamicGeomRefits_) {
                                        if (op.geom == geomKey) op.rec = freshPtr;
                                    }
                                    recPtr = freshPtr;
                                } else {
                                    // Cannot transplant (an attribute appeared or
                                    // vanished, changing the buffer set). Tear the
                                    // interop down DELIBERATELY — the exports are
                                    // released behind disableVertexInterop's drain
                                    // and the application is told — then evict as
                                    // for any other geometry change.
                                    THREEPP_LOG(vulkan::kLogInterop, Warn) << "vertex interop: geometry "
                                                 "attributes changed shape under an armed interop "
                                                 "registration - interop is being DISABLED for "
                                                 "this mesh. Edit only the CONTENTS of side "
                                                 "attributes (color/uv/index) while interop is "
                                                 "armed.";
                                    disableVertexInterop(*m);
                                    pendingDynamicGeomRefits_.erase(
                                            std::remove_if(pendingDynamicGeomRefits_.begin(),
                                                           pendingDynamicGeomRefits_.end(),
                                                           [&](const auto& op) { return op.geom == geomKey; }),
                                            pendingDynamicGeomRefits_.end());
                                    destroyBlasRecord(*old);
                                    blasCache.erase(it);
                                    it = blasCache.end();
                                }
                            } else {
                            // Topology/positions changed under this geometry
                            // pointer.
                            replacedByEdit = true;
                            replacedNotBefore = old->clusterNotBefore;
                            replacedStale = old->clusterStale;
                            destroyBlasRecord(*old);
                            blasCache.erase(it);
                            // erase() returns the next bucket entry, not end().
                            // Force a fresh lookup so the "missing → build" branch
                            // below fires; otherwise recPtr binds to a sibling
                            // cache entry (different mesh's BLAS) and the TLAS
                            // instance ends up referencing the wrong AS.
                            it = blasCache.end();
                            }
                        }
                    }
                    // A record built without a structure — its geometry was
                    // drawn only by overlay meshes then — that a traced mesh
                    // now shares (a solid mesh added beside its own wireframe):
                    // rebuilt with one, before the instance below reads its
                    // address. An interop record always has one.
                    if (it != blasCache.end() && traced && it->second->as == VK_NULL_HANDLE &&
                        !it->second->interop) {
                        destroyBlasRecord(*it->second);
                        blasCache.erase(it);
                        it = blasCache.end();
                    }
                    if (it == blasCache.end()) {
                        noteGpuSurface(*m);
                        auto rec = buildBlasFor(*m->geometry(), /*allowPacked=*/true, /*updatable=*/false,
                                                nullptr, VertexWriter::Host, traced);
                        if (!rec) continue;// degenerate / unsupported geometry
                        rec->liveCheck = m->geometry();
                        if (replacedByEdit) {
                            rec->lastDirtyFrame = frameSerial_;
                            rec->clusterNotBefore = replacedNotBefore;
                            rec->clusterStale = replacedStale;
                        }
                        it = blasCache.emplace(geomKey, std::move(rec)).first;
                    }
                    recPtr = it->second.get();
                }

                // Overlay meshes need a BlasRecord (the raster overlay pass
                // binds its vertex buffer) but no acceleration structure, and
                // must not appear in the TLAS or GeometryDesc/MaterialDesc
                // arrays — the traced/rasterized scene must not see them.
                if (en.isOverlay) continue;

                VkAccelerationStructureInstanceKHR inst{};
                copyTlasTransform(inst.transform, en.worldMatrix);
                inst.instanceCustomIndex = static_cast<uint32_t>(i);
                inst.mask = kRayMaskOpaque;// placeholder; set to Opaque/Alpha once md is built below
                inst.instanceShaderBindingTableRecordOffset = 0;
                inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;// + FORCE_OPAQUE below
                inst.accelerationStructureReference = recPtr->address;
                instances.push_back(inst);

                const GeometryDesc gdesc = buildGeometryDesc(en, *recPtr);
                geomDescs[i] = gdesc;
                // Read-only: assignment of auto ids stays in the indirect draw
                // builder so this cannot renumber what the Ids AOV reports.
                entryStableIds_[i] = stableIdIfAssigned(*en.mesh);

                const Material* matKey = m->material().get();
                auto memoIt = matDescMemo.find(matKey);
                if (memoIt == matDescMemo.end()) {
                    memoIt = matDescMemo.emplace(matKey, buildMaterialDesc(*m)).first;
                }
                // The memo holds the material's desc, which is its table
                // record; the entry's instance color is in its GeometryDesc.
                const uint32_t matIdx = matTableSlot(matKey, memoIt->second, *m);
                setGeomMatIdx(geomDescs[i], matIdx);
                matTableRef(matIdx);// geomDescs becomes geomDescsCached_ below
                noteShadeClass(geomDescs[i], matTable_[matIdx]);
                const MaterialDesc& md = matTable_[matIdx];
                // Visibility group, and what the entry's fade makes of it.
                if (!instances.empty()) {
                    instances.back().mask = entryRayMask(tlasRayMask(en, &md, en.hidden), en, entryLodFade_[i]);
                    instances.back().flags = tlasInstanceFlags(md);
                    // Cutout ray distance: the same bit classifyCutoutFar
                    // derives on lean frames, for this frame's camera.
                    const bool beyond = cutoutRayDistance_ > 0.f && cutoutCaster(md) &&
                                        entryBeyond(en, rayCamPos, cutoutRayDistance_);
                    entries[i].rayFarOpaque = beyond;
                    if (beyond) instances.back().flags |= VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR;
                }
            }
            cutoutRayClassified_    = true;
            cutoutRayClassifiedFor_ = cutoutRayDistance_;
            std::copy(rayCamPos, rayCamPos + 3, cutoutRayCamPos_);
            // A sea's surface admitted before the ocean it belongs to (entry order) took the bare 1: every ocean's
            // state exists now, so it takes its table.
            for (size_t i = 0; i < geomDescs.size() && i < entries.size(); ++i) {
                const MeshEntry& en = entries[i];
                if (geomDescs[i].foamAddress != 1ull || en.isOverlay || en.mesh == nullptr ||
                    en.mesh->userData.count("threepp.oceanSurface") == 0)
                    continue;
                geomDescs[i].foamAddress = seaSurfaceFoamAddress(*en.mesh);
            }

            // Submit the whole tile-admit batch once (BLAS builds + prevVertex
            // seeds + texture staging/blits), waiting a single time. After this
            // returns every new BLAS is built and every new albedo texture is
            // resident, so buildTlas below can reference the fresh BLAS.
            matTableBuilding_ = false;
            rbLoop.stop();
        }

// R2 + R3: flushes the admit batch, remaps compacted BLAS addresses and builds the
// TLAS from the instances.
// Needs: sb.instances.
void VulkanRenderer::Impl::buildRebuildTlas(SceneBuildFrame& sb) {
            auto& instances = sb.instances;
            THREEPP_CPUPROF_NAMED(rbFlush, "scene.R2_batchFlush");
            flushOneShotBatch();
            // Records compacted by the batch flushes in this pass were pushed
            // above with their build-size addresses.
            applyBlasCompactionRemap(instances);
            rbFlush.stop();
            // The TLAS takes the BLASes' bounds as they are now: morph poses
            // still queued go up first.
            flushMorphUploads();
            THREEPP_CPUPROF_NAMED(rbTlas, "scene.R3_buildTlas");
            buildTlas(instances);
            // The refit's instance array is the TLAS's from here on too: the
            // sway stages refits on frames the lean fill does not run
            // (prepareSway), before its first fill after this build.
            pendingTlasInstances_ = instances;
            // The deforms this frame records change the BLASes' boxes after
            // the build above read them: refit behind them, or a ray to where
            // a mesh moved or was first posed misses it until the next frame.
            if (ctx->rayQuerySupported() &&
                !(pendingSkinnedRebuilds_.empty() && pendingTetRebuilds_.empty() &&
                  pendingDisplacedDeforms_.empty() && pendingGrassDeforms_.empty())) {
                pendingTlasRefit_ = true;
                pendingTlasFullBuild_ = false;
            }
            rbTlas.stop();
        }

// R4: uploads the geometry and material desc tables to every frame slot and keeps
// the host mirrors and the instance colours.
// Needs: sb.geomDescs.
void VulkanRenderer::Impl::uploadRebuildDescs(SceneBuildFrame& sb) {
            const auto& geomDescs = sb.geomDescs;
            THREEPP_CPUPROF_NAMED(rbDescs, "scene.R4_descUpload");
            // Every per-frame GeometryDesc slot seeded fresh — same ring
            // model as the matDescs loop below; a lean patch marks
            // geomDescsDirty_ and flushGeometryDescsIfDirty carries the
            // deltas per slot from then on.
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                uploadDescBuffer(geometryDescsBuffers[f], geomDescs, slotCapacity_);
            }
            // Every slot now holds the fresh array, so no slot owes anything —
            // including any range marked earlier in this same frame, which this
            // upload has just superseded.
            for (auto& d : geomDescsDirty_) d.clear();
            // Host mirror: the persistent copy the lean paths patch in place.
            geomDescsCached_ = geomDescs;
            // Seed every per-frame slot with the fresh table so the first few
            // frames don't try to flush against a half-initialised ring.
            // matTable_ stays the host-side authoritative copy the hot-path
            // flush carries deltas from. Sized by materials, with room for
            // the slot path's new ones before it has to grow.
            matTableCapacity_ = std::max<uint32_t>(256u, 2u * static_cast<uint32_t>(matTable_.size()));
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                uploadDescBuffer(materialDescsBuffers[f], matTable_, matTableCapacity_);
            }
            for (auto& d : matDescsDirty_) d.clear();
            cacheCullFlags();
            // The table just folded in every span's current instance colors.
            for (auto& sp : entrySpans_) {
                if (!sp.inst) continue;
                sp.instColorAttr    = sp.inst->instanceColor();
                sp.instColorVersion = sp.instColorAttr ? sp.instColorAttr->version : ~0u;
            }

            // Topology rebuild vs temporal history. Nothing consumed ACROSS
            // frames keys on the entry order any more: the reproject guards
            // compare the STABLE per-object id (ids .y) and read the prev
            // texel's own moved bit (ids .z, kInstFlagMoving) instead of
            // dereferencing geoms[prev ids .x], and the prev-world motion
            // references are identity-remapped below alongside
            // meshMovedSticky_. The
            // per-pixel depth/normal gates then cold-start exactly the pixels
            // whose surface really changed. So neither an APPEND (spawned
            // PhysX body) nor a mid-list REMOVAL /
            // REORDER (a terrain tile split/merge swaps the parent for its
            // children every few frames for seconds at a stretch) needs a
            // global reset. The old positional stable-prefix check fell back
            // to clearGbufImages + sampleIndex=0 + prevWorldMats.clear() on
            // every removal — restarting the whole scene's accumulation AND
            // the RNG sample stream a few frames apart for the entire
            // streaming burst, which read as white shimmer on high-contrast
            // edges under DLSS/TAA.
            //
            // What still keys positionally is HOST state that outlives the
            // frame, so remap it by identity instead of resetting:
            //   meshMovedSticky_ — a removed entry's "recently moved"
            //     countdown must not land on an unrelated survivor (a stale
            //     moving label makes the trailing-edge guards reject history
            //     at every silhouette for 30 frames — edge shimmer).
            //   prevWorldByEntry_ — remap by the same identity so a surviving
            //     entry keeps its motion reference (a reset fakes identity
            //     motion scene-wide for a frame); removed entries' slots are
            //     simply dropped with the old index space.
            // (meshMovedBits_ is refilled in CURRENT index space every
            // ensureSceneBuilt pass, so it needs no remap.)
            //
            // A duplicate (mesh, instanceIndex) key would make the identity
            // match ambiguous — not expected, every entry is its own TLAS
            // slot — so that lone case falls back to the old global reset.
            rbDescs.stop();
        }

// R5: the motion state seeded, the moved-sticky countdowns and prev-world matrices
// remapped by entry identity (or reset on a first build or an ambiguous match).
// Needs: sb.currFp.
void VulkanRenderer::Impl::remapEntryHistory(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            auto& currFp = sb.currFp;
            THREEPP_CPUPROF_NAMED(rbRemap, "scene.R5_identityRemap");
            std::vector<std::array<float, 16>> oldPrevWorld = std::move(prevWorldByEntry_);
            std::vector<uint8_t> oldPrevValid = std::move(prevWorldValidByEntry_);
            seedMotionState(entries);// identity motion + prev=current for every slot
            bool identityOk = sceneBuilt_;
            if (identityOk) {
                std::unordered_map<EntryKey, size_t, EntryKeyHash> oldIdx;
                oldIdx.reserve(prevSceneFingerprint.size());
                for (size_t i = 0; i < prevSceneFingerprint.size() && identityOk; ++i) {
                    const auto& p = prevSceneFingerprint[i];
                    // A free slot (VulkanCoreSlots.cpp) names the tombstone,
                    // every one of them at instance 0: no history to carry,
                    // and not an ambiguous match.
                    if (slotTombstone_ && p.mesh == slotTombstone_.get()) continue;
                    identityOk = oldIdx.try_emplace(
                            EntryKey{static_cast<const Mesh*>(p.mesh), p.meshId, p.instanceIndex}, i).second;
                }
                if (identityOk) {
                    std::vector<uint32_t> remappedSticky(currFp.size(), 0u);
                    for (size_t i = 0; i < currFp.size(); ++i) {
                        const auto it = oldIdx.find(
                                EntryKey{static_cast<const Mesh*>(currFp[i].mesh), currFp[i].meshId, currFp[i].instanceIndex});
                        if (it == oldIdx.end()) continue;// new entry — no history
                        if (it->second < meshMovedSticky_.size())
                            remappedSticky[i] = meshMovedSticky_[it->second];
                        if (it->second < oldPrevWorld.size() && oldPrevValid[it->second] &&
                            i < prevWorldByEntry_.size()) {
                            prevWorldByEntry_[i] = oldPrevWorld[it->second];
                        }
                        oldIdx.erase(it);// leftovers = removed entries (slots dropped)
                    }
                    meshMovedSticky_.swap(remappedSticky);
                    stickyActiveCount_ = 0;
                    for (uint32_t v : meshMovedSticky_)
                        if (v > 0u) ++stickyActiveCount_;
                }
            }
            if (!identityOk) {
                // First build (nothing to preserve) or an ambiguous match.
                // We're already past vkDeviceWaitIdle so the clear is synchronous.
                clearGbufImages();
                sampleIndex = 0;
                meshMovedSticky_.clear();
                stickyActiveCount_ = 0;
            }

            // Grow motion-mat + mesh-moved-bits buffers if the new instance
            // count exceeds the current capacity. The descriptor write below
            // (or the initial allocate, on first build) will pick up the new
            // buffer handles.
            // motionMat[] and meshMovedBits[] are indexed by ENTRY index
            // (== instanceCustomIndex == the meshID the gbuffer writes; see the
            // geomDescs/matDescs "ONE index space" note above), NOT by the
            // compact TLAS instance count. Size them to entries.size(): when
            // leading entries are overlay (e.g. wireframe PointLightHelpers
            // added to the scene before the traced/rasterized meshes), those
            // meshes land at entry indices >= instances.size(), so a buffer
            // sized to the instance count is read out of bounds in the
            // shader — a GPU fault that surfaces at the next AS one-shot
            // fence wait (looks like a "tblas refit" crash).
            // computeAndUploadMotionMatrices uploads
            // entries.size() matrices, so the instance-count sizing overflowed
            // the host buffer too.
            rbRemap.stop();
        }

// R6: grows the motion and moved-bit buffers to the slot pool, rewrites every view's
// descriptors and commits the new fingerprints.
// Needs: sb.currFp.
void VulkanRenderer::Impl::resizeEntryBuffers(SceneBuildFrame& sb) {
            std::vector<MeshEntry>& entries = lastVisibleEntries_;// canonical list, cached across frames
            auto& currFp = sb.currFp;
            THREEPP_CPUPROF_NAMED(rbViews, "scene.R6_capacityDescriptors");
            const uint32_t motionSlots    = static_cast<uint32_t>(entries.size());
            const uint32_t neededBitWords = std::max<uint32_t>((motionSlots + 31u) / 32u, 1u);
            // The buffers hold the slot pool, the host arrays the entries.
            const uint32_t poolSlots = std::max(motionSlots, slotCapacity_);
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                ensureMotionMatCapacity(f, std::max<uint32_t>(poolSlots, 1u));
                ensureMeshMovedBitsCapacity(f, std::max<uint32_t>((poolSlots + 31u) / 32u, 1u));
            }
            meshMovedBits_.resize(neededBitWords, 0u);

            // Re-point the deferred shade's descriptor set at the (re)built
            // scene resources — TLAS, geom/material descs, the bindless
            // material-texture array and the emissive-tri buffer. A rebuild
            // freed and recreated those, so the set would otherwise dangle.
            //
            // Every view: the scene is shared, so a rebuild invalidates every
            // view's set, not just the one that happens to be current. An
            // editor rebuilds on nearly every edit, which is where leaving the
            // secondaries out shows up first.
            forEachLiveView([&] { rewriteDeferredDescriptors(); });
            // The (re)build above rebound the bindless texture array. The
            // raster descriptor's binding 3 mirrors that same table, so
            // invalidate its per-slot cache — each frame slot then re-writes
            // binding 3 on its next uploadRasterCameraUbo. Per view: the flag
            // guards per-view sets, and addSecondaryViewPasses calls
            // uploadRasterCameraUbo once per view per frame, so each view
            // heals its own slot.
            for (auto& v : views_) { v->rasterMatTexValid_.fill(0); v->shadowMatTexValid_.fill(0); }
            prevSceneFingerprint = std::move(currFp);
            sceneBuilt_ = true;
            ++drawInputsVersion_;// structural rebuild — every draw record is new
            ++drawFactsEpoch_;// and every record a mesh's kept facts name may be gone
            ++tlasStats_.structuralRebuilds;

            // Companion to the post-init dump: with the scene's BLASes +
            // geometry buffers now resident, allocationBytes − the post-init
            // baseline is the scene's true device cost (the OS-level per-
            // process counter only moves in VMA block granularity, so it
            // under-reports buffer-level savings such as packed attributes).
            if (vulkan::env::flag("THREEPP_VK_MEMDUMP")) {
                dumpMemoryStats("scene-built");
            }
            // Always on: one line when a deformer created by this build landed
            // in system memory (its deform pass then crosses PCIe every frame).
            reportDeformPlacement();
        }

VkDeviceAddress VulkanRenderer::Impl::seaSurfaceFoamAddress(const Mesh& mesh) const {
    // The foam the sea makes round what it meets and a vessel's wake run on across a surface that is the sea's,
    // instead of stopping at its edge (a GridLiquid box's surface in the ocean's hole).
    VkDeviceAddress first = 0;
    for (const auto& [dm, st] : displacedStates) {
        if (!st || !st->blas || st->blas->oceanWakeTable == 0) continue;
        if (dm->material() == mesh.material()) return st->blas->oceanWakeTable;
        if (first == 0) first = st->blas->oceanWakeTable;
    }
    return first != 0 ? first : 1ull;
}

VulkanRenderer::Impl::GeometryDesc VulkanRenderer::Impl::buildGeometryDesc(const MeshEntry& en,
                                                                         const BlasRecord& rec) const {
            GeometryDesc gdesc{};
            gdesc.vertexAddress = rec.vertex.address;
            gdesc.normalAddress = rec.normal.address;
            // Must reference the SAME index buffer the BLAS was built from —
            // RT secondary hits (reflections/GI/lidar/probe update) read this
            // keyed by gl_PrimitiveID, which only lines up against that exact
            // index array. A record with a ray-tracing proxy (DisplacedMesh)
            // was built over rtIndex; its `index` is the raster's.
            gdesc.indexAddress  = rec.rtIndexCount ? rec.rtIndex.address
                                                       : rec.index.address;
            gdesc.uvAddress     = rec.uv.address;// 0 if no UV attribute
            // 0 = not water; 1 = an FFT-displaced ocean surface; anything
            // else = one with a wake field, and this is its patch table. A
            // mesh that says it is the sea's surface (userData
            // "threepp.oceanSurface": the surface a ParticleField::GridLiquid
            // open to the sea is meshed into) shades as the ocean does, with the
            // ocean's wake and shore fields (seaSurfaceFoamAddress), and the
            // water's rays pass it as they pass the ocean's own crests.
            // empty() first: the lookup builds a string, and this runs for
            // every entry.
            const bool marked = !rec.isOceanSurface && en.mesh != nullptr && !en.mesh->userData.empty() &&
                                en.mesh->userData.count("threepp.oceanSurface") != 0;
            gdesc.foamAddress = rec.isOceanSurface ? (rec.oceanWakeTable ? rec.oceanWakeTable : 1ull)
                              : marked             ? seaSurfaceFoamAddress(*en.mesh)
                                                   : 0ull;
            // Per-vertex color only when the material opts in (three.js
            // semantics: vertexColors == true) AND the geometry uploaded a
            // color buffer (kGeomFlagVertexColor below).
            bool useVtxColor = false;
            {
                const auto mat = en.mesh->material();
                useVtxColor = rec.color.handle != VK_NULL_HANDLE && mat && mat->vertexColors;
                static bool warnedHook = false;
                // The library's own are for GLRenderer alone: terrain::addGrain() gives this one bands or detail maps, and
                // the shade under a vehicle::Buggy is traced here.
                if (mat && mat->onBeforeCompile && !warnedHook && !mat->customProgramCacheKey.starts_with("threepp.")) {
                    warnedHook = true;
                    std::cerr << "VulkanRenderer: Material::onBeforeCompile is a GLRenderer feature; "
                                 "it is not run here, so a hooked material renders without its GLSL" << std::endl;
                }
            }
            gdesc.colorAddress = useVtxColor ? rec.color.address : rec.uv2.address;
            setGeomInstanceColor(gdesc, en);
            // kGeomFlagMoved is stamped per frame in VulkanCoreFrame; it is
            // seeded 0 here, with the packed bits above it.
            // kGeomFlagRtProxy: the record traces a ray-tracing proxy
            // (rtIndex), a coarser grid than the raster drew; the water
            // shade moves its surface point onto it before it launches rays.
            // kGeomFlagGlowOnly: an emissive that glows but is not a light
            // (setEmissiveCastsLight): its ray hits keep their emission.
            // The material index above them is the caller's.
            gdesc.flags = (rec.packedMask << kGeomFlagPackedShift) |
                          (rec.rtIndexCount ? kGeomFlagRtProxy : 0u) |
                          (isGlowOnly(*en.mesh) ? kGeomFlagGlowOnly : 0u) |
                          (rec.index.handle != VK_NULL_HANDLE ? kGeomFlagIndexed : 0u) |
                          (useVtxColor ? kGeomFlagVertexColor : 0u);
            return gdesc;
        }

VulkanRenderer::Impl::MaterialDesc VulkanRenderer::Impl::buildMaterialDesc(Mesh& m) {
            // materialFromMesh's two halves, so the views stay for the table
            // record this desc is about to be (matTableSlot).
            const auto mat = m.material();
            const MaterialViews views = mat ? materialViewsOf(*mat) : MaterialViews{};
            MaterialDesc md = materialDescOf(mat.get(), views);
            if (mat) builtViews_.insert_or_assign(MatTableKey{mat.get(), mat->id}, views);
            if (auto tex = albedoTexOf(m)) {
                md.albedoTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransform, tex);
            }
            if (auto tex = roughnessTexOf(m)) {
                md.roughnessTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransformRoughMetal, tex);
            }
            if (auto tex = metalnessTexOf(m)) {
                md.metalnessTexIndex = ensureMaterialTexture(tex);
                if (md.roughnessTexIndex < 0) copyTexUvTransform(md.uvTransformRoughMetal, tex);
            }
            if (auto tex = normalTexOf(m)) {
                md.normalTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransformNormal, tex);
            }
            if (auto tex = transmissionTexOf(m)) {
                md.transmissionTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransformTransmission, tex);
            }
            if (auto tex = clearcoatTexOf(m)) {
                md.clearcoatTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransformClearcoat, tex);
            }
            if (auto tex = clearcoatRoughnessTexOf(m)) {
                md.clearcoatRoughnessTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransformClearcoatRough, tex);
            }
            if (auto tex = emissiveTexOf(m)) {
                md.emissiveTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransformEmissive, tex);
            }
            if (auto tex = occlusionTexOf(m)) {
                md.occlusionTexIndex = ensureMaterialTexture(tex, true);
                copyTexUvTransform(md.uvTransformOcclusion, tex);
            }
            if (auto tex = alphaTexOf(m)) {
                md.alphaTexIndex = ensureMaterialTexture(tex);
                copyTexUvTransform(md.uvTransformAlpha, tex);
            }
            if (auto tex = detailTexOf(m)) {
                md.detailTexIndex = ensureMaterialTexture(tex);
            }
            if (auto tex = detailNormalTexOf(m)) {
                md.detailNormalTexIndex = ensureMaterialTexture(tex);
            }
            if (auto tex = terrainWeightTexOf(m)) {
                md.terrainWeightTexIndex = ensureMaterialTexture(tex);
                // Band sets are SHARED textures (one allocation across
                // every tile material — ensureMaterialTexture dedupes
                // by pointer), so this costs 8 slots total, not 8/tile.
                for (int bi = 0; bi < 4; ++bi) {
                    if (auto bt = terrainBandAlbedoTexOf(m, bi))
                        md.terrainBandAlbedoTex[bi] = ensureMaterialTexture(bt);
                    if (auto bt = terrainBandNormalTexOf(m, bi))
                        md.terrainBandNormalTex[bi] = ensureMaterialTexture(bt);
                }
            }
            if (auto tex = terrainNormalTexOf(m)) {
                md.terrainNormalTexIndex = ensureMaterialTexture(tex);
            }
            return md;
        }

void VulkanRenderer::Impl::spansLaidOut() {
            ++spansVersion_;
            interopScanDue_ = true;
            SpanKinds& k = spanKinds_;
            for (auto* list : {&k.skinned, &k.displaced, &k.grass, &k.morphed, &k.tet, &k.particle, &k.overlay, &k.instanced, &k.first})
                list->clear();
            k.first.reserve(entrySpans_.size());
            for (uint32_t s = 0; s < entrySpans_.size(); ++s) {
                const EntrySpan& sp = entrySpans_[s];
                k.first.push_back(sp.first);
                if (sp.isFree || sp.count == 0u) continue;
                const MeshEntry& e0 = lastVisibleEntries_[sp.first];
                if (e0.isSkinned) k.skinned.push_back(s);
                if (e0.isDisplaced) k.displaced.push_back(s);
                if (e0.isGrass) k.grass.push_back(s);
                if (e0.isMorphed) k.morphed.push_back(s);
                if (e0.isTet) k.tet.push_back(s);
                if (e0.isParticle) k.particle.push_back(s);
                if (e0.isOverlay) k.overlay.push_back(s);
                if (sp.inst) k.instanced.push_back(s);
            }
        }

void VulkanRenderer::Impl::refreshSpanMatrices() {
            // Per SPAN: a span's entry world matrices are a pure function of
            // (mesh->matrixWorld, instanceMatrix contents); see the lean path.
            // Which rows to read again is settled span by span here; the rows
            // themselves are walked after, in chunks.
            matrixJobs_.clear();
            matrixRows_.clear();
            const size_t spans = entrySpans_.size();
            for (size_t s = 0; s < spans; ++s) {
                // Ahead: the mesh's pointer to its matrix, then the matrix.
                if (s + 16u < spans) prefetch(&entrySpans_[s + 16u].mesh->matrixWorld);
                if (s + 8u < spans) {
                    const auto& world = entrySpans_[s + 8u].mesh->matrixWorld->elements;
                    prefetch(&world.front(), &world.back());
                }
                EntrySpan& sp = entrySpans_[s];
                sp.movedThisFrame = false;
                sp.instancesMoved = false;
                const float* mw = sp.mesh->matrixWorld->elements.data();
                if (sp.inst) {
                    const unsigned int v = sp.inst->instanceMatrix()->version;
                    const bool meshMoved = std::memcmp(sp.meshWorld.data(), mw, 64) != 0;
                    if (v == sp.instMatVersion && !meshMoved) continue;
                    const auto& arr = sp.inst->instanceMatrix()->array();
                    const size_t nf = size_t(sp.count) * 16u;
                    // The rows the edits since the last refresh wrote, when the
                    // mesh recorded them all (InstancedMesh::matrixRowsSince)
                    // and nothing else moved: those rows alone are refreshed.
                    InstancedMesh::RowEdits ed;
                    const bool edited = !meshMoved && sp.instMatVersion != ~0u && v != sp.instMatVersion;
                    const bool known = edited && sp.inst->matrixRowsSince(sp.instMatVersion, ed);
                    const bool recorded = known && sp.rowsCount == sp.count;
                    // An edit it did not record (setMatrixAt and a bare
                    // needsUpdate(), as three.js code makes it, or rows written
                    // into the array): the rows that changed, found against the
                    // copy of the rows the last refresh read (rawRows). The
                    // first row and the last that differ bound them, and the
                    // refresh below skips a row between them that did not
                    // change. Otherwise every row, as before.
                    uint32_t lo = 0u, hi = sp.count;
                    bool diffed = false;
                    if (recorded) {
                        lo = std::min(ed.lo, sp.count);
                        hi = std::min(ed.hi, sp.count);
                    } else if (edited && !known && sp.rowsCount == sp.count && sp.rawVersion == sp.instMatVersion &&
                               sp.rawRows.size() == nf && arr.size() >= nf) {
                        const float* now = arr.data();
                        const float* was = sp.rawRows.data();
                        while (lo < hi && std::memcmp(now + size_t(lo) * 16u, was + size_t(lo) * 16u, 64) == 0) ++lo;
                        while (hi > lo && std::memcmp(now + size_t(hi - 1u) * 16u, was + size_t(hi - 1u) * 16u, 64) == 0) --hi;
                        diffed = true;
                        if (lo == hi) {// written, but no row changed: nothing to refresh
                            sp.instMatVersion = v;
                            sp.rawVersion = v;
                            continue;
                        }
                    }
                    const bool ranged = recorded || diffed;
                    const uint32_t j0 = ranged ? lo : 0u;
                    const uint32_t j1 = ranged ? hi : sp.count;
                    // the copy matched the rows as of the refresh before this one,
                    // and they changed since (not when only the mesh moved)
                    const bool copyCurrent = sp.rawVersion == sp.instMatVersion && sp.rawRows.size() == nf;
                    const bool rowsChanged = v != sp.instMatVersion;
                    sp.instMatVersion = v;
                    sp.rowsCount = sp.count;
                    sp.rowsLo = j0;
                    sp.rowsHi = j1;
                    sp.rowsRanged = ranged;
                    std::memcpy(sp.meshWorld.data(), mw, 64);
                    sp.movedThisFrame = true;
                    sp.probeMoved = true;
                    if (ranged && (sp.aabbValid || sp.cullPartial)) {
                        // The bounds stay but for these rows' blocks.
                        sp.cullLo = sp.cullPartial ? std::min(sp.cullLo, j0) : j0;
                        sp.cullHi = sp.cullPartial ? std::max(sp.cullHi, j1) : j1;
                        sp.cullPartial = true;
                    } else {
                        sp.cullPartial = false;
                    }
                    sp.aabbValid = false;
                    sp.probeChunksValid = ranged ? std::min(sp.probeChunksValid, j0 / EntrySpan::kProbeChunk) : 0u;
                    // An instance-matrix edit alone: the entries it changed
                    // are marked moved here, one by one (see instancesMoved).
                    // A moved mesh moves every instance, which the diff marks.
                    sp.instancesMoved = !meshMoved && sp.count > 0u;
                    if (sp.instancesMoved) {
                        const size_t lastW = (size_t(sp.first) + sp.count - 1) >> 5;
                        if (lastW >= meshMovedBits_.size()) meshMovedBits_.resize(lastW + 1, 0u);
                        if (lastW >= entryPlacedBits_.size()) entryPlacedBits_.resize(lastW + 1, 0u);
                    }
                    // A changed row is in meshMovedBits_ either way (its TLAS
                    // row, its draw record, its cull box follow it); a PLACED
                    // one (the edit said its slot went to another object) is
                    // also in entryPlacedBits_, which keeps it out of the
                    // moved-sticky state, the shade's moved bits and the motion
                    // vectors (VulkanCoreFrame, uploadMeshMovedBits,
                    // computeAndUploadMotionMatrices).
                    matrixJobs_.push_back({&sp, arr.data(), j0, diffed, recorded, ed});
                    matrixRows_.add(j1 - j0);
                    // The copy the next unrecorded edit is compared with, from
                    // the first such edit on (a mesh whose edits are all
                    // recorded never needs one): the rows as this refresh read them.
                    if (diffed) {
                        sp.rawVersion = v;// the row walk brings it up to date
                    } else if ((!sp.rawRows.empty() || (edited && !known)) && arr.size() >= nf) {
                        if (!copyCurrent) {
                            sp.rawRows.assign(arr.begin(), arr.begin() + static_cast<std::ptrdiff_t>(nf));
                        } else if (rowsChanged && j1 > j0) {
                            std::memcpy(sp.rawRows.data() + size_t(j0) * 16u, arr.data() + size_t(j0) * 16u,
                                        size_t(j1 - j0) * 64u);
                        }
                        sp.rawVersion = v;
                    }
                } else {
                    if (std::memcmp(sp.meshWorld.data(), mw, 64) == 0) continue;
                    std::memcpy(sp.meshWorld.data(), mw, 64);
                    sp.movedThisFrame = true;
                    sp.probeMoved = true;
                    sp.aabbValid = false;
                    sp.cullPartial = false;
                    sp.probeChunksValid = 0;
                    sp.rowsLo = 0;
                    sp.rowsHi = sp.count;
                    sp.rowsCount = sp.count;
                    sp.rowsRanged = false;
                    std::memcpy(lastVisibleEntries_[sp.first].worldMatrix.data(), mw, 64);
                    prevSceneFingerprint[sp.first].matrix = lastVisibleEntries_[sp.first].worldMatrix;
                }
            }
            if (matrixJobs_.empty()) return;

            // Tight refresh: world = meshWorld * instanceMat[j],
            // straight off the raw attribute floats (no
            // bounds-checked getMatrixAt). The multiply itself
            // goes through Matrix4::multiplyMatrices rather than a
            // hand expansion, because that is where the SSE2
            // kernel lives — 3.9 ns against the scalar form's
            // 16.0 ns. Its accumulation order is the scalar form's
            // term for term, so this path stays bit-identical to
            // the full expansion below AND to instance_expand.comp,
            // the `precise` GPU replica that instanceExpandCheck
            // compares against bit for bit.
            const unsigned chunks = vulkan::par::chunksFor(matrixRows_.rowCount());
            if (matrixChunkWords_.size() < chunks) matrixChunkWords_.resize(chunks);
            vulkan::par::run(chunks, [&](unsigned c) {
                auto& shared = matrixChunkWords_[c];
                shared.clear();
                matrixRows_.forRuns(c, chunks, [&](size_t k, uint32_t lo, uint32_t hi) {
                    const MatrixJob& job = matrixJobs_[k];
                    EntrySpan&       sp  = *job.span;
                    // Binding the mesh world itself keeps it out of the
                    // per-instance copy entirely.
                    const Matrix4& meshWorld = *sp.mesh->matrixWorld;
                    Matrix4 instMat;
                    Matrix4 world;
                    // The moved bits of the word at hand. Only a word whose 32
                    // entries are all this run's is written from here.
                    const size_t begin = size_t(sp.first) + job.j0 + lo;
                    const size_t end   = size_t(sp.first) + job.j0 + hi;
                    size_t   w     = begin >> 5;
                    uint32_t moved = 0u, placed = 0u;
                    const auto flush = [&] {
                        if (moved == 0u) return;// a placed row is a moved one
                        if ((w << 5) >= begin && ((w + 1u) << 5) <= end) {
                            meshMovedBits_[w] |= moved;
                            if (placed != 0u) entryPlacedBits_[w] |= placed;
                        } else {
                            shared.push_back({static_cast<uint32_t>(w), moved, placed});
                        }
                        moved = placed = 0u;
                    };
                    for (size_t i = begin; i < end; ++i) {
                        const auto   j   = static_cast<uint32_t>(i - sp.first);
                        const float* row = job.rows + size_t(j) * 16u;
                        // Found by the diff: a row equal to its copy kept its
                        // world matrix (the mesh did not move), so it is
                        // skipped, and a changed one goes into the copy here.
                        if (job.diffed) {
                            float* was = sp.rawRows.data() + size_t(j) * 16u;
                            if (std::memcmp(row, was, 64) == 0) continue;
                            std::memcpy(was, row, 64);
                        }
                        std::memcpy(instMat.elements.data(), row, 64);
                        world.multiplyMatrices(meshWorld, instMat);
                        float* wm = lastVisibleEntries_[i].worldMatrix.data();
                        if (sp.instancesMoved && std::memcmp(wm, world.elements.data(), 64) != 0) {
                            if ((i >> 5) != w) {
                                flush();
                                w = i >> 5;
                            }
                            moved |= 1u << (i & 31u);
                            if (job.recorded && job.edit.placedOnly(j)) placed |= 1u << (i & 31u);
                        }
                        std::memcpy(wm, world.elements.data(), 64);
                        // Keep the fingerprint's matrix mirror fresh so a
                        // later non-lean frame's generic compare sees this
                        // frame's state, not a stale lean-era matrix.
                        prevSceneFingerprint[i].matrix = lastVisibleEntries_[i].worldMatrix;
                    }
                    flush();
                });
            });
            for (unsigned c = 0; c < chunks; ++c) {
                for (const MovedWord& m : matrixChunkWords_[c]) {
                    meshMovedBits_[m.word] |= m.moved;
                    if (m.placed != 0u) entryPlacedBits_[m.word] |= m.placed;
                }
            }
        }

bool VulkanRenderer::Impl::classifyCutoutFar(const float camPos[3]) {
    const float dist = cutoutRayDistance_;
    // Off, and no bit left set from a time it was on.
    if (dist <= 0.f && cutoutRayClassifiedFor_ <= 0.f) return false;
    if (cutoutRayClassified_ && cutoutRayClassifiedFor_ == dist) {
        const float dx = camPos[0] - cutoutRayCamPos_[0], dy = camPos[1] - cutoutRayCamPos_[1],
                    dz = camPos[2] - cutoutRayCamPos_[2];
        const float step = 0.05f * dist;
        if (dx * dx + dy * dy + dz * dz < step * step) return false;
    }
    auto& entries = lastVisibleEntries_;
    if (geomDescsCached_.size() != entries.size()) return false;// no materials to class by yet
    THREEPP_CPUPROF("scene.8b_cutoutFar");
    bool changed = false;
    for (auto& sp : entrySpans_) {
        const MeshEntry& e0 = entries[sp.first];
        if (e0.isOverlay || e0.isParticle) continue;
        const bool caster = dist > 0.f && cutoutCaster(entryMat(sp.first));
        for (uint32_t j = 0; j < sp.count; ++j) {
            MeshEntry& en = entries[sp.first + j];
            const bool beyond = caster && entryBeyond(en, camPos, dist);
            if (beyond != en.rayFarOpaque) {
                en.rayFarOpaque = beyond;
                markTlasRowDirty(sp.first + j);
                changed = true;
            }
        }
    }
    cutoutRayClassified_    = true;
    cutoutRayClassifiedFor_ = dist;
    std::copy(camPos, camPos + 3, cutoutRayCamPos_);
    return changed;
}

uint64_t VulkanRenderer::Impl::spanTlasSig(const EntrySpan& sp, uint8_t mask, VkGeometryInstanceFlagsKHR flags,
                                           bool cutout, const BlasRecord* rec, VkDeviceAddress blas0) const {
    // Everything a span's TLAS rows are made from (see the fill), mixed a 64-bit
    // word at a time. It was FNV-1a a byte at a time: some 130 dependent
    // multiplies a span, the larger part of what a fill spends on each span on
    // a frame where few of them have a row to write. A signature is only ever
    // compared with the one this function made at the last fill, so its values
    // need not match the old ones; what it covers is unchanged.
    uint64_t h = 0x9E3779B97F4A7C15ull;
    const auto mix = [&h](uint64_t v) {
        h = (h ^ v) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    };
    mix((uint64_t(sp.first) << 32) | sp.count);
    mix(uint64_t(mask) | (uint64_t(flags) << 8) | (uint64_t(cutout ? 1u : 0u) << 40) |
        (uint64_t(sp.hidden ? 1u : 0u) << 41) | (uint64_t(sp.meshFadeComplement ? 1u : 0u) << 42));
    mix(reinterpret_cast<uintptr_t>(rec));
    mix(blas0);
    // The rows' own changes (a moved instance, a fade that flips its side of
    // a crossfade, a reclassified ray shadow or cutout bit) are not in here:
    // they arrive as meshMovedBits_ / tlasRowDirty_ bits, and only those rows
    // are rewritten. A moved mesh moves them all.
    uint64_t world[8];
    static_assert(sizeof(world) == sizeof(sp.meshWorld));
    std::memcpy(world, sp.meshWorld.data(), sizeof(world));
    for (const uint64_t w : world) mix(w);
    mix(reinterpret_cast<uintptr_t>(sp.fadeAttr));
    uint32_t fade = 0u;
    std::memcpy(&fade, &sp.meshFade, sizeof(fade));
    mix(fade);
    return h | 1ull;// 0 means "rewrite"
}

void VulkanRenderer::Impl::listMovedTlasSpans(std::vector<uint32_t>& out) const {
    out.clear();
    const SpanKinds& kinds = spanKinds_;
    for (const auto* list : {&kinds.skinned, &kinds.displaced, &kinds.grass, &kinds.morphed, &kinds.tet})
        out.insert(out.end(), list->begin(), list->end());
    const std::vector<uint32_t>& first = kinds.first;
    size_t s = 0;
    for (size_t w = 0; w < tlasRowDirty_.size(); ++w) {
        uint32_t bits = tlasWordBits(w);
        const size_t base = w << 5;
        while (bits != 0u) {
            const size_t i = base + static_cast<size_t>(std::countr_zero(bits));
            while (s + 1u < first.size() && first[s + 1u] <= i) ++s;
            if (out.empty() || out.back() != s) out.push_back(static_cast<uint32_t>(s));
            // On to the rows of the next span, if any are in this word.
            const size_t end = s + 1u < first.size() ? first[s + 1u] : ~size_t(0);
            if (end >= base + 32u) break;
            bits &= ~0u << (end - base);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

void VulkanRenderer::Impl::checkTlasRows() const {
    const auto& entries   = lastVisibleEntries_;
    const auto& instances = pendingTlasInstances_;
    size_t rows = 0;
    for (const EntrySpan& sp : entrySpans_) {
        const MeshEntry& e0 = entries[sp.first];
        if (sp.tlasInstBase != ~0u) rows += sp.tlasInstCount;
        if (e0.isOverlay || e0.isSkinned || e0.isDisplaced || e0.isGrass || e0.isTet || e0.isMorphed) continue;
        const auto it = blasCache.find(e0.mesh->geometry().get());
        const BlasRecord* rec = it != blasCache.end() ? it->second.get() : nullptr;
        if ((sp.tlasInstBase != ~0u) != (rec != nullptr) || (rec && sp.tlasInstCount != sp.count)) {
            THREEPP_LOGF(vulkan::kLogScene, Error, "TLAS row check: '%s' has %u rows, not %u", sp.mesh->name.c_str(),
                         sp.tlasInstBase != ~0u ? sp.tlasInstCount : 0u, rec ? sp.count : 0u);
            continue;
        }
        if (!rec) continue;
        const MaterialDesc* md = sp.first < geomDescsCached_.size() ? &entryMat(sp.first) : nullptr;
        const uint8_t mask = tlasRayMask(e0, md, sp.hidden);
        const VkGeometryInstanceFlagsKHR flags = md ? tlasInstanceFlags(*md) : VkGeometryInstanceFlagsKHR(VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR);
        const bool cutout = md && cutoutRayDistance_ > 0.f && cutoutCaster(*md);
        for (uint32_t j = 0; j < sp.count; ++j) {
            const size_t i = size_t(sp.first) + j;
            const MeshEntry& en = entries[i];
            VkAccelerationStructureInstanceKHR want{};
            copyTlasTransform(want.transform, en.worldMatrix);
            want.instanceCustomIndex = static_cast<uint32_t>(i);
            want.mask  = entryRayMask(mask, en, sp.fadeAny ? entryLodFade_[i] : 0u);
            want.flags = cutout && en.rayFarOpaque ? (flags | VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR) : flags;
            want.accelerationStructureReference = rec->address;
            const size_t at = size_t(sp.tlasInstBase) + j;
            if (at < instances.size() && std::memcmp(&instances[at], &want, sizeof(want)) == 0) continue;
            THREEPP_LOGF(vulkan::kLogScene, Error, "TLAS row check: row %zu of '%s' (entry %zu) is not what its span says", at,
                         sp.mesh->name.c_str(), i);
            break;
        }
    }
    if (rows != instances.size())
        THREEPP_LOGF(vulkan::kLogScene, Error, "TLAS row check: %zu rows in the spans, %zu in the array", rows, instances.size());
}

bool VulkanRenderer::Impl::classifyRayShadow(const float camPos[3]) {
    // No object has ever set a knob: every state is 0 and stays so.
    const uint64_t epoch = Object3D::rayShadowEpoch();
    if (epoch == 0u) return false;
    auto& entries = lastVisibleEntries_;
    const bool spansNew = spansVersion_ != rayShadowSpansVersion_ || entries.size() != rayShadowEntryCount_;
    bool due = spansNew || epoch != rayShadowEpochSeen_ || !rayShadowClassified_;
    if (!due && rayShadowStep_ > 0.f) {
        const float dx = camPos[0] - rayShadowCamPos_[0], dy = camPos[1] - rayShadowCamPos_[1],
                    dz = camPos[2] - rayShadowCamPos_[2];
        due = dx * dx + dy * dy + dz * dz >= rayShadowStep_ * rayShadowStep_;
    }
    bool changed = false;
    // One span's entries for the camera `cam`.
    const auto classify = [&](EntrySpan& sp, const float cam[3]) {
        float across2 = 0.f, up = 0.f;// its largest instance, half its bounds (a stand-in's)
        for (uint32_t j = 0; j < sp.count; ++j) {
            MeshEntry& en = entries[sp.first + j];
            uint8_t s = sp.rayCastBits;
            if (sp.rayShadowDist > 0.f && entryBeyond(en, cam, sp.rayShadowDist)) s |= vulkan::impl::kRayShadowFar;
            if (sp.rayShadowFrom > 0.f)
                s |= entryBeyond(en, cam, sp.rayShadowFrom) ? vulkan::impl::kRayShadowProxy : vulkan::impl::kRayShadowNear;
            if (s & vulkan::impl::kRayStandIn) {
                const float* m = en.worldMatrix.data();
                const float hx = sp.localHalf[0] + sp.swayPad, hz = sp.localHalf[2] + sp.swayPad;
                const auto reach = [&](int axis) {
                    return std::abs(m[axis]) * hx + std::abs(m[axis + 4]) * sp.localHalf[1] + std::abs(m[axis + 8]) * hz;
                };
                const float x = reach(0), z = reach(2);
                across2 = std::max(across2, x * x + z * z);
                up      = std::max(up, reach(1));
            }
            if (s != en.rayShadowState) {
                en.rayShadowState = s;
                markTlasRowDirty(sp.first + j);
                changed = true;
            }
        }
        standInSize_[0] = std::max(standInSize_[0], 2.f * std::sqrt(across2));
        standInSize_[1] = std::max(standInSize_[1], 2.f * up);
    };
    if (!due) {
        // Between steps, only the instances that moved, for the camera the
        // rest were derived for: a slot that takes another tree takes that
        // tree's state the same frame.
        for (auto& sp : entrySpans_)
            if (sp.rayShadowLive && sp.movedThisFrame && !sp.isFree) classify(sp, rayShadowCamPos_);
        return changed;
    }
    THREEPP_CPUPROF("scene.8c_rayShadow");
    float minDist = 0.f;
    standInSize_[0] = standInSize_[1] = 0.f;
    for (auto& sp : entrySpans_) {
        if (sp.isFree || !sp.mesh || sp.count == 0u) continue;
        const MeshEntry& e0 = entries[sp.first];
        if (e0.isOverlay || e0.isParticle) continue;
        // The mesh's own knob, else its nearest ancestor's.
        float dist = 0.f, from = 0.f;
        bool standIn = false;
        std::optional<bool> cast;
        for (const Object3D* o = sp.mesh; o && (dist <= 0.f || from <= 0.f || !standIn || !cast); o = o->parent) {
            if (dist <= 0.f) dist = o->rayShadowDistance();
            if (from <= 0.f) from = o->rayShadowFrom();
            standIn |= o->rayShadowStandIn();
            if (!cast) cast = o->rayCastShadow();
        }
        for (const float d : {dist, from})
            if (d > 0.f && (minDist <= 0.f || d < minDist)) minDist = d;
        sp.rayShadowDist = std::max(dist, 0.f);
        sp.rayShadowFrom = std::max(from, 0.f);
        sp.rayCastBits   = !cast ? 0u : (*cast ? vulkan::impl::kRayCastOn : vulkan::impl::kRayCastOff);
        if (standIn) sp.rayCastBits |= vulkan::impl::kRayStandIn;
        // A span with no knob and no state left from one: nothing to visit.
        const bool live = sp.rayCastBits != 0u || dist > 0.f || from > 0.f;
        if (!live && !sp.rayShadowLive && !spansNew) continue;
        sp.rayShadowLive = live;
        classify(sp, camPos);
    }
    rayShadowEpochSeen_    = epoch;
    rayShadowSpansVersion_ = spansVersion_;
    rayShadowEntryCount_   = entries.size();
    rayShadowStep_         = 0.05f * minDist;
    rayShadowClassified_   = true;
    std::copy(camPos, camPos + 3, rayShadowCamPos_);
    return changed;
}

VkCullModeFlags VulkanRenderer::Impl::cullModeOf(const MaterialDesc& md) {
            switch (md.sideMode) {
                case 0:  return VK_CULL_MODE_BACK_BIT;
                case 1:  return VK_CULL_MODE_FRONT_BIT;
                default: return VK_CULL_MODE_NONE;
            }
        }

void VulkanRenderer::Impl::cacheCullFlags() {
            lastVisibleCullMode_.resize(geomDescsCached_.size());
            for (size_t i = 0; i < geomDescsCached_.size(); ++i)
                lastVisibleCullMode_[i] = cullModeOf(entryMat(i));
        }

void VulkanRenderer::Impl::listCensusNodes(Object3D& scene, CensusNodes& list) {
            // A light's kind, by the casts updateLightsUbo's gather asked of it, in that order: a
            // cast's answer is the dynamic type's, so it is made once per type, as nodeKind does.
            const auto lightKind = [](Light& l) -> CensusLightKind {
                static thread_local std::unordered_map<std::type_index, CensusLightKind> kinds;
                const std::type_index t(typeid(l));
                if (auto it = kinds.find(t); it != kinds.end()) return it->second;
                CensusLightKind k = CensusLightKind::Other;
                if (dynamic_cast<AmbientLight*>(&l)) k = CensusLightKind::Ambient;
                else if (dynamic_cast<HemisphereLight*>(&l)) k = CensusLightKind::Hemisphere;
                else if (dynamic_cast<DirectionalLight*>(&l)) k = CensusLightKind::Directional;
                else if (dynamic_cast<PointLight*>(&l)) k = CensusLightKind::Point;
                else if (dynamic_cast<SpotLight*>(&l)) k = CensusLightKind::Spot;
                else if (dynamic_cast<RectAreaLight*>(&l)) k = CensusLightKind::RectArea;
                kinds.emplace(t, k);
                return k;
            };
            list.nodes.clear();
            // The nodes from the root to the one at hand, each with its place in the list (-1: not
            // listed). One is listed when something below it is.
            std::vector<std::pair<Object3D*, int32_t>> path;
            const auto listPath = [&] {
                int32_t parent = -1;
                for (auto& [o, at] : path) {
                    if (at < 0) {
                        at = static_cast<int32_t>(list.nodes.size());
                        CensusNodes::Node& n = list.nodes.emplace_back();
                        n.obj = o;
                        n.parent = parent;
                    }
                    parent = at;
                }
                return parent;
            };
            auto visit = [&](Object3D& o, bool, bool) {
                path.emplace_back(&o, -1);
                const uint32_t kind = nodeKind(o);
                if (kind & (kNodeLight | kNodeSprite | kNodeSplat)) {
                    CensusNodes::Node& n = list.nodes[static_cast<size_t>(listPath())];
                    if (kind & kNodeLight) {
                        n.light = dynamic_cast<Light*>(&o);
                        n.lightKind = lightKind(*n.light);
                    }
                    if (kind & kNodeSprite) n.sprite = dynamic_cast<Sprite*>(&o);
                    if (kind & kNodeSplat) n.splat = dynamic_cast<SplatCloud*>(&o);
                }
                return false;
            };
            auto leave = [&](Object3D&) { path.pop_back(); };
            static const vulkan::MaterialParts none;// no light, sprite or splat among them
            walkSceneGraph(scene, true, false, none, visit, leave);
        }

const VulkanRenderer::Impl::SceneCensus& VulkanRenderer::Impl::sceneCensus(Object3D& scene) {
            auto& c = sceneCensus_;
            if (c.root == &scene) return c;
            c.root = &scene;
            c.lights.clear();
            c.sprites.clear();
            c.splats.clear();
            CensusNodes* list = nullptr;
            for (CensusNodes& l : censusNodes_)
                if (l.root == &scene) list = &l;
            if (!list) {
                list = &censusNodes_[censusNodesNext_];
                censusNodesNext_ = (censusNodesNext_ + 1u) % static_cast<uint32_t>(censusNodes_.size());
            }
            if (list->root != &scene || list->rootId != scene.id || list->version != scene.structureVersion() || versionsDisabled()) {
                listCensusNodes(scene, *list);
                list->root = &scene;
                list->rootId = scene.id;
                list->version = scene.structureVersion();
            }
            list->shown.resize(list->nodes.size());
            for (size_t k = 0; k < list->nodes.size(); ++k) {
                const CensusNodes::Node& n = list->nodes[k];
                const bool vis = (n.parent < 0 || list->shown[static_cast<size_t>(n.parent)] != 0u) && n.obj->visible;
                list->shown[k] = vis ? 1u : 0u;
                if (vis && n.light && (n.light->layers.mask() & cameraLayers_) != 0u) c.lights.push_back({n.light, n.lightKind});
                if (vis && n.sprite) c.sprites.push_back(n.sprite);
                if (n.splat) c.splats.push_back(n.splat);
            }
            return c;
        }

void VulkanRenderer::Impl::collectWorldSprites(Object3D& scene) {
            lastVisibleSprites_.clear();
            for (Sprite* sp : sceneCensus(scene).sprites) {
                if (sp->screenSpace || !layersShown(*sp, primaryLayers_)) continue;
                auto mat = sp->material();
                if (!mat || !mat->visible) continue;
                auto* mm = dynamic_cast<MaterialWithMap*>(mat.get());
                if (!mm || !mm->map) continue;// untextured world sprites aren't drawn
                WorldSpriteEntry e{};
                std::memcpy(e.world.data(), sp->matrixWorld->elements.data(), 64);
                e.color = {1.f, 1.f, 1.f, 1.f};
                if (auto* mc = dynamic_cast<MaterialWithColor*>(mat.get())) {
                    e.color[0] = mc->color.r;
                    e.color[1] = mc->color.g;
                    e.color[2] = mc->color.b;
                }
                e.color[3] = mat->opacity;
                if (auto* mr = dynamic_cast<MaterialWithRotation*>(mat.get())) {
                    e.rotation = mr->rotation;
                }
                e.center = sp->center;
                e.tex = mm->map.get();
                lastVisibleSprites_.push_back(e);
            }
        }

void VulkanRenderer::Impl::collectSplatClouds(Object3D& scene, Camera& camera) {
            lastVisibleSplats_.clear();
            if (!splat_) return;

            camera.updateWorldMatrix(true, false);

            // Everything the pass needs from the camera. The projection stays
            // in threepp's GL convention (NDC z in [-1,1], y up): the splat
            // pass does its own NDC -> pixel mapping, so it never wants the
            // reverse-Z form — except for linearizing the G-buffer depth,
            // which is the one thing that WAS written with it.
            std::memcpy(splatParams_.view, camera.matrixWorldInverse.elements.data(), 64);
            std::memcpy(splatParams_.proj, camera.projectionMatrix.elements.data(), 64);
            std::memcpy(splatParams_.camWorld, camera.matrixWorld->elements.data(), 64);
            const Matrix4 projRev = reverseZVk(camera.projectionMatrix);
            std::memcpy(splatProjRevZ_, projRev.elements.data(), 64);
            Matrix4 projInv;
            projInv.copy(projRev).invert();
            std::memcpy(splatParams_.projInverse, projInv.elements.data(), 64);

            const auto& cw = camera.matrixWorld->elements;
            splatParams_.camPos[0] = cw[12];
            splatParams_.camPos[1] = cw[13];
            splatParams_.camPos[2] = cw[14];
            // Camera forward is -Z of its world matrix (threepp convention).
            splatParams_.camFwd[0] = -cw[8];
            splatParams_.camFwd[1] = -cw[9];
            splatParams_.camFwd[2] = -cw[10];
            splatParams_.orthographic = camera.is<OrthographicCamera>();
            splatParams_.depthTest    = true;
            if (auto* pc = dynamic_cast<PerspectiveCamera*>(&camera)) {
                splatParams_.nearPlane = pc->nearPlane;
            } else if (auto* oc = dynamic_cast<OrthographicCamera*>(&camera)) {
                splatParams_.nearPlane = oc->nearPlane;
            }

            // Every cloud, hidden ones too: a hidden cloud must be COLLECTED
            // so the pass can PARK it (keep its GPU buffers) rather than age
            // it out — the difference between a visibility toggle costing
            // nothing and costing a seconds-long re-upload each way.
            lastParkedSplats_.clear();
            for (SplatCloud* sc : sceneCensus(scene).splats) {
                if (sc->splatCount() == 0) continue;
                auto mat = sc->material();
                bool effectiveVisible = !(mat && !mat->visible) && layersShown(*sc, cameraLayers_);
                for (Object3D* n = sc; effectiveVisible && n; n = n->parent)
                    if (!n->visible) effectiveVisible = false;
                if (!effectiveVisible) {
                    lastParkedSplats_.push_back(sc);
                    continue;
                }

                vulkan::SplatPass::CloudEntry e{};
                e.cloud = sc;
                e.debugNonFinite = sc->debugNonFinite();
                e.pointMix       = sc->pointMix();
                e.pointSigma     = sc->pointSigmaPixels();
                std::memcpy(e.model, sc->matrixWorld->elements.data(), 64);

                // What the app asked to draw this frame (SplatCloud::
                // setSubmitRanges); empty is the whole cloud.
                e.ranges = sc->submitRanges();
                // With a table of levels the ranges are a choice for the
                // primary camera, and the other views draw the finest level.
                if (const auto& table = sc->lodTable(); table.empty()) {
                    e.viewRanges = e.ranges;
                } else {
                    const auto& finest = table.levels.front();
                    e.viewRanges = {{static_cast<uint32_t>(finest.base), static_cast<uint32_t>(finest.count)}};
                }

                // p1 / p99 of the view distances, from a fixed-stride sample —
                // the same estimator, the same sample size and the same
                // percentiles the GL path uses (SplatCloud.cpp's SORT_CLAMP_*),
                // because the tail-band doctrine only works if both ends of it
                // agree on where the content interval is. A stride sample is
                // exact-repeatable (no RNG, no state), and 8192 depths pin a
                // 1st percentile far more tightly than a sort key needs.
                //
                // Only the interval comes from here; the exact min/max come
                // from the projection pass's atomics on the GPU, so a splat
                // outside the sample still lands in a monotone tail bucket
                // instead of collapsing onto the end.
                Matrix4 modelView;
                modelView.multiplyMatrices(camera.matrixWorldInverse, *sc->matrixWorld);
                const auto& mv = modelView.elements;

                const auto& means = sc->data().means;
                const size_t n = means.size();
                constexpr size_t kSampleTarget = 8192;// == SORT_SAMPLE_TARGET
                const size_t stride = std::max<size_t>(1, n / kSampleTarget);
                std::vector<float> sample;
                sample.reserve(n / stride + 1);
                for (size_t i = 0; i < n; i += stride) {
                    const auto& m = means[i];
                    // View distance is positive in front of the camera; GL view
                    // space looks down -z, so it is the negated z row.
                    const float d = -(mv[2] * m.x + mv[6] * m.y + mv[10] * m.z + mv[14]);
                    if (std::isfinite(d) && d > 0.f) sample.push_back(d);
                }
                if (sample.size() >= 3) {
                    const auto last   = sample.size() - 1;
                    const auto loRank = static_cast<size_t>(0.01f * static_cast<float>(last));
                    const auto hiRank = static_cast<size_t>(0.99f * static_cast<float>(last));
                    std::nth_element(sample.begin(),
                                     sample.begin() + static_cast<std::ptrdiff_t>(loRank),
                                     sample.end());
                    e.pLo = sample[loRank];
                    std::nth_element(sample.begin() + static_cast<std::ptrdiff_t>(loRank) + 1,
                                     sample.begin() + static_cast<std::ptrdiff_t>(hiRank),
                                     sample.end());
                    e.pHi = sample[hiRank];
                    // A little air on each end so the p1/p99 splats themselves
                    // are not sitting in the tail bands (SORT_CLAMP_MARGIN).
                    const float mid  = 0.5f * (e.pLo + e.pHi);
                    const float half = 0.5f * (e.pHi - e.pLo) * 1.02f;
                    e.pLo = mid - half;
                    e.pHi = mid + half;
                } else if (!sample.empty()) {
                    e.pLo = sample.front();
                    e.pHi = sample.back();
                }

                lastVisibleSplats_.push_back(e);
            }

            // The CURRENT env view, every frame: resize() also hands it over,
            // but resize() runs on swapchain lifecycle and the environment can
            // be rebuilt between resizes — the pass would then write the DEAD
            // view into fresh descriptor sets at the next cloud upload.
            splat_->setEnvironment(envImage.view, envImage.sampler, envImage.mipLevels);
            splat_->syncClouds(lastVisibleSplats_, lastParkedSplats_);

            // ── Overlay occlusion latch ────────────────────────────────────
            // The post-resolve overlay (wireframe, lines, world sprites,
            // particle billboards) is depth-tested against a buffer the splat
            // compositor never writes, so a cloud in front of an overlay does
            // not hide it. recordSplatStampDraw fixes that by stamping
            // the depth AOV into that buffer — which means the AOV has to
            // EXIST the moment a scene holds both, whether or not the app ever
            // asked for it.
            //
            // Here rather than in the recorder because turning it on
            // reallocates the render-extent resources (the AOV image is 1x1
            // while off), and this runs before renderFrame in the same
            // render() call — so the pending-realloc gate beginDeferredFrame
            // already owns applies it to THIS frame, at the point where the
            // device is idled. Sticky: see splatOverlayDepth_.
            //
            // How to OBSERVE it, because the obvious way used to lie: reading
            // the SplatDepth AOV back. The latch leaves splatDepthMode_ at Off
            // (it wants the image, not the app's statistic), and both readback
            // paths gated on splatDepthAov() — mode != Off — rather than on
            // splatDepthAovAllocated(). So a scene where this latch HAD fired
            // and the stamp WAS occluding overlays still reported "splat_depth:
            // not allocated", which reads as "the latch never fired". Fixed at
            // both gates.
            if (!splatOverlayDepth_ && !lastVisibleSplats_.empty() && sceneHasOverlayContent()) {
                splatOverlayDepth_ = true;
                primaryView().rasterGbufs[0].width = 0;// force the image rebuild
                if (frameState_ != FrameState::Idle) {
                    pendingRenderScaleRealloc_ = true;
                } else {
                    vkDeviceWaitIdle(ctx->device());
                    reallocateRenderExtentResources();
                }
            }
        }


void VulkanRenderer::Impl::setGeomInstanceColor(GeometryDesc& gd, const MeshEntry& en) {
            gd.instanceColor[0] = gd.instanceColor[1] = gd.instanceColor[2] = 1.0f;
            if (!en.isInstanced) return;
            const auto* attr = static_cast<const InstancedMesh*>(en.mesh)->instanceColor();
            if (!attr) return;
            const auto& a = attr->array();
            const size_t o = static_cast<size_t>(en.instanceIndex) * 3u;
            if (o + 3u > a.size()) return;
            gd.instanceColor[0] = a[o];
            gd.instanceColor[1] = a[o + 1];
            gd.instanceColor[2] = a[o + 2];
        }

void VulkanRenderer::Impl::matTableReset() {
            matTable_.assign(1, MaterialDesc{});
            shadeClasses_ = 0u;
            matTableKeys_.assign(1, MatTableKey{});
            matTableRefs_.assign(1, 0u);
            matTableMats_.assign(1, {});
            matTableViews_.assign(1, {});
            matTableTouched_.clear();
            matTableWatchAll_ = true;// the rebuild refills the table: every watch is checked
            matTableStamp_.assign(1, 0u);
            matTableDormant_.clear();
            matTableDormantSeq_.assign(1, 0u);
            matTableIndex_.clear();
            matTableBeginPass();
        }

uint32_t VulkanRenderer::Impl::matTableSlot(const Material* mat, const MaterialDesc& md, const Mesh& owner) {
            MatTableKey key;
            key.mat = mat;
            key.matId = mat ? mat->id : 0u;
            // Derived already this pass (the memo is dropped with the pass, and
            // matTableAcquire never reclaims the record it names).
            if (matTableMemoSlot_ != 0u && key == matTableMemoKey_) return matTableMemoSlot_;
            const auto it = matTableIndex_.find(key);
            uint32_t s = 0u;
            if (it != matTableIndex_.end()) {
                s = it->second;
            } else {
                s = matTableAcquire(key);
                if (auto held = owner.material(); held.get() == mat) matTableMats_[s] = held;
                if (const auto vit = builtViews_.find(key); vit != builtViews_.end()) matTableViews_[s] = vit->second;
            }
            if (matTableStamp_[s] != matTableEpoch_) {
                matTableStamp_[s] = matTableEpoch_;
                // Bytes, not fields: the record is what the GPU reads, and a
                // record a pass leaves as it was costs no upload.
                if (std::memcmp(&matTable_[s], &md, sizeof(MaterialDesc)) != 0) {
                    matTable_[s] = md;
                    markMatDescsDirty(s);
                }
            }
            matTableMemoKey_ = key;
            matTableMemoSlot_ = s;
            return s;
        }

uint32_t VulkanRenderer::Impl::matTableAcquire(const MatTableKey& key) {
            if (!matTableBuilding_ && matTable_.size() >= matTableCapacity_) {
                while (!matTableDormant_.empty()) {
                    const auto [s, seq] = matTableDormant_.front();
                    matTableDormant_.pop_front();
                    if (matTableRefs_[s] != 0u || matTableDormantSeq_[s] != seq ||
                        matTableStamp_[s] == matTableEpoch_ || s == matTableMemoSlot_)
                        continue;
                    matTableIndex_.erase(matTableKeys_[s]);
                    matTableKeys_[s] = key;
                    matTableMats_[s].reset();
                    matTableViews_[s] = MaterialViews{};
                    matTable_[s] = MaterialDesc{};
                    matTableIndex_.emplace(key, s);
                    return s;
                }
                matTableGrow(std::max<uint32_t>(matTableCapacity_ * 2u, 256u));
            }
            const auto s = static_cast<uint32_t>(matTable_.size());
            matTable_.push_back(MaterialDesc{});
            matTableKeys_.push_back(key);
            matTableRefs_.push_back(0u);
            matTableMats_.emplace_back();
            matTableViews_.emplace_back();
            matTableStamp_.push_back(0u);
            matTableDormantSeq_.push_back(0u);
            matTableIndex_.emplace(key, s);
            return s;
        }

void VulkanRenderer::Impl::matTableUnref(uint32_t idx) {
            if (idx == 0u || idx >= matTableRefs_.size() || matTableRefs_[idx] == 0u) return;
            if (--matTableRefs_[idx] != 0u) return;
            matTableTouched_.push_back(matTableKeys_[idx]);// leaves the live-edit watch
            // No entry names it any more: dormant, kept for its key's return.
            matTableDormant_.emplace_back(idx, ++matTableDormantSeq_[idx]);
        }

void VulkanRenderer::Impl::matTableGrow(uint32_t capacity) {
            THREEPP_CPUPROF("scene.8d_matTableGrow");
            // growSlotPool's model: the frames in flight keep the old buffers
            // (retired with this frame's serial), every slot gets a new one
            // holding the whole host table, and each frame's descriptor sets
            // are rewritten after its own fence.
            matTableCapacity_ = capacity;
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                retire(std::move(materialDescsBuffers[f]));
                uploadDescBuffer(materialDescsBuffers[f], matTable_, matTableCapacity_);
            }
            for (auto& d : matDescsDirty_) d.clear();
            deferredDescDirty_.fill(true);
            for (auto& v : views_) {
                v->rasterMatTexValid_.fill(0);
                v->shadowMatTexValid_.fill(0);
            }
        }

uint32_t VulkanRenderer::Impl::packLodFade(float fade, bool complement) {
            // The complement side is cut at 1 - fade, so the plain f and the
            // complement 1 - f of one crossfade land on the same cut and the
            // shader's below / at-or-above split partitions the pixels.
            if (!(fade < 1.f)) return 0u;// NaN too, as Mesh::setFade reads it
            const float share = complement ? 1.f - fade : fade;
            const float c = std::clamp(share, 0.f, 1.f);
            const auto cut = static_cast<uint32_t>(std::lround(c * float(kLodFadeSteps)));
            // Fully drawn reads as no fade at all: the shader's zero test.
            if (complement ? cut == 0u : cut >= kLodFadeSteps) return 0u;
            return kLodFadeActive | (complement ? kLodFadeComplement : 0u) | (cut << kLodFadeCutShift);
        }

VulkanRenderer::Impl::LodFadeChange VulkanRenderer::Impl::refreshLodFades(bool all) {
            LodFadeChange out;
            const auto& entries = lastVisibleEntries_;
            // A structural rebuild renumbers the entries: start from "no fade"
            // rather than compare against another entry's word.
            if (all || entryLodFade_.size() != entries.size()) {
                entryLodFade_.assign(entries.size(), 0u);
                entryFadePair_.assign(entries.size(), kFadePairNone);
                all = true;
                ++lodFadeVersion_;
                markLodFadeWhole();
            }
            for (auto& sp : entrySpans_) {
                if (!sp.mesh || sp.count == 0u) continue;
                const FloatBufferAttribute* attr = sp.inst ? sp.inst->instanceFade() : nullptr;
                const unsigned int ver = attr ? attr->version : ~0u;
                const float meshFade = sp.mesh->fade();
                const bool meshComp = sp.mesh->fadeComplement();
                if (!all && sp.fadeKnown && attr == sp.fadeAttr && ver == sp.fadeVersion &&
                    meshFade == sp.meshFade && meshComp == sp.meshFadeComplement)
                    continue;
                // Only the rows the fade edits since the last pack wrote, when
                // the mesh recorded them all (InstancedMesh::fadeRowsSince) and
                // nothing else about the span's fades changed: the rest of its
                // words are as they were.
                InstancedMesh::RowEdits ed;
                const bool ranged = !all && sp.fadeKnown && attr && attr == sp.fadeAttr && sp.inst &&
                                    meshFade == sp.meshFade && meshComp == sp.meshFadeComplement &&
                                    sp.inst->fadeRowsSince(sp.fadeVersion, ed);
                const uint32_t j0 = ranged ? std::min(ed.lo, sp.count) : 0u;
                const uint32_t j1 = ranged ? std::min(ed.hi, sp.count) : sp.count;
                if (all || !sp.fadeKnown) sp.laidOutSerial = sceneBuildSerial_;
                sp.fadeKnown = true;
                sp.fadeAttr = attr;
                sp.fadeVersion = ver;
                sp.meshFade = meshFade;
                sp.meshFadeComplement = meshComp;
                // Overlays, sprites and particle fields are not G-buffer meshes:
                // no dither reaches them, so nothing may hide them from rays.
                const MeshEntry& e0 = entries[sp.first];
                const bool eligible = !(e0.isOverlay || e0.isParticle || e0.isParticleField);
                const uint32_t meshWord = eligible ? packLodFade(meshFade, meshComp) : 0u;
                const std::vector<float>* fa = (attr && eligible) ? &attr->array() : nullptr;
                bool spanChanged = false;
                uint32_t nonZero = ranged ? sp.fadeNonZero : 0u;
                for (uint32_t j = j0; j < j1; ++j) {
                    const size_t i = size_t(sp.first) + j;
                    uint32_t w = meshWord;
                    if (fa) {
                        THREEPP_ASSERT(entries[i].instanceIndex == j);// a span's rows are its mesh's instances, in order
                        const size_t o = size_t(j) * 2u;
                        uint64_t pair = kFadePairNone;
                        if (o + 2u <= fa->size()) std::memcpy(&pair, fa->data() + o, sizeof(pair));
                        if (ranged && pair != kFadePairNone && pair == entryFadePair_[i]) continue;
                        entryFadePair_[i] = pair;
                        w = o + 2u <= fa->size() ? packLodFade((*fa)[o], (*fa)[o + 1] != 0.f) : 0u;
                    } else {
                        entryFadePair_[i] = kFadePairNone;
                    }
                    const uint32_t was = entryLodFade_[i];
                    if (ranged) nonZero -= was != 0u ? 1u : 0u;
                    nonZero += w != 0u ? 1u : 0u;
                    if (w != was) {
                        out.words = true;
                        spanChanged = true;
                        const bool flips = lodFadeCasts(w) != lodFadeCasts(was);
                        out.casters |= flips;
                        if (flips || ((sp.rayCastBits & vulkan::impl::kRayStandIn) && lodFadeGoesOut(w) != lodFadeGoesOut(was))) {
                            out.masks = true;
                            markTlasRowDirty(i);
                        }
                        entryLodFade_[i] = w;
                        markDrawRowFlags(i);
                    }
                }
                sp.fadeNonZero = nonZero;
                sp.fadeAny = nonZero != 0u;
                if (spanChanged) {
                    if (ranged) markLodFadeDirty(sp.first + j0, j1 - j0);
                    else markLodFadeDirty(sp.first, sp.count);
                }
            }
            if (out.casters) ++lodFadeCastEpoch_;
            if (out.words) ++lodFadeVersion_;
            return out;
        }

VulkanRenderer::Impl::MaterialViews VulkanRenderer::Impl::materialViewsOf(const Material& mat) {
            MaterialViews v;
            v.col = dynamic_cast<const MaterialWithColor*>(&mat);
            v.map = dynamic_cast<const MaterialWithMap*>(&mat);
            v.rough = dynamic_cast<const MaterialWithRoughness*>(&mat);
            v.metal = dynamic_cast<const MaterialWithMetalness*>(&mat);
            v.emis = dynamic_cast<const MaterialWithEmissive*>(&mat);
            v.normal = dynamic_cast<const MaterialWithNormalMap*>(&mat);
            v.trans = dynamic_cast<const MaterialWithTransmission*>(&mat);
            v.coat = dynamic_cast<const MaterialWithClearcoat*>(&mat);
            v.atten = dynamic_cast<const MaterialWithAttenuation*>(&mat);
            v.env = dynamic_cast<const MaterialWithEnvMap*>(&mat);
            v.standard = dynamic_cast<const MeshStandardMaterial*>(&mat);
            v.ao = dynamic_cast<const MaterialWithAoMap*>(&mat);
            v.thick = dynamic_cast<const MaterialWithThickness*>(&mat);
            v.detail = dynamic_cast<const MaterialWithDetailMap*>(&mat);
            v.terrain = dynamic_cast<const MaterialWithTerrainMaps*>(&mat);
            v.spec = dynamic_cast<const MaterialWithPbrSpecular*>(&mat);
            v.transl = dynamic_cast<const MaterialWithTranslucency*>(&mat);
            v.hair = dynamic_cast<const MaterialWithHair*>(&mat);
            v.skin = dynamic_cast<const MaterialWithSkin*>(&mat);
            v.sheen = dynamic_cast<const MaterialWithSheen*>(&mat);
            v.irid = dynamic_cast<const MaterialWithIridescence*>(&mat);
            v.disp = dynamic_cast<const MaterialWithDisplacementMap*>(&mat);
            v.alpha = dynamic_cast<const MaterialWithAlphaMap*>(&mat);
            v.basic = dynamic_cast<const MeshBasicMaterial*>(&mat) != nullptr;
            v.taken = true;
            return v;
        }

VulkanRenderer::Impl::MaterialDesc VulkanRenderer::Impl::materialFromMesh(const Mesh& m) {
            const auto mat = m.material();
            return mat ? materialDescOf(mat.get(), materialViewsOf(*mat)) : materialDescOf(nullptr, MaterialViews{});
        }

VulkanRenderer::Impl::MaterialDesc VulkanRenderer::Impl::materialDescOf(const Material* mat, const MaterialViews& v) {
            // The defaults, built once: the record is 600-odd bytes, and the
            // live-edit poll derives one per watched material per frame.
            static const MaterialDesc kDefaults = [] {
                MaterialDesc d{};
                d.albedo[0] = d.albedo[1] = d.albedo[2] = 0.8f;
                d.roughness = 0.5f;
                d.metalness = 0.0f;
                d.emissive[0] = d.emissive[1] = d.emissive[2] = 0.0f;
                d.emissiveIntensity = 1.0f;
                d.albedoTexIndex = -1;
                d.roughnessTexIndex = -1;
                d.metalnessTexIndex = -1;
                d.normalTexIndex = -1;
                d.normalScale[0] = 1.0f;
                d.normalScale[1] = 1.0f;
                d.alphaCutoff = 0.0f;// disabled by default (0 = no alpha test)
                d.transmission = 0.0f;// opaque by default
                d.ior          = 1.5f;// glass-typical default; only consulted when transmission > 0
                d.transmissionTexIndex = -1;
                d.clearcoat = 0.0f;// no coat by default; lobe is skipped when clearcoat == 0
                d.clearcoatRoughness = 0.0f;
                d.clearcoatTexIndex = -1;
                d.clearcoatRoughnessTexIndex = -1;
                d.attenuationColor[0] = d.attenuationColor[1] = d.attenuationColor[2] = 1.0f;
                d.attenuationDistance = 0.0f;
                d.scatterColor[0] = d.scatterColor[1] = d.scatterColor[2] = 0.0f;
                d.scatterDistance = 0.0f;// 0 = in-scatter off; shader keeps the old path
                d.emissiveTexIndex = -1;
                d.specularIntensity = 1.0f;
                d.specularColor[0] = d.specularColor[1] = d.specularColor[2] = 1.0f;
                d.sheenColor[0] = d.sheenColor[1] = d.sheenColor[2] = 0.0f;
                d.sheenRoughness = 0.0f;
                d.iridescence = 0.0f;             // off by default; lobe is skipped when iridescence == 0
                d.iridescenceIOR = 1.3f;
                d.iridescenceThicknessNm = 400.0f;
                d.thickness = 0.0f;               // the volume under a transmissive surface (MaterialWithThickness)
                d.thinWalled = 1;                 // derived from thickness below: 1 = a sheet seen straight through
                d.occlusionTexIndex = -1;
                d.detailTexIndex = -1;
                d.detailRepeat = 0.f;
                d.detailStrength = 0.f;
                d.detailNormalTexIndex = -1;
                d.detailNormalScale = 1.f;
                d.detailRoughStrength = 0.f;
                d.ripples = 0.f;
                d.flow = 0.f;// running water off (MeshStandardMaterial::flow)
                d.flowTile = 1.f;
                d.flowPeriod = 1.f;
                d.flowTime = 0.f;
                d.flowFoam = 0.f;
                d.flowFoamAlbedo = 0.f;
                d.terrainWeightTexIndex = -1;
                d.terrainNormalTexIndex = -1;
                d.terrainBandStrength = 0.f;
                d.terrainNormalScale = 1.f;
                d.terrainRoughStrength = 0.f;
                d.terrainHeightBlend = 0.f;
                d.envMapIntensity = 1.f;// unscaled IBL: what every material that never sets it carries
                d.aoMapIntensity = 1.f;
                for (int bi = 0; bi < 4; ++bi) {
                    d.terrainBandAlbedoTex[bi] = -1;
                    d.terrainBandNormalTex[bi] = -1;
                    d.terrainBandRepeat[bi] = 1.f;
                    d.terrainBandRough[bi] = 0.9f;
                }
                std::fill(std::begin(d.terrainBandFarTint), std::end(d.terrainBandFarTint), 1.f);
                d.terrainFarStart = 0.f;
                d.terrainFarInvRange = 0.f;// no far tint
                d.translucency = 0.f;             // off by default; deferred sun/ambient translucency term is skipped when 0
                d.translucencyColor[0] = d.translucencyColor[1] = d.translucencyColor[2] = 1.0f;
                d.hair = 0.f;                     // not hair: every hair branch in the shaders is skipped
                d.skin = 0.f;                     // not skin: every skin branch in the shaders is skipped
                d.skinScatter = 1.f;
                d.unfogged = 0.f;                 // fogged, as Material::fog defaults to
                d.alphaTexIndex = -1;
                static constexpr float kIdent[9] = {1,0,0, 0,1,0, 0,0,1};
                std::copy(kIdent, kIdent+9, d.uvTransform);
                std::copy(kIdent, kIdent+9, d.uvTransformNormal);
                std::copy(kIdent, kIdent+9, d.uvTransformRoughMetal);
                std::copy(kIdent, kIdent+9, d.uvTransformEmissive);
                std::copy(kIdent, kIdent+9, d.uvTransformOcclusion);
                std::copy(kIdent, kIdent+9, d.uvTransformClearcoat);
                std::copy(kIdent, kIdent+9, d.uvTransformClearcoatRough);
                std::copy(kIdent, kIdent+9, d.uvTransformTransmission);
                std::copy(kIdent, kIdent+9, d.uvTransformAlpha);
                return d;
            }();
            // ior of a surface that is NOT refractive at all (flat alpha blend,
            // additive glow). Shader twin: isFlatAlphaBlend().
            constexpr float kFlatBlendIor = 0.0f;
            MaterialDesc d = kDefaults;
            if (!mat) return d;
            d.alphaCutoff = mat->alphaTest;
            if (auto* col = v.col) {
                d.albedo[0] = col->color.r;
                d.albedo[1] = col->color.g;
                d.albedo[2] = col->color.b;
            }
            if (auto* rg = v.rough) {
                d.roughness = rg->roughness;
            }
            if (auto* mt = v.metal) {
                d.metalness = mt->metalness;
            }
            if (auto* em = v.emis) {
                d.emissive[0] = em->emissive.r;
                d.emissive[1] = em->emissive.g;
                d.emissive[2] = em->emissive.b;
                d.emissiveIntensity = em->emissiveIntensity;
            }
            if (auto* nm = v.normal) {
                // The shaders lean +y the way v grows, which is up the picture only where its
                // rows were stored bottom-up (Texture::flipY; GLMaterials does the same).
                const bool topDown = nm->normalMap && !nm->normalMap->flipY;
                d.normalScale[0]   = nm->normalScale.x;
                d.normalScale[1]   = topDown ? -nm->normalScale.y : nm->normalScale.y;
            }
            if (auto* tr = v.trans) {
                d.transmission = tr->transmission;
                d.ior          = std::max(1.0f, tr->ior);
                // glTF permits transmission + alphaMode BLEND together; alpha
                // is COVERAGE, independent of the transmission tint, and the
                // spec composite is α·glassResult + (1−α)·background. Smoked
                // car windows ship exactly this pattern (BLACK baseColor as
                // the tint + low alpha): taking the tint alone renders them
                // opaque-black in both render modes, while GL — which ignores
                // the transmission extension and plain alpha-blends — shows
                // the background through. Fold the coverage into BOTH knobs
                // the deferred glass path consumes. It composites
                //   (1−t)·diffuse + t·tint·behind,
                // and the spec composite of the same glass under coverage α is
                //   α(1−t)·diffuse + (α·t·tint + (1−α))·behind,
                // so t' = 1 − α(1−t) and tint' = (α·t·tint + 1−α)/t' reproduce
                // it exactly for the dominant straight-through path, with no
                // second blend pass in either pipeline. (Folding the tint alone
                // left the opaque diffuse term at its full 1−t weight: a
                // jelly cube with t=0.59, α=0.41 shaded 41% solid green over
                // a 35% background instead of 17% over 59%, and the skeleton
                // inside all but vanished.)
                if (d.transmission > 0.0f && d.transmission <= 1.0f && mat->transparent && mat->opacity < 1.0f) {
                    const float a  = std::clamp(mat->opacity, 0.0f, 1.0f);
                    const float t  = d.transmission;
                    const float tp = 1.0f - a * (1.0f - t);
                    for (float& c : d.albedo) {
                        c = (a * t * c + (1.0f - a)) / tp;
                    }
                    d.transmission = tp;
                }
            }
            // Additive-blend effects (muzzle flashes, sparks, energy glows): the
            // surface GLOWS over the scene rather than occluding/refracting it.
            // Deferred sentinel: transmission > 1 (= 1 + strength) → "add, don't
            // mix". Ray-query-safe: transmission>1 reads as full stochastic
            // pass-through (effectively invisible to the hit test), which is
            // correct since additive blending has no physical analogue.
            if (mat->blending == Blending::Additive && d.transmission == 0.0f) {
                d.transmission = 1.0f + std::clamp(mat->opacity, 0.0f, 1.0f);
                d.ior          = kFlatBlendIor;
            }
            // Alpha-blend transparency (transparent=true, opacity<1) has no
            // physical analogue in a ray tracer, so treat it as pass-through:
            // (1-opacity) of what is behind, straight on, no Fresnel split.
            // Deferred reads ior == 0 as the "flat alpha blend" marker (see
            // isFlatAlphaBlend in the shade). It was ior = 1, which is a value a
            // real material can have: KHR_materials_ior 1.0 with transmission 1
            // (the front of the glTF sample SunglassesKhronos lenses) was read as
            // "alpha blend at opacity 0" and drawn invisible, tint and all. A real
            // ior is clamped to >= 1 above, so 0 cannot collide.
            if (d.transmission == 0.0f && mat->transparent && mat->opacity < 1.0f) {
                d.transmission = 1.0f - mat->opacity;
                d.ior          = kFlatBlendIor;
            }
            // BLEND mode with texture alpha (alphaMode=BLEND, opacity=1.0):
            // alphaCutoff=-1.0 sentinel triggers per-texel stochastic blend in
            // the deferred shade's ray-query hit handling using the map's
            // alpha channel and the alphaMap's green.
            //
            // DECAL refinement (-2.0): transparent + depthWrite=false +
            // polygonOffset is the decal authoring signature (DecalGeometry
            // scorch splats etc.). The gbuffer raster routes these to a
            // dedicated pipeline that alpha-blends ONLY the albedo attachment
            // over the receiving surface (normal/ids/motion/depth untouched) —
            // a deterministic lerp matching GL's forward blend, instead of the
            // stochastic screen-door whose per-frame id flicker defeats the
            // temporal accumulator and lets the denoiser dilate the splat.
            // Every shader-side blend test is a sign test (alphaCutoff < 0),
            // so -2 inherits all -1 semantics (no shadow cast, stochastic
            // pass-through in the ray-query hit handling) automatically.
            if (mat->transparent && d.alphaCutoff == 0.0f) {
                if (d.transmission == 0.0f) {
                    d.alphaCutoff = (!mat->depthWrite && mat->polygonOffset) ? -2.0f : -1.0f;
                } else if ((v.map && v.map->map) || (v.alpha && v.alpha->alphaMap)) {
                    // BLEND with BOTH a flat opacity/transmission (handled above)
                    // AND a texture: the texel alpha is still the surface's
                    // coverage (a ground-fog card = opacity 0.87 over a soft
                    // alpha mask). Without the marker the raster wrote the
                    // whole quad opaque and only the flat term blended, so
                    // every such card rendered as a solid plate. Plain -1
                    // (never the decal -2): the decal pipeline blends albedo
                    // only and would drop the flat term.
                    d.alphaCutoff = -1.0f;
                }
            }
            if (auto* cc = v.coat) {
                d.clearcoat = cc->clearcoat;
                d.clearcoatRoughness = cc->clearcoatRoughness;
            }
            if (auto* att = v.atten) {
                d.attenuationColor[0] = att->attenuationColor.r;
                d.attenuationColor[1] = att->attenuationColor.g;
                d.attenuationColor[2] = att->attenuationColor.b;
                d.attenuationDistance = att->attenuationDistance;
                d.scatterColor[0] = att->scatterColor.r;
                d.scatterColor[1] = att->scatterColor.g;
                d.scatterColor[2] = att->scatterColor.b;
                // Negative would make sigma_s negative (radiance sink); clamp.
                d.scatterDistance = std::max(0.0f, att->scatterDistance);
            }
            if (auto* em = v.env) {
                // The deferred path has no per-material env MAP — one scene
                // environment lights everything — so only the INTENSITY is
                // meaningful here, and only where this material is the primary
                // surface. Negative values would flip the sign of a radiance,
                // so the knob is clamped at zero and left open above 1.
                d.envMapIntensity = std::max(0.f, em->envMapIntensity);
            }
            if (auto* st = v.standard) {
                d.ripples = std::max(0.f, st->ripples);
                if (st->flow > 0.f) {
                    d.flow = st->flow;
                    d.flowTile = std::max(st->flowTile, 1e-3f);
                    d.flowPeriod = std::max(st->flowPeriod, 0.05f);
                    d.flowTime = st->flowTime;
                    d.flowFoam = std::clamp(st->flowFoam, 0.f, 1.f);
                    d.flowFoamAlbedo = std::clamp(st->flowFoamAlbedo, 0.f, 1.f);
                }
            }
            if (auto* ao = v.ao) {
                // The index is bound at the texture-index fill sites
                // (occlusionTexOf). Negative would brighten the indirect light
                // through the map; above 1 deepens it, as in three.js.
                d.aoMapIntensity = std::max(0.f, ao->aoMapIntensity);
            }
            if (auto* th = v.thick) {
                d.thickness  = std::max(0.0f, th->thickness);
                // three.js and glTF (KHR_materials_volume): no thickness = thin-
                // walled, a window or a lens seen straight through; a thickness =
                // the mesh bounds a volume that refracts in and out. The shaders
                // trace the mesh for the volume's depth, so they only need which.
                d.thinWalled = d.thickness > 0.0f ? 0 : 1;
            }
            if (auto* dm = v.detail) {
                // texIndex stays -1 here; the texture-index fill sites bind it
                // (detailTexOf gates on detailMap && strength > 0).
                d.detailRepeat        = dm->detailRepeat;
                d.detailStrength      = std::clamp(dm->detailStrength, 0.f, 1.f);
                d.detailNormalScale   = dm->detailNormalScale;
                d.detailRoughStrength = std::clamp(dm->detailRoughStrength, 0.f, 1.f);
            }
            if (auto* tm = v.terrain) {
                // Indices stay -1 here; the texture-index fill sites bind them
                // (terrainWeightTexOf gates on the weight map + a band set).
                d.terrainBandStrength  = std::clamp(tm->terrainBandStrength, 0.f, 1.f);
                d.terrainNormalScale   = tm->terrainBandNormalScale;
                d.terrainRoughStrength = std::clamp(tm->terrainBandRoughStrength, 0.f, 1.f);
                d.terrainHeightBlend   = std::max(tm->terrainHeightBlend, 0.f);
                for (int bi = 0; bi < 4; ++bi) {
                    d.terrainBandRepeat[bi] = tm->terrainBandRepeat[static_cast<size_t>(bi)];
                    d.terrainBandRough[bi]  = tm->terrainBandRoughness[static_cast<size_t>(bi)];
                }
                // The far tint: an end at or before the start is off.
                if (const float farStart = std::max(tm->terrainFarStart, 0.f); tm->terrainFarEnd > farStart) {
                    for (int bi = 0; bi < 4; ++bi) {
                        const Color& c = tm->terrainBandFarTint[static_cast<size_t>(bi)];
                        d.terrainBandFarTint[bi * 3 + 0] = std::max(c.r, 0.f);
                        d.terrainBandFarTint[bi * 3 + 1] = std::max(c.g, 0.f);
                        d.terrainBandFarTint[bi * 3 + 2] = std::max(c.b, 0.f);
                    }
                    d.terrainFarStart    = farStart;
                    d.terrainFarInvRange = 1.f / (tm->terrainFarEnd - farStart);
                }
            }
            if (auto* sp = v.spec) {
                d.specularIntensity   = sp->specularIntensity;
                d.specularColor[0]    = sp->specularColor.r;
                d.specularColor[1]    = sp->specularColor.g;
                d.specularColor[2]    = sp->specularColor.b;
            }
            if (auto* tl = v.transl) {
                d.translucency         = std::clamp(tl->translucency, 0.f, 1.f);
                d.translucencyColor[0] = tl->translucencyColor.r;
                d.translucencyColor[1] = tl->translucencyColor.g;
                d.translucencyColor[2] = tl->translucencyColor.b;
            }
            if (auto* hr = v.hair; hr && hr->hair > 0.f) {
                d.hair = std::clamp(hr->hair, 0.f, 1.f);
                // Hair lets light through: back-lit, it glows at its edges. Unless the
                // material sets its own, it takes the foliage translucency term at this share.
                if (d.translucency <= 0.f) d.translucency = kHairTranslucency * d.hair;
            }
            // Skin; a material that is hair as well is shaded as hair (both keep their
            // own data in the G-buffer uv's .a).
            if (auto* sk = v.skin; sk && sk->skin > 0.f && d.hair <= 0.f) {
                d.skin        = std::clamp(sk->skin, 0.f, 1.f);
                d.skinScatter = std::clamp(sk->skinScatter, 0.1f, 10.f);
            }
            if (auto* sh = v.sheen) {
                d.sheenColor[0]  = sh->sheenColor.r;
                d.sheenColor[1]  = sh->sheenColor.g;
                d.sheenColor[2]  = sh->sheenColor.b;
                d.sheenRoughness = sh->sheenRoughness;
            }
            if (auto* ir = v.irid) {
                d.iridescence            = ir->iridescence;
                d.iridescenceIOR         = std::max(1.0f, ir->iridescenceIOR);
                d.iridescenceThicknessNm = std::max(0.0f, ir->iridescenceThicknessNm);
            }
            // sideMode mirrors threepp::Side {Front=0, Back=1, Double=2}.
            // Chit reads it for the wrong-side pass-through gate; the raster
            // gbuffer pass picks BACK / FRONT / NONE cull mode accordingly.
            d.sideMode = static_cast<int32_t>(mat->side);
            // MeshBasicMaterial is unlit: emit base color directly with no
            // PBR shading or bounce. Use roughness < 0 as the shader sentinel
            // (avoids growing the MaterialDesc layout).
            if (v.basic) {
                d.roughness = -1.0f;
            }
            // Material::fog = false: the air medium and the murk leave the surface's own light alone (the shade's
            // surface fog, and the GI and reflection recombines). Not on real glass (a transmission with a real ior,
            // neither blend marker): its shade mixes its own light with what it transmits in one value, so the
            // setting cannot be honoured there and the glass stays fogged as a whole.
            const bool realGlass = d.transmission > 0.0f && d.transmission <= 1.0f && d.ior >= 0.5f;
            d.unfogged = (!mat->fog && !realGlass) ? 1.0f : 0.0f;
            return d;
        }

namespace {

    // Whether two byte ranges differ, n a multiple of 4: a word at a time and
    // with no early exit, so the loop vectorises (the poll compares a 712-byte
    // record per material per frame; memcmp calls were most of its cost).
    bool bytesDiffer(const void* a, const void* b, size_t n) {
        const auto* pa = static_cast<const unsigned char*>(a);
        const auto* pb = static_cast<const unsigned char*>(b);
        uint64_t acc = 0;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t x, y;
            std::memcpy(&x, pa + i, 8);
            std::memcpy(&y, pb + i, 8);
            acc |= x ^ y;
        }
        for (; i + 4 <= n; i += 4) {
            uint32_t x, y;
            std::memcpy(&x, pa + i, 4);
            std::memcpy(&y, pb + i, 4);
            acc |= x ^ y;
        }
        return acc != 0;
    }

}// namespace

void VulkanRenderer::Impl::readMaterialWatch(MaterialWatch& w, const Material& mat, bool& changed) {
            const MaterialViews& v = w.views;// views of `mat`
            // Its values, through the same derivation the record takes, and
            // compared as the record's bytes (as matTableSlot compares them).
            const MaterialDesc d = materialDescOf(&mat, v);
            if (bytesDiffer(&d, &w.desc, sizeof(MaterialDesc))) {
                w.desc = d;
                changed = true;
            }
            // Its maps, by address and id, the transformed ones first.
            static const std::shared_ptr<Texture> kNone;
            const MaterialWithTerrainMaps* tm = v.terrain;
            const std::array<const std::shared_ptr<Texture>*, kWatchedMaps> maps{
                    v.map ? &v.map->map : &kNone,
                    v.rough ? &v.rough->roughnessMap : &kNone,
                    v.metal ? &v.metal->metalnessMap : &kNone,
                    v.normal ? &v.normal->normalMap : &kNone,
                    v.trans ? &v.trans->transmissionMap : &kNone,
                    v.coat ? &v.coat->clearcoatMap : &kNone,
                    v.coat ? &v.coat->clearcoatRoughnessMap : &kNone,
                    v.emis ? &v.emis->emissiveMap : &kNone,
                    v.ao ? &v.ao->aoMap : &kNone,
                    v.alpha ? &v.alpha->alphaMap : &kNone,
                    v.disp ? &v.disp->displacementMap : &kNone,// the last transformed one
                    v.detail ? &v.detail->detailMap : &kNone,
                    v.detail ? &v.detail->detailNormalMap : &kNone,
                    tm ? &tm->terrainWeightMap : &kNone,
                    tm ? &tm->terrainNormalMap : &kNone,
                    tm ? &tm->terrainBandAlbedo[0] : &kNone,
                    tm ? &tm->terrainBandAlbedo[1] : &kNone,
                    tm ? &tm->terrainBandAlbedo[2] : &kNone,
                    tm ? &tm->terrainBandAlbedo[3] : &kNone,
                    tm ? &tm->terrainBandNormalRough[0] : &kNone,
                    tm ? &tm->terrainBandNormalRough[1] : &kNone,
                    tm ? &tm->terrainBandNormalRough[2] : &kNone,
                    tm ? &tm->terrainBandNormalRough[3] : &kNone,
            };
            static_assert(MaterialWithTerrainMaps::kTerrainBands == 4);
            for (size_t i = 0; i < kWatchedMaps; ++i) {
                const Texture* t = maps[i]->get();
                const unsigned int id = t ? t->id : 0u;
                if (t == w.maps[i] && id == w.mapIds[i]) continue;
                w.maps[i] = t;
                w.mapIds[i] = id;
                changed = true;
                // A transformed map's key starts over with the map it holds.
                if (i < kWatchedXformMaps) std::fill_n(&w.xforms[i * 10], 10, 0.f);
            }
            // The transformed maps' uv transforms: the inputs of the matrix
            // (copyTexUvTransform derives it from them), not the matrix. An
            // absent map's key stays zero (it was cleared when the map went).
            for (size_t i = 0; i < kWatchedXformMaps; ++i) {
                const Texture* t = maps[i]->get();
                if (!t) continue;
                float k[10];
                if (t->matrixAutoUpdate) {
                    k[0] = t->offset.x;
                    k[1] = t->offset.y;
                    k[2] = t->repeat.x;
                    k[3] = t->repeat.y;
                    k[4] = t->center.x;
                    k[5] = t->center.y;
                    k[6] = t->rotation;
                    k[7] = k[8] = 0.f;
                    k[9] = 1.f;
                } else {
                    std::copy(t->matrix.elements.begin(), t->matrix.elements.end(), k);
                    k[9] = 0.f;
                }
                float* was = &w.xforms[i * 10];
                if (!bytesDiffer(k, was, sizeof(k))) continue;
                std::memcpy(was, k, sizeof(k));
                changed = true;
            }
            // What the raster draw records read besides the record (the draw
            // facts keep them per mesh while the version stands).
            const uint32_t drawBits = (mat.textureAnimatedHint ? 1u : 0u) | (mat.vertexColors ? 2u : 0u) |
                                      (mat.polygonOffset ? 4u : 0u);
            if (drawBits != w.drawBits || bytesDiffer(&mat.polygonOffsetUnits, &w.polyUnits, sizeof(float)) ||
                bytesDiffer(&mat.polygonOffsetFactor, &w.polyFactor, sizeof(float))) {
                w.drawBits = drawBits;
                w.polyUnits = mat.polygonOffsetUnits;
                w.polyFactor = mat.polygonOffsetFactor;
                changed = true;
            }
            // The displacement, which re-displaces the geometry: its scale and
            // bias, and the map's pixels (a texture needsUpdate()).
            if (!v.disp) return;
            const float ds = v.disp->displacementScale;
            const float db = v.disp->displacementBias;
            const unsigned int dv = v.disp->displacementMap ? v.disp->displacementMap->version() : 0u;
            if (bytesDiffer(&ds, &w.dispScale, sizeof(float)) || bytesDiffer(&db, &w.dispBias, sizeof(float)) ||
                dv != w.dispMapVersion) {
                w.dispScale = ds;
                w.dispBias = db;
                w.dispMapVersion = dv;
                changed = true;
            }
        }

void VulkanRenderer::Impl::pollMaterialEdits(Object3D& scene) {
            if (materialWatch_.empty()) return;
            THREEPP_CPUPROF("scene.1b_materialEdits");
            // The scene's structure as the list was settled: every watched
            // material is still held by one of its meshes (MaterialWatch).
            const bool standing = !versionsDisabled() && materialWatchScene_ == &scene &&
                                  materialWatchSceneId_ == scene.id && materialWatchSceneVer_ == scene.structureVersion();
            // Each material is watched once, so the chunks touch disjoint
            // materials; their maps are only read. The read is bound by the
            // memory a material spreads its fields over (a cold one costs
            // 0.2 to 0.4 us), so it shares out finer than the entry walks do:
            // a chunk per 256 materials, up to the pool's chunk count.
            // Measured 2026-11-22 on 5000 boxes of 5000 materials, headless:
            // 1.1 ms on one thread, 0.21 ms in chunks.
            const size_t n = materialWatch_.size();
            const unsigned chunks =
                    n < 512 ? 1u : static_cast<unsigned>(std::min<size_t>(vulkan::par::config().chunks, n / 256));
            // The lines a material keeps its values and maps in, asked for
            // while the ones before it are compared.
            const auto prefetchMaterial = [](const MaterialWatch& w) {
                const MaterialViews& v = w.views;
                for (const void* part : std::initializer_list<const void*>{
                             v.col, v.map, v.rough, v.metal, v.emis, v.normal, v.trans, v.coat, v.atten, v.ao, v.detail, v.terrain,
                             v.spec, v.transl, v.hair, v.skin, v.sheen, v.irid, v.disp})
                    if (part) prefetch(part);
                prefetch(&w.mat->fog, &w.mat->transparent);
                prefetch(&w.mat->polygonOffset);
                prefetch(&w.mat->visible);
            };
            vulkan::par::run(chunks, [&](unsigned c) {
                const size_t end = n * (c + 1u) / chunks;
                for (size_t i = n * c / chunks; i < end; ++i) {
                    if (standing && i + 3u < end) prefetchMaterial(materialWatch_[i + 3u]);
                    MaterialWatch& w = materialWatch_[i];
                    std::shared_ptr<Material> held;
                    Material* mat = w.mat;
                    if (!standing) {
                        held = w.ref.lock();
                        if (!held) continue;// gone with the meshes that held it
                        mat = held.get();
                    }
                    bool changed = false;
                    readMaterialWatch(w, *mat, changed);
                    if (changed) mat->needsUpdate();
                }
            });
        }

void VulkanRenderer::Impl::addMaterialWatch(uint32_t record) {
            const MatTableKey& key = matTableKeys_[record];
            // Drawn by this build's entries, so alive; locked all the same
            // for the non-const material the poll needsUpdate()s.
            const std::shared_ptr<Material> mat = matTableMats_[record].lock();
            if (!key.mat || !mat || mat.get() != key.mat) return;
            MaterialWatch& w = materialWatch_.emplace_back();
            w.mat = mat.get();
            w.matId = key.matId;
            w.ref = mat;
            w.views = matTableViews_[record].taken ? matTableViews_[record] : materialViewsOf(*mat);
            bool unused = false;
            readMaterialWatch(w, *mat, unused);// what this build read for it
            materialWatchIndex_.emplace(key, static_cast<uint32_t>(materialWatch_.size() - 1u));
        }

void VulkanRenderer::Impl::removeMaterialWatch(uint32_t watch) {
            // Only its key is read: its material may be gone.
            materialWatchIndex_.erase(MatTableKey{materialWatch_[watch].mat, materialWatch_[watch].matId});
            if (watch + 1u != materialWatch_.size()) {
                materialWatch_[watch] = std::move(materialWatch_.back());
                materialWatchIndex_[MatTableKey{materialWatch_[watch].mat, materialWatch_[watch].matId}] = watch;
            }
            materialWatch_.pop_back();
        }

void VulkanRenderer::Impl::watchTableMaterials(Object3D& scene) {
            materialWatchScene_ = &scene;
            materialWatchSceneId_ = scene.id;
            materialWatchSceneVer_ = scene.structureVersion();
            builtViews_.clear();// this build's; the records took theirs
            if (!matTableWatchAll_ && matTableTouched_.empty()) return;
            THREEPP_CPUPROF("scene.9_materialWatch");
            const auto liveRecord = [&](const MatTableKey& k) -> uint32_t {
                const auto it = matTableIndex_.find(k);
                return it != matTableIndex_.end() && matTableRefs_[it->second] != 0u ? it->second : 0u;
            };
            if (matTableWatchAll_) {
                // The table was refilled: a watch whose material no entry draws
                // any more goes, a drawn material without one gets one. A watch
                // that stays keeps what it held the frame before.
                for (uint32_t i = static_cast<uint32_t>(materialWatch_.size()); i-- > 0;) {
                    if (liveRecord(MatTableKey{materialWatch_[i].mat, materialWatch_[i].matId}) == 0u)
                        removeMaterialWatch(i);
                }
                for (uint32_t s = 1; s < matTableRefs_.size(); ++s) {
                    if (matTableRefs_[s] != 0u && !materialWatchIndex_.contains(matTableKeys_[s])) addMaterialWatch(s);
                }
                matTableWatchAll_ = false;
            } else {
                // The keys that gained their first entry or lost their last,
                // as they stand now (a key may have done both since).
                for (const MatTableKey& k : matTableTouched_) {
                    const uint32_t s = liveRecord(k);
                    const auto wit = materialWatchIndex_.find(k);
                    if (s != 0u && wit == materialWatchIndex_.end()) addMaterialWatch(s);
                    else if (s == 0u && wit != materialWatchIndex_.end()) removeMaterialWatch(wit->second);
                }
            }
            matTableTouched_.clear();
        }
}// namespace threepp
