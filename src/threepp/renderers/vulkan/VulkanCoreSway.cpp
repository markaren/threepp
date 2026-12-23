// InstancedMesh::sway and Scene::wind: which spans sway, their entries' inputs
// and bounds pad, the wind of this frame and the last, and what the GPU pass
// (SwayPass, instance_sway.comp) has to write. The instance matrices stay at
// rest: the shear is applied by the vertex shaders to what is drawn, and by the
// pass to the TLAS instances the rays see. The CPU's work a frame is O(spans).

#include "VulkanCoreImpl.hpp"

#include "VulkanCpuPhaseProf.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace threepp {

    namespace {
        uint64_t mixHash(uint64_t h, const void* data, size_t bytes) {// FNV-1a
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < bytes; ++i) {
                h ^= p[i];
                h *= 1099511628211ull;
            }
            return h;
        }

        bool sameSway(const InstanceSway& a, const InstanceSway& b) {
            return a.lean == b.lean && a.flutter == b.flutter && a.flutterHz == b.flutterHz &&
                   a.pivot.x == b.pivot.x && a.pivot.y == b.pivot.y && a.pivot.z == b.pivot.z;
        }

        // A column-major affine matrix applied to a point.
        Vector3 apply(const float* m, const Vector3& p) {
            return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12], m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
                    m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
        }
    }// namespace

    void VulkanRenderer::Impl::syncSway(Object3D& scene) {
        const auto& entries = lastVisibleEntries_;
        if (swaySpans_.empty()) {// nothing sways and nothing did: one test a span
            const bool any = std::any_of(entrySpans_.begin(), entrySpans_.end(), [](const EntrySpan& sp) {
                return sp.inst && !sp.isFree && sp.inst->sway.has_value();
            });
            if (!any) {
                swayMoving_ = swayPoseChanged_ = false;
                return;
            }
        }
        THREEPP_CPUPROF("frame.N_sway");
        SceneWind wind{};
        if (const auto* s = scene.as<Scene>()) wind = s->wind;
        const float strength = std::abs(wind.strength);

        const auto n = static_cast<uint32_t>(entries.size());
        if (n > swayInputs_.size()) {// the GPU's copy holds nothing of the new rows yet
            const auto old = static_cast<uint32_t>(swayInputs_.size());
            swayDirty_.mark(old, n - old);
            swayInputs_.resize(n, vulkan::sway::Input{});
            ++swayInputsSerial_;
        } else if (n < swayInputs_.size()) {
            swayInputs_.resize(n);
            ++swayInputsSerial_;
        }

        struct Write {
            EntrySpan*   sp;
            SwaySpan*    s;
            InstanceSway params;
            float        padStrength;
        };
        std::vector<Write>                          writes;
        std::vector<std::pair<uint32_t, uint32_t>> clears;// rows an edit left behind (first, count)
        bool bitsStale = swayBits_.size() != (size_t(n) + 31u) / 32u;
        bool padsChanged = false;
        const auto setPad = [&](EntrySpan& sp, float pad) {
            if (sp.swayPad == pad) return;
            sp.swayPad     = pad;
            sp.aabbValid   = false;
            sp.cullPartial = false;
            padsChanged    = true;
            if (sp.rayCastBits & vulkan::impl::kRayStandIn) rayShadowClassified_ = false;// for standInSize_
        };
        for (auto& [id, s] : swaySpans_) s.seen = false;
        for (auto& sp : entrySpans_) {
            if (!sp.inst || sp.isFree || sp.count == 0u) continue;
            auto it = swaySpans_.find(sp.meshId);
            if (it == swaySpans_.end() && !sp.inst->sway) continue;
            const MeshEntry& e0 = entries[sp.first];
            if (e0.isOverlay || e0.isSkinned || e0.isDisplaced || e0.isGrass || e0.isMorphed || e0.isTet ||
                e0.isVertexInterop)
                continue;
            SwaySpan& s = it != swaySpans_.end() ? it->second : swaySpans_[sp.meshId];
            s.seen = true;
            InstanceSway params = sp.inst->sway ? *sp.inst->sway : s.params;
            if (!sp.inst->sway) params.lean = params.flutter = 0.f;// removed: stands, written at rest
            // The bounds widen with the strongest wind met, in half steps, so a
            // wind that rises and falls does not re-box every span every frame.
            const float padStrength = std::max(s.padStrength, std::ceil(strength * 2.f) * 0.5f);
            if (s.first != sp.first || s.count != sp.count || s.instMatVersion != sp.instMatVersion ||
                s.meshWorld != sp.meshWorld || !sameSway(s.params, params) || s.padStrength != padStrength) {
                if (s.count > 0u) clears.emplace_back(s.first, s.count);
                writes.push_back({&sp, &s, params, padStrength});
            } else {
                setPad(sp, s.pad);// the span may have been made anew over the same entries
            }
        }
        for (auto it = swaySpans_.begin(); it != swaySpans_.end();) {
            if (it->second.seen) {
                ++it;
                continue;
            }
            if (it->second.count > 0u) clears.emplace_back(it->second.first, it->second.count);
            it        = swaySpans_.erase(it);
            bitsStale = true;
        }

        const auto markRows = [&](uint32_t first, uint32_t count) {
            swayDirty_.mark(first, count);
            ++swayInputsSerial_;
            bitsStale = true;
        };
        for (const auto& [first, count] : clears) {
            const uint32_t end = std::min(first + count, n);
            if (first >= end) continue;
            std::fill(swayInputs_.begin() + first, swayInputs_.begin() + end, vulkan::sway::Input{});
            markRows(first, end - first);
        }
        for (auto& w : writes) {
            EntrySpan&          sp = *w.sp;
            SwaySpan&           s  = *w.s;
            const InstanceSway& p  = w.params;
            // The geometry's reach above (and below) the foot, for the bounds.
            float height = 0.f;
            if (const auto geom = sp.mesh->geometry()) {
                if (!geom->boundingBox) geom->computeBoundingBox();
                if (geom->boundingBox && !geom->boundingBox->isEmpty())
                    height = std::max(std::abs(geom->boundingBox->max().y - p.pivot.y),
                                      std::abs(geom->boundingBox->min().y - p.pivot.y));
            }
            const auto&    mats    = sp.inst->instanceMatrix()->array();
            float          stretch = 1.f;// how much taller than wide an instance is scaled
            const uint32_t end     = std::min(sp.first + sp.count, n);
            for (uint32_t i = sp.first; i < end; ++i) {
                const float*         m  = entries[i].worldMatrix.data();
                vulkan::sway::Input& in = swayInputs_[i];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c) in.rest[r * 4 + c] = m[c * 4 + r];
                const Vector3 foot = apply(m, p.pivot);
                in.foot[0] = foot.x;
                in.foot[1] = foot.y;
                in.foot[2] = foot.z;
                in.active  = 1.f;
                const size_t j      = size_t(i) - sp.first;
                const Vector3 local = (j + 1u) * 16u <= mats.size() ? apply(mats.data() + j * 16u, p.pivot) : p.pivot;
                vulkan::sway::ownOf(p, local, in.own);
                const float sx = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
                const float sy = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
                const float sz = std::sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
                stretch        = std::max(stretch, sy / std::max(std::min(sx, sz), 1e-6f));
            }
            // Object units; a quarter over for instances that lean already.
            const float pad = vulkan::sway::maxShear(p, w.padStrength) * height * stretch * 1.25f;
            s = SwaySpan{sp.first, sp.count, sp.instMatVersion, sp.meshWorld, p, w.padStrength, pad, true};
            if (sp.first < end) markRows(sp.first, end - sp.first);
            setPad(sp, pad);
        }
        // Wider bounds: the culls and the draw records answer anew.
        if (padsChanged) ++drawInputsVersion_;

        if (bitsStale) {
            swayBits_.assign((size_t(n) + 31u) / 32u, 0u);
            for (const auto& [id, s] : swaySpans_) {
                if (s.params.lean == 0.f && s.params.flutter == 0.f) continue;
                for (uint32_t i = s.first; i < std::min(s.first + s.count, n); ++i) swayBits_[i >> 5u] |= 1u << (i & 31u);
            }
        }

        vulkan::sway::Globals g{};
        g.now = vulkan::sway::instantAt(wind);
        vulkan::sway::waves(wind, g.wave);
        g.prev        = swayHaveLast_ ? swayGlobals_.now : g.now;
        swayMoving_   = std::memcmp(&g.now, &g.prev, sizeof(g.now)) != 0;// calm is all zeros at any clock
        swayGlobals_  = g;
        swayHaveLast_ = true;
        // An entry whose rows were written anew while the wind blows may stand
        // otherwise than last frame (a pivot or lean edited, the sway removed):
        // it counts as moved this frame, or the shadow cache would keep its old
        // pose as a still caster's.
        swayPoseChanged_ = false;
        swayPoseBits_.assign(swayBits_.size(), 0u);
        if (g.now.strength != 0.f || g.prev.strength != 0.f) {
            for (const auto& w : writes) {
                for (uint32_t i = w.sp->first; i < std::min(w.sp->first + w.sp->count, n); ++i)
                    swayPoseBits_[i >> 5u] |= 1u << (i & 31u);
                swayPoseChanged_ = true;
            }
        }
    }

    void VulkanRenderer::Impl::prepareSway(uint32_t frame) {
        swayRowDispatch_ = 0u;
        swayTlasPatch_   = 0u;
        // Made before the frame's chains, which bind its rows (swayRowsBuffer).
        if (!swayPass_) swayPass_ = std::make_unique<vulkan::SwayPass>(*ctx, kFramesInFlight);
        if (swaySpans_.empty()) return;
        const auto n = static_cast<uint32_t>(std::min(swayInputs_.size(), lastVisibleEntries_.size()));
        if (n == 0u) return;
        THREEPP_CPUPROF("frame.N_swayUpload");
        vulkan::Buffer outgrown;
        if (swayPass_->ensureInputs(n, outgrown)) {
            retire(std::move(outgrown));
            swayDirty_.markWhole();
        }
        if (swayPass_->ensureRows(frame, n)) swaySlotSig_[frame] = 0u;
        std::memcpy(swayPass_->globals(frame), &swayGlobals_, sizeof(swayGlobals_));
        swayPass_->flushGlobals(frame);

        uint64_t sig = mixHash(1469598103934665603ull, &swayGlobals_, sizeof(swayGlobals_));
        sig          = mixHash(sig, &swayInputsSerial_, sizeof(swayInputsSerial_));
        sig          = mixHash(sig, &n, sizeof(n)) | 1ull;

        // The TLAS: patched whenever the CPU staged a refit (its rows are at
        // rest), and refitted when the shear moved on though the CPU staged none.
        if (ctx->rayQuerySupported() && tlas != VK_NULL_HANDLE && (pendingTlasRefit_ || sig != swayTlasSig_)) {
            if (!pendingTlasRefit_) {
                // The CPU's instance array is the TLAS's (buildRebuildTlas
                // keeps it so after a structural build).
                pendingTlasRefit_     = true;
                pendingTlasFullBuild_ = false;
                tlasGenActive_        = pendingTlasGpuInstances_ > 0u;
            }
            // Clamped to the buffer, as recordTlasRefit refuses a count past it.
            const auto room = static_cast<uint32_t>(tlasInstancesBuffers[frame].size /
                                                    sizeof(VkAccelerationStructureInstanceKHR));
            swayTlasPatch_  = std::min(static_cast<uint32_t>(pendingTlasInstances_.size()) + pendingTlasGpuInstances_,
                                       room);
            swayTlasSig_    = sig;
            swayLastTlasSlot_ = frame;
        }
        if (swaySlotSig_[frame] != sig || swayDirty_.any()) {// recordSway copies the changed inputs first
            swayRowDispatch_    = n;
            swaySlotSig_[frame] = sig;
        }
        swayLastRowSlot_ = frame;
        if (swayRowDispatch_ == 0u && swayTlasPatch_ == 0u) return;
        swayPass_->prepare(frame, swayTlasPatch_ > 0u ? tlasInstancesBuffers[frame].handle : VK_NULL_HANDLE);
    }

    void VulkanRenderer::Impl::recordSway(VkCommandBuffer cb, uint32_t frame) {
        if (!swayPass_) return;
        const auto rows = static_cast<uint32_t>(std::min(swayInputs_.size(), lastVisibleEntries_.size()));
        // The inputs that changed since the last frame, copied in ahead of the
        // dispatch (the frames before this one have read them by then).
        if (swayDirty_.any()) {
            StagedUploads up;
            const auto copy = [&](uint32_t first, uint32_t last) {
                last = std::min(last, rows);
                if (first >= last) return;
                stageCopy(up, swayPass_->inputs(), swayInputs_.data() + first,
                          VkDeviceSize(last - first) * sizeof(vulkan::sway::Input),
                          VkDeviceSize(first) * sizeof(vulkan::sway::Input));
            };
            if (swayDirty_.whole) {
                copy(0u, rows);
            } else {// merged first: two copies must not write one row
                auto ranges = swayDirty_.ranges;
                std::sort(ranges.begin(), ranges.end());
                uint32_t first = 0u, last = 0u;
                for (const auto& [a, b] : ranges) {
                    if (a > last) {
                        copy(first, last);
                        first = a;
                    }
                    last = std::max(last, b);
                }
                copy(first, last);
            }
            swayDirty_.clear();
            retire(recordStagedUploads(up, cb, /*dstUntouched=*/false));
        }
        swayPass_->record(cb, frame, swayRowDispatch_, swayTlasPatch_, rows);
    }

    VkBuffer VulkanRenderer::Impl::swayRowsBuffer(uint32_t frame) {
        if (!swayPass_) swayPass_ = std::make_unique<vulkan::SwayPass>(*ctx, kFramesInFlight);
        const VkBuffer rows = swayPass_->rows(frame).handle;
        return (!swaySpans_.empty() && rows != VK_NULL_HANDLE) ? rows : swayPass_->dummyRows();
    }

    bool VulkanRenderer::Impl::verifyInstanceSway(VulkanRenderer::InstanceSwayCheck& out) {
        out = {};
        if (swaySpans_.empty() || !swayPass_) return false;
        if (frameState_ != FrameState::Idle) endFrame();
        check(vkDeviceWaitIdle(ctx->device()), "vkDeviceWaitIdle(instanceSwayCheck)");
        const auto    n    = static_cast<uint32_t>(std::min(swayInputs_.size(), lastVisibleEntries_.size()));
        const Buffer& rows = swayPass_->rows(swayLastRowSlot_);
        if (n == 0u || rows.handle == VK_NULL_HANDLE) return false;
        const VkDeviceSize bytes    = VkDeviceSize(n) * sizeof(vulkan::sway::Row);
        Buffer             readback = createBuffer(ctx->allocator(), ctx->device(), bytes,
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO,
                                       VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                               VMA_ALLOCATION_CREATE_MAPPED_BIT);
        VkCommandBuffer    cb       = beginOneShot();
        const VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(cb, rows.handle, readback.handle, 1, &region);
        endAndSubmitOneShot(cb, "instanceSwayCheck");
        void* mapped = nullptr;
        check(vmaMapMemory(ctx->allocator(), readback.alloc, &mapped), "vmaMapMemory(instanceSwayCheck)");
        invalidateHostReads(ctx->allocator(), readback.alloc, 0, VK_WHOLE_SIZE);
        std::vector<vulkan::sway::Row> got(n);
        std::memcpy(got.data(), mapped, bytes);
        vmaUnmapMemory(ctx->allocator(), readback.alloc);
        destroyBuffer(ctx->allocator(), readback);

        const auto& g = swayGlobals_;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& in = swayInputs_[i];
            if (in.active == 0.f) continue;
            ++out.entries;
            const auto now  = vulkan::sway::shearAt(g.now, g.wave, in.foot[0], in.foot[2], in.own);
            const auto prev = vulkan::sway::shearAt(g.prev, g.wave, in.foot[0], in.foot[2], in.own);
            const float want[4] = {now[0], now[1], prev[0], prev[1]};
            for (int k = 0; k < 4; ++k) {
                out.maxShearDiff = std::max(out.maxShearDiff, std::abs(got[i].shear[k] - want[k]));
                out.maxShear     = std::max(out.maxShear, std::abs(want[k]));
            }
            if (got[i].active == 0.f) out.maxShearDiff = std::max(out.maxShearDiff, 1.f);// never written
        }

        if (swayLastTlasSlot_ != ~0u) {
            const Buffer& instances = tlasInstancesBuffers[swayLastTlasSlot_];
            if (instances.handle != VK_NULL_HANDLE) {
                check(vmaMapMemory(ctx->allocator(), instances.alloc, &mapped), "vmaMapMemory(instanceSwayCheck)");
                invalidateHostReads(ctx->allocator(), instances.alloc, 0, VK_WHOLE_SIZE);
                const auto* inst = static_cast<const VkAccelerationStructureInstanceKHR*>(mapped);
                for (uint32_t k = 0; k < tlasBuiltInstanceCount_; ++k) {
                    const uint32_t i = inst[k].instanceCustomIndex;
                    if (i >= n || swayInputs_[i].active == 0.f) continue;
                    ++out.instances;
                    const auto& in = swayInputs_[i];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 4; ++c) {
                            float want = in.rest[r * 4 + c];
                            if (r != 1) {
                                const float dy = in.rest[4 + c] - (c == 3 ? in.foot[1] : 0.f);
                                want += got[i].shear[r == 0 ? 0 : 1] * dy;
                            }
                            out.maxTransformDiff =
                                    std::max(out.maxTransformDiff, std::abs(inst[k].transform.matrix[r][c] - want));
                        }
                }
                vmaUnmapMemory(ctx->allocator(), instances.alloc);
            }
        }
        return true;
    }

}// namespace threepp
