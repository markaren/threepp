#include "VulkanCoreImpl.hpp"

#include "EmitterGroups.hpp"
#include "VulkanCpuPhaseProf.hpp"

#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/scenes/Weather.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace threepp {

    void VulkanRenderer::Impl::createCameraUbos() {
        for (auto& b : view().cameraUbos) {
            b = createBuffer(
                    ctx->allocator(), ctx->device(),
                    /*size*/ 2 * 16 * sizeof(float) + 8 * sizeof(float),
                    // viewInverse + projInverse + jitter (.xy = clip-space
                    // sub-pixel offset matching raster's Halton, .zw = 1/res)
                    // + camAux (.x = parallel projection, .yzw = world forward).
                    // The GLSL side is shaders/camera_ubo.glsl, the one
                    // declaration every reader includes.
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
        // Initial cap = 1 identity matrix. ensureMotionMatCapacity grows
        // and triggers a descriptor rewrite the first time a scene is
        // built with > 1 instance.
        //
        // PRIMARY ONLY: motion matrices are per-object world-space state,
        // camera-independent, so motionMatBuffers lives on Impl and is shared
        // by every view. A secondary running this block overwrote the shared
        // handles with fresh 1-capacity buffers — leaking the primary's (one
        // ring per addView, reported at vkDestroyDevice), resetting the
        // capacity, and leaving every already-written descriptor pointing at
        // the orphaned ring.
        if (view().secondary) return;
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            motionMatBuffers[f] = createBuffer(
                    ctx->allocator(), ctx->device(),
                    /*size*/ 16 * sizeof(float),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
            motionMatBufferCapacity[f] = 1;
            // Seed an identity so reads on the first frame (with descriptors
            // already wired) get a sane answer even before any scene build.
            static const float identity[16] = {
                    1, 0, 0, 0,
                    0, 1, 0, 0,
                    0, 0, 1, 0,
                    0, 0, 0, 1};
            uploadHostVisible(ctx->allocator(), motionMatBuffers[f], identity, sizeof(identity));
        }
        // Seed mesh-moved-bits buffers with capacity 1 word (32 meshes worth)
        // so descriptor writes have a valid handle before any scene build.
        // ensureMeshMovedBitsCapacity grows in place when scenes need more.
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            meshMovedBitsBuffers[f] = createBuffer(
                    ctx->allocator(), ctx->device(),
                    /*size*/ sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
            meshMovedBitsBufferCapacity[f] = 1;
            const uint32_t zero = 0u;
            uploadHostVisible(ctx->allocator(), meshMovedBitsBuffers[f], &zero, sizeof(zero));
        }
        // Seed emissive-tri buffers with capacity 1 so descriptor writes have
        // a valid handle even before any emissive geometry exists. The shader
        // reads it only when pc.emissiveCount > 0, so the dummy bytes are
        // never sampled — but Vulkan requires valid resource bindings.
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            emissiveTriBuffers[f] = createBuffer(
                    ctx->allocator(), ctx->device(),
                    /*size*/ 64,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
            emissiveTriBufferCapacity[f] = 1;
        }
    }

    // Grow emissiveTriBuffers[frame] in-place if the current frame's
    // emissive count exceeds capacity. Returns true when the buffer
    // handle changed so the caller can rewrite binding 14. 2× headroom
    // matches motionMatBuffers.
    bool VulkanRenderer::Impl::ensureEmissiveTriCapacity(uint32_t frame, uint32_t needed) {
        if (needed <= emissiveTriBufferCapacity[frame]) return false;
        const uint32_t newCap = std::max<uint32_t>(needed, emissiveTriBufferCapacity[frame] * 2u);
        destroyBuffer(ctx->allocator(), emissiveTriBuffers[frame]);
        emissiveTriBuffers[frame] = createBuffer(
                ctx->allocator(), ctx->device(),
                /*size*/ static_cast<VkDeviceSize>(newCap) * 64u,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VMA_MEMORY_USAGE_AUTO,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);
        emissiveTriBufferCapacity[frame] = newCap;
        return true;
    }

    // Compute per-instance motion matrices = prevWorld * inverse(curWorld)
    // and upload to motionMatBuffers[frame]. The prev matrices live in the
    // entry-aligned prevWorldByEntry_ (identity-remapped across full rebuilds
    // by (Mesh*, instanceIndex), so each InstancedMesh sub-instance keeps its
    // own motion delta and a topology rebuild reprojects as a no-op only for
    // genuinely new entries). Caller must have already waited the
    // inFlight[frame] fence — we write a buffer the GPU may have been
    // reading on the previous use of `frame`.
    void VulkanRenderer::Impl::computeAndUploadMotionMatrices(uint32_t frame, Camera& camera,
                                        const std::vector<MeshEntry>& entries) {
        // SPLIT, not nested: this phase used to be function-scope and therefore
        // silently included the upload below, so its number was compute+copy and
        // no upload cost was separable. stop()ped after the math so A means
        // "derive the matrices" and frame.G_uploadMotion means "move the bytes",
        // and the two can be summed.
        THREEPP_CPUPROF_NAMED(profA, "frame.A_motionMats");
        const uint32_t count = static_cast<uint32_t>(entries.size());
        if (count == 0) return;

        // Defensive (re)size — the full rebuild seeds these; a mismatch here
        // means a code path skipped the seeding, fall back to identity.
        if (motionScratch_.size() != size_t(count) * 16u ||
            prevWorldByEntry_.size() != count) {
            seedMotionState(entries);
        }

        // Per-instance "settled" threshold. Physics solvers (Bullet,
        // PhysX, etc.) often leave bodies with sub-millimeter / sub-
        // milliradian residual jitter even at rest — a parked car still
        // ticks every frame as the constraint solver re-converges. The
        // deferred shade pipeline faithfully reflects that motion
        // (motionMat → motion vec → FC reset/reproject) and the user sees
        // a wobble that doesn't actually exist in the asset.
        //
        // Threshold the per-element matrix delta: if the largest absolute
        // change is below kSettledEps, treat motion as identity AND
        // don't update the prev matrix. The body then locks to its prior
        // pose persistently — sub-eps accumulation can't drift past the
        // threshold because the reference doesn't update.
        //
        // 1e-4 covers ~0.1mm translation / ~0.0057° rotation, about a
        // typical solver residual. Whether that much is visible is the
        // view's to say: see kSettledPx below.
        //
        // The rotation part holds for a matrix of scale 1. Geometry in
        // millimetres scaled to metres has elements of 0.001, which a turn of
        // a tenth of a radian changes by less than that, while its points,
        // thousands of units from their origin, move by centimetres. So where
        // the geometry reaches further than one unit (its span's `reach`) the
        // change is weighed by that reach, up to one over the scale: the
        // mesh settles exactly when the same mesh modelled in metres does.
        constexpr float kSettledEps = 1e-4f;
        const auto turned = [](const float* cur, const float* prev, float reach) {
            float most = 0.f, scaleSq = 0.f;
            for (int c = 0; c < 12; c += 4) {
                for (int e = c; e < c + 3; ++e) most = std::max(most, std::abs(cur[e] - prev[e]));
                scaleSq = std::max(scaleSq, cur[c] * cur[c] + cur[c + 1] * cur[c + 1] + cur[c + 2] * cur[c + 2]);
            }
            if (reach * reach * scaleSq > 1.f) reach = 1.f / std::sqrt(scaleSq);
            return most * reach;
        };
        // How far a span's geometry reaches from its origin, in its own units.
        const auto reachOf = [](const EntrySpan& sp) {
            const float* c = sp.localCenter;
            return std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) + sp.localRadius;
        };

        // And no camera may see it. The camera's own motion is in every
        // motion vector, so a thing that moves along with the camera and is
        // held here gets a vector that is wrong by its whole movement. Through
        // a lens of a few degrees 0.1 mm is over a pixel: the sight of a rifle
        // swaying with the eye shimmered. So an entry is settled only while
        // none of its points moved by kSettledPx of an output pixel, across or
        // down, in any view.
        //
        // To a camera that stands still a held entry has no vector at all, so
        // its tremble is taken for what it is, and the picture settles. Its
        // true vector would keep it moving for the step after ray
        // reconstruction (rr_settle.comp), and close by any residual is a
        // hundredth of a pixel. There the limit is kSettledStillPx.
        //
        // A point X in the picture moves by at most px / w(X) output pixels per
        // unit, w being the last row of the view-projection: X's distance in
        // front of a perspective camera, 1 for an orthographic one. (ndc =
        // row0 X / w changes by (row0 - ndc row3) d / w, most at the picture's
        // edge, where ndc is 1 or -1.) Asked of last frame's cameras, whose
        // picture the motion vector points into, and of this frame's, which are
        // the next frame's last: else a pose held in a wide view would come out
        // as motion once the lens is drawn in.
        constexpr float kSettledPx = 0.01f;
        constexpr float kSettledStillPx = 0.1f;
        struct Eye {
            float w[4];
            float slope;// how much w changes per unit
            float px;
            float limit;// how many pixels count as standing still
        };
        std::vector<Eye> eyes;
        forEachLiveView([&] {
            const ViewContext& v = view();
            Camera* cam = v.secondary ? v.camera : &camera;
            if (v.paused || !cam) return;
            if (v.secondary) cam->updateMatrixWorld(true);// the view's own prep comes later
            const VkExtent2D out = viewOutExtent();
            Matrix4 vpNow;
            vpNow.multiplyMatrices(cam->projectionMatrix, cam->matrixWorldInverse);
            const float* now  = vpNow.elements.data();
            const float* last = v.rasterPrevVPValid_ ? v.rasterPrevVP_ : now;
            // The third row is depth, which the last picture's has reversed.
            bool still = true;
            for (int e = 0; e < 16; ++e) still = still && (e % 4 == 2 || now[e] == last[e]);
            const auto add = [&](const float* vp) {
                // Of row `row` with `sign` times the last row added to it.
                const auto length = [&](int row, float sign) {
                    const float x = vp[row] + sign * vp[3], y = vp[row + 4] + sign * vp[7], z = vp[row + 8] + sign * vp[11];
                    return std::sqrt(x * x + y * y + z * z);
                };
                const float px = 0.5f * std::max(std::max(length(0, -1.f), length(0, 1.f)) * float(out.width),
                                                 std::max(length(1, -1.f), length(1, 1.f)) * float(out.height));
                eyes.push_back({{vp[3], vp[7], vp[11], vp[15]}, length(3, 0.f), px, still ? kSettledStillPx : kSettledPx});
            };
            add(now);
            if (!still) add(last);
        });
        const auto seenMoving = [&](const float* cur, const float* prev, const EntrySpan& sp) {
            // The kinds the frustum cull keeps whole have no bounds that say
            // where their points are.
            const MeshEntry& e = entries[sp.first];
            if (!sp.localBoundsValid || e.isSkinned || e.isDisplaced || e.isGrass || e.isMorphed || e.isTet ||
                e.isVertexInterop || e.isParticleField)
                return true;
            // The furthest any point of the span's bounding sphere moved.
            const float* c      = sp.localCenter;
            const float  radius = sp.localRadius + sp.swayPad;
            float centreSq = 0.f, turnSq = 0.f;
            for (int row = 0; row < 3; ++row) {
                const float dx = cur[row] - prev[row], dy = cur[row + 4] - prev[row + 4], dz = cur[row + 8] - prev[row + 8];
                const float d  = dx * c[0] + dy * c[1] + dz * c[2] + (cur[row + 12] - prev[row + 12]);
                centreSq += d * d;
                turnSq += dx * dx + dy * dy + dz * dz;
            }
            const float moved = std::sqrt(centreSq) + std::sqrt(turnSq) * radius;
            const auto  ball  = vulkan::impl::worldSphere(cur, c, radius);
            for (const Eye& eye : eyes) {
                const float w = eye.w[0] * ball.center[0] + eye.w[1] * ball.center[1] + eye.w[2] * ball.center[2] + eye.w[3];
                const float r = eye.slope * ball.radius;
                if (w + r < 0.f) continue;// all of it behind this camera
                if (!(moved * eye.px < eye.limit * (w - r))) return true;
            }
            return false;
        };

        static constexpr float kIdentity[16] = {1, 0, 0, 0, 0, 1, 0, 0,
                                                0, 0, 1, 0, 0, 0, 0, 1};

        // Per SPAN: a span whose matrices did not change this frame
        // (ensureSceneBuilt's span refresh) has identity motion by
        // definition — its scratch blocks are touched at most once (to
        // clear the previous motion) and its prev matrices stay put. Only
        // moved spans pay per-entry work. This replaced a per-entry hash
        // lookup + full 4x4 inverse per instance per frame (~11 ms at 115k
        // static, ~55 ms at 100k moving).
        //
        // The blocks of entries [begin, end) of one span, and what they were
        // left as.
        const auto motionRows = [&](const MotionJob& job, uint32_t begin, uint32_t end) {
            const EntrySpan& sp = *job.span;
            MotionFound found;
            if (!sp.movedThisFrame) {
                // Span stopped moving: collapse its blocks back to
                // identity once. prev equals cur already, but for a settled
                // entry's: let go of that pose while nothing moves.
                for (size_t i = begin; i < end; ++i) {
                    std::memcpy(&motionScratch_[i * 16u], kIdentity, 64);
                    std::memcpy(prevWorldByEntry_[i].data(), entries[i].worldMatrix.data(), 64);
                }
                found.changed = end > begin;
                return found;
            }
            const float reach = reachOf(sp);
            for (size_t i = begin; i < end; ++i) {
                const float* cur = entries[i].worldMatrix.data();
                float* prev = prevWorldByEntry_[i].data();
                float* dst = &motionScratch_[i * 16u];
                if (entryPlaced(i) || i < job.editLo || i >= job.editHi) {
                    // A row its mesh said was handed to another object, or one
                    // that did not move this frame: where it is now is where
                    // it always was (no motion vector).
                    if (std::memcmp(dst, kIdentity, 64) != 0) {
                        std::memcpy(dst, kIdentity, 64);
                        found.changed = true;
                    }
                    std::memcpy(prev, cur, 64);
                    prevWorldValidByEntry_[i] = 1u;
                    continue;
                }
                if (!prevWorldValidByEntry_[i]) {
                    // First-seen (cold-start): identity motion, seed prev.
                    std::memcpy(dst, kIdentity, 64);
                    std::memcpy(prev, cur, 64);
                    prevWorldValidByEntry_[i] = 1u;
                    found.changed = true;
                    continue;
                }
                float maxDelta = 0.0f;
                for (int e = 0; e < 16; ++e) {
                    const float d = std::abs(cur[e] - prev[e]);
                    if (d > maxDelta) maxDelta = d;
                }
                if (maxDelta == 0.f ||
                    (maxDelta < kSettledEps && (reach <= 1.f || turned(cur, prev, reach) < kSettledEps) && !seenMoving(cur, prev, sp))) {
                    // Settled: motion identity, prev stays anchored. Asked
                    // again every frame while it is (keepRow).
                    if (std::memcmp(dst, kIdentity, 64) != 0) {
                        std::memcpy(dst, kIdentity, 64);
                        found.changed = true;
                    }
                    if (maxDelta != 0.f) found.keepRow(static_cast<uint32_t>(i));
                    continue;
                }
                // motion = prev * inverse(cur). World matrices are affine
                // (TRS compositions; bottom row 0,0,0,1), so a 3x3-cofactor
                // affine inverse is exact and ~3x cheaper than the general
                // 4x4 cofactor expansion Matrix4::invert runs.
                float inv[16];
                {
                    const float a00 = cur[0], a01 = cur[4], a02 = cur[8],  tx = cur[12];
                    const float a10 = cur[1], a11 = cur[5], a12 = cur[9],  ty = cur[13];
                    const float a20 = cur[2], a21 = cur[6], a22 = cur[10], tz = cur[14];
                    const float c00 = a11 * a22 - a12 * a21;
                    const float c01 = a02 * a21 - a01 * a22;
                    const float c02 = a01 * a12 - a02 * a11;
                    const float det = a00 * c00 + a10 * c01 + a20 * c02;
                    const float id  = det != 0.f ? 1.f / det : 0.f;
                    const float b00 = c00 * id;
                    const float b01 = c01 * id;
                    const float b02 = c02 * id;
                    const float b10 = (a12 * a20 - a10 * a22) * id;
                    const float b11 = (a00 * a22 - a02 * a20) * id;
                    const float b12 = (a02 * a10 - a00 * a12) * id;
                    const float b20 = (a10 * a21 - a11 * a20) * id;
                    const float b21 = (a01 * a20 - a00 * a21) * id;
                    const float b22 = (a00 * a11 - a01 * a10) * id;
                    inv[0] = b00; inv[4] = b01; inv[8]  = b02;
                    inv[1] = b10; inv[5] = b11; inv[9]  = b12;
                    inv[2] = b20; inv[6] = b21; inv[10] = b22;
                    inv[12] = -(b00 * tx + b01 * ty + b02 * tz);
                    inv[13] = -(b10 * tx + b11 * ty + b12 * tz);
                    inv[14] = -(b20 * tx + b21 * ty + b22 * tz);
                    inv[3] = 0.f; inv[7] = 0.f; inv[11] = 0.f; inv[15] = 1.f;
                }
                // dst = prev * inv (column-major 4x4; both affine).
                for (int c = 0; c < 4; ++c) {
                    const float i0 = inv[c * 4 + 0], i1 = inv[c * 4 + 1],
                                i2 = inv[c * 4 + 2], i3 = inv[c * 4 + 3];
                    dst[c * 4 + 0] = prev[0] * i0 + prev[4] * i1 + prev[8] * i2 + prev[12] * i3;
                    dst[c * 4 + 1] = prev[1] * i0 + prev[5] * i1 + prev[9] * i2 + prev[13] * i3;
                    dst[c * 4 + 2] = prev[2] * i0 + prev[6] * i1 + prev[10] * i2 + prev[14] * i3;
                    dst[c * 4 + 3] = prev[3] * i0 + prev[7] * i1 + prev[11] * i2 + prev[15] * i3;
                }
                std::memcpy(prev, cur, 64);
                found.changed = true;
                found.keepRow(static_cast<uint32_t>(i));
            }
            return found;
        };
        const auto keep = [](EntrySpan& sp, const MotionFound& found) {
            const bool nonIdentity = found.nonHi > found.nonLo;
            if (!sp.movedThisFrame) sp.motionNonIdentity = false;
            else sp.motionCount = sp.count;
            if (nonIdentity) sp.motionNonIdentity = true;
            sp.motionLo = nonIdentity ? found.nonLo - sp.first : 0u;
            sp.motionHi = nonIdentity ? found.nonHi - sp.first : 0u;
        };

        // A span of a few rows is done here; a longer one's rows are walked
        // after, in chunks. (Queued too, 4000 moving plain meshes cost half
        // as much again: the queue and a second visit to each span.)
        constexpr uint32_t kShortRows = 16u;
        motionJobs_.clear();
        motionRows_.clear();
        for (auto& sp : entrySpans_) {
            // The rows that can hold a non-identity block or an earlier pose,
            // [motionLo, motionHi), are known while motionCount is the span's
            // count; the rows this frame's refresh changed are [rowsLo, rowsHi)
            // when it was ranged (refreshSpanMatrices). Every other row's block
            // is identity and stays so: its matrix did not change.
            const bool motionKnown = sp.motionCount == sp.count;
            const bool ranged = sp.rowsRanged && motionKnown;
            sp.rowsRanged = false;
            uint32_t a = 0u, b = sp.count;
            if (!sp.movedThisFrame) {
                if (!sp.motionNonIdentity) continue;
                if (motionKnown) {
                    a = std::min(sp.motionLo, sp.count);
                    b = std::min(sp.motionHi, sp.count);
                }
            } else if (ranged) {
                a = std::min(sp.rowsLo, sp.count);
                b = std::min(sp.rowsHi, sp.count);
                if (sp.motionHi > sp.motionLo) {
                    a = std::min(a, std::min(sp.motionLo, sp.count));
                    b = std::max(b, std::min(sp.motionHi, sp.count));
                }
            }
            b = std::max(a, b);
            const MotionJob job{&sp, sp.first + a, b - a,
                                sp.first + (ranged ? sp.rowsLo : 0u), sp.first + (ranged ? sp.rowsHi : sp.count)};
            if (b - a > kShortRows) {
                motionJobs_.push_back(job);
                motionRows_.add(b - a);
                continue;
            }
            const MotionFound found = motionRows(job, sp.first + a, sp.first + b);
            keep(sp, found);
            if (!found.changed) continue;
            // Joined to the range before it when that one is done too and ends here.
            if (!motionJobs_.empty() && !motionJobs_.back().span &&
                motionJobs_.back().first + motionJobs_.back().count == sp.first + a) {
                motionJobs_.back().count += b - a;
            } else {
                motionJobs_.push_back({nullptr, sp.first + a, b - a});
                motionRows_.add(0u);
            }
        }

        const unsigned chunks = vulkan::par::chunksFor(motionRows_.rowCount());
        if (motionChunkRuns_.size() < chunks) motionChunkRuns_.resize(chunks);
        vulkan::par::run(chunks, [&](unsigned chunk) {
            auto& runs = motionChunkRuns_[chunk];
            runs.clear();
            motionRows_.forRuns(chunk, chunks, [&](size_t k, uint32_t lo, uint32_t hi) {
                const MotionJob& job = motionJobs_[k];
                runs.push_back({k, motionRows(job, job.first + lo, job.first + hi)});
            });
        });

        // What the runs found, put together span by span in entry order.
        bool changedAny = false;
        unsigned chunk = 0;
        size_t at = 0;// the next run, in chunk `chunk`
        for (size_t k = 0; k < motionJobs_.size(); ++k) {
            const MotionJob& job = motionJobs_[k];
            bool changed = true;
            if (job.span) {
                MotionFound found;
                for (; chunk < chunks; ++chunk, at = 0) {
                    const auto& runs = motionChunkRuns_[chunk];
                    for (; at < runs.size() && runs[at].job == k; ++at) found.add(runs[at].found);
                    if (at < runs.size()) break;// the next job's
                }
                keep(*job.span, found);
                changed = found.changed;
            }
            if (changed) markMotionDirty(job.first, job.count);
            changedAny = changedAny || changed;
        }
        if (changedAny) ++motionScratchVersion_;
        profA.stop();

        // Upload only when this FIF slot doesn't already hold the current
        // scratch contents (a fully static scene uploads once per slot and
        // then never again). 64 B/entry, whole-array — a single moved span
        // re-copies every entry's block.
        if (motionUploadedVersion_[frame] != motionScratchVersion_) {
            THREEPP_CPUPROF("frame.G_uploadMotion");
            auto& dirty = motionDirty_[frame];
            if (dirty.whole || !dirty.any()) {
                uploadHostVisible(ctx->allocator(), motionMatBuffers[frame],
                                  motionScratch_.data(),
                                  motionScratch_.size() * sizeof(float));
            } else {
                // Only what changed since this slot's last upload.
                void* mapped = nullptr;
                check(vmaMapMemory(ctx->allocator(), motionMatBuffers[frame].alloc, &mapped),
                      "vmaMapMemory(motion ranges)");
                for (auto [first, last] : dirty.ranges) {
                    last = std::min<uint32_t>(last, count);
                    if (first >= last) continue;
                    const VkDeviceSize off = VkDeviceSize(first) * 64u, n = VkDeviceSize(last - first) * 64u;
                    std::memcpy(static_cast<uint8_t*>(mapped) + off, &motionScratch_[size_t(first) * 16u], n);
                    flushHostWrites(ctx->allocator(), motionMatBuffers[frame].alloc, off, n);
                }
                vmaUnmapMemory(ctx->allocator(), motionMatBuffers[frame].alloc);
            }
            dirty.clear();
            motionUploadedVersion_[frame] = motionScratchVersion_;
        }
    }

    // Seed the entry-aligned motion state to "no motion": scratch all
    // identity, prev = the entries' CURRENT world matrices (so the first
    // real move produces a correct one-frame delta, not a cold start).
    // Callers that can preserve cross-rebuild history overwrite prev slots
    // afterwards (see the identity remap in the full rebuild).
    void VulkanRenderer::Impl::seedMotionState(const std::vector<MeshEntry>& entries) {
        const size_t count = entries.size();
        motionScratch_.assign(count * 16u, 0.f);
        for (size_t i = 0; i < count; ++i) {
            motionScratch_[i * 16u + 0]  = 1.f;
            motionScratch_[i * 16u + 5]  = 1.f;
            motionScratch_[i * 16u + 10] = 1.f;
            motionScratch_[i * 16u + 15] = 1.f;
        }
        prevWorldByEntry_.resize(count);
        prevWorldValidByEntry_.assign(count, 1u);
        for (size_t i = 0; i < count; ++i)
            prevWorldByEntry_[i] = entries[i].worldMatrix;
        ++motionScratchVersion_;
        // New layout ⇒ every FIF slot's contents are stale regardless of
        // version equality (the buffers may have been reallocated too).
        motionUploadedVersion_.fill(motionScratchVersion_ - 1u);
        markMotionWhole();
    }

    // Upload meshMovedBits_ to meshMovedBitsBuffers[frame]. Caller must have
    // already waited the inFlight[frame] fence.
    void VulkanRenderer::Impl::uploadMeshMovedBits(uint32_t frame) {
        if (meshMovedBits_.empty()) return;
        const VkDeviceSize bytes = meshMovedBits_.size() * sizeof(uint32_t);
        const VkDeviceSize cap   = meshMovedBitsBufferCapacity[frame] * sizeof(uint32_t);
        // The shade reads these as "this object moved": a placed row (its slot
        // handed to another object, entryPlacedBits_) did not, so it is left out.
        bool anyPlaced = false;
        for (const uint32_t w : entryPlacedBits_)
            if (w != 0u) { anyPlaced = true; break; }
        if (anyPlaced) {
            movedBitsShadeScratch_.assign(meshMovedBits_.begin(), meshMovedBits_.end());
            const size_t n = std::min(movedBitsShadeScratch_.size(), entryPlacedBits_.size());
            for (size_t w = 0; w < n; ++w) movedBitsShadeScratch_[w] &= ~entryPlacedBits_[w];
            uploadHostVisible(ctx->allocator(), meshMovedBitsBuffers[frame],
                              movedBitsShadeScratch_.data(), std::min(bytes, cap));
            return;
        }
        uploadHostVisible(ctx->allocator(), meshMovedBitsBuffers[frame],
                          meshMovedBits_.data(), std::min(bytes, cap));
    }

    // The range gate's exposure term (the emitter buffer's header, v0.y). A
    // light of radiance Le and area A gives a surface d away at most the
    // irradiance Le·A/d²; a white surface shows that as Le·A/(π·d²) times the
    // exposure. Below kTau of display white (linear, before the tone curve:
    // 1/2048 is about one 8-bit step at black and nothing above it) the light
    // is not worth a sample there, so its range is d² = Le·A·gateK with
    // gateK = exposure/(π·kTau). The exposure is taken to the quarter stop
    // above, so auto-exposure rewrites the header a few times a second at
    // most and a range is never short. 0 = no gate (no usable exposure).
    float VulkanRenderer::Impl::emissiveGateK() const {
        constexpr float kTau = 1.0f / 2048.0f;
        const float exposure = currentExposure();
        if (!(exposure > 0.0f) || !std::isfinite(exposure)) return 0.0f;
        const float quarterStops = std::ceil(std::log2(exposure) * 4.0f);
        return std::exp2(quarterStops * 0.25f) / (3.14159265f * kTau);
    }

    // Walk visible entries, gather emissive triangles in world space, and
    // upload to emissiveTriBuffers[frame]. Per-tri 64-byte record:
    //   v0.xyz = world pos0,    v0.w = triangle area
    //   v1.xyz = world pos1,    v1.w = running cumPower (CDF)
    //   v2.xyz = world pos2,    v2.w = per-tri power (lum * area)
    //   emission.xyz = emissive*intensity, emission.w = the faces a ray finds it
    //   from: 0 both (DoubleSide, or transmissive), 1 the front, 2 the back (the
    //   path tracer's photons leave from those alone)
    // followed by a 64-byte HEADER (v0.x = emissive-instance count L, v0.y =
    // the range gate's exposure term, v0.z = the float index of the packed CDF,
    // v2 and emission = the entry index of lights
    // 0..7 when L <= kEmissiveCoverMaxLights, which is the instanceCustomIndex
    // a reflection hit reads, so the hit knows which light it is on) and, when
    // L <= kEmissiveGateMaxLights,
    // one 64-byte record per emissive INSTANCE (centre/radius, area-weighted
    // normal sum, CDF start, tri range, area, power, Le, gate): the shader's
    // range gate (a point no light reaches skips the emitter NEE) and, up to
    // kEmissiveCoverMaxLights, its coverage mode, which samples every light
    // instead of letting a few strata pick among them (emissive_lights.glsl).
    // Between the two caps a second record per instance follows, for the pick
    // that weighs every light at the shaded point (emPickBuild): v0.xyz centre,
    // v0.w radius, v1.xyz half the normal sum, v1.w 0, v2.xyz and
    // emission.xyz the matrix of emitterFacing (xx yy zz, xy xz yz), v2.w the
    // luminance of Le.
    // Last, the packed CDF: each triangle's v1.w again as one float, zero padded
    // to a whole record. The deferred shade binary-searches it (4 bytes from one
    // triangle to the next, not 64); the probe update and the path tracer search
    // v1.w. Capacity is sized on the whole record count.
    //
    // Under an emissive map a record is a triangle, or a piece of one, that the
    // map lights, with the mean of its texels as emission (EmitterTexture.hpp);
    // the header's v0.w is then where eight floats a triangle start behind the
    // CDF: its corners' uv and its entry (-1 for a record no map lights), from
    // which the path tracer's NEE reads the texel under its point. Behind those,
    // in a list with a table: each light's few large parts (EmitterPieces::few;
    // fast_glow.glsl), two floats a light, the first record and how many, eight
    // lights to a record, and then the parts, records as the triangles'.
    //
    // Over a list of up to kEmissiveCoverMaxLights lights, and one of more than
    // kEmissiveGateMaxLights, light points are drawn (emitter_points.comp): the
    // header's v1 is the corner their places are counted from and the step.
    //
    // Uniform-by-area within each tri × power-weighted picking across tris
    // gives a constant area-weighted-luminance pdf for closest_hit's NEE.
    //
    // Returns true when the buffer handle changed (capacity grew); caller
    // must then rewrite descriptor binding 14 for this frame's sets.
    bool VulkanRenderer::Impl::buildAndUploadEmissiveTris(uint32_t frame,
                                    const std::vector<MeshEntry>& entries) {
        THREEPP_CPUPROF("frame.E_emissiveTris");
        emissiveTriCountThisFrame_ = 0;
        emissiveTotalPowerThisFrame_ = 0.0f;
        const float gateK = emissiveGateK();

        // Fast path: nothing that affects the world-space emissive CDF
        // has changed since the last rebuild. World-space tri positions
        // depend on the EMITTERS' world matrices + emissive material values.
        // Camera motion does NOT invalidate. Bistro / Sponza static
        // frames hit this path and skip the per-tri walk entirely; the
        // walk is O(visible-emissive-meshes × tris) per frame and was
        // CPU-bound on Bistro before this cache.
        // Only a moved EMITTER counts (cachedEmissiveEntryBits_, recorded by
        // the last walk). Any moved bit used to count, and moved bits are
        // set every frame by bones, ocean displacement, grass wind, morphs
        // and physics, so one spinning non-emissive prop re-walked every
        // emissive triangle each frame: 0.02 -> 5.6 ms of CPU on the sweep
        // bench's night scene, 161 -> 84 fps. An entry that BECOMES an
        // emitter is not in the mask; a material change invalidates the
        // cache instead (ensureSceneBuilt's material patch), as does a
        // structural rebuild.
        bool emitterMoved = false;
        {
            const size_t nw = std::min(meshMovedBits_.size(), cachedEmissiveEntryBits_.size());
            for (size_t w = 0; w < nw && !emitterMoved; ++w)
                emitterMoved = (meshMovedBits_[w] & cachedEmissiveEntryBits_[w]) != 0u;
        }
        const bool entriesUnchanged = (cachedEmissiveEntryCount_ == entries.size());
        // The emitters are the ones the last walk met, wherever they are now.
        const bool sameEmitters = entriesUnchanged && cachedGlowOnlyVersion_ == glowOnlyVersion_ && !emitterPieces_.stale();
        // The fast mode has a list too long for the table in groups (EmitterGroups.hpp).
        const bool sameList = sameEmitters && (!cachedEmissiveLong_ || cachedEmissiveGrouped_ == fastMode_);
        if (!emitterMoved && sameList) {
            emissiveTriCountThisFrame_   = cachedEmissiveTriCount_;
            emissiveTotalPowerThisFrame_ = cachedEmissiveTotalPower_;
            if (cachedEmissiveTriCount_ == 0) {
                return false;// no emissives → nothing to upload
            }
            if (gateK != cachedEmissiveGateK_) {
                // The exposure moved: the header alone changes (v0.y).
                cachedEmissiveData_[static_cast<size_t>(cachedEmissiveTriCount_) * 16 + 1] = gateK;
                cachedEmissiveGateK_ = gateK;
                cachedEmissiveVersion_++;
            }
            if (emissiveBufferVersion_[frame] == cachedEmissiveVersion_) {
                // This frame's GPU buffer already holds the cached data.
                return false;
            }
            const bool grew = ensureEmissiveTriCapacity(
                    frame, static_cast<uint32_t>(cachedEmissiveData_.size() / 16));
            uploadHostVisible(ctx->allocator(), emissiveTriBuffers[frame],
                              cachedEmissiveData_.data(),
                              cachedEmissiveData_.size() * sizeof(float));
            emissiveBufferVersion_[frame] = cachedEmissiveVersion_;
            return grew;
        }

        // 16 floats per tri, in the last walk's spare buffer: a video walks
        // every frame, and megabytes of fresh pages each time are not free.
        std::vector<float> data = std::move(emitterScratch_);
        float cumPower = 0.0f;
        // Per-light records for the shader's COVERAGE mode (emissive_lights.glsl):
        // one per emissive INSTANCE, appended behind a header after the triangles.
        std::vector<float> lights;// 16 floats per light, kept only while under the cap
        lights.reserve(kEmissiveGateMaxLights * 16);
        std::vector<float> facing;// the second record per light, as long
        facing.reserve(kEmissiveGateMaxLights * 16);
        uint32_t lightCount = 0;// every emissive instance, capped or not
        // The entry each of the first kEmissiveCoverMaxLights lights is (the
        // header's v2, emission). -1 = none, or an index a float does not hold.
        static_assert(kEmissiveCoverMaxLights <= 8, "the emitter header has eight light slots");
        float lightEntry[8] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
        // Which entries this walk read as emitters: the fast path's gate.
        std::vector<uint32_t> emitterBits((entries.size() + 31u) / 32u, 0u);
        std::vector<uint32_t> emitterSpans;
        // The triangles a map lights: which record each is, its corners' uv and
        // its entry, for the path tracer's emitter NEE.
        std::vector<vulkan::EmitterMappedTri> mapped;
        std::vector<float>    parts;  // 16 floats each: the few parts of the lights in the table,
        std::vector<uint32_t> partsOf;// and how many each light has
        // What each instance's records are made from (EmitterKey). One whose
        // inputs are as the last walk met them takes its records over.
        std::vector<vulkan::EmitterBlock> blocks;
        std::unordered_map<uint32_t, size_t> blockOfEntry;// built when the order moved

        // `reuse` false: every span asked and every instance anew, for the check below.
        const auto walkEmitters = [&](bool reuse) {
        data.clear();
        data.reserve(std::max<size_t>(64 * 16, cachedEmissiveData_.size()));
        cumPower = 0.0f;
        lights.clear();
        facing.clear();
        parts.clear();
        partsOf.clear();
        lightCount = 0;
        std::fill(lightEntry, lightEntry + 8, -1.f);
        std::fill(emitterBits.begin(), emitterBits.end(), 0u);
        emitterSpans.clear();
        mapped.clear();
        blocks.clear();
        blocks.reserve(emitterBlocks_.size());

        // Per SPAN: the emissive verdict is a per-MESH fact, read off the
        // expansion-cached MaterialWithEmissive* (material pointer swaps force
        // a full expansion, so it can't dangle). The old per-entry walk paid a
        // material() shared_ptr + a cross-hierarchy dynamic_cast per INSTANCE
        // whenever anything in the scene moved — ~220 ms/frame on a 100k-
        // instance moving field with zero emissives.
        const bool known = reuse && sameEmitters;
        const size_t spans = known ? cachedEmissiveSpans_.size() : entrySpans_.size();
        for (size_t s = 0; s < spans; ++s) {
            const uint32_t spanIndex = known ? cachedEmissiveSpans_[s] : static_cast<uint32_t>(s);
            const EntrySpan& sp = entrySpans_[spanIndex];
            const auto& e0 = entries[sp.first];
            if (e0.isOverlay) continue;// raster-overlay only — no emissive contribution to the traced scene
            if (e0.sensorOnly) continue;// sensor target — lights nothing
            if (sp.hidden) continue;// hidden at run time (MeshEntry::hidden)
            if (!e0.mesh) continue;
            if (isGlowOnly(*e0.mesh)) continue;// glows, is not a light (setEmissiveCastsLight)
            const MaterialWithEmissive* em = e0.emissiveMat;
            if (!em) continue;
            const float emR = em->emissive.r * em->emissiveIntensity;
            const float emG = em->emissive.g * em->emissiveIntensity;
            const float emB = em->emissive.b * em->emissiveIntensity;
            const float emLum = 0.2126f * emR + 0.7152f * emG + 0.0722f * emB;
            if (emLum < 1e-6f) continue;
            emitterSpans.push_back(spanIndex);
            // The faces a camera ray finds it from (path_trace.comp's
            // cameraCandidateHits: a transmissive surface from both).
            float emSides = em->side == Side::Front ? 1.f : em->side == Side::Back ? 2.f : 0.f;
            const auto* emTr = dynamic_cast<const MaterialWithTransmission*>(em);
            const bool transmissive = emTr && emTr->transmission > 0.f;
            if (transmissive) emSides = 0.f;
            // A flat alpha blend or an additive card (the material desc's
            // ior-0 surfaces: not transmissive, Blending::Additive or
            // transparent below opacity 1) shows its emission on its opaque
            // share alone, its opacity, where path_trace.comp's camera path
            // does not pass it (blendPass): the emitter NEE and photons take
            // it from emission.w, packed over the sides as 65535ths of
            // 1 - opacity (0, and w the sides alone, for every other emitter).
            float emDim = 0.f;
            if (!transmissive &&
                (em->blending == Blending::Additive || (em->transparent && em->opacity < 1.f)))
                emDim = std::round((1.f - std::clamp(em->opacity, 0.f, 1.f)) * 65535.f);
            auto geomPtr = e0.mesh->geometry();
            if (!geomPtr) continue;
            auto* posAttr = geomPtr->getAttribute<float>("position");
            if (!posAttr) continue;
            const auto& positions = posAttr->array();
            const uint32_t vcount = static_cast<uint32_t>(posAttr->count());
            if (vcount < 3) continue;

            const auto* idxAttr = geomPtr->getIndex();
            const bool indexed = idxAttr != nullptr;
            const uint32_t triCount = indexed
                    ? static_cast<uint32_t>(idxAttr->count() / 3)
                    : vcount / 3;
            if (triCount == 0) continue;

            // Under an emissive map the mesh's lamps are what the map lights of
            // it, each with the mean of its texels (EmitterTexture.hpp). Null:
            // no map, or one whose pixels are not readable here; every triangle
            // then emits the constant.
            const vulkan::EmitterPieces* pieces = nullptr;
            if (em->emissiveMap && sp.first < geomDescsCached_.size() && entryMat(sp.first).emissiveTexIndex >= 0) {
                pieces = emitterPieces_.pieces(em->emissiveMap, *geomPtr, entryMat(sp.first).uvTransformEmissive);
            }

            // Everything this span's records are made from, instance aside.
            vulkan::EmitterKey key;
            key.radiance = {emR, emG, emB};
            key.dim = emDim;
            key.position = posAttr->id;
            key.positionRevision = posAttr->revision();
            if (idxAttr) {
                key.index = idxAttr->id;
                key.indexRevision = idxAttr->revision();
            }
            if (pieces) {
                key.mapped = true;
                key.map = em->emissiveMap->id;
                key.mapVersion = em->emissiveMap->version();
                if (const auto* uvAttr = geomPtr->getAttribute("uv")) {
                    key.uv = uvAttr->id;
                    key.uvRevision = uvAttr->revision();
                }
                std::copy_n(entryMat(sp.first).uvTransformEmissive, 9, key.uvTransform.begin());
            }

            for (uint32_t sj = 0; sj < sp.count; ++sj) {
            const uint32_t ei = sp.first + sj;
            const MeshEntry& en = entries[ei];
            emitterBits[ei >> 5u] |= 1u << (ei & 31u);
            const float* M = en.worldMatrix.data();// column-major 4x4
            auto xform = [&](float x, float y, float z, float& wx, float& wy, float& wz) {
                wx = M[0] * x + M[4] * y + M[8]  * z + M[12];
                wy = M[1] * x + M[5] * y + M[9]  * z + M[13];
                wz = M[2] * x + M[6] * y + M[10] * z + M[14];
            };
            const auto* indices = indexed ? idxAttr->array().data() : nullptr;
            // The world corners of the geometry's triangle t.
            const auto corners = [&](uint32_t t, float (&w)[3][3]) {
                uint32_t i0, i1, i2;
                if (indexed) {
                    i0 = indices[t * 3 + 0];
                    i1 = indices[t * 3 + 1];
                    i2 = indices[t * 3 + 2];
                } else {
                    i0 = t * 3 + 0;
                    i1 = t * 3 + 1;
                    i2 = t * 3 + 2;
                }
                if (i0 >= vcount || i1 >= vcount || i2 >= vcount) return false;
                xform(positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2],
                      w[0][0], w[0][1], w[0][2]);
                xform(positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2],
                      w[1][0], w[1][1], w[1][2]);
                xform(positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2],
                      w[2][0], w[2][1], w[2][2]);
                return true;
            };
            // The corners of a piece of the triangle whose own are w.
            const auto cornersOf = [](const vulkan::EmitterPiece& p, const float (&w)[3][3], float (&c)[3][3]) {
                for (int k = 0; k < 3; ++k) {
                    for (int a = 0; a < 3; ++a) {
                        c[k][a] = w[0][a] + (w[1][a] - w[0][a]) * p.bary[k][0] + (w[2][a] - w[0][a]) * p.bary[k][1];
                    }
                }
            };
            // A mirrored instance (det < 0) turns the world-space cross product
            // the photons take their front from (path_trace.comp tracePhoton)
            // to the face the ray finds as its back: facing is decided in object
            // space. Its sides swap, here and not in the TLAS flags.
            float sides = emSides;
            {
                const float det = M[0] * (M[5] * M[10] - M[9] * M[6]) - M[4] * (M[1] * M[10] - M[9] * M[2]) +
                                  M[8] * (M[1] * M[6] - M[5] * M[2]);
                if (det < 0.f && sides != 0.f) sides = 3.f - sides;
            }
            key.entry = ei;
            key.world = en.worldMatrix;
            key.sides = sides;
            // This instance's light record: its tri range in the CDF, total area,
            // area-weighted (outward) normal sum and bounding sphere.
            const uint32_t triBegin = static_cast<uint32_t>(data.size() / 16);
            const float    cumStart = cumPower;

            // The last walk's block of this entry: at the same place in the
            // list unless instances came or went.
            const vulkan::EmitterBlock* last = nullptr;
            if (reuse && !emitterBlocks_.empty()) {
                if (blocks.size() < emitterBlocks_.size() && emitterBlocks_[blocks.size()].key.entry == ei) {
                    last = &emitterBlocks_[blocks.size()];
                } else {
                    if (blockOfEntry.empty()) {
                        for (size_t b = 0; b < emitterBlocks_.size(); ++b)
                            blockOfEntry.emplace(emitterBlocks_[b].key.entry, b);
                    }
                    if (const auto it = blockOfEntry.find(ei); it != blockOfEntry.end()) last = &emitterBlocks_[it->second];
                }
            }

            vulkan::EmitterBlock block;
            if (last && last->key == key) {
                // Same inputs, same records: only the running sum is this walk's.
                block = *last;
                block.mapped = static_cast<uint32_t>(mapped.size());
                const auto first = cachedEmissiveData_.begin() + std::ptrdiff_t(last->record) * 16;
                data.insert(data.end(), first, first + std::ptrdiff_t(last->records) * 16);
                for (size_t r = triBegin; r < data.size() / 16; ++r) {
                    cumPower += data[r * 16 + 11];
                    data[r * 16 + 7] = cumPower;
                }
                for (uint32_t m = 0; m < last->mappedCount; ++m) {
                    vulkan::EmitterMappedTri t = emitterMapped_[last->mapped + m];
                    t.tri = t.tri - last->record + triBegin;
                    mapped.push_back(t);
                }
            } else {
                if (reuse) ++tlasStats_.emitterInstancesBuilt;
                block.key = key;
                block.mapped = static_cast<uint32_t>(mapped.size());
                constexpr float kInf = std::numeric_limits<float>::max();
                std::fill(block.boxMin, block.boxMin + 3, kInf);
                std::fill(block.boxMax, block.boxMax + 3, -kInf);
                auto bbAdd = [&](float x, float y, float z) {
                    const float p[3] = {x, y, z};
                    for (int c = 0; c < 3; ++c) {
                        block.boxMin[c] = std::min(block.boxMin[c], p[c]);
                        block.boxMax[c] = std::max(block.boxMax[c], p[c]);
                    }
                };

                // One emitter record of radiance r, g, b. False: no area.
                const auto add = [&](const float (&w)[3][3], float r, float g, float b, float lum, float minArea) {
                    const float ex = w[1][0] - w[0][0], ey = w[1][1] - w[0][1], ez = w[1][2] - w[0][2];
                    const float fx = w[2][0] - w[0][0], fy = w[2][1] - w[0][1], fz = w[2][2] - w[0][2];
                    const float cx = ey * fz - ez * fy;
                    const float cy = ez * fx - ex * fz;
                    const float cz = ex * fy - ey * fx;
                    const float area = 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
                    if (!(area > minArea)) return false;
                    const float power = lum * area;
                    cumPower += power;
                    block.area += area;
                    // area-weighted face normal
                    block.normal[0] += 0.5f * cx; block.normal[1] += 0.5f * cy; block.normal[2] += 0.5f * cz;
                    const float much = pieces ? lum : 1.f;
                    block.shines[0] += much * 0.5f * cx; block.shines[1] += much * 0.5f * cy; block.shines[2] += much * 0.5f * cz;
                    const float q = much * 0.25f / area;// (cx, cy, cz) is 2 area n
                    block.faces[0] += q * cx * cx; block.faces[1] += q * cy * cy; block.faces[2] += q * cz * cz;
                    block.faces[3] += q * cx * cy; block.faces[4] += q * cx * cz; block.faces[5] += q * cy * cz;
                    for (const auto& p : w) bbAdd(p[0], p[1], p[2]);

                    data.push_back(w[0][0]); data.push_back(w[0][1]); data.push_back(w[0][2]);
                    data.push_back(area);
                    data.push_back(w[1][0]); data.push_back(w[1][1]); data.push_back(w[1][2]);
                    data.push_back(cumPower);
                    data.push_back(w[2][0]); data.push_back(w[2][1]); data.push_back(w[2][2]);
                    data.push_back(power);
                    data.push_back(r); data.push_back(g); data.push_back(b);
                    data.push_back(sides + 4.f * emDim);
                    // Their radiance summed by area, and the gate's max(Le)·area, under a map.
                    block.leArea[0] += r * area; block.leArea[1] += g * area; block.leArea[2] += b * area;
                    block.gateArea += std::max({r, g, b}) * area;
                    return true;
                };
                float w[3][3];
                if (!pieces) {
                    for (uint32_t t = 0; t < triCount; ++t) {
                        if (corners(t, w)) add(w, emR, emG, emB, emLum, 1e-8f);
                    }
                } else {
                    uint32_t at = ~0u;
                    bool     ok = false;
                    for (const vulkan::EmitterPiece& p : pieces->all) {
                        if (p.tri != at) {
                            at = p.tri;
                            ok = corners(at, w);
                        }
                        if (!ok) continue;
                        const float r = emR * p.mean[0], g = emG * p.mean[1], b = emB * p.mean[2];
                        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        if (!(lum > 0.0f)) continue;// the factor has none of the map's colour
                        float piece[3][3];
                        cornersOf(p, w, piece);
                        const auto record = static_cast<uint32_t>(data.size() / 16);
                        // A piece is down to 1/256 of its triangle.
                        if (!add(piece, r, g, b, lum, 1e-11f)) continue;
                        mapped.push_back({record,
                                          {p.uv[0][0], p.uv[0][1], p.uv[1][0], p.uv[1][1], p.uv[2][0], p.uv[2][1]},
                                          static_cast<float>(ei)});
                    }
                }
                // A double-sided mesh that is no sheet (its normals cancel by more than
                // half): its sides are 3 (emissive_lights.glsl, emShownCos).
                const float net = std::sqrt(block.normal[0] * block.normal[0] + block.normal[1] * block.normal[1] +
                                            block.normal[2] * block.normal[2]);
                if (emSides == 0.f && !transmissive && net <= 0.5f * block.area) {
                    for (size_t d = size_t(triBegin) * 16u + 15u; d < data.size(); d += 16u) data[d] += 3.f;
                }
                block.ball = !pieces && vulkan::emitterBall(std::span<const float>(data).subspan(size_t(triBegin) * 16u), block);
            }
            block.record = triBegin;
            block.records = static_cast<uint32_t>(data.size() / 16) - triBegin;
            block.mappedCount = static_cast<uint32_t>(mapped.size()) - block.mapped;
            blocks.push_back(std::move(block));// (what is read of it from here on are numbers, and stays)
            const uint32_t triCnt = block.records;
            if (triCnt > 0) {
                const float ex = block.boxMax[0] - block.boxMin[0], ey = block.boxMax[1] - block.boxMin[1],
                            ez = block.boxMax[2] - block.boxMin[2];
                // Under a map: the lit area's mean radiance. A negative tri count
                // keeps a mesh too coarse for the point proxy (kEmProxyMinTris)
                // on its area strata, however many pieces the map cut it into, and a
                // quarter over a whole count marks a ball (emIsBall).
                const bool  coarse = pieces && triCount < kEmProxyMinTris;
                const float inv    = 1.0f / block.area;
                // Power back to area: what a lamp of the mean radiance would have to turn there.
                const float even   = pieces ? block.area / (0.2126f * block.leArea[0] + 0.7152f * block.leArea[1] + 0.0722f * block.leArea[2]) : 1.f;
                // What shines from its back has its normals turned to it.
                const float nSign  = (sides == 2.f ? -1.f : 1.f) * even;
                const float lf[16] = {0.5f * (block.boxMin[0] + block.boxMax[0]), 0.5f * (block.boxMin[1] + block.boxMax[1]),
                                      0.5f * (block.boxMin[2] + block.boxMax[2]), 0.5f * std::sqrt(ex * ex + ey * ey + ez * ez),
                                      nSign * block.shines[0], nSign * block.shines[1], nSign * block.shines[2], cumStart,
                                      static_cast<float>(triBegin), (coarse ? -1.f : 1.f) * static_cast<float>(triCnt) + (block.ball ? 0.25f : 0.f),
                                      block.area, cumPower - cumStart,
                                      pieces ? block.leArea[0] * inv : emR, pieces ? block.leArea[1] * inv : emG,
                                      pieces ? block.leArea[2] * inv : emB,
                                      pieces ? block.gateArea : std::max({emR, emG, emB}) * block.area};
                if (++lightCount <= (fastMode_ ? vulkan::kEmitterGroupsMost : kEmissiveGateMaxLights)) {
                    lights.insert(lights.end(), lf, lf + 16);
                    const size_t before = parts.size();
                    for (size_t i = 0; pieces && i < pieces->few.size(); ++i) {
                        const vulkan::EmitterPiece& p = pieces->few[i];
                        float w[3][3], c[3][3];
                        if (!corners(p.tri, w)) continue;
                        cornersOf(p, w, c);
                        const float le[3] = {emR * p.mean[0], emG * p.mean[1], emB * p.mean[2]};
                        // Its sides are its light's.
                        parts.insert(parts.end(), {c[0][0], c[0][1], c[0][2], 0.f, c[1][0], c[1][1], c[1][2], 0.f,
                                                   c[2][0], c[2][1], c[2][2], 0.f, le[0], le[1], le[2],
                                                   data[size_t(triBegin) * 16u + 15u]});
                    }
                    partsOf.push_back(static_cast<uint32_t>((parts.size() - before) / 16u));
                    float faces[6], m[6];
                    for (int i = 0; i < 6; ++i) faces[i] = even * block.faces[i];
                    vulkan::emitterFacing(faces, block.area, m);
                    // Both sides of a sheet show, sum A |n.w| of it: |M w| twice, and no
                    // term by its facing. The more its normals cancel, the more of its
                    // far sides are behind its near ones.
                    float half = 0.5f;
                    if (sides == 0.f) {
                        const float net = std::sqrt(lf[4] * lf[4] + lf[5] * lf[5] + lf[6] * lf[6]);
                        for (float& v : m) v *= 1.f + net * inv;
                        half = 0.f;
                    }
                    const float rec[16] = {lf[0], lf[1], lf[2], lf[3],
                                           half * lf[4], half * lf[5], half * lf[6], 0.f,
                                           m[0], m[1], m[2], 0.2126f * lf[12] + 0.7152f * lf[13] + 0.0722f * lf[14],
                                           m[3], m[4], m[5], 0.f};
                    facing.insert(facing.end(), rec, rec + 16);
                }
                if (lightCount <= kEmissiveCoverMaxLights && ei < (1u << 24u))
                    lightEntry[lightCount - 1] = static_cast<float>(ei);
            }
            }// per-entry (emissive spans only)
        }
        };// walkEmitters

        walkEmitters(true);
        // THREEPP_VULKAN_EMITTER_CHECK=1: the same walk keeping nothing, word for
        // word (it is what gets uploaded then).
        static const bool emitterCheck = vulkan::env::flag("THREEPP_VULKAN_EMITTER_CHECK");
        if (emitterCheck) {
            const auto keptData = data;
            const auto keptLights = lights;
            const auto keptFacing = facing;
            const auto keptMapped = mapped;
            walkEmitters(false);
            const auto differs = [](const auto& a, const auto& b) {
                return a.size() != b.size() ||
                       (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) != 0);
            };
            if (differs(keptData, data) || differs(keptLights, lights) || differs(keptFacing, facing) ||
                differs(keptMapped, mapped)) {
                ++tlasStats_.emitterCheckMismatches;
            }
        }
        emitterPieces_.endWalk();

        const uint32_t triCount = static_cast<uint32_t>(data.size() / 16);
        emissiveTriCountThisFrame_ = triCount;
        emissiveTotalPowerThisFrame_ = cumPower;
        uint32_t lightPoints = 0;
        // Tail: the header (light count, the range gate's exposure term, where the
        // packed CDF starts), then the per-light table, only under the cap the shader
        // reads it at (bigger scenes use the global pick, have no gate and skip the
        // bytes), then the packed CDF. pc.emissiveCount stays the TRIANGLE count
        // (the CDF search range).
        if (triCount > 0) {
            const bool table = lightCount <= kEmissiveGateMaxLights;
            if (table && lightCount > kEmissiveCoverMaxLights) lights.insert(lights.end(), facing.begin(), facing.end());
            // The packed CDF's first float, behind the header and the table. A
            // multiple of 16, so the header's float holds it exactly below 2^28.
            const size_t cdfFirst  = data.size() + 16u + (table ? lights.size() : 0u);
            const size_t cdfFloats = (size_t(triCount) + 15u) & ~size_t(15);
            // The mapped triangles' table, behind the CDF. 0 = none.
            const size_t uvFirst = mapped.empty() ? 0u : cdfFirst + cdfFloats;
            float hdr[16] = {static_cast<float>(lightCount), gateK, static_cast<float>(cdfFirst),
                             static_cast<float>(uvFirst)};// rest zero
            if (lightCount <= kEmissiveCoverMaxLights) std::copy(lightEntry, lightEntry + 8, hdr + 8);
            data.insert(data.end(), hdr, hdr + 16);
            if (table) data.insert(data.end(), lights.begin(), lights.end());
            // Each triangle's v1.w, packed and zero padded to a whole record.
            data.resize(cdfFirst + cdfFloats);
            for (size_t t = 0; t < triCount; ++t) data[cdfFirst + t] = data[t * 16u + 7u];
            if (uvFirst != 0u) {
                // Eight floats a triangle: its corners' uv and its entry, -1 for a
                // triangle no map lights.
                data.resize(uvFirst + ((size_t(triCount) * 8u + 15u) & ~size_t(15)), 0.0f);
                for (size_t t = 0; t < triCount; ++t) data[uvFirst + t * 8u + 6u] = -1.0f;
                for (const vulkan::EmitterMappedTri& m : mapped) {
                    float* d = &data[uvFirst + size_t(m.tri) * 8u];
                    std::copy(m.uv, m.uv + 6, d);
                    d[6] = m.entry;
                }
                if (table) {
                    const size_t index = data.size();
                    size_t       at    = index / 16u + (partsOf.size() + 7u) / 8u;
                    data.resize(at * 16u, 0.0f);
                    for (size_t l = 0; l < partsOf.size(); ++l) {
                        data[index + l * 2u]      = static_cast<float>(at);
                        data[index + l * 2u + 1u] = static_cast<float>(partsOf[l]);
                        at += partsOf[l];
                    }
                    data.insert(data.end(), parts.begin(), parts.end());
                }
            }
            if (!table || lightCount <= kEmissiveCoverMaxLights) {
                float lo[3], reach = 0.f;
                for (int c = 0; c < 3; ++c) {
                    float hi = std::numeric_limits<float>::lowest();
                    lo[c]    = std::numeric_limits<float>::max();
                    for (const vulkan::EmitterBlock& b : blocks) {
                        if (b.records == 0) continue;
                        lo[c] = std::min(lo[c], b.boxMin[c]);
                        hi    = std::max(hi, b.boxMax[c]);
                    }
                    reach = std::max(reach, hi - lo[c]);
                }
                // A list spread wider keeps the search (emPointsOpen): 2 mm a step.
                constexpr float kEmPointReach = 16384.f;
                if (reach > 0.f && reach <= kEmPointReach) {
                    lightPoints   = table ? 1u : 2u;
                    float* header = &data[size_t(triCount) * 16u];
                    std::copy(lo, lo + 3, header + 4);
                    header[7] = reach / static_cast<float>(kEmPointSteps);
                }
            }
            if (!table && fastMode_) {
                // The lights' few parts and the groups, behind all the rest; the header's v2 says where and how many.
                size_t part = data.size() / 16u;
                data.insert(data.end(), parts.begin(), parts.end());
                const std::span<const float> list(data);
                // How many lamps they are with those apart that are pieces of a mesh whose triangles lie apart.
                size_t count = 0;
                for (vulkan::EmitterBlock& b : blocks) {
                    if (b.records == 0) continue;
                    if (b.runs.empty() && !b.key.mapped && !b.ball) b.runs = vulkan::emitterRuns(list.subspan(size_t(b.record) * 16u, size_t(b.records) * 16u));
                    count += std::max<size_t>(b.runs.size(), 1u);
                }
                std::vector<vulkan::EmitterLamp> lamps;
                lamps.reserve(count);
                size_t l = 0;
                for (const vulkan::EmitterBlock& b : blocks) {
                    if (b.records == 0 || l == partsOf.size()) continue;
                    if (b.runs.size() > 1 && count <= vulkan::kEmitterGroupsMost) {
                        uint32_t from = 0;
                        for (const uint32_t to : b.runs) {
                            const size_t at = size_t(b.record) + from;
                            lamps.push_back(vulkan::emitterLamp(list.subspan(at * 16u, size_t(to - from) * 16u), at, at > 0 ? data[at * 16u - 9u] : 0.f));
                            from = to;
                        }
                    } else {
                        auto& [record, second, shown] = lamps.emplace_back();
                        std::copy_n(&lights[l * 16u], 16, record.begin());
                        std::copy_n(&facing[l * 16u], 16, second.begin());
                        second[7]  = static_cast<float>(part);
                        second[15] = static_cast<float>(partsOf[l]);
                        // A quarter of the area, and more of a sheet that shines from both sides (the matrix has that in it).
                        const float net  = std::sqrt(record[4] * record[4] + record[5] * record[5] + record[6] * record[6]);
                        const bool  both = second[4] == 0.f && second[5] == 0.f && second[6] == 0.f;
                        shown = 0.25f * (record[10] + (both ? net : 0.f));
                    }
                    part += partsOf[l++];
                }
                const size_t first = data.size() / 16u, nodes = lightCount == partsOf.size() ? vulkan::emitterGroups(lamps, data) : 0u;
                data[size_t(triCount) * 16u + 8u] = static_cast<float>(first);
                data[size_t(triCount) * 16u + 9u] = static_cast<float>(nodes);
            }
        }
        cachedEmissiveGateK_ = gateK;

        // Update cache regardless — non-emissive scenes still want
        // entriesUnchanged + 0-tri to short-circuit out of the walk.
        emitterScratch_               = std::move(cachedEmissiveData_);
        cachedEmissiveData_           = std::move(data);
        emitterBlocks_                = std::move(blocks);
        emitterMapped_                = std::move(mapped);
        cachedEmissiveTriCount_       = triCount;
        emissiveListPoints_           = lightPoints;
        cachedEmissiveTotalPower_     = cumPower;
        cachedEmissiveEntryCount_     = entries.size();
        cachedEmissiveEntryBits_      = std::move(emitterBits);
        cachedEmissiveSpans_          = std::move(emitterSpans);
        cachedGlowOnlyVersion_        = glowOnlyVersion_;
        cachedEmissiveLong_           = lightCount > kEmissiveGateMaxLights;
        cachedEmissiveGrouped_        = fastMode_;
        cachedEmissiveVersion_++;
        // Force per-frame upload below; mark this slot as up-to-date
        // after the memcpy, leaving the other slot stale until its turn.
        for (auto& v : emissiveBufferVersion_) v = 0;

        if (triCount == 0) return false;

        const bool grew = ensureEmissiveTriCapacity(
                frame, static_cast<uint32_t>(cachedEmissiveData_.size() / 16));

        uploadHostVisible(ctx->allocator(), emissiveTriBuffers[frame],
                          cachedEmissiveData_.data(),
                          cachedEmissiveData_.size() * sizeof(float));
        emissiveBufferVersion_[frame] = cachedEmissiveVersion_;
        return grew;
    }

    void VulkanRenderer::Impl::markRepaintedEmissiveMaps() {
        if (repaintedMaps_.empty()) return;
        constexpr uint64_t kQuietFrames = 30;
        std::vector<const Texture*> once;
        for (const Texture* map : repaintedMaps_) {
            const auto [it, first] = emissiveRepaintFrame_.try_emplace(map, frameSerial_);
            if (first || frameSerial_ - it->second > kQuietFrames) once.push_back(map);
            it->second = frameSerial_;
        }
        if (once.empty()) return;
        for (const EntrySpan& sp : entrySpans_) {
            if (sp.first >= lastVisibleEntries_.size()) continue;
            const MaterialWithEmissive* em = lastVisibleEntries_[sp.first].emissiveMat;
            if (!em || !em->emissiveMap ||
                std::find(once.begin(), once.end(), em->emissiveMap.get()) == once.end()) {
                continue;
            }
            const size_t lastW = (size_t(sp.first) + sp.count - 1) >> 5;
            if (lastW >= meshMovedBits_.size()) meshMovedBits_.resize(lastW + 1, 0u);
            for (uint32_t i = sp.first; i < sp.first + sp.count; ++i) meshMovedBits_[i >> 5] |= 1u << (i & 31u);
        }
    }

    void VulkanRenderer::Impl::setEmissiveCastsLight(const Object3D& obj, bool castsLight) {
        const bool changed = castsLight ? glowOnlyObjects_.erase(obj.id) != 0
                                        : glowOnlyObjects_.insert(obj.id).second;
        if (!changed) return;
        ++glowOnlyVersion_;// the emitter list is rebuilt on the next frame
        // The scene build stamps kGeomFlagGlowOnly from the set, but the
        // entries-indexed GeometryDesc mirror is only rewritten on a structural
        // rebuild, so republish the bit in place for an object already drawn.
        // Matched by the span's meshId, never through the entry's Mesh*: this
        // runs between frames, when the entries may name a mesh that has been
        // freed since (see lastVisibleEntries_).
        const size_t n = std::min(lastVisibleEntries_.size(), geomDescsCached_.size());
        for (const EntrySpan& sp : entrySpans_) {
            if (materialParts_.ownerId(sp.meshId) != obj.id) continue;
            for (size_t i = sp.first; i < size_t(sp.first) + sp.count && i < n; ++i) {
                if (lastVisibleEntries_[i].isOverlay) continue;
                const uint32_t f  = geomDescsCached_[i].flags;
                const uint32_t nf = castsLight ? (f & ~kGeomFlagGlowOnly) : (f | kGeomFlagGlowOnly);
                if (nf == f) continue;
                geomDescsCached_[i].flags = nf;
                markGeomDescsDirty(static_cast<uint32_t>(i));
            }
        }
    }

    // Grow motionMatBuffers[frame] in-place if the current scene's
    // instance count exceeds capacity. Returns true when the buffer
    // handle changed so the caller can rewrite binding 10. We grow with
    // 2× headroom to avoid thrashing on incremental scene growth.
    bool VulkanRenderer::Impl::ensureMotionMatCapacity(uint32_t frame, uint32_t needed) {
        if (needed <= motionMatBufferCapacity[frame]) return false;
        const uint32_t newCap = std::max<uint32_t>(needed, motionMatBufferCapacity[frame] * 2u);
        // Retired, not destroyed: a slot pool growth grows every frame's
        // buffer ahead of the fence waits, while the frames in flight read them.
        retire(std::move(motionMatBuffers[frame]));
        motionMatBuffers[frame] = createBuffer(
                ctx->allocator(), ctx->device(),
                /*size*/ newCap * 16 * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VMA_MEMORY_USAGE_AUTO,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);
        motionMatBufferCapacity[frame] = newCap;
        // New buffer is undefined; force the next upload to actually run,
        // and send it whole.
        motionUploadedVersion_[frame] = motionScratchVersion_ - 1u;
        motionDirty_[frame].markWhole();
        return true;
    }

    // Same dance as ensureMotionMatCapacity, but for the per-mesh
    // moved-bitmask SSBO at binding 21. `neededWords` is the number of
    // 32-bit words required to address every visible TLAS instance.
    bool VulkanRenderer::Impl::ensureMeshMovedBitsCapacity(uint32_t frame, uint32_t neededWords) {
        if (neededWords <= meshMovedBitsBufferCapacity[frame]) return false;
        const uint32_t newCap = std::max<uint32_t>(
                neededWords,
                static_cast<uint32_t>(meshMovedBitsBufferCapacity[frame] * 2u));
        retire(std::move(meshMovedBitsBuffers[frame]));// as above
        meshMovedBitsBuffers[frame] = createBuffer(
                ctx->allocator(), ctx->device(),
                /*size*/ newCap * sizeof(uint32_t),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VMA_MEMORY_USAGE_AUTO,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                        VMA_ALLOCATION_CREATE_MAPPED_BIT);
        meshMovedBitsBufferCapacity[frame] = newCap;
        return true;
    }

    // This frame's sub-pixel jitter, for both camera UBOs. updateCameraUbo and
    // uploadRasterCameraUbo each call it once per frame and get the same offset
    // (and leave the same FSR/DLSS stash): they read the same `haltonFrame_`,
    // which only advances at the end of uploadRasterCameraUbo. `ext` is the
    // render extent the gbuffer rasterizes at.
    void VulkanRenderer::Impl::cameraJitter(VkExtent2D ext, Camera& camera, float& jx, float& jy) {
        // Sub-pixel offset in [-0.5, +0.5] per axis. Halton(2,3) is the
        // industry-standard low-discrepancy sequence for primary AA.
        // Phase count scales with the upscale ratio (FSR2-style) so the
        // sequence covers the output grid when renderScale < 1.
        uint32_t phaseCount = jitterPhaseCount_(ext, viewOutExtent());
        // DLSS Ray Reconstruction asks for many more jitter positions than the
        // upscaler's 8 at native scale ("at least 32", the RR guide's 3.6).
        if (dlssRrWanted()) phaseCount = std::max(phaseCount, 32u);
#if defined(THREEPP_WITH_FSR)
        // When FSR is the active upscaler, drive the jitter from FSR's own
        // sequence (its phase count tracks the render/display ratio). The raster
        // and deferred cameras both read the same haltonFrame_ index this frame,
        // so overriding both keeps their sub-pixel offset identical — and matches
        // the dispatch jitterOffset (VulkanCoreRecord). Also stash the sub-pixel
        // offset + camera near/far/vertical-FOV for the dispatch (no camera there):
        // zero when the raster is unjittered (cameraJitterOn).
        if (useFsr() && fsr_) {
            phaseCount = static_cast<uint32_t>(
                    fsr_->jitterPhaseCount(ext.width, viewOutExtent().width));
            if (phaseCount == 0u) phaseCount = 1u;
            fsr_->jitterOffset(static_cast<int>(view().haltonFrame_ % phaseCount),
                               static_cast<int>(phaseCount), jx, jy);
            const bool jittered = cameraJitterOn();
            prepOut().fsrJitterX = jittered ? jx : 0.f;
            prepOut().fsrJitterY = jittered ? jy : 0.f;
            if (auto* pcam = dynamic_cast<PerspectiveCamera*>(&camera)) {
                prepOut().fsrCamNear = pcam->nearPlane;
                prepOut().fsrCamFar  = pcam->farPlane;
                prepOut().fsrCamFovY = pcam->fov * 3.14159265f / 180.f;// vertical FOV, radians
            } else if (auto* ocam = dynamic_cast<OrthographicCamera*>(&camera)) {
                // A parallel projection has no field of view. FSR only feeds
                // fovY into its disocclusion/reactivity heuristics, so hand it
                // the angle a perspective camera would need to cover the same
                // frustum height at the far plane — the closest equivalent,
                // and one that at least scales with the zoom instead of holding
                // whatever the last perspective frame left behind.
                prepOut().fsrCamNear = ocam->nearPlane;
                prepOut().fsrCamFar  = ocam->farPlane;
                const float halfH = 0.5f * std::abs(ocam->top - ocam->bottom);
                prepOut().fsrCamFovY = 2.f * std::atan(halfH / std::max(ocam->farPlane, 1e-3f));
            }
        } else
#endif
        {
            const uint32_t hi = (view().haltonFrame_ % phaseCount) + 1u;
            jx = halton_(hi, 2) - 0.5f;
            jy = halton_(hi, 3) - 0.5f;
        }
#if defined(THREEPP_WITH_DLSS)
        // DLSS consumes the built-in Halton sequence (jitterPhaseCount_'s
        // FSR2-style scaling matches DLSS's recommended phase count); stash the
        // sub-pixel offset for the dispatch (no camera at the record site),
        // zero when the raster is unjittered (cameraJitterOn).
        // When DLSS is active useFsr() is false, so jx/jy came from the built-in
        // branch above.
        if (useDlss()) {
            const bool jittered = cameraJitterOn();
            prepOut().dlssJitterX = jittered ? jx : 0.f;
            prepOut().dlssJitterY = jittered ? jy : 0.f;
            prepOut().dlssWorldToView = camera.matrixWorldInverse.elements;
            // The projection the raster ran with, unjittered: reverse-Z, as the
            // depth buffer RR is given (the shade's projInverse, inverted back).
            prepOut().dlssViewToClip  = reverseZVk(camera.projectionMatrix).elements;
        }
#endif
    }

    // Raster jitter gate, shared by both camera UBOs: the deferred camera's
    // jitter must match what the raster G-buffer was rendered with.
    //
    // MSAA G-buffer (gbufMsaaSamples_ > 1): rasterize UNJITTERED. The
    // hardware sample coverage replaces jitter as the geometry AA, and
    // an unjittered raster makes the dominant-sample resolve — and so
    // every edge pixel's surface classification and reconstruction
    // position — CONSTANT on a static viewMat. With jitter on, the whole
    // MSAA sample cloud translates as a unit each frame, so the
    // majority vote flips nearly as often as a point sample (measured:
    // dominant-of-4 under jitter cut edge flicker only ~7 %).
    // (Measured: keeping the jitter at msaa>1 for the renderScale<1
    // upsampler does NOT work — the upsampler re-amplifies the
    // jittered coverage flips and edge flicker returns at full
    // strength, 6.7k px/frame vs 5.1k at msaa=1. Unjittered MSAA
    // upsampling is STABLE; its trade is spatial softness, not noise.)
    // Event camera on its G-buffer (Shaded) source forces UNJITTERED
    // (eventCamReadsGbuf): event_shade reads the raw raster gbuf, and the
    // per-frame Halton coverage flip at silhouettes makes a STATIC scene emit
    // spurious +/- events every frame — the DVS "flickers with no motion". A
    // real event camera sees no jitter; transform/camera motion still flows
    // through motionMat, so genuine motion events are unaffected. The Final
    // source reads the post-TAA frame (jitter resolved) and leaves it on.
    // useFsr()/useDlss() force jitter on: both need it to reconstruct, even
    // under MSAA (which otherwise rasterizes unjittered), so the dispatch
    // jitterOffset matches the render. The gbuf-reading event camera still
    // wins (a real DVS sees no jitter).
    // setViewTaa(handle, false): unjittered raster, and the resolve
    // passes the current frame through (viewTaaOff).
    bool VulkanRenderer::Impl::cameraJitterOn() const {
        return !eventCamReadsGbuf() && !viewTaaOff() &&
               (useFsr() || useDlss() || gbufMsaaSamples_ <= 1);
    }

    void VulkanRenderer::Impl::updateCameraUbo(uint32_t frame, Camera& camera) {
        camera.updateMatrixWorld(true);

        // Stash tan(fovY/2) for the DoF focal-length derivation —
        // extracted from the projection matrix (proj[1][1] = 1/tan) so
        // it works for any camera type without a PerspectiveCamera cast.
        // Except an orthographic one, where proj[1][1] is 2/(top-bottom) — a
        // length, not a tangent — and the derivation is meaningless. The DoF
        // pass is skipped for that frame (a parallel projection has no lens),
        // so the last perspective value is simply left standing.
        if (!view().orthoFrame_ && std::abs(camera.projectionMatrix.elements[5]) > 1e-6f)
            prepOut().tanHalfFovY = 1.f / std::abs(camera.projectionMatrix.elements[5]);

        // ...and the SENSOR that FOV was derived from. threepp's
        // PerspectiveCamera already carries the film gauge (width, mm) and
        // derives the height from the aspect, so a real camera is specified
        // the real way — `cam.filmGauge = 6.3f; cam.setFocalLength(4.8f);`
        // for a 1/2.3" sensor with a 4.8 mm lens — and the DoF CoC then
        // agrees with the projection instead of assuming full frame.
        if (auto* pcam = dynamic_cast<PerspectiveCamera*>(&camera)) {
            const float filmH = pcam->getFilmHeight();// mm
            if (filmH > 1e-4f) prepOut().filmHeightM = filmH * 1e-3f;
        }

        // Pinhole intrinsics for cameraIntrinsics() — taken from the UNJITTERED
        // projection (the TAA sub-pixel offset is applied to the UBO copy
        // below, never to camera.projectionMatrix, so this is the lens the
        // dataset should be labelled with, not this frame's dithered one).
        // elements[8]/[9] are the frustum skew, non-zero under filmOffset /
        // setViewOffset — carrying them keeps the principal point correct
        // for an off-centre sensor.
        // Multiplying the overscan factor back out recovers the OUTPUT camera:
        // render() widened proj[0]/proj[5] by 1/overscan for this frame, and
        // the intrinsics must describe the lens the user configured, not the
        // wider frustum we rendered to fill its corners. Overscan does not move
        // the principal point, so the skew terms need no correction.
        const float osc = effectiveOverscan();
        prepOut().projP0 = camera.projectionMatrix.elements[0] * osc;
        prepOut().projP5 = camera.projectionMatrix.elements[5] * osc;
        prepOut().projP8 = camera.projectionMatrix.elements[8];
        prepOut().projP9 = camera.projectionMatrix.elements[9];

        float data[40];
        std::memcpy(data + 0,  camera.matrixWorld->elements.data(), 64);
        // Reverse-Z projInverse (matches the reverse-Z VP the raster uses) so
        // depth reconstruction (deferred worldFromDepth, hybrid primary) is
        // consistent with the reverse-Z depth buffer.
        Matrix4 vkProjInv = reverseZVk(camera.projectionMatrix);
        vkProjInv.invert();
        std::memcpy(data + 16, vkProjInv.elements.data(), 64);

        // Per-frame Halton(2,3) jitter (cameraJitter) — must match what
        // uploadRasterCameraUbo computes for THIS frame so the deferred shade's
        // hybrid primary direction lands on the same surface the raster
        // jittered to. uploadRasterCameraUbo runs after this and uses the same
        // `haltonFrame_` value before incrementing, so both ubos see
        // identical jitter. Without this, the shade reconstructs V from
        // pixel-center every frame → reflection direction frozen →
        // low-roughness metals show "lines" because TAA accumulates the
        // same env tap each frame instead of integrating.
        // Render extent: the jitter is a sub-pixel offset, so the pixel
        // size in clip space (2/width) must use the resolution the deferred
        // shade + the raster gbuffer actually run at, not the swapchain extent.
        const VkExtent2D ext = renderExtent();
        float jx, jy;
        cameraJitter(ext, camera, jx, jy);
        // MSAA G-buffer rasterizes UNJITTERED (see cameraJitterOn) —
        // this UBO's jitter must match or every consumer reconstructing
        // with cam.jitter (deferred_shade worldPos, hybrid V) lands
        // off the rasterized surface, so this is uploadRasterCameraUbo's gate.
        const bool rasterJitterOn = cameraJitterOn();
        const float jClipX = rasterJitterOn ? 2.f * jx / float(ext.width)  : 0.f;
        const float jClipY = rasterJitterOn ? 2.f * jy / float(ext.height) : 0.f;
        data[32] = jClipX;
        data[33] = jClipY;
        // .zw = previous frame's jitter so the deferred shade's hybrid
        // reproject can correct the bilinear tap by (prev - curr) pixels.
        // The raster path tracks this in rasterPrevJitter_; this camera UBO
        // upload runs before the raster upload, so rasterPrevJitter_ here
        // still holds the PREVIOUS frame's value (which is exactly what we
        // want). First frame: self-seed to curr so the delta is zero.
        data[34] = view().rasterPrevJitterValid_ ? view().rasterPrevJitter_[0] : jClipX;
        data[35] = view().rasterPrevJitterValid_ ? view().rasterPrevJitter_[1] : jClipY;

        // camAux — the two things a shader cannot get from the matrices alone
        // cheaply. .x flags a PARALLEL projection: under one the primary rays
        // share a direction and each pixel has its OWN origin, so every ray the
        // shade builds from the eye point (view vector, fog leg, sky ray, cloud
        // march) has to be rebuilt from that pixel's ray instead. .yzw is the
        // camera's world-space forward, which IS that shared direction — the
        // -Z column of matrixWorld (col2 points backward). Zero-length only for
        // a degenerate camera matrix; the shaders never read it unless .x is 1.
        {
            const auto& wme = camera.matrixWorld->elements;
            float fx = -wme[8], fy = -wme[9], fz = -wme[10];
            const float len = std::sqrt(fx * fx + fy * fy + fz * fz);
            if (len > 1e-12f) { fx /= len; fy /= len; fz /= len; }
            data[36] = view().orthoFrame_ ? 1.f : 0.f;
            data[37] = fx;
            data[38] = fy;
            data[39] = fz;
        }

        uploadHostVisible(ctx->allocator(), view().cameraUbos[frame], data, sizeof(data));
    }

    // Reads the camera's world matrices as updateCameraUbo left them this frame
    // and must not update them: prepareShadowMaps reads the same camera on
    // another thread, and Camera::updateMatrixWorld rewrites matrixWorldInverse
    // in place even when nothing moved.
    void VulkanRenderer::Impl::uploadRasterCameraUbo(uint32_t frame, Camera& camera) {
        // VP_unjittered = projection * viewMat, viewMat = matrixWorldInverse.
        Matrix4 viewMat, proj;
        std::memcpy(viewMat.elements.data(),
                    camera.matrixWorldInverse.elements.data(), 64);
        // Reverse-Z projection (near→1, far→0) — feeds the gbuffer VP AND
        // currVPunjit_ (overlay depth prepass). Depth clear + compares flipped
        // to match (see recordRasterGbufPass clears + pipeline depthCompareOp).
        proj = reverseZVk(camera.projectionMatrix);
        Matrix4 vpUnj;
        vpUnj.multiplyMatrices(proj, viewMat);

        // Render extent — jitter + the .zw = 1/resolution this writes
        // into the raster camera UBO must match the resolution the
        // gbuffer rasterizes at (see updateCameraUbo for the rationale).
        const VkExtent2D ext = renderExtent();
        // Same offset updateCameraUbo got this frame (same haltonFrame_).
        float jx, jy;
        cameraJitter(ext, camera, jx, jy);
        // Map sub-pixel offset to clip-space: one pixel spans 2/width of
        // NDC (NDC ∈ [-1, +1]), so a 1-pixel jitter is 2/width in clip x.
        //
        // Raster jitter ON: sub-pixel Halton coverage + temporal accumulation
        // = proper TAA/TSR (replaces FXAA). It was once off by default: the
        // per-frame coverage flip at silhouettes showed up as black-pixel
        // stippling on moving objects (1-spp env taps on the "uncovered"
        // half-frame). That flicker came from a loose RGB AABB history clamp;
        // the resolve now uses a YCoCg variance clip (tighter history
        // rejection) to suppress it. Static views converge to clean AA over
        // the jitter cycle (jitterPhaseCount_: 8 phases at native resolution,
        // more when upscaling).
        // The gate (MSAA, the event camera, FSR/DLSS, setViewTaa) is shared
        // with updateCameraUbo: see cameraJitterOn.
        const bool rasterJitterOn = cameraJitterOn();
        const float jClipX = rasterJitterOn ? 2.f * jx / float(ext.width)  : 0.f;
        const float jClipY = rasterJitterOn ? 2.f * jy / float(ext.height) : 0.f;
        // Stash the raw texel-unit jitter for the TAA resolve's current-
        // sample jitter cancellation (the "taa" pass passes it into
        // recordResolve; see taaJitterTexels_'s member comment). Zero when
        // unjittered so the resolve collapses to its exact pre-fix math.
        view().taaJitterTexels_[0] = rasterJitterOn ? jx : 0.f;
        view().taaJitterTexels_[1] = rasterJitterOn ? jy : 0.f;

        // Apply jitter by shifting the projection matrix's m02/m12 (the
        // entries that translate the projected NDC). For a column-major
        // 4x4 stored in elements[c*4 + r], that's elements[8] (col=2,row=0)
        // and elements[9] (col=2,row=1). Those entries multiply the VIEW-space
        // z on the way into clip.x/clip.y, and clip.w is -z_view under a
        // perspective projection — so the shear lands as a constant -jClip in
        // NDC at every depth (the sign the deferred shade undoes by ADDING
        // cam.jitter.xy back to the pixel's NDC).
        //
        // A PARALLEL projection has clip.w == 1, so those same entries would
        // scale with z_view instead: a sub-pixel offset that grows with
        // distance. The translation entries m03/m13 — elements[12] and [13] —
        // are the ones that shift NDC by a constant there, and they land it
        // with the OPPOSITE sign (they add straight into clip, no negated w to
        // divide by), so the offset is negated to keep the NDC shift identical
        // in both. Getting this sign wrong is not subtle: the shade then
        // reconstructs worldPos a pixel off the surface it shades, its ambient
        // rays start under the geometry and every one of them is occluded —
        // black bands across a lit ground.
        Matrix4 projJ;
        std::memcpy(projJ.elements.data(), proj.elements.data(), 64);
        if (view().orthoFrame_) {
            projJ.elements[12] -= jClipX;
            projJ.elements[13] -= jClipY;
        } else {
            projJ.elements[8]  += jClipX;
            projJ.elements[9]  += jClipY;
        }
        Matrix4 vpJ;
        vpJ.multiplyMatrices(projJ, viewMat);

        RasterCameraData ubo{};
        std::memcpy(ubo.currVPjittered,   vpJ.elements.data(),  64);
        std::memcpy(ubo.currVPunjittered, vpUnj.elements.data(), 64);
        // Mirror to the view's cache for recordHybridOverlay — the overlay
        // pass records inside the frame graph, without direct
        // access to the camera; it needs the same unjittered VP that
        // the raster prepass + TAA used so wireframes register pixel-
        // exact with the post-TAA rendered silhouette.
        std::memcpy(view().currVPunjit_.data(), vpUnj.elements.data(), 64);
        // Mirror the unjittered viewMat + reverse-Z projection separately for
        // the particle billboard pass (it can't use the combined VP — see
        // currViewUnjit_/currProjUnjit_).
        std::memcpy(view().currViewUnjit_.data(), viewMat.elements.data(), 64);
        std::memcpy(view().currProjUnjit_.data(), proj.elements.data(), 64);
        // First frame: self-seed prevVP so motion vectors are zero. The
        // following frame picks up the real history.
        std::memcpy(ubo.prevVP,
                    view().rasterPrevVPValid_ ? view().rasterPrevVP_ : vpUnj.elements.data(),
                    64);
        ubo.jitter[0] = jClipX;
        ubo.jitter[1] = jClipY;
        ubo.jitter[2] = 1.f / float(ext.width);
        ubo.jitter[3] = 1.f / float(ext.height);
        // First frame: self-seed prev jitter to curr so motion vec for
        // static surfaces is exactly zero (no spurious offset on cold start).
        ubo.prevJitter[0] = view().rasterPrevJitterValid_ ? view().rasterPrevJitter_[0] : jClipX;
        ubo.prevJitter[1] = view().rasterPrevJitterValid_ ? view().rasterPrevJitter_[1] : jClipY;
        // .z: the G-buffer's switches (gbuffer.frag), packed here because
        // prevJitter.zw was otherwise unread by any gbuffer shader. Bit 0: the
        // stochastic tiling's exact lattice hash (setStochasticTilingIntegerHash).
        // Bit 1: the triangle view (setTriangleView). .w: frame counter for the alpha-blend
        // screen-door's per-frame decorrelation (alphaHash). The hash used to
        // fold cam.jitter alone, but rasterJitterOn above zeroes the jitter in
        // exactly the msaa>1 non-upscaler case — the dither froze bit-identical
        // every frame and the screen-door never converged under TAA. Wrapped at
        // 1024 so the float is always exact.
        ubo.prevJitter[2] = (stochasticTilingIntegerHash_ ? 1.f : 0.f) + (triangleView_ ? 2.f : 0.f);
        ubo.prevJitter[3] = static_cast<float>(view().haltonFrame_ & 1023u);
        // The rotor downwash (uploadDownwash, earlier this frame): the
        // G-buffer's rings on a `ripples` material read it by address.
        ubo.downwash[0] = static_cast<uint32_t>(downwashAddr_ & 0xffffffffull);
        ubo.downwash[1] = static_cast<uint32_t>(downwashAddr_ >> 32);
        ubo.downwash[2] = downwashAddr_ != 0 ? downwashCount_ : 0u;
        ubo.downwash[3] = 0u;
        // The eye, for what goes by the distance from it (the ground's far tint).
        ubo.eye[0] = camera.matrixWorld->elements[12];
        ubo.eye[1] = camera.matrixWorld->elements[13];
        ubo.eye[2] = camera.matrixWorld->elements[14];
        ubo.eye[3] = 1.f;
        // The ground the sea wets (gbuffer.frag): the shore's depth and the
        // water's rest level.
        ubo.shore[0] = static_cast<uint32_t>(oceanShoreAddr_ & 0xffffffffull);
        ubo.shore[1] = static_cast<uint32_t>(oceanShoreAddr_ >> 32);
        ubo.shore[2] = std::bit_cast<uint32_t>(oceanWaterOrigin_.y);
        ubo.shore[3] = 0u;
        // The water's mirror view clips what lies under the water plane; every
        // other view keeps the zero plane (keeps everything).
        if (view().waterMirror) {
            for (int i = 0; i < 4; ++i) ubo.clipPlane[i] = waterMirrorPlane_[i];
            // ...and hands the primary's shade its camera (binding 94): the
            // jittered projection it rasterised with, so a depth it stored
            // unprojects onto the surface it drew. The inverses are taken here
            // once rather than per pixel.
            const VkExtent2D mext = renderExtent();
            Matrix4 projInv = projJ;
            projInv.invert();
            GpuWaterMirrorUbo mu{};
            std::memcpy(mu.viewInverse, camera.matrixWorld->elements.data(), 64);
            std::memcpy(mu.projInverse, projInv.elements.data(), 64);
            std::memcpy(mu.view, viewMat.elements.data(), 64);
            std::memcpy(mu.proj, projJ.elements.data(), 64);
            mu.info[0] = 1.f;
            mu.info[1] = static_cast<float>(mext.width);
            mu.info[2] = static_cast<float>(mext.height);
            uploadHostVisible(ctx->allocator(), waterMirrorUbos_[frame], &mu, sizeof(mu));
        }

        uploadHostVisible(ctx->allocator(), view().rasterCameraUbos[frame], &ubo, sizeof(ubo));

        // Far-plane reprojection for the TAA sky path — must be built
        // BEFORE rasterPrevVP_ rolls over to this frame's VP.
        {
            Matrix4 invCurr;
            invCurr.copy(vpUnj).invert();
            Matrix4 prevVPm;
            std::memcpy(prevVPm.elements.data(),
                        view().rasterPrevVPValid_ ? view().rasterPrevVP_ : vpUnj.elements.data(), 64);
            Matrix4 sky;
            sky.multiplyMatrices(prevVPm, invCurr);
            std::memcpy(view().taaSkyReproj_.data(), sky.elements.data(), 64);
        }
        // Reverse-Z viewMat-depth linearization (A,B,C,D) for the TAA depth
        // disocclusion gate: viewZ = (A·d + B)/(C·d + D), from the inverse
        // reverse-Z projection's z/w rows. Mirrors deferred_shade's
        // cam.projInverse Z unprojection so both passes gate identically.
        {
            Matrix4 projInv;
            projInv.copy(proj).invert();
            const auto& pe = projInv.elements;// column-major [col*4 + row]
            view().taaDepthLin_ = {pe[10], pe[14], pe[11], pe[15]};
        }
        std::memcpy(view().rasterPrevVP_, vpUnj.elements.data(), 64);
        view().rasterPrevVPValid_ = true;
        view().rasterPrevJitter_[0] = jClipX;
        view().rasterPrevJitter_[1] = jClipY;
        view().rasterPrevJitterValid_ = true;
        // Camera world motion (translation + forward rotation) for the
        // deferred reflection policy — see the member comment.
        {
            const auto& mw = camera.matrixWorld->elements;
            const float pos[3] = {mw[12], mw[13], mw[14]};
            const float fwd[3] = {-mw[8], -mw[9], -mw[10]};// -Z column = viewMat dir
            if (view().deferredCamPrevValid_) {
                const float dx = pos[0] - view().deferredCamPrevPos_[0];
                const float dy = pos[1] - view().deferredCamPrevPos_[1];
                const float dz = pos[2] - view().deferredCamPrevPos_[2];
                view().deferredCamDeltaLen_ = std::sqrt(dx * dx + dy * dy + dz * dz);
                const float c = std::clamp(fwd[0] * view().deferredCamPrevFwd_[0] +
                                                   fwd[1] * view().deferredCamPrevFwd_[1] +
                                                   fwd[2] * view().deferredCamPrevFwd_[2],
                                           -1.f, 1.f);
                prepOut().deferredCamRotAngle = std::acos(c);
            } else {
                view().deferredCamDeltaLen_ = 0.f;
                prepOut().deferredCamRotAngle = 0.f;
            }
            std::memcpy(view().deferredCamPrevPos_, pos, sizeof(pos));
            std::memcpy(view().deferredCamPrevFwd_, fwd, sizeof(fwd));
            view().deferredCamPrevValid_ = true;
        }
        // Free-running jitter index, one per view (ViewContext::haltonFrame_).
        // The active Halton period is derived
        // per-read from the upscale ratio (jitterPhaseCount_) and applied as
        // a modulo, so the sequence length tracks renderScale instead of a
        // fixed 16. uint32 wrap is harmless — the modulo re-bases each frame.
        view().haltonFrame_ = view().haltonFrame_ + 1u;

        // Refresh the per-frame descriptor set. Bindings 0-2 and 5 (UBO,
        // motionMat, the material table, the GeometryDescs) are tiny, and the
        // buffer handles can change (growth) when the scene's instance or
        // material count increases — rewriting them every frame absorbs that
        // automatically.
        VkDescriptorBufferInfo ubInfo{};
        ubInfo.buffer = view().rasterCameraUbos[frame].handle;
        ubInfo.offset = 0;
        ubInfo.range  = sizeof(RasterCameraData);

        VkDescriptorBufferInfo mmInfo{};
        mmInfo.buffer = motionMatBuffers[frame].handle;
        mmInfo.offset = 0;
        mmInfo.range  = VK_WHOLE_SIZE;

        VkDescriptorBufferInfo matsInfo{};
        matsInfo.buffer = materialDescsBuffers[frame].handle;
        matsInfo.offset = 0;
        matsInfo.range  = VK_WHOLE_SIZE;

        // The fragment shader's way from an entry to its material record.
        VkDescriptorBufferInfo geomsInfo{};
        geomsInfo.buffer = geometryDescsBuffers[frame].handle;
        geomsInfo.offset = 0;
        geomsInfo.range  = VK_WHOLE_SIZE;

        // The swaying instances' shear rows (VulkanCoreSway.cpp).
        VkDescriptorBufferInfo swayInfo{};
        swayInfo.buffer = swayRowsBuffer(frame);
        swayInfo.offset = 0;
        swayInfo.range  = VK_WHOLE_SIZE;

        VkWriteDescriptorSet writes[6]{};
        writes[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet          = view().rasterDescSets[frame];
        writes[0].dstBinding      = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].pBufferInfo     = &ubInfo;
        writes[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet          = view().rasterDescSets[frame];
        writes[1].dstBinding      = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo     = &mmInfo;
        writes[2].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet          = view().rasterDescSets[frame];
        writes[2].dstBinding      = 2;
        writes[2].descriptorCount = 1;
        writes[2].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].pBufferInfo     = &matsInfo;
        writes[3].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstSet          = view().rasterDescSets[frame];
        writes[3].dstBinding      = 5;
        writes[3].descriptorCount = 1;
        writes[3].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[3].pBufferInfo     = &geomsInfo;
        writes[4].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[4].dstSet          = view().rasterDescSets[frame];
        writes[4].dstBinding      = 6;
        writes[4].descriptorCount = 1;
        writes[4].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[4].pBufferInfo     = &swayInfo;
        uint32_t writeCount = 5;

        // Binding 3 — the bindless material-texture array (same VkImage/
        // VkSampler handles the deferred shade sees at its own binding 8,
        // white-default padded). Its contents are identical frame-to-frame and only
        // change when the scene texture table is rebuilt, which sets
        // rasterMatTexValid_ to 0 (see the member declaration). Skip the
        // 2048-element write + the ~48 KB fillMaterialTextureInfos array
        // fill on every frame the table is unchanged for this slot (the
        // common case). matTexInfos must outlive the vkUpdateDescriptorSets
        // call below, so it is declared here in function scope.
        std::array<VkDescriptorImageInfo, kMaxMaterialTextures> matTexInfos{};
        if (view().rasterMatTexValid_[frame] == 0) {
            fillMaterialTextureInfos(matTexInfos);
            writes[5].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[5].dstSet          = view().rasterDescSets[frame];
            writes[5].dstBinding      = 3;
            writes[5].dstArrayElement = 0;
            writes[5].descriptorCount = kMaxMaterialTextures;
            writes[5].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[5].pImageInfo      = matTexInfos.data();
            writeCount = 6;
            view().rasterMatTexValid_[frame] = 1;
        }
        vulkan::updateDescriptorSets(ctx->device(), writeCount, writes, 0, nullptr);
    }

    void VulkanRenderer::Impl::createLightsUbos() {
        for (auto& b : lightsUbos) {
            b = createBuffer(
                    ctx->allocator(), ctx->device(),
                    sizeof(GpuLightsUbo),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
        // Clustered-light buffers: the full point/spot list (CPU-filled)
        // + the per-cell index grid (cluster_build.comp writes it).
        for (auto& b : clusterLightsBuffers) {
            b = createBuffer(
                    ctx->allocator(), ctx->device(),
                    sizeof(GpuClusterLight) * kMaxClusterLights,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
        for (auto& b : clusterGridBuffers) {
            b = createBuffer(
                    ctx->allocator(), ctx->device(),
                    sizeof(uint32_t) * (kClusterCells * (kClusterMaxPerCell + 1) + kLampGridHeaderWords +
                                        kLampGridCellCount * kLampGridStride),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    0);// device-local: GPU write (cull) → GPU read (shade)
        }
    }

    // Walk the scene each frame for AmbientLight + DirectionalLight; pack
    // into the per-frame lights UBO. Direction is computed from the
    // light's world-space position toward its (possibly defaulted) target,
    // mirroring three.js's DirectionalLight.target convention. The shader
    // expects the L vector (toward the light), so we negate.
    void VulkanRenderer::Impl::updateLightsUbo(uint32_t frame, Object3D& scene, Camera& camera) {
        // No scene.updateMatrixWorld() here: ensureSceneBuilt brought the graph
        // current earlier in this render(), and a second walk visits every node
        // even when nothing moved. A census light is in that graph, so its
        // position is read off its world matrix; what may be outside it (the
        // fire lights, a light's target) is read through getWorldPosition,
        // which brings its own chain up to date.

        GpuLightsUbo ubo{};
        // Dir light 0's shadow settings for the shadow maps (shadowSun_).
        ShadowSun sun{};

        // Uncapped point/spot collection for the clustered path. The cull
        // radius bounds each light's influence for the cluster test: the
        // authored range when set, else the distance where the 1/d^decay
        // falloff drops below 0.005 (range 0 = infinite in three.js). With
        // decay 0 it never does, and such a lamp is in every cell; the cap
        // only keeps the square finite. Zero-power lights get cullRadius 0
        // → in no cell.
        auto& clusterCollect = clusterCollect_;
        clusterCollect.clear();
        auto& clusterSrc = clusterSrc_;// each record's light (the shadow-map lamp slots)
        clusterSrc.clear();
        const auto clusterCullRadius = [](const GpuClusterLight& r) {
            if (r.range > 0.f) return r.range;
            const float L = std::max({r.color[0], r.color[1], r.color[2]});
            if (L <= 0.f) return 0.f;
            constexpr float kEndless = 1e18f;
            if (r.decay <= 0.f) return kEndless;
            return std::min(std::pow(L / 0.005f, 1.f / r.decay), kEndless);
        };

        // Physical light units (setPhysicalLightUnits): point/spot
        // intensities are luminous FLUX (lumens) and convert to the
        // intensity the falloff math expects — candela Φ/4π for points,
        // Φ/π for spots (Frostbite's convention: brightness is invariant
        // under cone-angle edits). Dir lights are lux and rect lights
        // nits — both already the unit the shading math consumes, so
        // they pass through. Legacy mode: all scales 1.0, byte-identical.
        const float pointUnitScale = physicalLightUnits_ ? 1.f / (4.f * math::PI) : 1.f;
        const float spotUnitScale  = physicalLightUnits_ ? 1.f / math::PI : 1.f;

        // The census's lights: a hidden parent prunes its child lights too.
        // (A LightProbe is one and has no case in the switch.)
        // An AmbientLight's or HemisphereLight's colour x intensity is IRRADIANCE (three.js
        // r155+, GLRenderer): a white surface under a white 1.0 reflects 1/pi. The shading
        // here adds lights.ambient to the environment's RADIANCE, so it carries E/pi. With
        // Renderer::useLegacyLights GL multiplies the irradiance by pi, which is the value
        // as it is.
        const float ambientScale = useLegacyLights_ ? 1.f : 1.f / math::PI;
        // A point light into the uncapped list; `unitScale` turns its intensity into the one the falloff math expects.
        // `inGraph`: the light is a census light, its world matrix current (else it is read through getWorldPosition).
        const auto gatherPoint = [&](PointLight& pl, float unitScale, bool inGraph) {
            // Point/spot lights are COLLECTED (uncapped) for the
            // clustered path; the UBO's 8-per-type slots are filled
            // from the power-sorted list after the traverse.
            GpuClusterLight rec{};
            Vector3 wp;
            if (inGraph) wp.setFromMatrixPosition(*pl.matrixWorld);
            else pl.getWorldPosition(wp);
            rec.position[0] = wp.x; rec.position[1] = wp.y; rec.position[2] = wp.z;
            rec.range = pl.distance;
            rec.color[0] = pl.color.r * pl.intensity * unitScale;
            rec.color[1] = pl.color.g * pl.intensity * unitScale;
            rec.color[2] = pl.color.b * pl.intensity * unitScale;
            rec.decay = pl.decay;
            rec.direction[2] = -1.f;
            rec.cosAngleOuter = -1.1f;// cone sentinel: smoothstep(-1.1,-1.05,cos≥-1) = 1
            rec.cosAngleInner = -1.05f;
            rec.radius = pl.radius;
            rec.cullRadius = clusterCullRadius(rec);
            rec.type = 0.f;
            rec.shadowSlot = -1.f;
            clusterCollect.push_back(rec);
            clusterSrc.push_back(&pl);
        };
        std::optional<std::unordered_set<const Mesh*>> emitterMeshes;// filled for the first rect light
        const auto gatherLight = [&](Light& o, CensusLightKind kind) {
            switch (kind) {
            case CensusLightKind::Ambient: {
                auto* a = static_cast<AmbientLight*>(&o);
                ubo.ambient[0] += a->color.r * a->intensity * ambientScale;
                ubo.ambient[1] += a->color.g * a->intensity * ambientScale;
                ubo.ambient[2] += a->color.b * a->intensity * ambientScale;
                break;
            }
            case CensusLightKind::Hemisphere: {
                auto* hl = static_cast<HemisphereLight*>(&o);
                // GL parity (Lights.cpp / lights_pars_begin.glsl): irradiance
                // = mix(ground, sky, 0.5*dot(N,up)+0.5), up = the light's
                // world position direction (three.js puts a hemi at (0,1,0)
                // by default). Split as mean + zero-mean remainder: the MEAN
                // rides ubo.ambient so every isotropic ambient consumer
                // (fog, clouds, water, particles, probes) sees the energy
                // through its existing prefix-declared block; the remainder
                // 0.5*(sky-ground)*dot(N,up) goes into the hemiDelta rows
                // (per channel, so several hemis fold exactly) and only the
                // deferred surface shade evaluates it.
                Vector3 up;
                hl->getWorldPosition(up);
                if (up.lengthSq() < 1e-12f) up.set(0.f, 1.f, 0.f);
                up.normalize();
                const float upv[3] = {up.x, up.y, up.z};
                const float k = hl->intensity * ambientScale;
                const float sky[3] = {hl->color.r * k, hl->color.g * k, hl->color.b * k};
                const float gnd[3] = {hl->groundColor.r * k, hl->groundColor.g * k, hl->groundColor.b * k};
                for (int c = 0; c < 3; ++c) {
                    ubo.ambient[c] += 0.5f * (sky[c] + gnd[c]);
                    ubo.hemiDeltaR[c] += 0.5f * (sky[0] - gnd[0]) * upv[c];
                    ubo.hemiDeltaG[c] += 0.5f * (sky[1] - gnd[1]) * upv[c];
                    ubo.hemiDeltaB[c] += 0.5f * (sky[2] - gnd[2]) * upv[c];
                }
                break;
            }
            case CensusLightKind::Directional: {
                auto* dl = static_cast<DirectionalLight*>(&o);
                if (ubo.dirCount >= kMaxDirLights) return;
                Vector3 lp, tp;
                dl->getWorldPosition(lp);
                const_cast<Object3D&>(dl->target()).getWorldPosition(tp);
                Vector3 toLight = lp.sub(tp);
                if (toLight.lengthSq() < 1e-12f) toLight.set(0.f, 1.f, 0.f);
                toLight.normalize();
                if (ubo.dirCount == 0 && dl->shadow) {
                    sun.bias       = dl->shadow->bias;
                    sun.normalBias = dl->shadow->normalBias;
                    sun.radius     = dl->shadow->radius;
                    sun.intensity  = dl->shadow->intensity;
                    sun.mapSize    = static_cast<uint32_t>(std::max(dl->shadow->mapSize.x, 1.f));
                }
                auto& g = ubo.dirLights[ubo.dirCount++];
                g.direction[0] = toLight.x; g.direction[1] = toLight.y; g.direction[2] = toLight.z;
                g.color[0] = dl->color.r * dl->intensity;
                g.color[1] = dl->color.g * dl->intensity;
                g.color[2] = dl->color.b * dl->intensity;
                break;
            }
            case CensusLightKind::Point:
                gatherPoint(*static_cast<PointLight*>(&o), pointUnitScale, true);
                break;
            case CensusLightKind::Spot: {
                auto* sl = static_cast<SpotLight*>(&o);
                Vector3 lp, tp;
                lp.setFromMatrixPosition(*sl->matrixWorld);
                const_cast<Object3D&>(sl->target()).getWorldPosition(tp);
                Vector3 emDir = tp - lp;
                if (emDir.lengthSq() < 1e-12f) emDir.set(0.f, -1.f, 0.f);
                emDir.normalize();
                GpuClusterLight rec{};
                rec.position[0] = lp.x; rec.position[1] = lp.y; rec.position[2] = lp.z;
                rec.range = sl->distance;
                rec.color[0] = sl->color.r * sl->intensity * spotUnitScale;
                rec.color[1] = sl->color.g * sl->intensity * spotUnitScale;
                rec.color[2] = sl->color.b * sl->intensity * spotUnitScale;
                rec.decay = sl->decay;
                rec.direction[0] = emDir.x; rec.direction[1] = emDir.y; rec.direction[2] = emDir.z;
                rec.cosAngleOuter = std::cos(sl->angle);
                rec.cosAngleInner = std::cos(sl->angle * (1.0f - sl->penumbra));
                rec.radius = sl->radius;
                rec.cullRadius = clusterCullRadius(rec);
                rec.type = 1.f;
                rec.shadowSlot = -1.f;
                clusterCollect.push_back(rec);
                clusterSrc.push_back(sl);
                break;
            }
            case CensusLightKind::RectArea: {
                auto* rl = static_cast<RectAreaLight*>(&o);
                // Its quad is an emitter this frame: the emitters light with it, at
                // the surfaces seen and where the rays land. The analytic light is for
                // a quad that is hidden, or whose material no longer glows.
                if (!emitterMeshes) {
                    emitterMeshes.emplace();
                    for (const uint32_t s : cachedEmissiveSpans_)
                        if (s < entrySpans_.size()) emitterMeshes->insert(entrySpans_[s].mesh);
                }
                if (emitterMeshes->contains(rl->mesh().get())) return;
                if (ubo.rectCount >= kMaxRectLights) return;
                Vector3 wp; rl->getWorldPosition(wp);
                const auto& el = rl->matrixWorld->elements;
                // Column-major: col0=localX, col1=localY, col2=localZ (each with scale).
                Vector3 worldX(el[0], el[1], el[2]); worldX.normalize();
                Vector3 worldY(el[4], el[5], el[6]); worldY.normalize();
                Vector3 worldZ(el[8], el[9], el[10]); worldZ.normalize();
                auto& g = ubo.rectLights[ubo.rectCount++];
                g.position[0] = wp.x; g.position[1] = wp.y; g.position[2] = wp.z;
                const float hw = rl->width  * 0.5f;
                const float hh = rl->height * 0.5f;
                g.halfU[0] = worldX.x * hw; g.halfU[1] = worldX.y * hw; g.halfU[2] = worldX.z * hw;
                g.halfV[0] = worldY.x * hh; g.halfV[1] = worldY.y * hh; g.halfV[2] = worldY.z * hh;
                // RectAreaLight emits toward -Z in local space.
                g.normal[0] = -worldZ.x; g.normal[1] = -worldZ.y; g.normal[2] = -worldZ.z;
                g.color[0] = rl->color.r * rl->intensity;
                g.color[1] = rl->color.g * rl->intensity;
                g.color[2] = rl->color.b * rl->intensity;
                break;
            }
            case CensusLightKind::Other:
                break;
            }
        };
        for (const auto& census : sceneCensus(scene).lights) gatherLight(*census.light, census.kind);
        // The burning grid smokes' own light (ParticleField::GridSmoke::lightScale): the point lights the particle
        // pass made this frame from each fire's summed glow, which from here on take the path a scene PointLight
        // does (the power sort, the clusters, the UBO's eight, the shadow slots). Their intensity is the radiant
        // intensity the shading consumes already, so no unit conversion. None while the path tracer accumulates:
        // its paths pick the fire's emission up on every bounce (dustLeg), so the fire lights the scene there by
        // itself, and its lights would count that light twice.
        if (particleFieldPass_ && !(pathTracer_ && pathTracer_->active()))
            for (PointLight* fire : particleFieldPass_->fireLights()) gatherPoint(*fire, 1.f, false);

        // Power-sort the point/spot list (strongest first) so BOTH the
        // UBO's 8-per-type slots (the volumetric beams, the denoiser-off
        // shade, and every traced hit while no lit lamp is left out of them:
        // hit_lamps.glsl) and an overflowing cluster cell keep the most
        // important lights. Then mirror the top 8 of each type into the UBO
        // exactly as the pre-cluster path did.
        const auto lightLum = [](const GpuClusterLight& r) {
            return 0.2126f * r.color[0] + 0.7152f * r.color[1] + 0.0722f * r.color[2];
        };
        // Sorted through an index so each record's light comes along (the
        // same stable order a sort of the records gives), by a luminance
        // worked out once per record.
        {
            auto& order = clusterOrder_;
            auto& lum   = clusterLum_;
            order.resize(clusterCollect.size());
            lum.resize(clusterCollect.size());
            for (uint32_t i = 0; i < order.size(); ++i) {
                order[i] = i;
                lum[i]   = lightLum(clusterCollect[i]);
            }
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return lum[a] > lum[b];
            });
            auto& recs = clusterSortedRecs_;
            auto& srcs = clusterSortedSrcs_;
            recs.clear();
            srcs.clear();
            recs.reserve(order.size());
            srcs.reserve(order.size());
            for (const uint32_t i : order) {
                recs.push_back(clusterCollect[i]);
                srcs.push_back(clusterSrc[i]);
            }
            clusterCollect.swap(recs);
            clusterSrc.swap(srcs);
        }
        if (clusterCollect.size() > kMaxClusterLights) {
            clusterCollect.resize(kMaxClusterLights);
            clusterSrc.resize(kMaxClusterLights);
        }
        assignShadowSlots(clusterCollect, clusterSrc, camera);
        bool litLampPastUbo = false;// a lit lamp the UBO's lists have no room for
        for (const auto& rec : clusterCollect) {
            if (rec.type < 0.5f) {
                if (ubo.pointCount >= kMaxPointLights) {
                    litLampPastUbo = litLampPastUbo || lightLum(rec) > 0.f;
                    continue;
                }
                auto& g = ubo.pointLights[ubo.pointCount++];
                std::memcpy(g.position, rec.position, sizeof(g.position));
                g.range = rec.range;
                std::memcpy(g.color, rec.color, sizeof(g.color));
                g.decay  = rec.decay;
                g.radius = rec.radius;
                g.shadowSlot = rec.shadowSlot;
            } else {
                if (ubo.spotCount >= kMaxSpotLights) {
                    litLampPastUbo = litLampPastUbo || lightLum(rec) > 0.f;
                    continue;
                }
                auto& g = ubo.spotLights[ubo.spotCount++];
                std::memcpy(g.position, rec.position, sizeof(g.position));
                g.range = rec.range;
                std::memcpy(g.color, rec.color, sizeof(g.color));
                g.decay = rec.decay;
                std::memcpy(g.direction, rec.direction, sizeof(g.direction));
                g.cosAngleOuter = rec.cosAngleOuter;
                g.cosAngleInner = rec.cosAngleInner;
                g.radius = rec.radius;
                g.shadowSlot = rec.shadowSlot;
            }
        }
        clusterLightCountThisFrame_ = static_cast<uint32_t>(clusterCollect.size());
        ubo.lampCount = clusterLightCountThisFrame_;
        ubo.hitLampInfo = litLampPastUbo ? 0x100u : 0u;
        lampGridThisFrame_ = litLampPastUbo;
        if (!clusterCollect.empty()) {
            uploadHostVisible(ctx->allocator(), clusterLightsBuffers[frame],
                              clusterCollect.data(),
                              sizeof(GpuClusterLight) * clusterCollect.size());
        }

        // Extracted HDRI sun → analytic directional light (deferred leaf
        // only). The PMREM's mips 1+ were built sun-free, so this light
        // carries the disc's exact energy (colorE = Σ L·dΩ) instead:
        // correct sharp GGX highlight, RT shadows (jittered soft via
        // sunAngularRadiusDeg_), GI bounce, water glints, volumetric
        // shafts — all through the existing dir-light paths. Injected
        // BEFORE the hash below so toggling extraction resets accumulation.
        //
        // ONE-SUN POLICY: at this point ubo.dirCount holds exactly the
        // scene's own visible DirectionalLights (the traverse above). If
        // the scene provides one, IT is the sun — scenes authored for
        // raster renderers carry a stand-in sun light, and injecting the
        // env's sun on top lit and shadowed everything TWICE (the double
        // directional shadow report). Auto defers; Always still injects.
        // Hiding/showing a scene sun re-evaluates here every frame, and
        // the UBO hash below resets accumulation on the change.
        //
        // The sun is part of the environment, so it follows the same two
        // knobs every env lookup does (GLRenderer, 9804c236): the rotation
        // turns it into world space, environmentIntensity scales it.
        envKnobs_ = vulkan::SceneEnvKnobs::fromScene(scene);
        const bool sceneHasSun = ubo.dirCount > 0;
        envSunInjected_ = false;
        if (envSunExtractionWanted() && envSun_.found && ubo.dirCount < kMaxDirLights &&
            !(envSunDefersToSceneSun() && sceneHasSun)) {
            envSunInjected_ = true;// the last directional light (the path tracer's sun caustics)
            auto& g = ubo.dirLights[ubo.dirCount++];
            g.direction[0] = envSun_.dir[0];
            g.direction[1] = envSun_.dir[1];
            g.direction[2] = envSun_.dir[2];
            if (envKnobs_.envRotActive) envKnobs_.envDirToWorld(envSun_.dir, g.direction);
            const float k = envKnobs_.envIntensity;
            g.color[0] = envSun_.colorE[0] * k;
            g.color[1] = envSun_.colorE[1] * k;
            g.color[2] = envSun_.colorE[2] * k;
        }

        // Dir light 0 is the sun the shadow maps follow (the one-sun policy);
        // an environment's sun keeps the LightShadow defaults.
        sun.valid = ubo.dirCount > 0;
        if (sun.valid) std::memcpy(sun.dir, ubo.dirLights[0].direction, sizeof(sun.dir));
        shadowSun_ = sun;

        // The knobs themselves, for sampleEnvLod and the sky (the UBO's tail).
        vulkan::SceneEnvKnobs::worldToEnvColumns(envKnobs_.envToWorld, ubo.envRot);
        vulkan::SceneEnvKnobs::worldToEnvColumns(envKnobs_.bgToWorld, ubo.bgRot);
        // A background colour's stand-in environment lights the air only (airEnvIntensity).
        ubo.envIntensity    = envIsBgColor ? 0.f : envKnobs_.envIntensity;
        ubo.airEnvIntensity = envKnobs_.envIntensity;
        ubo.bgIntensity  = envKnobs_.bgIntensity;
        ubo.bgSolid[0] = bgSolidColor_.r;
        ubo.bgSolid[1] = bgSolidColor_.g;
        ubo.bgSolid[2] = bgSolidColor_.b;
        ubo.bgSolid[3] = bgSolid_ ? 1.f : 0.f;
        ubo.bgBlurriness = envKnobs_.bgBlurriness;
        ubo.envKnobFlags = (envKnobs_.envRotActive ? 1u : 0u) | (envKnobs_.bgRotActive ? 2u : 0u);

        // ── 4c: the billboard slice's copy of the sun ───────────────────────
        // ParticleFieldPass has no descriptor set by design, so a `lit`
        // BillboardRepr cannot read the UBO above — it gets three floats in its
        // per-view record instead. Taken from the FINISHED ubo, after the
        // one-sun policy has decided between the scene's own DirectionalLight
        // and the extracted HDRI sun, so the sprites are lit by exactly the sun
        // the deferred path shades with. Brightest by luminance-ish max, which
        // for the single-sun scenes this serves is simply "the sun".
        {
            bbAmbient_[0] = ubo.ambient[0];
            bbAmbient_[1] = ubo.ambient[1];
            bbAmbient_[2] = ubo.ambient[2];
            float best = -1.f;
            bbSunRadiance_[0] = bbSunRadiance_[1] = bbSunRadiance_[2] = 0.f;
            for (std::uint32_t i = 0; i < ubo.dirCount; ++i) {
                const auto& g = ubo.dirLights[i];
                const float p = std::max({g.color[0], g.color[1], g.color[2]});
                if (p <= best) continue;
                best = p;
                bbSunDirWorld_[0] = g.direction[0];
                bbSunDirWorld_[1] = g.direction[1];
                bbSunDirWorld_[2] = g.direction[2];
                bbSunRadiance_[0] = g.color[0];
                bbSunRadiance_[1] = g.color[1];
                bbSunRadiance_[2] = g.color[2];
            }
        }

        // ── 4d: the probe update's lighting-step signature ──────────────────
        // Per-light luminance of exactly what the probe rays shade with (this
        // UBO), compared frame to frame by probeLightingStepped(). Rect lights
        // are weighted by area, since their colour is radiance.
        {
            auto lum = [](const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; };
            auto& sig = probeLightSig_;
            sig.counts = {ubo.dirCount, ubo.pointCount, ubo.spotCount, ubo.rectCount};
            sig.lum.clear();
            sig.lum.push_back(lum(ubo.ambient));
            sig.lum.push_back(ubo.envIntensity);// scene.environmentIntensity scales every probe ray's env miss
            for (std::uint32_t i = 0; i < ubo.dirCount; ++i) sig.lum.push_back(lum(ubo.dirLights[i].color));
            for (std::uint32_t i = 0; i < ubo.pointCount; ++i) sig.lum.push_back(lum(ubo.pointLights[i].color));
            for (std::uint32_t i = 0; i < ubo.spotCount; ++i) sig.lum.push_back(lum(ubo.spotLights[i].color));
            for (std::uint32_t i = 0; i < ubo.rectCount; ++i) {
                const auto& r = ubo.rectLights[i];
                const float u = std::sqrt(r.halfU[0] * r.halfU[0] + r.halfU[1] * r.halfU[1] + r.halfU[2] * r.halfU[2]);
                const float v = std::sqrt(r.halfV[0] * r.halfV[0] + r.halfV[1] * r.halfV[1] + r.halfV[2] * r.halfV[2]);
                sig.lum.push_back(lum(r.color) * 4.f * u * v);
            }
            sig.valid = true;
        }

        // The shade's ray budget and the ray counters (setCountRays).
        ubo.sunSoftDistance = sunSoftDistance_;
        ubo.fogMarchSteps   = fogMarchSteps_;
        ubo.fogMarchRtRange = fogMarchRtRange_;
        for (int k = 0; k < 2; ++k) ubo.standInSize[k] = standInSize_[k];
        if (countRays_) {
            Buffer& b = rayCountBufs_[frame];
            if (b.handle == VK_NULL_HANDLE) {
                b = createBuffer(ctx->allocator(), ctx->device(), kRayCountSlots * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
                rayCountReadback_[frame] =
                        createBuffer(ctx->allocator(), ctx->device(), kRayCountSlots * sizeof(uint32_t),
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO,
                                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
            }
            ubo.rayCountAddr = b.address;
        }

        uploadHostVisible(ctx->allocator(), lightsUbos[frame], &ubo, sizeof(ubo));
        rectLightCountThisFrame_ = ubo.rectCount;
    }

    void VulkanRenderer::Impl::readRayCounts(uint32_t frame) {
        if (!countRays_) lastRayCounts_.fill(0u);
        if (!rayCountCopied_[frame]) return;
        rayCountCopied_[frame] = false;
        Buffer& b = rayCountReadback_[frame];
        if (!countRays_ || b.handle == VK_NULL_HANDLE) return;
        void* p = nullptr;
        check(vmaMapMemory(ctx->allocator(), b.alloc, &p), "vmaMapMemory(rayCounts)");
        invalidateHostReads(ctx->allocator(), b.alloc, 0, VK_WHOLE_SIZE);
        std::memcpy(lastRayCounts_.data(), p, kRayCountSlots * sizeof(uint32_t));
        vmaUnmapMemory(ctx->allocator(), b.alloc);
    }

    void VulkanRenderer::Impl::recordRayCountClear(VkCommandBuffer cb) {
        const Buffer& b = rayCountBufs_[currentFrame];
        if (!countRays_ || b.handle == VK_NULL_HANDLE) return;
        vkCmdFillBuffer(cb, b.handle, 0, VK_WHOLE_SIZE, 0u);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }

    void VulkanRenderer::Impl::recordRayCountCopy(VkCommandBuffer cb) {
        const Buffer& b  = rayCountBufs_[currentFrame];
        const Buffer& rb = rayCountReadback_[currentFrame];
        if (!countRays_ || b.handle == VK_NULL_HANDLE || rb.handle == VK_NULL_HANDLE) return;
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        const VkBufferCopy region{0, 0, kRayCountSlots * sizeof(uint32_t)};
        vkCmdCopyBuffer(cb, b.handle, rb.handle, 1, &region);
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
        rayCountCopied_[currentFrame] = true;
    }

    // A STEP in the scene's lighting since the previous probe update: a light
    // added or removed, or any light's (or the ambient's, or the total
    // emissive) power changed by more than 25 % in one frame. The probe
    // update's own per-probe tests cannot see a drop quickly on probes whose
    // rays spread widely while lit (a spotlight's pool on the floor): one
    // update's drop sits inside the spread it remembers. The renderer knows
    // the light changed, so it says so. Animated lights move by a few percent
    // per frame (FireEffect's flicker peaks at ~5 % per 60 Hz frame) and stay
    // under the threshold. Consumes the current signature: the next call
    // compares against it.
    bool VulkanRenderer::Impl::probeLightingStepped() {
        auto& cur  = probeLightSig_;
        auto& prev = probeLightSigPrev_;
        cur.emissiveCount = emissiveTriCountThisFrame_;
        cur.emissivePower = emissiveTotalPowerThisFrame_;
        if (!cur.valid) return false;
        auto stepped = [](float a, float b) {
            const float m = std::max(a, b);
            return m > 1e-6f && std::abs(a - b) > 0.25f * m;
        };
        bool step = false;
        if (prev.valid) {
            step = cur.counts != prev.counts || cur.lum.size() != prev.lum.size() ||
                   (cur.emissiveCount == 0u) != (prev.emissiveCount == 0u) ||
                   stepped(cur.emissivePower, prev.emissivePower);
            for (size_t i = 0; !step && i < cur.lum.size(); ++i)
                step = stepped(cur.lum[i], prev.lum[i]);
        }
        prev = cur;
        return step;
    }

    void VulkanRenderer::Impl::createFogUbos() {
        for (auto& b : fogUbos) {
            b = createBuffer(
                    ctx->allocator(), ctx->device(),
                    sizeof(GpuFogUbo),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
    }

    // Pack scene.fog (Fog/FogExp2 variant) into the per-frame fog UBO.
    // FogExp2.density maps directly
    // to sigma_t; linear Fog reaches ~63% extinction at farPlane via
    // sigma = 1 / (far - near). Hash detect changes so the per-pixel motion
    // path halves FC and the new fog state converges quickly.
    void VulkanRenderer::Impl::updateFogUbo(uint32_t frame, Object3D& scene, Camera& camera) {
        GpuFogUbo ubo{};
        // World up (for the sky aerial-perspective fog band) — these scenes set
        // camera.up to the world up (Z-up for the Spot stack, Y-up elsewhere).
        ubo.worldUp[0] = camera.up.x;
        ubo.worldUp[1] = camera.up.y;
        ubo.worldUp[2] = camera.up.z;
        ubo.waterUp[0] = oceanWaterUp_.x;
        ubo.waterUp[1] = oceanWaterUp_.y;
        ubo.waterUp[2] = oceanWaterUp_.z;
        ubo.waterX[0]  = oceanWaterX_.x;
        ubo.waterX[1]  = oceanWaterX_.y;
        ubo.waterX[2]  = oceanWaterX_.z;
        ubo.shoreAddr[0] = static_cast<uint32_t>(oceanShoreAddr_ & 0xffffffffull);
        ubo.shoreAddr[1] = static_cast<uint32_t>(oceanShoreAddr_ >> 32);
        ubo.shoreRestY   = oceanWaterOrigin_.y;
        ubo.waterMidTile    = oceanMidTileSize;
        ubo.waterLodAddr[0] = static_cast<uint32_t>(oceanLodAddr_ & 0xffffffffull);
        ubo.waterLodAddr[1] = static_cast<uint32_t>(oceanLodAddr_ >> 32);

        // scene.fog → the homogeneous UBO fields (medium beam-σ / albedo /
        // present-flag) that the volumetric consumers read. These are the AIR
        // medium's params; the froxel hetero path (hf* below) carries the actual
        // extinction + in-scatter, but the spot-beam march + sky band still read
        // sigmaT/color/enabled here.
        bool  fogPresent = false;
        float sigma = 0.f;
        if (auto* sc = dynamic_cast<Scene*>(&scene); sc && sc->fog.has_value()) {
            Color tint{1.f, 1.f, 1.f};
            if (std::holds_alternative<FogExp2>(*sc->fog)) {
                const auto& f = std::get<FogExp2>(*sc->fog);
                sigma = f.density;
                tint  = f.color;
            } else if (std::holds_alternative<Fog>(*sc->fog)) {
                const auto& f = std::get<Fog>(*sc->fog);
                const float span = std::max(1e-4f, f.farPlane - f.nearPlane);
                sigma = 1.f / span;
                tint  = f.color;
            }
            if (sigma > 0.f) {
                fogPresent    = true;
                ubo.sigmaT[0] = sigma;
                ubo.sigmaT[1] = sigma;
                ubo.sigmaT[2] = sigma;
                ubo.enabled   = 1.f;
                ubo.color[0]  = tint.r;
                ubo.color[1]  = tint.g;
                ubo.color[2]  = tint.b;
            }
        }
        // HG anisotropy is a property of the MEDIUM, not of scene.fog — set it
        // unconditionally so a heightFog-only medium (panel Fog density, no
        // scene.fog) honours setFogAnisotropy too. Consumers gate on their own
        // medium-active conditions, so this is inert when no medium exists.
        ubo.anisotropy = fogAnisotropy_;

        // ── Resolve the ONE air medium (Phase 2 unification) ─────────────────
        // scene.fog is the primary one-knob density. setHeightFog is the ADVANCED
        // control, layered so an app that drives scene.fog per frame keeps the
        // panel's Fog-density slider live:
        //   • PROFILE (baseY/falloff/noise) — always from setHeightFog when set,
        //     so scene.fog's density can be shaped into a ground layer.
        //   • DENSITY precedence — an EXPLICIT setHeightFog density > 0 is the
        //     deliberate advanced OVERRIDE and WINS over scene.fog. A heightFog
        //     with density <= 0 is "profile-only": scene.fog supplies the density
        //     (the panel slider / FogExp2), heightFog only shapes the profile.
        //   • scene.fog otherwise drives it; neither present → no medium.
        const bool hfExplicitDensity = heightFogEnabled_ && heightFogDensity_ > 0.0f;
        mediumDensityThisFrame_ = hfExplicitDensity ? heightFogDensity_
                                : (fogPresent ? sigma : 0.0f);
        mediumActiveThisFrame_  = mediumDensityThisFrame_ > 0.0f;
        // Under an explicit height fog, scene.fog's density stays in the medium as
        // uniform air (σ_t added at every height) instead of being dropped: a scene
        // with a ground mist and a thin haze above it gets both, so far terrain
        // fades with distance however high it stands. Without scene.fog, or with
        // scene.fog alone, nothing changes.
        mediumAirThisFrame_     = (hfExplicitDensity && fogPresent) ? sigma : 0.0f;
        mediumBaseYThisFrame_   = heightFogEnabled_ ? heightFogBaseY_   : 0.0f;
        mediumFalloffThisFrame_ = heightFogEnabled_ ? heightFogFalloff_ : kUniformFogFalloff;
        mediumNoiseThisFrame_   = heightFogEnabled_ ? heightFogNoiseAmount_ : 0.0f;
        // Air-fog tint (= scene.fog colour when present, else white — mirrors the
        // shade pass's medAlbedo). The overlay particle draw fades smoke toward
        // this; ubo.color already holds it for the fogPresent case.
        mediumTintThisFrame_[0] = fogPresent ? ubo.color[0] : 1.0f;
        mediumTintThisFrame_[1] = fogPresent ? ubo.color[1] : 1.0f;
        mediumTintThisFrame_[2] = fogPresent ? ubo.color[2] : 1.0f;

        // Mirror the resolved medium into the fog UBO's hf* (the FILTER recombines
        // bind only this UBO; the shade/froxel read the CloudUbo copy). 0 = off →
        // the filter's fogTransmittance short-circuits the hetero branch exactly.
        ubo.hfDensity = mediumActiveThisFrame_ ? mediumDensityThisFrame_ : 0.0f;
        ubo.hfBaseY   = mediumBaseYThisFrame_;
        ubo.hfFalloff = mediumFalloffThisFrame_;
        ubo.hfAir     = mediumActiveThisFrame_ ? mediumAirThisFrame_ : 0.0f;

        // The noise-displaced fog top (HeightFogSettings::topNoise). The shaders
        // sample the field at p * hfTopInvScale shifted by hfTopOffset.xz (the
        // wind drift) with hfTopOffset.y as its evolution phase; both are
        // resolved here, so neither the wind nor the clock has to be in this
        // block. 0 amplitude = off.
        if (mediumActiveThisFrame_ && heightFogEnabled_ && heightFogTopNoise_ > 0.0f) {
            const float inv = 1.0f / heightFogTopNoiseScale_;
            const float t   = mediumClockSec();
            ubo.hfTopNoise     = heightFogTopNoise_;
            ubo.hfTopInvScale  = inv;
            ubo.hfTopOffset[0] = cloudWind_[0] * t * inv;
            ubo.hfTopOffset[1] = heightFogTopNoiseSpeed_ * t * inv;// the noise's phase, not a Y scroll
            ubo.hfTopOffset[2] = cloudWind_[2] * t * inv;
        }

        // Underwater murk (setUnderwaterMurk) — a SEPARATE homogeneous medium
        // clipped to below waterSurfaceY, decoupled from the air fog above.
        ubo.waterSurfaceY = fogWaterSurfaceY_;
        ubo.murkDensity   = murkDensity_;
        ubo.murkColor[0]  = murkColor_[0];
        ubo.murkColor[1]  = murkColor_[1];
        ubo.murkColor[2]  = murkColor_[2];
        ubo.murkSigma[0]  = murkSigma_[0];
        ubo.murkSigma[1]  = murkSigma_[1];
        ubo.murkSigma[2]  = murkSigma_[2];
        ubo.murkAmbientK  = murkAmbientFalloff_;

        uploadHostVisible(ctx->allocator(), fogUbos[frame], &ubo, sizeof(ubo));
    }

    void VulkanRenderer::Impl::createCloudUbos() {
        for (auto& b : cloudUbos) {
            b = createBuffer(
                    ctx->allocator(), ctx->device(),
                    sizeof(GpuCloudUbo),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
    }

    // Pack the setClouds state into the per-frame cloud UBO. timeSec is
    // wall-clock (frame-rate-independent) so wind drift + shape evolution run
    // at a fixed real-world speed. Disabled → enabled=0 → cloudMarch() no-ops.
    // The rotor downwash's per-frame block (shaders/downwash_shared.h): the
    // enabled sources packed in order, each jet's share from momentum theory
    // (Downwash::jetShare), last frame's centres beside this frame's. Runs
    // after this slot's fence wait, so the slot's buffer is free to write.
    void VulkanRenderer::Impl::uploadDownwash(uint32_t frame) {
        downwashAddr_  = 0;
        downwashCount_ = 0;
        if (!downwash_ || downwash_->empty()) {
            downwashPrevOwner_ = nullptr;
            return;
        }
        const Downwash& dw = *downwash_;
        const bool keepPrev = downwashPrevOwner_ == &dw && downwashPrevVersion_ == dw.version();

        vulkan::DownwashGpu g{};
        g.header.time          = static_cast<float>(frameNowSec());
        g.header.rippleAmp     = dw.rippleAmplitude;
        g.header.ringLam0      = std::max(dw.ringWavelength, 1e-3f);
        g.header.ringLamGrowth = std::max(dw.ringWavelengthGrowth, 0.f);
        g.header.ringHz        = dw.ringFrequency;
        g.header.roughBoost    = std::max(dw.roughnessBoost, 0.f);
        g.header.leanMax       = std::clamp(dw.leanMax, 0.f, 1.4f);
        g.header.pressMax      = std::clamp(dw.pressMax, 0.f, 1.f);
        g.header.flutter       = std::clamp(dw.flutter, 0.f, 1.f);
        g.header.hollow        = std::max(dw.hollowRadius, 0.f);
        g.header.rimLift       = std::max(dw.rimLift, 0.f);
        uint32_t n = 0;
        for (std::size_t i = 0; i < dw.size() && i < kDownwashMaxSources; ++i) {
            const Downwash::Source& s = dw.source(i);
            const Vector3 prev = keepPrev ? downwashPrevCenters_[i] : s.center;
            downwashPrevCenters_[i] = s.center;
            if (!s.enabled) continue;
            vulkan::DownwashSourceGpu& o = g.sources[n];
            o.center[0] = s.center.x;
            o.center[1] = s.center.y;
            o.center[2] = s.center.z;
            o.prevCenter[0] = prev.x;
            o.prevCenter[1] = prev.y;
            o.prevCenter[2] = prev.z;
            if (s.kind == Downwash::Kind::Jet) {
                o.kind      = kDownwashKindJet;
                o.share     = Downwash::jetShare(s);
                o.radius    = std::max(s.radius, 1e-3f);
                o.surfaceY  = std::isnan(s.surfaceY) ? -std::numeric_limits<float>::max() : s.surfaceY;
                o.lobes     = static_cast<float>(std::max(s.lobes, 0));
                o.lobePhase = s.lobePhase;
                if (o.share <= 0.f) continue;
            } else {
                o.kind       = kDownwashKindRings;
                o.share      = s.amplitude;
                o.radius     = std::max(s.startRadius, 0.f);
                o.t0         = s.startTime;
                o.speed      = std::max(s.speed, 0.f);
                o.interval   = s.speed > 0.f ? std::max(s.spacing, 0.f) / s.speed : 1e9f;
                o.count      = static_cast<float>(std::clamp(s.count, 0, 32));
                o.wavelength = std::max(s.wavelength, 1e-3f);
                if (s.count <= 0 || s.amplitude == 0.f) continue;
            }
            ++n;
        }
        downwashPrevOwner_   = &dw;
        downwashPrevVersion_ = dw.version();
        if (n == 0) return;
        g.header.count = n;

        Buffer& b = downwashBufs_[frame];
        if (b.handle == VK_NULL_HANDLE) {
            b = createBuffer(ctx->allocator(), ctx->device(), sizeof(vulkan::DownwashGpu),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                             VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        }
        uploadHostVisible(ctx->allocator(), b, &g, sizeof(g));
        downwashAddr_  = b.address;
        downwashCount_ = n;
    }

    // KEEP IN SYNC with dwGrassOffset's reach (downwash.glsl): a jet leans
    // blades out to rp + 7 rd, rp and rd growing with the rotor's height over
    // the ground, and does nothing from 9 m up. Over a box the ground is
    // somewhere between its min and max y, so the test takes the lowest height
    // for the fade and the highest for the reach.
    bool VulkanRenderer::Impl::downwashReachesBox(const Box3& box) const {
        if (!downwash_) return false;
        const Downwash& dw = *downwash_;
        for (std::size_t i = 0; i < dw.size(); ++i) {
            const Downwash::Source& s = dw.source(i);
            if (s.kind != Downwash::Kind::Jet || Downwash::jetShare(s) <= 0.f) continue;
            const Vector3& c = s.center;
            const float hLo = std::max(c.y - box.max().y, 0.f);
            if (Downwash::heightFade(hLo) <= 0.f) continue;
            const float hHi = std::clamp(c.y - box.min().y, 0.f, 9.f);
            const float reach = Downwash::peakRadius(s.radius, hHi) + 7.f * Downwash::decayRadius(s.radius, hHi);
            const float dx = std::max({box.min().x - c.x, 0.f, c.x - box.max().x});
            const float dz = std::max({box.min().z - c.z, 0.f, c.z - box.max().z});
            if (dx * dx + dz * dz <= reach * reach) return true;
        }
        return false;
    }

    void VulkanRenderer::Impl::updateCloudUbo(uint32_t frame) {
        GpuCloudUbo ubo{};
        ubo.enabled     = cloudsEnabled_ ? 1.0f : 0.0f;
        ubo.coverage    = cloudCoverage_;
        ubo.density     = cloudDensity_;
        ubo.bottomY     = cloudBottomY_;
        ubo.topY        = cloudTopY_;
        ubo.evolveSpeed = cloudEvolveSpeed_;
        ubo.timeSec     = mediumClockSec();
        // Heterogeneous near-field froxels run whenever an AIR medium exists this
        // frame — Phase 2: scene.fog alone is enough (the resolved medium below),
        // not only the explicit setHeightFog. The froxel medium is the height-fog
        // profile ONLY — the far cloud march already integrates the cloud over the
        // whole 0→far ray (including below 512 m), so folding cloudDensity into the
        // froxels too would double-count it (see mediumExtinction in cloud_density.glsl).
        // updateFogUbo ran first (VulkanCoreFrame.cpp) and resolved the medium.
        //
        // PLUS: a live ParticleField density volume (plan §3.3). Dust IS a
        // heterogeneous near-field medium, and froxel_inject/froxel_integrate
        // only call mediumExtinction inside `heteroActive > 0.5` — so a dust
        // cloud in a scene with no fog at all would be evaluated by nobody.
        // The predicate is the CPU half of ParticleFieldPass's: DensityRepr on
        // and at least one live particle. It is computed HERE, not read back
        // off the pass, because this UBO is written before prepareParticleFields
        // rebuilds the pass's volume list — and the two agree by construction,
        // since the pass derives its list from exactly these two facts.
        particleDensityActiveThisFrame_ = false;
        for (const auto& [field, entryIndex] : particleFields_) {
            if (field && field->densityRepr().enabled && field->liveCount() > 0) {
                particleDensityActiveThisFrame_ = true;
                break;
            }
        }
        ubo.heteroActive  = (mediumActiveThisFrame_ || particleDensityActiveThisFrame_) ? 1.0f : 0.0f;
        ubo.wind[0]       = cloudWind_[0];
        ubo.wind[1]       = cloudWind_[1];
        ubo.wind[2]       = cloudWind_[2];
        ubo.hfDensity     = mediumActiveThisFrame_ ? mediumDensityThisFrame_ : 0.0f;
        ubo.hfBaseY       = mediumBaseYThisFrame_;
        ubo.hfFalloff     = mediumFalloffThisFrame_;
        ubo.hfNoiseAmount = mediumNoiseThisFrame_;
        ubo.hfAir         = mediumActiveThisFrame_ ? mediumAirThisFrame_ : 0.0f;
        // Cloud shadow map is generated + sampled only when clouds are on (it's
        // the cloud's own transmittance projected to the ground).
        ubo.shadowActive  = cloudsEnabled_ ? 1.0f : 0.0f;
        ubo.epoch         = static_cast<float>(cloudEpoch_);
        uploadHostVisible(ctx->allocator(), cloudUbos[frame], &ubo, sizeof(ubo));
    }

    void VulkanRenderer::Impl::createRasterCameraUbos() {
        for (auto& b : view().rasterCameraUbos) {
            if (b.handle != VK_NULL_HANDLE) continue;
            b = createBuffer(
                    ctx->allocator(), ctx->device(),
                    sizeof(RasterCameraData),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        }
    }


VulkanRenderer::Impl::ParticleGeomRec* VulkanRenderer::Impl::ensureParticleGeom(const std::shared_ptr<BufferGeometry>& geomSp) {
            BufferGeometry* geom = geomSp.get();
            if (!geom) return nullptr;
            auto* posAttr  = geom->getAttribute<float>("position");
            auto* normAttr = geom->getAttribute<float>("normal");
            auto* uvAttr   = geom->getAttribute<float>("uv");
            auto* colAttr  = geom->getAttribute<float>("color");
            auto* idxAttr  = geom->getIndex();
            if (!posAttr || !normAttr || !uvAttr || !colAttr || !idxAttr) return nullptr;

            const uint32_t vtx = static_cast<uint32_t>(posAttr->count());
            const uint32_t idxCount = static_cast<uint32_t>(idxAttr->count());
            if (vtx == 0 || idxCount == 0) return nullptr;
            // Particle attributes are vec3/vec3/vec2/vec3 — bail if a custom
            // geometry doesn't match (the billboard pipeline assumes this layout).
            if (normAttr->count() != static_cast<int>(vtx) ||
                uvAttr->count()   != static_cast<int>(vtx) ||
                colAttr->count()  != static_cast<int>(vtx)) return nullptr;

            const unsigned int ver = geomVersionOf(*geom);

            // All buffers host-visible; uv + index are written once (an edit of
            // either makes a new record), the animated set whenever the
            // geometry version moves.
            const VkBufferUsageFlags vbUsage =
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            auto mkBuf = [&](VkDeviceSize bytes) {
                return createBuffer(ctx->allocator(), ctx->device(), bytes, vbUsage,
                                    VMA_MEMORY_USAGE_AUTO,
                                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
            };
            // Writes the animated attributes into `a`, whose buffers no
            // in-flight frame reads (a fresh set, or this frame slot's own).
            auto uploadAnim = [&](vulkan::impl::ParticleAnimSet& a) {
                if (a.position.handle == VK_NULL_HANDLE) {
                    a.position = mkBuf(vtx * 3 * sizeof(float));
                    a.normal   = mkBuf(vtx * 3 * sizeof(float));
                    a.color    = mkBuf(vtx * 3 * sizeof(float));
                }
                uploadHostVisible(ctx->allocator(), a.position, posAttr->array().data(), vtx * 3 * sizeof(float));
                uploadHostVisible(ctx->allocator(), a.normal, normAttr->array().data(), vtx * 3 * sizeof(float));
                uploadHostVisible(ctx->allocator(), a.color, colAttr->array().data(), vtx * 3 * sizeof(float));
                a.version = ver;
            };

            auto it = particleGeomCache_.find(geom);
            if (it != particleGeomCache_.end()) {
                ParticleGeomRec& rec = it->second;
                const bool stale = rec.vertexCount != vtx || rec.indexCount != idxCount ||
                                   rec.uvVersion != uvAttr->revision() || rec.indexVersion != idxAttr->revision() ||
                                   rec.liveCheck.expired() || rec.liveCheck.lock().get() != geom;
                if (!stale) {
                    if (rec.anim.size() == 1) {
                        if (rec.anim[0].version == ver) return &rec;
                        // First change since the first upload: every frame in
                        // flight may be reading the shared set, so it is
                        // retired and each frame slot gets its own.
                        retireParticleAnimSet(rec.anim[0]);
                        rec.anim.assign(kFramesInFlight, {});
                    }
                    auto& a = rec.anim[currentFrame];
                    if (a.version != ver) uploadAnim(a);
                    return &rec;
                }
                // Topology change / recycled address — rebuild from scratch.
                // Retire the old buffers (in-flight frames may still draw from
                // them) instead of a full device drain. VulkanRetireQueue.hpp.
                retireParticleGeomRec(rec);
                particleGeomCache_.erase(it);
            }

            // Fresh build: one shared animated set, uv + index written once.
            ParticleGeomRec rec{};
            rec.vertexCount = vtx;
            rec.indexCount  = idxCount;
            rec.uvVersion    = uvAttr->revision();
            rec.indexVersion = idxAttr->revision();
            rec.liveCheck   = geomSp;
            rec.anim.resize(1);
            rec.uv       = mkBuf(vtx * 2 * sizeof(float));
            rec.index    = createBuffer(ctx->allocator(), ctx->device(),
                                        idxCount * sizeof(uint32_t),
                                        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        VMA_MEMORY_USAGE_AUTO,
                                        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
            uploadHostVisible(ctx->allocator(), rec.uv, uvAttr->array().data(), vtx * 2 * sizeof(float));
            uploadHostVisible(ctx->allocator(), rec.index, idxAttr->array().data(), idxCount * sizeof(uint32_t));
            auto [ins, _] = particleGeomCache_.emplace(geom, std::move(rec));
            uploadAnim(ins->second.anim[0]);
            return &ins->second;
        }

const vulkan::LineRec* VulkanRenderer::Impl::ensureLineGeometryUploaded(const BufferGeometry* geom) {
            if (!geom) return nullptr;
            auto posAttr = geom->getAttribute<float>("position");
            if (!posAttr || posAttr->count() == 0) return nullptr;
            auto* idxAttr = geom->getIndex();
            // Optional per-vertex color, used by AxesHelper-style overlays.
            // Untyped so a narrowed (compressAttributes) color still counts;
            // the upload below widens it through a FloatAttributeView.
            const auto* colAttr = geom->getAttribute("color");

            const uint32_t posVer = posAttr->revision();
            const uint32_t idxVer = (idxAttr && idxAttr->count() > 0) ? idxAttr->revision() : 0u;
            const uint32_t colVer = (colAttr && colAttr->count() > 0) ? colAttr->revision() : 0u;

            auto upToDate = [&](const vulkan::LineRec& rec) {
                return rec.vertex.handle != VK_NULL_HANDLE &&
                       rec.positionVersion == posVer &&
                       rec.indexVersion    == idxVer &&
                       rec.colorVersion    == colVer;
            };
            auto retireRec = [&](vulkan::LineRec& rec) {
                retire(std::move(rec.vertex));
                retire(std::move(rec.index));
                retire(std::move(rec.color));
            };
            // Host-visible buffer of at least `bytes`, reused when it fits.
            auto fit = [&](Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage) {
                if (b.handle != VK_NULL_HANDLE && bytes <= b.size) return;
                retire(std::move(b));
                b = createBuffer(ctx->allocator(), ctx->device(), bytes, usage,
                                 VMA_MEMORY_USAGE_AUTO,
                                 VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
            };
            // Writes every attribute into `rec`, whose buffers no in-flight
            // frame reads (a fresh record, or this frame slot's own).
            auto write = [&](vulkan::LineRec& rec) {
                const auto& posArr = posAttr->array();
                const VkDeviceSize vbBytes = posArr.size() * sizeof(float);
                fit(rec.vertex, vbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
                uploadHostVisible(ctx->allocator(), rec.vertex, posArr.data(), vbBytes);
                rec.vertexCount     = static_cast<uint32_t>(posAttr->count());
                rec.positionVersion = posVer;

                if (idxAttr && idxAttr->count() > 0) {
                    const auto& indices = idxAttr->array();
                    const VkDeviceSize ibBytes = indices.size() * sizeof(unsigned int);
                    fit(rec.index, ibBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
                    uploadHostVisible(ctx->allocator(), rec.index, indices.data(), ibBytes);
                    rec.indexCount = static_cast<uint32_t>(indices.size());
                } else {
                    retire(std::move(rec.index));
                    rec.indexCount = 0;
                }
                rec.indexVersion = idxVer;

                if (colAttr && colAttr->count() > 0) {
                    FloatAttributeView colView(colAttr);
                    const VkDeviceSize cbBytes = colView.size() * sizeof(float);
                    fit(rec.color, cbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
                    uploadHostVisible(ctx->allocator(), rec.color, colView.data(), cbBytes);
                } else {
                    retire(std::move(rec.color));
                }
                rec.colorVersion = colVer;
            };

            auto it = lineGeomCache_.find(geom);
            if (it != lineGeomCache_.end() && it->second.geomId != geom->id) {
                // Recycled pointer: this address was a DIFFERENT geometry whose
                // buffers we still hold. Retire them and re-upload from scratch
                // (the version fields would otherwise alias — both at 0).
                // Through the retire queue, not destroyBuffer: this runs during
                // record, so the previous frame's line draw may still be reading
                // them. retire() no-ops on null handles.
                for (auto& rec : it->second.slots) retireRec(rec);
                lineGeomCache_.erase(it);
                it = lineGeomCache_.end();
            }
            if (it == lineGeomCache_.end()) {
                vulkan::LineCacheEntry entry;
                entry.geomId = geom->id;
                entry.slots.resize(1);
                write(entry.slots[0]);
                entry.lastTouch = overlayFrameCounter_;
                return &lineGeomCache_.emplace(geom, std::move(entry)).first->second.slots[0];
            }

            auto& entry = it->second;
            entry.lastTouch = overlayFrameCounter_;
            if (entry.slots.size() == 1) {
                if (upToDate(entry.slots[0])) return &entry.slots[0];
                // First change since the first upload: every frame in flight
                // may be reading the shared set, so it goes to the retire
                // queue and the geometry gets a set per frame slot.
                retireRec(entry.slots[0]);
                entry.slots.assign(kFramesInFlight, {});
            }
            auto& rec = entry.slots[currentFrame];
            if (!upToDate(rec)) write(rec);
            return &rec;
        }

// ── GPU instance expansion (stage 1 of plans/gpu-driven-instances.md) ────────
//
// The producer half of the GPU-driven instance work, with no consumer yet. It
// mirrors, on the GPU, the loop at VulkanCoreScene.cpp's lean matrix refresh:
// for every InstancedMesh span, world = mesh->matrixWorld * instanceMatrix[i].
//
// Two contracts hold this together, and both are the ones EntrySpan already
// documents:
//   * The matrix the entries were baked from is `EntrySpan::meshWorld`, NOT a
//     live read of mesh->matrixWorld. On a lean frame where neither the mesh
//     transform nor the instance-matrix version moved, the CPU skips the span
//     and its entries keep last frame's matrices — which came from meshWorld.
//     Uploading the live matrix instead would make the GPU "more current" than
//     the CPU and the equality check would fail on exactly the frames where
//     nothing is wrong.
//   * The instance matrices are re-sent only when the CPU re-read them, i.e.
//     when EntrySpan::movedThisFrame said so. That keeps
//     instanceMatrix()->needsUpdate() load-bearing (invariant 6) instead of
//     quietly uploading 5 MB a frame for a static field, and it keeps the two
//     sides reading the attribute array at the SAME instants.

void VulkanRenderer::Impl::prepareInstanceExpansion(uint32_t frame) {
            if (!gpuInstanceExpand_ || !instExpand_) return;
            THREEPP_CPUPROF_NAMED(phSpans, "frame.M_instSpanDesc");

            // 1. The GPU-path span list + its two prefix sums. Instanced spans
            //    only; a plain mesh's single entry is already its mesh matrix
            //    and there is nothing to expand.
            instExpandScratch_.clear();
            uint32_t matBase = 0, workBase = 0;
            for (uint32_t i = 0; i < static_cast<uint32_t>(entrySpans_.size()); ++i) {
                const auto& sp = entrySpans_[i];
                if (!sp.inst || sp.count == 0u) continue;
                // Clamp to what the attribute actually holds. InstancedMesh
                // allocates instanceMatrix for maxCount and setCount() can move
                // count below it, so count <= capacity always — but reading past
                // the array on a future API change would be a silent OOB, and the
                // clamped span is still a valid (smaller) comparison.
                const size_t avail = sp.inst->instanceMatrix()->array().size() / 16u;
                const uint32_t n = static_cast<uint32_t>(std::min<size_t>(sp.count, avail));
                if (n == 0u) continue;
                instExpandScratch_.push_back({i, n, matBase, workBase});
                matBase  += n;
                workBase += n;
            }
            instExpandMatrixTotal_ = matBase;
            instExpandWorkTotal_   = workBase;

            // 2. A layout change invalidates every per-slot "already uploaded"
            //    stamp: slot k of the list no longer describes the same span.
            if (instExpandScratch_ != instExpandSpans_) {
                instExpandSpans_ = instExpandScratch_;
                instExpandSerial_.assign(instExpandSpans_.size(), 1ull);
                for (uint32_t f = 0; f < kFramesInFlight; ++f)
                    instExpandFifSerial_[f].assign(instExpandSpans_.size(), 0ull);
            }
            if (instExpandSpans_.empty()) return;

            instExpand_->prepareFrame(frame,
                                      static_cast<uint32_t>(instExpandSpans_.size()),
                                      instExpandMatrixTotal_,
                                      static_cast<uint32_t>(lastVisibleEntries_.size()));
            // A reallocated pool holds garbage — every span is stale in it.
            if (instExpand_->takeMatrixPoolFresh(frame))
                instExpandFifSerial_[frame].assign(instExpandSpans_.size(), 0ull);

            // 3. SpanDescs: rewritten whole, every frame. O(spans).
            auto* dst = instExpand_->spanPtr(frame);
            for (size_t k = 0; k < instExpandSpans_.size(); ++k) {
                const auto& gs = instExpandSpans_[k];
                const auto& sp = entrySpans_[gs.spanIdx];
                auto& d = dst[k];
                std::memcpy(d.world, sp.meshWorld.data(), 64);
                d.firstEntry = sp.first;
                d.count      = gs.count;
                d.matBase    = gs.matBase;
                d.workBase   = gs.workBase;
                // Content serial: bumped on the frames the CPU re-baked this
                // span, so both frames-in-flight eventually catch up.
                if (sp.movedThisFrame) ++instExpandSerial_[k];
            }
            instExpand_->flushSpans(frame, static_cast<uint32_t>(instExpandSpans_.size()));
            phSpans.stop();

            // 4. The instance matrices themselves — the new per-frame upload
            //    this stage pays for. Version-gated per span per slot; the
            //    dirty range is flushed once rather than per span.
            {
                THREEPP_CPUPROF("frame.M2_instMatUpload");
                float* pool = instExpand_->matrixPtr(frame);
                uint32_t dirtyLo = ~0u, dirtyHi = 0u;
                for (size_t k = 0; k < instExpandSpans_.size(); ++k) {
                    if (instExpandFifSerial_[frame][k] == instExpandSerial_[k]) continue;
                    instExpandFifSerial_[frame][k] = instExpandSerial_[k];
                    const auto& gs = instExpandSpans_[k];
                    const auto& src = entrySpans_[gs.spanIdx].inst->instanceMatrix()->array();
                    const size_t n = size_t(gs.count) * 16u;
                    std::memcpy(pool + size_t(gs.matBase) * 16u, src.data(), n * sizeof(float));
                    dirtyLo = std::min(dirtyLo, gs.matBase);
                    dirtyHi = std::max(dirtyHi, gs.matBase + gs.count);
                }
                if (dirtyHi > dirtyLo) instExpand_->flushMatrices(frame, dirtyLo, dirtyHi - dirtyLo);
            }
        }

// ParticleField, phase 0. The cost claim the whole entity rests on is visible
// right here: this function is O(fields) plus ONE memcpy per field whose sim
// advanced. There is no per-particle loop anywhere in it, and nothing it writes
// grows the entry list, the draw list or the TLAS.
// What a spray (ParticleField::Spray) needs of this frame besides its field: the view its parcels are ordered for, the
// sun, the sky's map and the clock.
void VulkanRenderer::Impl::aimSpray(const Camera& camera) {
            if (!particleFieldPass_ || particleFields_.empty()) return;
            vulkan::SprayView v{};
            const auto& m = camera.matrixWorld->elements;
            for (int i = 0; i < 3; ++i) {
                v.eye[i]     = static_cast<float>(m[12 + i]);
                v.forward[i] = -static_cast<float>(m[8 + i]);
                v.sun[i]     = bbSunDirWorld_[i];
            }
            const float fl = std::sqrt(v.forward[0] * v.forward[0] + v.forward[1] * v.forward[1] + v.forward[2] * v.forward[2]);
            for (float& f : v.forward) f /= std::max(fl, 1e-6f);
            v.pixelsPerRadian = 0.5f * static_cast<float>(camera.projectionMatrix.elements[5]) *
                                static_cast<float>(std::max(ctx->swapchainExtent().height, 1u));
            std::copy_n(envKnobs_.envToWorld, 9, v.worldToEnv);// its transpose by columns: the same nine numbers by rows
            v.envIntensity = envKnobs_.envIntensity;
            v.env          = envImage.view;
            v.envSampler   = envImage.sampler;
            v.envMips      = envImage.mipLevels;
            v.now          = frameNowSec();
            particleFieldPass_->setSprayView(v);
        }

// The sea a spray is thrown from: the cascades' images of cascades 0 and 1 and the constants the drawn surface and its
// whitecaps have them by (recordDisplacedUpdate). False until the ocean has been drawn with its derivative fields.
bool VulkanRenderer::Impl::describeSpraySea(const DisplacedMesh& dm, vulkan::SpraySea& s) {
            const auto it = displacedStates.find(&dm);
            if (it == displacedStates.end() || !it->second->chopOn || !waterDisplace_) return false;
            auto& st = *it->second;
            if (!(st.cascadeMask & 1u) || !st.cascades[0].dyn) return false;
            auto& c0 = st.cascades[0];
            auto& c1 = st.cascades[(st.cascadeMask & 2u) ? 1u : 0u];
            s.view[0] = c0.dyn->ht().view;
            s.view[1] = c0.dyn->displacement().view;
            s.view[2] = c0.dyn->jacDiag().view;
            // Cascade 1 through its mipped copies where it has them: the fold is read at a level (DisplacedMesh::kFoldFoamLength).
            const bool mips = st.c1Mips && (st.cascadeMask & 2u);
            s.view[3] = mips ? st.c1Mips->view(0) : c1.dyn->ht().view;
            s.view[4] = mips ? st.c1Mips->view(1) : c1.dyn->displacement().view;
            s.view[5] = mips ? st.c1Mips->view(3) : c1.dyn->jacDiag().view;
            s.sampler[0] = waterDisplace_->sampler();
            s.sampler[1] = mips ? st.c1Mips->sampler() : waterDisplace_->sampler();
            s.mask       = st.cascadeMask & 3u;
            s.shore      = st.wake ? st.wake->shoreDepthAddress() : 0u;
            const auto& p = dm.params;
            s.tile[0]     = p.tileSize0;
            s.tile[1]     = std::max(p.tileSize1, 1e-3f);
            if (mips)
                s.foldLevel = std::max(0.f, std::log2(DisplacedMesh::kFoldFoamLength /
                                                      (2.f * p.tileSize1 / static_cast<float>(c1.dyn->ht().width))));
            if (dm.boundWavesOn()) {
                s.boundKm[0] = st.boundKm[0];
                s.boundKm[1] = st.boundKm[1];
            }
            s.waveScale   = p.waveScale;
            s.sharpness   = dm.cwmOn() ? dm.effectiveCrestSharpness() : 0.f;
            s.foldJ       = s.sharpness > 0.f ? DisplacedMesh::kSteepFoldFoamJacobian : DisplacedMesh::kFoldFoamJacobian;
            s.foldInvRamp = 1.f / DisplacedMesh::kFoldFoamRamp;
            const auto& m = dm.matrixWorld->elements;
            for (int i = 0; i < 3; ++i) s.at[i] = static_cast<float>(m[12 + i]);
            // A breaking crest runs at some 0.7 of its wave's phase speed, and the waves that break are the peak's and
            // the shorter ones that ride on it.
            const float peak = DisplacedMesh::peakWavelength(p.windSpeed, p.fetch);
            s.peakSpeed = 0.62f * std::sqrt(9.81f * std::max(peak, 1.f) / (2.f * math::PI));
            Weather w;
            w.windSpeed   = p.windSpeed;
            w.fetch       = p.fetch;
            w.swellHeight = p.swellHeight;
            s.highest = 1.4f * static_cast<float>(w.significantWaveHeight()) * std::max(p.waveScale, 0.f) + 0.5f;
            s.wind[0] = p.windSpeed * std::cos(p.windTheta);
            s.wind[2] = p.windSpeed * std::sin(p.windTheta);
            for (std::uint32_t i = 0; i < DisplacedMesh::kMaxVessels && s.hulls < vulkan::kSprayMaxHulls; ++i) {
                const auto& h = dm.vesselHull(i);
                if (!(h.halfLength > 0.f)) continue;
                const float row[12] = {h.centerX, h.centerZ, h.halfLength, h.halfBeam, h.sinYaw, h.cosYaw,
                                       h.centerY, h.pitch, h.roll, h.sternBeam, h.bowPower, h.open ? h.flare : -1.f};
                std::memcpy(s.hull[3 * s.hulls], row, sizeof(row));
                ++s.hulls;
            }
            return true;
        }

void VulkanRenderer::Impl::prepareParticleFields(uint32_t frame) {
            if (!particleFieldPass_) return;
            // Nothing to do and nothing to sweep: the common scene. Skip
            // before the profiler scope so it only counts frames that
            // actually paid.
            if (particleFields_.empty() &&
                particleFieldPass_->liveFieldCount() == 0) return;
            THREEPP_CPUPROF("frame.P_particleFields");
            // F5: the acceleration structure the surface bake traces. Handed
            // over every frame with the frame in flight, whose own set the
            // pass rewrites when the structure changed (a structural rebuild,
            // or a slot pool growth, which does not wait for the device): this
            // is that frame's post-fence window. Given here rather than in
            // rewriteDeferredDescriptors because the pass is created lazily
            // and may not exist when that last ran.
            particleFieldPass_->setTlas(tlas, frame);
            // Beside it, and for the sun-occlusion query that shares its set:
            // this frame's slot of the GeometryDesc ring, whose foamAddress is
            // how that query tells a water hit (walk past it) from a hull hit
            // (that is the shadow). Per frame, because the ring rotates.
            particleFieldPass_->setSceneGeomAddress(
                    geometryDescsBuffers[frame].address);
            particleFieldRecs_.clear();
            particleFieldRecs_.reserve(particleFields_.size());
            for (const auto& [field, entryIndex] : particleFields_) {
                if (!field) continue;
                // Vertices per proxy instance, from the SAME record
                // buildIndirectDrawData puts in the DrawInfo —
                // a mismatch would draw the proxy's index buffer against the
                // wrong vertex count. 0 when MeshRepr is off or the proxy has
                // not uploaded, which parks the field's draw for the frame.
                uint32_t vcount = 0u;
                if (entryIndex < lastVisibleEntries_.size()) {
                    const auto& en = lastVisibleEntries_[entryIndex];
                    if (const BlasRecord* rec = resolveBlasForEntry(en)) {
                        if (rec->vertex.handle != VK_NULL_HANDLE) {
                            vcount = rec->index.handle != VK_NULL_HANDLE ? rec->indexCount : rec->vertexCount;
                        }
                    }
                }
                // classId read live, not cached at expansion: setObjectClassId
                // is a per-frame-editable label and a field is one lookup.
                particleFieldRecs_.push_back({field, entryIndex,
                                              classIdForObject(*field), vcount});
            }
            particleFieldPass_->setDownwash(downwashAddr_);
            particleFieldPass_->prepareFrame(frameSerial_, frame, particleFieldRecs_);
            updateParticleDensityUbo(frame);
        }

// ── ParticleField density volumes (phase 2, plan §3.3) ───────────────────────
// The two handles bindings 67/68 always name. Created once, never resized, and
// deliberately owned HERE rather than by ParticleFieldPass: the deferred
// descriptor sets are written before the pass is lazily constructed, and go on
// being written on every scene that never gets a field.
void VulkanRenderer::Impl::ensureParticleDensityResources() {
            if (particleDensityUbos_[0].handle == VK_NULL_HANDLE) {
                vulkan::ParticleDensityUboGpu zero{};
                for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                    particleDensityUbos_[f] = createBuffer(
                            ctx->allocator(), ctx->device(), sizeof(zero),
                            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                    // counts.x == 0 ⇒ particleDensity() returns 0.0 before a
                    // single field exists, so the very first frame is already
                    // the dust-free answer rather than whatever VMA handed us.
                    uploadHostVisible(ctx->allocator(), particleDensityUbos_[f], &zero, sizeof(zero));
                }
            }
            if (particleDensityDummy_.image == VK_NULL_HANDLE) {
                particleDensityDummy_ = createImage3D(
                        1u, 1u, 1u, VK_FORMAT_R32_UINT,
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        "particleDensityDummy (1x1x1, binding 67 placeholder)");
                // GENERAL, matching what the real volumes declare, and cleared
                // to 0 so a slot that is bound but never written still reads as
                // "no dust" rather than as uninitialised device memory. The
                // shader never samples an unused slot (counts.x gates it), but
                // a descriptor whose image has never been transitioned is a
                // validation error the moment the set is bound.
                VkCommandBuffer cb = beginOneShot();
                VkImageMemoryBarrier imb{};
                imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                imb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                imb.srcAccessMask = 0;
                imb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                imb.image = particleDensityDummy_.image;
                imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &imb);
                VkClearColorValue zero{};
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cb, particleDensityDummy_.image,
                                     VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
                endAndSubmitOneShot(cb);
            }
            // The r16f twin, for binding 69 (the shade's linear-sampled
            // mirrors). Same GENERAL + cleared-to-zero contract, same reason.
            if (particleDensityLinDummy_.image == VK_NULL_HANDLE) {
                particleDensityLinDummy_ = createImage3D(
                        1u, 1u, 1u, VK_FORMAT_R16_SFLOAT,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        "particleDensityLinDummy (1x1x1, binding 69 placeholder)");
                VkCommandBuffer cb = beginOneShot();
                VkImageMemoryBarrier imb{};
                imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                imb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                imb.srcAccessMask = 0;
                imb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                imb.image = particleDensityLinDummy_.image;
                imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &imb);
                VkClearColorValue zero{};
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cb, particleDensityLinDummy_.image,
                                     VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
                endAndSubmitOneShot(cb);
            }
        }

// Publish this frame's volume boxes. O(volumes), post-fence / pre-record — the
// same window every other ParticleField write lands in (R6).
void VulkanRenderer::Impl::updateParticleDensityUbo(uint32_t frame) {
            if (!particleFieldPass_) return;
            ensureParticleDensityResources();

            vulkan::ParticleDensityUboGpu ubo{};
            const auto& vols = particleFieldPass_->densityVolumes();
            const uint32_t n = std::min<uint32_t>(
                    static_cast<uint32_t>(vols.size()), vulkan::kMaxDensityFields);
            // Unbound slots keep the zero-initialised albedo/emission of the
            // struct: the shader never indexes past counts.x, but a NaN or a
            // stale temperature in a slot a future frame promotes to live is
            // exactly the class of bug that only shows up under churn.
            uint32_t emissive = 0;
            for (uint32_t i = 0; i < n; ++i) {
                ubo.boxMin[i][0] = vols[i].boxMin[0];
                ubo.boxMin[i][1] = vols[i].boxMin[1];
                ubo.boxMin[i][2] = vols[i].boxMin[2];
                ubo.boxMin[i][3] = vols[i].resolution;
                ubo.boxInvSize[i][0] = vols[i].boxInvSize[0];
                ubo.boxInvSize[i][1] = vols[i].boxInvSize[1];
                ubo.boxInvSize[i][2] = vols[i].boxInvSize[2];
                ubo.boxInvSize[i][3] = vols[i].solved;
                // PER FIELD since plans/particle-atmosphere.md F-A — this used
                // to be one shared vec4 filled from the first enabled field.
                ubo.albedoAniso[i][0] = vols[i].albedo[0];
                ubo.albedoAniso[i][1] = vols[i].albedo[1];
                ubo.albedoAniso[i][2] = vols[i].albedo[2];
                ubo.albedoAniso[i][3] = vols[i].anisotropy;
                for (uint32_t c = 0; c < 4; ++c) ubo.emission[i][c] = vols[i].emission[c];
                if (vols[i].emission[0] > 0.f) emissive = 1;
            }
            ubo.counts[0] = n;
            // ONE uniform branch for the whole march: the emissive path (the
            // blackbody term and the 32-step base count) is skipped wholesale
            // when this is 0, so a dust-only scene never pays for fire. (The
            // hash dither and the world-step raise apply to every march now —
            // see the march-grid rules in deferred_shade_60_fog_volumetrics.)
            ubo.counts[1] = emissive;
            uploadHostVisible(ctx->allocator(), particleDensityUbos_[frame], &ubo, sizeof(ubo));

            // The bound volume LIST changed (a field gained or lost its volume):
            // every view's set names a stale view. Refresh THIS slot now — its
            // fence has signaled, which is what makes the write legal — and mark
            // the others so they refresh at the top of their own frames.
            const uint64_t gen = particleFieldPass_->densityGeneration();
            if (particleDensityDescGen_[frame] != gen) {
                for (uint32_t f = 0; f < kFramesInFlight; ++f)
                    if (f != frame) deferredDescDirty_[f] = true;
                forEachLiveView([&] { rewriteDeferredDescriptors(static_cast<int>(frame)); });
            }
        }

// ── Splat reflection volumes (plans/splat-volume-reflections.md, Part 2) ─────
// The two handles bindings 70/71 always name. The particle-density pair above,
// copied — created once, never resized, and owned HERE rather than by SplatPass
// for the same reason: the deferred descriptor sets are written before any
// cloud exists and go on being written on every scene that never gets one.
void VulkanRenderer::Impl::ensureSplatVolumeResources() {
            if (splatVolumeUbos_[0].handle == VK_NULL_HANDLE) {
                vulkan::SplatVolumeUboGpu zero{};
                for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                    splatVolumeUbos_[f] = createBuffer(
                            ctx->allocator(), ctx->device(), sizeof(zero),
                            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                    // counts.x == 0 ⇒ svLeg returns EXACTLY 1.0 / vec3(0) before
                    // a single cloud exists, so the very first frame is already
                    // the splat-free answer rather than whatever VMA handed us.
                    uploadHostVisible(ctx->allocator(), splatVolumeUbos_[f], &zero, sizeof(zero));
                }
            }
            if (splatVolumeDummy_.image == VK_NULL_HANDLE) {
                // rgba16f, matching the baked volumes — the array is one
                // descriptor type and one format for live and unused slots
                // alike. SAMPLED only: nothing ever writes this one.
                splatVolumeDummy_ = createImage3D(
                        1u, 1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        "splatVolumeDummy (1x1x1, binding 70 placeholder)");
                // GENERAL, matching what SplatPass::Cloud::volume declares for
                // its whole life, and cleared to 0 so a slot that is bound but
                // never written reads as "no cloud" rather than as uninitialised
                // device memory. The shader never samples an unused slot
                // (counts.x gates it), but a descriptor whose image has never
                // been transitioned is a validation error the moment the set is
                // bound — the particleDensityDummy_ contract, copied.
                VkCommandBuffer cb = beginOneShot();
                VkImageMemoryBarrier imb{};
                imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                imb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                imb.srcAccessMask = 0;
                imb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                imb.image = splatVolumeDummy_.image;
                imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &imb);
                VkClearColorValue zero{};
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cb, splatVolumeDummy_.image,
                                     VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
                endAndSubmitOneShot(cb);
            }
        }

// The eight views binding 70 names right now. ONE producer for both consumers
// (the descriptor write and the staleness key), so they cannot disagree.
void VulkanRenderer::Impl::splatVolumeBindViews(
        std::array<VkImageView, vulkan::kMaxSplatVolumes>& out) {
            ensureSplatVolumeResources();
            uint32_t n = 0;
            if (splat_) {
                for (const auto& v : splat_->volumeEntries()) {
                    if (n >= vulkan::kMaxSplatVolumes) break;
                    out[n++] = v.view;
                }
            }
            for (uint32_t i = n; i < vulkan::kMaxSplatVolumes; ++i)
                out[i] = splatVolumeDummy_.view;
        }

// FNV-1a over (generation, the eight bound handles). See the declaration for
// why the handles and not the generation alone.
uint64_t VulkanRenderer::Impl::splatVolumeBindKey() {
            std::array<VkImageView, vulkan::kMaxSplatVolumes> views{};
            splatVolumeBindViews(views);
            uint64_t h = 0xcbf29ce484222325ull;
            auto mix = [&h](uint64_t v) { h ^= v; h *= 0x100000001b3ull; };
            mix(splat_ ? splat_->volumeGeneration() : 0ull);
            for (VkImageView v : views) {
                // memcpy, not a cast: a non-dispatchable handle is a pointer on
                // 64-bit and a uint64_t on 32-bit, and only one of those casts
                // compiles on each.
                std::uint64_t raw = 0;
                static_assert(sizeof(VkImageView) <= sizeof(raw));
                std::memcpy(&raw, &v, sizeof(v));
                mix(raw);
            }
            return h;
        }

// Publish this frame's splat volumes. O(volumes), post-fence / pre-record, and
// after collectSplatClouds' syncClouds — which is what guarantees a cloud
// uploaded this frame is already BAKED before the UBO names it.
//
// Everything the shader needs is composed HERE rather than there: worldToUvw is
// an inverse, the world AABB is eight transformed corners, and both belong on
// the host where they are paid once per volume per frame instead of once per
// step per pixel.
void VulkanRenderer::Impl::updateSplatVolumeUbo(uint32_t frame) {
            splatVolumeActiveThisFrame_ = false;
            if (!splat_) return;
            ensureSplatVolumeResources();

            // THREEPP_VK_SPLATVOL_SIGMA — the ONE calibration knob (an A/B
            // lever, not authored data). Read once: it multiplies sigma at
            // SAMPLE time, so a run must not be able to change it mid-flight and
            // leave two frames disagreeing about the same cloud.
            static const float sigmaScale = [] {
                const float v = static_cast<float>(vulkan::env::number("THREEPP_VK_SPLATVOL_SIGMA").value_or(1.0));
                return (std::isfinite(v) && v > 0.f) ? v : 1.f;
            }();

            vulkan::SplatVolumeUboGpu ubo{};
            const auto entries = splat_->volumeEntries();
            const uint32_t n = std::min<uint32_t>(
                    static_cast<uint32_t>(entries.size()), vulkan::kMaxSplatVolumes);
            // Unbound slots keep the zero-initialised matrices/boxes of the
            // struct: the shader never indexes past counts.x, but a stale matrix
            // in a slot a future frame promotes to live is exactly the class of
            // bug that only shows up under churn (the density table's reason,
            // verbatim).
            for (uint32_t i = 0; i < n; ++i) {
                const auto& e = entries[i];
                Matrix4 model;
                std::memcpy(model.elements.data(), e.model, 64);

                // world -> UVW = boxNormalise(localBoxMin, localBoxSize) *
                // inverse(model). The normalisation is folded in on the host so
                // the per-step transform is one mat4 multiply.
                Matrix4 inv;
                inv.copy(model).invert();
                Matrix4 norm;// identity by construction
                for (int a = 0; a < 3; ++a) {
                    const float s = (e.localBoxSize[a] > 0.f) ? e.localBoxSize[a] : 1.f;
                    norm.elements[static_cast<size_t>(a * 5)]   = 1.f / s;// diag(a,a)
                    norm.elements[static_cast<size_t>(12 + a)]  = -e.localBoxMin[a] / s;
                }
                Matrix4 worldToUvw;
                worldToUvw.multiplyMatrices(norm, inv);
                std::memcpy(ubo.worldToUvw[i], worldToUvw.elements.data(), 64);

                // Conservative world AABB of the OBB: the 8 transformed corners.
                // Only the interval clip uses it; the exact membership test is
                // the in-UVW one the shader runs after the matrix, so "too big"
                // costs steps outside the cloud and never a wrong pixel.
                float mn[3] = {1e30f, 1e30f, 1e30f};
                float mx[3] = {-1e30f, -1e30f, -1e30f};
                const auto& m = model.elements;
                for (int c = 0; c < 8; ++c) {
                    const float lx = e.localBoxMin[0] + ((c & 1) ? e.localBoxSize[0] : 0.f);
                    const float ly = e.localBoxMin[1] + ((c & 2) ? e.localBoxSize[1] : 0.f);
                    const float lz = e.localBoxMin[2] + ((c & 4) ? e.localBoxSize[2] : 0.f);
                    const float wx = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
                    const float wy = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
                    const float wz = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
                    mn[0] = std::min(mn[0], wx); mx[0] = std::max(mx[0], wx);
                    mn[1] = std::min(mn[1], wy); mx[1] = std::max(mx[1], wy);
                    mn[2] = std::min(mn[2], wz); mx[2] = std::max(mx[2], wz);
                }
                for (int a = 0; a < 3; ++a) {
                    ubo.worldBoxMin[i][a] = mn[a];
                    ubo.worldBoxMax[i][a] = mx[a];
                }

                // sigma is baked per LOCAL metre, so a scaled cloud needs it
                // re-expressed per WORLD metre: divide by the uniform-equivalent
                // scale s = cbrt(|det model3x3|). Exact for uniform scale, a
                // stated approximation otherwise (the plan says so out loud).
                const float det = m[0] * (m[5] * m[10] - m[9] * m[6]) -
                                  m[4] * (m[1] * m[10] - m[9] * m[2]) +
                                  m[8] * (m[1] * m[6] - m[5] * m[2]);
                const float s = std::cbrt(std::fabs(det));
                // A degenerate (zero-scale, mirrored-to-flat) matrix would make
                // this Inf; 1.0 keeps the volume readable instead of poisoning
                // every reflection that taps it.
                const float sSafe = (std::isfinite(s) && s > 1e-6f) ? s : 1.f;
                ubo.params[i][0] = sigmaScale / sSafe;
                // The voxel edge goes the OTHER way through the same scale:
                // sigma per local metre shrinks by s, a local length grows by
                // it. The march reads this as its resolution floor
                // (splat_volume.glsl, adaptive step count).
                ubo.params[i][1] = e.voxelLocal * sSafe;
            }
            ubo.counts[0] = n;
            uploadHostVisible(ctx->allocator(), splatVolumeUbos_[frame], &ubo, sizeof(ubo));
            splatVolumeActiveThisFrame_ = n > 0;

            // The bound volume LIST changed (a bake completed, a cloud stopped
            // being visible, a cloud was freed): every view's set names the
            // wrong views. Refresh this slot now — its fence has signaled,
            // which is what makes the write legal — and mark the others so they
            // refresh at the top of their own frames. The churn is the design:
            // a cloud that appears and disappears rewrites two sets rather
            // than stalling the device.
            //
            // Keyed on the HANDLES, not on volumeGeneration() alone — see
            // splatVolumeBindKey. Dropping a hidden cloud's view here is what
            // gives retireStale the framesInFlight+1 margin its own timing
            // argument assumes; on the generation alone the set still named the
            // view at the moment SplatPass destroyed it, which the validation
            // gate reports as VUID-vkDestroyImageView-imageView-01026.
            const uint64_t key = splatVolumeBindKey();
            if (splatVolumeDescKey_[frame] != key) {
                for (uint32_t f = 0; f < kFramesInFlight; ++f)
                    if (f != frame) deferredDescDirty_[f] = true;
                forEachLiveView([&] { rewriteDeferredDescriptors(static_cast<int>(frame)); });
            }
        }

// The whole density representation's per-frame GPU cost: one clear + one
// dispatch per field, at the head of the frame command buffer and BEFORE any
// view's froxel pass. Once for all views — the volume is world-anchored (R9).
void VulkanRenderer::Impl::recordParticleDensityScatter(VkCommandBuffer cb, uint32_t frame) {
            if (!particleFieldPass_ || !particleFieldPass_->densityActive()) return;
            gpuTimings_->begin(cb, vulkan::TP_ParticleDensity, frame);
            particleFieldPass_->recordDensityScatter(cb);
            gpuTimings_->end(cb, vulkan::TP_ParticleDensity, frame);
        }

// The device-side liveCount -> instanceCount publish. Head of the frame command
// buffer, beside recordInstanceExpansion, and for the same structural reason:
// no dependants, its own phase, and it must precede every consumer.
void VulkanRenderer::Impl::recordParticleFieldCounts(VkCommandBuffer cb) {
            if (!particleFieldPass_) return;
            // F6: the interop snapshot shares this call site rather than
            // earning a third one. Both are head-of-frame device copies that
            // must precede every consumer of a field, and this site is already
            // the one that guarantees that — it runs before the density
            // scatter and before any view's raster pass. The snapshot goes
            // FIRST of the two because the counts copy publishes how much of
            // what it just wrote is live.
            particleFieldPass_->recordInteropSnapshot(cb);
            particleFieldPass_->recordCounts(cb);
        }

// The device emitter. FIRST of the ParticleField block, because everything else
// in it reads what this writes: the density scatter samples the positions, the
// G-buffer draw pulls them per vertex, and the counts copy — while independent
// — belongs after so the block reads in dependency order.
void VulkanRenderer::Impl::recordParticleFieldEmit(VkCommandBuffer cb, uint32_t frame) {
            if (!particleFieldPass_ || !particleFieldPass_->emitActive()) return;
            gpuTimings_->begin(cb, vulkan::TP_ParticleEmit, frame);
            // F5: the surface height bake, immediately before the emitter that
            // reads it — and INSIDE the same timestamp bracket, deliberately. A
            // bake is recorded on a handful of frames out of thousands (a
            // structural change, a follow-centre snap), so a timer of its own
            // would read zero almost always and would hide the spike among the
            // frames that did nothing; folded in, TP_ParticleEmit reports what
            // the emitter block actually cost on the frame it happened. A bake
            // is only ever queued alongside an emit dispatch, so the early-out
            // above cannot skip one that was scheduled.
            particleFieldPass_->recordSurfaceBake(cb);
            particleFieldPass_->recordEmit(cb);
            gpuTimings_->end(cb, vulkan::TP_ParticleEmit, frame);
        }

void VulkanRenderer::Impl::recordInstanceExpansion(VkCommandBuffer cb, uint32_t frame) {
            if (!gpuInstanceExpand_ || !instExpand_ || instExpandSpans_.empty()) return;
            gpuTimings_->begin(cb, vulkan::TP_InstanceExpand, frame);
            instExpand_->record(cb, frame,
                                static_cast<uint32_t>(instExpandSpans_.size()),
                                instExpandWorkTotal_);
            gpuTimings_->end(cb, vulkan::TP_InstanceExpand, frame);
        }

VkBuffer VulkanRenderer::Impl::uploadLodFades(uint32_t frame) {
            // One word per entry the producers can read: past the end of
            // entryLodFade_ (the CPU's "i < size" test) the word is 0.
            const size_t have = entryLodFade_.size();
            const size_t n = std::max({have, lastVisibleEntries_.size(), size_t(1)});
            Buffer& b = lodFadeBuffers_[frame];
            const VkDeviceSize bytes = VkDeviceSize(n) * sizeof(uint32_t);
            if (b.size < bytes) {
                // This slot's fence has signaled and the sets that name the
                // buffer are rewritten below: a plain swap.
                destroyBuffer(ctx->allocator(), b);
                b = createBuffer(ctx->allocator(), ctx->device(), std::max<VkDeviceSize>(bytes * 2, 4096u),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO,
                                 VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                         VMA_ALLOCATION_CREATE_MAPPED_BIT);
                lodFadeUploaded_[frame] = lodFadeVersion_ - 1u;
                lodFadeDirty_[frame].markWhole();
            }
            if (lodFadeUploaded_[frame] != lodFadeVersion_ || lodFadeUploadedCount_[frame] != n) {
                auto& dirty = lodFadeDirty_[frame];
                if (dirty.whole || !dirty.any() || lodFadeUploadedCount_[frame] != n) {
                    if (have > 0u) uploadHostVisible(ctx->allocator(), b, entryLodFade_.data(), have * sizeof(uint32_t));
                    if (have < n) {
                        const std::vector<uint32_t> zeros(n - have, 0u);
                        uploadHostVisible(ctx->allocator(), b, zeros.data(), zeros.size() * sizeof(uint32_t),
                                          have * sizeof(uint32_t));
                    }
                } else {
                    // Only the spans whose words changed since this slot's last
                    // upload.
                    void* mapped = nullptr;
                    check(vmaMapMemory(ctx->allocator(), b.alloc, &mapped), "vmaMapMemory(lod fade ranges)");
                    for (auto [first, last] : dirty.ranges) {
                        last = std::min<uint32_t>(last, static_cast<uint32_t>(have));
                        if (first >= last) continue;
                        const VkDeviceSize off = VkDeviceSize(first) * 4u, bytes = VkDeviceSize(last - first) * 4u;
                        std::memcpy(static_cast<uint8_t*>(mapped) + off, &entryLodFade_[first], bytes);
                        flushHostWrites(ctx->allocator(), b.alloc, off, bytes);
                    }
                    vmaUnmapMemory(ctx->allocator(), b.alloc);
                }
                dirty.clear();
                lodFadeUploaded_[frame] = lodFadeVersion_;
                lodFadeUploadedCount_[frame] = n;
            }
            return b.handle;
        }

void VulkanRenderer::Impl::prepareDrawGen(uint32_t frame) {
            if (!drawGenActive_) return;
            const auto n = static_cast<uint32_t>(drawGenSpans_.size());
            // The expansion covers every instanced span and has just sized its
            // world buffer for this frame's entries. If it ever did not, the
            // reserved records would draw whatever they held: they are made
            // empty instead (a missed frame, never a wrong one).
            const bool covered = drawGen_ && instExpand_ && !instExpandSpans_.empty() &&
                                 instExpand_->worldBuffer() != VK_NULL_HANDLE &&
                                 instExpand_->worldCapacity() >= lastVisibleEntries_.size();
            if (!covered) {
                void* mapped = nullptr;
                check(vmaMapMemory(ctx->allocator(), view().indirectCmdBuffers[frame].alloc, &mapped),
                      "vmaMapMemory(drawGen fallback)");
                auto* cmds = static_cast<VkDrawIndirectCommand*>(mapped);
                for (const auto& d : drawGenSpans_)
                    for (uint32_t j = 0; j < d.count; ++j) cmds[d.recordBase + j] = {0u, 1u, 0u, d.recordBase + j};
                flushHostWrites(ctx->allocator(), view().indirectCmdBuffers[frame].alloc, 0, VK_WHOLE_SIZE);
                vmaUnmapMemory(ctx->allocator(), view().indirectCmdBuffers[frame].alloc);
                drawGenActive_ = false;
                return;
            }
            drawGen_->prepareFrame(frame, n, instExpand_->worldBuffer(), geometryDescsBuffers[frame].handle,
                                   view().drawInfoBuffers[frame].handle, view().indirectCmdBuffers[frame].handle,
                                   uploadLodFades(frame));
            std::memcpy(drawGen_->spanPtr(frame), drawGenSpans_.data(), size_t(n) * sizeof(vulkan::DrawGen::SpanDesc));
            drawGen_->flushSpans(frame, n);
        }

void VulkanRenderer::Impl::recordDrawGen(VkCommandBuffer cb, uint32_t frame) {
            if (!drawGenActive_ || !drawGen_) return;
            vulkan::DrawGen::Pc pc{};
            std::memcpy(pc.planes, drawGenPlanes_, sizeof(pc.planes));
            pc.spanCount       = static_cast<uint32_t>(drawGenSpans_.size());
            pc.totalWork       = drawGenWork_;
            pc.geomStrideWords = static_cast<uint32_t>(sizeof(GeometryDesc) / 4u);
            pc.geomFlagsWord   = static_cast<uint32_t>(offsetof(GeometryDesc, flags) / 4u);
            drawGen_->record(cb, frame, pc);
        }

bool VulkanRenderer::Impl::verifyDrawGen(VulkanRenderer::DrawGenCheck& out) {
            out = {};
            if (!gpuDrawGenCheck_ || drawGenExpected_.empty()) return false;
            // Same reason as verifyInstanceExpansion: render() leaves the frame
            // open; close it, then wait for it.
            if (frameState_ != FrameState::Idle) endFrame();
            check(vkDeviceWaitIdle(ctx->device()), "vkDeviceWaitIdle(drawGenCheck)");
            ViewContext& pv = primaryView();
            const uint32_t f = drawGenExpectedFrame_;
            const Buffer& dBuf = pv.drawInfoBuffers[f];
            const Buffer& cBuf = pv.indirectCmdBuffers[f];
            if (dBuf.handle == VK_NULL_HANDLE || cBuf.handle == VK_NULL_HANDLE) return false;
            void* dMap = nullptr;
            void* cMap = nullptr;
            check(vmaMapMemory(ctx->allocator(), dBuf.alloc, &dMap), "vmaMapMemory(drawGenCheck draws)");
            check(vmaMapMemory(ctx->allocator(), cBuf.alloc, &cMap), "vmaMapMemory(drawGenCheck cmds)");
            invalidateHostReads(ctx->allocator(), dBuf.alloc, 0, VK_WHOLE_SIZE);
            invalidateHostReads(ctx->allocator(), cBuf.alloc, 0, VK_WHOLE_SIZE);
            const auto* draws = static_cast<const DrawInfoGpu*>(dMap);
            const auto* cmds  = static_cast<const VkDrawIndirectCommand*>(cMap);
            out.spans = drawGenSpans_.size();
            for (const auto& x : drawGenExpected_) {
                ++out.records;
                const VkDrawIndirectCommand& gc = cmds[x.record];
                if (std::memcmp(&gc, &x.cmd, sizeof(gc)) != 0) ++out.cmdMismatches;
                if ((gc.vertexCount == 0u) != x.culled) ++out.cullMismatches;
                if (!x.culled && std::memcmp(&draws[x.record], &x.draw, sizeof(DrawInfoGpu)) != 0)
                    ++out.drawInfoMismatches;
            }
            vmaUnmapMemory(ctx->allocator(), cBuf.alloc);
            vmaUnmapMemory(ctx->allocator(), dBuf.alloc);
            return true;
        }

void VulkanRenderer::Impl::prepareTlasGen(uint32_t frame) {
            if (!tlasGenActive_ || !pendingTlasRefit_) {
                tlasGenActive_ = false;
                return;
            }
            const auto n = static_cast<uint32_t>(tlasGenSpans_.size());
            Buffer& instBuf = tlasInstancesBuffers[frame];
            const bool covered = tlasGen_ && instExpand_ && !instExpandSpans_.empty() &&
                                 instExpand_->worldBuffer() != VK_NULL_HANDLE &&
                                 instExpand_->worldCapacity() >= lastVisibleEntries_.size();
            if (!covered) {
                // Never trace an uninitialised instance: make the range inactive
                // (a null BLAS reference), a missed frame, never a wrong one.
                if (instBuf.handle != VK_NULL_HANDLE && tlasGenWork_ > 0u) {
                    void* mapped = nullptr;
                    check(vmaMapMemory(ctx->allocator(), instBuf.alloc, &mapped), "vmaMapMemory(tlasGen fallback)");
                    const size_t base = pendingTlasInstances_.size();
                    std::memset(static_cast<VkAccelerationStructureInstanceKHR*>(mapped) + base, 0,
                                size_t(tlasGenWork_) * sizeof(VkAccelerationStructureInstanceKHR));
                    flushHostWrites(ctx->allocator(), instBuf.alloc, 0, VK_WHOLE_SIZE);
                    vmaUnmapMemory(ctx->allocator(), instBuf.alloc);
                }
                tlasGenActive_ = false;
                return;
            }
            tlasGen_->prepareFrame(frame, n, instExpand_->worldBuffer(), instBuf.handle, uploadLodFades(frame));
            std::memcpy(tlasGen_->spanPtr(frame), tlasGenSpans_.data(), size_t(n) * sizeof(vulkan::TlasGen::SpanDesc));
            tlasGen_->flushSpans(frame, n);
        }

void VulkanRenderer::Impl::recordTlasGen(VkCommandBuffer cb, uint32_t frame) {
            if (!tlasGenActive_ || !tlasGen_) return;
            const vulkan::TlasGen::Pc pc{static_cast<uint32_t>(tlasGenSpans_.size()), tlasGenWork_,
                                         {rayShadowCamPos_[0], rayShadowCamPos_[1], rayShadowCamPos_[2]}};
            tlasGen_->record(cb, frame, pc);
        }

bool VulkanRenderer::Impl::verifyTlasGen(VulkanRenderer::TlasGenCheck& out) {
            out = {};
            if (!gpuDrawGenCheck_ || tlasGenExpected_.empty()) return false;
            if (frameState_ != FrameState::Idle) endFrame();
            check(vkDeviceWaitIdle(ctx->device()), "vkDeviceWaitIdle(tlasGenCheck)");
            const Buffer& buf = tlasInstancesBuffers[tlasGenExpectedFrame_];
            if (buf.handle == VK_NULL_HANDLE) return false;
            void* mapped = nullptr;
            check(vmaMapMemory(ctx->allocator(), buf.alloc, &mapped), "vmaMapMemory(tlasGenCheck)");
            invalidateHostReads(ctx->allocator(), buf.alloc, 0, VK_WHOLE_SIZE);
            const auto* inst = static_cast<const VkAccelerationStructureInstanceKHR*>(mapped) + tlasGenExpectedBase_;
            out.spans = tlasGenSpans_.size();
            for (size_t k = 0; k < tlasGenExpected_.size(); ++k) {
                ++out.instances;
                if (std::memcmp(&inst[k], &tlasGenExpected_[k], sizeof(VkAccelerationStructureInstanceKHR)) != 0)
                    ++out.mismatches;
            }
            vmaUnmapMemory(ctx->allocator(), buf.alloc);
            return true;
        }

bool VulkanRenderer::Impl::verifyInstanceExpansion(VulkanRenderer::InstanceExpandCheck& out) {
            out = {};
            if (!gpuInstanceExpand_ || !instExpand_ || instExpandSpans_.empty()) return false;
            // The dispatch for the frame just rendered is RECORDED but not
            // submitted — render() leaves the command buffer open and the
            // Canvas frame-end callback (or the next render()) closes it. Read
            // it now and we would be comparing this frame's CPU matrices against
            // last frame's GPU output, which is only equal when nothing moved,
            // i.e. exactly when the check proves nothing. Close the frame first.
            if (frameState_ != FrameState::Idle) endFrame();
            std::vector<float> gpu;
            if (!instExpand_->readWorldMatrices(cmdPool, ctx->graphicsQueue(),
                                                static_cast<uint32_t>(lastVisibleEntries_.size()),
                                                gpu))
                return false;
            const size_t haveEntries = gpu.size() / 16u;
            out.spans = instExpandSpans_.size();
            for (const auto& gs : instExpandSpans_) {
                const auto& sp = entrySpans_[gs.spanIdx];
                for (uint32_t j = 0; j < gs.count; ++j) {
                    const size_t e = size_t(sp.first) + j;
                    if (e >= haveEntries || e >= lastVisibleEntries_.size()) continue;
                    const float* g = gpu.data() + e * 16u;
                    const float* c = lastVisibleEntries_[e].worldMatrix.data();
                    ++out.entriesCompared;
                    if (std::memcmp(g, c, 64) == 0) continue;
                    ++out.mismatches;
                    for (int k = 0; k < 16; ++k) {
                        out.maxAbsDiff = std::max(out.maxAbsDiff, std::abs(g[k] - c[k]));
                        // ULP distance of two same-sign finites is the distance
                        // between their bit patterns read as integers — the only
                        // scale-free way to say "one step of float apart".
                        int32_t gi, ci;
                        std::memcpy(&gi, g + k, 4);
                        std::memcpy(&ci, c + k, 4);
                        if ((gi < 0) != (ci < 0)) {
                            out.maxUlpDiff = 0xFFFFFFFFu;// sign straddle: not an ULP story
                        } else {
                            const uint32_t d = static_cast<uint32_t>(std::abs(gi - ci));
                            out.maxUlpDiff = std::max(out.maxUlpDiff, d);
                        }
                    }
                }
            }
            return true;
        }
}// namespace threepp
