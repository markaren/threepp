// Distance-streamed content cells around the LIVE camera.
//
// The pattern `TerrainScatter` uses for grass tufts, lifted out so the forest,
// the bushes and the urban props can share it. The defect it exists to kill:
// every one of those systems used to build its content ONCE, inside a square
// ROI centred on the STARTUP camera target. That is a still-frame trick. Fly
// two kilometres and the world is bare — no trees, no cars — because the ROI
// never moved. A town the camera can walk needs content everywhere, streamed
// by distance from where the camera IS.
//
//   • cells are keyed by (level, cx, cz) and built ONCE, on first activation,
//     by a caller-supplied builder. The result is CACHED for the life of the
//     streamer: leaving a cell removes its subtree from the scene, coming back
//     re-adds the same objects. A cell is never rebuilt while it is cached,
//     and a cell that built nothing is remembered as built-and-empty so it is
//     never re-scanned. A cached cell's GPU assets stay resident with it, so
//     a revisit is a show, not an admission. `evictRadius` (opt-in) drops
//     cached cells that far away instead: their assets are freed and a
//     revisit builds them again, for a session that keeps covering new
//     ground;
//   • two levels. Fine cells (`fineCellSize`) inside `fineRadius`, coarse
//     cells (`coarseFactor` × that edge) out to `coarseRadius`. The two tile
//     the same ground EXACTLY — a coarse cell is a whole block of
//     coarseFactor² fine cells, and a block is represented either by its
//     coarse cell or by its fine cells, never by both — so the seam cannot
//     double-plant a tree or leave a hole. A block changes level on the update
//     after the last cell of the new one is built; until then those cells are
//     attached hidden and the old level stays;
//   • at most `maxCellBuildsPerFrame` cells BUILD per update, so a fly-in
//     stays smooth. Activating a cached cell is free and is not budgeted.
//     The first update builds everything in range in one go: a startup frame
//     is allowed to be slow, and a headless --shot must not photograph a
//     half-grown world;
//   • removal has hysteresis (`removeSlack`): a cell at the ring boundary
//     would otherwise leave and come back every few frames. In the Vulkan
//     renderer both are slot edits (rows of its entry index space written in
//     place, no device drain, temporal history kept for everything else in
//     the frame), but each still costs its frame a little, and the cell's own
//     pixels lose their history every time.
//
// Header-only, threepp core only. update() is main-thread only.

#ifndef THREEPP_EXTRAS_TERRAIN_CELLSTREAMER_HPP
#define THREEPP_EXTRAS_TERRAIN_CELLSTREAMER_HPP

#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace threepp::terrain {

    struct CellStreamerOptions {
        float fineCellSize = 128.f;
        float fineRadius = 800.f;
        float coarseRadius = 1600.f;// <= fineRadius disables the coarse band
        int coarseFactor = 3;       // coarse cell edge = coarseFactor × fine edge
        float removeSlack = 1.3f;   // cells drop beyond radius × this
        int maxCellBuildsPerFrame = 2;
        bool burstFirstUpdate = true;// build the whole first ring in one update
        // Cached cells farther than this from the camera (to their footprint)
        // are dropped from the cache, and with them what they hold (in the
        // Vulkan renderer the next slot edit frees their BLAS records and
        // texture slots); a revisit builds them again. 0 (the default): never,
        // every built cell kept for the streamer's life, so a revisit is only
        // a re-attach and memory grows with the ground covered. Negative: the
        // outer radius x removeSlack, the distance at which a block leaves the
        // ring.
        float evictRadius = 0.f;
        // Cells this far outside a ring (metres, to their footprint) are built
        // and attached HIDDEN ahead of it, with Object3D::resident on what they
        // hold, and shown when they enter it; a cell that leaves a ring but
        // stays within the band is hidden, not detached. The Vulkan renderer
        // admits a hidden mesh over the frames after it was added (its BLAS,
        // its textures' encode and upload), so the frame a cell shows on only
        // flips it visible. 0 (the default) builds and attaches cells as they
        // enter, visible: their admission lands on that frame.
        float prefetchBand = 0.f;
    };

    struct CellStreamerStats {
        int active = 0;   // cells currently in the scene
        int cached = 0;   // cells ever built (kept for revisits)
        int builds = 0;   // built by the last update()
        int adds = 0;     // cached cells re-attached by the last update()
        int removes = 0;  // detached by the last update()
        int pending = 0;  // wanted but not yet built (budget)
        int evictions = 0;// cached cells dropped by the last update() (evictRadius)
        int prefetched = 0;// cells attached hidden: ahead of their ring (prefetchBand), or of their block's change of level
        int shows = 0;     // hidden cells shown by the last update()
        long long totalBuilds = 0, totalRemoves = 0, totalEvictions = 0;
    };

    class CellStreamer: public Group {

    public:
        // level 0 = fine, 1 = coarse. Return nullptr for "this cell holds
        // nothing" — that answer is cached too.
        using Builder = std::function<std::shared_ptr<Object3D>(int level, int cx, int cz,
                                                                float cellSize)>;

        CellStreamer(Builder builder, CellStreamerOptions options = {})
            : o_(options), build_(std::move(builder)) {}

        static std::shared_ptr<CellStreamer> create(Builder builder,
                                                    CellStreamerOptions options = {}) {
            return std::make_shared<CellStreamer>(std::move(builder), options);
        }

        // Call once per frame with the primary camera position.
        void update(const Vector3& camPos) {
            st_.builds = st_.adds = st_.removes = st_.evictions = st_.shows = 0;
            if (!build_) return;

            const float fcs = o_.fineCellSize;
            const int cf = std::max(1, o_.coarseFactor);
            const float ccs = fcs * static_cast<float>(cf);
            const bool twoLevel = o_.coarseRadius > o_.fineRadius * 1.01f;
            const float outer = twoLevel ? o_.coarseRadius : o_.fineRadius;
            const float outerKeep = outer * o_.removeSlack;
            const float band = std::max(0.f, o_.prefetchBand);
            const float scan = std::max(outerKeep, outer + band);

            // ── which cells does this camera want? ─────────────────────────
            // Decided per BLOCK (one coarse cell = cf² fine cells) so the two
            // levels partition the ground instead of overlapping.
            std::map<std::int64_t, float> want;    // key → distance (build order), shown
            std::map<std::int64_t, float> prefetch;// attached hidden, ahead of their ring
            const auto fineCellsOf = [&](int bx, int bz, std::map<std::int64_t, float>& into) {
                for (int i = 0; i < cf; ++i)
                    for (int j = 0; j < cf; ++j) {
                        const int cx = bx * cf + j, cz = bz * cf + i;
                        into[key(0, cx, cz)] = boxDistance(camPos, static_cast<float>(cx) * fcs,
                                                           static_cast<float>(cz) * fcs, fcs);
                    }
            };
            const auto built = [&](int bx, int bz, bool fine) {
                if (!fine) return cells_.count(key(1, bx, bz)) != 0;
                for (int i = 0; i < cf; ++i)
                    for (int j = 0; j < cf; ++j)
                        if (!cells_.count(key(0, bx * cf + j, bz * cf + i))) return false;
                return true;
            };
            const int b0x = ifloor((camPos.x - scan) / ccs);
            const int b1x = ifloor((camPos.x + scan) / ccs);
            const int b0z = ifloor((camPos.z - scan) / ccs);
            const int b1z = ifloor((camPos.z + scan) / ccs);
            ++gen_;
            for (int bz = b0z; bz <= b1z; ++bz) {
                for (int bx = b0x; bx <= b1x; ++bx) {
                    const float d = boxDistance(camPos, static_cast<float>(bx) * ccs,
                                                static_cast<float>(bz) * ccs, ccs);
                    const std::int64_t bk = key(0, bx, bz);
                    auto it = blocks_.find(bk);
                    const bool known = it != blocks_.end();
                    // Hysteresis on both decisions: whether the block is in
                    // range at all, and whether it is drawn fine or coarse.
                    const bool inRange = known ? d <= outerKeep : d <= outer;
                    if (!inRange) {
                        if (known) blocks_.erase(it);
                        // Within the band outside the outer ring: the cells the
                        // block will enter with, hidden.
                        if (band > 0.f && d <= outer + band) {
                            if (twoLevel) prefetch[key(1, bx, bz)] = d;
                            else fineCellsOf(bx, bz, prefetch);
                        }
                        continue;
                    }
                    bool fine = !twoLevel;
                    if (twoLevel) {
                        const bool was = known && it->second.fine;
                        fine = was ? d <= o_.fineRadius * o_.removeSlack : d <= o_.fineRadius;
                        if (known && fine != was && !built(bx, bz, fine)) {
                            if (fine) fineCellsOf(bx, bz, prefetch);
                            else prefetch[key(1, bx, bz)] = d;
                            fine = was;
                        }
                    }
                    if (known) {
                        it->second.fine = fine;
                        it->second.gen = gen_;
                    } else {
                        blocks_[bk] = Block{fine, gen_};
                    }
                    if (fine) {
                        fineCellsOf(bx, bz, want);
                    } else {
                        want[key(1, bx, bz)] = d;
                        // Drawn coarse, within the band of the fine ring: its
                        // fine cells, hidden.
                        if (band > 0.f && d <= o_.fineRadius + band) fineCellsOf(bx, bz, prefetch);
                    }
                }
            }
            for (auto it = blocks_.begin(); it != blocks_.end();)
                it = (it->second.gen != gen_) ? blocks_.erase(it) : std::next(it);

            // ── detach what is no longer wanted ────────────────────────────
            for (auto& [k, c] : cells_) {
                if (!c.active || want.count(k) || prefetch.count(k)) continue;
                if (c.content) remove(*c.content);
                c.active = false;
                ++st_.removes;
                ++st_.totalRemoves;
            }

            // ── attach cached cells (free), build missing ones (budgeted) ──
            std::vector<std::pair<float, std::int64_t>> missing;
            for (const auto& [k, d] : want) {
                auto it = cells_.find(k);
                if (it == cells_.end()) {
                    missing.emplace_back(d, k);
                    continue;
                }
                Cell& c = it->second;
                if (!c.active) {
                    if (c.content) {
                        c.content->visible = true;
                        addRef(*c.content);
                    }
                    c.active = true;
                    c.shown = true;
                    ++st_.adds;
                } else if (!c.shown) {
                    if (c.content) c.content->visible = true;
                    c.shown = true;
                    ++st_.shows;
                }
            }
            std::vector<std::pair<float, std::int64_t>> missingAhead;
            for (const auto& [k, d] : prefetch) {
                if (want.count(k)) continue;
                auto it = cells_.find(k);
                if (it == cells_.end()) {
                    missingAhead.emplace_back(d, k);
                    continue;
                }
                Cell& c = it->second;
                if (!c.active) {
                    if (c.content) {
                        c.content->visible = false;
                        addRef(*c.content);
                    }
                    c.active = true;
                    c.shown = false;
                    ++st_.adds;
                } else if (c.shown) {
                    if (c.content) c.content->visible = false;
                    c.shown = false;
                }
            }
            std::sort(missing.begin(), missing.end());
            int budget = (first_ && o_.burstFirstUpdate) ? static_cast<int>(missing.size())
                                                         : std::max(0, o_.maxCellBuildsPerFrame);
            first_ = false;
            const auto buildCell = [&](std::int64_t k, bool shown) {
                const int level = static_cast<int>((k >> 48) & 0xff);
                const float cs = level ? ccs : fcs;
                auto content = build_(level, cxOf(k), czOf(k), cs);
                if (content) {
                    // A cell built hidden gets its renderer entries while hidden;
                    // with a band, every cell may spend time hidden and keeps them.
                    if (band > 0.f || !shown) content->traverse([](Object3D& o) { o.resident = true; });
                    content->visible = shown;
                    addRef(*content);
                }
                cells_.emplace(k, Cell{std::move(content), true, shown});
                ++st_.builds;
                ++st_.totalBuilds;
            };
            for (const auto& [d, k] : missing) {
                if (budget-- <= 0) break;
                buildCell(k, true);
            }
            st_.pending = static_cast<int>(missing.size()) - st_.builds;
            // The band's cells after the ring's, from what the budget left.
            std::sort(missingAhead.begin(), missingAhead.end());
            for (const auto& [d, k] : missingAhead) {
                if (budget-- <= 0) break;
                buildCell(k, false);
            }
            // ── drop cached cells beyond evictRadius ───────────────────────
            const float evictAt = o_.evictRadius < 0.f ? outerKeep : o_.evictRadius;
            if (evictAt > 0.f) {
                for (auto it = cells_.begin(); it != cells_.end();) {
                    const int level = static_cast<int>((it->first >> 48) & 0xff);
                    const float cs = level ? ccs : fcs;
                    if (!it->second.active &&
                        boxDistance(camPos, static_cast<float>(cxOf(it->first)) * cs,
                                    static_cast<float>(czOf(it->first)) * cs, cs) > evictAt) {
                        it = cells_.erase(it);
                        ++st_.evictions;
                        ++st_.totalEvictions;
                    } else {
                        ++it;
                    }
                }
            }
            st_.cached = static_cast<int>(cells_.size());
            st_.active = 0;
            st_.prefetched = 0;
            for (const auto& [k, c] : cells_) {
                if (c.active) ++st_.active;
                if (c.active && !c.shown) ++st_.prefetched;
            }
        }

        [[nodiscard]] const CellStreamerStats& stats() const { return st_; }
        [[nodiscard]] const CellStreamerOptions& options() const { return o_; }

    private:
        struct Cell {
            std::shared_ptr<Object3D> content;// null = built, empty
            bool active = false;
            bool shown = true;// attached visible (false: hidden, ahead of its ring)
        };
        struct Block {
            bool fine = true;
            unsigned int gen = 0;
        };

        static int ifloor(float v) { return static_cast<int>(std::floor(v)); }

        // Distance from the camera to a cell's XZ footprint (0 inside it).
        static float boxDistance(const Vector3& p, float x0, float z0, float size) {
            const float dx = std::max({x0 - p.x, 0.f, p.x - (x0 + size)});
            const float dz = std::max({z0 - p.z, 0.f, p.z - (z0 + size)});
            return std::sqrt(dx * dx + dz * dz);
        }

        static std::int64_t key(int level, int cx, int cz) {
            return (static_cast<std::int64_t>(level) << 48) |
                   ((static_cast<std::int64_t>(cx) & 0xffffff) << 24) |
                   (static_cast<std::int64_t>(cz) & 0xffffff);
        }
        static int sext24(std::int64_t v) {
            const auto u = static_cast<std::int32_t>(v & 0xffffff);
            return (u & 0x800000) ? u - 0x1000000 : u;
        }
        static int cxOf(std::int64_t k) { return sext24(k >> 24); }
        static int czOf(std::int64_t k) { return sext24(k); }

        CellStreamerOptions o_;
        Builder build_;
        std::map<std::int64_t, Cell> cells_;
        std::map<std::int64_t, Block> blocks_;
        CellStreamerStats st_;
        unsigned int gen_ = 0;
        bool first_ = true;
    };

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_CELLSTREAMER_HPP
