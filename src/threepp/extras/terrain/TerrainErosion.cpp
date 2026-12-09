// River erosion for TerrainGenerator::erode.
//
// Stream-power incision, dh/dt = U − K·√A·S, solved implicitly in flow order
// (Braun & Willett 2013), as Cordonnier et al. 2016 use it to grow mountains from
// uplift. Then the rock is held to the slope it can stand at, in beds of varying
// hardness: hard ones as cliffs, soft ones as scree. A coarse grid sets the
// valleys and finer ones add the gullies.

#include "threepp/extras/terrain/TerrainGenerator.hpp"

#include "TerrainFieldOps.hpp"

#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace threepp::terrain {

    namespace {

        constexpr float kPi = 3.14159265358979f;
        constexpr int kDx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
        constexpr int kDz[8] = {0, 0, -1, 1, -1, -1, 1, 1};
        constexpr float kLen[8] = {1.f, 1.f, 1.f, 1.f, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};

        // K·dt at riverStrength 1. Growing against uplift the rivers can run to equilibrium;
        // carving a surface nothing rebuilds, each step has to be small or all of it goes.
        constexpr float kStreamPower = 1.9f;
        constexpr float kStreamCarve = 0.03f;
        constexpr float kUplift = 0.35f;    // per iteration, field units, before calibration

        struct Level {
            int tile = 0;// cells across the visible tile
            int pad = 0; // cells of margin round it, where the rivers leave
            int n = 0;   // lattice nodes across, margin included
            float cell = 1.f;// metres
            std::vector<float> h;    // field units (× amplitude = metres)
            std::vector<float> input;// the field the landscape grows from
            std::vector<float> bedShift, soft, fine;// the rock
        };

        // Where the water goes: a processing order that climbs from the border (through
        // pits too), each cell's receiver, and the area draining through it.
        struct Flow {
            std::vector<int> order, rank, receiver, parent, next, head, fifo;
            std::vector<float> filled, area;
            std::vector<std::uint8_t> seen;

            void route(const std::vector<float>& h, int n, float cell, unsigned int salt) {
                const int N = n * n;
                constexpr int buckets = 1 << 16;
                order.resize(N);
                rank.resize(N);
                receiver.resize(N);
                parent.resize(N);
                next.resize(N);
                filled.resize(N);
                area.assign(N, cell * cell);
                seen.assign(N, 0);
                head.assign(buckets, -1);
                fifo.clear();

                const auto [lo, hi] = std::minmax_element(h.begin(), h.end());
                const float base = *lo;
                const float scale = static_cast<float>(buckets - 1) / std::max(*hi - *lo, 1e-9f);
                const auto bucket = [&](float v) { return std::clamp(static_cast<int>((v - base) * scale), 0, buckets - 1); };
                const auto push = [&](int i) {
                    const int b = bucket(h[i]);
                    next[i] = head[b];
                    head[b] = i;
                };

                // priority flood with a bucket queue
                for (int i = 0; i < N; ++i) {
                    const int x = i % n, z = i / n;
                    if (x != 0 && z != 0 && x != n - 1 && z != n - 1) continue;
                    seen[i] = 1;
                    parent[i] = i;
                    filled[i] = h[i];
                    push(i);
                }
                int count = 0, current = 0;
                size_t front = 0;
                while (count < N) {
                    int c;
                    if (front < fifo.size()) {
                        c = fifo[front++];
                    } else {
                        fifo.clear();
                        front = 0;
                        while (head[current] < 0) ++current;
                        c = head[current];
                        head[current] = next[c];
                    }
                    rank[c] = count;
                    order[count++] = c;
                    const int cx = c % n, cz = c / n;
                    for (int k = 0; k < 8; ++k) {
                        const int x = cx + kDx[k], z = cz + kDz[k];
                        if (x < 0 || z < 0 || x >= n || z >= n) continue;
                        const int j = z * n + x;
                        if (seen[j]) continue;
                        seen[j] = 1;
                        parent[j] = c;
                        if (h[j] <= filled[c]) {
                            filled[j] = filled[c];
                            fifo.push_back(j);
                        } else {
                            filled[j] = h[j];
                            push(j);
                        }
                    }
                }

                // steepest descent, jittered so rivers do not follow the grid's eight directions
                ThreadPool::shared().parallelFor(0, n, [&](int z) {
                    for (int x = 0; x < n; ++x) {
                        const int i = z * n + x;
                        if (x == 0 || z == 0 || x == n - 1 || z == n - 1) {
                            receiver[i] = i;
                            continue;
                        }
                        float best = 0.f;
                        int to = parent[i];
                        for (int k = 0; k < 8; ++k) {
                            const int j = (z + kDz[k]) * n + x + kDx[k];
                            if (rank[j] >= rank[i]) continue;
                            const float s = (h[i] - h[j]) / kLen[k] * (0.35f + 1.3f * noise::hash2(i, j, salt));
                            if (s > best) {
                                best = s;
                                to = j;
                            }
                        }
                        receiver[i] = to;
                    }
                });

                for (int r = N - 1; r >= 0; --r) {
                    const int i = order[r];
                    if (receiver[i] != i) area[receiver[i]] += area[i];
                }
            }
        };

        // The steepest slope (rise per metre) each point may stand at.
        struct Rock {
            float amplitude, talus, cliff, amount, floor, thickness;
            bool beds;

            [[nodiscard]] float limit(const Level& lv, int i, float h) const {
                float hard = 0.f;
                if (beds && amount > 0.f) {
                    const float w = 2.f * kPi * (h * amplitude + lv.bedShift[i]) / thickness;
                    const float bed = 0.55f * std::sin(w) + 0.30f * std::sin(2.47f * w + 1.7f) + 0.35f * std::sin(0.358f * w + 0.4f);
                    hard = math::smoothstep(-0.15f, 0.65f, bed + 0.9f * lv.soft[i]) * amount *
                           math::smoothstep(floor, floor + 0.28f, h);
                }
                const float t = talus + (cliff - talus) * hard + 0.08f * lv.soft[i] +
                                0.34f * lv.fine[i] * math::smoothstep(0.087f, 0.26f, h);
                return std::max(t, 0.15f);
            }
        };

        void iterate(Level& lv, Flow& flow, const Rock& rock, const TerrainParams& tp,
                     float uplift, int iterations, int reroute, unsigned int salt) {
            const int n = lv.n, N = n * n;
            const float carve = std::clamp(tp.carve, 0.f, 1.f);
            const float K = std::max(tp.riverStrength, 0.f) * (kStreamPower * (1.f - carve) + kStreamCarve * carve);
            const float perMetre = lv.cell / std::max(rock.amplitude, 1e-3f);// rise per cell, field units
            std::vector<float> src(N);

            for (int it = 0; it < iterations; ++it) {
                if (it % reroute == 0) flow.route(lv.h, n, lv.cell, salt + static_cast<unsigned int>(it / 4));

                // rivers: implicit stream power, downstream first
                for (int r = 0; r < N; ++r) {
                    const int i = flow.order[r], j = flow.receiver[i];
                    if (i == j) {
                        lv.h[i] = 0.f;// the border is base level
                        continue;
                    }
                    const bool diagonal = std::abs(i % n - j % n) + std::abs(i / n - j / n) == 2;
                    const float len = lv.cell * (diagonal ? 1.41421356f : 1.f);
                    const float F = K * std::sqrt(flow.area[i]) / len;
                    lv.h[i] = (lv.h[i] + uplift * std::max(lv.input[i], 0.f) + F * lv.h[j]) / (1.f + F);
                }

                // rock: no steeper than it can stand
                for (int r = 0; r < N; ++r) {
                    const int i = flow.order[r];
                    if (flow.receiver[i] == i) continue;
                    const float step = rock.limit(lv, i, lv.h[i]) * perMetre;
                    const int cx = i % n, cz = i / n;
                    for (int k = 0; k < 8; ++k) {
                        const int x = cx + kDx[k], z = cz + kDz[k];
                        if (x < 0 || z < 0 || x >= n || z >= n) continue;
                        const int j = z * n + x;
                        if (flow.rank[j] >= flow.rank[i]) continue;
                        lv.h[i] = std::min(lv.h[i], lv.h[j] + step * kLen[k]);
                    }
                }

                // soil creep: low ground is smooth, high ground keeps its edges
                src = lv.h;
                ThreadPool::shared().parallelFor(1, n - 1, [&](int z) {
                    for (int x = 1; x < n - 1; ++x) {
                        const int i = z * n + x;
                        const float low = 1.f - math::smoothstep(0.026f, 0.18f, src[i]);
                        const float k = 0.012f + 0.20f * std::max(low, std::clamp(tp.soilCreep, 0.f, 1.f));
                        lv.h[i] = src[i] + k * (src[i - 1] + src[i + 1] + src[i - n] + src[i + n] - 4.f * src[i]);
                    }
                });
            }
        }

        float maxInTile(const Level& lv) {
            float m = 0.f;
            for (int z = lv.pad; z <= lv.pad + lv.tile; ++z)
                for (int x = lv.pad; x <= lv.pad + lv.tile; ++x)
                    m = std::max(m, lv.h[static_cast<size_t>(z) * lv.n + x]);
            return m;
        }

    }// namespace

    void TerrainGenerator::erode(const TerrainParams& tp) {
        if (dim_ < 4 || tp.erosion == ErosionType::None) return;

        const bool rivers = tp.erosion != ErosionType::Thermal;
        const float amplitude = std::max(tp.amplitude, 1e-3f);
        const float tanOf = kPi / 180.f;
        const Rock rock{amplitude,
                        std::tan(std::clamp(tp.talusAngle, 5.f, 85.f) * tanOf),
                        std::tan(std::clamp(tp.cliffAngle, 5.f, 87.f) * tanOf),
                        std::clamp(tp.cliffAmount, 0.f, 1.f),
                        tp.cliffFloor,
                        std::max(tp.strataThickness, 0.005f) * amplitude,
                        tp.erosion != ErosionType::Hydraulic};

        const std::vector<float> input = field_;
        const int inDim = dim_, res = inDim - 1;
        const float peak = *std::max_element(input.begin(), input.end());
        if (peak <= 0.f) return;

        const auto makeRock = [&](Level& lv) {
            const size_t N = static_cast<size_t>(lv.n) * lv.n;
            lv.bedShift.resize(N);
            lv.soft.resize(N);
            lv.fine.resize(N);
            ThreadPool::shared().parallelFor(0, lv.n, [&](int z) {
                const float v = static_cast<float>(z - lv.pad) / static_cast<float>(lv.tile) - 0.5f;
                for (int x = 0; x < lv.n; ++x) {
                    const float u = static_cast<float>(x - lv.pad) / static_cast<float>(lv.tile) - 0.5f;
                    const size_t i = static_cast<size_t>(z) * lv.n + x;
                    lv.bedShift[i] = tp.strataTilt * amplitude *
                                     (0.183f * u + 0.113f * v + 0.113f * fbm(u * 5.f, v * 5.f, 4, 2.f, 0.5f) +
                                      0.0174f * fbm(u * 40.f, v * 40.f, 3, 2.f, 0.5f));
                    lv.soft[i] = fbm(u * 14.f + 13.1f, v * 14.f + 2.7f, 4, 2.f, 0.5f);
                    lv.fine[i] = fbm(u * 170.f + 5.3f, v * 170.f + 9.9f, 3, 2.f, 0.5f);
                }
            });
        };

        const auto makeLevel = [&](int tile) {
            Level lv;
            lv.tile = tile;
            lv.pad = tile / 8;
            lv.n = tile + 2 * lv.pad + 1;
            lv.cell = tp.worldSize / static_cast<float>(tile);
            const size_t N = static_cast<size_t>(lv.n) * lv.n;
            lv.h.assign(N, 0.f);
            lv.input.resize(N);
            const float toInput = static_cast<float>(res) / static_cast<float>(tile);
            ThreadPool::shared().parallelFor(0, lv.n, [&](int z) {
                for (int x = 0; x < lv.n; ++x) {
                    lv.input[static_cast<size_t>(z) * lv.n + x] = detail::bilinear(
                            input, inDim, static_cast<float>(x - lv.pad) * toInput, static_cast<float>(z - lv.pad) * toInput);
                }
            });
            makeRock(lv);
            return lv;
        };

        // ── rock alone: one sweep from low to high ───────────────────────────
        if (!rivers) {
            Level lv;
            lv.tile = res;
            lv.n = inDim;
            lv.cell = tp.worldSize / static_cast<float>(res);
            lv.h = field_;
            makeRock(lv);
            std::vector<int> order(lv.h.size()), rank(lv.h.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return lv.h[a] < lv.h[b]; });
            for (size_t r = 0; r < order.size(); ++r) rank[order[r]] = static_cast<int>(r);
            const float perMetre = lv.cell / amplitude;
            for (const int i : order) {
                const float step = rock.limit(lv, i, lv.h[i]) * perMetre;
                const int cx = i % inDim, cz = i / inDim;
                for (int k = 0; k < 8; ++k) {
                    const int x = cx + kDx[k], z = cz + kDz[k];
                    if (x < 0 || z < 0 || x >= inDim || z >= inDim) continue;
                    const int j = z * inDim + x;
                    if (rank[j] >= rank[i]) continue;
                    lv.h[i] = std::min(lv.h[i], lv.h[j] + step * kLen[k]);
                }
            }
            field_ = std::move(lv.h);
            return;
        }

        // ── rivers, coarse to fine ───────────────────────────────────────────
        // The coarsest grid is the same whatever the resolution asked for, so the
        // valleys are too.
        const float carve = std::clamp(tp.carve, 0.f, 1.f);
        float uplift = kUplift * (1.f - carve);
        Flow flow;
        Level lv = makeLevel(res >= 128 ? 256 : 128);
        for (int z = 0; z < lv.n; ++z)
            for (int x = 0; x < lv.n; ++x) {
                const size_t i = static_cast<size_t>(z) * lv.n + x;
                lv.h[i] = carve * lv.input[i] + 0.009f * noise::hash2(x, z, seed_ + 5u);
            }

        const int age = std::clamp(tp.erosionAge, 0, 1000);
        iterate(lv, flow, rock, tp, uplift, age, 2, seed_);
        if (carve < 1.f) {
            // keep the field's peak: scale the relief and the uplift together, then settle
            const float high = maxInTile(lv);
            if (high > 1e-6f) {
                const float s = peak / high;
                for (auto& v : lv.h) v *= s;
                uplift *= s;
                iterate(lv, flow, rock, tp, uplift, std::min(age, 24), 2, seed_ + 77u);
            }
        }

        const int refine[] = {40, 16, 12, 8};
        for (int level = 0; lv.tile < res && level < 4; ++level) {
            Level fine = makeLevel(lv.tile * 2);
            const float rough = 0.38f * fine.cell / amplitude * (1.f - std::clamp(tp.soilCreep, 0.f, 1.f));
            ThreadPool::shared().parallelFor(0, fine.n, [&](int z) {
                for (int x = 0; x < fine.n; ++x) {
                    const size_t i = static_cast<size_t>(z) * fine.n + x;
                    const float cx = 0.5f * static_cast<float>(x), cz = 0.5f * static_cast<float>(z);
                    float h = detail::bilinear(lv.h, lv.n, cx, cz);
                    h += carve * (fine.input[i] - detail::bilinear(lv.input, lv.n, cx, cz));
                    h += rough * math::smoothstep(0.05f, 0.3f, h) *
                         fbm(static_cast<float>(x - fine.pad) * 0.31f, static_cast<float>(z - fine.pad) * 0.31f + 17.f * level, 4, 2.f, 0.5f);
                    fine.h[i] = std::max(h, 0.f);
                }
            });
            lv = std::move(fine);
            // less age on a young surface, so a carved landscape keeps its shape
            const int its = std::min(refine[level], std::max(age, 4));
            iterate(lv, flow, rock, tp, uplift, its, 1, seed_ + 101u * static_cast<unsigned int>(level + 1));
        }

        // ── sediment flattens the lowest ground ──────────────────────────────
        if (tp.valleyFill > 0.f) {
            const auto smooth = detail::blurred(lv.h, lv.n, 0.0025f * static_cast<float>(lv.tile));
            const auto around = detail::blurred(lv.h, lv.n, 0.007f * static_cast<float>(lv.tile));
            for (size_t i = 0; i < lv.h.size(); ++i) {
                const float w = std::clamp(tp.valleyFill, 0.f, 1.f) * std::clamp((0.113f - around[i]) / 0.087f, 0.f, 1.f);
                lv.h[i] += (smooth[i] - lv.h[i]) * w;
            }
        }

        // ── the visible tile, on the caller's lattice ────────────────────────
        const float toLevel = static_cast<float>(lv.tile) / static_cast<float>(res);
        ThreadPool::shared().parallelFor(0, inDim, [&](int z) {
            for (int x = 0; x < inDim; ++x) {
                field_[static_cast<size_t>(z) * inDim + x] = detail::bilinear(
                        lv.h, lv.n, static_cast<float>(lv.pad) + static_cast<float>(x) * toLevel,
                        static_cast<float>(lv.pad) + static_cast<float>(z) * toLevel);
            }
        });
        if (carve < 1.f) {
            const float high = *std::max_element(field_.begin(), field_.end());
            if (high > 1e-6f) {
                const float s = std::clamp(peak / high, 0.5f, 1.35f);
                for (auto& v : field_) v *= s;
            }
        }
    }

}// namespace threepp::terrain
