// Where water runs on a lattice of heights, for TerrainGenerator's erosion and for Land. Private.

#ifndef THREEPP_TERRAIN_FLOW_HPP
#define THREEPP_TERRAIN_FLOW_HPP

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace threepp::terrain::detail {

    inline constexpr int kDx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
    inline constexpr int kDz[8] = {0, 0, -1, 1, -1, -1, 1, 1};
    inline constexpr float kLen[8] = {1.f, 1.f, 1.f, 1.f, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};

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

}// namespace threepp::terrain::detail

#endif// THREEPP_TERRAIN_FLOW_HPP
