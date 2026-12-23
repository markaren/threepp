// A River on the CPU: the plain solver for the renderers that have no Vulkan to share. It runs river_kernel.h, the
// equations river.comp runs, tile by tile over the thread pool.

#ifndef THREEPP_RIVERCPU_HPP
#define THREEPP_RIVERCPU_HPP

#include "RiverModel.hpp"

#include "threepp/renderers/vulkan/shaders/river_shared.h"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace threepp::river {

    struct Cpu {

        // ---- the little of GLSL that the kernel uses
        struct vec2 {
            float x, y;
            vec2(float x, float y): x(x), y(y) {}
        };
        struct vec4 {
            float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
            vec4() = default;
            vec4(float x, float y, float z, float w): x(x), y(y), z(z), w(w) {}
        };
        static float max(float a, float b) { return a > b ? a : b; }
        static float min(float a, float b) { return a < b ? a : b; }
        static float clamp(float v, float lo, float hi) { return min(max(v, lo), hi); }
        static float abs(float v) { return std::fabs(v); }
        static int   abs(int v) { return v < 0 ? -v : v; }
        static float sqrt(float v) { return std::sqrt(v); }
        static float exp(float v) { return std::exp(v); }
        static float pow(float a, float b) { return std::pow(a, b); }

        // ---- the state
        const River::Impl& site;
        std::vector<float> h, h2, foam, foam2, u, w, u2, w2, qx, qz, level;
        std::vector<vec4>  sheet, sheet2;
        float              dt = 0.f, g = 9.81f, life = 4.f, amount = 1.f;
        int                rvNx;
        float              rvDx;

        explicit Cpu(const River::Impl& site): site(site), rvNx(site.nx), rvDx(site.dx) { start(); }

        void start() {
            const auto cells = site.bed.size();
            for (auto* v : {&h2, &foam, &foam2, &u, &w, &u2, &w2, &qx, &qz}) v->assign(cells, 0.f);
            h = site.start;
            level.assign(cells, -1e9f);
            sheet.assign(cells, vec4(-1e9f, 0.f, 0.f, 0.f));
            sheet2 = sheet;
        }

        // ---- the kernel
        [[nodiscard]] float rvBed(int c) const { return site.bed[c]; }
        [[nodiscard]] float rvRough(int c) const { return site.rough[c]; }
        [[nodiscard]] int   rvFlags(int c) const { return site.flags[c]; }
        [[nodiscard]] float rvSinkLevel(int c) const { return site.sinkLevel[c]; }
        [[nodiscard]] float rvInflow(int c) const {
            const int k = site.flags[c] >> RV_INFLOW_SHIFT & RV_INFLOW_MASK;
            return k == 0 ? 0.f : site.inflows[k - 1] * site.inflowShares[k - 1];
        }
        [[nodiscard]] float rvOpening(int c) const { return site.gates[site.flags[c] >> RV_GATE_SHIFT & RV_GATE_MASK]; }
        [[nodiscard]] float rvH(int c) const { return h[c]; }
        [[nodiscard]] float rvFoam(int c) const { return foam[c]; }
        [[nodiscard]] float rvU(int c) const { return u[c]; }
        [[nodiscard]] float rvW(int c) const { return w[c]; }
        [[nodiscard]] float rvU2(int c) const { return u2[c]; }
        [[nodiscard]] float rvW2(int c) const { return w2[c]; }
        [[nodiscard]] float rvQx(int c) const { return qx[c]; }
        [[nodiscard]] float rvQz(int c) const { return qz[c]; }
        [[nodiscard]] vec4  rvSheet(int c) const { return sheet[c]; }

#define rvDt this->dt
#define rvG this->g
#define rvFoamLife this->life
#define rvFoamRate this->amount
#include "threepp/renderers/vulkan/shaders/river_kernel.h"
#undef rvDt
#undef rvG
#undef rvFoamLife
#undef rvFoamRate

        // ---- the passes, as river.comp has them
        template<class Fn>
        void cells(Fn&& fn) {
            ThreadPool::shared().parallelFor(0, static_cast<int>(site.tiles.size()), [&](int t) {
                const int x = static_cast<int>(site.tiles[t] & 0xffffu) * kTile, z = static_cast<int>(site.tiles[t] >> 16) * kTile;
                for (int j = z; j < z + kTile; ++j) {
                    for (int i = x; i < x + kTile; ++i) fn(j * rvNx + i);
                }
            });
        }

        void run(const Work& work) {
            dt = work.dt;
            for (int k = 0; k < work.substeps; ++k) {
                cells([&](int c) {
                    u2[c] = rvCarryU(c);
                    w2[c] = rvCarryW(c);
                });
                cells([&](int c) {
                    const vec2 a = rvPushU(c), b = rvPushW(c);
                    u[c]  = a.x;
                    w[c]  = b.x;
                    qx[c] = a.x * a.y;
                    qz[c] = b.x * b.y;
                });
                cells([&](int c) {
                    const vec2 now = rvMove(c);
                    h2[c]    = now.x;
                    foam2[c] = now.y;
                });
                std::swap(h, h2);
                std::swap(foam, foam2);
            }
            cells([&](int c) { sheet2[c] = rvFall(c); });
            std::swap(sheet, sheet2);
        }

        // Every vertex as river.comp writes it.
        void surface(std::vector<float>& position, std::vector<float>& normal, std::vector<float>& water, std::vector<float>& velocity) {
            const auto each = [&](auto&& fn) {
                constexpr int run   = 1024;
                const int     count = static_cast<int>(site.vertices.size());
                ThreadPool::shared().parallelFor(0, (count + run - 1) / run, [&](int r) {
                    for (int v = r * run; v < std::min(count, (r + 1) * run); ++v) fn(static_cast<std::size_t>(v), static_cast<int>(site.vertices[v]));
                });
            };
            each([&](std::size_t, int c) { level[c] = rvDrawn(c); });
            each([&](std::size_t v, int c) {
                const Vertex p = vertex(c);
                std::memcpy(&position[3 * v], &p.x, 12);
                std::memcpy(&normal[3 * v], &p.nx, 12);
                std::memcpy(&water[2 * v], &p.foam, 8);
                std::memcpy(&velocity[2 * v], &p.u, 8);
            });
        }

        [[nodiscard]] TileFacts facts(std::size_t t) {
            TileFacts f;
            const int x = static_cast<int>(site.tiles[t] & 0xffffu) * kTile, z = static_cast<int>(site.tiles[t] >> 16) * kTile;
            for (int j = z; j < z + kTile; ++j) {
                for (int i = x; i < x + kTile; ++i) {
                    const int c = j * rvNx + i;
                    if (h[c] > RV_DRY) f.fastest = max(f.fastest, rvFastest(c));
                    f.volume += h[c] * rvDx * rvDx;
                    if ((rvFlags(c) & (RV_UGATE | RV_WGATE)) == 0) continue;
                    f.gate = static_cast<std::uint32_t>(rvFlags(c) >> RV_GATE_SHIFT & RV_GATE_MASK);
                    f.gateFlow += rvDx * ((rvFlags(c) & RV_UGATE) != 0 ? qx[c] : qz[c]);
                }
            }
            return f;
        }

    private:
        struct Vertex {
            float x, y, z, nx, ny, nz, foam, depth, u, w;
        };

        [[nodiscard]] Vertex vertex(int c) {
            const int   i = c % rvNx, j = c / rvNx;
            const float y = level[c], west = level[c - 1], east = level[c + 1], north = level[c - rvNx], south = level[c + rvNx];
            Vertex      p{site.x0 + (static_cast<float>(i) + 0.5f + rvToGate(c, c + 1, y, east) - rvToGate(c, c - 1, y, west)) * rvDx, y > RV_NONE ? y : site.hide[c],
                     site.z0 + (static_cast<float>(j) + 0.5f + rvToGate(c, c + rvNx, y, south) - rvToGate(c, c - rvNx, y, north)) * rvDx, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (y <= RV_NONE) return p;
            const float sx = rvTilt(c, 1, west, y, east), sz = rvTilt(c, rvNx, north, y, south);
            const float inv = 1.f / std::sqrt(sx * sx + sz * sz + 1.f);
            const vec4  look = rvLook(c);
            p.nx    = -sx * inv;
            p.ny    = inv;
            p.nz    = -sz * inv;
            p.foam  = look.x;
            p.depth = look.y;
            p.u     = look.z;
            p.w     = look.w;
            return p;
        }
    };

}// namespace threepp::river

#endif//THREEPP_RIVERCPU_HPP
