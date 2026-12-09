// Surface maps for TerrainGenerator: tilted rock beds, scree under the cliffs, turf
// and forest floor below, gravel along the big rivers, snow held high and in hollows,
// and a normal map of the broken ground finer than the mesh.
//
// Altitudes are fractions of the amplitude and horizontal features fractions of the
// world size, so the same rules dress a 100 m patch and a 24 km range. The metre
// figures in the comments are those of the default 2300 m on 24 km.

#include "threepp/extras/terrain/TerrainGenerator.hpp"

#include "TerrainFieldOps.hpp"

#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace threepp::terrain {

    namespace {

        constexpr float kPi = 3.14159265358979f;
        constexpr float kToDegrees = 180.f / kPi;

        using Colour = std::array<float, 3>;// linear

        float toLinear(float c) {
            return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        float toSrgb(float c) {
            c = std::clamp(c, 0.f, 1.f);
            return c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f;
        }
        Colour linear(const std::array<float, 3>& s) { return {toLinear(s[0]), toLinear(s[1]), toLinear(s[2])}; }
        void blend(Colour& base, const Colour& over, float w) {
            for (int k = 0; k < 3; ++k) base[k] += (over[k] - base[k]) * w;
        }
        float sstep(float a, float b, float x) { return math::smoothstep(a, b, x); }

        // Smooth noise in about [-1, 1] with `cells` features across the tile.
        float tileNoise(float u, float v, int cells, std::uint32_t salt) {
            const float x = u * static_cast<float>(cells), z = v * static_cast<float>(cells);
            const int ix = static_cast<int>(std::floor(x)), iz = static_cast<int>(std::floor(z));
            const float tx = x - static_cast<float>(ix), tz = z - static_cast<float>(iz);
            const auto cubic = [](float a, float b, float c, float d, float t) {
                return b + 0.5f * t * (c - a + t * (2.f * a - 5.f * b + 4.f * c - d + t * (3.f * (b - c) + d - a)));
            };
            float row[4];
            for (int j = 0; j < 4; ++j) {
                float p[4];
                for (int i = 0; i < 4; ++i) p[i] = noise::hash2(ix + i - 1, iz + j - 1, salt) * 2.f - 1.f;
                row[j] = cubic(p[0], p[1], p[2], p[3], tx);
            }
            return cubic(row[0], row[1], row[2], row[3], tz);
        }

        // Catmull-Rom value and gradient (per cell) of an n×n lattice.
        float cubicAt(const std::vector<float>& f, int n, float x, float z, float& dx, float& dz) {
            x = std::clamp(x, 0.f, static_cast<float>(n - 1));
            z = std::clamp(z, 0.f, static_cast<float>(n - 1));
            const int ix = std::min(static_cast<int>(x), n - 2), iz = std::min(static_cast<int>(z), n - 2);
            const float tx = x - static_cast<float>(ix), tz = z - static_cast<float>(iz);
            const auto weights = [](float t, float w[4], float d[4]) {
                const float t2 = t * t, t3 = t2 * t;
                w[0] = 0.5f * (-t3 + 2.f * t2 - t);
                w[1] = 0.5f * (3.f * t3 - 5.f * t2 + 2.f);
                w[2] = 0.5f * (-3.f * t3 + 4.f * t2 + t);
                w[3] = 0.5f * (t3 - t2);
                d[0] = 0.5f * (-3.f * t2 + 4.f * t - 1.f);
                d[1] = 0.5f * (9.f * t2 - 10.f * t);
                d[2] = 0.5f * (-9.f * t2 + 8.f * t + 1.f);
                d[3] = 0.5f * (3.f * t2 - 2.f * t);
            };
            float wx[4], ux[4], wz[4], uz[4];
            weights(tx, wx, ux);
            weights(tz, wz, uz);
            float value = 0.f;
            dx = dz = 0.f;
            for (int j = 0; j < 4; ++j) {
                const float* row = f.data() + static_cast<size_t>(std::clamp(iz + j - 1, 0, n - 1)) * n;
                float a = 0.f, b = 0.f;
                for (int i = 0; i < 4; ++i) {
                    const float p = row[std::clamp(ix + i - 1, 0, n - 1)];
                    a += wx[i] * p;
                    b += ux[i] * p;
                }
                value += wz[j] * a;
                dx += wz[j] * b;
                dz += uz[j] * a;
            }
            return value;
        }

        // What the rules read, once per field cell.
        struct Ground {
            int n = 0;
            float cell = 1.f;// metres
            float amplitude = 1.f;
            float tall = 1.f;// amplitude / 2300 m: the scale of altitude figures
            float wide = 1.f;// world size / 24 km: the scale of horizontal figures
            std::vector<float> fine, broad;// curvature: height over its surroundings (field units), + = crest
            std::vector<float> logFlow;    // log10 of the share of the tile draining through
            std::vector<float> steep;      // steepest slope close by, degrees
        };

        Ground survey(const std::vector<float>& field, int n, const TerrainParams& tp) {
            Ground g;
            g.n = n;
            g.cell = tp.worldSize / static_cast<float>(n - 1);
            g.amplitude = std::max(tp.amplitude, 1e-3f);
            g.tall = g.amplitude / 2300.f;
            g.wide = tp.worldSize / 24000.f;
            const size_t N = field.size();

            g.fine = detail::blurred(field, n, 0.0012f * static_cast<float>(n - 1));
            g.broad = detail::blurred(field, n, 0.0054f * static_cast<float>(n - 1));
            for (size_t i = 0; i < N; ++i) {
                g.fine[i] = field[i] - g.fine[i];
                g.broad[i] = field[i] - g.broad[i];
            }

            // drainage: highest first, all of a cell's water to its steepest neighbour
            std::vector<int> order(N);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return field[a] > field[b]; });
            std::vector<float> flow(N, 1.f / static_cast<float>(N));
            for (const int i : order) {
                const int cx = i % n, cz = i / n;
                float best = 0.f;
                int to = -1;
                for (int z = std::max(cz - 1, 0); z <= std::min(cz + 1, n - 1); ++z)
                    for (int x = std::max(cx - 1, 0); x <= std::min(cx + 1, n - 1); ++x) {
                        const int j = z * n + x;
                        const float s = (field[i] - field[j]) * ((x != cx && z != cz) ? 0.7071f : 1.f);
                        if (s > best) {
                            best = s;
                            to = j;
                        }
                    }
                if (to >= 0) flow[to] += flow[i];
            }
            g.logFlow.resize(N);
            for (size_t i = 0; i < N; ++i) g.logFlow[i] = std::log10(flow[i]);

            // steepest slope within about 40 m
            std::vector<float> slope(N);
            ThreadPool::shared().parallelFor(0, n, [&](int z) {
                for (int x = 0; x < n; ++x) {
                    const int xm = std::max(x - 1, 0), xp = std::min(x + 1, n - 1);
                    const int zm = std::max(z - 1, 0), zp = std::min(z + 1, n - 1);
                    const float gx = (field[static_cast<size_t>(z) * n + xp] - field[static_cast<size_t>(z) * n + xm]) *
                                     g.amplitude / (static_cast<float>(xp - xm) * g.cell);
                    const float gz = (field[static_cast<size_t>(zp) * n + x] - field[static_cast<size_t>(zm) * n + x]) *
                                     g.amplitude / (static_cast<float>(zp - zm) * g.cell);
                    slope[static_cast<size_t>(z) * n + x] = std::atan(std::hypot(gx, gz)) * kToDegrees;
                }
            });
            const int reach = std::clamp(static_cast<int>(std::lround(40.f * g.wide / g.cell)), 1, 8);
            std::vector<float> along(N);
            ThreadPool::shared().parallelFor(0, n, [&](int z) {
                for (int x = 0; x < n; ++x) {
                    float m = 0.f;
                    for (int k = std::max(x - reach, 0); k <= std::min(x + reach, n - 1); ++k)
                        m = std::max(m, slope[static_cast<size_t>(z) * n + k]);
                    along[static_cast<size_t>(z) * n + x] = m;
                }
            });
            g.steep.resize(N);
            ThreadPool::shared().parallelFor(0, n, [&](int z) {
                for (int x = 0; x < n; ++x) {
                    float m = 0.f;
                    for (int k = std::max(z - reach, 0); k <= std::min(z + reach, n - 1); ++k)
                        m = std::max(m, along[static_cast<size_t>(k) * n + x]);
                    g.steep[static_cast<size_t>(z) * n + x] = m;
                }
            });
            return g;
        }

        // One place on the ground, as the rules see it.
        struct Spot {
            float h = 0.f;    // metres
            float slope = 0.f;// degrees
            float steep = 0.f;// steepest close by, degrees
            float fine = 0.f, broad = 0.f;// curvature, metres
            float logFlow = -9.f;
            float n380 = 0.f, n95 = 0.f, n24 = 0.f;
        };

        Spot spotAt(const Ground& g, float x, float z, float height, float slope) {
            Spot s;
            s.h = height * g.amplitude;
            s.slope = slope;
            s.steep = detail::bilinear(g.steep, g.n, x, z);
            s.fine = detail::bilinear(g.fine, g.n, x, z) * g.amplitude;
            s.broad = detail::bilinear(g.broad, g.n, x, z) * g.amplitude;
            s.logFlow = detail::bilinear(g.logFlow, g.n, x, z);
            return s;
        }

        // Trees: below the line, where soil holds, not on exposed crests (a crest is
        // flat to its own gradient but stands in the wind) and not in avalanche chutes.
        float forestAt(const Ground& g, const TerrainParams& tp, const Spot& s) {
            if (tp.forestLine <= 0.f) return 0.f;
            const float t = g.tall;
            const float line = tp.forestLine * g.amplitude;
            const float top = line + (90.f * s.n380 + 45.f * s.n95 + 20.f * s.n24) * t;
            const float below = sstep(top + 35.f * t, top - 35.f * t, s.h);
            const float soil = 1.f - sstep(37.f, 46.f, std::max(s.slope, s.steep - 3.f) + 5.f * s.n95);
            const float crest = std::max(sstep(2.f * t, 8.f * t, s.broad), sstep(1.2f * t, 4.f * t, s.fine));
            const float exposed = crest * sstep(0.28f * line, 0.62f * line, s.h);
            const float chute = sstep(-4.46f, -3.76f, s.logFlow) * sstep(18.f, 28.f, s.slope);
            const float gap = 0.9f - 2.f * tp.forestCover;
            const float patches = sstep(gap, gap + 0.4f, s.n95 + 0.5f * s.n24 + 0.3f * s.n380);
            // stands or bare ground: thin densities would scatter single trees about
            return sstep(0.25f, 0.75f, below * soil * (1.f - exposed) * (1.f - chute) * patches);
        }

    }// namespace

    std::vector<float> TerrainGenerator::forestDensity(const TerrainParams& tp) const {
        const int n = dim_;
        std::vector<float> out(field_.size(), 0.f);
        if (n < 4 || static_cast<size_t>(n) * n != field_.size() || tp.forestLine <= 0.f) return out;
        const Ground g = survey(field_, n, tp);
        ThreadPool::shared().parallelFor(0, n, [&](int z) {
            const float v = static_cast<float>(z) / static_cast<float>(n - 1);
            for (int x = 0; x < n; ++x) {
                const float u = static_cast<float>(x) / static_cast<float>(n - 1);
                float dx, dz;
                const float h = cubicAt(field_, n, static_cast<float>(x), static_cast<float>(z), dx, dz);
                const float slope = std::atan(std::hypot(dx, dz) * g.amplitude / g.cell) * kToDegrees;
                Spot s = spotAt(g, static_cast<float>(x), static_cast<float>(z), h, slope);
                s.n380 = tileNoise(u, v, 64, seed_ + 2u);
                s.n95 = tileNoise(u, v, std::min(256, n), seed_ + 3u);
                s.n24 = tileNoise(u, v, std::min(1024, n), seed_ + 4u);
                out[static_cast<size_t>(z) * n + x] = forestAt(g, tp, s);
            }
        });
        return out;
    }

    TerrainSurfaceMaps TerrainGenerator::bakeSurfaceMaps(const TerrainParams& tp, int size, bool withNormal,
                                                         float waterLevel) const {
        TerrainSurfaceMaps out;
        const int n = dim_;
        out.size = size > 0 ? size : std::max(n, 1);
        const size_t texels = static_cast<size_t>(out.size) * out.size;
        out.albedo.assign(texels * 4, 255u);
        if (n < 4 || static_cast<size_t>(n) * n != field_.size()) return out;

        const Ground g = survey(field_, n, tp);
        const float t = g.tall;
        const float amp = g.amplitude;
        const float texel = tp.worldSize / static_cast<float>(out.size);
        const bool water = !std::isnan(waterLevel);
        // river beds belong to ground the rivers have worked
        const bool rivers = tp.erosion == ErosionType::Hydraulic || tp.erosion == ErosionType::Both;
        const float irregular = std::clamp(tp.strataTilt, 0.15f, 1.f);
        const float bedCycle = std::max(tp.strataThickness, 0.005f) * amp;

        const Colour rock = linear(tp.rockColor), band = linear(tp.rockBandColor), stain = linear(tp.stainColor),
                     screeC = linear(tp.screeColor), grass = linear(tp.grassColor), dry = linear(tp.dryColor),
                     forestC = linear(tp.forestColor), gravelC = linear(tp.gravelColor), snowC = linear(tp.snowColor);

        // kept for the normal map: the broken ground's height and the slope under it
        std::vector<float> relief, gradX, gradZ;
        if (withNormal) {
            relief.resize(texels);
            gradX.resize(texels);
            gradZ.resize(texels);
        }

        ThreadPool::shared().parallelFor(0, out.size, [&](int row) {
            // texture rows run against world z (PlaneGeometry's v axis)
            const float fz = 1.f - (static_cast<float>(row) + 0.5f) / static_cast<float>(out.size);
            for (int column = 0; column < out.size; ++column) {
                const float fx = (static_cast<float>(column) + 0.5f) / static_cast<float>(out.size);
                const float x = fx * static_cast<float>(n - 1), z = fz * static_cast<float>(n - 1);
                const float u = fx - 0.5f, v = fz - 0.5f;

                float dx, dz;
                const float h = cubicAt(field_, n, x, z, dx, dz);
                const float gx = dx * amp / g.cell, gz = dz * amp / g.cell;
                const float rise = std::hypot(gx, gz);
                Spot s = spotAt(g, x, z, h, std::atan(rise) * kToDegrees);

                const auto at = [&](int cells, std::uint32_t salt) {
                    return tileNoise(fx, fz, std::min(cells, out.size), seed_ + salt);
                };
                const float n1500 = at(16, 1u), n380 = at(64, 2u), n95 = at(256, 3u), n24 = at(1024, 4u);
                const float n12 = at(2048, 5u), n6 = at(4096, 6u);
                s.n380 = n380;
                s.n95 = n95;
                s.n24 = n24;

                // rock: tilted beds, weathered patches, grain
                const float w = 2.f * kPi *
                                (s.h + tp.strataTilt * amp * (0.183f * u + 0.113f * v) + (120.f * n380 + 18.f * n95) * t * irregular) /
                                bedCycle;
                const float bed = 0.30f * std::sin(w + 3.f * n380 * irregular) + 0.2f * std::sin(2.47f * w + 1.7f + 4.f * n95 * irregular) +
                                  0.3f * std::sin(0.358f * w + 0.4f) + 0.35f * n95 * irregular;
                Colour c = rock;
                blend(c, band, 0.8f * sstep(-0.35f, 0.6f, bed));
                blend(c, stain, 0.7f * sstep(0.15f, 0.7f, n1500 + 0.4f * n380));
                const float grain = 1.f + 0.22f * n24 + 0.18f * n6 + 0.12f * n95;
                for (auto& k : c) k *= grain;

                // scree fans at the angle of repose, in the hollows under the cliffs
                const float scree = sstep(24.f, 31.f, s.slope) * (1.f - sstep(tp.screeSlope - 3.f, tp.screeSlope + 3.f, s.slope)) *
                                    sstep(2.f * t, -6.f * t, s.broad + 5.f * t * n95);
                blend(c, screeC, 0.85f * scree);

                // turf (sand, ash) on gentle ground below its line
                const float turfTop = tp.turfLine * amp + (220.f * n380 + 90.f * n95) * t;
                const float turf = sstep(turfTop + 180.f * t, turfTop - 180.f * t, s.h) *
                                   (1.f - sstep(tp.turfSlope - 5.f, tp.turfSlope + 5.f, s.slope + 4.f * n24));
                Colour soil = grass;
                blend(soil, dry, sstep(-0.4f, 0.6f, n380 + 0.6f * n95));
                for (auto& k : soil) k *= 1.f + 0.25f * n24 + 0.2f * n6;
                blend(c, soil, turf);

                float forest = forestAt(g, tp, s);
                const float flat = 1.f - sstep(8.f, 16.f, s.slope);
                float gravel = rivers ? sstep(-2.16f, -1.76f, s.logFlow) * flat : 0.f;
                if (water) {
                    // a beach: a few metres of ground, measured across, from the waterline
                    const float across = (s.h - waterLevel) / std::max(rise, 0.03f);
                    gravel = std::max(gravel, 1.f - sstep(8.f * g.wide, 22.f * g.wide, across + 4.f * g.wide * n24));
                }
                forest *= 1.f - gravel;
                Colour wood = forestC;
                for (auto& k : wood) k *= 1.f + 0.55f * n6 + 0.35f * n12;
                const float warm = 0.012f * sstep(0.2f, 0.8f, n380);
                wood[0] += warm;
                wood[1] += warm;
                blend(c, wood, forest);
                blend(c, gravelC, gravel);

                // snow: high, held in gullies and on shaded sides, shed by steep rock.
                // The speckle is meant: no smoothing of the score.
                float snow = 0.f;
                if (tp.snowLine < 1.5f) {
                    constexpr float sunX = 0.985f, sunZ = -0.17f;
                    const float facing = -(gx * sunX + gz * sunZ) / std::sqrt(1.f + rise * rise);
                    const float line = tp.snowLine * amp + tp.snowNoiseAmp * amp * n380;
                    float score = (s.h - line) / (260.f * t) +
                                  1.1f * sstep(1.f * t, -14.f * t, s.broad) + 0.5f * sstep(0.5f * t, -4.f * t, s.fine) -
                                  0.55f * sstep(0.f, 14.f * t, s.broad) - 0.35f * sstep(0.f, 4.f * t, s.fine) -
                                  2.2f * sstep(tp.snowSlope - 7.5f, tp.snowSlope + 7.5f, s.slope) - 0.35f * facing +
                                  0.18f * n95 + 0.10f * n24 + 0.06f * n6;
                    score -= 1.4f * sstep(line - 250.f * t, line - 600.f * t, s.h);
                    snow = sstep(0.12f, 0.50f, score);
                    blend(c, snowC, snow);
                }
                if (water && s.h < waterLevel) c = {0.05f, 0.06f, 0.05f};

                const float ao = 1.f - std::clamp(tp.aoStrength * sstep(0.f, 30.f * t, -s.broad), 0.f, tp.aoMax);
                const size_t i = static_cast<size_t>(row) * out.size + column;
                for (int k = 0; k < 3; ++k) out.albedo[i * 4 + k] = noise::toByte(toSrgb(c[k] * ao));

                if (withNormal) {
                    const float broken = (1.f - snow) * (1.f - forest) * (0.25f + 0.75f * sstep(25.f, 45.f, s.slope));
                    const float ridges = (1.f - std::abs(at(256, 7u))) * 9.f + (1.f - std::abs(at(512, 8u))) * 4.f +
                                         (1.f - std::abs(at(1024, 9u))) * 2.f;
                    relief[i] = g.wide * (ridges * broken + (1.2f * n24 + 0.6f * n12) * snow * 0.4f +
                                          forest * (5.f * std::abs(n12) + 3.f * n6));
                    gradX[i] = gx;
                    gradZ[i] = gz;
                }
            }
        });

        if (withNormal) {
            out.normal.assign(texels * 4, 255u);
            const int m = out.size;
            ThreadPool::shared().parallelFor(0, m, [&](int row) {
                for (int column = 0; column < m; ++column) {
                    const size_t i = static_cast<size_t>(row) * m + column;
                    const int l = std::max(column - 1, 0), r = std::min(column + 1, m - 1);
                    const int a = std::max(row - 1, 0), b = std::min(row + 1, m - 1);
                    const float ddx = (relief[static_cast<size_t>(row) * m + r] - relief[static_cast<size_t>(row) * m + l]) /
                                      (static_cast<float>(r - l) * texel);
                    const float ddz = -(relief[static_cast<size_t>(b) * m + column] - relief[static_cast<size_t>(a) * m + column]) /
                                      (static_cast<float>(b - a) * texel);
                    const float gx = gradX[i], gz = gradZ[i];

                    // the surface's frame as the renderer builds it from the uvs: T along +x, B = N × T
                    const Vector3 N = Vector3(-gx, 1.f, -gz).normalize();
                    const Vector3 T = Vector3(1.f, gx, 0.f).normalize();
                    const Vector3 B = Vector3().crossVectors(N, T).normalize();
                    const Vector3 detailed = Vector3(-(gx + ddx), 1.f, -(gz + ddz)).normalize();
                    const float tn[3] = {detailed.dot(T), detailed.dot(B), detailed.dot(N)};
                    for (int k = 0; k < 3; ++k) out.normal[i * 4 + k] = noise::toByte(0.5f + 0.5f * tn[k]);
                }
            });
        }
        return out;
    }

}// namespace threepp::terrain
