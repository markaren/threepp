// The setting: a low island on the coast, with a narrow road all the way round it. The road is a closed curve that climbs
// a hill on the north side and runs down again; the land is laid to it: heath and rock inside the loop, a verge, then
// rock or a beach down into the sea. Everything follows from three questions asked of a point: how far from the road,
// how high, and what is it made of. The sea, the grass and the stones ask the same three.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_ISLAND_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_ISLAND_HPP

#include "Parts.hpp"

#include "threepp/extras/terrain/DetailTexture.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <array>

namespace pb {

    using mill::fbm2;
    using mill::Maps;
    using mill::TexSet;
    using mill::worley2;

    // ---- the road -------------------------------------------------------------------------------------------------------
    struct Road {
        static constexpr float half = 1.75f;// it is 3.5 m wide

        struct At {
            Vector3 p, forward;// forward lies in the road, uphill and all
            float curve = 0.f; // 1 / radius, positive turning left (toward -z when riding along +x)
        };

        std::vector<Vector3> p;// evenly spaced, closed
        float length = 0.f, step = 0.f;

        Road() {
            // x, y, z (m); ridden in this order: the south shore eastward, up the hill, along the north side and down
            const std::vector<Vector3> c{{-92, 3.3f, 27}, {-62, 2.9f, 47}, {-20, 2.8f, 55}, {24, 3.1f, 52}, {62, 4.2f, 42}, {90, 6.6f, 18}, {92, 9.4f, -14}, {66, 11.2f, -36}, {30, 10.4f, -40}, {-4, 7.4f, -47}, {-42, 4.6f, -55}, {-80, 3.4f, -44}, {-104, 3.1f, -10}};
            const int n = int(c.size()), fine = 60;
            std::vector<Vector3> q;
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < fine; ++k) {
                    // uniform cubic B-spline: smoother than one that passes through the points, and nobody will miss them
                    const float t = float(k) / fine, u = 1 - t;
                    const float b0 = u * u * u / 6, b1 = (3 * t * t * t - 6 * t * t + 4) / 6, b2 = (-3 * t * t * t + 3 * t * t + 3 * t + 1) / 6, b3 = t * t * t / 6;
                    q.push_back(c[i] * b0 + c[(i + 1) % n] * b1 + c[(i + 2) % n] * b2 + c[(i + 3) % n] * b3);
                }
            std::vector<float> s{0.f};
            for (std::size_t i = 0; i < q.size(); ++i) s.push_back(s.back() + q[i].distanceTo(q[(i + 1) % q.size()]));
            length = s.back();
            const int m = int(length / 0.25f);
            step = length / float(m);
            std::size_t j = 0;
            for (int i = 0; i < m; ++i) {
                const float want = float(i) * step;
                while (s[j + 1] < want) ++j;
                p.push_back(lerp3(q[j], q[(j + 1) % q.size()], (want - s[j]) / (s[j + 1] - s[j])));
            }
        }

        [[nodiscard]] Vector3 point(float s) const {
            const float x = s / step, f = std::floor(x);
            const int n = int(p.size()), i = ((int(f) % n) + n) % n;
            return lerp3(p[i], p[(i + 1) % n], x - f);
        }

        [[nodiscard]] At at(float s) const {
            At a;
            a.p = point(s);
            const Vector3 b = point(s - 0.6f), c = point(s + 0.6f);
            a.forward = Vector3(c - b).normalize();
            const Vector3 d0 = a.p - point(s - 2.f), d1 = point(s + 2.f) - a.p;
            a.curve = -std::remainder(std::atan2(d1.z, d1.x) - std::atan2(d0.z, d0.x), TAU) / 2.f;
            return a;
        }
    };

    // ---- the land -------------------------------------------------------------------------------------------------------
    struct Island {
        static constexpr float W = 330.f, D = 250.f;// m, the sheet (x, z), centred
        Road road;

        Island() {
            // how far from the road (negative inside the loop) and where along it, on a net 1 m wide
            nx = int(W) + 1, nz = int(D) + 1;
            away.resize(std::size_t(nx) * nz);
            along.resize(away.size());
            const int m = int(road.p.size());
            mill::forRows(nz, [&](int j) {
                for (int i = 0; i < nx; ++i) {
                    const float x = float(i) - W / 2, z = float(j) - D / 2;
                    float best = 1e9f;
                    int at = 0;
                    bool in = false;
                    for (int k = 0; k < m; k += 4) {
                        const Vector3 &a = road.p[k], &b = road.p[(k + 4) % m];
                        const float d = (a.x - x) * (a.x - x) + (a.z - z) * (a.z - z);
                        if (d < best) best = d, at = k;
                        if ((a.z > z) != (b.z > z) && x < (b.x - a.x) * (z - a.z) / (b.z - a.z) + a.x) in = !in;
                    }
                    for (int k = at - 4; k <= at + 4; ++k) {
                        const Vector3& a = road.p[((k % m) + m) % m];
                        const float d = (a.x - x) * (a.x - x) + (a.z - z) * (a.z - z);
                        if (d < best) best = d, at = ((k % m) + m) % m;
                    }
                    const std::size_t c = std::size_t(j) * nx + i;
                    away[c] = (in ? -1.f : 1.f) * std::sqrt(best);
                    // the land's level: every stretch of the road pulls it to its own, the near ones hardest, so that a hill
                    // between two roads has one shape and not a wall down its middle
                    double sum = 0, weight = 0;
                    for (int k = 0; k < m; k += 6) {
                        const Vector3& a = road.p[k];
                        const double d2 = double((a.x - x) * (a.x - x) + (a.z - z) * (a.z - z)) + 1.0, q = 1.0 / (d2 * d2);
                        sum += q * a.y, weight += q;
                    }
                    const float near = road.p[at].y;
                    along[c] = mill::lerpf(near, float(sum / weight), smooth(3.f, 11.f, std::sqrt(best)));
                }
            });
        }

        struct Ground {
            float y = 0.f;
            float sand = 0.f, rock = 0.f, away = 0.f;// shares of what it is made of (the rest is turf), and metres from the road's middle
        };

        // everything about the land at a point, but what lies within a hand's breadth
        [[nodiscard]] Ground ground(float x, float z) const {
            Ground g;
            float level;
            {
                const float u = std::clamp(x + W / 2, 0.f, float(nx) - 1.001f), v = std::clamp(z + D / 2, 0.f, float(nz) - 1.001f);
                const int i = int(u), j = int(v);
                const float a = u - float(i), b = v - float(j);
                const std::size_t c = std::size_t(j) * nx + i;
                const auto mix4 = [&](const std::vector<float>& t) { return (t[c] * (1 - a) + t[c + 1] * a) * (1 - b) + (t[c + nx] * (1 - a) + t[c + nx + 1] * a) * b; };
                g.away = mix4(away), level = mix4(along);
            }
            const float d = g.away;
            const float n30 = fbm2(x / 34.f, z / 34.f, 4, 3), n9 = fbm2(x / 9.f, z / 9.f, 4, 4), n3 = fbm2(x / 2.6f, z / 2.6f, 4, 5);
            // the south is a beach, the rest is rock
            const float beach = smooth(28.f, 44.f, z + 9.f * n30) * smooth(-88.f, -66.f, x) * smooth(66.f, 40.f, x);
            const float width = mill::lerpf(13.f + 9.f * n30 + 0.03f * std::max(0.f, -z), 22.f + 4.f * n30, beach);
            // the road's shelf, a shallow ditch, then the land's own way
            const float off = std::max(std::abs(d) - Road::half - 0.55f, 0.f);
            const float own = smooth(0.f, 8.f, off);
            if (d > 0.f) {
                const float t = d / std::max(width, 5.f);
                const float shore = d - width;
                const float rocky = t < 1.f ? level * (1.f - std::pow(t, 2.1f)) : -0.42f * std::pow(shore, 0.93f);
                // dunes behind the beach, its face, a bar, the floor
                const float dune = 0.9f * std::exp(-std::pow((d - 7.5f) / 3.2f, 2.f)) * (0.55f + 0.9f * n9);
                const float sandy = t < 1.f ? mill::lerpf(level * std::pow(std::max(1.f - t, 0.f), 1.25f), 1.55f * (1.f - t), smooth(0.2f, 0.8f, t)) + dune : -0.075f * shore;
                g.y = mill::lerpf(rocky, sandy, beach);
            } else {
                // a hill of heath, higher to the north-east where the road climbs
                const float in = -d;
                g.y = level + (2.6f + 3.4f * n30 + 0.055f * (x * 0.6f - z)) * smooth(4.f, 34.f, in);
            }
            // bare rock: domes that stand out of the turf, and everything the sea reaches on the weather side
            const float dome = smooth(0.10f, 0.42f, n9 * 0.75f + n30 * 0.55f + 0.05f) * own * (1.f - beach);
            const float spray = (1.f - beach) * smooth(2.7f, 1.5f, g.y + 0.5f * n3) * (d > 0.f ? 1.f : 0.f);
            const float seaside = d > 0.f ? smooth(0.32f, 0.72f, d / std::max(width, 5.f) + 0.25f * n9) * (1.f - beach) : 0.f;
            g.rock = clamp01(std::max({dome, spray, seaside}));
            g.y += dome * (0.9f + 0.9f * n9) * (0.5f + 0.5f * smooth(2.f, 12.f, off));
            if (g.rock > 0.f) g.y += g.rock * own * joints(x, z);
            // the turf's own unevenness, less beside the road
            g.y += own * (1.f - g.rock) * (1.f - beach) * (0.32f * n9 + 0.10f * n3) + 0.05f * n3 * smooth(0.f, 1.2f, off);
            // skerries off the weather side
            for (const auto& s : skerries) {
                const float r = std::hypot((x - s[0]) / s[2] + 0.3f * n9, (z - s[1]) / s[3] + 0.3f * n30);
                const float top = s[4] * (1.f - r * r) + 0.35f * joints(x, z) + 0.25f * n3;
                if (top > g.y) g.y = top, g.rock = 1.f;
            }
            // the shelf the road is laid on, a little under its surface, crowned verges
            const float bed = level - 0.05f - 0.10f * smooth(Road::half + 0.1f, Road::half + 1.6f, std::abs(d)) + 0.035f * n3 * smooth(Road::half - 0.3f, Road::half + 0.5f, std::abs(d));
            g.y = mill::lerpf(bed, g.y, own);
            g.rock *= own;
            g.sand = beach * (d > 0.f ? smooth(5.2f, 8.8f, d + 2.4f * n9) : 0.f);
            g.y = std::max(g.y, -14.f);
            return g;
        }

        [[nodiscard]] float height(float x, float z) const { return ground(x, z).y; }

        [[nodiscard]] Vector3 normal(float x, float z, float e = 0.4f) const {
            return Vector3(height(x - e, z) - height(x + e, z), 2.f * e, height(x, z - e) - height(x, z + e)).normalize();
        }

        // the sheet, and what is painted on it. `bands`: the Vulkan renderer's textures by kind of ground at screen
        // density; else a normal map carries the relief.
        [[nodiscard]] std::shared_ptr<Mesh> land(bool bands) const {
            const float cell = 0.5f;
            const int mx = int(W / cell) + 1, mz = int(D / cell) + 1;
            std::vector<float> pos(std::size_t(mx) * mz * 3), nrm(pos.size()), uv(std::size_t(mx) * mz * 2);
            std::vector<float> y(std::size_t(mx + 2) * (mz + 2));
            const auto X = [&](int i) { return float(i) * cell - W / 2; };
            const auto Z = [&](int j) { return float(j) * cell - D / 2; };
            mill::forRows(mz + 2, [&](int j) {
                for (int i = 0; i < mx + 2; ++i) y[std::size_t(j) * (mx + 2) + i] = height(X(i - 1), Z(j - 1));
            });
            mill::forRows(mz, [&](int j) {
                for (int i = 0; i < mx; ++i) {
                    const std::size_t c = std::size_t(j) * mx + i, q = std::size_t(j + 1) * (mx + 2) + i + 1;
                    const Vector3 n = Vector3(y[q - 1] - y[q + 1], 2.f * cell, y[q - mx - 2] - y[q + mx + 2]).normalize();
                    pos[3 * c] = X(i), pos[3 * c + 1] = y[q], pos[3 * c + 2] = Z(j);
                    nrm[3 * c] = n.x, nrm[3 * c + 1] = n.y, nrm[3 * c + 2] = n.z;
                    uv[2 * c] = float(i) / float(mx - 1), uv[2 * c + 1] = 1.f - float(j) / float(mz - 1);
                }
            });
            std::vector<unsigned int> index;
            index.reserve(std::size_t(mx) * mz * 6);
            for (int j = 0; j + 1 < mz; ++j)
                for (int i = 0; i + 1 < mx; ++i) {
                    const unsigned a = j * mx + i, b = a + 1, c = a + mx, d = c + 1;
                    index.insert(index.end(), {a, c, b, b, c, d});
                }
            auto g = BufferGeometry::create();
            g->setAttribute("position", FloatBufferAttribute::create(pos, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
            g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
            g->setIndex(index);

            auto m = MeshStandardMaterial::create();
            m->roughness = 1.f;
            m->metalness = 0.f;
            paint(*m, bands);
            return finish(Mesh::create(g, m));
        }

    private:
        int nx = 0, nz = 0;
        std::vector<float> away, along;
        // x, z, half length, half width, top
        std::vector<std::array<float, 5>> skerries{{-138, 6, 9, 6, 1.7f}, {-128, 44, 7, 4.5f, 1.0f}, {-126, -62, 11, 6, 2.2f}, {-64, -92, 8, 6, 1.3f}, {-20, -88, 12, 7, 2.6f}, {38, -78, 7, 5, 1.1f}, {128, -44, 10, 8, 2.4f}, {134, 14, 8, 5, 1.2f}, {100, 62, 11, 6, 1.6f}, {112, 74, 5, 4, 0.7f}};

        // two sets of cracks across the rock, and blocks between them that stand a little higher or lower than their neighbours
        static float joints(float x, float z) {
            float h = 0.f;
            const std::array<std::array<float, 3>, 3> sets{{{0.42f, 3.4f, 0.34f}, {1.95f, 4.6f, 0.26f}, {0.62f, 1.2f, 0.09f}}};
            const float bend = 0.9f * fbm2(x / 13.f, z / 13.f, 2, 11);
            for (int k = 0; k < 3; ++k) {
                const auto [turn, apart, size] = sets[k];
                const float q = (x * std::sin(turn) + z * std::cos(turn) + bend) / apart, i = std::floor(q), f = q - i;
                const float lift = mill::hash2f(int(i), k, 21) - 0.5f, tilt = mill::hash2f(int(i), k, 22) - 0.5f;
                const float edge = std::min(f, 1.f - f) * apart;
                h += size * (lift + 0.9f * tilt * (f - 0.5f)) * smooth(0.f, 0.22f, edge) - 0.7f * size * std::exp(-edge * edge / 0.012f);
            }
            return h + 0.10f * fbm2(x / 1.1f, z / 1.1f, 4, 12);
        }

        void paint(MeshStandardMaterial& m, bool bands) const {
            const int w = 3072, h = 2304;
            const std::size_t n = std::size_t(w) * h;
            std::vector<unsigned char> col(n * 4), nor(n * 4), kind(n * 4);
            const float px = W / float(w), pz = D / float(h);
            std::vector<float> y(n);
            std::vector<std::array<float, 3>> what(n);
            const auto X = [&](int i) { return (float(i) + 0.5f) * px - W / 2; };
            const auto Z = [&](int j) { return D / 2 - (float(j) + 0.5f) * pz; };// row 0 is v = 0: the south edge
            mill::forRows(h, [&](int j) {
                for (int i = 0; i < w; ++i) {
                    const auto g = ground(X(i), Z(j));
                    y[std::size_t(j) * w + i] = g.y;
                    what[std::size_t(j) * w + i] = {g.sand, g.rock, g.away};
                }
            });
            mill::forRows(h, [&](int j) {
                for (int i = 0; i < w; ++i) {
                    const std::size_t c = std::size_t(j) * w + i;
                    const float x = X(i), z = Z(j), e = y[c];
                    const auto [sand, rock, d] = what[c];
                    const int i0 = std::max(i - 1, 0), i1 = std::min(i + 1, w - 1), j0 = std::max(j - 1, 0), j1 = std::min(j + 1, h - 1);
                    const float gx = (y[std::size_t(j) * w + i1] - y[std::size_t(j) * w + i0]) / (float(i1 - i0) * px);
                    const float gz = (y[std::size_t(j0) * w + i] - y[std::size_t(j1) * w + i]) / (float(j1 - j0) * pz);
                    const float slope = std::hypot(gx, gz);
                    const float big = fbm2(x / 11.f, z / 11.f, 4, 31), mid = fbm2(x / 1.9f, z / 1.9f, 5, 32), fine = fbm2(x / 0.35f, z / 0.35f, 3, 33);

                    // turf: green where it is damp, straw where it is dry, heather in cushions on the hill
                    V3 turf = mill::mix(srgb(112, 118, 54), srgb(168, 150, 86), smooth(-0.45f, 0.5f, big + 0.5f * mid));
                    const float heather = smooth(0.05f, 0.35f, mid + 0.6f * big) * smooth(5.f, 9.f, std::abs(d)) * smooth(3.5f, 5.5f, e);
                    turf = mill::mix(turf, srgb(92, 66, 58), 0.75f * heather);
                    turf = turf * (0.92f + 0.16f * fine);
                    // gneiss: grey with a breath of pink, banded along the joints
                    const float band = std::sin((x * 0.42f + z * 0.91f + 1.6f * big) * 5.2f + 2.5f * mid);
                    V3 stone = mill::mix(srgb(146, 143, 139), srgb(158, 142, 133), smooth(-0.3f, 0.6f, big)) * (1.f + 0.13f * band + 0.24f * mid + 0.2f * fine);
                    const float edge = e + 0.5f * mid + 0.3f * fine;
                    stone = mill::mix(stone, srgb(133, 139, 120), 0.6f * smooth(0.02f, 0.35f, mid + 0.3f * fine) * smooth(2.4f, 4.f, edge));    // lichen
                    stone = mill::mix(stone, srgb(188, 148, 52), 0.7f * smooth(0.12f, 0.36f, mid + 0.5f * fine) * smooth(1.6f, 2.2f, edge) * smooth(3.9f, 2.9f, edge));// and the yellow kind over the spray
                    stone = stone * mill::lerpf(1.f, 0.24f, smooth(1.55f, 0.95f, edge));                                                      // the black band the spray keeps wet
                    stone = mill::mix(stone, srgb(58, 50, 26), smooth(0.15f, -0.4f, edge) * smooth(-0.4f, 0.2f, mid + 0.3f));                 // weed
                    // shell sand
                    V3 shore = mill::mix(srgb(206, 188, 156), srgb(222, 208, 182), smooth(-0.4f, 0.4f, big + 0.4f * mid)) * (0.95f + 0.12f * fine);
                    shore = shore * mill::lerpf(1.f, 0.62f, smooth(0.45f, 0.1f, e + 0.06f * mid));// wet

                    const float r = clamp01(smooth(0.25f, 0.6f, rock + 0.35f * mid + 0.12f * fine) + smooth(0.75f, 1.1f, slope) * (1.f - sand));
                    const float s = smooth(0.35f, 0.65f, sand + 0.3f * mid) * (1.f - r);
                    V3 a = mill::mix(mill::mix(turf, stone, r), shore, s);
                    // the verge: gravel and trodden grass along the road
                    const float off = std::abs(d) - Road::half;
                    const float gravel = smooth(0.75f, 0.15f, off + 0.35f * mid + 0.15f * fine);
                    a = mill::mix(a, mill::mix(srgb(122, 114, 102), srgb(158, 148, 130), 0.5f + 0.5f * fine), gravel);
                    // hollows hold shade
                    a = a * (1.f - 0.30f * clamp01(-mid) * r);
                    col[4 * c] = mill::toSrgbByte(clamp01(a.r)), col[4 * c + 1] = mill::toSrgbByte(clamp01(a.g)), col[4 * c + 2] = mill::toSrgbByte(clamp01(a.b)), col[4 * c + 3] = 255;

                    const float len = std::sqrt(gx * gx + gz * gz + 1.f);
                    // world normal for the band shader; in the sheet's own frame (u east, v north) for a plain normal map
                    const std::array<float, 3> nn = bands ? std::array<float, 3>{-gx / len, 1.f / len, -gz / len} : std::array<float, 3>{0.f, 0.f, 1.f};
                    for (int k = 0; k < 3; ++k) nor[4 * c + k] = mill::toByte(0.5f + 0.5f * nn[k]);
                    nor[4 * c + 3] = 255;
                    const float g = gravel * (1.f - r);
                    kind[4 * c] = mill::toByte((1.f - r) * (1.f - s) * (1.f - g)), kind[4 * c + 1] = mill::toByte(r), kind[4 * c + 2] = mill::toByte(g * (1.f - s)), kind[4 * c + 3] = mill::toByte(s);
                }
            });
            const auto texture = [&](std::vector<unsigned char>&& d, bool srgb) {
                auto t = mill::makeTexture(std::move(d), w, h, srgb, false);
                t->anisotropy = 16;
                return t;
            };
            m.map = texture(std::move(col), true);
            if (!bands) return;
            m.terrainNormalMap = texture(std::move(nor), false);
            m.terrainWeightMap = texture(std::move(kind), false);
            const auto set = terrain::makeTerrainBandSet(4242u, terrain::BandKind::Rock);
            for (int k = 0; k < 4; ++k) {
                m.terrainBandAlbedo[k] = set.band[k].albedo;
                m.terrainBandNormalRough[k] = set.band[k].normalRough;
                m.terrainBandRepeat[k] = set.repeat[k];
            }
            m.terrainBandRepeat[1] = 0.22f;
            m.terrainBandRepeat[2] = 2.6f;
            m.terrainBandRepeat[3] = 0.9f;// the ripples of sand, not of snow
            m.terrainBandRoughness = {0.95f, 0.84f, 0.92f, 0.9f};
            m.terrainBandNormalScale = 0.5f;
            m.terrainBandStrength = 0.6f;
        }
    };

    // ---- the road's surface ------------------------------------------------------------------------------------------------
    // Old asphalt: aggregate worn bright, patches, cracks along the edges, sand and grass coming in from the sides, worn
    // white dashes along both edges. u across 3.5 m, v along 7 m.
    inline TexSet asphaltTexture(uint32_t seed) {
        const int N = 1024, L = 2048;
        const float wide = 2.f * Road::half, longs = 7.f;
        Maps m(N, L, wide, longs);
        mill::forRows(L, [&](int y) {
            const float v = (float(y) + 0.5f) / float(L);
            for (int x = 0; x < N; ++x) {
                const float u = (float(x) + 0.5f) / float(N);
                const std::size_t i = m.at(x, y);
                const auto a = worley2(u * 230.f, v * 460.f, seed, 230, 460, 0.95f), b = worley2(u * 110.f, v * 220.f, seed + 1, 110, 220, 0.9f);
                const float blotch = fbm2(u * 4.f, v * 8.f, 5, seed + 2, 4, 8), fine = fbm2(u * 60.f, v * 120.f, 3, seed + 3, 60, 120);
                const float chip = smooth(0.40f, 0.16f, a.f1) * mill::unit(a.id), stone = smooth(0.42f, 0.2f, b.f1) * mill::unit(b.id);
                const float edge = std::min(u, 1.f - u) * wide;
                const float track = std::exp(-std::pow((std::abs(u - 0.5f) * wide - 0.72f) / 0.30f, 2.f));
                V3 c = mill::mix(srgb(84, 83, 81), srgb(104, 102, 98), clamp01(0.5f + 0.9f * blotch));
                c = mill::mix(c, srgb(150, 146, 138), 0.55f * chip + 0.45f * stone);
                c = c * (1.f - 0.10f * track);
                // cracks, more of them toward the edges
                const auto k = worley2(u * 5.f + 0.12f * fine, v * 10.f + 0.12f * fine, seed + 6, 5, 10, 1.f);
                const float crack = smooth(0.028f, 0.004f, k.f2 - k.f1) * smooth(-0.1f, 0.3f, fbm2(u * 4.f, v * 8.f, 3, seed + 7, 4, 8) + 0.35f * smooth(0.9f, 0.2f, edge));
                c = c * (1.f - 0.55f * crack);
                // the marks: 1 m on, 1.33 off, 10 cm wide, worn through where the stones stand up
                const float dash = std::fmod(v * 3.f, 1.f) < 0.43f ? 1.f : 0.f;
                const float mark = (std::abs(edge - 0.30f) < 0.05f ? dash : 0.f) * smooth(-0.35f, 0.15f, fbm2(u * 50.f, v * 100.f, 4, seed + 9, 50, 100) + 0.25f - 0.5f * stone);
                c = mill::mix(c, srgb(206, 203, 192), 0.85f * mark);
                // what the sides bring in
                const float dirt = smooth(0.24f, 0.02f, edge + 0.16f * fbm2(u * 14.f, v * 28.f, 4, seed + 5, 14, 28));
                c = mill::mix(c, mill::mix(srgb(128, 118, 98), srgb(98, 98, 52), smooth(0.f, 0.3f, fine)), dirt);
                m.albedo[i] = c;
                m.height[i] = 0.0011f * chip + 0.0014f * stone - 0.003f * crack + 0.0004f * mark + 0.004f * dirt * fine;
                m.rough[i] = 0.90f - 0.08f * track + 0.06f * dirt - 0.12f * mark;
                m.cavity[i] = 1.f - 0.5f * crack;
            }
        });
        return m.finish(1.f);
    }

    inline std::shared_ptr<Mesh> roadMesh(const Road& road, const std::shared_ptr<Material>& mat) {
        MeshBuild mb;
        const int across = 8, n = int(road.p.size()) / 2;
        const float tiles = std::round(road.length / 7.f);
        for (int i = 0; i <= n; ++i) {
            const float s = road.length * float(i) / float(n);
            const auto at = road.at(s);
            const Vector3 right = Vector3(-at.forward.z, 0.f, at.forward.x).normalize();
            const Vector3 up = Vector3(right).cross(at.forward).normalize();
            for (int k = 0; k <= across; ++k) {
                const float u = float(k) / across, q = 2.f * u - 1.f;
                const Vector3 p = at.p + right * (q * Road::half) - Vector3(0.f, 0.035f * q * q + 0.05f * std::pow(std::abs(q), 24.f), 0.f);
                mb.vertex(p, up, u, tiles * float(i) / float(n), V3(1, 1, 1));
            }
        }
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < across; ++k) {
                const unsigned a = i * (across + 1) + k, b = a + 1, c = a + across + 1, d = c + 1;
                mb.index.insert(mb.index.end(), {a, b, c, b, d, c});
            }
        auto mesh = mb.mesh(mat, false);
        mesh->castShadow = false;
        return mesh;
    }

    // ---- stones ----------------------------------------------------------------------------------------------------------
    // A block of rock: a ball cut by planes, its edges worn, rough all over.
    inline std::shared_ptr<BufferGeometry> stoneGeometry(uint32_t seed, const Vector3& size, int cuts = 14, float rough = 0.05f) {
        Rng rng(seed);
        std::vector<std::pair<Vector3, float>> planes;
        for (int i = 0; i < cuts; ++i) planes.emplace_back(Vector3(rng.normal(), rng.normal(), rng.normal()).normalize(), rng.range(0.55f, 0.88f));
        MeshBuild mb;
        const int n = 26, m = 40;
        for (int i = 0; i <= n; ++i)
            for (int k = 0; k <= m; ++k) {
                const float a = PI * float(i) / n, b = TAU * float(k % m) / m;
                const Vector3 d(std::sin(a) * std::cos(b), std::cos(a), std::sin(a) * std::sin(b));
                float inv = 1.f;// a soft least of the distances to the planes along d
                for (const auto& [pn, pd] : planes) inv += std::pow(std::max(d.dot(pn), 0.f) / pd, 14.f);
                float r = std::pow(inv, -1.f / 14.f);
                r *= 1.f + rough * mill::fbm3(d.x * 3.f + float(seed), d.y * 3.f, d.z * 3.f, 5, seed);
                mb.vertex(Vector3(d.x * size.x, d.y * size.y, d.z * size.z) * r, d, 2.f * float(k) / m, float(i) / n, V3(1, 1, 1));
            }
        const unsigned row = m + 1;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < m; ++k) {
                const unsigned a = i * row + k, b = a + 1, c = a + row, d = c + 1;
                mb.index.insert(mb.index.end(), {a, b, c, b, d, c});
            }
        mb.smoothNormals();
        return mb.mesh(standard(Color(1, 1, 1), 0.9f), false)->geometry();
    }

    inline TexSet graniteTexture(uint32_t seed) {
        const int N = 512;
        Maps m(N, N, 0.7f, 0.7f);
        mill::forRows(N, [&](int y) {
            for (int x = 0; x < N; ++x) {
                const float u = (float(x) + 0.5f) / N, v = (float(y) + 0.5f) / N;
                const auto g = worley2(u * 90.f, v * 90.f, seed, 90, 90, 1.f);
                const float t = fbm2(u * 5.f, v * 5.f, 5, seed + 1, 5, 5), f = fbm2(u * 24.f, v * 24.f, 4, seed + 2, 24, 24);
                V3 c = mill::mix(srgb(128, 124, 119), srgb(162, 154, 146), mill::unit(g.id)) * (1.f + 0.3f * t);
                if (mill::unit(g.id) < 0.12f) c = c * 0.5f;
                c = mill::mix(c, srgb(142, 150, 122), 0.8f * smooth(0.10f, 0.30f, t + 0.4f * f));  // lichen
                c = mill::mix(c, srgb(196, 160, 66), 0.7f * smooth(0.34f, 0.44f, f + 0.35f * t));
                const std::size_t i = m.at(x, y);
                m.albedo[i] = c;
                m.height[i] = 0.004f * f + 0.0012f * mill::unit(g.id);
                m.rough[i] = 0.9f;
            }
        });
        return m.finish(1.f);
    }

    // The stones along the outer edge of the road where it runs above the sea, as on any old coast road; and boulders on the shore.
    inline std::shared_ptr<Group> stones(const Island& land) {
        auto g = Group::create();
        static const TexSet tex = graniteTexture(61);
        const auto mat = tex.material(1.f);
        Rng rng(17);
        std::vector<std::vector<Matrix4>> guard(4), loose(4);
        const auto put = [&](std::vector<Matrix4>& to, const Vector3& at, float yaw, float tilt, float s) {
            Matrix4 m;
            m.compose(at, Quaternion().setFromEuler(Euler(tilt * rng.normal(), yaw, tilt * rng.normal())), Vector3(s, s, s));
            to.push_back(m);
        };
        for (float s = 0.f; s < land.road.length; s += 3.6f) {
            const auto at = land.road.at(s);
            const Vector3 out = Vector3(-at.forward.z, 0.f, at.forward.x).normalize();
            const Vector3 p = at.p + out * (Road::half + 0.62f + 0.05f * rng.normal());
            const auto below = land.ground(p.x + out.x * 9.f, p.z + out.z * 9.f);
            if (below.sand > 0.2f || at.p.y - below.y < 0.9f || rng() < 0.05f) continue;
            put(guard[rng.next() % 4u], Vector3(p.x, land.height(p.x, p.z) + 0.16f, p.z), std::atan2(-at.forward.z, at.forward.x) + 0.12f * rng.normal(), 0.05f, rng.range(0.9f, 1.12f));
        }
        for (int i = 0; i < 9000; ++i) {
            const float x = rng.range(-0.5f, 0.5f) * Island::W, z = rng.range(-0.5f, 0.5f) * Island::D;
            const auto q = land.ground(x, z);
            // they gather where the slope lets them stop: at the foot of the rocks, about the water's edge
            const float want = q.rock * smooth(-2.2f, -0.6f, q.y) * smooth(2.6f, 0.9f, q.y) * (q.away > 0 ? 1.f : 0.f) + 0.05f * q.rock * smooth(5.f, 9.f, std::abs(q.away));
            if (rng() > 0.55f * want) continue;
            const float s = 0.35f + 1.5f * std::pow(rng(), 3.f);
            put(loose[rng.next() % 4u], Vector3(x, q.y + 0.12f * s, z), rng.range(0.f, TAU), 0.4f, s);
        }
        for (int k = 0; k < 4; ++k)
            for (int which = 0; which < 2; ++which) {
                const auto& ms = which ? loose[k] : guard[k];
                if (ms.empty()) continue;
                const auto geo = which ? stoneGeometry(200 + k, {0.62f, 0.42f, 0.52f}, 11, 0.12f) : stoneGeometry(100 + k, {0.36f, 0.40f, 0.21f}, 12, 0.05f);
                auto inst = InstancedMesh::create(geo, mat, ms.size());
                for (std::size_t i = 0; i < ms.size(); ++i) inst->setMatrixAt(i, ms[i]);
                inst->castShadow = inst->receiveShadow = true;
                g->add(inst);
            }
        return g;
    }

}// namespace pb

#endif
