
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/utils/ClusterBuilder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <tuple>

using namespace threepp::cluster;

namespace {

    constexpr float kPi = 3.14159265358979f;

    struct TestMesh {
        std::vector<float> pos, nrm, uv, col;
        std::vector<uint32_t> idx;

        [[nodiscard]] Input input(bool attributes = true) const {
            Input in;
            in.positions = pos.data();
            in.vertexCount = pos.size() / 3;
            if (attributes) {
                if (!nrm.empty()) in.normals = nrm.data();
                if (!uv.empty()) in.uvs = uv.data();
                if (!col.empty()) in.colors = col.data();
            }
            if (!idx.empty()) {
                in.indices = idx.data();
                in.indexCount = idx.size();
            }
            return in;
        }
        [[nodiscard]] size_t triangles() const { return (idx.empty() ? pos.size() / 3 : idx.size()) / 3; }

        uint32_t vertex(float x, float y, float z, float nx, float ny, float nz, float u, float v, float r, float g, float b) {
            pos.insert(pos.end(), {x, y, z});
            nrm.insert(nrm.end(), {nx, ny, nz});
            uv.insert(uv.end(), {u, v});
            col.insert(col.end(), {r, g, b});
            return static_cast<uint32_t>(pos.size() / 3 - 1);
        }
        // the two triangles of the quad (v00 v10 / v01 v11), wound counter-clockwise seen from the side the
        // normal points to when v10 follows v00 along +u and v01 along +v
        void quad(uint32_t v00, uint32_t v10, uint32_t v01, uint32_t v11) {
            idx.insert(idx.end(), {v00, v10, v01, v10, v11, v01});
        }
    };

    // A lat-long sphere with relief, a uv seam (the last column repeats the first column's positions, or, with
    // `arithmetic`, is computed on its own so that it differs by float noise, as a procedural mesh's does) and
    // pole rows of coincident vertices: the topology of the yardstick's rocks.
    TestMesh uvSphere(int H, float relief, bool arithmetic = false) {
        TestMesh m;
        const int W = 2 * H;
        for (int r = 0; r <= H; ++r) {
            for (int c = 0; c <= W; ++c) {
                const int cc = (c == W && !arithmetic) ? 0 : c;
                const float th = kPi * float(r) / float(H);
                const float ph = 2.f * kPi * float(cc) / float(W);
                const float s = (r == 0 || r == H) ? 0.f : std::sin(th);
                const float ct = r == 0 ? 1.f : (r == H ? -1.f : std::cos(th));
                const float dx = s * std::cos(ph), dy = ct, dz = s * std::sin(ph);
                const float n = 0.5f * std::sin(4.f * dx + 1.f) + 0.3f * std::cos(5.f * dy) + 0.2f * std::sin(3.f * dz);
                const float rad = 1.f + relief * n;
                m.vertex(dx * rad, dy * rad, dz * rad, dx, dy, dz, float(c) / float(W), float(r) / float(H),
                         0.5f + 0.4f * dx, 0.5f + 0.4f * dy, 0.5f + 0.4f * dz);
            }
        }
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const uint32_t v00 = uint32_t(r * (W + 1) + c);
                m.quad(v00, v00 + 1, v00 + uint32_t(W + 1), v00 + uint32_t(W + 2));
            }
        }
        return m;
    }

    // A closed smooth torus with a seam each way.
    TestMesh torus(int M, int N) {
        TestMesh m;
        const float R = 1.f, r = 0.35f;
        for (int j = 0; j <= N; ++j) {
            for (int i = 0; i <= M; ++i) {
                const int ii = i == M ? 0 : i, jj = j == N ? 0 : j;
                const float u = 2.f * kPi * float(ii) / float(M), v = 2.f * kPi * float(jj) / float(N);
                const float cx = std::cos(u), cz = std::sin(u);
                const float nx = std::cos(v) * cx, ny = std::sin(v), nz = std::cos(v) * cz;
                m.vertex((R + r * std::cos(v)) * cx, r * std::sin(v), (R + r * std::cos(v)) * cz, nx, ny, nz,
                         float(i) / float(M), float(j) / float(N), 0.5f + 0.4f * nx, 0.5f + 0.4f * ny, 0.5f + 0.4f * nz);
            }
        }
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < M; ++i) {
                const uint32_t v00 = uint32_t(j * (M + 1) + i);
                m.quad(v00, v00 + 1, v00 + uint32_t(M + 1), v00 + uint32_t(M + 2));
            }
        return m;
    }

    // An open height field over [0,1]^2 (a terrain tile).
    TestMesh grid(int n) {
        TestMesh m;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                const float x = float(i) / float(n), z = float(j) / float(n);
                const float h = 0.08f * std::sin(7.f * x) * std::cos(5.f * z) + 0.03f * std::sin(23.f * x + 3.f * z);
                const float hx = 0.08f * 7.f * std::cos(7.f * x) * std::cos(5.f * z) + 0.03f * 23.f * std::cos(23.f * x + 3.f * z);
                const float hz = -0.08f * 5.f * std::sin(7.f * x) * std::sin(5.f * z) + 0.03f * 3.f * std::cos(23.f * x + 3.f * z);
                const float len = std::sqrt(hx * hx + 1.f + hz * hz);
                m.vertex(x, h, z, -hx / len, 1.f / len, -hz / len, x * 4.f, z * 4.f, 0.4f + 0.3f * h, 0.5f, 0.3f);
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const uint32_t v00 = uint32_t(j * (n + 1) + i);
                // y is up: (x+, z+) seen from above is clockwise, so wind the other way round
                m.idx.insert(m.idx.end(), {v00, v00 + uint32_t(n + 1), v00 + 1, v00 + 1, v00 + uint32_t(n + 1), v00 + uint32_t(n + 2)});
            }
        return m;
    }

    // A cube of hard edges: six faces of n x n quads, each with its own vertices and its face normal.
    TestMesh cube(int n) {
        TestMesh m;
        for (int face = 0; face < 6; ++face) {
            const int axis = face / 2;
            const float sign = (face % 2) ? -1.f : 1.f;
            const uint32_t base = static_cast<uint32_t>(m.pos.size() / 3);
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i) {
                    const float a = -1.f + 2.f * float(i) / float(n), b = -1.f + 2.f * float(j) / float(n);
                    float p[3];
                    p[axis] = sign;
                    p[(axis + 1) % 3] = a;
                    p[(axis + 2) % 3] = b;
                    float nrm[3] = {0.f, 0.f, 0.f};
                    nrm[axis] = sign;
                    m.vertex(p[0], p[1], p[2], nrm[0], nrm[1], nrm[2], float(i) / float(n), float(j) / float(n), 0.6f, 0.6f, 0.6f);
                }
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    const uint32_t v00 = base + uint32_t(j * (n + 1) + i);
                    const uint32_t v10 = v00 + 1, v01 = v00 + uint32_t(n + 1), v11 = v01 + 1;
                    if (sign > 0.f) m.idx.insert(m.idx.end(), {v00, v10, v01, v10, v11, v01});
                    else m.idx.insert(m.idx.end(), {v00, v01, v10, v10, v01, v11});
                }
        }
        return m;
    }

    // The same triangles, each with its own three vertices.
    TestMesh soupOf(const TestMesh& s) {
        TestMesh m;
        for (const uint32_t v : s.idx) {
            m.pos.insert(m.pos.end(), s.pos.begin() + v * 3, s.pos.begin() + v * 3 + 3);
            m.nrm.insert(m.nrm.end(), s.nrm.begin() + v * 3, s.nrm.begin() + v * 3 + 3);
            m.uv.insert(m.uv.end(), s.uv.begin() + v * 2, s.uv.begin() + v * 2 + 2);
            m.col.insert(m.col.end(), s.col.begin() + v * 3, s.col.begin() + v * 3 + 3);
        }
        return m;
    }

    // A tile of grass: blades of four segments (eight triangles), 5 mm wide at the foot and tapering, 0.2 to 0.45 high,
    // leaning, standing on the unit square, each with its own vertices (the blades share nothing).
    TestMesh grassTile(int blades) {
        TestMesh m;
        uint32_t s = 12345u;
        const auto rnd = [&s] {
            s = s * 1664525u + 1013904223u;
            return float(s >> 8) / float(1u << 24);
        };
        for (int b = 0; b < blades; ++b) {
            const float x = rnd(), z = rnd(), yaw = 2.f * kPi * rnd(), h = 0.2f + 0.25f * rnd(), lean = 0.15f * h * rnd();
            const float sx = std::cos(yaw), sz = std::sin(yaw);// across the blade
            const float lx = -sz, lz = sx;                     // its face, the way it leans
            const uint32_t base = static_cast<uint32_t>(m.pos.size() / 3);
            for (int k = 0; k <= 4; ++k) {
                const float t = float(k) / 4.f, half = 0.0025f * (1.f - 0.85f * t);
                const float cx = x + lx * lean * t * t, cy = h * t, cz = z + lz * lean * t * t;
                for (const float side : {-1.f, 1.f})
                    m.vertex(cx + side * half * sx, cy, cz + side * half * sz, lx, 0.f, lz, 0.5f + 0.5f * side, t, 0.3f, 0.5f, 0.2f);
            }
            for (int k = 0; k < 4; ++k) {
                const uint32_t l0 = base + uint32_t(2 * k), r0 = l0 + 1, l1 = l0 + 2, r1 = l0 + 3;
                m.idx.insert(m.idx.end(), {l0, r0, l1, r0, r1, l1});
            }
        }
        return m;
    }

    // The rays of a flower: petals 10 cm long and 3.5 cm wide, cupped, round a disc, each a grid of 13 x 6 quads (156
    // triangles) with its own vertices. 15 % of its edges are open.
    TestMesh petals(int count) {
        TestMesh m;
        constexpr int nu = 13, nv = 6;
        for (int p = 0; p < count; ++p) {
            const float a = 2.f * kPi * float(p) / float(count), ca = std::cos(a), sa = std::sin(a);
            const uint32_t base = static_cast<uint32_t>(m.pos.size() / 3);
            for (int i = 0; i <= nu; ++i)
                for (int j = 0; j <= nv; ++j) {
                    const float t = float(i) / float(nu), s = 2.f * float(j) / float(nv) - 1.f;
                    const float half = 0.0175f * std::pow(std::sin(kPi * (0.12f + 0.86f * t)), 0.7f);
                    const float out = 0.06f + 0.1f * t, across = s * half, up = 0.02f * t * t + 0.3f * half * s * s;
                    m.vertex(out * ca - across * sa, out * sa + across * ca, up, 0.f, 0.f, 1.f, 0.5f + 0.5f * s, t, 0.9f, 0.7f, 0.1f);
                }
            for (int i = 0; i < nu; ++i)
                for (int j = 0; j < nv; ++j) {
                    const uint32_t v00 = base + uint32_t(i * (nv + 1) + j);
                    m.quad(v00, v00 + uint32_t(nv + 1), v00 + 1, v00 + uint32_t(nv + 2));
                }
        }
        return m;
    }

    // Round domes side by side, 0.6 across, each an open surface of 64 sides: lids, hubs, lamp covers.
    TestMesh domes(int count) {
        TestMesh m;
        constexpr int rings = 24, sides = 64;
        for (int d = 0; d < count; ++d) {
            const float x0 = 0.63f * float(d % 6), z0 = 0.63f * float(d / 6);
            const uint32_t base = static_cast<uint32_t>(m.pos.size() / 3);
            for (int i = 0; i <= rings; ++i)
                for (int k = 0; k <= sides; ++k) {
                    const float r = std::max(1e-4f, float(i) / float(rings)), a = 2.f * kPi * float(k % sides) / float(sides);
                    const float c = std::cos(a), s = std::sin(a), len = std::sqrt(1.f + 0.09f * r * r);
                    m.vertex(x0 + 0.3f * r * c, 0.045f * (1.f - r * r), z0 + 0.3f * r * s, 0.3f * r * c / len, 1.f / len,
                             0.3f * r * s / len, 0.5f + 0.5f * r * c, 0.5f + 0.5f * r * s, 0.6f, 0.6f, 0.6f);
                }
            for (int i = 0; i < rings; ++i)
                for (int k = 0; k < sides; ++k) {
                    const uint32_t v00 = base + uint32_t(i * (sides + 1) + k);
                    m.quad(v00, v00 + 1, v00 + uint32_t(sides + 1), v00 + uint32_t(sides + 2));
                }
        }
        return m;
    }

    // Bulging panels side by side with a gap between them, 0.74 x 0.64, each an open surface of 2048 triangles with
    // straight edges: a car's body.
    TestMesh panels(int count) {
        TestMesh m;
        constexpr int n = 32;
        for (int q = 0; q < count; ++q) {
            const float x0 = 0.75f * float(q % 6), z0 = 0.65f * float(q / 6), bulge = 0.1f + 0.03f * float(q % 4);
            const uint32_t base = static_cast<uint32_t>(m.pos.size() / 3);
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i) {
                    const float u = float(i) / float(n), v = float(j) / float(n);
                    const float hx = bulge * kPi * std::cos(kPi * u) * std::sin(kPi * v) / 0.74f;
                    const float hz = bulge * kPi * std::sin(kPi * u) * std::cos(kPi * v) / 0.64f;
                    const float len = std::sqrt(hx * hx + 1.f + hz * hz);
                    m.vertex(x0 + 0.74f * u, bulge * std::sin(kPi * u) * std::sin(kPi * v), z0 + 0.64f * v, -hx / len,
                             1.f / len, -hz / len, u, v, 0.7f, 0.1f, 0.1f);
                }
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    const uint32_t v00 = base + uint32_t(j * (n + 1) + i);
                    m.idx.insert(m.idx.end(), {v00, v00 + uint32_t(n + 1), v00 + 1, v00 + 1, v00 + uint32_t(n + 1), v00 + uint32_t(n + 2)});
                }
        }
        return m;
    }

    // The same mesh with a back face for every triangle: the same positions and attributes in vertices of their own,
    // wound the other way. Every edge of it has two triangles or more.
    TestMesh twoFaced(TestMesh m) {
        const uint32_t n = static_cast<uint32_t>(m.pos.size() / 3);
        const auto twice = [](std::vector<float>& a) {
            const std::vector<float> copy = a;
            a.insert(a.end(), copy.begin(), copy.end());
        };
        twice(m.pos);
        twice(m.nrm);
        twice(m.uv);
        twice(m.col);
        const size_t corners = m.idx.size();
        for (size_t t = 0; t < corners; t += 3)
            m.idx.insert(m.idx.end(), {m.idx[t] + n, m.idx[t + 2] + n, m.idx[t + 1] + n});
        return m;
    }

    // Closed needles in the unit cube: prisms of three sides and eight triangles, 4 cm long and 2.4 mm thick, apart.
    TestMesh closedNeedles(int count) {
        TestMesh m;
        uint32_t s = 4321u;
        const auto rnd = [&s] {
            s = s * 1664525u + 1013904223u;
            return float(s >> 8) / float(1u << 24);
        };
        for (int i = 0; i < count; ++i) {
            const float c[3] = {rnd(), rnd(), rnd()};
            const float yaw = 2.f * kPi * rnd(), up = 2.f * rnd() - 1.f, flat = std::sqrt(1.f - up * up);
            const float d[3] = {flat * std::cos(yaw), up, flat * std::sin(yaw)};// along the needle
            const float u[3] = {-std::sin(yaw), 0.f, std::cos(yaw)};            // and two ways across it
            const float w[3] = {d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]};
            const uint32_t base = static_cast<uint32_t>(m.pos.size() / 3);
            for (const float end : {-0.02f, 0.02f})
                for (int k = 0; k < 3; ++k) {
                    const float a = 2.f * kPi * float(k) / 3.f, x = std::cos(a), y = std::sin(a);
                    float p[3], n[3];
                    for (int j = 0; j < 3; ++j) {
                        n[j] = x * u[j] + y * w[j];
                        p[j] = c[j] + end * d[j] + 0.0012f * n[j];
                    }
                    m.vertex(p[0], p[1], p[2], n[0], n[1], n[2], float(k) / 3.f, end > 0.f ? 1.f : 0.f, 0.2f, 0.4f, 0.1f);
                }
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t a = base + k, b = base + (k + 1) % 3;
                m.idx.insert(m.idx.end(), {a, b, a + 3, b, b + 3, a + 3});
            }
            m.idx.insert(m.idx.end(), {base, base + 2, base + 1, base + 3, base + 4, base + 5});
        }
        return m;
    }

    // The area of the triangles of a set of clusters.
    double areaOfCut(const Hierarchy& h, const TestMesh& m, const std::vector<uint32_t>& clusters) {
        double a = 0.0;
        for (const uint32_t ci : clusters) {
            const Cluster& c = h.clusters[ci];
            for (uint32_t t = 0; t < c.triangleCount; ++t) {
                const uint32_t* tri = &h.indices[size_t(c.firstTriangle + t) * 3];
                const float* p0 = &m.pos[size_t(tri[0]) * 3];
                const float* p1 = &m.pos[size_t(tri[1]) * 3];
                const float* p2 = &m.pos[size_t(tri[2]) * 3];
                const double ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
                const double vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
                const double cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
                a += 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
            }
        }
        return a;
    }

    // Vertices at one position (to 1e-4) are one: what "the surface is closed" means across a seam.
    struct Welded {
        std::map<std::tuple<long long, long long, long long>, uint32_t> ids;
        std::vector<uint32_t> of;
        explicit Welded(const TestMesh& m) {
            of.resize(m.pos.size() / 3);
            for (size_t v = 0; v < of.size(); ++v) {
                const auto key = std::make_tuple(std::llround(m.pos[v * 3] * 1e4), std::llround(m.pos[v * 3 + 1] * 1e4),
                                                 std::llround(m.pos[v * 3 + 2] * 1e4));
                const auto it = ids.emplace(key, static_cast<uint32_t>(ids.size())).first;
                of[v] = it->second;
            }
        }
    };

    struct Edges {
        size_t triangles = 0, degenerate = 0, boundary = 0, nonManifold = 0;
        std::vector<std::pair<uint32_t, uint32_t>> boundaryEdges;
    };

    Edges edgesOfCut(const Hierarchy& h, const Welded& w, const std::vector<uint32_t>& clusters) {
        std::map<std::pair<uint32_t, uint32_t>, int> count;
        Edges e;
        for (const uint32_t ci : clusters) {
            const Cluster& c = h.clusters[ci];
            for (uint32_t t = 0; t < c.triangleCount; ++t) {
                const uint32_t* tri = &h.indices[size_t(c.firstTriangle + t) * 3];
                const uint32_t a = w.of[tri[0]], b = w.of[tri[1]], d = w.of[tri[2]];
                ++e.triangles;
                if (a == b || b == d || a == d) {
                    ++e.degenerate;
                    continue;
                }
                ++count[{std::min(a, b), std::max(a, b)}];
                ++count[{std::min(b, d), std::max(b, d)}];
                ++count[{std::min(d, a), std::max(d, a)}];
            }
        }
        for (const auto& [edge, n] : count) {
            if (n == 1) {
                ++e.boundary;
                e.boundaryEdges.push_back(edge);
            }
            if (n > 2) ++e.nonManifold;
        }
        return e;
    }

    // Views from several directions and distances, with the errors that may show: the cuts a renderer would pick.
    std::vector<View> someViews() {
        std::vector<View> out;
        const float dirs[3][3] = {{0.f, 0.f, 1.f}, {0.6f, 0.5f, 0.62f}, {-0.7f, 0.2f, -0.68f}};
        for (const auto& d : dirs)
            for (const float dist : {1.4f, 2.5f, 5.f, 10.f, 20.f, 40.f, 80.f, 160.f, 320.f, 640.f, 2000.f})
                for (const float tau : {0.f, 0.5f, 1.f, 2.f, 8.f}) {
                    View v;
                    const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    for (int k = 0; k < 3; ++k) v.eye[k] = d[k] / len * dist;
                    v.pixelsPerUnit = 1000.f;
                    v.tau = tau;
                    v.nearDistance = 0.05f;
                    out.push_back(v);
                }
        return out;
    }

    size_t trianglesOf(const Hierarchy& h, const std::vector<uint32_t>& cut) {
        size_t n = 0;
        for (const uint32_t c : cut) n += h.clusters[c].triangleCount;
        return n;
    }

}// namespace

TEST_CASE("ClusterBuilder: level 0 holds every input triangle once, in clusters of at most 128") {
    const TestMesh m = uvSphere(60, 0.15f);
    const Hierarchy h = build(m.input());

    REQUIRE(h.inputTriangles == m.triangles());
    REQUIRE(h.lod0Clusters > 0);

    std::vector<std::array<uint32_t, 3>> got, want;
    size_t atMost = 0;
    for (uint32_t i = 0; i < h.lod0Clusters; ++i) {
        const Cluster& c = h.clusters[i];
        CHECK(c.level == 0);
        CHECK(c.triangleCount <= 128);
        CHECK(c.triangleCount >= 1);
        CHECK(c.lodError == 0.f);
        atMost += c.triangleCount;
        for (uint32_t t = 0; t < c.triangleCount; ++t) {
            const uint32_t* tri = &h.indices[size_t(c.firstTriangle + t) * 3];
            got.push_back({tri[0], tri[1], tri[2]});
        }
    }
    CHECK(atMost == m.triangles());
    for (size_t t = 0; t < m.triangles(); ++t) want.push_back({m.idx[t * 3], m.idx[t * 3 + 1], m.idx[t * 3 + 2]});
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    CHECK(got == want);

    // balanced: the clusters are nearly full, not ragged halves
    CHECK(double(atMost) / double(h.lod0Clusters) > 110.0);
    // the cluster headers' triangle runs tile the index array
    uint32_t next = 0;
    for (const Cluster& c : h.clusters) {
        CHECK(c.firstTriangle == next);
        next += c.triangleCount;
    }
    CHECK(size_t(next) * 3 == h.indices.size());

    // a larger limit is held to the 128 lanes of the cluster expand pass
    Params wide;
    wide.maxTriangles = 255;
    const Hierarchy hw = build(m.input(), wide);
    REQUIRE(hw.lod0Clusters > 0);
    for (const Cluster& c : hw.clusters) CHECK(c.triangleCount <= 128);
}

TEST_CASE("ClusterBuilder: errors never fall going up, groups share their values, roots are last") {
    const TestMesh m = uvSphere(80, 0.15f);
    const Hierarchy h = build(m.input());
    REQUIRE(h.levels > 3);

    std::vector<size_t> perLevel(h.levels, 0);
    size_t roots = 0;
    for (const Cluster& c : h.clusters) {
        ++perLevel[c.level];
        CHECK(c.lodError <= c.parentError);
        if (c.level == 0) CHECK(c.lodError == 0.f);
        else CHECK(c.lodError > 0.f);
        if (std::isinf(c.parentError)) ++roots;
        else {
            // the group that consumes it holds the group that produced it (and so the cluster's own bounds): the
            // error projected through the larger sphere never falls below the smaller's
            const float dx = c.parentSphere[0] - c.lodSphere[0], dy = c.parentSphere[1] - c.lodSphere[1], dz = c.parentSphere[2] - c.lodSphere[2];
            CHECK(std::sqrt(dx * dx + dy * dy + dz * dz) + c.lodSphere[3] <= c.parentSphere[3] + 1e-4f);
            // the cluster's triangles lie inside the group that produced it, and inside its own bounds
            for (uint32_t t = 0; t < c.triangleCount * 3u; ++t) {
                const float* q = &m.pos[size_t(h.indices[size_t(c.firstTriangle) * 3 + t]) * 3];
                const float lx = q[0] - c.lodSphere[0], ly = q[1] - c.lodSphere[1], lz = q[2] - c.lodSphere[2];
                CHECK(std::sqrt(lx * lx + ly * ly + lz * lz) <= c.lodSphere[3] + 1e-4f);
                const float sx = q[0] - c.sphere[0], sy = q[1] - c.sphere[1], sz = q[2] - c.sphere[2];
                CHECK(std::sqrt(sx * sx + sy * sy + sz * sz) <= c.sphere[3] + 1e-4f);
            }
        }
        CHECK((c.lodError > 0.f) == (c.level > 0));
    }
    // fewer clusters every level, until the one root the tail keeps halving
    for (uint32_t l = 1; l < h.levels; ++l) CHECK((perLevel[l] < perLevel[l - 1] || (perLevel[l] == 1 && perLevel[l - 1] == 1)));
    CHECK(roots >= 1);
    INFO("levels " << h.levels << " clusters " << h.clusters.size() << " roots " << roots);

    // a cluster's parent group is also the group that produced its next-level clusters: clusters sharing a parent
    // (error and sphere) are one group, of at most groupSize members
    std::map<std::array<float, 5>, std::vector<uint32_t>> groups;
    for (uint32_t i = 0; i < h.clusters.size(); ++i) {
        const Cluster& c = h.clusters[i];
        if (std::isinf(c.parentError)) continue;
        groups[{c.parentSphere[0], c.parentSphere[1], c.parentSphere[2], c.parentSphere[3], c.parentError}].push_back(i);
    }
    for (const auto& [key, members] : groups) {
        CHECK(members.size() <= 6);// groupSize, or two more when a cluster that would be left alone joins
        for (const uint32_t i : members) CHECK(h.clusters[i].level == h.clusters[members[0]].level);
    }
    // the clusters it made carry the same values as their producer's own
    size_t checked = 0;
    for (const Cluster& c : h.clusters) {
        if (c.level == 0) continue;
        const auto it = groups.find({c.lodSphere[0], c.lodSphere[1], c.lodSphere[2], c.lodSphere[3], c.lodError});
        if (it == groups.end()) continue;// the group's members are the previous level's
        ++checked;
        CHECK(h.clusters[it->second[0]].level + 1 == c.level);
    }
    CHECK(checked > 0);
}

TEST_CASE("ClusterBuilder: tau 0 selects level 0, a far view selects very few triangles") {
    const TestMesh m = uvSphere(70, 0.15f);
    const Hierarchy h = build(m.input());

    View v;
    v.eye[2] = 3.f;
    v.pixelsPerUnit = 1000.f;
    v.tau = 0.f;
    const auto lod0 = selectClusters(h, v);
    CHECK(lod0.size() == h.lod0Clusters);
    for (const uint32_t c : lod0) CHECK(h.clusters[c].level == 0);

    size_t last = trianglesOf(h, lod0);
    for (const float d : {5.f, 20.f, 80.f, 300.f, 2000.f, 20000.f}) {
        v.eye[2] = d;
        v.tau = 1.f;
        const size_t n = trianglesOf(h, selectClusters(h, v));
        INFO("distance " << d << " triangles " << n);
        CHECK(n <= last);
        last = n;
    }
    CHECK(last <= 64);
    CHECK(last >= 1);
}

TEST_CASE("ClusterBuilder: the tolerance of a small object is a fraction of its size on screen") {
    const TestMesh m = uvSphere(40, 0.15f);
    const Hierarchy h = build(m.input());
    const Welded w(m);
    REQUIRE(h.radius > 1.f);

    // the bounding sphere: the centre of the box, the farthest vertex
    {
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (size_t v = 0; v < m.pos.size() / 3; ++v)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], m.pos[v * 3 + size_t(k)]);
                hi[k] = std::max(hi[k], m.pos[v * 3 + size_t(k)]);
            }
        float far2 = 0.f;
        for (size_t v = 0; v < m.pos.size() / 3; ++v) {
            float d2 = 0.f;
            for (int k = 0; k < 3; ++k) {
                const float d = m.pos[v * 3 + size_t(k)] - 0.5f * (lo[k] + hi[k]);
                d2 += d * d;
            }
            far2 = std::max(far2, d2);
        }
        for (int k = 0; k < 3; ++k) CHECK(h.center[k] == Catch::Approx(0.5f * (lo[k] + hi[k])).margin(1e-5));
        CHECK(h.radius == Catch::Approx(std::sqrt(far2)).epsilon(1e-5));
    }

    // a view in which the mesh's bounding sphere has a radius of `radiusPx` pixels
    const auto viewOf = [&](float radiusPx, float relative, float floorRatio = 0.25f, float tau = 1.f) {
        View v;
        v.pixelsPerUnit = 1000.f;
        v.eye[0] = h.center[0];
        v.eye[1] = h.center[1];
        v.eye[2] = h.center[2] + h.radius + 1000.f * h.radius / radiusPx;
        v.tau = tau;
        v.relativeError = relative;
        v.toleranceFloor = floorRatio;
        return v;
    };

    // tau for a large object, a fraction of the object for a middling one, not less than the floor for a small one
    CHECK(tolerance(h, viewOf(1.f, 0.05f)) == Catch::Approx(0.25f));
    CHECK(tolerance(h, viewOf(8.f, 0.05f)) == Catch::Approx(0.4f).epsilon(1e-4));
    CHECK(tolerance(h, viewOf(20.f, 0.05f)) == Catch::Approx(1.f).epsilon(1e-4));
    CHECK(tolerance(h, viewOf(500.f, 0.05f)) == Catch::Approx(1.f));
    CHECK(tolerance(h, viewOf(1.f, 0.f)) == Catch::Approx(1.f));
    CHECK(tolerance(h, viewOf(1.f, 0.05f, 0.5f, 2.f)) == Catch::Approx(1.f));
    CHECK(tolerance(h, viewOf(1.f, 0.05f, 0.25f, 0.f)) == 0.f);

    for (const float radiusPx : {0.5f, 1.f, 2.f, 4.f}) {
        INFO("object radius " << radiusPx << " px");
        const auto bare = selectClusters(h, viewOf(radiusPx, 0.f));
        const auto fine = selectClusters(h, viewOf(radiusPx, 0.05f));
        // tau alone lets an object this small fall to its coarsest levels; the tolerance does not. The bound is a share
        // of the mesh because at 4 px the cut stops where a level's error is close to tau, and the simplifier's errors
        // differ between toolchains (198 triangles with GCC on Linux, at most 64 with MSVC and MinGW)
        CHECK(trianglesOf(h, bare) <= m.triangles() / 16);
        CHECK(trianglesOf(h, fine) > trianglesOf(h, bare));
        if (radiusPx >= 1.f) CHECK(trianglesOf(h, fine) > 2 * trianglesOf(h, bare));
        CHECK(edgesOfCut(h, w, fine).boundary == 0);
    }

    // a large object is cut by tau alone
    CHECK(selectClusters(h, viewOf(100.f, 0.05f)) == selectClusters(h, viewOf(100.f, 0.f)));
    CHECK(selectClusters(h, viewOf(1000.f, 0.05f)) == selectClusters(h, viewOf(1000.f, 0.f)));

    // a lower floor never draws fewer triangles, whichever it is the cut is closed, and tau 0 is level 0
    size_t last = 0;
    for (const float floorRatio : {1.f, 0.5f, 0.25f, 0.1f, 0.02f}) {
        const auto c = selectClusters(h, viewOf(1.f, 0.05f, floorRatio));
        INFO("floor " << floorRatio);
        CHECK(trianglesOf(h, c) >= last);
        CHECK(edgesOfCut(h, w, c).boundary == 0);
        last = trianglesOf(h, c);
        CHECK(selectClusters(h, viewOf(1.f, 0.05f, floorRatio, 0.f)).size() == h.lod0Clusters);
    }

    // over the views of the closure test, whichever fraction and floor
    for (const float relative : {0.02f, 0.05f, 0.3f})
        for (const float floorRatio : {0.1f, 0.25f, 0.6f})
            for (View v : someViews()) {
                v.relativeError = relative;
                v.toleranceFloor = floorRatio;
                const auto c = selectClusters(h, v);
                const Edges e = edgesOfCut(h, w, c);
                if (e.boundary != 0)
                    FAIL("fraction " << relative << ", floor " << floorRatio << ": " << e.boundary << " open edges in a cut at distance "
                                     << std::sqrt(v.eye[0] * v.eye[0] + v.eye[1] * v.eye[1] + v.eye[2] * v.eye[2]) << ", tau " << v.tau);
            }
}

TEST_CASE("ClusterBuilder: every cut of a closed surface is closed (no cracks), seams and poles included") {
    struct Case {
        const char* name;
        TestMesh mesh;
    };
    std::vector<Case> cases;
    cases.push_back({"sphere with seam and poles", uvSphere(48, 0.15f)});
    cases.push_back({"sphere, seam computed not copied", uvSphere(48, 0.15f, true)});
    cases.push_back({"torus", torus(72, 36)});
    cases.push_back({"cube with hard edges", cube(24)});
    cases.push_back({"sphere as a soup", soupOf(uvSphere(40, 0.15f))});
    const auto views = someViews();

    for (const auto& cs : cases) {
        const Hierarchy h = build(cs.mesh.input());
        const Welded w(cs.mesh);
        Edges base;
        {
            std::vector<uint32_t> all(h.lod0Clusters);
            std::iota(all.begin(), all.end(), 0u);
            base = edgesOfCut(h, w, all);
        }
        INFO(cs.name);
        INFO("levels " << h.levels << " seam vertices " << h.stats.seamVertices);
        REQUIRE(h.levels >= 3);
        // the input itself is closed: the check means something
        REQUIRE(base.boundary == 0);

        size_t worst = 0;
        for (const View& v : views) {
            const auto cut = selectClusters(h, v);
            const Edges e = edgesOfCut(h, w, cut);
            worst = std::max(worst, e.boundary);
            if (e.boundary != 0)
                FAIL(cs.name << ": " << e.boundary << " open edges in a cut at distance "
                             << std::sqrt(v.eye[0] * v.eye[0] + v.eye[1] * v.eye[1] + v.eye[2] * v.eye[2]) << ", tau " << v.tau
                             << " (" << cut.size() << " clusters, " << e.triangles << " triangles)");
        }
        CHECK(worst == 0);
    }
}

TEST_CASE("ClusterBuilder: the cut of an open surface opens no crack inside it") {
    const TestMesh m = grid(150);
    const Hierarchy h = build(m.input());
    const Welded w(m);
    REQUIRE(h.levels >= 3);
    // the vertices on the outline
    std::vector<uint8_t> onBorder(w.ids.size(), 0);
    for (size_t v = 0; v < m.pos.size() / 3; ++v) {
        const float x = m.pos[v * 3], z = m.pos[v * 3 + 2];
        if (x < 1e-5f || x > 1.f - 1e-5f || z < 1e-5f || z > 1.f - 1e-5f) onBorder[w.of[v]] = 1;
    }
    for (const View& v : someViews()) {
        const auto cut = selectClusters(h, v);
        const Edges e = edgesOfCut(h, w, cut);
        for (const auto& [a, b] : e.boundaryEdges) {
            if (!onBorder[a] || !onBorder[b])
                FAIL("an open edge inside the surface at distance "
                     << std::sqrt(v.eye[0] * v.eye[0] + v.eye[1] * v.eye[1] + v.eye[2] * v.eye[2]) << ", tau " << v.tau);
        }
        CHECK(e.nonManifold == 0);
    }
}

TEST_CASE("ClusterBuilder: a tile of grass keeps its blades while they show, and is a handful of triangles once it is not") {
    // 1 200 blades, 9 600 triangles: the size of a real scene's grass tile. The simplifier's own error let a level drop
    // nearly all of them at a few millimetres, and the cut of a tile a hundred pixels wide was four triangles.
    const TestMesh m = grassTile(1200);
    const Hierarchy h = build(m.input());
    REQUIRE(h.levels >= 3);
    std::vector<uint32_t> level0;
    for (uint32_t i = 0; i < h.clusters.size(); ++i)
        if (h.clusters[i].level == 0) level0.push_back(i);
    const double input = areaOfCut(h, m, level0);
    REQUIRE(input > 0.5);

    View v;
    v.pixelsPerUnit = 1000.f;
    v.tau = 1.f;
    v.nearDistance = 0.05f;
    const auto from = [&](float d) {
        const float dir[3] = {0.6f, 0.5f, 0.62f};
        const float len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
        for (int k = 0; k < 3; ++k) v.eye[k] = (k == 1 ? 0.f : 0.5f) + dir[k] / len * d;
    };
    // the tile 200 to 25 pixels across: what is lost is a pixel's worth per group, a few per cent of the blades
    for (const float d : {5.f, 10.f, 20.f, 40.f}) {
        from(d);
        const auto cut = selectClusters(h, v);
        const double kept = areaOfCut(h, m, cut) / input;
        INFO("distance " << d << ": " << trianglesOf(h, cut) << " triangles, " << kept * 100.0 << " % of the blades' area");
        CHECK(kept > 0.9);
    }
    // half a pixel across: a handful of triangles
    from(2000.f);
    const auto far = selectClusters(h, v);
    INFO("far: " << trianglesOf(h, far) << " triangles");
    CHECK(trianglesOf(h, far) <= 64);
}

TEST_CASE("ClusterBuilder: two-faced blades and closed needles keep their area while they show") {
    // Neither has an open edge. The builder took both for solids, and a view drew a patch of two-faced grass blades as
    // 6 of its 432 triangles from a metre off, and nothing at all of the needles from four metres.
    const TestMesh meshes[] = {twoFaced(grassTile(600)), closedNeedles(2000)};
    for (const TestMesh& m : meshes) {
        const Hierarchy h = build(m.input());
        std::vector<uint32_t> level0;
        for (uint32_t i = 0; i < h.clusters.size(); ++i)
            if (h.clusters[i].level == 0) level0.push_back(i);
        const double input = areaOfCut(h, m, level0);

        View v;
        v.pixelsPerUnit = 1000.f;
        v.tau = 1.f;
        v.nearDistance = 0.05f;
        for (const float d : {2.f, 5.f, 10.f, 20.f}) {
            v.eye[0] = v.eye[1] = 0.5f;
            v.eye[2] = 1.f + d;
            const auto cut = selectClusters(h, v);
            const double kept = areaOfCut(h, m, cut) / input;
            INFO(m.triangles() << " triangles, distance " << d << ": " << trianglesOf(h, cut) << " drawn, "
                               << kept * 100.0 << " % of the area");
            CHECK(kept > 0.9);
        }
    }
}

TEST_CASE("ClusterBuilder: finely cut petals and round lids keep their area at every distance") {
    // Too few open edges to count as sheets, and pieces too large to count as loose ones. Simplified as solids, the
    // petals kept 80 % of their area from 12 m and 21 % from 25 m, the domes 81 % from 100 m.
    struct Case {
        const char* name;
        TestMesh m;
        std::vector<float> distances;
    };
    const Case cases[] = {{"petals", petals(45), {3.f, 6.f, 12.f, 25.f, 50.f}},
                          {"domes", domes(24), {6.f, 15.f, 40.f, 100.f, 250.f}}};
    for (const Case& c : cases) {
        const Hierarchy h = build(c.m.input());
        std::vector<uint32_t> level0;
        for (uint32_t i = 0; i < h.clusters.size(); ++i)
            if (h.clusters[i].level == 0) level0.push_back(i);
        const double input = areaOfCut(h, c.m, level0);

        View v;// as the renderer looks at it: 1080 lines, 50 degrees, and its tolerance of small objects
        v.pixelsPerUnit = 1158.f;
        v.relativeError = 0.1f;
        v.toleranceFloor = 0.15f;
        for (const float d : c.distances) {
            for (int k = 0; k < 3; ++k) v.eye[k] = h.center[k];
            v.eye[2] += d;
            const auto cut = selectClusters(h, v);
            const double kept = areaOfCut(h, c.m, cut) / input;
            INFO(c.name << ", distance " << d << ": " << trianglesOf(h, cut) << " of " << c.m.triangles() << " triangles, "
                        << kept * 100.0 << " % of the area");
            CHECK(kept > 0.94);
            if (d >= 25.f) CHECK(trianglesOf(h, cut) < c.m.triangles() / 5);// and it still simplifies
        }
    }
}

TEST_CASE("ClusterBuilder: an open border does not hold back a panel or a terrain tile") {
    // A border that stays where it is loses nothing, and the relief a terrain loses is not lost at its border.
    struct Case {
        const char* name;
        TestMesh m;
        float distance;
    };
    const Case cases[] = {{"panels", panels(24), 40.f}, {"terrain", grid(160), 20.f}};
    for (const Case& c : cases) {
        const Hierarchy h = build(c.m.input());
        View v;
        v.pixelsPerUnit = 1158.f;
        v.relativeError = 0.1f;
        v.toleranceFloor = 0.15f;
        for (int k = 0; k < 3; ++k) v.eye[k] = h.center[k];
        v.eye[2] += c.distance;
        const size_t drawn = trianglesOf(h, selectClusters(h, v));
        INFO(c.name << ": " << drawn << " of " << c.m.triangles() << " triangles");
        CHECK(drawn < c.m.triangles() / 50);
    }
}

TEST_CASE("ClusterBuilder: ground marked as detail stays fine farther away, and the rest does not") {
    const TestMesh m = grid(160);
    std::vector<float> detail(m.pos.size() / 3, 1.f);
    for (size_t v = 0; v < detail.size(); ++v) {
        if (std::abs(m.pos[v * 3] - 0.5f) < 0.03f) detail[v] = 12.f;
    }
    Input marked = m.input();
    marked.detail = detail.data();
    CHECK(contentHash(marked, {}) != contentHash(m.input(), {}));

    const auto drawn = [&](const Hierarchy& h) {// near the marked strip, and far from it
        View v;
        v.pixelsPerUnit = 1158.f;
        for (int k = 0; k < 3; ++k) v.eye[k] = h.center[k];
        v.eye[1] += 8.f;
        std::pair<size_t, size_t> n;
        for (const uint32_t c : selectClusters(h, v)) {
            const Cluster& cluster = h.clusters[c];
            for (uint32_t t = 0; t < cluster.triangleCount; ++t) {
                const uint32_t* id = &h.indices[(size_t(cluster.firstTriangle) + t) * 3];
                const float x = (m.pos[id[0] * 3] + m.pos[id[1] * 3] + m.pos[id[2] * 3]) / 3.f;
                n.first += std::abs(x - 0.5f) < 0.03f;
                n.second += std::abs(x - 0.5f) > 0.3f;
            }
        }
        return n;
    };
    const auto plain = drawn(build(m.input())), fine = drawn(build(marked));
    INFO(plain.first << " " << plain.second << " to " << fine.first << " " << fine.second);
    CHECK(fine.first > 4 * plain.first);
    // The rest is finer only where it is simplified together with that: for its area less than half as fine.
    CHECK(fine.second * 0.06f < 0.5f * fine.first * 0.4f);
}

TEST_CASE("ClusterBuilder: a solid with a few small loose parts still simplifies as a solid") {
    // a sphere with fifty closed needles around it, a few per cent of its surface: the sphere's levels are not held back
    TestMesh m = uvSphere(80, 0.1f);
    const size_t sphere = m.triangles();
    const TestMesh needles = closedNeedles(50);
    const uint32_t base = static_cast<uint32_t>(m.pos.size() / 3);
    m.pos.insert(m.pos.end(), needles.pos.begin(), needles.pos.end());
    m.nrm.insert(m.nrm.end(), needles.nrm.begin(), needles.nrm.end());
    m.uv.insert(m.uv.end(), needles.uv.begin(), needles.uv.end());
    m.col.insert(m.col.end(), needles.col.begin(), needles.col.end());
    for (const uint32_t i : needles.idx) m.idx.push_back(base + i);

    const Hierarchy h = build(m.input());
    View v;
    v.pixelsPerUnit = 1000.f;
    v.tau = 1.f;
    v.nearDistance = 0.05f;
    v.eye[2] = 200.f;// ten pixels across
    const size_t drawn = trianglesOf(h, selectClusters(h, v));
    INFO(drawn << " of " << sphere << " triangles");
    CHECK(drawn < sphere / 20);
}

TEST_CASE("ClusterBuilder: attribute jumps hold while the error is small") {
    {
        // uv seam: no triangle, at any level, spans the jump from u = 0 to u = 1 (away from the poles, where every
        // column's vertex sits at one point and a triangle may use any of them)
        const TestMesh m = uvSphere(64, 0.15f);
        const Hierarchy h = build(m.input());
        float worstSpan = 0.f;
        size_t checked = 0;
        for (const Cluster& c : h.clusters) {
            for (uint32_t t = 0; t < c.triangleCount; ++t) {
                float a = 2.f, b = -1.f, vLo = 2.f, vHi = -1.f;
                for (int k = 0; k < 3; ++k) {
                    const uint32_t v = h.indices[size_t(c.firstTriangle + t) * 3 + size_t(k)];
                    a = std::min(a, m.uv[size_t(v) * 2]);
                    b = std::max(b, m.uv[size_t(v) * 2]);
                    vLo = std::min(vLo, m.uv[size_t(v) * 2 + 1]);
                    vHi = std::max(vHi, m.uv[size_t(v) * 2 + 1]);
                }
                if (vLo < 0.04f || vHi > 0.96f) continue;
                ++checked;
                worstSpan = std::max(worstSpan, b - a);
            }
        }
        INFO("worst u span " << worstSpan << " over " << checked << " triangles");
        CHECK(checked > 1000);
        CHECK(worstSpan < 0.5f);
    }
    {
        // hard edges: a cluster accurate to 2 % of the cube has triangles of one face each
        const TestMesh m = cube(20);
        const Hierarchy h = build(m.input());
        for (const Cluster& c : h.clusters) {
            if (c.lodError > 0.02f * h.extent) continue;
            for (uint32_t t = 0; t < c.triangleCount; ++t) {
                const uint32_t* tri = &h.indices[size_t(c.firstTriangle + t) * 3];
                const float* n0 = &m.nrm[size_t(tri[0]) * 3];
                for (int k = 1; k < 3; ++k) {
                    const float* nk = &m.nrm[size_t(tri[k]) * 3];
                    CHECK(n0[0] * nk[0] + n0[1] * nk[1] + n0[2] * nk[2] > 0.99f);
                }
            }
        }
    }
}

TEST_CASE("ClusterBuilder: a textured sphere a few pixels wide draws about what an untextured one does") {
    // A lat-long mapping stretches the triangles at its poles more the coarser they are, and the builder adds that to a
    // group's error. Capped at a quarter of the group's radius it was above what a view allows a small object at every
    // distance, so no coarse level was ever drawn: most of the sphere's triangles, however far away.
    const TestMesh m = uvSphere(60, 0.15f);
    TestMesh bare = m;
    bare.uv.clear();
    const Hierarchy h = build(m.input()), hb = build(bare.input());

    for (const float radiusPx : {0.5f, 1.7f, 5.f}) {
        // the view the renderer takes: the tolerance of an object is at most a tenth of its radius on screen
        View v;
        v.pixelsPerUnit = 1000.f;
        v.eye[0] = h.center[0];
        v.eye[1] = h.center[1];
        v.eye[2] = h.center[2] + h.radius + 1000.f * h.radius / radiusPx;
        v.relativeError = 0.1f;
        v.toleranceFloor = 0.15f;
        const size_t textured = trianglesOf(h, selectClusters(h, v));
        const size_t untextured = trianglesOf(hb, selectClusters(hb, v));
        INFO("radius " << radiusPx << " px: " << textured << " triangles, " << untextured << " without uvs");
        CHECK(textured <= 4 * untextured);
    }
}

TEST_CASE("ClusterBuilder: the tail ends in a handful of triangles") {
    for (const TestMesh& m : {uvSphere(40, 0.15f), torus(48, 24), cube(16)}) {
        const Hierarchy h = build(m.input());
        std::vector<uint32_t> roots;
        for (uint32_t i = 0; i < h.clusters.size(); ++i)
            if (std::isinf(h.clusters[i].parentError)) roots.push_back(i);
        INFO("levels " << h.levels << " roots " << roots.size() << " seam vertices " << h.stats.seamVertices);
        REQUIRE(roots.size() >= 1);
        size_t tris = 0;
        for (const uint32_t r : roots) tris += h.clusters[r].triangleCount;
        CHECK(tris <= 48);
        CHECK(h.levels >= 4);
    }
}

TEST_CASE("ClusterBuilder: the same input gives the same bytes, on one thread or many") {
    const TestMesh m = uvSphere(64, 0.15f);
    Params serial;
    serial.parallel = false;
    const Hierarchy a = build(m.input());
    const Hierarchy b = build(m.input());
    const Hierarchy c = build(m.input(), serial);
    CHECK(a == b);
    CHECK(a == c);
    CHECK(a.clusters.size() == c.clusters.size());

    // the key tells inputs and parameters apart
    CHECK(contentHash(m.input(), Params{}) == contentHash(m.input(), Params{}));
    Params other;
    other.maxTriangles = 64;
    CHECK(contentHash(m.input(), Params{}) != contentHash(m.input(), other));
    TestMesh moved = m;
    moved.pos[3 * 100] += 0.001f;
    CHECK(contentHash(m.input(), Params{}) != contentHash(moved.input(), Params{}));

    // colours four floats a vertex: the key reads the three build() does, in every block of vertices
    std::vector<float> rgba;
    for (size_t v = 0; v * 3 < m.col.size(); ++v) rgba.insert(rgba.end(), {m.col[3 * v], m.col[3 * v + 1], m.col[3 * v + 2], 1.f});
    REQUIRE(rgba.size() / 4 > 2048);
    const auto keyOf = [&] {
        Input in = m.input();
        in.colors = rgba.data();
        in.colorStride = 4;
        return contentHash(in, Params{});
    };
    const uint64_t strided = keyOf();
    rgba[4 * 2000 + 3] = 0.25f;
    CHECK(keyOf() == strided);
    rgba[4 * 2000 + 2] += 0.001f;
    CHECK(keyOf() != strided);
}

TEST_CASE("ClusterBuilder: level 0 alone, and a mesh that is not worth a hierarchy") {
    const TestMesh m = uvSphere(40, 0.15f);
    Params p;
    p.simplify = false;
    const Hierarchy h = build(m.input(), p);
    CHECK(h.levels == 1);
    CHECK(h.clusters.size() == h.lod0Clusters);
    for (const Cluster& c : h.clusters) {
        CHECK(std::isinf(c.parentError));
        CHECK(c.lodError == 0.f);
    }
    View v;
    v.eye[2] = 100.f;
    v.tau = 1.f;
    CHECK(selectClusters(h, v).size() == h.lod0Clusters);

    TestMesh tiny;
    const uint32_t a = tiny.vertex(0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1), b = tiny.vertex(1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1),
                   c2 = tiny.vertex(0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1);
    tiny.idx = {a, b, c2};
    const Hierarchy t = build(tiny.input());
    CHECK(t.clusters.size() == 1);
    CHECK(t.clusters[0].triangleCount == 1);

    CHECK(build(Input{}).clusters.empty());
}

TEST_CASE("ClusterBuilder: a triangle with an id out of range is dropped, not read") {
    TestMesh m = uvSphere(8, 0.1f);
    const size_t total = m.triangles();
    m.idx[7] = 99999;
    const Hierarchy h = build(m.input());
    CHECK(h.inputTriangles == total - 1);
    CHECK(h.stats.droppedTriangles == 1);
    for (const uint32_t v : h.indices) CHECK(v < m.pos.size() / 3);
}

TEST_CASE("ClusterBuilder: the cache round-trips, and refuses what it did not write") {
    const TestMesh m = uvSphere(48, 0.15f);
    const Hierarchy h = build(m.input());
    const uint64_t key = contentHash(m.input(), Params{});

    const auto bytes = serialize(h, key);
    Hierarchy back;
    REQUIRE(deserialize(bytes.data(), bytes.size(), key, back));
    CHECK(back == h);
    CHECK(back.byteSize() == h.byteSize());
    // what the renderer checks of a hierarchy it read back: its ids are the geometry's vertices
    CHECK(indicesWithin(back, m.pos.size() / 3));
    CHECK_FALSE(indicesWithin(back, 10));
    CHECK(indicesWithin(Hierarchy{}, 0));

    Hierarchy none;
    CHECK_FALSE(deserialize(bytes.data(), bytes.size(), key + 1, none));
    CHECK(none.clusters.empty());
    CHECK_FALSE(deserialize(bytes.data(), bytes.size() - 1, key, none));
    CHECK_FALSE(deserialize(bytes.data(), 10, key, none));
    CHECK_FALSE(deserialize(nullptr, 0, key, none));
    auto flipped = bytes;
    flipped[flipped.size() / 2] ^= 0x40;
    CHECK_FALSE(deserialize(flipped.data(), flipped.size(), key, none));
    auto wrongVersion = bytes;
    wrongVersion[8] ^= 0x01;// the header's builder version word
    CHECK_FALSE(deserialize(wrongVersion.data(), wrongVersion.size(), key, none));

    const auto dir = (std::filesystem::temp_directory_path() / "threepp_cluster_cache_test").string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    Hierarchy miss;
    CHECK_FALSE(load(dir, key, miss));
    REQUIRE(store(dir, key, h));
    Hierarchy hit;
    REQUIRE(load(dir, key, hit));
    CHECK(hit == h);
    CHECK_FALSE(load(dir, key + 7, miss));
    // a file with one byte changed is a miss
    std::ofstream(cacheFile(dir, key), std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(flipped.data()), static_cast<std::streamsize>(flipped.size()));
    CHECK_FALSE(load(dir, key, miss));
    CHECK(miss.clusters.empty());
    REQUIRE(store(dir, key, h));
    // a file cut short is a miss, not a crash
    std::filesystem::resize_file(cacheFile(dir, key), 100, ec);
    CHECK_FALSE(load(dir, key, miss));
    std::filesystem::remove_all(dir, ec);

    CHECK_FALSE(defaultCacheDir().empty());
}

TEST_CASE("ClusterBuilder: the cache directory is kept within its limit, oldest first, and only its own files go") {
    namespace fs = std::filesystem;
    const TestMesh m = uvSphere(24, 0.15f);
    const Hierarchy h = build(m.input());
    const uint64_t size = serialize(h, 0).size();
    const auto dir = (fs::temp_directory_path() / "threepp_cluster_trim_test").string();
    std::error_code ec;
    fs::remove_all(dir, ec);

    // five files, ten minutes apart, the first the oldest
    const auto now = fs::file_time_type::clock::now();
    const auto write = [&](uint64_t key, int minutesAgo) {
        REQUIRE(store(dir, key, h));
        fs::last_write_time(cacheFile(dir, key), now - std::chrono::minutes(minutesAgo), ec);
    };
    for (uint64_t k = 1; k <= 5; ++k) write(0x1111 * k, int(60 - 10 * k));
    // what is not the cache's: a note, a file of the right name without the format's magic, and the temporary of a
    // store that is still running (young)
    {
        std::ofstream(fs::path(dir) / "notes.txt") << "mine";
        std::ofstream(fs::path(dir) / "00000000000000aa.tpcl", std::ios::binary) << std::string(100, 'x');
        std::ofstream(fs::path(dir) / "00000000000000bb.tpcl.1234.tmp", std::ios::binary) << std::string(100, 'x');
    }
    const auto exists = [&](uint64_t key) { return fs::exists(cacheFile(dir, key)); };

    CHECK(trimCache(dir, 0) == 0);                // no limit
    CHECK(trimCache(dir, 100 * size) == 0);       // it fits
    CHECK(trimCache("", size) == 0);
    CHECK(trimCache((fs::path(dir) / "nowhere").string(), size) == 0);
    for (uint64_t k = 1; k <= 5; ++k) CHECK(exists(0x1111 * k));

    // room for two and the 300 bytes that are not ours to delete: the three oldest go
    CHECK(trimCache(dir, 2 * size + 300) == 3 * size);
    CHECK_FALSE(exists(0x1111));
    CHECK_FALSE(exists(0x2222));
    CHECK_FALSE(exists(0x3333));
    CHECK(exists(0x4444));
    CHECK(exists(0x5555));
    CHECK(fs::exists(fs::path(dir) / "notes.txt"));
    CHECK(fs::exists(fs::path(dir) / "00000000000000aa.tpcl"));
    CHECK(fs::exists(fs::path(dir) / "00000000000000bb.tpcl.1234.tmp"));

    // a file that is read is the newest: the older of two goes after it is loaded
    Hierarchy back;
    REQUIRE(load(dir, 0x4444, back));
    CHECK(trimCache(dir, size + 300) == size);
    CHECK(exists(0x4444));
    CHECK_FALSE(exists(0x5555));

    // the file just written stays, though it is the oldest and alone is over the limit
    write(0x6666, 90);
    CHECK(trimCache(dir, 1, 0x6666) == size);
    CHECK(exists(0x6666));
    CHECK_FALSE(exists(0x4444));
    CHECK(fs::exists(fs::path(dir) / "notes.txt"));

    // the leftover of a store that died goes once it is an hour old
    fs::last_write_time(fs::path(dir) / "00000000000000bb.tpcl.1234.tmp", now - std::chrono::hours(2), ec);
    CHECK(trimCache(dir, 1, 0x6666) == 100);
    CHECK_FALSE(fs::exists(fs::path(dir) / "00000000000000bb.tpcl.1234.tmp"));
    fs::remove_all(dir, ec);
}

TEST_CASE("ClusterBuilder: dump a hierarchy", "[.debug]") {
    // per level: clusters, triangles, and the range of the errors going in and out; for reading how a mesh simplifies
    const TestMesh meshes[3] = {uvSphere(80, 0.15f), torus(160, 80), grid(160)};
    for (int variant = 0; variant < 6; ++variant) {
        const TestMesh& m = meshes[variant / 2];
        Input in = m.input();
        if (variant % 2 == 0) in.normals = in.uvs = in.colors = nullptr;
        const Hierarchy h = build(in);
        std::printf("mesh %d %s: levels %u clusters %zu triangles %zu extent %.3f seams %u  %.3f s\n", variant / 2,
                    variant % 2 ? "all attributes" : "positions only", h.levels, h.clusters.size(), h.triangleCount(),
                    double(h.extent), h.stats.seamVertices, h.stats.seconds);
        for (uint32_t l = 0; l < h.levels; ++l) {
            size_t n = 0, tris = 0;
            float lo = 1e30f, hi = 0.f, plo = 1e30f, phi = 0.f, rmax = 0.f;
            for (const Cluster& c : h.clusters) {
                if (c.level != l) continue;
                ++n;
                tris += c.triangleCount;
                lo = std::min(lo, c.lodError);
                hi = std::max(hi, c.lodError);
                if (!std::isinf(c.parentError)) {
                    plo = std::min(plo, c.parentError);
                    phi = std::max(phi, c.parentError);
                }
                rmax = std::max(rmax, c.lodSphere[3]);
            }
            std::printf("  level %2u: %5zu clusters %7zu triangles  lodError %.5f..%.5f  parentError %.5f..%.5f  lodSphere r<=%.3f\n", l, n,
                        tris, double(lo), double(hi), double(plo), double(phi), double(rmax));
        }
    }
}

TEST_CASE("ClusterBuilder: builder speed", "[.bench]") {
    const TestMesh m = uvSphere(500, 0.15f);// 1 M triangles
    for (const bool parallel : {false, true}) {
        Params p;
        p.parallel = parallel;
        const auto t0 = std::chrono::steady_clock::now();
        const Hierarchy h = build(m.input(), p);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s: %zu triangles, %u levels, %zu clusters, %.2f s (prepare %.2f, level 0 %.2f, levels %.2f), %.2f M triangles/s, %.1f MB\n",
                    parallel ? "parallel" : "one thread", m.triangles(), h.levels, h.clusters.size(), s, h.stats.secondsPrepare,
                    h.stats.secondsLevel0, h.stats.secondsLevels, double(m.triangles()) / s / 1e6, double(h.byteSize()) / 1e6);
    }
}
