#include "threepp/utils/ClusterBuilder.hpp"

#include "threepp/utils/ThreadPool.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>
#include <tuple>

#ifdef _WIN32
#include <process.h>
#include <share.h>
#else
#include <unistd.h>
#endif

namespace threepp::cluster {

    namespace {

        constexpr float kInf = std::numeric_limits<float>::infinity();
        constexpr uint32_t kNone = 0xFFFFFFFFu;
        constexpr uint32_t kMulti = 0xFFFFFFFEu;
        constexpr uint32_t kMaxLevels = 48;
        constexpr uint32_t kMaxAttributes = 8;// normal 3 + uv 2 + colour 3

        struct V3 {
            float x = 0.f, y = 0.f, z = 0.f;
        };

        struct Sphere {
            float c[3] = {0.f, 0.f, 0.f};
            float r = 0.f;
        };

        // ── the mesh ─────────────────────────────────────────────────────────────────────────────
        struct Mesh {
            const float* pos = nullptr;
            size_t ps = 3;
            size_t V = 0;
            float extent = 0.f;

            [[nodiscard]] V3 at(uint32_t v) const {
                const float* p = pos + size_t(v) * ps;
                return {p[0], p[1], p[2]};
            }
            [[nodiscard]] bool finite(uint32_t v) const {
                const float* p = pos + size_t(v) * ps;
                return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
            }
        };

        // Bounds of the vertices a run of corners names (centre of the box, radius to the farthest corner).
        Sphere boundsOf(const Mesh& m, const uint32_t* idx, size_t n) {
            float lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
            bool any = false;
            for (size_t i = 0; i < n; ++i) {
                if (!m.finite(idx[i])) continue;
                const float* p = m.pos + size_t(idx[i]) * m.ps;
                for (int k = 0; k < 3; ++k) {
                    lo[k] = std::min(lo[k], p[k]);
                    hi[k] = std::max(hi[k], p[k]);
                }
                any = true;
            }
            Sphere s;
            if (!any) return s;
            for (int k = 0; k < 3; ++k) s.c[k] = 0.5f * (lo[k] + hi[k]);
            float r2 = 0.f;
            for (size_t i = 0; i < n; ++i) {
                if (!m.finite(idx[i])) continue;
                const float* p = m.pos + size_t(idx[i]) * m.ps;
                const float dx = p[0] - s.c[0], dy = p[1] - s.c[1], dz = p[2] - s.c[2];
                r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
            }
            s.r = std::sqrt(r2);
            return s;
        }

        // A sphere holding every member sphere, grown by `grow`.
        Sphere enclose(const std::vector<const Sphere*>& members, float grow) {
            float lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
            for (const Sphere* s : members) {
                for (int k = 0; k < 3; ++k) {
                    lo[k] = std::min(lo[k], s->c[k] - s->r);
                    hi[k] = std::max(hi[k], s->c[k] + s->r);
                }
            }
            Sphere g;
            for (int k = 0; k < 3; ++k) g.c[k] = 0.5f * (lo[k] + hi[k]);
            float r = 0.f;
            for (const Sphere* s : members) {
                const float dx = s->c[0] - g.c[0], dy = s->c[1] - g.c[1], dz = s->c[2] - g.c[2];
                r = std::max(r, std::sqrt(dx * dx + dy * dy + dz * dz) + s->r);
            }
            g.r = r + grow;
            return g;
        }

        struct Node {
            std::vector<uint32_t> idx;// 3 vertex ids per triangle
            Sphere sphere, lodSphere, parentSphere;
            float lodError = 0.f;
            float parentError = kInf;
            uint16_t level = 0;
            double area0 = 0.0;// the area of the input triangles this node stands for (its share of its group's)
            double borderLost = 0.0;// the area its open border has given up since the input (its share of its group's)
        };

        // What the simplifier sees of the vertices.
        struct Attributes {
            uint32_t count = 0;
            int normalAt = -1, uvAt = -1, colorAt = -1;
            std::vector<float> data;// vertexCount x count
            float absWeight[kMaxAttributes] = {};// error (object units) per unit of each attribute
        };

        struct GroupOut {
            std::vector<std::vector<uint32_t>> clusters;
            std::vector<Sphere> spheres;
            std::vector<double> areas;// each cluster's own area
            Sphere sphere;
            float error = 0.f;
            double area0 = 0.0;       // the input area the group stands for
            double borderLost = 0.0;  // the area its open border has given up since the input (Builder::borderLoss)
            size_t trisIn = 0, trisOut = 0;
        };

        // A mesh whose edges are open for at least this share is made of sheets (blades of grass, leaves, single-sided
        // boards), and how much of its surface a level has lost counts as error (Builder::sheets). So does a mesh of
        // sheets that close their own edges (Builder::findClosedSheets): with front and back as triangles of their own,
        // or with at least kLoosePieceAreaShare of its surface in loose pieces of at most kLoosePieceTriangles.
        constexpr double kSheetEdgeShare = 0.25;
        constexpr uint32_t kLoosePieceTriangles = 64;
        constexpr double kLoosePieceAreaShare = 0.5;

        // Any other mesh with an open border (finely cut petals and leaves, lids, panels, a terrain tile): how much of
        // its surface a group may lose at that border before the loss counts as error (Builder::borderLoss). The error of
        // moving a border in by a pixel is a pixel, whether what it bounds is a wall or a petal four pixels wide.
        constexpr double kBorderLossShare = 0.04;

        uint64_t edgeKey(uint32_t a, uint32_t b) { return (uint64_t(std::min(a, b)) << 32) | std::max(a, b); }

        struct Builder {
            const Input& in;
            const Params& p;
            Mesh m;
            std::vector<uint32_t> weld;// vertex -> first vertex at the same position
            std::vector<uint32_t> canon;// vertex -> first vertex at its position with the same attributes
            Attributes attrs;
            std::vector<uint8_t> lock; // per level: positions touched by more than one group
            std::vector<uint32_t> mark;// per level: the group a position belongs to, or kMulti
            std::vector<Node> nodes;
            // The positions the simplifier reads: the mesh's, unless some wedges of one position differ by float noise,
            // then each vertex takes its position's first vertex's, so the simplifier sees one seam, not two borders
            std::vector<float> snapped;
            const float* simPos = nullptr;
            size_t simStride = 3;
            float tiny = 0.f;
            // The mesh is made of sheets or loose pieces (kSheetEdgeShare, findClosedSheets). The simplifier's error is how
            // far a collapse moves the surface off its planes, and a thin sheet collapses along its own length with an
            // error of about its width: a group of blades of grass loses most of them at a few millimetres. So for such a
            // mesh the surface a level has lost against the input counts too, as the radius of a disc of that area: a
            // group drops blades only where what goes is less than about tau squared pixels (the cut's error is its
            // projection).
            bool sheets = false;
            bool openEdges = false;// some edge has one triangle only: the mesh has a border

            Builder(const Input& i, const Params& pr) : in(i), p(pr) {}

            void prepare(std::vector<uint32_t>& tris, Stats& stats);
            void buildWeld(const std::vector<uint32_t>& tris);
            void findClosedSheets(const std::vector<uint32_t>& tris);
            // Groups of about groupSize clusters of nodes [first, first + count): meshoptimizer's partitioner.
            [[nodiscard]] std::vector<std::vector<uint32_t>> partition(size_t first, size_t count) const;
            // The clusters of a triangle list, as the triangles' own indices (idx.size() / 3 of them): meshoptimizer's.
            [[nodiscard]] std::vector<std::vector<uint32_t>> clusterTriangles(const std::vector<uint32_t>& idx) const;
            void level0(const std::vector<uint32_t>& tris);
            void simplifyLevels(Stats& stats);
            [[nodiscard]] GroupOut simplifyGroup(const std::vector<uint32_t>& members) const;

            // The area that simplifying `src` to `dst` took off the group's open border.
            [[nodiscard]] double borderLoss(const std::vector<uint32_t>& src, const std::vector<uint32_t>& dst) const;

            // The world area of a triangle list (3 ids each).
            [[nodiscard]] double areaOf(const uint32_t* idx, size_t n) const {
                double a = 0.0;
                for (size_t t = 0; t + 2 < n; t += 3) {
                    if (!m.finite(idx[t]) || !m.finite(idx[t + 1]) || !m.finite(idx[t + 2])) continue;
                    const V3 p0 = m.at(idx[t]), p1 = m.at(idx[t + 1]), p2 = m.at(idx[t + 2]);
                    const double ux = double(p1.x) - p0.x, uy = double(p1.y) - p0.y, uz = double(p1.z) - p0.z;
                    const double vx = double(p2.x) - p0.x, vy = double(p2.y) - p0.y, vz = double(p2.z) - p0.z;
                    const double cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
                    a += 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
                }
                return a;
            }

            // Add a triangle's world area and uv area to the sums (the ratio is the world length of a uv unit, squared).
            void accumulateAreas(uint32_t a, uint32_t b, uint32_t c, double& world, double& uvArea) const {
                const V3 p0 = m.at(a), p1 = m.at(b), p2 = m.at(c);
                const float ux = p1.x - p0.x, uy = p1.y - p0.y, uz = p1.z - p0.z;
                const float vx = p2.x - p0.x, vy = p2.y - p0.y, vz = p2.z - p0.z;
                const float cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
                const double wa = 0.5 * std::sqrt(double(cx) * cx + double(cy) * cy + double(cz) * cz);
                const float* t0 = attrs.data.data() + size_t(a) * attrs.count + attrs.uvAt;
                const float* t1 = attrs.data.data() + size_t(b) * attrs.count + attrs.uvAt;
                const float* t2 = attrs.data.data() + size_t(c) * attrs.count + attrs.uvAt;
                const double ua = 0.5 * std::abs(double(t1[0] - t0[0]) * double(t2[1] - t0[1]) -
                                                 double(t2[0] - t0[0]) * double(t1[1] - t0[1]));
                if (wa > 0.0 && ua > 1e-20 && std::isfinite(wa) && std::isfinite(ua)) {
                    world += wa;
                    uvArea += ua;
                }
            }
        };

        void Builder::prepare(std::vector<uint32_t>& tris, Stats& stats) {
            m.pos = in.positions;
            m.ps = in.positionStride < 3 ? 3 : in.positionStride;
            m.V = in.vertexCount;

            // triangles: the input's, or a soup; out-of-range ids drop their triangle
            const size_t nIdx = in.indices ? in.indexCount : in.vertexCount;
            tris.clear();
            tris.reserve(nIdx - nIdx % 3);
            for (size_t t = 0; t + 2 < nIdx + 0; t += 3) {
                const uint32_t a = in.indices ? in.indices[t] : uint32_t(t);
                const uint32_t b = in.indices ? in.indices[t + 1] : uint32_t(t + 1);
                const uint32_t c = in.indices ? in.indices[t + 2] : uint32_t(t + 2);
                if (a >= m.V || b >= m.V || c >= m.V) {
                    ++stats.droppedTriangles;
                    continue;
                }
                tris.push_back(a);
                tris.push_back(b);
                tris.push_back(c);
            }
            stats.inputTriangles = static_cast<uint32_t>(tris.size() / 3);

            // the largest box side of the vertices the triangles use
            {
                float lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
                for (const uint32_t v : tris) {
                    if (!m.finite(v)) continue;
                    const float* q = m.pos + size_t(v) * m.ps;
                    for (int k = 0; k < 3; ++k) {
                        lo[k] = std::min(lo[k], q[k]);
                        hi[k] = std::max(hi[k], q[k]);
                    }
                }
                float e = 0.f;
                for (int k = 0; k < 3; ++k)
                    if (hi[k] >= lo[k]) e = std::max(e, hi[k] - lo[k]);
                m.extent = e;
            }
            tiny = std::max(m.extent * 1e-6f, 1e-20f);

            if (!p.simplify || tris.empty()) return;

            buildWeld(tris);
            if (!sheets) findClosedSheets(tris);
            simPos = m.pos;
            simStride = m.ps;
            for (uint32_t v = 0; v < m.V; ++v) {
                const uint32_t c = weld[v];
                if (c != v && std::memcmp(m.pos + size_t(v) * m.ps, m.pos + size_t(c) * m.ps, 3 * sizeof(float)) != 0) {
                    snapped.resize(m.V * 3);
                    for (uint32_t u = 0; u < m.V; ++u) std::memcpy(&snapped[size_t(u) * 3], m.pos + size_t(weld[u]) * m.ps, 3 * sizeof(float));
                    simPos = snapped.data();
                    simStride = 3;
                    break;
                }
            }

            Attributes& a = attrs;
            if (in.normals) {
                a.normalAt = static_cast<int>(a.count);
                a.count += 3;
            }
            if (in.uvs) {
                a.uvAt = static_cast<int>(a.count);
                a.count += 2;
            }
            if (in.colors) {
                a.colorAt = static_cast<int>(a.count);
                a.count += 3;
            }
            a.data.assign(m.V * a.count, 0.f);
            for (size_t v = 0; v < m.V && a.count; ++v) {
                float* d = a.data.data() + v * a.count;
                if (a.normalAt >= 0) {
                    const float* n = in.normals + v * in.normalStride;
                    const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                    if (len > 0.f && std::isfinite(len)) {
                        d[a.normalAt] = n[0] / len;
                        d[a.normalAt + 1] = n[1] / len;
                        d[a.normalAt + 2] = n[2] / len;
                    }
                }
                if (a.uvAt >= 0) {
                    const float* t = in.uvs + v * in.uvStride;
                    d[a.uvAt] = std::isfinite(t[0]) ? t[0] : 0.f;
                    d[a.uvAt + 1] = std::isfinite(t[1]) ? t[1] : 0.f;
                }
                if (a.colorAt >= 0) {
                    const float* c = in.colors + v * in.colorStride;
                    for (int k = 0; k < 3; ++k) d[a.colorAt + k] = std::isfinite(c[k]) ? c[k] : 0.f;
                }
            }

            // the world length of one uv unit, from the area the mesh covers in the world and in uv
            float uvWorld = p.uvWorldPerUnit;
            if (a.uvAt >= 0 && uvWorld <= 0.f) {
                double aw = 0.0, au = 0.0;
                for (size_t t = 0; t + 2 < tris.size(); t += 3) accumulateAreas(tris[t], tris[t + 1], tris[t + 2], aw, au);
                uvWorld = au > 0.0 ? static_cast<float>(std::sqrt(aw / au)) : m.extent;
            }
            if (a.normalAt >= 0)
                for (int k = 0; k < 3; ++k) a.absWeight[a.normalAt + k] = p.normalWeight * m.extent;
            if (a.uvAt >= 0)
                for (int k = 0; k < 2; ++k) a.absWeight[a.uvAt + k] = uvWorld;
            if (a.colorAt >= 0)
                for (int k = 0; k < 3; ++k) a.absWeight[a.colorAt + k] = p.colorWeight * m.extent;

            // Wedges: the vertices at one position that carry the same attributes (to a hair) are one vertex to the
            // simplifier, so a soup, or a mesh whose faces each write their own vertices, is a mesh to it; the ones
            // that differ stay apart, and are the seams, which the simplifier keeps (collapsing a seam only along
            // itself, on both sides at once). Level 0 keeps the input's ids; canon[] is for simplifying only.
            canon.resize(m.V);
            std::iota(canon.begin(), canon.end(), 0u);
            const float cosSame = std::cos(p.mergeNormalDegrees * 3.14159265358979f / 180.f);
            const auto same = [&](uint32_t v, uint32_t c) {
                const float* x = a.data.data() + size_t(v) * a.count;
                const float* y = a.data.data() + size_t(c) * a.count;
                if (a.normalAt >= 0) {
                    const float d = x[a.normalAt] * y[a.normalAt] + x[a.normalAt + 1] * y[a.normalAt + 1] +
                                    x[a.normalAt + 2] * y[a.normalAt + 2];
                    if (d < cosSame) return false;
                }
                if (a.uvAt >= 0 && std::abs(x[a.uvAt] - y[a.uvAt]) + std::abs(x[a.uvAt + 1] - y[a.uvAt + 1]) > p.mergeUv) return false;
                if (a.colorAt >= 0)
                    for (int k = 0; k < 3; ++k)
                        if (std::abs(x[a.colorAt + k] - y[a.colorAt + k]) > p.mergeColor) return false;
                return true;
            };
            {
                // vertices by position id (counting sort, ids ascending inside a position)
                std::vector<uint32_t> start(m.V + 1, 0), order(m.V);
                for (uint32_t v = 0; v < m.V; ++v) ++start[weld[v] + 1];
                for (size_t i = 0; i < m.V; ++i) start[i + 1] += start[i];
                {
                    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
                    for (uint32_t v = 0; v < m.V; ++v) order[fill[weld[v]]++] = v;
                }
                std::vector<uint32_t> reps;
                for (uint32_t pos = 0; pos < m.V; ++pos) {
                    const uint32_t lo = start[pos], hi = start[pos + 1];
                    if (hi - lo < 2) continue;
                    reps.clear();
                    for (uint32_t i = lo; i < hi; ++i) {
                        const uint32_t v = order[i];
                        uint32_t found = kNone;
                        if (a.count) {
                            for (const uint32_t r : reps)
                                if (same(v, r)) {
                                    found = r;
                                    break;
                                }
                        } else if (!reps.empty()) {
                            found = reps[0];
                        }
                        if (found == kNone) reps.push_back(v);
                        else canon[v] = found;
                    }
                    if (reps.size() > 1) stats.seamVertices += hi - lo;
                }
            }
            lock.assign(m.V, 0);
            mark.assign(m.V, kNone);
        }

        // weld[v]: the smallest vertex id at v's position. Exact duplicates first (the simplifier's own notion of a
        // position); then, among the vertices on an open edge only (a seam is one), those within a millionth of the
        // mesh's extent of each other, found by hashing into eight grids shifted by half a cell, so that two points
        // that close share a cell in one of them.
        void Builder::buildWeld(const std::vector<uint32_t>& tris) {
            std::vector<uint32_t> w1(m.V);
            meshopt_generatePositionRemap(w1.data(), m.pos, m.V, m.ps * sizeof(float));
            weld = w1;

            std::vector<uint64_t> keys;
            keys.reserve(tris.size());
            for (size_t t = 0; t + 2 < tris.size(); t += 3) {
                const uint32_t a = w1[tris[t]], b = w1[tris[t + 1]], c = w1[tris[t + 2]];
                const uint32_t e[3][2] = {{a, b}, {b, c}, {c, a}};
                for (const auto& ed : e) {
                    if (ed[0] == ed[1]) continue;
                    keys.push_back(edgeKey(ed[0], ed[1]));
                }
            }
            std::sort(keys.begin(), keys.end());
            std::vector<uint32_t> border;
            std::vector<uint8_t> isBorder(m.V, 0);
            size_t edges = 0, open = 0;// edges by position, and those only one triangle uses
            for (size_t i = 0; i < keys.size();) {
                size_t j = i;
                while (j < keys.size() && keys[j] == keys[i]) ++j;
                ++edges;
                if (j - i == 1) ++open;
                if (j - i != 2) {
                    for (const uint32_t v : {uint32_t(keys[i] >> 32), uint32_t(keys[i] & 0xFFFFFFFFu)}) {
                        if (isBorder[v] || !m.finite(v)) continue;
                        isBorder[v] = 1;
                        border.push_back(v);
                    }
                }
                i = j;
            }
            sheets = edges > 0 && double(open) >= kSheetEdgeShare * double(edges);
            openEdges = open > 0;
            if (border.size() < 2) return;
            std::sort(border.begin(), border.end());

            const size_t B = border.size();
            std::vector<uint32_t> parent(B);
            std::iota(parent.begin(), parent.end(), 0u);
            const auto find = [&](uint32_t x) {
                while (parent[x] != x) {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            };
            const auto unite = [&](uint32_t a, uint32_t b) {
                const uint32_t ra = find(a), rb = find(b);
                if (ra == rb) return;
                if (ra < rb) parent[rb] = ra;
                else parent[ra] = rb;// border is ascending: the smaller index is the smaller vertex id
            };

            const float eps = std::max(m.extent * 1e-6f, 1e-20f);
            const float cs = 4.f * eps;
            float lo[3] = {kInf, kInf, kInf};
            for (const uint32_t v : border) {
                const float* q = m.pos + size_t(v) * m.ps;
                for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], q[k]);
            }
            struct Key {
                uint64_t cell;
                uint32_t i;
            };
            std::vector<Key> ks;
            ks.reserve(B);
            for (int pass = 0; pass < 8; ++pass) {
                const float off[3] = {(pass & 1) ? 0.5f * cs : 0.f, (pass & 2) ? 0.5f * cs : 0.f, (pass & 4) ? 0.5f * cs : 0.f};
                ks.clear();
                for (uint32_t i = 0; i < B; ++i) {
                    const float* q = m.pos + size_t(border[i]) * m.ps;
                    uint64_t cell = 0;
                    for (int k = 0; k < 3; ++k) {
                        const double c = std::floor((double(q[k]) - double(lo[k]) + double(off[k])) / double(cs));
                        cell = (cell << 21) | (static_cast<uint64_t>(std::clamp(c, 0.0, 2097151.0)));
                    }
                    ks.push_back({cell, i});
                }
                std::sort(ks.begin(), ks.end(), [](const Key& a, const Key& b) { return a.cell < b.cell || (a.cell == b.cell && a.i < b.i); });
                for (size_t i = 0; i < ks.size();) {
                    size_t j = i;
                    while (j < ks.size() && ks[j].cell == ks[i].cell) ++j;
                    for (size_t x = i + 1; x < j; ++x) {
                        const V3 px = m.at(border[ks[x].i]);
                        for (size_t y = x > i + 64 ? x - 64 : i; y < x; ++y) {
                            const V3 py = m.at(border[ks[y].i]);
                            const float dx = px.x - py.x, dy = px.y - py.y, dz = px.z - py.z;
                            if (dx * dx + dy * dy + dz * dz <= eps * eps) unite(ks[x].i, ks[y].i);
                        }
                    }
                    i = j;
                }
            }
            std::vector<uint32_t> at(m.V, kNone);
            for (uint32_t i = 0; i < B; ++i) at[border[i]] = i;
            for (uint32_t v = 0; v < m.V; ++v) {
                const uint32_t c1 = w1[v];
                if (at[c1] != kNone) weld[v] = border[find(at[c1])];
            }
        }

        // The sheets an edge count over the triangles does not see. A front and a back written as two triangles on the
        // same three positions close every edge between them, and a flat pair collapses to nothing at no error at all, so
        // here they are one face. And small pieces standing on their own (closed needles, leaves with a thickness) each
        // collapse at an error of their own width, while together they are the surface. Positions are the welded ones.
        void Builder::findClosedSheets(const std::vector<uint32_t>& tris) {
            using Face = std::array<uint32_t, 3>;
            std::vector<Face> faces;
            faces.reserve(tris.size() / 3);
            for (size_t t = 0; t + 2 < tris.size(); t += 3) {
                Face f{weld[tris[t]], weld[tris[t + 1]], weld[tris[t + 2]]};
                std::sort(f.begin(), f.end());
                if (f[0] != f[1] && f[1] != f[2]) faces.push_back(f);
            }
            // each face once: meshoptimizer's hash over the faces, as if they were vertices
            const size_t written = faces.size();
            std::vector<uint32_t> remap(written);
            const size_t unique = meshopt_generateVertexRemap(remap.data(), nullptr, written, faces.data(), written, sizeof(Face));
            if (unique < written) {
                meshopt_remapVertexBuffer(faces.data(), faces.data(), written, sizeof(Face), remap.data());
                faces.resize(unique);
                std::vector<uint64_t> keys;
                keys.reserve(faces.size() * 3);
                for (const Face& f : faces)
                    keys.insert(keys.end(), {edgeKey(f[0], f[1]), edgeKey(f[1], f[2]), edgeKey(f[0], f[2])});
                std::sort(keys.begin(), keys.end());
                size_t edges = 0, open = 0;
                for (size_t i = 0; i < keys.size();) {
                    size_t j = i;
                    while (j < keys.size() && keys[j] == keys[i]) ++j;
                    ++edges;
                    if (j - i == 1) ++open;
                    i = j;
                }
                sheets = edges > 0 && double(open) >= kSheetEdgeShare * double(edges);
                if (sheets) return;
            }

            // the pieces: faces that share a position, through any number of them
            std::vector<uint32_t> parent(m.V);
            std::iota(parent.begin(), parent.end(), 0u);
            const auto find = [&](uint32_t x) {
                while (parent[x] != x) {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            };
            for (const Face& f : faces) {
                const uint32_t root = find(f[0]);
                parent[find(f[1])] = root;
                parent[find(f[2])] = root;
            }
            std::vector<uint32_t> count(m.V, 0);
            for (const Face& f : faces) ++count[find(f[0])];
            double all = 0.0, loose = 0.0;
            for (const Face& f : faces) {
                const double a = areaOf(f.data(), 3);
                all += a;
                if (count[find(f[0])] <= kLoosePieceTriangles) loose += a;
            }
            sheets = all > 0.0 && loose >= kLoosePieceAreaShare * all;
        }

        // meshoptimizer's spatial clusterizer over a triangle list, as the triangles' own indices. Connectivity is by
        // position, so a seam (wedges of one position) does not cut the surface in two for it. min_triangles is half the
        // limit, max_vertices the most it allows, so the triangle limit is the one that bites.
        std::vector<std::vector<uint32_t>> Builder::clusterTriangles(const std::vector<uint32_t>& idx) const {
            const size_t T = idx.size() / 3;
            std::vector<std::vector<uint32_t>> out;
            if (T == 0) return out;
            std::vector<uint32_t> wi(idx.size());
            for (size_t k = 0; k < idx.size(); ++k) wi[k] = weld.empty() ? idx[k] : weld[idx[k]];

            const size_t maxVertices = 255, maxTriangles = p.maxTriangles, minTriangles = std::max<size_t>(1, maxTriangles / 2);
            std::vector<meshopt_Meshlet> ml(meshopt_buildMeshletsBound(wi.size(), maxVertices, minTriangles));
            std::vector<unsigned int> mv(wi.size());
            std::vector<unsigned char> mt(wi.size());
            const size_t stride = m.ps * sizeof(float);
            const size_t n = meshopt_buildMeshletsSpatial(ml.data(), mv.data(), mt.data(), wi.data(), wi.size(), m.pos, m.V, stride,
                                                          maxVertices, minTriangles, maxTriangles, 0.5f);
            ml.resize(n);

            // back to the triangles: by the (welded) vertex triple, the smallest rotation of it (the winding stays)
            struct Key {
                uint32_t a, b, c, t;
            };
            const auto rotate = [](uint32_t a, uint32_t b, uint32_t c, Key& k) {
                const uint32_t r0[3] = {a, b, c}, r1[3] = {b, c, a}, r2[3] = {c, a, b};
                const uint32_t* best = r0;
                if (std::lexicographical_compare(r1, r1 + 3, best, best + 3)) best = r1;
                if (std::lexicographical_compare(r2, r2 + 3, best, best + 3)) best = r2;
                k.a = best[0];
                k.b = best[1];
                k.c = best[2];
            };
            const auto less = [](const Key& x, const Key& y) { return std::tie(x.a, x.b, x.c, x.t) < std::tie(y.a, y.b, y.c, y.t); };
            std::vector<Key> keys(T);
            for (size_t t = 0; t < T; ++t) {
                rotate(wi[3 * t], wi[3 * t + 1], wi[3 * t + 2], keys[t]);
                keys[t].t = static_cast<uint32_t>(t);
            }
            std::sort(keys.begin(), keys.end(), less);
            std::vector<uint8_t> used(T, 0);
            out.reserve(n + 1);
            for (const meshopt_Meshlet& mlt : ml) {
                std::vector<uint32_t> ids;
                ids.reserve(mlt.triangle_count);
                for (unsigned int j = 0; j < mlt.triangle_count; ++j) {
                    const unsigned char* tri = &mt[size_t(mlt.triangle_offset) + 3 * size_t(j)];
                    Key probe{};
                    rotate(mv[mlt.vertex_offset + tri[0]], mv[mlt.vertex_offset + tri[1]], mv[mlt.vertex_offset + tri[2]], probe);
                    probe.t = 0;
                    auto it = std::lower_bound(keys.begin(), keys.end(), probe, less);
                    while (it != keys.end() && it->a == probe.a && it->b == probe.b && it->c == probe.c && used[it->t]) ++it;
                    if (it == keys.end() || it->a != probe.a || it->b != probe.b || it->c != probe.c) continue;
                    used[it->t] = 1;
                    ids.push_back(it->t);
                }
                if (ids.empty()) continue;
                std::sort(ids.begin(), ids.end());
                out.push_back(std::move(ids));
            }
            // a triangle no cluster took (it should not happen) is not lost: it goes into clusters of its own
            std::vector<uint32_t> rest;
            for (size_t t = 0; t < T; ++t)
                if (!used[t]) rest.push_back(static_cast<uint32_t>(t));
            for (size_t i = 0; i < rest.size(); i += maxTriangles)
                out.emplace_back(rest.begin() + static_cast<std::ptrdiff_t>(i),
                                 rest.begin() + static_cast<std::ptrdiff_t>(std::min(rest.size(), i + maxTriangles)));
            return out;
        }

        // meshoptimizer's groups of about groupSize clusters: the clusters that share vertices, then the near ones.
        std::vector<std::vector<uint32_t>> Builder::partition(size_t first, size_t count) const {
            std::vector<uint32_t> indices, counts(count);
            size_t total = 0;
            for (size_t i = 0; i < count; ++i) total += nodes[first + i].idx.size();
            indices.reserve(total);
            for (size_t i = 0; i < count; ++i) {
                const auto& idx = nodes[first + i].idx;
                counts[i] = static_cast<uint32_t>(idx.size());
                for (const uint32_t v : idx) indices.push_back(weld[v]);
            }
            std::vector<uint32_t> dest(count);
            const size_t parts = meshopt_partitionClusters(dest.data(), indices.data(), total, counts.data(), count, m.pos, m.V,
                                                           m.ps * sizeof(float), p.groupSize);
            std::vector<std::vector<uint32_t>> groups(parts);
            for (size_t i = 0; i < count; ++i) groups[dest[i]].push_back(static_cast<uint32_t>(first + i));
            std::vector<std::vector<uint32_t>> out;
            out.reserve(parts);
            for (auto& g : groups) {
                if (g.empty()) continue;
                std::sort(g.begin(), g.end());
                out.push_back(std::move(g));
            }
            std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
            return out;
        }

        void Builder::level0(const std::vector<uint32_t>& tris) {
            const auto leaves = clusterTriangles(tris);
            nodes.reserve(leaves.size() * 2 + 8);
            for (const auto& ids : leaves) {
                Node nd;
                nd.idx.reserve(ids.size() * 3);
                for (const uint32_t t : ids) {
                    nd.idx.push_back(tris[size_t(t) * 3]);
                    nd.idx.push_back(tris[size_t(t) * 3 + 1]);
                    nd.idx.push_back(tris[size_t(t) * 3 + 2]);
                }
                nd.sphere = boundsOf(m, nd.idx.data(), nd.idx.size());
                nd.lodSphere = nd.parentSphere = nd.sphere;
                nd.level = 0;
                nd.area0 = areaOf(nd.idx.data(), nd.idx.size());
                nodes.push_back(std::move(nd));
            }
        }

        // Summed over the group's connected pieces, how far each one's area vector (the sum of its triangles' normals times
        // their areas) moved. That vector depends on a surface's border alone, so smoothing the relief inside a surface,
        // which takes area off a terrain or a rock and nothing off the screen, counts as no loss, and neither does anything
        // a closed surface does. Piece by piece, or the petals on two sides of a flower would cancel.
        double Builder::borderLoss(const std::vector<uint32_t>& src, const std::vector<uint32_t>& dst) const {
            std::vector<uint32_t> positions;
            positions.reserve(src.size());
            for (const uint32_t v : src) positions.push_back(weld[v]);
            std::sort(positions.begin(), positions.end());
            positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
            const auto local = [&](uint32_t v) {
                return static_cast<uint32_t>(std::lower_bound(positions.begin(), positions.end(), weld[v]) - positions.begin());
            };

            std::vector<uint32_t> parent(positions.size());
            std::iota(parent.begin(), parent.end(), 0u);
            const auto find = [&](uint32_t x) {
                while (parent[x] != x) {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            };
            for (size_t t = 0; t + 2 < src.size(); t += 3) {
                const uint32_t root = find(local(src[t]));
                parent[find(local(src[t + 1]))] = root;
                parent[find(local(src[t + 2]))] = root;
            }

            // dst's corners are among src's, so each of its triangles has its piece
            std::vector<std::array<double, 3>> moved(positions.size(), {0.0, 0.0, 0.0});
            const auto add = [&](const std::vector<uint32_t>& list, double sign) {
                for (size_t t = 0; t + 2 < list.size(); t += 3) {
                    if (!m.finite(list[t]) || !m.finite(list[t + 1]) || !m.finite(list[t + 2])) continue;
                    const V3 p0 = m.at(list[t]), p1 = m.at(list[t + 1]), p2 = m.at(list[t + 2]);
                    const double ux = double(p1.x) - p0.x, uy = double(p1.y) - p0.y, uz = double(p1.z) - p0.z;
                    const double vx = double(p2.x) - p0.x, vy = double(p2.y) - p0.y, vz = double(p2.z) - p0.z;
                    auto& a = moved[find(local(list[t]))];
                    a[0] += sign * 0.5 * (uy * vz - uz * vy);
                    a[1] += sign * 0.5 * (uz * vx - ux * vz);
                    a[2] += sign * 0.5 * (ux * vy - uy * vx);
                }
            };
            add(src, 1.0);
            add(dst, -1.0);
            double lost = 0.0;
            for (const auto& a : moved) lost += std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            return lost;
        }

        // One group: merge the members, simplify to half with the locks as they stand, cut the rest into clusters.
        GroupOut Builder::simplifyGroup(const std::vector<uint32_t>& members) const {
            GroupOut out;
            std::vector<uint32_t> src;
            {
                size_t n = 0;
                for (const uint32_t mi : members) n += nodes[mi].idx.size();
                src.reserve(n);
                for (const uint32_t mi : members) src.insert(src.end(), nodes[mi].idx.begin(), nodes[mi].idx.end());
            }
            out.trisIn = src.size() / 3;
            float detail = 1.f;
            if (in.detail) {
                for (const uint32_t v : src) detail = std::max(detail, in.detail[v]);
            }
            for (uint32_t& v : src) v = canon[v];

            // the extent the simplifier will scale by (its box of the vertices in use): attribute weights are
            // relative to it
            float lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
            for (const uint32_t v : src) {
                if (!m.finite(v)) continue;
                const float* q = m.pos + size_t(v) * m.ps;
                for (int k = 0; k < 3; ++k) {
                    lo[k] = std::min(lo[k], q[k]);
                    hi[k] = std::max(hi[k], q[k]);
                }
            }
            float scale = 0.f;
            for (int k = 0; k < 3; ++k)
                if (hi[k] >= lo[k]) scale = std::max(scale, hi[k] - lo[k]);
            if (!(scale > 0.f)) scale = 1.f;
            // the world length of a uv unit over this group (a uv error is the distance the pattern moves)
            float wpu = attrs.uvAt >= 0 ? attrs.absWeight[attrs.uvAt] : 0.f;
            if (attrs.uvAt >= 0) {
                double aw = 0.0, au = 0.0;
                for (size_t t = 0; t + 2 < src.size(); t += 3) accumulateAreas(src[t], src[t + 1], src[t + 2], aw, au);
                if (aw > 0.0 && au > 0.0) wpu = static_cast<float>(std::sqrt(aw / au));
            }
            float weights[kMaxAttributes] = {};
            for (uint32_t k = 0; k < attrs.count; ++k) weights[k] = attrs.absWeight[k] / scale;
            if (attrs.uvAt >= 0) weights[attrs.uvAt] = weights[attrs.uvAt + 1] = wpu / scale;

            const size_t target = 3 * std::max<size_t>(1, out.trisIn / 2);
            std::vector<uint32_t> dst(src.size());
            float err = 0.f;
            const unsigned int options = meshopt_SimplifySparse | meshopt_SimplifyErrorAbsolute;
            const size_t n = meshopt_simplifyWithAttributes(
                    dst.data(), src.data(), src.size(), simPos, m.V, simStride * sizeof(float),
                    attrs.count ? attrs.data.data() : nullptr, attrs.count * sizeof(float), weights, attrs.count,
                    lock.data(), target, 1e9f, options, &err);
            dst.resize(n - n % 3);
            out.trisOut = dst.size() / 3;
            if (!std::isfinite(err)) err = 0.f;

            // The group's sphere must hold the spheres of the groups that produced its members (their lodSphere,
            // which holds the cluster's own bounds), not just the members' own bounds: only then does the error
            // projected through this sphere never fall below the members' (the distance to a larger sphere is shorter),
            // and the clusters a view selects are one cut, not an overlap and a hole.
            float maxChild = 0.f;
            std::vector<const Sphere*> spheres;
            spheres.reserve(members.size());
            for (const uint32_t mi : members) {
                maxChild = std::max(maxChild, nodes[mi].lodError);
                spheres.push_back(&nodes[mi].lodSphere);
            }

            // The simplifier's attribute error is an estimate, and where a uv mapping jumps a poor one (the quadric is
            // not the distance between the two sides). Measure what a renderer would see: a triangle whose uv edge, in
            // world units, is much longer than the edge itself spans a jump, and the texture is smeared by the
            // difference. A smear can only be as visible as the patch it is in: capped at a fraction of the group's
            // own radius (Params::attributeErrorCap), so it holds a level back only while the group is large on screen.
            if (attrs.uvAt >= 0 && wpu > 0.f) {
                const float tinyArea = 1e-12f * scale * scale;
                // the worst stretch among the triangles of a list: a uv edge in world units beyond twice the edge
                const auto stretchOf = [&](const std::vector<uint32_t>& list) {
                    float worst = 0.f;
                    for (size_t t = 0; t + 2 < list.size(); t += 3) {
                        const V3 q[3] = {m.at(list[t]), m.at(list[t + 1]), m.at(list[t + 2])};
                        const float ux = q[1].x - q[0].x, uy = q[1].y - q[0].y, uz = q[1].z - q[0].z;
                        const float vx = q[2].x - q[0].x, vy = q[2].y - q[0].y, vz = q[2].z - q[0].z;
                        const float cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
                        if (0.5f * std::sqrt(cx * cx + cy * cy + cz * cz) <= tinyArea) continue;
                        for (int e = 0; e < 3; ++e) {
                            const uint32_t va = list[t + size_t(e)], vb = list[t + size_t((e + 1) % 3)];
                            const float* ta = attrs.data.data() + size_t(va) * attrs.count + attrs.uvAt;
                            const float* tb = attrs.data.data() + size_t(vb) * attrs.count + attrs.uvAt;
                            const float uvLen = std::sqrt((ta[0] - tb[0]) * (ta[0] - tb[0]) + (ta[1] - tb[1]) * (ta[1] - tb[1]));
                            const V3 &a = q[e], &b = q[(e + 1) % 3];
                            const float worldLen = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
                            worst = std::max(worst, uvLen * wpu - 2.f * worldLen);
                        }
                    }
                    return worst;
                };
                // only the stretch this step adds counts: a mapping that is singular to begin with (the pole of a
                // lat-long sphere) stretches its triangles already, and that is not this step's doing
                const float added = std::max(0.f, stretchOf(dst) - stretchOf(src));
                err = std::max(err, std::min(added, p.attributeErrorCap * enclose(spheres, 0.f).r));
            }

            // the surface lost against the input, for a mesh of sheets (Builder::sheets): the radius of a disc of that area
            for (const uint32_t mi : members) out.area0 += nodes[mi].area0;
            const double kept = areaOf(dst.data(), dst.size());
            if (sheets && out.area0 > kept) {
                const float lost = static_cast<float>(std::sqrt((out.area0 - kept) / 3.14159265358979));
                if (std::isfinite(lost)) err = std::max(err, lost);
            }
            // the same of what an open border has lost, once that is a share of the group anyone could see
            if (!sheets && openEdges) {
                for (const uint32_t mi : members) out.borderLost += nodes[mi].borderLost;
                out.borderLost += borderLoss(src, dst);
                if (out.borderLost > kBorderLossShare * out.area0) {
                    const float lost = static_cast<float>(std::sqrt(out.borderLost / 3.14159265358979));
                    if (std::isfinite(lost)) err = std::max(err, lost);
                }
            }

            if (std::isfinite(detail)) err *= detail;

            out.error = std::max(std::max(err, maxChild), tiny);
            out.sphere = enclose(spheres, out.error);

            if (!dst.empty()) {
                const auto leaves = clusterTriangles(dst);
                out.clusters.reserve(leaves.size());
                out.spheres.reserve(leaves.size());
                for (const auto& ids : leaves) {
                    std::vector<uint32_t> idx;
                    idx.reserve(ids.size() * 3);
                    for (const uint32_t t : ids) {
                        idx.push_back(dst[size_t(t) * 3]);
                        idx.push_back(dst[size_t(t) * 3 + 1]);
                        idx.push_back(dst[size_t(t) * 3 + 2]);
                    }
                    out.spheres.push_back(boundsOf(m, idx.data(), idx.size()));
                    out.areas.push_back(areaOf(idx.data(), idx.size()));
                    out.clusters.push_back(std::move(idx));
                }
            }
            return out;
        }

        void Builder::simplifyLevels(Stats& stats) {
            size_t levelFirst = 0;
            size_t levelCount = nodes.size();
            uint32_t levels = 1;

            while (levels < kMaxLevels) {
                size_t trisIn = 0;
                for (size_t i = 0; i < levelCount; ++i) trisIn += nodes[levelFirst + i].idx.size() / 3;
                if (levelCount == 1 && trisIn <= p.tailTriangles) break;

                // the groups: about groupSize clusters side by side; a lone cluster is the tail
                std::vector<std::vector<uint32_t>> groups;
                if (levelCount == 1) groups.push_back({static_cast<uint32_t>(levelFirst)});
                else groups = partition(levelFirst, levelCount);

                // locks: positions touched by more than one group (the borders between groups stay as they are, so
                // neighbours at different levels still meet)
                std::fill(mark.begin(), mark.end(), kNone);
                for (uint32_t g = 0; g < groups.size(); ++g) {
                    for (const uint32_t mi : groups[g]) {
                        for (const uint32_t v : nodes[mi].idx) {
                            uint32_t& mk = mark[weld[v]];
                            if (mk == kNone) mk = g;
                            else if (mk != g) mk = kMulti;
                        }
                    }
                }
                for (size_t v = 0; v < m.V; ++v)
                    lock[v] = static_cast<uint8_t>(mark[weld[v]] == kMulti ? meshopt_SimplifyVertex_Lock : 0);
                {
                    // the share of the positions the groups hold that are locked
                    std::vector<uint32_t> stamp(m.V, kNone);
                    size_t held = 0, locked = 0;
                    for (uint32_t g = 0; g < groups.size(); ++g)
                        for (const uint32_t mi : groups[g])
                            for (const uint32_t v : nodes[mi].idx) {
                                const uint32_t pos = weld[v];
                                if (stamp[pos] == g) continue;
                                stamp[pos] = g;
                                ++held;
                                if (mark[pos] == kMulti) ++locked;
                            }
                    stats.lockedShare.push_back(held ? float(double(locked) / double(held)) : 0.f);
                }

                std::vector<GroupOut> outs(groups.size());
                const auto work = [&](int g) { outs[size_t(g)] = simplifyGroup(groups[size_t(g)]); };
                if (p.parallel && groups.size() > 1)
                    ThreadPool::shared().parallelFor(0, static_cast<int>(groups.size()), work, 1);
                else
                    for (size_t g = 0; g < groups.size(); ++g) work(static_cast<int>(g));

                size_t next = 0, trisOut = 0;
                for (const auto& o : outs) {
                    next += o.clusters.size();
                    trisOut += o.trisOut;
                }
                const bool reduced = double(trisOut) <= 0.95 * double(trisIn) && trisOut > 0;
                if (!(levelCount > 1 ? (next < levelCount && reduced) : reduced)) break;// nothing more to gain: these are the roots

                // commit: every member learns its group's error and bounds, the new clusters their producer's
                const size_t firstNew = nodes.size();
                for (size_t g = 0; g < groups.size(); ++g) {
                    const GroupOut& o = outs[g];
                    for (const uint32_t mi : groups[g]) {
                        nodes[mi].parentError = o.error;
                        nodes[mi].parentSphere = o.sphere;
                    }
                    // the group's input area, and what its border has lost, go to its clusters in proportion to their own
                    double ownTotal = 0.0;
                    for (const double a : o.areas) ownTotal += a;
                    for (size_t c = 0; c < o.clusters.size(); ++c) {
                        Node nd;
                        nd.idx = o.clusters[c];
                        nd.sphere = o.spheres[c];
                        nd.lodSphere = nd.parentSphere = o.sphere;
                        nd.lodError = o.error;
                        nd.level = static_cast<uint16_t>(levels);
                        const double share = ownTotal > 0.0 ? o.areas[c] / ownTotal : 1.0 / double(o.clusters.size());
                        nd.area0 = o.area0 * share;
                        nd.borderLost = o.borderLost * share;
                        nodes.push_back(std::move(nd));
                    }
                }
                levelFirst = firstNew;
                levelCount = nodes.size() - firstNew;
                ++levels;
            }
            stats.levels = levels;
        }

        // ── hashing, bytes ───────────────────────────────────────────────────────────────────────
        // The cache key and the file's checksum, over every byte a cache hit reads: the xxHash64 construction, four
        // lanes of eight bytes at a time.
        constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ull, kPrime2 = 0xC2B2AE3D27D4EB4Full,
                           kPrime3 = 0x165667B19E3779F9ull, kPrime4 = 0x85EBCA77C2B2AE63ull,
                           kPrime5 = 0x27D4EB2F165667C5ull;

        uint64_t read64(const uint8_t* p) {
            uint64_t v;
            std::memcpy(&v, p, 8);
            return v;
        }
        uint64_t hashRound(uint64_t lane, uint64_t v) { return std::rotl(lane + v * kPrime2, 31) * kPrime1; }

        uint64_t hash64(const void* data, size_t n, uint64_t seed) {
            const auto* p = static_cast<const uint8_t*>(data);
            size_t left = n;
            uint64_t h = seed + kPrime5;
            if (left >= 32) {
                uint64_t a = seed + kPrime1 + kPrime2, b = seed + kPrime2, c = seed, d = seed - kPrime1;
                for (; left >= 32; left -= 32, p += 32) {
                    a = hashRound(a, read64(p));
                    b = hashRound(b, read64(p + 8));
                    c = hashRound(c, read64(p + 16));
                    d = hashRound(d, read64(p + 24));
                }
                h = std::rotl(a, 1) + std::rotl(b, 7) + std::rotl(c, 12) + std::rotl(d, 18);
                for (const uint64_t lane : {a, b, c, d}) h = (h ^ hashRound(0, lane)) * kPrime1 + kPrime4;
            }
            h += n;
            for (; left >= 8; left -= 8, p += 8) h = std::rotl(h ^ hashRound(0, read64(p)), 27) * kPrime1 + kPrime4;
            if (left >= 4) {
                uint32_t v;
                std::memcpy(&v, p, 4);
                h = std::rotl(h ^ (v * kPrime1), 23) * kPrime2 + kPrime3;
                left -= 4;
                p += 4;
            }
            for (; left > 0; --left, ++p) h = std::rotl(h ^ (*p * kPrime5), 11) * kPrime1;
            h = (h ^ (h >> 33)) * kPrime2;
            h = (h ^ (h >> 29)) * kPrime3;
            return h ^ (h >> 32);
        }

        // blocks one after the other, each seeded with the hash so far
        struct Hasher {
            uint64_t h = 0;
            void bytes(const void* data, size_t n) { h = hash64(data, n, h); }
            template<class T>
            void value(const T& v) { bytes(&v, sizeof(T)); }
        };

        struct FileHeader {
            char magic[4];
            uint32_t format;
            uint32_t builder;
            uint32_t levels;
            uint64_t key;
            uint64_t checksum;
            uint32_t clusterCount;
            uint32_t indexCount;
            uint32_t lod0Clusters;
            uint32_t inputTriangles;
            float extent;
            float radius;
            float center[3];
            uint32_t pad;
        };
        static_assert(sizeof(FileHeader) == 72, "cluster file header layout");
        // 3: the checksum is hash64's (the key changed with it)
        constexpr uint32_t kFileFormat = 3;

        uint64_t checksumOf(const Hierarchy& h) {
            Hasher sum;
            sum.bytes(h.clusters.data(), h.clusters.size() * sizeof(Cluster));
            sum.bytes(h.indices.data(), h.indices.size() * sizeof(uint32_t));
            return sum.h;
        }

        // this builder's file for `key`, and `size` bytes long as its counts say
        bool acceptHeader(const FileHeader& fh, uint64_t key, uint64_t size) {
            return std::memcmp(fh.magic, "TPCL", 4) == 0 && fh.format == kFileFormat && fh.builder == kBuilderVersion &&
                   fh.key == key &&
                   size == sizeof(FileHeader) + uint64_t(fh.clusterCount) * sizeof(Cluster) +
                                   uint64_t(fh.indexCount) * sizeof(uint32_t);
        }

        // fills the rest of `h`, which holds the file's two arrays, if they are the ones written
        bool acceptArrays(const FileHeader& fh, Hierarchy& h) {
            if (checksumOf(h) != fh.checksum) return false;
            for (const Cluster& c : h.clusters)
                if ((size_t(c.firstTriangle) + c.triangleCount) * 3 > h.indices.size()) return false;
            h.levels = fh.levels;
            h.lod0Clusters = fh.lod0Clusters;
            h.inputTriangles = fh.inputTriangles;
            h.extent = fh.extent;
            h.radius = fh.radius;
            std::memcpy(h.center, fh.center, 12);
            h.stats.inputTriangles = fh.inputTriangles;
            h.stats.levels = fh.levels;
            return true;
        }

        std::string envString(const char* name) {
            const char* value = std::getenv(name);
            return value ? value : "";
        }

    }// namespace

    bool Hierarchy::operator==(const Hierarchy& o) const {
        return levels == o.levels && lod0Clusters == o.lod0Clusters && inputTriangles == o.inputTriangles &&
               clusters.size() == o.clusters.size() && indices == o.indices &&
               (clusters.empty() || std::memcmp(clusters.data(), o.clusters.data(), clusters.size() * sizeof(Cluster)) == 0);
    }

    Hierarchy build(const Input& in, const Params& paramsIn) {
        const auto t0 = std::chrono::steady_clock::now();
        Params params = paramsIn;
        params.maxTriangles = std::clamp<uint32_t>(params.maxTriangles, 4u, 128u);// the cluster expand pass has 128 lanes
        params.groupSize = std::max<uint32_t>(params.groupSize, 2u);

        Hierarchy h;
        if (!in.positions || in.vertexCount == 0) return h;

        const auto since = [](std::chrono::steady_clock::time_point a) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        };
        Builder b(in, params);
        std::vector<uint32_t> tris;
        auto t1 = std::chrono::steady_clock::now();
        b.prepare(tris, h.stats);
        h.stats.secondsPrepare = since(t1);
        h.inputTriangles = h.stats.inputTriangles;
        h.extent = b.m.extent;
        if (!tris.empty()) {
            const Sphere bounds = boundsOf(b.m, tris.data(), tris.size());
            std::memcpy(h.center, bounds.c, 12);
            h.radius = bounds.r;
        }
        if (tris.empty()) return h;

        t1 = std::chrono::steady_clock::now();
        b.level0(tris);
        h.stats.secondsLevel0 = since(t1);
        h.lod0Clusters = static_cast<uint32_t>(b.nodes.size());
        h.stats.levels = 1;
        t1 = std::chrono::steady_clock::now();
        if (params.simplify) b.simplifyLevels(h.stats);
        h.stats.secondsLevels = since(t1);

        size_t total = 0;
        for (const Node& n : b.nodes) total += n.idx.size();
        h.clusters.reserve(b.nodes.size());
        h.indices.reserve(total);
        uint32_t maxLevel = 0;
        for (const Node& n : b.nodes) {
            Cluster c{};
            std::memcpy(c.sphere, n.sphere.c, 12);
            c.sphere[3] = n.sphere.r;
            std::memcpy(c.lodSphere, n.lodSphere.c, 12);
            c.lodSphere[3] = n.lodSphere.r;
            const Sphere& ps = n.parentError == kInf ? n.lodSphere : n.parentSphere;
            std::memcpy(c.parentSphere, ps.c, 12);
            c.parentSphere[3] = ps.r;
            c.lodError = n.lodError;
            c.parentError = n.parentError;
            c.firstTriangle = static_cast<uint32_t>(h.indices.size() / 3);
            c.triangleCount = static_cast<uint16_t>(n.idx.size() / 3);
            c.level = n.level;
            maxLevel = std::max<uint32_t>(maxLevel, n.level);
            h.clusters.push_back(c);
            h.indices.insert(h.indices.end(), n.idx.begin(), n.idx.end());
        }
        h.levels = maxLevel + 1;
        h.stats.levels = h.levels;
        h.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return h;
    }

    uint64_t contentHash(const Input& in, const Params& params) {
        Hasher h;
        h.value(kBuilderVersion);
        h.value(static_cast<uint64_t>(in.vertexCount));
        h.value(static_cast<uint64_t>(in.indices ? in.indexCount : 0));
        h.value(static_cast<uint8_t>(in.indices != nullptr));
        const auto stream = [&](const float* data, size_t stride, size_t width) {
            const uint8_t present = data != nullptr;
            h.value(present);
            if (!present) return;
            h.value(static_cast<uint64_t>(stride));
            if (stride == width) {
                h.bytes(data, in.vertexCount * width * sizeof(float));
                return;
            }
            // strided: what build() reads of each vertex, gathered a block at a time
            constexpr size_t kBlock = 1024;
            float block[kBlock * 3];
            for (size_t first = 0; first < in.vertexCount; first += kBlock) {
                const size_t n = std::min(kBlock, in.vertexCount - first);
                for (size_t v = 0; v < n; ++v)
                    std::memcpy(block + v * width, data + (first + v) * stride, width * sizeof(float));
                h.bytes(block, n * width * sizeof(float));
            }
        };
        stream(in.positions, in.positionStride < 3 ? 3 : in.positionStride, 3);
        if (params.simplify) {
            stream(in.normals, in.normalStride, 3);
            stream(in.uvs, in.uvStride, 2);
            stream(in.colors, in.colorStride, 3);
            if (in.detail) stream(in.detail, 1, 1);
        }
        if (in.indices) h.bytes(in.indices, in.indexCount * sizeof(uint32_t));
        h.value(params.maxTriangles);
        h.value(params.groupSize);
        h.value(params.tailTriangles);
        h.value(static_cast<uint8_t>(params.simplify));
        h.value(params.uvWorldPerUnit);
        h.value(params.normalWeight);
        h.value(params.colorWeight);
        h.value(params.attributeErrorCap);
        h.value(params.mergeNormalDegrees);
        h.value(params.mergeUv);
        h.value(params.mergeColor);
        return h.h;
    }

    std::vector<uint8_t> serialize(const Hierarchy& hier, uint64_t key) {
        FileHeader fh{};
        std::memcpy(fh.magic, "TPCL", 4);
        fh.format = kFileFormat;
        fh.builder = kBuilderVersion;
        fh.levels = hier.levels;
        fh.key = key;
        fh.clusterCount = static_cast<uint32_t>(hier.clusters.size());
        fh.indexCount = static_cast<uint32_t>(hier.indices.size());
        fh.lod0Clusters = hier.lod0Clusters;
        fh.inputTriangles = hier.inputTriangles;
        fh.extent = hier.extent;
        fh.radius = hier.radius;
        std::memcpy(fh.center, hier.center, 12);
        fh.checksum = checksumOf(hier);
        const size_t cb = hier.clusters.size() * sizeof(Cluster), ib = hier.indices.size() * sizeof(uint32_t);
        std::vector<uint8_t> out(sizeof(FileHeader) + cb + ib);
        std::memcpy(out.data(), &fh, sizeof(FileHeader));
        if (cb) std::memcpy(out.data() + sizeof(FileHeader), hier.clusters.data(), cb);
        if (ib) std::memcpy(out.data() + sizeof(FileHeader) + cb, hier.indices.data(), ib);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t size, uint64_t key, Hierarchy& out) {
        out = Hierarchy{};
        if (!data || size < sizeof(FileHeader)) return false;
        FileHeader fh;
        std::memcpy(&fh, data, sizeof(FileHeader));
        if (!acceptHeader(fh, key, size)) return false;
        Hierarchy h;
        h.clusters.resize(fh.clusterCount);
        h.indices.resize(fh.indexCount);
        const size_t cb = h.clusters.size() * sizeof(Cluster), ib = h.indices.size() * sizeof(uint32_t);
        if (cb) std::memcpy(h.clusters.data(), data + sizeof(FileHeader), cb);
        if (ib) std::memcpy(h.indices.data(), data + sizeof(FileHeader) + cb, ib);
        if (!acceptArrays(fh, h)) return false;
        out = std::move(h);
        return true;
    }

    std::string cacheFile(const std::string& dir, uint64_t key) {
        char name[40];
        std::snprintf(name, sizeof(name), "%016llx.tpcl", static_cast<unsigned long long>(key));
        return (std::filesystem::path(dir) / name).string();
    }

    bool load(const std::string& dir, uint64_t key, Hierarchy& out) {
        out = Hierarchy{};
        const std::string path = cacheFile(dir, key);
        std::error_code ec;
        const std::uintmax_t size = std::filesystem::file_size(path, ec);
        if (ec || size < sizeof(FileHeader)) return false;
        {
            // stdio, not std::ifstream (MSVC's reads at a quarter of the speed), and straight into the hierarchy's
            // arrays, with no copy of the file in between
#ifdef _WIN32
            std::FILE* raw = _fsopen(path.c_str(), "rb", _SH_DENYNO);
#else
            std::FILE* raw = std::fopen(path.c_str(), "rb");
#endif
            const std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(raw, &std::fclose);
            if (!f) return false;
            const auto read = [&](void* to, size_t n) { return n == 0 || std::fread(to, 1, n, f.get()) == n; };
            FileHeader fh;
            if (!read(&fh, sizeof(FileHeader)) || !acceptHeader(fh, key, size)) return false;
            Hierarchy h;
            h.clusters.resize(fh.clusterCount);
            h.indices.resize(fh.indexCount);
            if (!read(h.clusters.data(), h.clusters.size() * sizeof(Cluster)) ||
                !read(h.indices.data(), h.indices.size() * sizeof(uint32_t)) || !acceptArrays(fh, h))
                return false;
            out = std::move(h);
        }
        // in use: the last file trimCache() deletes (a read-only cache just keeps its old time)
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
        return true;
    }

    bool store(const std::string& dir, uint64_t key, const Hierarchy& h) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;
        const std::string path = cacheFile(dir, key);
        // named by process and thread: two processes writing one hierarchy at once do not share a temporary
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        const std::string tmp = path + "." + std::to_string(pid) + "." +
                                std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return false;
            const auto bytes = serialize(h, key);
            f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!f) {
                f.close();
                std::filesystem::remove(tmp, ec);
                return false;
            }
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        return true;
    }

    bool indicesWithin(const Hierarchy& h, size_t vertexCount) {
        for (const uint32_t v : h.indices)
            if (v >= vertexCount) return false;
        return true;
    }

    namespace {
        // <16 hex digits>.tpcl as cacheFile() writes it, or that name with ".<anything>.tmp" after it (store()'s
        // temporary); `temporary` says which.
        bool isCacheName(const std::string& n, bool& temporary) {
            temporary = false;
            if (n.size() < 21) return false;
            for (size_t i = 0; i < 16; ++i) {
                const char c = n[i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
            }
            if (n.compare(16, 5, ".tpcl") != 0) return false;
            if (n.size() == 21) return true;
            if (n[21] == '.' && n.size() > 25 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
                temporary = true;
                return true;
            }
            return false;
        }

        bool beginsWithMagic(const std::filesystem::path& p) {
            std::ifstream f(p, std::ios::binary);
            char magic[4] = {};
            return f.read(magic, 4) && std::memcmp(magic, "TPCL", 4) == 0;
        }
    }// namespace

    uint64_t trimCache(const std::string& dir, uint64_t maxBytes, uint64_t keepKey) {
        namespace fs = std::filesystem;
        if (dir.empty() || maxBytes == 0) return 0;
        struct Entry {
            fs::path path;
            uint64_t size;
            fs::file_time_type time;
            bool temporary;
        };
        std::vector<Entry> files;
        uint64_t total = 0;
        std::error_code ec;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            bool temporary = false;
            if (!isCacheName(it->path().filename().string(), temporary)) continue;
            std::error_code e1, e2, e3;
            if (!it->is_regular_file(e1) || e1) continue;
            const uint64_t size = it->file_size(e2);
            const fs::file_time_type time = it->last_write_time(e3);
            if (e2 || e3) continue;
            files.push_back({it->path(), size, time, temporary});
            total += size;
        }
        if (total <= maxBytes) return 0;
        std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) {
            return a.time != b.time ? a.time < b.time : a.path < b.path;
        });
        const std::string keep = keepKey != 0 ? fs::path(cacheFile(dir, keepKey)).filename().string() : std::string();
        const auto now = fs::file_time_type::clock::now();
        uint64_t freed = 0;
        for (const Entry& f : files) {
            if (total <= maxBytes) break;
            if (!keep.empty() && f.path.filename().string() == keep) continue;
            if (f.temporary ? now - f.time < std::chrono::hours(1) : !beginsWithMagic(f.path)) continue;
            std::error_code rm;
            if (fs::remove(f.path, rm) && !rm) {
                total -= f.size;
                freed += f.size;
            }
        }
        return freed;
    }

    std::string defaultCacheDir() {
        std::filesystem::path base;
        if (const std::string v = envString("LOCALAPPDATA"); !v.empty()) {
            base = std::filesystem::path(v) / "threepp" / "clusters";
        } else if (const std::string x = envString("XDG_CACHE_HOME"); !x.empty()) {
            base = std::filesystem::path(x) / "threepp" / "clusters";
        } else if (const std::string home = envString("HOME"); !home.empty()) {
            base = std::filesystem::path(home) / ".cache" / "threepp" / "clusters";
        } else {
            std::error_code ec;
            base = std::filesystem::temp_directory_path(ec) / "threepp_clusters";
        }
        return base.string();
    }

    float projectedError(float error, const float sphere[4], const View& view) {
        if (!(error < kInf)) return kInf;
        if (!(error > 0.f)) return 0.f;
        if (view.orthographic) return error * view.pixelsPerUnit;
        const float dx = view.eye[0] - sphere[0], dy = view.eye[1] - sphere[1], dz = view.eye[2] - sphere[2];
        const float d = std::max(std::sqrt(dx * dx + dy * dy + dz * dz) - sphere[3], view.nearDistance);
        return error * view.pixelsPerUnit / d;
    }

    float tolerance(const Hierarchy& h, const View& view) {
        if (!(view.relativeError > 0.f) || !(h.radius > 0.f) || !(view.tau > 0.f)) return view.tau;
        float rPx = h.radius * view.pixelsPerUnit;
        if (!view.orthographic) {
            const float dx = view.eye[0] - h.center[0], dy = view.eye[1] - h.center[1], dz = view.eye[2] - h.center[2];
            rPx /= std::max(std::sqrt(dx * dx + dy * dy + dz * dz) - h.radius, view.nearDistance);
        }
        return std::clamp(view.relativeError * rPx, std::clamp(view.toleranceFloor, 0.f, 1.f) * view.tau, view.tau);
    }

    std::vector<uint32_t> selectClusters(const Hierarchy& h, const View& view) {
        std::vector<uint32_t> out;
        const float tau = tolerance(h, view);
        for (uint32_t i = 0; i < h.clusters.size(); ++i) {
            const Cluster& c = h.clusters[i];
            if (projectedError(c.parentError, c.parentSphere, view) > tau && projectedError(c.lodError, c.lodSphere, view) <= tau)
                out.push_back(i);
        }
        return out;
    }

}// namespace threepp::cluster
