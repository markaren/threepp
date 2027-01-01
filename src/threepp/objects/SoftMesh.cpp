#include "threepp/objects/SoftMesh.hpp"

#include "SoftMeshCutter.hpp"
#include "SoftMeshModel.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

using namespace threepp;
using namespace threepp::softmesh;

namespace {

    constexpr float       kLongestStep   = 0.1f;// s: what one step() may ask for
    constexpr std::size_t kMostQueued    = 64;  // steps kept for a mesh nobody draws
    constexpr float       kLeastFill     = 0.15f;// of a cell the surface only just touches, or its nodes weigh nothing
    constexpr float       kPi            = 3.14159265358979f;

    // ── small vectors: the solver's inner loops are written on these ─────────────────────────────────────────────

    struct V3 {
        float x = 0.f, y = 0.f, z = 0.f;
    };
    V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
    V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
    V3& operator+=(V3& a, V3 b) { return a = a + b; }
    float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    V3    cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
    float length(V3 a) { return std::sqrt(dot(a, a)); }
    V3    xyz(const F4& v) { return {v.x, v.y, v.z}; }
    F4    f4(V3 v, float w = 0.f) { return {v.x, v.y, v.z, w}; }
    V3    v3(const float* p) { return {p[0], p[1], p[2]}; }
    V3    v3(const Vector3& p) { return {p.x, p.y, p.z}; }
    void  put(float* o, const Vector3& v) { o[0] = v.x; o[1] = v.y; o[2] = v.z; }

    // Three columns.
    struct M3 {
        V3 c[3];
    };
    V3 operator*(const M3& m, V3 v) { return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z; }

    V3 quatRotate(const F4& q, V3 v) {
        const V3 u = xyz(q), t = cross(u, v) * 2.f;
        return v + t * q.w + cross(u, t);
    }
    F4 quatMul(const F4& a, const F4& b) {
        const V3 v = xyz(b) * a.w + xyz(a) * b.w + cross(xyz(a), xyz(b));
        return {v.x, v.y, v.z, a.w * b.w - dot(xyz(a), xyz(b))};
    }
    F4 quatUnit(const F4& q) {
        const float l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        return {q.x / l, q.y / l, q.z / l, q.w / l};
    }

    // A pose between the two a frame moves through.
    struct Pose {
        F4 r[3];
        [[nodiscard]] V3 point(V3 p) const {
            return {r[0].x * p.x + r[0].y * p.y + r[0].z * p.z + r[0].w,
                    r[1].x * p.x + r[1].y * p.y + r[1].z * p.z + r[1].w,
                    r[2].x * p.x + r[2].y * p.y + r[2].z * p.z + r[2].w};
        }
        [[nodiscard]] V3 direction(V3 p) const {
            return {r[0].x * p.x + r[0].y * p.y + r[0].z * p.z,
                    r[1].x * p.x + r[1].y * p.y + r[1].z * p.z,
                    r[2].x * p.x + r[2].y * p.y + r[2].z * p.z};
        }
        [[nodiscard]] V3 local(V3 p) const {
            const V3 d{p.x - r[0].w, p.y - r[1].w, p.z - r[2].w};
            return {r[0].x * d.x + r[1].x * d.y + r[2].x * d.z,
                    r[0].y * d.x + r[1].y * d.y + r[2].y * d.z,
                    r[0].z * d.x + r[1].z * d.y + r[2].z * d.z};
        }
    };
    Pose between(const FrameMove& m, float s) {
        Pose p;
        for (int i = 0; i < 3; ++i) {
            p.r[i] = {m.from[i].x + (m.to[i].x - m.from[i].x) * s, m.from[i].y + (m.to[i].y - m.from[i].y) * s,
                      m.from[i].z + (m.to[i].z - m.from[i].z) * s, m.from[i].w + (m.to[i].w - m.from[i].w) * s};
        }
        return p;
    }

    void rowsOf(const Matrix4& m, F4 (&r)[3]) {
        const auto& e = m.elements;// column major
        for (int i = 0; i < 3; ++i) r[i] = {e[i], e[4 + i], e[8 + i], e[12 + i]};
    }

    template<class Fn>
    void each(std::size_t n, Fn&& fn) {
        // The loops below are a few hundred nanoseconds an item at most: not worth waking the pool for a small body.
        if (n < 512) {
            for (std::size_t i = 0; i < n; ++i) fn(static_cast<int>(i));
        } else {
            ThreadPool::shared().parallelFor(0, static_cast<int>(n), fn, 128);
        }
    }

    // ── building the cage ────────────────────────────────────────────────────────────────────────────────────────

    // Triangle against an axis-aligned cube (Akenine-Moller 2001): the triangle relative to the cube's centre.
    bool touches(V3 a, V3 b, V3 c, float half) {
        const auto out = [half](float p, float q, float s) {
            return std::min({p, q, s}) > half || std::max({p, q, s}) < -half;
        };
        if (out(a.x, b.x, c.x) || out(a.y, b.y, c.y) || out(a.z, b.z, c.z)) return false;
        const V3 e[3] = {b - a, c - b, a - c};
        const V3 n    = cross(e[0], e[1]);
        if (std::abs(dot(n, a)) > half * (std::abs(n.x) + std::abs(n.y) + std::abs(n.z))) return false;
        for (const V3& d : e) {
            for (const V3 axis : {V3{0.f, -d.z, d.y}, V3{d.z, 0.f, -d.x}, V3{-d.y, d.x, 0.f}}) {
                const float p = dot(axis, a), q = dot(axis, b), s = dot(axis, c);
                const float r = half * (std::abs(axis.x) + std::abs(axis.y) + std::abs(axis.z));
                if (std::min({p, q, s}) > r || std::max({p, q, s}) < -r) return false;
            }
        }
        return true;
    }

    // Squared distance from p to a triangle (Ericson 2005).
    float distanceSq(V3 p, V3 a, V3 b, V3 c) {
        const V3    ab = b - a, ac = c - a, ap = p - a;
        const float d1 = dot(ab, ap), d2 = dot(ac, ap);
        const auto  to = [p](V3 q) { return dot(p - q, p - q); };
        if (d1 <= 0.f && d2 <= 0.f) return to(a);
        const V3    bp = p - b;
        const float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0.f && d4 <= d3) return to(b);
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return to(a + ab * (d1 / (d1 - d3)));
        const V3    cp = p - c;
        const float d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0.f && d5 <= d6) return to(c);
        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return to(a + ac * (d2 / (d2 - d6)));
        const float va = d3 * d6 - d5 * d4;
        if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f)
            return to(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
        const float k = 1.f / (va + vb + vc);
        return to(a + ab * (vb * k) + ac * (vc * k));
    }

    // The solid angle a triangle fills as seen from p (van Oosterom and Strackee 1983), over 4 pi.
    float turns(V3 p, V3 a, V3 b, V3 c) {
        a = a - p; b = b - p; c = c - p;
        const float la = length(a), lb = length(b), lc = length(c);
        return std::atan2(dot(a, cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb) / (2.f * kPi);
    }

    struct Triangle {
        V3 a, b, c;
    };

    // A corner of a cell, x fastest, and how much of what is at `q` in it is that corner's.
    std::uint32_t cornerOf(const SoftMesh::Impl& m, std::uint32_t cell, int k) {
        const U4& c = m.cells[std::size_t(cell) * 2 + (k > 3 ? 1 : 0)];
        return (k & 3) == 0 ? c.x : (k & 3) == 1 ? c.y : (k & 3) == 2 ? c.z : c.w;
    }
    float shareOf(const F4& q, int k) {
        return ((k & 1) ? q.x : 1.f - q.x) * ((k & 2) ? q.y : 1.f - q.y) * ((k & 4) ? q.z : 1.f - q.z);
    }

    struct Ball {
        V3    centre;
        float radius;
    };

    // Balls that fill a part to within a tenth of a cell of its outer skin, the fewest a greedy choice finds, and points
    // on what is thinner than that: a fin, an edge, all of a hollow body. What the surface closes in, a throat behind a shut
    // mouth or the root of a fin, is not skin that anything can touch, and is filled. None is wider than `widest`: a thick
    // body meets others all over its skin, not at its middle.
    std::vector<Ball> fill(const std::vector<Triangle>& triangles, V3 lo, V3 hi, float cell, float widest, bool hollow) {

        const V3    size = hi - lo;
        const float room = (size.x + cell) * (size.y + cell) * (size.z + cell);
        const float h    = std::max(cell / 6.f, std::cbrt(room / 2e5f)), slack = std::max(0.1f * cell, 0.75f * h);
        const V3    origin = lo - V3{1.5f * h, 1.5f * h, 1.5f * h};
        const int   nx = static_cast<int>(size.x / h) + 4, ny = static_cast<int>(size.y / h) + 4, nz = static_cast<int>(size.z / h) + 4;
        const auto  at = [&](int x, int y, int z) { return x + nx * (y + ny * z); };
        const auto  middle = [&](int x, int y, int z) { return origin + V3{(x + 0.5f) * h, (y + 0.5f) * h, (z + 0.5f) * h}; };
        const auto  index = [&](float v, float from, int n) { return std::clamp(static_cast<int>(std::floor((v - from) / h)), 0, n - 1); };

        enum : std::uint8_t { kInside, kSurface, kOutside };
        std::vector<std::uint8_t> kind(std::size_t(nx) * ny * nz, kInside);
        for (const auto& t : triangles) {
            const int x0 = index(std::min({t.a.x, t.b.x, t.c.x}), origin.x, nx), x1 = index(std::max({t.a.x, t.b.x, t.c.x}), origin.x, nx);
            const int y0 = index(std::min({t.a.y, t.b.y, t.c.y}), origin.y, ny), y1 = index(std::max({t.a.y, t.b.y, t.c.y}), origin.y, ny);
            const int z0 = index(std::min({t.a.z, t.b.z, t.c.z}), origin.z, nz), z1 = index(std::max({t.a.z, t.b.z, t.c.z}), origin.z, nz);
            for (int z = z0; z <= z1; ++z)
                for (int y = y0; y <= y1; ++y)
                    for (int x = x0; x <= x1; ++x) {
                        const V3 c = middle(x, y, z);
                        if (touches(t.a - c, t.b - c, t.c - c, 0.5f * h)) kind[at(x, y, z)] = kSurface;
                    }
        }
        std::vector<int> open{0};// a corner: there is a layer of nothing all round
        kind[0] = kOutside;
        while (!open.empty()) {
            const int c = open.back(), x = c % nx, y = (c / nx) % ny, z = c / (nx * ny);
            open.pop_back();
            const auto visit = [&](int i, int j, int k) {
                if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz || kind[at(i, j, k)] != kInside) return;
                kind[at(i, j, k)] = kOutside;
                open.push_back(at(i, j, k));
            };
            visit(x - 1, y, z); visit(x + 1, y, z); visit(x, y - 1, z); visit(x, y + 1, z); visit(x, y, z - 1); visit(x, y, z + 1);
        }
        // Next to the open: 0 for no, or for a place that is open itself.
        std::vector<std::uint8_t> skin(kind.size(), 0);
        for (int z = 1; z + 1 < nz; ++z)
            for (int y = 1; y + 1 < ny; ++y)
                for (int x = 1; x + 1 < nx; ++x) {
                    if (kind[at(x, y, z)] == kOutside) continue;
                    for (int k = 0; k < 27 && !skin[at(x, y, z)]; ++k) skin[at(x, y, z)] = kind[at(x + k % 3 - 1, y + k / 3 % 3 - 1, z + k / 9 - 1)] == kOutside;
                }

        // The skin, a point in each of the small cubes it goes through.
        std::vector<V3>           points;
        std::vector<std::uint8_t> taken(kind.size(), 0);
        for (const auto& t : triangles) {
            const V3  e = t.b - t.a, f = t.c - t.a;
            const int n = std::max(1, static_cast<int>(std::ceil(std::sqrt(std::max({dot(e, e), dot(f, f), dot(f - e, f - e)})) / h)));
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j <= n - i; ++j) {
                    const V3   p = t.a + e * (static_cast<float>(i) / n) + f * (static_cast<float>(j) / n);
                    const auto c = at(index(p.x, origin.x, nx), index(p.y, origin.y, ny), index(p.z, origin.z, nz));
                    if (!skin[c] || taken[c]) continue;
                    taken[c] = 1;
                    points.push_back(p);
                }
        }

        std::vector<Ball>         out;
        std::vector<std::uint8_t> covered(points.size(), 0);
        if (!hollow) {
            // The largest ball round every place inside, and of those only the ones no neighbour's holds.
            std::vector<int> inside;
            for (int c = 0; c < static_cast<int>(kind.size()); ++c) {
                if (kind[c] == kInside || (kind[c] == kSurface && !skin[c])) inside.push_back(c);
            }
            std::vector<float> radius(kind.size(), 0.f);
            const auto centre = [&](int c) { return middle(c % nx, (c / nx) % ny, c / (nx * ny)); };
            each(inside.size(), [&](int i) {
                const V3 p    = centre(inside[i]);
                float    best = std::numeric_limits<float>::max();
                for (const V3& q : points) best = std::min(best, dot(p - q, p - q));
                radius[inside[i]] = std::sqrt(best);
            });
            std::vector<Ball> some;
            for (const int c : inside) {
                bool held = false;
                for (int k = 0; k < 27 && !held; ++k) {
                    const int  dx = k % 3 - 1, dy = k / 3 % 3 - 1, dz = k / 9 - 1;
                    const auto o  = c + at(dx, dy, dz);
                    held = k != 13 && radius[o] >= radius[c] + 0.9f * h * std::sqrt(static_cast<float>(dx * dx + dy * dy + dz * dz));
                }
                // The deepest there may be are a layer of their own: any of those does.
                const bool deep = radius[c] > widest - h;
                if ((!held || deep) && radius[c] > slack && radius[c] <= widest) some.push_back({centre(c), radius[c]});
            }
            // Each time the one that reaches the most skin no other has reached yet.
            std::vector<std::vector<std::uint32_t>> reach(some.size());
            each(some.size(), [&](int i) {
                const float far = some[i].radius + slack;
                for (std::size_t q = 0; q < points.size(); ++q) {
                    const V3 d = points[q] - some[i].centre;
                    if (dot(d, d) < far * far) reach[i].push_back(static_cast<std::uint32_t>(q));
                }
            });
            const std::size_t least = std::max<std::size_t>(3, points.size() / 400);
            for (;;) {
                std::size_t best = 0, most = 0;
                for (std::size_t i = 0; i < some.size(); ++i) {
                    if (reach[i].size() <= most) continue;
                    std::erase_if(reach[i], [&](std::uint32_t q) { return covered[q] != 0; });
                    if (reach[i].size() > most) most = reach[i].size(), best = i;
                }
                if (most < least) break;
                for (const auto q : reach[best]) covered[q] = 1;
                out.push_back({some[best].centre, some[best].radius + 0.5f * slack});
            }
        }
        const float apart = 0.5f * cell;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (covered[i]) continue;
            for (std::size_t q = i; q < points.size(); ++q) {
                const V3 d = points[q] - points[i];
                if (dot(d, d) < apart * apart) covered[q] = 1;
            }
            out.push_back({points[i], 0.5f * slack});
        }
        return out;
    }

    // One part's cells, nodes and tetrahedra, appended to the model, and its vertices bound to them.
    void addPart(SoftMesh::Impl& m, const std::vector<V3>& position, const std::vector<std::uint32_t>& vertices,
                 const std::vector<Triangle>& triangles, int cellsAlong, bool hollow, bool alone) {

        V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        for (const auto v : vertices) {
            const V3 p = position[v];
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        const float longest = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-6f});
        const float h       = longest / static_cast<float>(std::clamp(cellsAlong, 1, 256));
        // A plane of nodes through the middle in each direction, so that even a body two cells thick has some inside it.
        const auto half = [h](float extent) { return std::max(1, static_cast<int>(std::ceil(0.5f * extent / h - 1e-3f))); };
        const int  hx = half(hi.x - lo.x), hy = half(hi.y - lo.y), hz = half(hi.z - lo.z);
        const int  nx = 2 * hx, ny = 2 * hy, nz = 2 * hz;
        const V3   mid    = (lo + hi) * 0.5f;
        const V3   origin = mid - V3{hx * h, hy * h, hz * h};
        const auto cellAt = [&](int x, int y, int z) { return x + nx * (y + ny * z); };
        const auto nodeAt = [&](int x, int y, int z) { return x + (nx + 1) * (y + (ny + 1) * z); };
        const auto clampTo = [](int v, int n) { return std::clamp(v, 0, n - 1); };

        enum : std::uint8_t { kInside, kSurface, kOutside };
        std::vector<std::uint8_t> kind(std::size_t(nx) * ny * nz, kInside);
        // Taken a hair smaller here: a face that lies in a plane between cells belongs to the cells on its inside.
        const auto inward = [mid](V3 p) { return mid + (p - mid) * 0.999f; };
        for (const auto& whole : triangles) {
            const Triangle t{inward(whole.a), inward(whole.b), inward(whole.c)};
            const auto from = [&](float a, float b, float c, float o, int n) { return clampTo(int(std::floor((std::min({a, b, c}) - o) / h)), n); };
            const auto to   = [&](float a, float b, float c, float o, int n) { return clampTo(int(std::floor((std::max({a, b, c}) - o) / h)), n); };
            const int  x0 = from(t.a.x, t.b.x, t.c.x, origin.x, nx), x1 = to(t.a.x, t.b.x, t.c.x, origin.x, nx);
            const int  y0 = from(t.a.y, t.b.y, t.c.y, origin.y, ny), y1 = to(t.a.y, t.b.y, t.c.y, origin.y, ny);
            const int  z0 = from(t.a.z, t.b.z, t.c.z, origin.z, nz), z1 = to(t.a.z, t.b.z, t.c.z, origin.z, nz);
            for (int z = z0; z <= z1; ++z)
                for (int y = y0; y <= y1; ++y)
                    for (int x = x0; x <= x1; ++x) {
                        auto& k = kind[cellAt(x, y, z)];
                        if (k == kSurface) continue;
                        const V3 c = origin + V3{(x + 0.5f) * h, (y + 0.5f) * h, (z + 0.5f) * h};
                        if (touches(t.a - c, t.b - c, t.c - c, 0.5f * h)) k = kSurface;
                    }
        }
        const auto cellOf = [&](V3 at) {
            const V3 p = inward(at);
            return std::array<int, 3>{clampTo(int(std::floor((p.x - origin.x) / h)), nx),
                                      clampTo(int(std::floor((p.y - origin.y) / h)), ny),
                                      clampTo(int(std::floor((p.z - origin.z) / h)), nz)};
        };
        for (const auto v : vertices) {
            const auto c = cellOf(position[v]);
            kind[cellAt(c[0], c[1], c[2])] = kSurface;
        }
        // What is reached from outside without crossing the surface is outside. A hollow body keeps its surface only.
        std::vector<int> open;
        const auto visit = [&](int x, int y, int z) {
            if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) return;
            const int c = cellAt(x, y, z);
            if (kind[c] != kInside) return;
            kind[c] = kOutside;
            open.push_back(c);
        };
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                    if (hollow || x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1) visit(x, y, z);
        while (!open.empty()) {
            const int c = open.back();
            open.pop_back();
            const int x = c % nx, y = (c / nx) % ny, z = c / (nx * ny);
            visit(x - 1, y, z); visit(x + 1, y, z); visit(x, y - 1, z);
            visit(x, y + 1, z); visit(x, y, z - 1); visit(x, y, z + 1);
        }

        // Nodes.
        const auto       part      = static_cast<float>(m.parts.size());
        const auto       firstNode = static_cast<std::uint32_t>(m.rest.size());
        std::vector<int> nodeId(std::size_t(nx + 1) * (ny + 1) * (nz + 1), -1), cellId(kind.size(), -1);
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    if (kind[cellAt(x, y, z)] == kOutside) continue;
                    std::uint32_t corner[8];
                    for (int k = 0; k < 8; ++k) {
                        const int i = x + (k & 1), j = y + ((k >> 1) & 1), l = z + (k >> 2);
                        int&      id = nodeId[nodeAt(i, j, l)];
                        if (id < 0) {
                            id = static_cast<int>(m.rest.size());
                            m.rest.push_back(f4(origin + V3{i * h, j * h, l * h}, part));
                        }
                        corner[k] = static_cast<std::uint32_t>(id);
                    }
                    cellId[cellAt(x, y, z)] = static_cast<int>(m.cells.size() / 2);
                    m.cells.push_back({corner[0], corner[1], corner[2], corner[3]});
                    m.cells.push_back({corner[4], corner[5], corner[6], corner[7]});
                }
        const auto nodes = m.rest.size() - firstNode;
        m.parts.push_back({firstNode, static_cast<std::uint32_t>(nodes), std::bit_cast<std::uint32_t>(h), static_cast<std::uint32_t>(m.balls.size())});

        // How far outside the surface each node lies.
        m.info.resize(m.rest.size(), {0.f, 0.f, 0.f, -1.f});
        if (!hollow) {
            ThreadPool::shared().parallelFor(0, static_cast<int>(nodes), [&](int i) {
                const V3 p      = xyz(m.rest[firstNode + i]);
                float    best   = std::numeric_limits<float>::max(), around = 0.f;
                for (const auto& t : triangles) {
                    best = std::min(best, distanceSq(p, t.a, t.b, t.c));
                    around += turns(p, t.a, t.b, t.c);
                }
                m.info[firstNode + i].z = std::sqrt(best) * (std::abs(around) > 0.5f ? -1.f : 1.f);
            }, 8);
        }

        // Tetrahedra: five a cell, mirrored from cell to cell so that the faces between them match.
        constexpr int kEven[5][4] = {{0, 3, 5, 6}, {1, 0, 3, 5}, {2, 0, 3, 6}, {4, 0, 5, 6}, {7, 3, 5, 6}};
        constexpr int kOdd[5][4]  = {{1, 2, 4, 7}, {0, 1, 2, 4}, {3, 2, 1, 7}, {5, 4, 7, 1}, {6, 7, 4, 2}};
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    const int cid = cellId[cellAt(x, y, z)];
                    if (cid < 0) continue;
                    const U4 *           c    = &m.cells[std::size_t(cid) * 2];
                    const std::uint32_t corner[8] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w};
                    // The share of the cell that is body, from the distances at its corners.
                    float fill = 1.f;
                    if (!hollow && kind[cellAt(x, y, z)] == kSurface) {
                        int in = 0;
                        for (int s = 0; s < 64; ++s) {
                            const float u = ((s & 3) + 0.5f) / 4.f, v = (((s >> 2) & 3) + 0.5f) / 4.f, w = ((s >> 4) + 0.5f) / 4.f;
                            float       d = 0.f;
                            for (int k = 0; k < 8; ++k)
                                d += m.info[corner[k]].z * ((k & 1) ? u : 1.f - u) * ((k & 2) ? v : 1.f - v) * ((k & 4) ? w : 1.f - w);
                            in += d < 0.f;
                        }
                        fill = std::max(kLeastFill, static_cast<float>(in) / 64.f);
                    }
                    for (const auto& t : ((x + y + z) & 1) ? kOdd : kEven) {
                        U4       tet{corner[t[0]], corner[t[1]], corner[t[2]], corner[t[3]]};
                        const V3 X0 = xyz(m.rest[tet.x]);
                        V3       a = xyz(m.rest[tet.y]) - X0, b = xyz(m.rest[tet.z]) - X0;
                        const V3 e = xyz(m.rest[tet.w]) - X0;
                        if (dot(a, cross(b, e)) < 0.f) {
                            std::swap(tet.y, tet.z);
                            std::swap(a, b);
                        }
                        const float det = dot(a, cross(b, e));
                        // The rows of Dm^-1 are the cofactor columns over det; its columns are wanted.
                        const V3 r0 = cross(b, e) * (1.f / det), r1 = cross(e, a) * (1.f / det), r2 = cross(a, b) * (1.f / det);
                        const V3 centre = X0 + (a + b + e) * 0.25f;
                        const auto id = static_cast<std::uint32_t>(m.tets.size());
                        m.tets.push_back(tet);
                        m.dmInv.push_back({r0.x, r1.x, r2.x, centre.x});
                        m.dmInv.push_back({r0.y, r1.y, r2.y, centre.y});
                        m.dmInv.push_back({r0.z, r1.z, r2.z, centre.z});
                        const float volume = det / 6.f * fill;
                        m.tetVolume.push_back(volume);
                        for (const auto n : {tet.x, tet.y, tet.z, tet.w}) {
                            m.info[n].x += 0.25f * volume;
                            m.info[n].y += 1.f;
                        }
                        (void) id;
                    }
                }

        // The surface, bound to the cells its vertices are in.
        for (const auto v : vertices) {
            const V3   p = position[v];
            const auto c = cellOf(p);
            const V3   q = (p - (origin + V3{c[0] * h, c[1] * h, c[2] * h})) * (1.f / h);
            m.skin[v]    = f4(q, std::bit_cast<float>(static_cast<std::uint32_t>(cellId[cellAt(c[0], c[1], c[2])])));
        }
        if (alone) return;

        // What it touches the other parts and the colliders with.
        const float widest = 1.5f * h;
        auto        balls  = fill(triangles, lo, hi, h, widest, hollow);
        for (std::size_t i = firstNode; i < m.rest.size(); ++i) {// and what is deeper than those reach
            if (-m.info[i].z > widest) balls.push_back({xyz(m.rest[i]), -m.info[i].z});
        }
        for (const auto& ball : balls) {
            const auto c  = cellOf(ball.centre);
            const int  id = cellId[cellAt(c[0], c[1], c[2])];
            if (id < 0) continue;
            m.balls.push_back(f4((ball.centre - (origin + V3{c[0] * h, c[1] * h, c[2] * h})) * (1.f / h), ball.radius));
            m.ballOf.push_back(static_cast<std::uint32_t>(id));
            m.ballOf.push_back(static_cast<std::uint32_t>(part));
        }
    }

    void buildCage(SoftMesh::Impl& m, const BufferGeometry& geometry, const SoftMesh::Params& params) {

        const auto* pos = geometry.getAttribute<float>("position");
        if (!pos || pos->count() < 3) throw std::invalid_argument("SoftMesh: the geometry has no positions");
        const auto count = static_cast<std::size_t>(pos->count());
        std::vector<V3> position(count);
        for (std::size_t i = 0; i < count; ++i) {
            position[i] = {pos->getX(i), pos->getY(i), pos->getZ(i)};
            if (!std::isfinite(position[i].x + position[i].y + position[i].z))
                throw std::invalid_argument("SoftMesh: the geometry has a position that is not a number");
        }

        const auto*                partOf = geometry.getAttribute<float>("part");
        std::vector<int>           part(count, 0);
        std::unordered_map<int, int> number;
        if (partOf) {
            for (std::size_t i = 0; i < count; ++i) {
                const int key = static_cast<int>(std::lround(partOf->getX(i)));
                part[i] = number.try_emplace(key, static_cast<int>(number.size())).first->second;
            }
        }
        const std::size_t parts = std::max<std::size_t>(number.size(), 1);
        std::vector<std::vector<std::uint32_t>> vertices(parts);
        std::vector<std::vector<Triangle>>      triangles(parts);
        for (std::size_t i = 0; i < count; ++i) vertices[part[i]].push_back(static_cast<std::uint32_t>(i));
        const auto* index = geometry.getIndex();
        const auto  corners = index ? static_cast<std::size_t>(index->count()) : count;
        for (std::size_t i = 0; i + 2 < corners; i += 3) {
            const auto at = [&](std::size_t k) { return index ? static_cast<std::size_t>(index->getX(k)) : k; };
            const auto a = at(i), b = at(i + 1), c = at(i + 2);
            triangles[part[a]].push_back({position[a], position[b], position[c]});
        }

        if (std::all_of(position.begin(), position.end(), [&](V3 p) { return p.x == position[0].x && p.y == position[0].y && p.z == position[0].z; }))
            throw std::invalid_argument("SoftMesh: the geometry has no extent");

        m.skin.assign(count, {});
        m.skinNormal.assign(count, {0.f, 1.f, 0.f, 0.f});
        if (const auto* n = geometry.getAttribute<float>("normal")) {
            for (std::size_t i = 0; i < count; ++i) m.skinNormal[i] = {n->getX(i), n->getY(i), n->getZ(i), 0.f};
        }
        for (std::size_t p = 0; p < parts; ++p) addPart(m, position, vertices[p], triangles[p], params.cells, params.hollow, params.inside || (parts == 1 && !params.partContact));
        m.tetFirm.assign(m.tets.size(), 1.f);
        if (params.firmness) {
            for (std::size_t t = 0; t < m.tets.size(); ++t) {
                const float firm = params.firmness({m.dmInv[t * 3].w, m.dmInv[t * 3 + 1].w, m.dmInv[t * 3 + 2].w});
                if (!(firm > 0.f) || !std::isfinite(firm)) throw std::invalid_argument("SoftMesh: a firmness that is not above 0");
                m.tetFirm[t] = firm;
            }
        }

        m.nodeStart.assign(m.rest.size() + 1, 0u);
        const auto corner = [&](std::size_t t, int k) {
            const U4& tet = m.tets[t];
            return k == 0 ? tet.x : k == 1 ? tet.y : k == 2 ? tet.z : tet.w;
        };
        for (std::size_t t = 0; t < m.tets.size(); ++t)
            for (int k = 0; k < 4; ++k) ++m.nodeStart[corner(t, k) + 1];
        for (std::size_t i = 1; i < m.nodeStart.size(); ++i) m.nodeStart[i] += m.nodeStart[i - 1];
        m.nodeTets.resize(m.tets.size() * 4);
        auto next = m.nodeStart;
        for (std::size_t t = 0; t < m.tets.size(); ++t)
            for (int k = 0; k < 4; ++k) m.nodeTets[next[corner(t, k)]++] = static_cast<std::uint32_t>(t * 4 + k);

        m.ballStart.assign(m.rest.size() + 1, 0u);
        for (std::size_t b = 0; b < m.balls.size(); ++b)
            for (int k = 0; k < 8; ++k) ++m.ballStart[cornerOf(m, m.ballOf[b * 2], k) + 1];
        for (std::size_t i = 1; i < m.ballStart.size(); ++i) m.ballStart[i] += m.ballStart[i - 1];
        m.nodeBalls.resize(m.balls.size() * 8);
        next = m.ballStart;
        for (std::size_t b = 0; b < m.balls.size(); ++b)
            for (int k = 0; k < 8; ++k) m.nodeBalls[next[cornerOf(m, m.ballOf[b * 2], k)]++] = static_cast<std::uint32_t>(b * 8 + k);
    }

    // ── the CPU solver: soft_mesh_fit.comp and soft_mesh.comp in C++, pass for pass ──────────────────────────────

    // p + step, and what float32 rounded away of it kept for the node's next one: a correction under half a grid step
    // is lost outright otherwise, and hundreds of metres from the origin friction and damping are that small.
    V3 carried(V3 p, V3 step, F4& carry) {
        const V3 s = step + xyz(carry);
        const V3 q = p + s;
        carry      = f4(s - (q - p));
        return q;
    }

    void placeNodes(SoftMesh::Impl& m, const Placement& place) {
        Pose at;
        for (int i = 0; i < 3; ++i) at.r[i] = {place.rows[i * 4], place.rows[i * 4 + 1], place.rows[i * 4 + 2], place.rows[i * 4 + 3]};
        const F4 q = quaternionOf(place.rows);
        for (std::size_t i = 0; i < m.rest.size(); ++i) {
            if (place.part >= 0 && static_cast<int>(m.rest[i].w) != place.part) continue;
            const V3 p = at.point(xyz(m.rest[i]));
            m.x[i]     = f4(p);
            m.prev[i]  = f4(p - V3{place.velocity[0], place.velocity[1], place.velocity[2]} * place.span);
            m.carry[i] = {};
        }
        for (std::size_t t = 0; t < m.tets.size(); ++t) {
            if (place.part >= 0 && static_cast<int>(m.rest[m.tets[t].x].w) != place.part) continue;
            m.rot[t * 2]     = q;
            m.rot[t * 2 + 1] = {};
        }
    }

    void fitRigid(SoftMesh::Impl& m, const StepData& s) {
        for (std::size_t b = 0; b < m.parts.size(); ++b) {
            const std::uint32_t p0 = m.parts[b].x, n = m.parts[b].y;
            const V3            ref = xyz(m.x[p0]);
            float ms = 0.f, xx = 0.f, yy = 0.f, zz = 0.f, xy = 0.f, xz = 0.f, yz = 0.f;
            V3    mr, mu, ml;
            bool  touches = false;
            for (std::uint32_t i = p0; i < p0 + n; ++i) {
                const float w = m.info[i].x * s.density;
                const V3    r = xyz(m.x[i]) - ref, u = xyz(m.x[i]) - xyz(m.prev[i]);
                ms += w;
                mr += r * w;
                mu += u * w;
                touches = touches || m.prev[i].w > 0.f;
                ml += cross(r, u) * w;
                xx += r.x * r.x * w; yy += r.y * r.y * w; zz += r.z * r.z * w;
                xy += r.x * r.y * w; xz += r.x * r.z * w; yz += r.y * r.z * w;
            }
            const V3 c = mr * (1.f / ms), v = mu * (1.f / ms);
            const V3 l = ml - cross(c, mu);
            xx -= c.x * c.x * ms; yy -= c.y * c.y * ms; zz -= c.z * c.z * ms;
            xy -= c.x * c.y * ms; xz -= c.x * c.z * ms; yz -= c.y * c.z * ms;
            const float tr = xx + yy + zz;
            const V3    i0{tr - xx, -xy, -xz}, i1{-xy, tr - yy, -yz}, i2{-xz, -yz, tr - zz};
            const V3    c0 = cross(i1, i2), c1 = cross(i2, i0), c2 = cross(i0, i1);
            const float det = dot(i0, c0);
            V3          om;
            if (std::abs(det) > 1e-30f) om = (c0 * l.x + c1 * l.y + c2 * l.z) * (1.f / det);
            m.body[b * 3]     = f4(ref + c);
            m.body[b * 3 + 1] = f4(v, touches ? 1.f : 0.f);
            m.body[b * 3 + 2] = f4(om);
        }
    }

    void predict(SoftMesh::Impl& m, const Step& step, std::uint32_t k) {
        const auto& s     = step.data;
        const float was   = k == 0 ? s.was : 1.f;
        const float along = static_cast<float>(k + 1) / static_cast<float>(s.substeps);
        const V3    g     = v3(s.gravity) * (s.h * s.h);
        const V3    air   = v3(s.wind) * (s.drag * s.h);
        std::vector<Pose> poses(step.frames.size());
        for (std::size_t i = 0; i < poses.size(); ++i) poses[i] = between(step.frames[i], along);
        each(m.rest.size(), [&](int i) {
            const V3 p    = xyz(m.x[i]);
            const int held = static_cast<int>(m.info[i].w);
            if (held >= 0) {
                m.prev[i]  = f4(p);
                m.x[i]     = f4(poses[held].point(xyz(m.rest[i])));
                m.carry[i] = {};
                return;
            }
            const std::size_t b = static_cast<std::size_t>(m.rest[i].w) * 3;
            const V3 u     = (p - xyz(m.prev[i])) * was;
            const V3 turn  = cross(xyz(m.body[b + 2]), p - xyz(m.body[b])) * was, rigid = xyz(m.body[b + 1]) * was + turn;
            V3       move  = rigid - turn * (s.roll * m.body[b + 1].w) + (u - rigid) * (1.f - s.damp);
            move           = (move + air) * (1.f / (1.f + s.drag));
            m.prev[i]      = f4(p);
            m.x[i]         = f4(carried(p, move + g, m.carry[i]));
        });
    }

    // One step toward the rotation nearest F, from q (Mueller et al. 2016): it climbs tr(R^T F) over the proper
    // rotations, so a tetrahedron turned inside out is handled without a case of its own.
    F4 rotationStep(const M3& F, F4 q) {
        const V3    r0 = quatRotate(q, {1.f, 0.f, 0.f}), r1 = quatRotate(q, {0.f, 1.f, 0.f}), r2 = quatRotate(q, {0.f, 0.f, 1.f});
        const V3    num = cross(r0, F.c[0]) + cross(r1, F.c[1]) + cross(r2, F.c[2]);
        const V3    om  = num * (1.f / (std::abs(dot(r0, F.c[0]) + dot(r1, F.c[1]) + dot(r2, F.c[2])) + 1e-9f));
        const float w   = length(om);
        if (w > 1e-7f) {
            const V3 a = om * (std::sin(0.5f * w) / w);
            q          = quatUnit(quatMul({a.x, a.y, a.z, std::cos(0.5f * w)}, q));
        }
        return q;
    }

    // Two XPBD rows a tetrahedron, both zero at rest: the shape C = |F - R S| (stiffness mu) and the volume
    // C = det F - 1 (lambda). A row stores C^2 / (2 alpha), so alpha = 1/(2 mu V) and 1/(lambda V) make it the
    // corotational energy mu |F - R|^2 + lambda/2 (J - 1)^2. S is what the muscle asks for: `s` along its axis,
    // 1/sqrt(s) across it, so that a flexing body keeps its volume. The damping is Macklin et al.'s for XPBD.
    void solveTets(SoftMesh::Impl& m, const Step& step, std::uint32_t k, bool fresh) {
        const auto& s     = step.data;
        const float along = static_cast<float>(k + 1) / static_cast<float>(s.substeps);
        const float h2 = s.h * s.h;
        each(m.tets.size(), [&](int t) {
            const U4& tet = m.tets[t];
            const V3  x0 = xyz(m.x[tet.x]), x1 = xyz(m.x[tet.y]), x2 = xyz(m.x[tet.z]), x3 = xyz(m.x[tet.w]);
            const V3  u0 = x0 - xyz(m.prev[tet.x]), u1 = x1 - xyz(m.prev[tet.y]);
            const V3  u2 = x2 - xyz(m.prev[tet.z]), u3 = x3 - xyz(m.prev[tet.w]);
            const auto inverseMass = [&](std::uint32_t n) { return m.info[n].w >= 0.f ? 0.f : 1.f / (m.info[n].x * s.density); };
            const float w0 = inverseMass(tet.x), w1 = inverseMass(tet.y), w2 = inverseMass(tet.z), w3 = inverseMass(tet.w);
            const float s0 = w0 * m.info[tet.x].y, s1 = w1 * m.info[tet.y].y, s2 = w2 * m.info[tet.z].y, s3 = w3 * m.info[tet.w].y;
            const V3  e1 = x1 - x0, e2 = x2 - x0, e3 = x3 - x0;
            const F4 &d0 = m.dmInv[t * 3], &d1 = m.dmInv[t * 3 + 1], &d2 = m.dmInv[t * 3 + 2];
            M3        F;
            F.c[0] = e1 * d0.x + e2 * d0.y + e3 * d0.z;
            F.c[1] = e1 * d1.x + e2 * d1.y + e3 * d1.z;
            F.c[2] = e1 * d2.x + e2 * d2.y + e3 * d2.z;
            const F4 q     = rotationStep(F, m.rot[t * 2]);
            m.rot[t * 2]   = q;
            float lamD = fresh ? 0.f : m.rot[t * 2 + 1].x, lamH = fresh ? 0.f : m.rot[t * 2 + 1].y;
            V3    a0, a1, a2, a3;

            float stretch = 1.f, across = 1.f, firm = m.tetFirm[t], gamma = s.gamma;
            V3    axis;
            if (s.muscles != 0u) {
                const auto& muscle = step.muscles[static_cast<std::size_t>(m.rest[tet.x].w)];
                const V3    at     = V3{d0.w, d1.w, d2.w} - v3(muscle.origin);
                const float flesh  = 1.f / std::max(firm, 1.f);// what is not bone takes a muscle
                const float bend   = flesh * (muscle.curvature0 + (muscle.curvature1 - muscle.curvature0) * along);
                const float phase  = muscle.phase0 + (muscle.phase1 - muscle.phase0) * along;
                axis    = v3(muscle.axis);
                const float pull   = flesh * (muscle.firm0 + (muscle.firm1 - muscle.firm0) * along);
                gamma *= firm / (firm + pull);// a muscle is hard, not sluggish
                firm += pull;
                stretch = 1.f - std::clamp(bend * std::cos(phase - muscle.waveNumber * dot(at, axis)) * dot(at, v3(muscle.side)), -0.4f, 0.4f);
                across  = 1.f / std::sqrt(stretch);
            }
            const V3 toward = quatRotate(q, axis) * (stretch - across);
            const V3 D0 = F.c[0] - quatRotate(q, {across, 0.f, 0.f}) - toward * axis.x;
            const V3 D1 = F.c[1] - quatRotate(q, {0.f, across, 0.f}) - toward * axis.y;
            const V3 D2 = F.c[2] - quatRotate(q, {0.f, 0.f, across}) - toward * axis.z;
            const float C = std::sqrt(dot(D0, D0) + dot(D1, D1) + dot(D2, D2));
            if (C > 1e-9f) {
                const float i  = 1.f / C;
                const V3    g1 = (D0 * d0.x + D1 * d1.x + D2 * d2.x) * i;
                const V3    g2 = (D0 * d0.y + D1 * d1.y + D2 * d2.y) * i;
                const V3    g3 = (D0 * d0.z + D1 * d1.z + D2 * d2.z) * i;
                const V3    g0 = -(g1 + g2 + g3);
                const float alpha = 1.f / (2.f * s.mu * firm * m.tetVolume[t] * h2);
                const float gg    = s0 * dot(g0, g0) + s1 * dot(g1, g1) + s2 * dot(g2, g2) + s3 * dot(g3, g3);
                const float rate  = dot(g0, u0) + dot(g1, u1) + dot(g2, u2) + dot(g3, u3);
                const float dl    = (-C - alpha * lamD - gamma * rate) / ((1.f + gamma) * gg + alpha);
                lamD += dl;
                a0 = g0 * (w0 * dl); a1 = g1 * (w1 * dl); a2 = g2 * (w2 * dl); a3 = g3 * (w3 * dl);
            } else {
                lamD = 0.f;
            }

            const V3    c0 = cross(F.c[1], F.c[2]), c1 = cross(F.c[2], F.c[0]), c2 = cross(F.c[0], F.c[1]);
            const V3    h1 = c0 * d0.x + c1 * d1.x + c2 * d2.x;
            const V3    H2 = c0 * d0.y + c1 * d1.y + c2 * d2.y;
            const V3    h3 = c0 * d0.z + c1 * d1.z + c2 * d2.z;
            const V3    h0 = -(h1 + H2 + h3);
            const float alpha = 1.f / (s.lambda * firm * m.tetVolume[t] * h2);
            const float gg    = s0 * dot(h0, h0) + s1 * dot(h1, h1) + s2 * dot(H2, H2) + s3 * dot(h3, h3);
            const float rate  = dot(h0, u0) + dot(h1, u1) + dot(H2, u2) + dot(h3, u3);
            const float dl    = (1.f - dot(F.c[0], c0) - alpha * lamH - gamma * rate) / ((1.f + gamma) * gg + alpha);
            lamH += dl;
            m.rot[t * 2 + 1]  = {lamD, lamH, 0.f, 0.f};
            m.corr[t * 4]     = f4(a0 + h0 * (w0 * dl));
            m.corr[t * 4 + 1] = f4(a1 + h1 * (w1 * dl));
            m.corr[t * 4 + 2] = f4(a2 + H2 * (w2 * dl));
            m.corr[t * 4 + 3] = f4(a3 + h3 * (w3 * dl));
        });
    }

    void applyCorrections(SoftMesh::Impl& m) {
        each(m.rest.size(), [&](int i) {
            if (m.info[i].w >= 0.f) return;
            V3 sum;
            for (std::uint32_t j = m.nodeStart[i]; j < m.nodeStart[i + 1]; ++j) sum += xyz(m.corr[m.nodeTets[j]]);
            m.x[i] = f4(carried(xyz(m.x[i]), sum, m.carry[i]));
        });
    }

    // How far p is outside a collider, in the collider's frame, and the way out.
    float outside(const ColliderData& c, V3 p, V3& n) {
        const V3 a = v3(c.a), b = v3(c.b);
        switch (static_cast<SoftMesh::Collider::Shape>(c.shape)) {
            case SoftMesh::Collider::Shape::Plane: {
                n = b;
                return dot(p - a, b);
            }
            case SoftMesh::Collider::Shape::Box: {
                const V3 q = p - a;
                const V3 s{q.x < 0.f ? -1.f : 1.f, q.y < 0.f ? -1.f : 1.f, q.z < 0.f ? -1.f : 1.f};
                const V3 d{std::abs(q.x) - b.x, std::abs(q.y) - b.y, std::abs(q.z) - b.z};
                const V3 o{std::max(d.x, 0.f), std::max(d.y, 0.f), std::max(d.z, 0.f)};
                const float l = length(o);
                if (l > 0.f) {
                    n = V3{o.x * s.x, o.y * s.y, o.z * s.z} * (1.f / l);
                    return l - c.radius;
                }
                if (d.x >= d.y && d.x >= d.z) {
                    n = {s.x, 0.f, 0.f};
                    return d.x - c.radius;
                }
                if (d.y >= d.z) {
                    n = {0.f, s.y, 0.f};
                    return d.y - c.radius;
                }
                n = {0.f, 0.f, s.z};
                return d.z - c.radius;
            }
            default: {
                V3 q = a;
                if (c.shape == static_cast<std::int32_t>(SoftMesh::Collider::Shape::Capsule)) {
                    const V3 e = b - a;
                    q = a + e * std::clamp(dot(p - a, e) / std::max(dot(e, e), 1e-12f), 0.f, 1.f);
                }
                const V3    d = p - q;
                const float l = length(d);
                n = l > 1e-9f ? d * (1.f / l) : V3{0.f, 1.f, 0.f};
                return l - c.radius;
            }
        }
    }

    // Where the balls are, and how far each has to go to be out of what it is in: no ball comes closer to one of another part
    // than the two of them are wide, or to a collider than it is itself.
    void touchBalls(SoftMesh::Impl& m, const Step& step, const std::vector<Pose>& was, const std::vector<Pose>& now, float was1) {
        struct Reach {
            V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        };
        std::vector<Reach> reach(m.parts.size());
        each(m.balls.size(), [&](int b) {
            V3    p;
            float held = 0.f;
            for (int k = 0; k < 8; ++k) {
                const auto  n = cornerOf(m, m.ballOf[b * 2], k);
                const float w = shareOf(m.balls[b], k);
                p += xyz(m.x[n]) * w;
                if (m.info[n].w >= 0.f) held += w;
            }
            m.touch[b * 3] = f4(p, held > 0.5f ? -m.balls[b].w : m.balls[b].w);
        });
        for (std::size_t b = 0; b < m.balls.size(); ++b) {
            auto&       r = reach[m.ballOf[b * 2 + 1]];
            const V3    p = xyz(m.touch[b * 3]);
            const float w = m.balls[b].w;
            r.lo = {std::min(r.lo.x, p.x - w), std::min(r.lo.y, p.y - w), std::min(r.lo.z, p.z - w)};
            r.hi = {std::max(r.hi.x, p.x + w), std::max(r.hi.y, p.y + w), std::max(r.hi.z, p.z + w)};
        }
        each(m.balls.size(), [&](int b) {
            m.touch[b * 3 + 1] = m.touch[b * 3 + 2] = {};
            const V3    p = xyz(m.touch[b * 3]);
            const float r = m.touch[b * 3].w;
            if (r < 0.f) return;
            V3    push, theirs;
            float n = 0.f, grip = 0.f;
            for (std::size_t o = 0; o < reach.size(); ++o) {
                const auto& box = reach[o];
                if (o == m.ballOf[b * 2 + 1] || p.x < box.lo.x - r || p.y < box.lo.y - r || p.z < box.lo.z - r || p.x > box.hi.x + r || p.y > box.hi.y + r || p.z > box.hi.z + r) continue;
                for (std::uint32_t j = m.parts[o].w, end = m.ballsEnd(o); j < end; ++j) {
                    const F4&   it  = m.touch[j * 3];
                    const float gap = r + std::abs(it.w);
                    const V3    d   = p - xyz(it);
                    const float l2  = dot(d, d);
                    if (l2 >= gap * gap || l2 < 1e-14f) continue;
                    const float l = std::sqrt(l2);
                    push += d * ((it.w < 0.f ? 1.f : 0.5f) * (gap - l) / l);
                    theirs += (xyz(m.body[o * 3 + 1]) + cross(xyz(m.body[o * 3 + 2]), xyz(it) - xyz(m.body[o * 3]))) * was1;
                    n += 1.f;
                }
            }
            for (std::size_t c = 0; c < step.colliders.size(); ++c) {
                const V3    l = now[c].local(p);
                V3          out;
                const float in = r - outside(step.colliders[c], l, out);
                if (!(in > 0.f)) continue;
                push += now[c].direction(out) * in;
                theirs += now[c].point(l) - was[c].point(l);
                grip += step.colliders[c].friction;
                n += 1.f;
            }
            const float one = 1.f / std::max(n, 1.f);
            m.touch[b * 3 + 1] = f4(push * one, n > 0.f ? 1.f : 0.f);
            m.touch[b * 3 + 2] = f4(theirs * one, grip * one);
        });
    }

    void collide(SoftMesh::Impl& m, const Step& step, std::uint32_t k) {
        const auto& s    = step.data;
        const float to   = static_cast<float>(k + 1) / static_cast<float>(s.substeps);
        const float from = static_cast<float>(k) / static_cast<float>(s.substeps);
        std::vector<Pose> was, now;
        for (const auto& c : step.colliders) {
            was.push_back(c.frame < 0 ? Pose{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}} : between(step.frames[c.frame], from));
            now.push_back(c.frame < 0 ? Pose{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}} : between(step.frames[c.frame], to));
        }
        const float was1 = k == 0 ? s.was : 1.f;
        if (s.partContact != 0u) touchBalls(m, step, was, now, was1);
        each(m.rest.size(), [&](int i) {
            m.moved[i] = m.x[i];
            if (m.info[i].w >= 0.f) return;
            V3 p = xyz(m.x[i]);
            if (s.partContact != 0u) {
                // Its part of what the balls round it have to go.
                V3    push, theirs;
                float all = 0.f, grip = 0.f;
                for (std::uint32_t j = m.ballStart[i]; j < m.ballStart[i + 1]; ++j) {
                    const std::uint32_t b = m.nodeBalls[j] >> 3u;
                    if (m.touch[b * 3 + 1].w == 0.f) continue;
                    const float w = shareOf(m.balls[b], static_cast<int>(m.nodeBalls[j] & 7u));
                    push += xyz(m.touch[b * 3 + 1]) * w;
                    theirs += xyz(m.touch[b * 3 + 2]) * w;
                    grip += m.touch[b * 3 + 2].w * w;
                    all += w;
                }
                const float far = length(push) / std::max(all, 1e-6f);
                if (far > 1e-9f) {
                    const V3 N = push * (1.f / (all * far));
                    p += N * far;
                    // Friction, and what the push would leave as speed taken back, as for the colliders below.
                    const V3    rel  = p - xyz(m.prev[i]) - theirs * (1.f / all), slip = rel - N * dot(rel, N);
                    const float side = length(slip);
                    if (side > 1e-9f) p += slip * (-std::min(1.f, grip * far / (all * side)));
                    m.prev[i] = f4(xyz(m.prev[i]) + N * std::clamp(dot(rel, N), 0.f, far), 1.f);
                }
            }
            for (std::size_t c = 0; c < step.colliders.size(); ++c) {
                const V3    l = now[c].local(p);
                V3          n;
                const float in = -m.info[i].z - outside(step.colliders[c], l, n);
                if (!(in > 0.f)) continue;
                const float push = std::min(in, 0.5f * m.cellOf(i));
                const V3    N    = now[c].direction(n);
                p += N * push;
                const V3    rel  = (p - xyz(m.prev[i])) - (now[c].point(l) - was[c].point(l));
                const V3    slip = rel - N * dot(rel, N);
                const float far  = length(slip);
                if (far > 1e-9f) p += slip * (-std::min(1.f, step.colliders[c].friction * push / far));
                // Pushed out, not thrown out: what the push alone would leave the node with as speed is taken back.
                m.prev[i] = f4(xyz(m.prev[i]) + N * std::clamp(dot(rel, N), 0.f, push), 1.f);// it touched something
            }
            m.moved[i] = f4(p);
        });
        m.x.swap(m.moved);
    }

    // How the material round each node is deformed: the mean of its tetrahedra's F.
    void deformations(SoftMesh::Impl& m) {
        each(m.rest.size(), [&](int i) {
            M3    sum{};
            float all = 0.f;
            for (std::uint32_t j = m.nodeStart[i]; j < m.nodeStart[i + 1]; ++j) {
                const std::uint32_t t   = m.nodeTets[j] >> 2u;
                const U4&           tet = m.tets[t];
                const V3            x0 = xyz(m.x[tet.x]);
                const V3            e1 = xyz(m.x[tet.y]) - x0, e2 = xyz(m.x[tet.z]) - x0, e3 = xyz(m.x[tet.w]) - x0;
                const float         w = m.tetVolume[t];
                for (int c = 0; c < 3; ++c) {
                    const F4& d = m.dmInv[t * 3 + c];
                    sum.c[c] += (e1 * d.x + e2 * d.y + e3 * d.z) * w;
                }
                all += w;
            }
            for (int c = 0; c < 3; ++c) m.deform[i * 3 + c] = f4(sum.c[c] * (1.f / all));
        });
    }

    // A surface vertex: each corner of its cell says where it is by its own deformation, and the eight are blended.
    // Position and normal are both continuous from cell to cell that way, and a rigid motion or an even stretch exact.
    void skinVertex(const SoftMesh::Impl& m, std::size_t v, V3& p, V3& n) {
        const F4&  at   = m.skin[v];
        const U4*  c    = &m.cells[std::size_t(std::bit_cast<std::uint32_t>(at.w)) * 2];
        const std::uint32_t corner[8] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w};
        const float cell = m.cellOf(corner[0]);
        M3 F{};
        p = {};
        for (int k = 0; k < 8; ++k) {
            const V3    o{static_cast<float>(k & 1), static_cast<float>((k >> 1) & 1), static_cast<float>(k >> 2)};
            const float w = (o.x > 0.f ? at.x : 1.f - at.x) * (o.y > 0.f ? at.y : 1.f - at.y) * (o.z > 0.f ? at.z : 1.f - at.z);
            const M3    f{{xyz(m.deform[corner[k] * 3]), xyz(m.deform[corner[k] * 3 + 1]), xyz(m.deform[corner[k] * 3 + 2])}};
            p += (xyz(m.x[corner[k]]) + f * ((xyz(at) - o) * cell)) * w;
            for (int i = 0; i < 3; ++i) F.c[i] += f.c[i] * w;
        }
        const V3    r = xyz(m.skinNormal[v]);
        n             = cross(F.c[1], F.c[2]) * r.x + cross(F.c[2], F.c[0]) * r.y + cross(F.c[0], F.c[1]) * r.z;
        const float l = length(n);
        n             = l > 1e-20f ? n * (1.f / l) : r;
    }

    // ── a body that can be cut: its surface against the colliders, the blades and its other pieces ───────────────
    //
    // soft_mesh_touch.comp in C++. Every kLook substeps: where each cell of the cage is, a grid to find them by, and the
    // pairs of a contact point and a cell it may come into. Every substep: what each point has to go to be out of a
    // collider or a blade, and each pair out of one another. That is summed on the nodes round them in whole numbers,
    // so nothing depends on the order it is done in; then every node goes its share.
    //
    // A pair pushes down the slope of z^2 / 2, z how far inside the other piece the point is by its cage: the same from
    // either side of the line where the nearest way out is another one. Contact between what gives way is soft in time,
    // each substep takes a part of the way out, so that what rests does not chatter.

    constexpr std::uint32_t kLook  = 8;
    constexpr float         kOut   = 0.2f; // of the way out of another piece, a substep
    constexpr float         kHard  = 0.5f; // and out of a blade; out of a collider it goes all of it
    constexpr float         kOpen  = 0.02f;// m/s: how fast a fresh slit opens round the blade: its cells part a row at a time
    constexpr float         kLeast = 0.25f;// a node that carries less than this of the contacts is pushed less: none comes in with a jerk
    constexpr float         kNear  = 0.2f; // cells: how close is a pair, besides what the two may move
    constexpr float         kUnit  = 1048576.f;// of the sums: cells, and shares
    constexpr int           kSpan  = 4;    // cells of the grid, most that one of the cage is entered in, along x, y and z

    void give(SoftMesh::Impl& m, std::uint32_t n, float w, V3 push, V3 theirs, float grip, float cell) {
        const float len = w * kUnit / cell, most = 4.f * cell;
        const auto  held = [most](float v) { return std::clamp(v, -most, most); };
        const float v[8] = {push.x * len, push.y * len, push.z * len, w * kUnit, held(theirs.x) * len, held(theirs.y) * len, held(theirs.z) * len, grip * w * kUnit};
        for (int i = 0; i < 8; ++i) {
            std::atomic_ref(m.sums[std::size_t(n) * 8 + i]).fetch_add(static_cast<std::int32_t>(std::lround(v[i])), std::memory_order_relaxed);
        }
    }

    // Where a place in a cell is: skinVertex() without the normal.
    V3 inCell(const SoftMesh::Impl& m, std::uint32_t cell, V3 at, float size) {
        V3 p;
        for (int k = 0; k < 8; ++k) {
            const auto  n = cornerOf(m, cell, k);
            const V3    d = (at - V3{static_cast<float>(k & 1), static_cast<float>((k >> 1) & 1), static_cast<float>(k >> 2)}) * size;
            const F4*   F = &m.deform[std::size_t(n) * 3];
            p += (xyz(m.x[n]) + xyz(F[0]) * d.x + xyz(F[1]) * d.y + xyz(F[2]) * d.z) * shareOf(f4(at), k);
        }
        return p;
    }

    struct Spot {
        V3                           p, moved;// where a contact point is, and how far it came in this substep
        std::array<std::uint32_t, 8> node;
        std::array<float, 8>         w;
    };
    Spot spotOf(const SoftMesh::Impl& m, std::uint32_t point, float size) {
        const F4&  at   = m.points[std::size_t(point) * 2];
        const auto cell = std::bit_cast<std::uint32_t>(at.w);
        Spot       s;
        s.p = inCell(m, cell, xyz(at), size);
        const F4 in{std::clamp(at.x, 0.f, 1.f), std::clamp(at.y, 0.f, 1.f), std::clamp(at.z, 0.f, 1.f), 0.f};
        for (int k = 0; k < 8; ++k) {
            s.node[k] = cornerOf(m, cell, k);
            s.w[k]    = shareOf(in, k);
            s.moved += (xyz(m.x[s.node[k]]) - xyz(m.prev[s.node[k]])) * s.w[k];
        }
        return s;
    }

    std::array<int, 3> gridCell(V3 p, float size) {
        return {static_cast<int>(std::floor(p.x / size)), static_cast<int>(std::floor(p.y / size)), static_cast<int>(std::floor(p.z / size))};
    }
    std::uint32_t gridSlot(int x, int y, int z, std::uint32_t slots) {
        return ((static_cast<std::uint32_t>(x) * 73856093u) ^ (static_cast<std::uint32_t>(y) * 19349663u) ^ (static_cast<std::uint32_t>(z) * 83492791u)) & (slots - 1u);
    }
    std::uint32_t gridKey(int x, int y, int z) { return (static_cast<std::uint32_t>(x) & 1023u) | ((static_cast<std::uint32_t>(y) & 1023u) << 10u) | ((static_cast<std::uint32_t>(z) & 1023u) << 20u); }

    void lookAround(SoftMesh::Impl& m, std::uint32_t substeps) {
        const auto  cells = m.cells.size() / 2, points = m.points.size() / 2;
        const float size = m.cellOf(0);
        m.reach.resize(cells * 2);
        each(cells, [&](int c) {
            V3    lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
            float way = 0.f;
            for (int k = 0; k < 8; ++k) {
                const auto n = cornerOf(m, static_cast<std::uint32_t>(c), k);
                const V3   p = xyz(m.x[n]);
                lo  = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi  = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                way = std::max(way, length(p - xyz(m.prev[n])));
            }
            const V3 rim{0.08f * size, 0.08f * size, 0.08f * size};
            m.reach[c * 2]     = f4(lo - rim, std::min(way * static_cast<float>(substeps), 0.5f * size));
            m.reach[c * 2 + 1] = f4(hi + rim);
        });
        const auto entered = [&](std::size_t c, std::array<int, 3>& lo, std::array<int, 3>& hi) {
            const float way = m.reach[c * 2].w;
            lo = gridCell(xyz(m.reach[c * 2]) - V3{way, way, way}, size);
            hi = gridCell(xyz(m.reach[c * 2 + 1]) + V3{way, way, way}, size);
            for (int i = 0; i < 3; ++i) hi[i] = std::min(hi[i], lo[i] + kSpan - 1);
        };
        const auto slots = std::bit_ceil(static_cast<std::uint32_t>(cells * 8));
        m.heads.assign(slots, ~0u);
        m.links.clear();
        for (std::size_t c = 0; c < cells; ++c) {
            std::array<int, 3> lo, hi;
            entered(c, lo, hi);
            for (int z = lo[2]; z <= hi[2]; ++z)
                for (int y = lo[1]; y <= hi[1]; ++y)
                    for (int x = lo[0]; x <= hi[0]; ++x) {
                        auto& head = m.heads[gridSlot(x, y, z, slots)];
                        m.links.push_back({head, static_cast<std::uint32_t>(c), gridKey(x, y, z), 0u});
                        head = static_cast<std::uint32_t>(m.links.size() - 1);
                    }
        }
        constexpr int                           kBatch = 256;
        std::vector<std::vector<std::uint32_t>> found((points + kBatch - 1) / kBatch);
        ThreadPool::shared().parallelFor(0, static_cast<int>(found.size()), [&](int batch) {
            for (std::size_t i = std::size_t(batch) * kBatch; i < std::min(points, std::size_t(batch + 1) * kBatch); ++i) {
                const F4 & at = m.points[i * 2], &N = m.points[i * 2 + 1];
                const auto own = std::bit_cast<std::uint32_t>(at.w);
                const V3   p = inCell(m, own, xyz(at), size), X = xyz(m.rest[cornerOf(m, own, 0)]) + xyz(at) * size;
                const float part = m.rest[cornerOf(m, own, 0)].w, mine = kNear * size + m.reach[std::size_t(own) * 2].w;
                const auto  from = gridCell(p - V3{mine, mine, mine}, size);
                auto        to   = gridCell(p + V3{mine, mine, mine}, size);
                for (int k = 0; k < 3; ++k) to[k] = std::min(to[k], from[k] + 2);
                for (int z = from[2]; z <= to[2]; ++z)
                    for (int y = from[1]; y <= to[1]; ++y)
                        for (int x = from[0]; x <= to[0]; ++x)
                            for (auto l = m.heads[gridSlot(x, y, z, slots)]; l != ~0u; l = m.links[l].x) {
                                const auto c = m.links[l].y;
                                if (m.links[l].z != gridKey(x, y, z) || c == own) continue;
                                const F4 & lo = m.reach[std::size_t(c) * 2], &hi = m.reach[std::size_t(c) * 2 + 1];
                                const auto first = cornerOf(m, c, 0);
                                const bool same = m.rest[first].w == part;
                                const float r = same ? kNear * size : mine + lo.w;
                                if (p.x < lo.x - r || p.y < lo.y - r || p.z < lo.z - r || p.x > hi.x + r || p.y > hi.y + r || p.z > hi.z + r) continue;
                                std::array<int, 3> a, b;
                                entered(c, a, b);// it is found in the first cell of the grid the two have in common
                                if (x != std::max(a[0], from[0]) || y != std::max(a[1], from[1]) || z != std::max(a[2], from[2])) continue;
                                if (same) {
                                    // Of its own piece only what it is not joined to, and of that, close by at rest, what
                                    // lies out there: the other side of a slit.
                                    bool joined = false;
                                    for (int k = 0; k < 8 && !joined; ++k)
                                        for (int j = 0; j < 8 && !joined; ++j) joined = cornerOf(m, c, k) == cornerOf(m, own, j);
                                    if (joined) continue;
                                    const V3 d = xyz(m.rest[first]) + V3{0.5f * size, 0.5f * size, 0.5f * size} - X;
                                    if (std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)}) < 2.5f * size && dot(d, xyz(N)) <= 0.f) continue;
                                }
                                found[batch].push_back(static_cast<std::uint32_t>(i));
                                found[batch].push_back(c);
                            }
            }
        }, 1);
        m.pairs.clear();
        for (const auto& f : found) m.pairs.insert(m.pairs.end(), f.begin(), f.end());
    }

    void touchSurface(SoftMesh::Impl& m, const Step& step, std::uint32_t k) {
        const auto& s    = step.data;
        const float from = static_cast<float>(k) / static_cast<float>(s.substeps), to = static_cast<float>(k + 1) / static_cast<float>(s.substeps);
        const float size = m.cellOf(0);
        std::vector<Pose> was, now;
        for (const auto& c : step.colliders) {
            was.push_back(c.frame < 0 ? Pose{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}} : between(step.frames[c.frame], from));
            now.push_back(c.frame < 0 ? Pose{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}} : between(step.frames[c.frame], to));
        }
        each(m.points.size() / 2, [&](int i) {
            const Spot o = spotOf(m, static_cast<std::uint32_t>(i), size);
            const auto all = [&](V3 push, V3 theirs, float grip) {
                for (int j = 0; j < 8; ++j) give(m, o.node[j], o.w[j], push, theirs, grip, size);
            };
            for (std::size_t c = 0; c < step.colliders.size(); ++c) {
                const V3    l = now[c].local(o.p);
                V3          out;
                const float in = -outside(step.colliders[c], l, out);
                if (in > 0.f) all(now[c].direction(out) * std::min(in, 0.25f * size), now[c].point(l) - was[c].point(l), step.colliders[c].friction);
            }
            const float side = m.points[std::size_t(i) * 2 + 1].w;
            for (std::uint32_t b = 0; b < s.blades && side != static_cast<float>(SoftMesh::Impl::kNotYet); ++b) {
                const auto& B = step.blades[b];
                const auto  way = [](const float* p, const float* q, float f) { return v3(p) + (v3(q) - v3(p)) * f; };
                const V3    a = way(B.a, B.a1, to), e = way(B.b, B.b1, to) - a;
                const float wide = length(e);
                const V3    along = e * (1.f / wide), turned = way(B.back, B.back1, to), back = turned * (1.f / length(turned));
                const V3    square = cross(along, -back), n = square * (1.f / length(square));
                const V3    d = o.p - a;
                const float x = dot(d, along), up = dot(d, back), off = dot(d, n);
                if (x < 0.f || x > wide || up < 0.f || up > B.height) continue;
                const bool  face = std::abs(side) == static_cast<float>(SoftMesh::Impl::kFace + static_cast<int>(b));
                const V3    a0 = way(B.a, B.a1, from), e0 = way(B.b, B.b1, from) - a0;
                // On the side it came from: near its edge a blade is thinner than what it goes in a substep.
                const float came = dot(o.p - o.moved - a0, cross(e0, way(B.back, B.back1, from) * -1.f));
                const float to_  = (face ? side : came) < 0.f ? -1.f : 1.f;
                const float in   = std::min(up * B.slope, B.half) - off * to_;
                if (!(in > 0.f)) continue;
                const V3    went = (v3(B.a1) - v3(B.a)) * ((1.f - x / wide) / static_cast<float>(s.substeps)) + (v3(B.b1) - v3(B.b)) * (x / wide / static_cast<float>(s.substeps));
                const float most = std::max(0.f, dot(went - o.moved, n) * to_ + kOpen * s.h);// however hard it is pressed on
                all(n * (to_ * std::min(std::min(in, 0.25f * size) * kHard, most)), went, B.friction);
            }
        });
        each(m.pairs.size() / 2, [&](int i) {
            const auto  c = m.pairs[std::size_t(i) * 2 + 1];
            const Spot  o = spotOf(m, m.pairs[std::size_t(i) * 2], size);
            for (int t = 0; t < 5; ++t) {
                const U4&   n  = m.tets[std::size_t(c) * 5 + t];
                const V3    x0 = xyz(m.x[n.x]), e1 = xyz(m.x[n.y]) - x0, e2 = xyz(m.x[n.z]) - x0, e3 = xyz(m.x[n.w]) - x0;
                const V3    c1 = cross(e2, e3), c2 = cross(e3, e1), c3 = cross(e1, e2), d = o.p - x0;
                const float det = dot(e1, c1);
                if (std::abs(det) < 1e-6f * size * size * size) continue;
                const float w1 = dot(c1, d) / det, w2 = dot(c2, d) / det, w3 = dot(c3, d) / det, w0 = 1.f - w1 - w2 - w3;
                if (std::min({w0, w1, w2, w3}) < -1e-5f) continue;
                const float z0 = m.info[n.x].z, z1 = m.info[n.y].z, z2 = m.info[n.z].z, z3 = m.info[n.w].z;
                const float z  = w0 * z0 + w1 * z1 + w2 * z2 + w3 * z3;
                if (z >= 0.f) return;
                const V3    up = (c1 * (z1 - z0) + c2 * (z2 - z0) + c3 * (z3 - z0)) * (1.f / det);
                const float l  = length(up);
                if (l < 1e-6f) return;
                const V3    push = up * (0.5f * std::min(-z * std::min(l, 1.f), 0.25f * size) * kOut / l);
                const V3    moved = (x0 - xyz(m.prev[n.x])) * w0 + (xyz(m.x[n.y]) - xyz(m.prev[n.y])) * w1 + (xyz(m.x[n.z]) - xyz(m.prev[n.z])) * w2 + (xyz(m.x[n.w]) - xyz(m.prev[n.w])) * w3;
                for (int j = 0; j < 8; ++j) give(m, o.node[j], o.w[j], push, moved, s.friction, size);
                give(m, n.x, w0, -push, o.moved, s.friction, size);
                give(m, n.y, w1, -push, o.moved, s.friction, size);
                give(m, n.z, w2, -push, o.moved, s.friction, size);
                give(m, n.w, w3, -push, o.moved, s.friction, size);
                return;
            }
        });
        each(m.rest.size(), [&](int i) {
            auto* sum = &m.sums[std::size_t(i) * 8];
            const V3    push   = V3{static_cast<float>(sum[0]), static_cast<float>(sum[1]), static_cast<float>(sum[2])} * (size / kUnit);
            const V3    theirs = V3{static_cast<float>(sum[4]), static_cast<float>(sum[5]), static_cast<float>(sum[6])} * (size / kUnit);
            const float all = static_cast<float>(sum[3]) / kUnit, grip = static_cast<float>(sum[7]) / kUnit;
            std::fill(sum, sum + 8, 0);
            if (all < 1e-5f || m.info[i].w >= 0.f) return;
            const float over = std::max(all, kLeast), far = length(push) / over;
            if (far < 1e-9f) return;
            // As for the balls above: pushed out, not thrown out, and held back along the surface.
            const V3    N = push * (1.f / (over * far)), before = xyz(m.prev[i]);
            V3          p = xyz(m.x[i]) + N * far;
            const V3    rel = p - before - theirs * (1.f / all), slip = rel - N * dot(rel, N);
            const float side = length(slip);
            if (side > 1e-9f) p += slip * (-std::min(1.f, grip * far / (all * side)) * all / over);
            m.x[i]    = f4(p);
            m.prev[i] = f4(before + N * std::clamp(dot(rel, N), 0.f, far), 1.f);
        });
    }

    void wake(SoftMesh::Impl& m) {
        m.x = m.prev = m.carry = m.moved = std::vector<F4>(m.rest.size());
        m.deform.assign(m.rest.size() * 3, {});
        m.corr.assign(m.tets.size() * 4, {});
        m.rot.assign(m.tets.size() * 2, {});
        m.body.assign(m.parts.size() * 3, {});
        m.touch.assign(m.balls.size() * 3, {});
        placeNodes(m, {});
    }

    void run(SoftMesh::Impl& m, const Step& step) {
        for (const auto& p : step.placements) placeNodes(m, p);
        const auto& s = step.data;
        if (s.partContact == kSurface) {
            m.cut(step);
            m.sums.assign(m.rest.size() * 8, 0);
        }
        for (std::uint32_t k = 0; k < s.substeps; ++k) {
            if (s.partContact == kSurface && k % kLook == 0) {
                deformations(m);
                lookAround(m, kLook);
            }
            fitRigid(m, s);
            predict(m, step, k);
            for (std::uint32_t i = 0; i < s.iterations; ++i) {
                solveTets(m, step, k, i == 0);
                applyCorrections(m);
            }
            if (s.partContact == kSurface) touchSurface(m, step, k);
            else if (!step.colliders.empty() || s.partContact != kNodes) collide(m, step, k);
        }
    }

}// namespace

F4 softmesh::quaternionOf(const std::array<float, 12>& r) {
    const float m00 = r[0], m01 = r[1], m02 = r[2], m10 = r[4], m11 = r[5], m12 = r[6], m20 = r[8], m21 = r[9], m22 = r[10];
    const float tr = m00 + m11 + m22;
    F4 q;
    if (tr > 0.f) {
        const float s = 2.f * std::sqrt(tr + 1.f);
        q = {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s};
    } else if (m00 > m11 && m00 > m22) {
        const float s = 2.f * std::sqrt(1.f + m00 - m11 - m22);
        q = {0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
    } else if (m11 > m22) {
        const float s = 2.f * std::sqrt(1.f + m11 - m00 - m22);
        q = {(m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s};
    } else {
        const float s = 2.f * std::sqrt(1.f + m22 - m00 - m11);
        q = {(m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s};
    }
    return quatUnit(q);
}

SoftMesh::Impl::Impl()                           = default;
SoftMesh::Impl::~Impl()                          = default;
SoftMesh::Impl& SoftMesh::Impl::operator=(Impl&&) noexcept = default;

bool SoftMesh::Impl::cut(const Step& step) {
    if (!cutter) return false;
    const auto& s = step.data;
    fitRigid(*this, s);
    std::vector<char> held(parts.size(), 0);
    for (std::size_t i = 0; i < info.size(); ++i) {
        if (info[i].w >= 0.f) held[static_cast<std::size_t>(rest[i].w)] = 1;
    }
    // They go on as they came, and what nothing holds or touches falls.
    const float       on = static_cast<float>(s.substeps) * s.was, dt = s.h * static_cast<float>(s.substeps);
    std::vector<Move> moves(parts.size());
    for (std::size_t p = 0; p < moves.size(); ++p) {
        const V3 fall = held[p] || body[p * 3 + 1].w > 0.f ? V3{} : v3(s.gravity) * (0.5f * dt * dt);
        const V3 at = xyz(body[p * 3]), along = xyz(body[p * 3 + 1]) * on + fall, turn = xyz(body[p * 3 + 2]) * on;
        moves[p]    = {{at.x, at.y, at.z}, {along.x, along.y, along.z}, {turn.x, turn.y, turn.z}};
    }
    return cutter->cut(step.blades, moves);
}

void SoftMesh::Impl::dress(SoftMesh& mesh, bool anew) {

    const auto& verts = cutter->vertices();
    const auto& tris  = cutter->triangles();
    const auto  old   = mesh.geometry();
    const bool  uv = old && old->hasAttribute("uv"), color = old && old->hasAttribute("color");
    std::size_t corners[2]{};
    for (const auto& t : tris) corners[t.inner] += 3;
    const std::size_t count[2] = {outer, verts.size() - outer};

    // With room for twice as much when it is new, and to begin with for a few faces: new buffers cost a frame.
    const auto fits = [&](const std::shared_ptr<BufferGeometry>& g, int which) {
        const auto* pos = g ? g->getAttribute<float>("position") : nullptr;
        if (!anew && pos && g->getIndex() && static_cast<std::size_t>(pos->count()) >= count[which] && static_cast<std::size_t>(g->getIndex()->count()) >= corners[which]) return g;
        const std::size_t nv = std::max<std::size_t>(count[which] * 2, 8192), ni = std::max<std::size_t>(corners[which] * 2, 6 * nv);
        auto out = BufferGeometry::create();
        out->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(nv * 3), 3));
        out->setAttribute("normal", FloatBufferAttribute::create(std::vector<float>(nv * 3), 3));
        if (uv || which == 1) out->setAttribute("uv", FloatBufferAttribute::create(std::vector<float>(nv * 2), 2));
        if (color && which == 0) out->setAttribute("color", FloatBufferAttribute::create(std::vector<float>(nv * 3), 3));
        out->setIndex(std::vector<unsigned int>(ni, 0u));
        for (std::size_t i = 0; i < nv; ++i) {// at rest, and what is not used yet at one of its corners
            out->getAttribute<float>("position")->setXYZ(i, rest[0].x, rest[0].y, rest[0].z);
            out->getAttribute<float>("normal")->setXYZ(i, 0.f, 1.f, 0.f);
        }
        return out;
    };
    const std::shared_ptr<BufferGeometry> into[2] = {fits(old, 0), fits(inside->geometry(), 1)};

    std::vector<unsigned int> place(verts.size());
    unsigned int              next[2]{};
    for (std::size_t v = 0; v < verts.size(); ++v) place[v] = next[verts[v].inner]++;
    for (int which = 0; which < 2; ++which) {
        auto& g   = *into[which];
        auto* pos = g.getAttribute<float>("position");
        auto* nrm = g.getAttribute<float>("normal");
        auto* map = g.getAttribute<float>("uv");
        auto* col = g.getAttribute<float>("color");
        for (std::size_t v = 0; v < verts.size(); ++v) {
            const auto& V = verts[v];
            if (V.inner != which) continue;
            const auto i = place[v];
            if (into[which] != (which ? inside->geometry() : old)) {
                pos->setXYZ(i, static_cast<float>(V.X.x), static_cast<float>(V.X.y), static_cast<float>(V.X.z));
                nrm->setXYZ(i, static_cast<float>(V.N.x), static_cast<float>(V.N.y), static_cast<float>(V.N.z));
            }
            if (map) map->setXY(i, V.u, V.v);
            if (col) col->setXYZ(i, V.r, V.g, V.b);
        }
        auto&       index = g.getIndex()->array();
        std::size_t k     = 0;
        for (const auto& t : tris) {
            if (t.inner != which) continue;
            for (const int v : t.v) index[k++] = place[v];
        }
        std::fill(index.begin() + static_cast<std::ptrdiff_t>(k), index.end(), 0u);// nothing, for who reads all of it
        g.setDrawRange(0, static_cast<int>(k));
        g.getIndex()->needsUpdate();
        if (map) map->needsUpdate();
        if (col) col->needsUpdate();
    }
    if (into[0] != old) mesh.setGeometry(into[0]);
    if (into[1] != inside->geometry()) inside->setGeometry(into[1]);
}

std::vector<Step> SoftMesh::Impl::takeSteps() {
    auto out = std::exchange(queue, {});
    if (!placements.empty()) {
        Step only;// put somewhere and not stepped since
        only.placements = std::exchange(placements, {});
        if (!(lastH > 0.f)) lastH = 1.f / 480.f;// the step to come rescales it to its own
        for (auto& p : only.placements) p.span = lastH;
        out.push_back(std::move(only));
    }
    return out;
}

void SoftMesh::Impl::learnNodes(const F4* positions) {
    nodes.resize(rest.size());
    for (std::size_t i = 0; i < rest.size(); ++i) nodes[i].set(positions[i].x, positions[i].y, positions[i].z);
}

SoftMesh::SoftMesh(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material,
                   const Params& params)
    : Mesh(geometry, material), params(params), pimpl_(std::make_unique<Impl>()) {

    if (!geometry) throw std::invalid_argument("SoftMesh: no geometry");
    if (!geometry->hasAttribute("normal")) geometry->computeVertexNormals();
    auto& m = *pimpl_;
    buildCage(m, *geometry, params);
    this->params.firmness = nullptr;
    m.nodes.resize(m.rest.size());
    for (std::size_t i = 0; i < m.rest.size(); ++i) m.nodes[i].set(m.rest[i].x, m.rest[i].y, m.rest[i].z);
    muscles.resize(m.parts.size());
    // The bounds of the geometry are those of the shape at rest, wherever the body has gone since.
    frustumCulled = false;

    if (params.inside) {
        if (m.parts.size() != 1 || params.hollow) throw std::invalid_argument("SoftMesh: a body that can be cut is in one part, and filled");
        wake(m);
        m.cutter       = std::make_unique<cut::Cutter>(*this, m, params.insideUv);
        m.inside       = std::make_shared<Inside>(BufferGeometry::create(), params.inside);
        m.inside->body = this;
        m.inside->name = "inside";
        m.inside->frustumCulled = false;
        m.dress(*this, true);
        add(m.inside);
    }
}

SoftMesh::~SoftMesh() = default;

std::shared_ptr<SoftMesh> SoftMesh::create(const std::shared_ptr<BufferGeometry>& geometry,
                                           const std::shared_ptr<Material>& material) {
    return create(geometry, material, Params{});
}

std::shared_ptr<SoftMesh> SoftMesh::create(const std::shared_ptr<BufferGeometry>& geometry,
                                           const std::shared_ptr<Material>& material, const Params& params) {
    return std::make_shared<SoftMesh>(geometry, material, params);
}

const std::string& SoftMesh::type() const {
    static const std::string typeName = "SoftMesh";
    return typeName;
}

int SoftMesh::addFrame(const Matrix4& pose) {
    pimpl_->frames.push_back(pose);
    pimpl_->framesBefore.push_back(pose);
    return static_cast<int>(pimpl_->frames.size()) - 1;
}

void SoftMesh::setFrame(int i, const Matrix4& pose) {
    if (i < 0 || i >= static_cast<int>(pimpl_->frames.size())) throw std::out_of_range("SoftMesh::setFrame: no such frame");
    pimpl_->frames[i] = pose;
}

int SoftMesh::pin(const std::function<bool(const Vector3&)>& where, const Matrix4& pose) {
    const int frame = addFrame(pose);
    auto&     m     = *pimpl_;
    const auto held = static_cast<float>(frame);
    for (std::size_t i = 0; i < m.rest.size(); ++i) {
        if (where({m.rest[i].x, m.rest[i].y, m.rest[i].z})) m.info[i].w = held;
    }
    for (const auto& s : m.skin) {
        const U4* c = &m.cells[std::size_t(std::bit_cast<std::uint32_t>(s.w)) * 2];
        const V3  p = xyz(m.rest[c[0].x]) + xyz(s) * m.cellOf(c[0].x);
        if (!where({p.x, p.y, p.z})) continue;
        for (const auto n : {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w}) m.info[n].w = held;
    }
    return frame;
}

void SoftMesh::release(int frame) {
    for (auto& n : pimpl_->info) {
        if (n.w == static_cast<float>(frame)) n.w = -1.f;
    }
}

void SoftMesh::place(const Matrix4& pose, int part, const Vector3& velocity) {
    Placement p;
    p.part = part;
    F4 rows[3];
    rowsOf(pose, rows);
    for (int i = 0; i < 3; ++i) {
        p.rows[i * 4]     = rows[i].x;
        p.rows[i * 4 + 1] = rows[i].y;
        p.rows[i * 4 + 2] = rows[i].z;
        p.rows[i * 4 + 3] = rows[i].w;
    }
    p.velocity    = {velocity.x, velocity.y, velocity.z};
    pimpl_->begun = false;
    if (part < 0) pimpl_->placements.clear();
    pimpl_->placements.push_back(p);
    pimpl_->placed = true;
}

void SoftMesh::step(float dt) {
    if (!(dt >= 0.f)) return;
    dt      = std::min(dt, kLongestStep);
    auto& m = *pimpl_;

    // A body that is held and was never placed starts where the first frame that holds it is, not at the origin.
    bool restarted = !m.placements.empty() && m.placements.front().part < 0;
    if (!m.stepped && !m.placed) {
        int first = -1;
        for (const auto& n : m.info) {
            if (n.w >= 0.f && (first < 0 || n.w < static_cast<float>(first))) first = static_cast<int>(n.w);
        }
        if (first >= 0) place(m.frames[first]);
        restarted = true;
    }
    if (dt == 0.f || (!m.begun && (restarted || !m.stepped))) {
        m.framesBefore = m.frames;
        m.lastMuscles  = muscles;
        m.lastBlades   = blades;
    }
    m.begun = dt == 0.f;
    if (m.begun) return;

    if (!blades.empty() && !m.cutter) throw std::invalid_argument("SoftMesh: blades only cut a body made with an inside material");
    if (m.inside) {
        m.inside->castShadow    = castShadow;
        m.inside->receiveShadow = receiveShadow;
    }

    Step  s;
    auto& d     = s.data;
    d.substeps  = static_cast<std::uint32_t>(std::clamp(std::ceil(dt / std::max(params.maxSubstep, 1e-4f) - 1e-3f), 1.f, 1000.f));
    d.h         = dt / static_cast<float>(d.substeps);
    d.was       = m.lastH > 0.f ? d.h / m.lastH : 1.f;
    m.lastH     = d.h;
    const float E = std::max(params.youngsModulus, 1.f), nu = std::clamp(params.poissonRatio, 0.f, 0.499f);
    d.mu         = E / (2.f * (1.f + nu));
    d.lambda     = std::max(E * nu / ((1.f + nu) * (1.f - 2.f * nu)), 1e-3f * E);
    d.gamma      = std::max(params.viscosity, 0.f) / d.h;
    d.damp       = 1.f - std::exp(-std::max(params.damping, 0.f) * d.h);
    d.roll       = 1.f - std::exp(-std::max(params.rolling, 0.f) * d.h);
    d.drag       = std::max(params.drag, 0.f) * d.h;
    d.density    = std::max(params.density, 1e-3f);
    d.iterations = static_cast<std::uint32_t>(std::clamp(params.iterations, 1, 64));
    put(d.gravity, gravity);
    put(d.wind, wind);
    muscles.resize(m.parts.size());
    m.lastMuscles.resize(m.parts.size());
    const auto pulls = [](const Muscle& a) { return a.curvature != 0.f || a.stiffness > 0.f; };
    if (std::any_of(muscles.begin(), muscles.end(), pulls) || std::any_of(m.lastMuscles.begin(), m.lastMuscles.end(), pulls)) {
        for (std::size_t i = 0; i < muscles.size(); ++i) {
            const auto &now = muscles[i], &was = m.lastMuscles[i];
            MuscleData  o{};
            Vector3     axis = now.axis, side = now.side;
            put(o.origin, now.origin);
            put(o.axis, axis.normalize());
            put(o.side, side.normalize());
            o.waveNumber = now.waveNumber;
            o.curvature0 = was.curvature;
            o.curvature1 = now.curvature;
            o.phase0     = was.phase;
            o.phase1     = now.phase;
            o.firm0      = std::max(was.stiffness, 0.f) / E;
            o.firm1      = std::max(now.stiffness, 0.f) / E;
            s.muscles.push_back(o);
        }
    }
    d.muscles     = static_cast<std::uint32_t>(s.muscles.size());
    m.lastMuscles = muscles;
    d.partContact = m.cutter ? kSurface : params.partContact && !m.balls.empty() ? kBalls : kNodes;
    d.friction    = std::max(params.friction, 0.f);
    for (std::size_t i = 0; i < blades.size(); ++i) {
        const auto &now = blades[i], &was = i < m.lastBlades.size() ? m.lastBlades[i] : now;
        if (std::max(now.frame, was.frame) >= static_cast<int>(m.frames.size())) throw std::out_of_range("SoftMesh: a blade names a frame there is not");
        BladeData  o{};
        const auto stand = [](const Blade& b, const std::vector<Matrix4>& frames, float* a, float* e, float* back) {
            Vector3 p = b.a, q = b.b, up = b.back;
            if (b.frame >= 0) {
                p.applyMatrix4(frames[b.frame]);
                q.applyMatrix4(frames[b.frame]);
                up.transformDirection(frames[b.frame]);
            }
            Vector3 along = q - p;
            along.normalize();
            up -= along * up.dot(along);
            put(a, p);
            put(e, q);
            put(back, up.normalize());
        };
        stand(was, m.framesBefore, o.a, o.b, o.back);
        stand(now, m.frames, o.a1, o.b1, o.back1);
        o.height   = now.height;
        o.half     = 0.5f * now.thickness;
        o.slope    = o.half / std::max(now.bevel, 1e-6f);
        o.friction = now.friction;
        if (now.a.distanceTo(now.b) < 1e-6f || !(v3(o.back1).y * 0.f == 0.f) || length(v3(o.back1)) < 0.5f) throw std::invalid_argument("SoftMesh: a blade without an edge, or whose back is along it");
        s.blades.push_back(o);
    }
    d.blades     = static_cast<std::uint32_t>(s.blades.size());
    m.lastBlades = blades;

    s.frames.resize(m.frames.size());
    for (std::size_t i = 0; i < m.frames.size(); ++i) {
        rowsOf(m.framesBefore[i], s.frames[i].from);
        rowsOf(m.frames[i], s.frames[i].to);
    }
    m.framesBefore = m.frames;
    for (const auto& c : colliders) {
        if (c.frame >= static_cast<int>(m.frames.size())) throw std::out_of_range("SoftMesh: a collider names a frame there is not");
        ColliderData o{};
        Vector3 b = c.b;
        if (c.shape == Collider::Shape::Plane) b.normalize();
        put(o.a, c.a);
        put(o.b, b);
        o.radius   = c.shape == Collider::Shape::Plane ? 0.f : c.radius;
        o.friction = c.friction;
        o.shape    = static_cast<std::int32_t>(c.shape);
        o.frame    = c.frame;
        s.colliders.push_back(o);
    }
    d.colliders  = static_cast<std::uint32_t>(s.colliders.size());
    s.placements = std::exchange(m.placements, {});
    for (auto& p : s.placements) p.span = d.h / d.was;
    m.stepped    = true;

    if (m.queue.size() >= kMostQueued) {
        // Nobody draws it. What it would have done is given up, and it starts again from rest where it now belongs.
        m.queue.clear();
        if (s.placements.empty()) {
            Placement p;
            int       held = -1;
            for (const auto& n : m.info) {
                if (n.w >= 0.f) {
                    held = static_cast<int>(n.w);
                    break;
                }
            }
            if (held >= 0) {
                for (int i = 0; i < 3; ++i) {
                    const F4& r = s.frames[held].to[i];
                    p.rows[i * 4] = r.x; p.rows[i * 4 + 1] = r.y; p.rows[i * 4 + 2] = r.z; p.rows[i * 4 + 3] = r.w;
                }
                s.placements.push_back(p);
            }
        }
    }
    m.queue.push_back(std::move(s));
}

void SoftMesh::solve() {
    auto& m     = *pimpl_;
    auto  steps = m.takeSteps();
    if (m.x.empty()) wake(m);
    else if (steps.empty() && m.solved) return;
    m.solved = true;
    const auto version = m.version;
    for (const auto& s : steps) run(m, s);
    deformations(m);
    if (m.version != version) {
        m.dress(*this);
        m.nodeWas.clear();
        m.cellWas.clear();
    }

    const auto write = [&](BufferGeometry& g, std::size_t from, std::size_t count) {
        auto* pos = g.getAttribute<float>("position");
        auto* nrm = g.getAttribute<float>("normal");
        if (!pos || !nrm || static_cast<std::size_t>(pos->count()) < count) return;
        auto& p = pos->array();
        auto& n = nrm->array();
        each(count, [&](int v) {
            V3 at, up;
            skinVertex(m, from + static_cast<std::size_t>(v), at, up);
            p[v * 3] = at.x; p[v * 3 + 1] = at.y; p[v * 3 + 2] = at.z;
            n[v * 3] = up.x; n[v * 3 + 1] = up.y; n[v * 3 + 2] = up.z;
        });
        pos->needsUpdate();
        nrm->needsUpdate();
    };
    if (m.cutter) {
        write(*geometry(), 0, m.outer);
        if (m.skin.size() > m.outer) write(*m.inside->geometry(), m.outer, m.skin.size() - m.outer);
    } else if (static_cast<std::size_t>(geometry()->getAttribute<float>("position")->count()) == m.skin.size()) {
        write(*geometry(), 0, m.skin.size());
    }
    m.learnNodes(m.x.data());
}

std::size_t SoftMesh::nodeCount() const { return pimpl_->rest.size(); }

std::size_t SoftMesh::tetCount() const { return pimpl_->tets.size(); }

const std::vector<Vector3>& SoftMesh::nodes() const { return pimpl_->nodes; }

int SoftMesh::partCount() const { return static_cast<int>(pimpl_->parts.size()); }

Vector3 SoftMesh::center(int part) const {
    const auto& m = *pimpl_;
    if (part >= partCount()) throw std::out_of_range("SoftMesh::center: no such part");
    double      x = 0, y = 0, z = 0, all = 0;
    const auto  from = part < 0 ? 0u : m.parts[part].x;
    const auto  to   = part < 0 ? m.nodes.size() : from + std::size_t(m.parts[part].y);
    for (std::size_t i = from; i < to; ++i) {
        const double w = m.info[i].x;
        x += w * m.nodes[i].x;
        y += w * m.nodes[i].y;
        z += w * m.nodes[i].z;
        all += w;
    }
    return {static_cast<float>(x / all), static_cast<float>(y / all), static_cast<float>(z / all)};
}

std::shared_ptr<Mesh> SoftMesh::inside() const { return pimpl_->inside; }

float SoftMesh::volume(int part) const {
    const auto& m = *pimpl_;
    if (part >= partCount()) throw std::out_of_range("SoftMesh::volume: no such part");
    double     all  = 0;
    const auto from = part < 0 ? 0u : m.parts[part].x;
    const auto to   = part < 0 ? m.info.size() : from + std::size_t(m.parts[part].y);
    for (std::size_t i = from; i < to; ++i) all += m.info[i].x;
    return static_cast<float>(all);
}

void SoftMesh::copy(const Object3D& source, bool recursive) {
    Mesh::copy(source, recursive);

    if (const auto soft = source.as<SoftMesh>()) {
        params    = soft->params;
        gravity   = soft->gravity;
        wind      = soft->wind;
        muscles   = soft->muscles;
        colliders = soft->colliders;
        blades    = soft->blades;
        // The cage, the frames and what they hold; the copy starts at rest, in the pieces it was cut into.
        const auto& from   = *soft->pimpl_;
        auto&       to     = *pimpl_;
        auto        inside = to.inside;
        to                 = Impl{};
        to.rest          = from.rest;
        to.info          = from.info;
        to.nodeStart     = from.nodeStart;
        to.nodeTets      = from.nodeTets;
        to.tets          = from.tets;
        to.dmInv         = from.dmInv;
        to.tetVolume     = from.tetVolume;
        to.tetFirm       = from.tetFirm;
        to.cells         = from.cells;
        to.skin          = from.skin;
        to.skinNormal    = from.skinNormal;
        to.parts         = from.parts;
        to.balls         = from.balls;
        to.ballOf        = from.ballOf;
        to.ballStart     = from.ballStart;
        to.nodeBalls     = from.nodeBalls;
        to.frames = to.framesBefore = from.frames;
        to.nodes.resize(to.rest.size());
        for (std::size_t i = 0; i < to.rest.size(); ++i) to.nodes[i].set(to.rest[i].x, to.rest[i].y, to.rest[i].z);
        if (from.cutter) {
            to.points = from.points;
            to.outer  = from.outer;
            to.inside = inside;
            wake(to);
            to.cutter = std::make_unique<cut::Cutter>(*from.cutter, to);
            to.dress(*this, true);
            // The source's child was copied with it, and is not wanted.
            std::vector<Object3D*> strays;
            for (auto* c : children) {
                if (const auto* i = dynamic_cast<Inside*>(c); i && i != inside.get()) strays.push_back(c);
            }
            for (auto* c : strays) remove(*c);
            return;
        }
        // Vertices of its own, for its own motion, and at rest: the source's may have moved (solve()).
        auto  own = source.geometry()->clone();
        auto* pos = own->getAttribute<float>("position");
        auto* nrm = own->getAttribute<float>("normal");
        for (std::size_t v = 0; v < to.skin.size(); ++v) {
            const auto corner = to.cells[std::size_t(std::bit_cast<std::uint32_t>(to.skin[v].w)) * 2].x;
            const V3   p      = xyz(to.rest[corner]) + xyz(to.skin[v]) * to.cellOf(corner);
            pos->setXYZ(v, p.x, p.y, p.z);
            nrm->setXYZ(v, to.skinNormal[v].x, to.skinNormal[v].y, to.skinNormal[v].z);
        }
        setGeometry(own);
    }
}

std::shared_ptr<Object3D> SoftMesh::createDefault() {
    // copy() puts the source's cage and vertices in place of these.
    if (!pimpl_->cutter) return std::make_shared<SoftMesh>(geometry(), material(), params);
    Params small = params;
    small.cells  = 2;
    return std::make_shared<SoftMesh>(BoxGeometry::create(), material(), small);
}
