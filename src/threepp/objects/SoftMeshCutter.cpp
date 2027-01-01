#include "SoftMeshCutter.hpp"

#include "SoftMeshTriangulation.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <bit>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>

using namespace threepp;
using namespace threepp::softmesh;
using namespace threepp::softmesh::cut;

namespace {

    // A sample is i + 4 j + 16 k in its cell. Those with a next one in the cell, along x, y and z:
    constexpr std::uint64_t kLow[3]  = {0x7777777777777777ull, 0x0fff0fff0fff0fffull, 0x0000ffffffffffffull};
    constexpr int           kStep[3] = {1, 4, 16};
    constexpr int           kCrumb   = 8;  // samples: a group of no more than that holds on to nothing by itself
    constexpr double        kBeside  = .02;// of q: how far in the flesh a probe is
    constexpr double        kPast    = 2.; // cells: how far past the flesh a sheet goes on
    constexpr double        kJoin    = 1e-4;// cells: corners of the skin nearer than this are one
    constexpr double        kAhead   = .35;// of the way aside: how far forward a blade goes at least where it begins to cut
    constexpr double        kEdge    = .5;  // cells: no edge of the skin is longer
    constexpr double        kShift   = 1e-3;// cells: how far a sheet is moved aside, all of it (10 um in a cell of 1 cm)
    constexpr std::size_t   kBefore  = 6;  // times a cut was closed that can be gone back behind
    constexpr double        kFollow  = 1.5;// cells of the way, over which it follows the blade sideways

    V3 v3(const F4& f) { return {f.x, f.y, f.z}; }
    V3 v3(const float* f) { return {f[0], f[1], f[2]}; }
    F4 f4(const V3& v, float w = 0.f) { return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z), w}; }

    // An order of places, so that an edge is looked at the same way from both its triangles.
    bool comesFirst(const V3& a, const V3& b) { return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z; }

    template<class Fn>
    void each(int n, Fn&& fn, int grain = 32) {
        ThreadPool::shared().parallelFor(0, n, fn, grain);
    }

    struct Sets {
        std::vector<int> up;
        explicit Sets(std::size_t n): up(n) { std::iota(up.begin(), up.end(), 0); }
        int root(int i) {
            while (up[i] != i) i = up[i] = up[up[i]];
            return i;
        }
        void join(int a, int b) {
            a = root(a), b = root(b);
            if (a != b) up[std::max(a, b)] = std::min(a, b);
        }
    };

    // Cuts a flat outline into triangles, the roundest there are.
    void slice(const std::vector<int>& id, const std::vector<V3>& X, const V3& N, std::vector<std::array<int, 3>>& out) {
        const int n = static_cast<int>(id.size());
        if (n < 3) return;
        double     cost[12][12]{};
        int        by[12][12]{};
        const auto price = [&](int i, int j, int k) {
            const V3     a = X[j] - X[i], b = X[k] - X[i], c = X[k] - X[j];
            const double area = dot(cross(a, b), N), e = std::max({dot(a, a), dot(b, b), dot(c, c)});
            return area > 1e-9 * e ? e / area : 1e12;
        };
        for (int len = 2; len < n; ++len)
            for (int i = 0; i + len < n; ++i) {
                const int j = i + len;
                cost[i][j]  = 1e300;
                for (int k = i + 1; k < j; ++k) {
                    const double c = cost[i][k] + cost[k][j] + price(i, k, j);
                    if (c < cost[i][j]) cost[i][j] = c, by[i][j] = k;
                }
            }
        std::vector<std::pair<int, int>> open{{0, n - 1}};
        while (!open.empty()) {
            const auto [i, j] = open.back();
            open.pop_back();
            if (j - i < 2) continue;
            const int k = by[i][j];
            out.push_back({id[i], id[k], id[j]});
            open.emplace_back(i, k);
            open.emplace_back(k, j);
        }
    }

    int count(std::uint64_t m) { return std::popcount(m); }

    // What the skin has on it, of a point between others.
    void blend(Vert& v, std::initializer_list<const Vert*> of, std::initializer_list<double> shares) {
        float       sum[5]{};
        const auto* share = shares.begin();
        for (const Vert* o : of) {
            const auto  w = static_cast<float>(*share++);
            const float from[5] = {o->u, o->v, o->r, o->g, o->b};
            for (int i = 0; i < 5; ++i) sum[i] += from[i] * w;
        }
        v.u = sum[0], v.v = sum[1], v.r = sum[2], v.g = sum[3], v.b = sum[4];
    }

}// namespace

// ── set up ──────────────────────────────────────────────────────────────────────────────────────────────────────────

Cutter::Cutter(SoftMesh& body, SoftMesh::Impl& model, const std::function<Vector2(const Vector3&)>& uvOf): m_(model) {

    uvOf_ = uvOf;
    h = m_.cellOf(0);
    q = h / 4;
    Box all;
    for (const auto& r : m_.rest) all.add(v3(r));
    o_ = all.lo;
    for (int i = 0; i < 3; ++i) n_[i] = static_cast<int>(std::lround((all.hi[i] - all.lo[i]) / h));

    const int nc = static_cast<int>(m_.cells.size() / 2);
    cellAt_.assign(std::size_t(n_[0]) * n_[1] * n_[2], -1);
    cells_.resize(nc);
    groups.resize(nc);
    for (int c = 0; c < nc; ++c) {
        Cell&               C = cells_[c];
        const U4 &          l = m_.cells[c * 2], &u = m_.cells[c * 2 + 1];
        const std::uint32_t node[8] = {l.x, l.y, l.z, l.w, u.x, u.y, u.z, u.w};
        const V3            at = v3(m_.rest[node[0]]);
        for (int i = 0; i < 3; ++i) C.g[i] = static_cast<int>(std::lround((at[i] - o_[i]) / h));
        cellAt_[C.g[0] + n_[0] * (C.g[1] + n_[1] * C.g[2])] = c;
        for (int k = 0; k < 8; ++k) C.z[k] = m_.info[node[k]].z;
        for (int t = 0; t < 5; ++t) {
            const int id = c * 5 + t;
            C.volume[t]  = m_.tetVolume[id];
            C.firm[t]    = m_.tetFirm[id];
            for (int i = 0; i < 3; ++i) C.inverse[t * 3 + i] = m_.dmInv[id * 3 + i];
            const U4&           tet = m_.tets[id];
            const std::uint32_t v[4] = {tet.x, tet.y, tet.z, tet.w};
            for (int k = 0; k < 4; ++k) C.corner[t][k] = static_cast<std::uint8_t>(std::find(node, node + 8, v[k]) - node);
        }
        for (int s = 0; s < 64; ++s) {
            const double a = ((s & 3) + .5) / 4, b = (((s >> 2) & 3) + .5) / 4, e = ((s >> 4) + .5) / 4;
            double       d = 0;
            for (int k = 0; k < 8; ++k) d += C.z[k] * ((k & 1) ? a : 1 - a) * ((k & 2) ? b : 1 - b) * ((k & 4) ? e : 1 - e);
            if (d < 0) C.inside |= 1ull << s;
        }
        if (!C.inside) C.inside = ~0ull;
        C.groups       = {c};
        groups[c].cell = c;
        groups[c].mask = C.inside;
        std::copy(node, node + 8, groups[c].node);
    }
    for (int k = 0; k < 8; ++k) {
        std::iota(nearest_[k].begin(), nearest_[k].end(), std::uint8_t(0));
        const auto far = [k](int s) {
            const double a = ((s & 3) + .5) - 4 * (k & 1), b = (((s >> 2) & 3) + .5) - 4 * ((k >> 1) & 1), c = ((s >> 4) + .5) - 4 * (k >> 2);
            return a * a + b * b + c * c;
        };
        std::stable_sort(nearest_[k].begin(), nearest_[k].end(), [&](int a, int b) { return far(a) < far(b); });
    }
    // Cells that touch at a face no link goes across, or only at an edge or a corner: joined aslant, or nothing would hold them.
    const auto closest = [&](int c, int d) {
        Aslant best;
        double d2 = 1e30;
        for (std::uint64_t i = cells_[c].inside; i; i &= i - 1)
            for (std::uint64_t j = cells_[d].inside; j; j &= j - 1) {
                const int a = c * 64 + std::countr_zero(i), b = d * 64 + std::countr_zero(j);
                const V3  e = place(a) - place(b);
                if (const double l = dot(e, e); l < d2) d2 = l, best = {a, b};
            }
        return best;
    };
    for (int c = 0; c < nc; ++c) {
        const int* g = cells_[c].g;
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const int d = cellAt(g[0] + x, g[1] + y, g[2] + z);
                    if (d <= c) continue;
                    if (std::abs(x) + std::abs(y) + std::abs(z) == 1) {
                        const int           a = x ? 0 : y ? 1 : 2;
                        const bool          up = x + y + z > 0;
                        const std::uint64_t lo = cells_[up ? c : d].inside, hi = cells_[up ? d : c].inside;
                        if (!(lo & ~kLow[a] & (hi << (3 * kStep[a])))) aslant_.push_back(closest(c, d));
                        continue;
                    }
                    // by way of cells in between?
                    bool between = false;
                    if (x && cellAt(g[0] + x, g[1], g[2]) >= 0) between = true;
                    if (y && cellAt(g[0], g[1] + y, g[2]) >= 0) between = true;
                    if (z && cellAt(g[0], g[1], g[2] + z) >= 0) between = true;
                    if (!between) aslant_.push_back(closest(c, d));
                }
    }

    const std::size_t slots = std::size_t(n_[0] + 4) * (n_[1] + 4) * (n_[2] + 4);
    sheetNear_.resize(slots);
    triNear_.resize(slots);
    pointNear_.resize(slots);
    fresh_.assign(slots, 0);
    cornerNear_.resize(std::size_t(n_[0] + 1) * (n_[1] + 1) * (n_[2] + 1));

    // The surface.
    const auto& geo = *body.geometry();
    const auto *pos = geo.getAttribute<float>("position"), *nrm = geo.getAttribute<float>("normal"), *uv = geo.getAttribute<float>("uv"), *color = geo.getAttribute<float>("color"), *piece = geo.getAttribute<float>("part");
    // Faces that meet with vertices of their own (a box) have them in one place but for rounding: those are one point.
    const double                                  near = kJoin * h;
    std::map<std::array<long long, 4>, std::vector<int>> at;// by place and by body
    std::vector<V3>                               points;
    const auto                                    pointAt = [&](const V3& X, long long of) {
        std::array<long long, 4> c{0, 0, 0, of}, k = c;
        for (int i = 0; i < 3; ++i) c[i] = std::llround(X[i] / (4 * near));
        for (int n = 0; n < 27; ++n) {
            for (int i = 0, m = n; i < 3; ++i, m /= 3) k[i] = c[i] + (m % 3 + 1) % 3 - 1;// its own first
            const auto it = at.find(k);
            if (it == at.end()) continue;
            for (const int p : it->second) {
                if (length(points[p] - X) <= near) return p;
            }
        }
        points.push_back(X);
        at[c].push_back(static_cast<int>(points.size()) - 1);
        return static_cast<int>(points.size()) - 1;
    };
    for (int i = 0; i < static_cast<int>(pos->count()); ++i) {
        Vert v;
        v.topo = pointAt({pos->getX(i), pos->getY(i), pos->getZ(i)}, piece ? std::llround(piece->getX(i)) : 0);
        v.X    = points[v.topo];
        v.N    = {nrm->getX(i), nrm->getY(i), nrm->getZ(i)};
        if (uv) v.u = uv->getX(i), v.v = uv->getY(i);
        if (color) v.r = color->getX(i), v.g = color->getY(i), v.b = color->getZ(i);
        base_.push_back(v);
    }
    const auto* index = geo.getIndex();
    const int   corners = static_cast<int>(index ? index->count() : pos->count());
    for (int i = 0; i + 2 < corners; i += 3) {
        Tri t;
        for (int k = 0; k < 3; ++k) t.v[k] = index ? static_cast<int>(index->getX(i + k)) : i + k;
        const int a = base_[t.v[0]].topo, b = base_[t.v[1]].topo, c = base_[t.v[2]].topo;
        if (a != b && b != c && c != a) baseTris_.push_back(t);
    }
    basePoints_ = points_ = static_cast<int>(points.size());
    refine();

    deform();
    still_.resize(m_.info.size());
    for (std::size_t i = 0; i < still_.size(); ++i) still_[i] = m_.info[i].z;

    prepare();
    sampleOf_.assign(points_, -1);
    probeOf_.assign(points_, {});
    each(points_, [&](int p) {
        double most = -1;
        for (int j = aroundStart_[p]; j < aroundStart_[p + 1]; ++j) {
            const Tri& t = baseTris_[around_[j]];
            const Vert &a = base_[t.v[0]], &b = base_[t.v[1]], &c = base_[t.v[2]];
            const double area = length(cross(b.X - a.X, c.X - a.X));
            if (area <= most) continue;
            most = area;
            const V3     X = a.topo == p ? a.X : b.topo == p ? b.X : c.X, in = (a.X + b.X + c.X) * (1. / 3) - X;
            probeOf_[p]    = X + in * std::min(.3, .25 * q / std::max(length(in), 1e-12)) - unit(a.N + b.N + c.N) * (kBeside * q);
        }
        sampleOf_[p] = tie(probeOf_[p], {});
        });
    for (const int s : sampleOf_) {
        if (s < 0) throw std::invalid_argument("SoftMesh: the surface is not closed round what it holds, a blade cannot cut it");
    }
    gather();
    publish();
}

// It touches with the corners of its skin and bends with them, so none of its edges is longer than half a cell.
void Cutter::refine() {
    const double most = kEdge * h;
    for (bool again = true; again;) {
        again = false;
        std::map<std::pair<int, int>, int> middles, points;// by vertices, and by points: an edge can be two, on a seam
        const auto halved = [&](int a, int b) {
            if (length(base_[a].X - base_[b].X) <= most) return -1;
            const auto [it, isNew] = middles.try_emplace(std::minmax(a, b), static_cast<int>(base_.size()));
            if (isNew) {
                const Vert &A = base_[std::min(a, b)], &B = base_[std::max(a, b)];
                Vert        v = A;
                v.X    = (A.X + B.X) * .5;
                v.N    = unit(A.N + B.N);
                v.u    = (A.u + B.u) * .5f, v.v = (A.v + B.v) * .5f;
                v.r    = (A.r + B.r) * .5f, v.g = (A.g + B.g) * .5f, v.b = (A.b + B.b) * .5f;
                v.topo = points.try_emplace(std::minmax(A.topo, B.topo), points_).first->second;
                if (v.topo == points_) ++points_;
                base_.push_back(v);
            }
            return it->second;
        };
        std::vector<Tri> made;
        made.reserve(baseTris_.size() * 2);
        for (const Tri& t : baseTris_) {
            int m[3], n = 0;
            for (int k = 0; k < 3; ++k) n += (m[k] = halved(t.v[k], t.v[(k + 1) % 3])) >= 0;
            const auto add = [&](int a, int b, int c) {
                Tri o  = t;
                o.v[0] = a, o.v[1] = b, o.v[2] = c;
                made.push_back(o);
            };
            if (n == 0) {
                made.push_back(t);
                continue;
            }
            again = true;
            if (n == 3) {
                add(t.v[0], m[0], m[2]), add(m[0], t.v[1], m[1]), add(m[2], m[1], t.v[2]), add(m[0], m[1], m[2]);
                continue;
            }
            int k = 0;// turned so that the first edge is halved, and the last is not
            while (m[k] < 0 || m[(k + 2) % 3] >= 0) ++k;
            const int a = t.v[k], b = t.v[(k + 1) % 3], c = t.v[(k + 2) % 3], ab = m[k], bc = m[(k + 1) % 3];
            if (n == 1) {
                add(a, ab, c), add(ab, b, c);
            } else {
                add(ab, b, bc);
                if (length(base_[ab].X - base_[c].X) < length(base_[a].X - base_[bc].X)) add(a, ab, c), add(ab, bc, c);
                else add(a, ab, bc), add(a, bc, c);
            }
        }
        baseTris_.swap(made);
        basePoints_ = points_;
    }
}

V3 Cutter::place(int sample) const {
    const int s = sample & 63;
    return corner(cells_[sample >> 6]) + V3{(s & 3) + .5, ((s >> 2) & 3) + .5, (s >> 4) + .5} * q;
}

int Cutter::groupOf(int sample) const {
    if (sample < 0) return -1;
    for (const int g : cells_[sample >> 6].groups) {
        if (groups[g].mask >> (sample & 63) & 1) return g;
    }
    return -1;
}

void Cutter::cellRange(const Box& b, int lo[3], int hi[3]) const {
    for (int i = 0; i < 3; ++i) {
        lo[i] = std::clamp(static_cast<int>(std::floor((b.lo[i] - o_[i]) / h - 1e-6)), -2, n_[i] + 1);
        hi[i] = std::clamp(static_cast<int>(std::floor((b.hi[i] - o_[i]) / h + 1e-6)), -2, n_[i] + 1);
    }
}

void Cutter::prepare() {

    if (prepared_) return;
    prepared_    = true;
    const int nt = static_cast<int>(baseTris_.size());
    const auto topo = [&](int x) { return base_[baseTris_[x / 3].v[x % 3]].topo; };
    const auto next = [](int x) { return x - x % 3 + (x + 1) % 3; };

    aroundStart_.assign(basePoints_ + 1, 0);
    for (int x = 0; x < nt * 3; ++x) ++aroundStart_[topo(x) + 1];
    std::partial_sum(aroundStart_.begin(), aroundStart_.end(), aroundStart_.begin());
    around_.resize(nt * 3);
    auto put = aroundStart_;
    for (int x = 0; x < nt * 3; ++x) around_[put[topo(x)]++] = x / 3;

    std::vector<int> start(basePoints_ + 1, 0), item(nt * 3);
    for (int x = 0; x < nt * 3; ++x) ++start[std::min(topo(x), topo(next(x))) + 1];
    std::partial_sum(start.begin(), start.end(), start.begin());
    put = start;
    for (int x = 0; x < nt * 3; ++x) item[put[std::min(topo(x), topo(next(x)))]++] = x;
    edges_.clear();
    triEdge_.assign(nt * 3, -1);
    for (int p = 0; p < basePoints_; ++p)
        for (int i = start[p]; i < start[p + 1]; ++i) {
            const int x = item[i];
            if (triEdge_[x] >= 0) continue;
            int mate = -1;
            for (int j = i + 1; j < start[p + 1] && mate < 0; ++j) {
                const int y = item[j];
                if (triEdge_[y] < 0 && topo(y) == topo(next(x)) && topo(next(y)) == topo(x)) mate = y;
            }
            Edge e;
            e.a = baseTris_[x / 3].v[x % 3];
            e.b = baseTris_[x / 3].v[(x + 1) % 3];
            if (comesFirst(base_[e.b].X, base_[e.a].X)) std::swap(e.a, e.b);
            e.t[0]      = x / 3;
            triEdge_[x] = static_cast<int>(edges_.size());
            if (mate >= 0) e.t[1] = mate / 3, triEdge_[mate] = triEdge_[x];
            edges_.push_back(e);
        }

    for (auto& l : triNear_) l.clear();
    for (auto& l : pointNear_) l.clear();
    baseBox_.assign(nt, {});
    int lo[3], hi[3];
    for (int t = 0; t < nt; ++t) {
        for (const int v : baseTris_[t].v) baseBox_[t].add(base_[v].X);
        cellRange(baseBox_[t], lo, hi);
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x) triNear_[slot(x, y, z)].push_back(t);
    }
    std::vector<char> seen(basePoints_, 0);
    for (const auto& v : base_) {
        if (seen[v.topo] || aroundStart_[v.topo] == aroundStart_[v.topo + 1]) continue;
        seen[v.topo] = 1;
        Box b;
        b.add(v.X);
        cellRange(b, lo, hi);
        pointNear_[slot(lo[0], lo[1], lo[2])].push_back(v.topo);
    }
    hitBy_.assign(nt, -1);
    stamp_.assign(edges_.size(), 0u);
    mark_ = 0;
}

// ── between the body as it is and as it was at rest ─────────────────────────────────────────────────────────────────

V3 Cutter::warp(const Group& g, const V3& at, V3* J) const {
    V3 p;
    if (J) J[0] = J[1] = J[2] = {};
    for (int k = 0; k < 8; ++k) {
        const double o[3] = {double(k & 1), double((k >> 1) & 1), double(k >> 2)};
        const double w[3] = {o[0] > 0 ? at.x : 1 - at.x, o[1] > 0 ? at.y : 1 - at.y, o[2] > 0 ? at.z : 1 - at.z};
        const V3     d    = V3{at.x - o[0], at.y - o[1], at.z - o[2]} * h;
        const F4*    F    = &m_.deform[g.node[k] * 3];
        const V3     f0 = v3(F[0]), f1 = v3(F[1]), f2 = v3(F[2]);
        const V3     x = v3(m_.x[g.node[k]]) + f0 * d.x + f1 * d.y + f2 * d.z;
        const double all = w[0] * w[1] * w[2];
        p += x * all;
        if (J) {
            J[0] += x * ((o[0] > 0 ? 1. : -1.) * w[1] * w[2]) + f0 * (all * h);
            J[1] += x * ((o[1] > 0 ? 1. : -1.) * w[0] * w[2]) + f1 * (all * h);
            J[2] += x * ((o[2] > 0 ? 1. : -1.) * w[0] * w[1]) + f2 * (all * h);
        }
    }
    return p;
}

bool Cutter::unwarp(const Group& g, const V3& world, V3& at, V3 M[3]) const {
    at = {.5, .5, .5};
    for (int i = 0; i < 20; ++i) {
        V3           J[3];
        const V3     r = world - warp(g, at, J);
        const V3     c0 = cross(J[1], J[2]), c1 = cross(J[2], J[0]), c2 = cross(J[0], J[1]);
        const double det = dot(J[0], c0);
        if (std::abs(det) < 1e-9 * h * h * h) return false;
        M[0] = c0 * (1 / det), M[1] = c1 * (1 / det), M[2] = c2 * (1 / det);
        if (dot(r, r) < 1e-14 * h * h) {
            for (int k = 0; k < 3; ++k) M[k] = M[k] * h;
            constexpr double e = .02;
            return at.x > -e && at.y > -e && at.z > -e && at.x < 1 + e && at.y < 1 + e && at.z < 1 + e;
        }
        V3           d{dot(M[0], r), dot(M[1], r), dot(M[2], r)};
        const double l = length(d);
        if (l > .7) d = d * (.7 / l);
        at += d;
        if (length(at - V3{.5, .5, .5}) > 4) return false;
    }
    return false;
}

double Cutter::weigh(const Group& g, const V3& at, bool still) const {
    double z = 0;
    for (int k = 0; k < 8; ++k) {
        const double w = ((k & 1) ? at.x : 1 - at.x) * ((k & 2) ? at.y : 1 - at.y) * ((k & 4) ? at.z : 1 - at.z);
        z += w * (still ? still_[g.node[k]] : m_.info[g.node[k]].z);
    }
    return z;
}

void Cutter::deform() {
    each(static_cast<int>(m_.rest.size()), [&](int i) {
        V3     sum[3];
        double all = 0;
        for (std::uint32_t j = m_.nodeStart[i]; j < m_.nodeStart[i + 1]; ++j) {
            const std::uint32_t t   = m_.nodeTets[j] >> 2u;
            const U4&           tet = m_.tets[t];
            const V3            x0 = v3(m_.x[tet.x]), e1 = v3(m_.x[tet.y]) - x0, e2 = v3(m_.x[tet.z]) - x0, e3 = v3(m_.x[tet.w]) - x0;
            const double        w = m_.tetVolume[t];
            for (int c = 0; c < 3; ++c) {
                const F4& d = m_.dmInv[t * 3 + c];
                sum[c] += (e1 * d.x + e2 * d.y + e3 * d.z) * w;
            }
            all += w;
        }
        for (int c = 0; c < 3; ++c) m_.deform[i * 3 + c] = f4(sum[c] * (1 / all));
    }, 128);
}

// Where the groups are now, and a grid to find them by.
void Cutter::refresh() {
    const int ng = static_cast<int>(groups.size());
    reach_.assign(ng, {});
    partReach_.assign(m_.parts.size(), {});
    Box all;
    for (int g = 0; g < ng; ++g) {
        for (const auto n : groups[g].node) reach_[g].add(v3(m_.x[n]));
        for (int i = 0; i < 3; ++i) {
            reach_[g].lo[i] -= .08 * h;
            reach_[g].hi[i] += .08 * h;
        }
        for (Box* b : {&all, &partReach_[groups[g].part]}) b->add(reach_[g].lo), b->add(reach_[g].hi);
    }
    gridLo_ = all.lo;
    for (int i = 0; i < 3; ++i) gridN_[i] = std::clamp(static_cast<int>((all.hi[i] - all.lo[i]) / h) + 1, 1, 256);
    gridStart_.assign(std::size_t(gridN_[0]) * gridN_[1] * gridN_[2] + 1, 0);
    const auto visit = [&](auto&& fn) {
        for (int g = 0; g < ng; ++g) {
            int lo[3], hi[3];
            for (int i = 0; i < 3; ++i) {
                lo[i] = std::clamp(static_cast<int>(std::floor((reach_[g].lo[i] - gridLo_[i]) / h)), 0, gridN_[i] - 1);
                hi[i] = std::clamp(static_cast<int>(std::floor((reach_[g].hi[i] - gridLo_[i]) / h)), 0, gridN_[i] - 1);
            }
            for (int z = lo[2]; z <= hi[2]; ++z)
                for (int y = lo[1]; y <= hi[1]; ++y)
                    for (int x = lo[0]; x <= hi[0]; ++x) fn(x + gridN_[0] * (y + gridN_[1] * z), g);
        }
    };
    visit([&](int c, int) { ++gridStart_[c + 1]; });
    std::partial_sum(gridStart_.begin(), gridStart_.end(), gridStart_.begin());
    grid_.resize(gridStart_.back());
    auto put = gridStart_;
    visit([&](int c, int g) { grid_[put[c]++] = g; });
}

bool Cutter::find(const V3& world, const std::vector<char>& parts, Found& out) const {
    int c[3];
    for (int i = 0; i < 3; ++i) {
        const double x = (world[i] - gridLo_[i]) / h;
        if (x < 0 || x >= gridN_[i]) return false;
        c[i] = static_cast<int>(x);
    }
    const int at = c[0] + gridN_[0] * (c[1] + gridN_[1] * c[2]);
    Found     all[16];
    int       n = 0;
    for (int j = gridStart_[at]; j < gridStart_[at + 1] && n < 16; ++j) {
        const int g = grid_[j];
        if (!parts[groups[g].part] || !reach_[g].has(world)) continue;
        V3 a;
        if (!unwarp(groups[g], world, a, all[n].M)) continue;
        all[n].group = g;
        all[n].X     = corner(cells_[groups[g].cell]) + a * h;
        all[n].z     = weigh(groups[g], a, true);
        ++n;
    }
    if (n == 0) return false;
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (all[i].z < all[best].z) best = i;
    }
    out = all[best];
    // Right at the end of a slit its two sides are there twice, a little apart. What is meant lies between them.
    V3  sum = out.X;
    int k   = 1;
    for (int i = 0; i < n; ++i) {
        if (i == best || length(all[i].X - out.X) > .75 * h) continue;
        bool joined = false;
        for (const auto a : groups[all[i].group].node)
            for (const auto b : groups[out.group].node) joined |= a == b;
        if (joined) sum += all[i].X, ++k;
    }
    out.X = sum * (1. / k);
    return true;
}

// ── the sheet ───────────────────────────────────────────────────────────────────────────────────────────────────────

bool Cutter::quad(const Sheet& s, int i, int r) const {
    if (i < 0 || r < 0 || i >= s.nu - 1 || r >= s.rows - 1) return false;
    const int a = r * s.nu + i;
    return s.ok[a] && s.ok[a + 1] && s.ok[a + s.nu] && s.ok[a + s.nu + 1];
}

// Two triangles a quad, 2 * (r * (nu - 1) + i) and the next: counterclockwise with u along the edge and v the way it went.
void Cutter::corners(const Sheet& s, int tri, int id[3]) const {
    const int w = s.nu - 1, r = (tri >> 1) / w, i = (tri >> 1) % w, a = r * s.nu + i;
    id[0] = a;
    id[1] = tri & 1 ? a + s.nu + 1 : a + 1;
    id[2] = tri & 1 ? a + s.nu : a + s.nu + 1;
}

Cutter::Box Cutter::bounds(const Sheet& s, int tri) const {
    int id[3];
    corners(s, tri, id);
    Box b;
    for (const int i : id) b.add(s.p[i]);
    return b;
}

V3 Cutter::sheetPoint(const Sheet& s, double u, double v) const {
    const int    i = std::clamp(static_cast<int>(u), 0, s.nu - 2), r = std::clamp(static_cast<int>(v), 0, s.rows - 2), a = r * s.nu + i;
    const double x = u - i, y = v - r;
    const V3 &   p00 = s.p[a], &p10 = s.p[a + 1], &p01 = s.p[a + s.nu], &p11 = s.p[a + s.nu + 1];
    return y <= x ? p00 + (p10 - p00) * x + (p11 - p10) * y : p00 + (p01 - p00) * y + (p11 - p01) * x;
}

double Cutter::way(const Sheet& s, double u, double v) const {
    const int    i = std::clamp(static_cast<int>(u), 0, s.nu - 2), r = std::clamp(static_cast<int>(v), 0, s.rows - 2), a = r * s.nu + i;
    const double x = u - i, y = v - r, S00 = s.S[a], S10 = s.S[a + 1], S01 = s.S[a + s.nu], S11 = s.S[a + s.nu + 1];
    return y <= x ? S00 + (S10 - S00) * x + (S11 - S10) * y : S00 + (S01 - S00) * y + (S11 - S01) * x;
}

void Cutter::unflat(const Sheet& s, double at, double S, double& u, double& v) const {
    int          i = std::clamp(static_cast<int>(at / s.wide), 0, s.nu - 2);
    const double x = std::clamp(at / s.wide - i, 0., 1.);
    int          lo = 0, hi = s.rows - 1;// S grows from row to row
    while (hi - lo > 1) {
        const int    mid = (lo + hi) / 2;
        const double here = s.S[mid * s.nu + i] * (1 - x) + s.S[mid * s.nu + i + 1] * x;
        (here <= S ? lo : hi) = mid;
    }
    int          r = lo;
    const int    a = r * s.nu + i;
    const double S00 = s.S[a], S10 = s.S[a + 1], S01 = s.S[a + s.nu], S11 = s.S[a + s.nu + 1];
    const bool   first = S <= S00 + (S11 - S00) * x;
    const double from = first ? S00 + (S10 - S00) * x : S00 + (S11 - S01) * x, by = first ? S11 - S10 : S01 - S00;
    const double y = std::clamp(by > 1e-12 ? (S - from) / by : first ? 0. : 1., first ? 0. : x, first ? x : 1.);
    u = i + x;
    v = r + y;
    if (quad(s, i, r)) return;
    // Right beside its rim.
    for (int d = 1; d < 4; ++d)
        for (int b = -d; b <= d; ++b)
            for (int e = -d; e <= d; ++e) {
                if (!quad(s, i + e, r + b)) continue;
                u = std::clamp(u, double(i + e), double(i + e + 1));
                v = std::clamp(v, double(r + b), double(r + b + 1));
                return;
            }
}

// At a point of the grid, from the points `reach` away.
V3 Cutter::gridNormal(const Sheet& s, int i, int r, int reach) const {
    const auto ok = [&](int a, int b) { return a >= 0 && b >= 0 && a < s.nu && b < s.rows && s.ok[b * s.nu + a]; };
    int        i0 = i, i1 = i, r0 = r, r1 = r;
    while (i - i0 < reach && ok(i0 - 1, r)) --i0;
    while (i1 - i < reach && ok(i1 + 1, r)) ++i1;
    while (r - r0 < reach && ok(i, r0 - 1)) --r0;
    while (r1 - r < reach && ok(i, r1 + 1)) ++r1;
    return unit(cross(s.p[r * s.nu + i1] - s.p[r * s.nu + i0], s.p[r1 * s.nu + i] - s.p[r0 * s.nu + i]));
}

V3 Cutter::sheetNormal(const Sheet& s, double u, double v) const {
    const int    i = std::clamp(static_cast<int>(u), 0, s.nu - 2), r = std::clamp(static_cast<int>(v), 0, s.rows - 2);
    const double x = u - i, y = v - r;
    V3           n;
    for (int k = 0; k < 4; ++k) {
        const int a = i + (k & 1), b = r + (k >> 1);
        if (!s.ok[b * s.nu + a]) continue;
        n += gridNormal(s, a, b, 2) * (((k & 1) ? x : 1 - x) * ((k >> 1) ? y : 1 - y));
    }
    return unit(n);
}

// Whether the line from a to b goes through a triangle of the sheet. a has to come first by place. What lies exactly on an
// edge is given to one side of it, the same one seen from both its triangles, so nothing slips through between them.
bool Cutter::crosses(const Sheet& s, int tri, const V3& a, const V3& b, double& t, double& u, double& v, bool& aPlus) const {
    int id[3];
    corners(s, tri, id);
    const V3 &   A = s.p[id[0]], &B = s.p[id[1]], &C = s.p[id[2]];
    const V3     n  = cross(B - A, C - A);
    const double da = dot(n, a - A), db = dot(n, b - A);
    aPlus = da >= 0;
    if (aPlus == (db >= 0)) return false;
    const V3 d = b - a;
    double   e[3];
    bool     in[3];
    for (int k = 0; k < 3; ++k) {
        const int    p = id[k], r = id[(k + 1) % 3];
        const bool   up = p < r;
        const double g  = dot(d, cross(s.p[up ? p : r] - a, s.p[up ? r : p] - a));
        in[k] = (g >= 0) == up;
        e[k]  = up ? g : -g;
    }
    if (in[0] != in[1] || in[1] != in[2]) return false;
    const double all = e[0] + e[1] + e[2];
    const double wB = all != 0 ? e[2] / all : 1. / 3, wC = all != 0 ? e[0] / all : 1. / 3;
    const int    w = s.nu - 1, r = (tri >> 1) / w, i = (tri >> 1) % w;
    u = i + (tri & 1 ? wB : wB + wC);
    v = r + (tri & 1 ? wB + wC : wC);
    t = da / (da - db);
    return true;
}

bool Cutter::blocked(V3 a, V3 b, const std::vector<char>& use, int only, int except) const {
    if (comesFirst(b, a)) std::swap(a, b);
    Box box;
    box.add(a);
    box.add(b);
    int lo[3], hi[3];
    cellRange(box, lo, hi);
    double t, u, v;
    bool   plus;
    for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int x = lo[0]; x <= hi[0]; ++x)
                for (const auto& [si, tri] : sheetNear_[slot(x, y, z)]) {
                    if (only >= 0 ? si != only : (si == except || si >= static_cast<int>(use.size()) || !use[si])) continue;
                    if (crosses(sheets[si], tri, a, b, t, u, v, plus)) return true;
                }
    return false;
}

std::vector<char> Cutter::sheetsOf(int part) const {
    std::vector<char> use(sheets.size(), 0);
    for (std::size_t i = 0; i < sheets.size(); ++i) use[i] = part < static_cast<int>(sheets[i].owner.size()) && sheets[i].owner[part];
    return use;
}

Cutter::Ahead Cutter::ahead(const V3& X, const V3& dir, int part, double most) const {
    struct Hit {
        double d;
        int    out, tri;
        bool   operator<(const Hit& o) const { return d < o.d || (d == o.d && tri < o.tri); }
    };
    std::vector<Hit> hits;
    for (double from = 0; from < most; from += h) {
        Box box;
        box.add(X + dir * from);
        box.add(X + dir * (from + h));
        int lo[3], hi[3];
        cellRange(box, lo, hi);
        hits.clear();
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x)
                    for (const int t : triNear_[slot(x, y, z)]) {
                        if (baseTris_[t].part != part || !baseBox_[t].meets(box)) continue;
                        const V3 &   A = base_[baseTris_[t].v[0]].X, e1 = base_[baseTris_[t].v[1]].X - A, e2 = base_[baseTris_[t].v[2]].X - A;
                        const V3     p = cross(dir, e2);
                        const double det = dot(e1, p);// of its normal against dir: below 0 on the way out
                        if (std::abs(det) < 1e-30) continue;
                        const V3     s = X - A, r = cross(s, e1);
                        const double a = dot(s, p) / det, b = dot(dir, r) / det, d = dot(e2, r) / det;
                        if (a > -1e-9 && b > -1e-9 && a + b < 1 + 1e-9 && d > 0 && d <= from + h) hits.push_back({d, det < 0 ? 1 : -1, t});
                    }
        std::sort(hits.begin(), hits.end());
        for (std::size_t i = 0; i < hits.size();) {
            int         net = 0;
            std::size_t j   = i;
            for (; j < hits.size() && hits[j].d < hits[i].d + 1e-9; ++j) {
                if (j == i || hits[j].tri != hits[j - 1].tri) net += hits[j].out;
            }
            if (net != 0) {
                const auto& v = baseTris_[hits[i].tri].v;
                return {hits[i].d, net > 0, std::abs(dot(dir, unit(cross(base_[v[1]].X - base_[v[0]].X, base_[v[2]].X - base_[v[0]].X))))};
            }
            i = j;// the two faces of an older cut, one on the other: the flesh goes on
        }
    }
    return {};
}

Cutter::Where Cutter::where(const V3& X, double z, const V3& dir, const V3& went, int part) const {
    Where w;
    if (z < -.5 * h) {
        w.in = true;
        return w;
    }
    w.ahead = ahead(X, dir, part, 64 * h);
    w.in    = w.ahead.out;
    if (const double far = length(went); !w.in && far > 1e-9 * h) w.through = ahead(X - went, went * (1 / far), part, far).far <= far;
    return w;
}

namespace {

    Blade between(const Blade& was, const Blade& now, double f) {
        Blade b = now;
        b.a     = was.a + (now.a - was.a) * f;
        b.b     = was.b + (now.b - was.b) * f;
        b.back  = unit(was.back + (now.back - was.back) * f);
        return b;
    }

    // The blade a share f of its way, as a part sees it that moves meanwhile: taken back by as much as that has moved.
    Blade seen(const Blade& was, const Blade& now, const Move& m, double f) {
        Blade      b    = between(was, now, f);
        const V3   at   = v3(m.at), along = v3(m.along) * f, turn = v3(m.turn) * f;
        const auto back = [&](const V3& p) { return p - along - cross(turn, p - at); };
        b.a    = back(b.a);
        b.b    = back(b.b);
        b.back = unit(b.back - cross(turn, b.back));
        return b;
    }

}// namespace


bool Cutter::busy() const {
    return std::any_of(sheets.begin(), sheets.end(), [](const Sheet& s) { return s.open && !s.asleep; });
}

bool Cutter::reaches(const std::vector<BladeData>& blades, double far) const {
    if (busy()) return true;
    Box all;
    for (const auto& x : m_.x) all.add(v3(x));
    for (const auto& b : blades) {
        Box way;
        for (const auto* p : {b.a, b.b, b.a1, b.b1}) way.add(v3(p));
        for (int k = 0; k < 3; ++k) way.lo[k] -= far, way.hi[k] += far;
        if (way.meets(all)) return true;
    }
    return false;
}

bool Cutter::cut(const std::vector<BladeData>& blades, const std::vector<Move>& moves) {

    double far = h;
    for (const auto& m : moves) far = std::max(far, h + length(v3(m.along)));
    if (!reaches(blades, far)) return false;
    const auto at = [](const BladeData& d, bool end) {
        Blade b;
        b.a = v3(end ? d.a1 : d.a), b.b = v3(end ? d.b1 : d.b), b.back = v3(end ? d.back1 : d.back);
        b.height = d.height, b.half = d.half, b.slope = d.slope;
        return b;
    };

    deform();
    refresh();
    linksCut_ = 0;
    bool grew = false;
    woke_     = false;
    for (std::size_t i = 0; i < blades.size(); ++i) {
        const Blade was = at(blades[i], false), now = at(blades[i], true);
        for (std::size_t s = 0; s < sheets.size(); ++s) {
            if (sheets[s].open && !sheets[s].asleep && sheets[s].blade == static_cast<int>(i)) grew |= follow(static_cast<int>(s), was, now, moves[sheets[s].part]);
        }
        for (int p = 0; p < static_cast<int>(m_.parts.size()); ++p) {
            if (std::none_of(sheets.begin(), sheets.end(), [p](const Sheet& s) { return s.open && !s.asleep && s.owner[p]; })) grew |= enter(p, static_cast<int>(i), was, now, moves[p]);
        }
    }
    if (grew) {
        points_ = basePoints_;
        for (std::size_t i = 0; i < sheets.size(); ++i) {
            if (sheets[i].open) fill(static_cast<int>(i));
        }
        settle();
        bridges();
        if (linksCut_ > 0 || loose()) {
            rebuild();
            refresh();
        }
        if (dropped_) settle();
        margins();
        gather();
    }
    // A blade that is out of its cut may come back to go deeper, so the sheet stays as it is until something else is cut:
    // one laid anew along an old one would only peel a film off it.
    bool slept = false;
    for (auto& s : sheets) {
        if (!s.open || s.asleep) continue;
        s.asleep = static_cast<std::size_t>(s.blade) >= blades.size() || left(s, at(blades[s.blade], false));
        slept |= s.asleep;
    }
    if (!grew && !slept && !woke_) return false;
    publish();
    return true;
}

bool Cutter::follow(int si, const Blade& was, const Blade& now, const Move& move) {
    const Blade  a = seen(was, now, move, 0), b = seen(was, now, move, 1);
    const double way = std::max(length(b.a - a.a), length(b.b - a.b));
    const int    steps = std::max(1, static_cast<int>(std::ceil(way / (h / 8))));
    bool         grew = false;
    for (int k = 1; k <= steps; ++k) grew |= track(si, held(si, seen(was, now, move, double(k - 1) / steps)), held(si, seen(was, now, move, double(k) / steps)));
    return grew;
}

// The blade the way round its sheet has it.
Blade Cutter::held(int si, Blade b) const {
    if (sheets[si].turned) std::swap(b.a, b.b);
    return b;
}

// A blade comes into a slit that is there: its sheet goes on from where it ended, if the edge lies along it. Whether the
// place is in the slit is seen from the flesh it was found by: beyond the cut face of that, or as good as on it.
Cutter::Slit Cutter::wake(int part, int blade, const Blade& at) {
    const V3          edge = unit(at.b - at.a), middle = (at.a + at.b) * .5;
    std::vector<char> only(m_.parts.size(), 0);
    only[part] = 1;
    const int n = std::max(2, static_cast<int>(std::ceil(length(at.b - at.a) / q)) + 1);
    std::vector<std::pair<double, Found>> places;// by where they are along the edge
    for (int i = 0; i < n; ++i) {
        const double along = length(at.b - at.a) * (double(i) / (n - 1) - .5);
        if (Found f; find(middle + edge * along, only, f) && f.z < .5 * h) places.emplace_back(along, f);
    }
    const auto partAt = [&](const V3& X) {
        int g[3], in[3];
        for (int i = 0; i < 3; ++i) {
            const int a = static_cast<int>(std::floor((X[i] - o_[i]) / q));
            g[i] = a >> 2, in[i] = a & 3;
        }
        const int c = cellAt(g[0], g[1], g[2]), a = c * 64 + in[0] + 4 * in[1] + 16 * in[2];
        const int of = c >= 0 && there(a) ? groupOf(a) : -1;
        return of < 0 ? -1 : groups[of].part;
    };
    std::vector<int> order;// the ones that sleep, then the latest
    for (int i = static_cast<int>(sheets.size()) - 1; i >= 0; --i) {
        if (sheets[i].owner[part] && sheets[i].rows > 1 && (!sheets[i].open || sheets[i].asleep)) order.push_back(i);
    }
    std::stable_partition(order.begin(), order.end(), [&](int i) { return sheets[i].open; });
    for (const int si : order) {
        const Sheet& s = sheets[si];
        int          in = 0, other = 0, apart = 0;
        double       first[2]{};
        for (const auto& [along, f] : places) {
            int    k = -1;
            double d2 = 1e30;
            for (int j = 0; j < static_cast<int>(s.p.size()); ++j) {
                if (!s.ok[j]) continue;
                const V3 d = f.X - s.p[j];
                if (const double l = dot(d, d); l < d2) d2 = l, k = j;
            }
            if (k < 0) continue;
            const int i = k % s.nu, r = k / s.nu, i0 = i > 0 && s.ok[k - 1] ? k - 1 : k, i1 = i + 1 < s.nu && s.ok[k + 1] ? k + 1 : k;
            const V3  normal = gridNormal(s, i, r, 2), d = f.X - s.p[k], beside = unit(s.p[i1] - s.p[i0]);
            const double off = dot(d, normal);
            if (length(d - normal * off) > 2 * s.wide) continue;
            const V3 mine = unit(f.along(edge)), dir = unit(f.along(-at.back));
            if (std::abs(dot(unit(cross(mine, dir)), normal)) < .85 || std::abs(dot(mine, beside)) < .85) continue;
            bool there = std::abs(off) < at.half + .5 * q;
            if (!there) {
                const Group& g = groups[f.group];
                double       near = 1e30, side = 0;
                for (std::uint64_t m = g.mask; m; m &= m - 1) {
                    const V3 e = place(g.cell * 64 + std::countr_zero(m)) - s.p[k];
                    if (const double l = dot(e, e); l < near) near = l, side = dot(e, normal);
                }
                there = side * off < 0;
            }
            if (!there) continue;
            ++in;
            const int a = partAt(s.p[k] + dir * q + normal * q), b = partAt(s.p[k] + dir * q - normal * q);
            if (a >= 0 && b >= 0 && a != b) ++apart;
            const double u = i * s.wide + dot(d, beside);
            if (dot(mine, beside) < 0) ++other;
            first[0] += along - u, first[1] += -along - u;
        }
        if (in == 0 || 2 * in < static_cast<int>(places.size()) || (other != 0 && other != in)) continue;
        if (!s.open) {
            if (2 * apart > in) return Slit::cutThrough;
            if (busy() || !reopen(si, part)) continue;
        }
        Sheet& w = sheets[si];
        w.turned = other != 0;
        w.first  = first[w.turned ? 1 : 0] / in;
        w.blade  = blade;
        w.asleep = false;
        woke_    = true;
        return Slit::goesOn;
    }
    return Slit::none;
}

Cutter::Before Cutter::now() const {
    return {{}, base_, baseTris_, basePoints_, {sampleOf_.begin(), sampleOf_.begin() + basePoints_}, {probeOf_.begin(), probeOf_.begin() + basePoints_}};
}

// Splits the surface along all of a sheet that was made before. Its links are cut already.
void Cutter::lay(int si, int part) {
    prepared_ = false;
    prepare();
    Sheet& s = sheets[si];
    s.part   = part;
    for (auto& t : baseTris_) {
        int of = -1;
        for (int k = 0; k < 3 && of < 0; ++k) of = groupOf(sampleOf_[base_[t.v[k]].topo]);
        const int p = of < 0 ? -1 : groups[of].part;
        t.part = p >= 0 && s.owner[p] ? part : p;
    }
    s.open = s.asleep = true;
    s.cross.clear();
    s.hit.clear();
    for (int r = 0; r + 1 < s.rows; ++r)
        for (int i = 0; i + 1 < s.nu; ++i) {
            if (quad(s, i, r)) cutEdges(si, r, i);
        }
    // Everything is to be tied anew that the sheet has come between since.
    for (std::size_t at = 0; at < pointNear_.size(); ++at) {
        if (!pointNear_[at].empty() && !fresh_[at]) fresh_[at] = 1, freshList_.push_back(static_cast<int>(at));
    }
    dropped_ = true;
}

// Takes up a sheet that was closed: the surface from before it is split by all that came later, and by it last. Cuts can be
// made in any order, unless a later one ended at this one; then it stays closed.
bool Cutter::reopen(int si, int part) {
    lift();
    const auto at = std::find_if(before_.begin(), before_.end(), [&](const Before& b) { return std::count(b.sheets.begin(), b.sheets.end(), si) > 0; });
    if (at == before_.end()) return false;
    const State keep = *this;
    std::vector<int> later;
    for (auto b = at; b != before_.end(); ++b) {
        for (const int j : b->sheets) {
            if (j != si) later.push_back(j);
        }
    }
    base_       = std::move(at->verts);
    baseTris_   = std::move(at->tris);
    basePoints_ = points_ = at->points;
    sampleOf_   = std::move(at->sampleOf);
    probeOf_    = std::move(at->probeOf);
    before_.erase(at, before_.end());
    for (const int j : later) {
        before_.push_back(now());
        before_.back().sheets = {j};
        lay(j, static_cast<int>(std::find(sheets[j].owner.begin(), sheets[j].owner.end(), 1) - sheets[j].owner.begin()));
        fill(j);
        settle();
        gather(false);
        close(sheets[j]);
        base_       = verts;
        baseTris_   = tris;
        basePoints_ = points_;
    }
    lay(si, part);
    fill(si);
    settle();
    gather();
    if (const Check c = check(); c.openEdges == 0 && c.unlike == 0 && c.untied == 0) {
        margins();
        return true;
    }
    static_cast<State&>(*this) = keep;
    margins();
    return false;
}

bool Cutter::enter(int part, int blade, const Blade& was, const Blade& now, const Move& move) {
    const Blade a = seen(was, now, move, 0), b = seen(was, now, move, 1);
    Box         box;
    for (const auto& p : {a.a, a.b, b.a, b.b}) box.add(p);
    for (int i = 0; i < 3; ++i) box.lo[i] -= .1 * h, box.hi[i] += .1 * h;
    if (!box.meets(partReach_[part])) return false;
    const double way = std::max(length(b.a - a.a), length(b.b - a.b));
    if (way < 1e-9 * h) return false;
    const int         steps = std::max(1, static_cast<int>(std::ceil(way / (h / 8))));
    const int         nu = std::max(2, static_cast<int>(std::ceil(length(b.b - b.a) / q)) + 1);
    std::vector<char> only(m_.parts.size(), 0);
    only[part] = 1;
    for (int k = 1; k <= steps; ++k) {
        const Blade from = seen(was, now, move, double(k - 1) / steps), to = seen(was, now, move, double(k) / steps);
        const V3    flat = unit(cross(to.b - to.a, to.back));
        bool        met = false, fresh = false;
        for (int i = 0; i < nu && !fresh; ++i) {
            Found        f;
            const double x = double(i) / (nu - 1);
            const V3     P = to.a + (to.b - to.a) * x, went = P - from.a - (from.b - from.a) * x;
            const double forth = -dot(went, to.back);
            if (forth <= kAhead * std::abs(dot(went, flat))) continue;// it cuts going forward, and aside it pushes
            if (!find(P, only, f) || f.z > .5 * h) continue;
            prepare();
            const V3    dir = unit(f.along(-to.back));
            const Where w   = where(f.X, f.z, dir, f.along(went), part);
            if (!w.in && !w.through) continue;
            met = true;
            // Flesh that the flat of the blade pushes along comes over the edge a little. That is no cut: one goes in through
            // the skin in front of it.
            const double aside = std::abs(dot((now.a - was.a) * (1 - x) + (now.b - was.b) * x, flat)) / steps;
            fresh = forth > aside || f.z < -.5 * h;
            if (!fresh && w.in) {
                const Ahead behind = ahead(f.X, dir * -1., part, .5 * h);
                fresh = behind.out && behind.slope > kAhead;
            }
        }
        if (!met) continue;
        const Slit slit = wake(part, blade, to);
        if (slit == Slit::cutThrough) return false;
        if (slit == Slit::goesOn) {
            const auto si = static_cast<int>(std::find_if(sheets.begin(), sheets.end(), [&](const Sheet& s) { return s.open && !s.asleep && s.owner[part]; }) - sheets.begin());
            bool       grew = false;
            for (; k <= steps; ++k) grew |= track(si, held(si, seen(was, now, move, double(k - 1) / steps)), held(si, seen(was, now, move, double(k) / steps)));
            return grew;
        }
        if (!fresh) continue;
        // Another cut then. Those that sleep are closed for good, unless a blade is in one: then this has to wait for it.
        if (busy()) {
            if (std::any_of(sheets.begin(), sheets.end(), [&](const Sheet& s) { return s.open && s.owner[part]; })) return false;
        } else {
            lift();
        }
        // Its places are fixed in the flesh and not on the blade, which may be drawn along its edge: enough for all the flesh
        // there is on that line, whichever way it turns.
        const Box &  flesh = partReach_[part];
        const V3     middle = (from.a + from.b) * .5;
        const double around = .5 * length(flesh.hi - flesh.lo) + 2 * h;
        Sheet s;
        s.wide  = q;
        s.nu    = static_cast<int>(std::ceil(2 * around / q)) + 1;
        s.first = dot((flesh.lo + flesh.hi) * .5 - middle, unit(from.b - from.a)) - .5 * q * (s.nu - 1);
        s.on.assign(s.nu, 1);
        s.part  = part;
        s.blade = blade;
        s.owner.assign(m_.parts.size(), 0);
        s.owner[part] = 1;
        sheets.push_back(std::move(s));
        const int si = static_cast<int>(sheets.size()) - 1;
        bool      grew = false;
        for (; k <= steps; ++k) grew |= track(si, seen(was, now, move, double(k - 1) / steps), seen(was, now, move, double(k) / steps));
        return grew;
    }
    return false;
}

bool Cutter::left(const Sheet& s, const Blade& b) const {
    const V3     edge = b.b - b.a, along = unit(edge), n = unit(cross(along, -b.back));
    const double wide = length(edge);
    const int    steps = std::max(1, static_cast<int>(std::ceil(wide / q)));
    for (int i = 0; i <= steps; ++i) {
        Found f;
        if (find(b.a + edge * (double(i) / steps), s.owner, f) && f.z < h) return false;
    }
    for (const auto& v : s.v) {
        if (!v.inner) continue;
        const int gi = groupOf(sampleOf_[v.topo]);
        if (gi < 0) continue;
        const Group& g = groups[gi];
        const V3     d = warp(g, (v.X - corner(cells_[g.cell])) * (1 / h)) - b.a;
        const double x = dot(d, along), up = dot(d, b.back), off = std::abs(dot(d, n));
        if (x > -h && x < wide + h && up > -h && up < b.height + .5 * h && off < b.half + h) return false;
    }
    return true;
}

// Adds a row to the sheet where the blade's edge is now, once that is far enough from the last one.
bool Cutter::track(int si, const Blade& was, const Blade& now) {

    Sheet&    s  = sheets[si];
    const int nu = s.nu;
    struct Place {
        bool  mapped = false, ok = false, leads = false, jumps = false;
        V3    P, X, dir, went, jump;
        Found f;
        Where w;
    };
    std::vector<Place> c(nu);
    std::vector<V3>    came(nu);
    std::vector<char>  on(nu);
    const V3           edge = unit(now.b - now.a), edgeWas = unit(was.b - was.a), middle = (now.a + now.b) * .5, middleWas = (was.a + was.b) * .5;
    const double       half = .5 * length(now.b - now.a), wide = s.wide, firstWas = s.first;
    s.first -= dot(middle - middleWas, edge);
    each(nu, [&](int i) {
        c[i].P  = middle + edge * (s.first + i * wide);
        came[i] = middleWas + edgeWas * (firstWas + i * wide);
        on[i]   = std::abs(s.first + i * wide) <= half + (s.on[i] ? .3 : -.3) * wide;// one right at its end does not come and go
        if (!on[i] || !find(c[i].P, s.owner, c[i].f)) return;
        c[i].mapped = c[i].ok = true;
        c[i].X      = c[i].f.X;
    }, 4);
    if (std::none_of(c.begin(), c.end(), [](const Place& p) { return p.mapped; })) return false;

    // Beside the flesh the sheet goes on straight.
    const int    far  = static_cast<int>(2 * h / wide);
    const auto   closest = [&](int i, int most, auto&& fits) {
        for (int d = 0; d <= most; ++d) {
            if (i - d >= 0 && fits(i - d)) return i - d;
            if (i + d < nu && fits(i + d)) return i + d;
        }
        return -1;
    };
    for (int i = 0; i < nu; ++i) {
        if (c[i].mapped || !on[i]) continue;
        const int j = closest(i, far, [&](int k) { return c[k].mapped; });
        if (j < 0) continue;
        c[i].ok = true;
        for (int k = 0; k < 3; ++k) c[i].f.M[k] = c[j].f.M[k];
        c[i].X = c[j].X + c[j].f.along(c[i].P - c[j].P);
    }
    // A blade in flesh goes where its own plane leads, not sideways. But the flesh at its edge comes apart a whole cell at a
    // time, and gives way to it with a jump each time. What of the way is sideways is followed slowly, over a cell or two.
    std::vector<double> off(nu, 0.), gave(nu, 0.);
    std::vector<V3>     square(nu);
    for (int i = 0; i < nu; ++i) {
        Place& p = c[i];
        if (!p.ok) continue;
        p.dir     = unit(p.f.along(-now.back));
        p.went    = p.f.along(p.P - came[i]);
        square[i] = unit(cross(p.f.along(edge), p.dir));
        if (s.rows > 0 && s.ok[(s.rows - 1) * nu + i]) off[i] = dot(p.X - s.p[(s.rows - 1) * nu + i], square[i]);
    }
    if (s.rows > 0) {
        const int reach = std::max(1, static_cast<int>(h / wide));
        for (int i = 0; i < nu; ++i) {
            if (!c[i].ok || !s.ok[(s.rows - 1) * nu + i]) continue;
            double sum = 0, all = 0;
            for (int j = std::max(0, i - reach); j <= std::min(nu - 1, i + reach); ++j) {
                if (!c[j].mapped || !s.ok[(s.rows - 1) * nu + j]) continue;
                const double w = 1 + std::cos(3.14159265 * (j - i) / (reach + 1));
                sum += off[j] * w, all += w;
            }
            gave[i] = all > 0 ? sum / all : 0.;
        }
        for (int i = 0; i < nu; ++i) {
            Place& p = c[i];
            if (!p.ok || !s.ok[(s.rows - 1) * nu + i]) continue;
            const double on = std::max(0., dot(p.X - s.p[(s.rows - 1) * nu + i], p.dir));
            p.X += square[i] * (gave[i] * (1 - std::exp(-on / (kFollow * h))) - off[i]);
        }
    }
    each(nu, [&](int i) {
        Place& p = c[i];
        if (p.ok) p.w = where(p.X, p.mapped ? p.f.z : 0., p.dir, p.went, s.part);
    }, 4);
    // The last corner of the flesh can pass between two places along the edge: then the sheet has yet to go on past it.
    const bool ends = s.rows > 0 && !s.past && std::none_of(c.begin(), c.end(), [](const Place& p) { return p.w.in || p.w.through; });
    if (!ends && std::none_of(c.begin(), c.end(), [](const Place& p) { return p.w.in || p.w.through; })) return false;

    const auto last  = [&](int i) -> V3& { return s.p[(s.rows - 1) * nu + i]; };
    const auto wasOk = [&](int i) { return s.ok[(s.rows - 1) * nu + i] != 0; };
    // A hair off, so that it does not go exactly through a corner of anything: all of it by as much, and not as the other
    // sheets, for a row of corners right in its way is on one side of it then.
    const double a0 = 2.399963 * (si + 1), up = .9 * std::cos(1.7 * (si + 1));
    const V3     shift = V3{std::sqrt(1 - up * up) * std::cos(a0), up, std::sqrt(1 - up * up) * std::sin(a0)} * (kShift * h);
    const auto   noise = [&](int at) {
        V3 n = shift;
        for (unsigned k = 0; k < 3; ++k) {
            unsigned x = (static_cast<unsigned>(at) * 3u + k) * 2654435761u + static_cast<unsigned>(si) * 40503u;
            x ^= x >> 15u, x *= 2246822519u, x ^= x >> 13u;
            n[static_cast<int>(k)] += (x / 4294967296. - .5) * 2e-5 * h;
        }
        return n;
    };
    const auto grow = [&](auto&& at) {// a row, and what it cuts
        const int r = s.rows++;
        s.on        = on;
        int       first = -1;
        for (int i = 0; i < nu; ++i) {
            const V3 p = c[i].ok ? at(i) + noise(r * nu + i) : V3{};
            double   S = r > 0 ? s.S[(r - 1) * nu + i] : 0.;
            if (c[i].ok) {
                if (r > 0) S += std::max(0., dot(p - s.p[(r - 1) * nu + i], c[i].dir));
                else if (first < 0) first = i;
                else S = dot(p - s.p[first], c[first].dir);
            }
            s.p.push_back(p);
            s.ok.push_back(c[i].ok);
            s.S.push_back(S);
        }
        nearby(si, r);
        if (r == 0) return;
        for (int i = 0; i < nu - 1; ++i) sweep(si, r - 1, i);
    };
    // Puts a place into a row that had none there, after the one before it if that has.
    const auto put = [&](int i, int r, V3 p, double S) {
        const int at = r * nu + i;
        if (r > 0 && s.ok[at - nu]) {
            const double on = dot(p - s.p[at - nu], c[i].dir);
            if (on < 0) p = s.p[at - nu];
            S = s.S[at - nu] + std::max(0., on);
        } else {
            int b = r - 1;
            while (b >= 0 && !s.ok[b * nu + i]) --b;
            if (b >= 0) S = std::max(S, s.S[b * nu + i]);
            for (int k = b + 1; k < r; ++k) s.S[k * nu + i] = S;
        }
        s.p[at]  = p;
        s.ok[at] = 1;
        s.S[at]  = S;
    };
    // Past the flesh the sheet goes on for a bit, as far as there is nothing: a sharp corner of it can stick out between two
    // places along the edge.
    const auto air = [&](const V3& X, const V3& dir) { return std::min(kPast * h, .5 * ahead(X, dir, s.part, 2 * kPast * h).far); };
    const auto start = [&](int i) {
        const V3    back = -c[i].dir, W = c[i].X - c[i].went;
        const Ahead a = ahead(W, back, s.part, 64 * h);
        if (a.out && a.far > h) return W;// it is in there from the beginning
        const double out = a.out ? a.far + 1e-6 * h : 0.;
        return W + back * (out + air(W + back * out, back));
    };

    const bool begins = s.rows == 0;
    if (begins) {
        std::vector<V3> from(nu);
        each(nu, [&](int i) {
            if (c[i].ok) from[i] = start(i);
        }, 4);
        const int n = static_cast<int>(2 * kPast);
        for (int k = n; k > 0; --k) grow([&](int i) { return c[i].X + (from[i] - c[i].X) * (double(k) / n); });
    } else {
        // Places along the edge that were far from everything until now went along with those beside them.
        const int                        r0 = s.rows - 1;
        std::vector<std::pair<int, int>> quads;
        const auto                       fresh = [&](int i, int first) {
            for (int r = std::max(first - 1, 0); r < r0; ++r) {
                if (i > 0) quads.emplace_back(r, i - 1);
                if (i < nu - 1) quads.emplace_back(r, i);
            }
        };
        const auto along = [&](int i, int j) {
            if (j < 0 || j >= nu || !c[i].ok || wasOk(i) || !c[j].ok || !wasOk(j)) return;
            const V3 off = c[i].X - c[j].X;
            int      a   = r0;
            while (s.on[i] && a > 0 && !s.ok[(a - 1) * nu + i] && s.ok[(a - 1) * nu + j] && length(s.p[(a - 1) * nu + j] - last(j)) < 3 * h) --a;
            for (int r = a; r <= r0; ++r) put(i, r, s.p[r * nu + j] + off, s.S[r * nu + j] + dot(off, c[i].dir));
            fresh(i, a);
        };
        for (int i = 1; i < nu; ++i) along(i, i - 1);
        for (int i = nu - 2; i >= 0; --i) along(i, i + 1);
        for (int i = 0; i < nu; ++i) {
            if (!c[i].ok || wasOk(i)) continue;
            const V3  p = (s.on[i] ? start(i) : c[i].X - c[i].went) + noise(r0 * nu + i);// else the blade was not there
            const int j = closest(i, nu, [&](int k) { return wasOk(k); });
            put(i, r0, p, j >= 0 ? s.S[r0 * nu + j] + dot(p - last(j), c[i].dir) : 0.);
            fresh(i, r0);
        }
        std::sort(quads.begin(), quads.end());
        quads.erase(std::unique(quads.begin(), quads.end()), quads.end());
        for (const auto& [r, i] : quads) sweep(si, r, i);
    }

    double most = 0;
    bool   now_ = false;// whether it cannot wait
    for (auto& p : c) {
        if (!p.ok) continue;
        const int    i  = static_cast<int>(&p - c.data());
        const double on = dot(p.X - last(i), p.dir);
        p.leads         = on > 0;// else the sheet is there already
        if (p.w.in) most = std::max(most, on);
        if (!p.leads) continue;
        if (p.w.through) now_ = true;
        // With next to nothing left in front of it, it is through.
        if (p.w.in && p.w.ahead.far < .6 * q) now_ = p.jumps = true, p.jump = p.dir * (p.w.ahead.far + q);
    }
    if (ends) {
        bool on = false, near = true;
        for (int i = 0; i < nu; ++i) {
            if (c[i].ok && c[i].leads) on = true, near = near && length(c[i].X - last(i)) < h;
        }
        now_ = on && near;// else it was drawn back out
    }
    if (most < .6 * h / 8 && !now_) return begins;
    for (int i = 0; i < nu; ++i) {
        if (!c[i].ok || c[i].w.in) continue;
        const int j = closest(i, far, [&](int k) { return c[k].w.in; });
        if (j >= 0 && c[j].jumps) c[i].jump = c[j].jump;
    }
    for (int i = 0; i < nu; ++i) {
        if (!c[i].ok) continue;
        if (!c[i].leads) c[i].X = last(i);
        else c[i].X += c[i].jump;
    }
    grow([&](int i) { return c[i].X; });
    s.past = std::all_of(c.begin(), c.end(), [](const Place& p) { return !p.w.in || p.jumps; });
    if (s.past) {// that was the last of it
        std::vector<V3> to(nu);
        each(nu, [&](int i) {
            if (c[i].ok) to[i] = c[i].dir * air(c[i].X, c[i].dir);
        }, 4);
        const int n = static_cast<int>(2 * kPast);
        for (int k = 1; k <= n; ++k) grow([&](int i) { return c[i].X + to[i] * (double(k) / n); });
    }
    return true;
}

// A new piece of a sheet: between two places along the edge, from a row to the next.
void Cutter::sweep(int si, int r, int i) {
    if (!quad(sheets[si], i, r)) return;
    strip(si, r, i);
    cutLinks(si, r, i);
    cutEdges(si, r, i);
}

// Notes where it is.
void Cutter::strip(int si, int r, int i) {
    const Sheet& s = sheets[si];
    int          lo[3], hi[3];
    for (int k = 0; k < 2; ++k) {
        const int tri = 2 * (r * (s.nu - 1) + i) + k;
        cellRange(bounds(s, tri), lo, hi);
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x) {
                    const int at = slot(x, y, z);
                    sheetNear_[at].emplace_back(si, tri);
                    if (!fresh_[at]) fresh_[at] = 1, freshList_.push_back(at);
                }
    }
}

// For each corner of the cage, the point of a sheet that is nearest: whether one of this row is.
void Cutter::nearby(int si, int r) {
    const Sheet& s = sheets[si];
    const double reach = 1.6;
    int          lo[3], hi[3];
    for (int i = 0; i < s.nu; ++i) {
        if (!s.ok[r * s.nu + i]) continue;
        const V3 g = (s.p[r * s.nu + i] - o_) * (1 / h);
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::max(0, static_cast<int>(std::ceil(g[k] - reach)));
            hi[k] = std::min(n_[k], static_cast<int>(std::floor(g[k] + reach)));
        }
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x) {
                    const V3     d  = V3{double(x), double(y), double(z)} - g;
                    const double d2 = dot(d, d);
                    if (d2 > reach * reach) continue;
                    auto& list = cornerNear_[x + (n_[0] + 1) * (y + (n_[1] + 1) * z)];
                    auto  it   = std::find_if(list.begin(), list.end(), [&](const NearSheet& a) { return a.sheet == si; });
                    if (it == list.end()) list.push_back({si, r * s.nu + i, d2});
                    else if (d2 < it->d2) *it = {si, r * s.nu + i, d2};
                }
    }
}

void Cutter::cutLinks(int si, int r, int i) {
    const Sheet& s = sheets[si];
    double       t, u, v;
    bool         plus;
    for (int k = 0; k < 2; ++k) {
        const int tri = 2 * (r * (s.nu - 1) + i) + k;
        const Box b   = bounds(s, tri);
        const V3  lo = (b.lo - o_) * (1 / q) - V3{.5, .5, .5}, hi = (b.hi - o_) * (1 / q) - V3{.5, .5, .5};
        for (int a = 0; a < 3; ++a) {
            int from[3], to[3], p[3];
            for (int e = 0; e < 3; ++e) {
                from[e] = std::max(0, static_cast<int>(e == a ? std::floor(lo[e]) : std::ceil(lo[e])));
                to[e]   = std::min(4 * n_[e] - (e == a ? 2 : 1), static_cast<int>(std::floor(hi[e])));
            }
            for (p[2] = from[2]; p[2] <= to[2]; ++p[2])
                for (p[1] = from[1]; p[1] <= to[1]; ++p[1])
                    for (p[0] = from[0]; p[0] <= to[0]; ++p[0]) {
                        int e[3] = {p[0], p[1], p[2]};
                        ++e[a];
                        const int c0 = cellAt(p[0] >> 2, p[1] >> 2, p[2] >> 2), c1 = cellAt(e[0] >> 2, e[1] >> 2, e[2] >> 2);
                        if (c0 < 0 || c1 < 0) continue;
                        const int b0 = (p[0] & 3) + 4 * (p[1] & 3) + 16 * (p[2] & 3), b1 = (e[0] & 3) + 4 * (e[1] & 3) + 16 * (e[2] & 3);
                        Cell &    C0 = cells_[c0], &C1 = cells_[c1];
                        if (!(C0.inside >> b0 & 1) || !(C1.inside >> b1 & 1) || (C0.cut[a] >> b0 & 1)) continue;
                        if (!s.owner[groups[groupOf(c0 * 64 + b0)].part] || !s.owner[groups[groupOf(c1 * 64 + b1)].part]) continue;
                        if (!crosses(s, tri, place(c0 * 64 + b0), place(c1 * 64 + b1), t, u, v, plus)) continue;
                        C0.cut[a] |= 1ull << b0;
                        C0.torn = C1.torn = true;
                        ++linksCut_;
                    }
        }
    }
}

void Cutter::cutEdges(int si, int r, int i) {
    Sheet& s = sheets[si];
    int    lo[3], hi[3];
    for (int k = 0; k < 2; ++k) {
        const int tri = 2 * (r * (s.nu - 1) + i) + k;
        const Box box = bounds(s, tri);
        cellRange(box, lo, hi);
        ++mark_;
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x)
                    for (const int t : triNear_[slot(x, y, z)]) {
                        if (baseTris_[t].part != s.part || !baseBox_[t].meets(box)) continue;
                        for (int e = 0; e < 3; ++e) {
                            const int id = triEdge_[t * 3 + e];
                            if (stamp_[id] == mark_) continue;
                            stamp_[id] = mark_;
                            const Edge&  E = edges_[id];
                            Sheet::Cross c;
                            if (!crosses(s, tri, base_[E.a].X, base_[E.b].X, c.t, c.u, c.v, c.firstPlus)) continue;
                            auto& at = s.cross.try_emplace(id).first->second;
                            c.hits   = at.hits + 1;
                            at       = c;
                            for (const int o : E.t) {
                                if (o < 0 || hitBy_[o] >= 0) continue;
                                hitBy_[o] = si;
                                s.hit.push_back(o);
                            }
                        }
                    }
    }
}

// ── the cage ────────────────────────────────────────────────────────────────────────────────────────────────────────

// What the surface hangs on, from corner to corner of its triangles: two samples each time, where links are cut.
void Cutter::bridges() {
    std::vector<char> cut(cells_.size());
    for (std::size_t c = 0; c < cut.size(); ++c) cut[c] = (cells_[c].cut[0] | cells_[c].cut[1] | cells_[c].cut[2]) != 0 || cells_[c].torn || cells_[c].groups.size() > 1;
    bridge_.clear();
    const auto edges = [&](const Tri& t, const Sheet* s) {
        int a[3];
        for (int k = 0; k < 3; ++k) a[k] = sampleOf_[t.v[k] >= 0 ? base_[t.v[k]].topo : s->v[~t.v[k]].topo];
        for (int k = 0; k < 3; ++k) {
            const int b = a[(k + 1) % 3];
            if (a[k] < b && a[k] >= 0 && (cut[a[k] >> 6] || cut[b >> 6])) bridge_.emplace_back(a[k], b);// the triangle next to it has it the other way
        }
    };
    for (std::size_t t = 0; t < baseTris_.size(); ++t) {
        if (hitBy_[t] < 0) edges(baseTris_[t], nullptr);
    }
    for (const auto& s : sheets) {
        if (!s.open) continue;
        for (const auto& t : s.t) edges(t, &s);
    }
    std::sort(bridge_.begin(), bridge_.end());
    bridge_.erase(std::unique(bridge_.begin(), bridge_.end()), bridge_.end());
}

// Whether a cut has come between two that were joined aslant.
bool Cutter::parted(const Aslant& a) const {
    const int i = groupOf(a.a), j = groupOf(a.b);
    return groups[i].part == groups[j].part && blocked(place(a.a), place(a.b), sheetsOf(groups[i].part));
}

// Whether something that held does not any more, without a link that was cut.
bool Cutter::loose() const {
    return std::any_of(aslant_.begin(), aslant_.end(), [&](const Aslant& a) {
        return a.neck ? !std::binary_search(bridge_.begin(), bridge_.end(), std::pair{a.a, a.b}) : parted(a);
    });
}

void Cutter::rebuild() {

    struct Made {
        int           cell;
        std::uint64_t mask;
        int           old;
    };
    const int         nc = static_cast<int>(cells_.size());
    std::vector<Made> made;
    std::vector<int>  first(nc + 1), root, piece;// of each corner of each: its set; of each: its piece
    int               sets = 0;

    const auto find = [&](int sample) {
        for (int g = first[sample >> 6]; g < first[(sample >> 6) + 1]; ++g) {
            if (made[g].mask >> (sample & 63) & 1) return g;
        }
        return -1;
    };
    // Corners two cells have in common, if they had them in common before.
    const auto common = [&](const Made& a, const Made& b, auto&& fn) {
        const int *ga = cells_[a.cell].g, *gb = cells_[b.cell].g;
        for (int k = 0; k < 8; ++k) {
            const int x = ga[0] + (k & 1) - gb[0], y = ga[1] + ((k >> 1) & 1) - gb[1], z = ga[2] + (k >> 2) - gb[2];
            if ((x | y | z) & ~1) continue;
            const int j = x + 2 * y + 4 * z;
            if (groups[a.old].node[k] == groups[b.old].node[j]) fn(k, j);
        }
    };

    std::erase_if(aslant_, [&](const Aslant& a) {
        if (!a.neck && !parted(a)) return false;
        cells_[a.a >> 6].torn = cells_[a.b >> 6].torn = true;
        return true;
    });

    for (int round = 0;; ++round) {
        made.clear();
        for (int c = 0; c < nc; ++c) {
            first[c]      = static_cast<int>(made.size());
            const Cell& C = cells_[c];
            if (!C.torn) {
                for (const int g : C.groups) made.push_back({c, groups[g].mask, g});
                continue;
            }
            std::uint64_t left = C.inside;
            while (left) {
                std::uint64_t f = left & (~left + 1), was = 0;
                while (f != was) {
                    was = f;
                    for (int a = 0; a < 3; ++a) {
                        const std::uint64_t pass = kLow[a] & ~C.cut[a];
                        f |= ((f & pass) << kStep[a]) & C.inside;
                        f |= (f >> kStep[a]) & pass & C.inside;
                    }
                }
                left &= ~f;
                made.push_back({c, f, groupOf(c * 64 + std::countr_zero(f))});
            }
            for (const auto& a : aslant_) {
                if (a.a >> 6 != c || a.b >> 6 != c) continue;
                int i = -1, j = -1;
                for (int g = first[c]; g < static_cast<int>(made.size()); ++g) {
                    if (made[g].mask >> (a.a & 63) & 1) i = g;
                    if (made[g].mask >> (a.b & 63) & 1) j = g;
                }
                if (i == j) continue;
                made[std::min(i, j)].mask |= made[std::max(i, j)].mask;
                made.erase(made.begin() + std::max(i, j));
            }
        }
        first[nc]    = static_cast<int>(made.size());
        const int ng = static_cast<int>(made.size());

        // Two cells share the corners of their face where a link still goes across it.
        Sets at(std::size_t(ng) * 8);
        for (int c = 0; c < nc; ++c)
            for (int a = 0; a < 3; ++a) {
                const Cell& C = cells_[c];
                int         n[3] = {C.g[0], C.g[1], C.g[2]};
                ++n[a];
                const int d = cellAt(n[0], n[1], n[2]);
                if (d < 0) continue;
                const std::uint64_t edge = ~kLow[a];
                for (int i = first[c]; i < first[c + 1]; ++i)
                    for (int j = first[d]; j < first[d + 1]; ++j) {
                        if (!(made[i].mask & edge & ~C.cut[a] & (made[j].mask << (3 * kStep[a])))) continue;
                        for (int k = 0; k < 8; ++k) {
                            if (k >> a & 1) at.join(i * 8 + k, j * 8 + (k & ~(1 << a)));
                        }
                    }
            }
        for (const auto& a : aslant_) {
            if (a.a >> 6 == a.b >> 6) continue;
            const int i = find(a.a), j = find(a.b);
            common(made[i], made[j], [&](int k, int l) { at.join(i * 8 + k, j * 8 + l); });
        }

        root.resize(std::size_t(ng) * 8);
        Sets             whole(ng);
        std::vector<int> holder(std::size_t(ng) * 8, -1);
        for (int x = 0; x < ng * 8; ++x) {
            root[x] = at.root(x);
            int& f  = holder[root[x]];
            if (f < 0) f = x >> 3;
            else whole.join(f, x >> 3);
        }
        piece.resize(ng);
        std::vector<int> most(ng, 0);
        for (int g = 0; g < ng; ++g) {
            piece[g]       = whole.root(g);
            most[piece[g]] = std::max(most[piece[g]], count(made[g].mask));
        }

        // The thin end of a wedge can hold samples with no neighbour straight along x, y or z. Each such crumb is joined
        // aslant to the nearest sample it can see.
        bool             more = false;
        std::vector<int> held(ng, 0);// by piece
        // Where the surface is still in one the cage is too: a neck of flesh between two cuts can be thinner than the links
        // are apart.
        if (round < 3) {
            const auto was = aslant_.size();
            for (const auto& [a, b] : bridge_) {
                if (!there(a) || !there(b)) continue;
                const int i = find(a), j = find(b);
                if (i == j || groups[made[i].old].part != groups[made[j].old].part) continue;
                bool touch = made[i].old == made[j].old;
                if (made[i].cell != made[j].cell) {
                    bool holds = false;
                    common(made[i], made[j], [&](int k, int l) { touch = true, holds = holds || root[i * 8 + k] == root[j * 8 + l]; });
                    touch = touch && !holds;
                }
                if (touch) aslant_.push_back({a, b, true});
            }
            if (aslant_.size() != was) {
                for (std::size_t i = was; i < aslant_.size(); ++i) cells_[aslant_[i].a >> 6].torn = cells_[aslant_[i].b >> 6].torn = true;
                continue;
            }
        }
        if (round < 6) {
            for (int g = 0; g < ng; ++g) {
                if (most[piece[g]] > kCrumb) continue;
                const int part = groups[made[g].old].part;
                const auto use = sheetsOf(part);
                double     best = 1e30;
                Aslant     tie;
                for (std::uint64_t m = made[g].mask; m; m &= m - 1) {
                    const int   a = made[g].cell * 64 + std::countr_zero(m), s = a & 63;
                    const int * G = cells_[made[g].cell].g;
                    const int   p[3] = {G[0] * 4 + (s & 3), G[1] * 4 + ((s >> 2) & 3), G[2] * 4 + (s >> 4)};
                    for (int z = -2; z <= 2; ++z)
                        for (int y = -2; y <= 2; ++y)
                            for (int x = -2; x <= 2; ++x) {
                                const int e[3] = {p[0] + x, p[1] + y, p[2] + z};
                                if (e[0] < 0 || e[1] < 0 || e[2] < 0) continue;
                                const int c = cellAt(e[0] >> 2, e[1] >> 2, e[2] >> 2);
                                if (c < 0) continue;
                                const int b = c * 64 + (e[0] & 3) + 4 * (e[1] & 3) + 16 * (e[2] & 3);
                                if (!(cells_[c].inside >> (b & 63) & 1)) continue;
                                const int    j    = find(b);
                                const double cost = x * x + y * y + z * z + (most[piece[j]] > kCrumb ? 0. : 100.);
                                if (piece[j] == piece[g] || groups[made[j].old].part != part || cost >= best) continue;
                                bool touch = c == made[g].cell ? made[j].old == made[g].old : false;
                                if (c != made[g].cell) common(made[g], made[j], [&](int, int) { touch = true; });
                                if (!touch || blocked(place(a), place(b), use)) continue;
                                best = cost;
                                tie  = {a, b};
                            }
                }
                if (best < 1e30) aslant_.push_back(tie), held[piece[g]] = 1, more = true;
            }
            // One that sees nothing is too small to go its own way: its cell is shared out among the others in it.
            for (int g = 0; g < ng; ++g) {
                if (most[piece[g]] > kCrumb || held[piece[g]]) continue;
                Cell& C = cells_[made[g].cell];
                if (!(C.inside & ~made[g].mask)) continue;
                C.inside &= ~made[g].mask;
                C.torn = dropped_ = more = true;
            }
            if (more) {
                std::erase_if(aslant_, [&](const Aslant& a) { return !there(a.a) || !there(a.b); });
            }
        }
        if (!more) break;
    }

    // Numbers for the pieces: of those a part came apart into, the largest keeps its number.
    const int           ng = static_cast<int>(made.size());
    std::vector<double> volume(ng, 0);
    const auto          share = [&](const Made& g) { return double(std::popcount(g.mask)) / std::popcount(cells_[g.cell].inside); };
    for (int g = 0; g < ng; ++g) {
        for (const float v : cells_[made[g].cell].volume) volume[piece[g]] += v * share(made[g]);
    }
    std::vector<int> largest(m_.parts.size(), -1), number(ng, -1);
    for (int g = 0; g < ng; ++g) {
        int& l = largest[groups[made[g].old].part];
        if (piece[g] == g && (l < 0 || volume[g] > volume[l])) l = g;
    }
    int parts = static_cast<int>(m_.parts.size());
    std::vector<int> from(parts);
    std::iota(from.begin(), from.end(), 0);
    for (int p = 0; p < static_cast<int>(largest.size()); ++p) number[largest[p]] = p;
    for (int g = 0; g < ng; ++g) {
        if (piece[g] == g && number[g] < 0) number[g] = parts++, from.push_back(groups[made[g].old].part);
    }
    for (auto& s : sheets) {
        s.owner.resize(parts, 0);
        for (int p = 0; p < parts; ++p) s.owner[p] = s.owner[from[p]];
    }

    // The new cage: what a copy of a cell does not know by itself it takes from the cell that held its samples.
    std::vector<int> order(ng), node(std::size_t(ng) * 8, -1);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return number[piece[a]] < number[piece[b]]; });
    const float             cell = static_cast<float>(h);
    std::vector<F4>         rest, info, x, prev, carry;
    std::vector<U4>         partsOf(parts);
    std::vector<Group>      next(ng);
    std::vector<std::uint32_t> nodeWas, cellWas(ng);
    const auto before = [](const std::vector<std::uint32_t>& was, std::uint32_t i) { return was.empty() ? i : was[i]; };
    for (int g = 0; g < ng; ++g) cellWas[g] = before(m_.cellWas, static_cast<std::uint32_t>(made[g].old));
    for (const int g : order) {
        const int p = number[piece[g]];
        next[g].cell = made[g].cell;
        next[g].mask = made[g].mask;
        next[g].part = p;
        for (int k = 0; k < 8; ++k) {
            int& n = node[root[g * 8 + k]];
            if (n < 0) {
                n = static_cast<int>(rest.size());
                const auto o = groups[made[g].old].node[k];
                rest.push_back({m_.rest[o].x, m_.rest[o].y, m_.rest[o].z, static_cast<float>(p)});
                info.push_back({0.f, 0.f, 0.f, m_.info[o].w});
                x.push_back(m_.x[o]);
                prev.push_back(m_.prev[o]);
                carry.push_back(m_.carry[o]);
                nodeWas.push_back(before(m_.nodeWas, o));
                if (partsOf[p].y++ == 0) partsOf[p].x = static_cast<std::uint32_t>(n);
            }
            next[g].node[k] = static_cast<std::uint32_t>(n);
        }
    }
    for (auto& p : partsOf) p.z = std::bit_cast<std::uint32_t>(cell);

    std::vector<U4>    tets(std::size_t(ng) * 5), cells(std::size_t(ng) * 2);
    std::vector<F4>    dmInv(std::size_t(ng) * 15), rot(std::size_t(ng) * 10);
    std::vector<float> tetVolume(std::size_t(ng) * 5), tetFirm(std::size_t(ng) * 5);
    for (auto& C : cells_) C.groups.clear();
    for (int g = 0; g < ng; ++g) {
        Cell&       C = cells_[made[g].cell];
        const auto* n = next[g].node;
        const float s = static_cast<float>(share(made[g]));
        C.groups.push_back(g);
        cells[g * 2]     = {n[0], n[1], n[2], n[3]};
        cells[g * 2 + 1] = {n[4], n[5], n[6], n[7]};
        for (int t = 0; t < 5; ++t) {
            const int id = g * 5 + t, old = made[g].old * 5 + t;
            tets[id]      = {n[C.corner[t][0]], n[C.corner[t][1]], n[C.corner[t][2]], n[C.corner[t][3]]};
            tetVolume[id] = C.volume[t] * s;
            tetFirm[id]   = C.firm[t];
            for (int i = 0; i < 3; ++i) dmInv[id * 3 + i] = C.inverse[t * 3 + i];
            rot[id * 2]     = m_.rot[old * 2];
            rot[id * 2 + 1] = m_.rot[old * 2 + 1];
            for (const auto v : {tets[id].x, tets[id].y, tets[id].z, tets[id].w}) {
                info[v].x += .25f * tetVolume[id];
                info[v].y += 1.f;
            }
        }
    }
    const std::size_t nn = rest.size();
    m_.nodeStart.assign(nn + 1, 0u);
    for (const auto& t : tets) {
        for (const auto v : {t.x, t.y, t.z, t.w}) ++m_.nodeStart[v + 1];
    }
    std::partial_sum(m_.nodeStart.begin(), m_.nodeStart.end(), m_.nodeStart.begin());
    m_.nodeTets.resize(tets.size() * 4);
    auto put = m_.nodeStart;
    for (std::size_t t = 0; t < tets.size(); ++t) {
        const std::uint32_t v[4] = {tets[t].x, tets[t].y, tets[t].z, tets[t].w};
        for (int k = 0; k < 4; ++k) m_.nodeTets[put[v[k]]++] = static_cast<std::uint32_t>(t * 4 + k);
    }
    m_.rest      = std::move(rest);
    m_.info      = std::move(info);
    m_.x         = std::move(x);
    m_.prev      = std::move(prev);
    m_.carry     = std::move(carry);
    m_.moved     = m_.x;
    m_.parts     = std::move(partsOf);
    m_.tets      = std::move(tets);
    m_.cells     = std::move(cells);
    m_.dmInv     = std::move(dmInv);
    m_.rot       = std::move(rot);
    m_.tetVolume = std::move(tetVolume);
    m_.tetFirm   = std::move(tetFirm);
    m_.corr.assign(m_.tets.size() * 4, {});
    m_.deform.assign(nn * 3, {});
    m_.body.assign(m_.parts.size() * 3, {});
    m_.nodeWas = std::move(nodeWas);
    m_.cellWas = std::move(cellWas);
    groups     = std::move(next);
    deform();
    refresh();
}

// How far outside the surface every corner of the cage lies, the cut faces being surface too. A copy of a cell reaches
// through the cut: its corners over there are outside by as much as they are beyond it.
void Cutter::margins() {
    const int        nn = static_cast<int>(m_.rest.size());
    std::vector<int> start(nn + 1, 0), at(groups.size() * 8);
    for (const auto& g : groups) {
        for (const auto n : g.node) ++start[n + 1];
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    auto put = start;
    for (std::size_t x = 0; x < at.size(); ++x) at[put[groups[x >> 3].node[x & 7]]++] = static_cast<int>(x);
    still_.resize(nn);
    each(nn, [&](int n) {
        const int   x = at[start[n]], k = x & 7;
        const Cell& c = cells_[groups[x >> 3].cell];
        const int   g[3] = {c.g[0] + (k & 1), c.g[1] + ((k >> 1) & 1), c.g[2] + (k >> 2)};
        const V3    X    = o_ + V3{double(g[0]), double(g[1]), double(g[2])} * h;
        double      z = c.z[k], still = z;
        for (const auto& near : cornerNear_[g[0] + (n_[0] + 1) * (g[1] + (n_[1] + 1) * g[2])]) {
            const Sheet& s = sheets[near.sheet];
            if (!s.owner[groups[x >> 3].part]) continue;
            const int    i = near.point % s.nu, r = near.point / s.nu;
            const V3     d = X - s.p[near.point];
            const bool   within = quad(s, i - 1, r - 1) && quad(s, i, r - 1) && quad(s, i - 1, r) && quad(s, i, r);
            const double D = within ? std::abs(dot(d, gridNormal(s, i, r, 1))) : length(d);
            bool         seen = false;
            for (int j = start[n]; j < start[n + 1] && !seen; ++j) {
                const Group& o = groups[at[j] >> 3];
                for (const auto b : nearest_[at[j] & 7]) {
                    if (!(o.mask >> b & 1)) continue;
                    seen = !blocked(X, place(o.cell * 64 + b), {}, near.sheet);
                    break;
                }
            }
            z = std::max(z, seen ? -D : D);
            if (!s.open) still = std::max(still, seen ? -D : D);
        }
        m_.info[n].z = static_cast<float>(z);
        still_[n]    = static_cast<float>(still);
    });
}

// ── the surface ─────────────────────────────────────────────────────────────────────────────────────────────────────

// Splits the skin along a sheet and fills the outline that gives, once for each side.
void Cutter::fill(int si) {

    using Cross = Sheet::Cross;
    Sheet& s = sheets[si];
    s.v.clear();
    s.t.clear();
    s.odd = 0;
    const int nu = s.nu;

    // The sheet's own rim: where it ends in the flesh the slit ends.
    struct Rim {
        int                                 i0, r0, i1, r1;
        std::vector<std::pair<double, int>> stops;
    };
    std::vector<Rim> rim;
    for (int r = 0; r < s.rows; ++r)
        for (int i = 0; i + 1 < nu; ++i) {
            if (quad(s, i, r - 1) != quad(s, i, r)) rim.push_back({i, r, i + 1, r, {}});
        }
    for (int r = 0; r + 1 < s.rows; ++r)
        for (int i = 0; i < nu; ++i) {
            if (quad(s, i - 1, r) != quad(s, i, r)) rim.push_back({i, r, i, r + 1, {}});
        }

    const auto crossing = [&](int t, int k) -> Cross* {
        const auto it = s.cross.find(triEdge_[t * 3 + k]);
        return it != s.cross.end() && it->second.hits % 2 == 1 ? &it->second : nullptr;
    };
    const auto crossingAt = [&](int t, int k) {
        const Edge& e = edges_[triEdge_[t * 3 + k]];
        const Cross* c = crossing(t, k);
        return base_[e.a].X + (base_[e.b].X - base_[e.a].X) * c->t;
    };

    // A chord across every triangle the sheet goes through; to where the rim comes through it, in the one a slit ends in.
    struct Tip {
        V3     X;
        double u = 0, v = 0, along = 0;
        int    rim = -1, topo = -1;
    };
    struct Chord {
        int    tri = 0, i = 0, j = -1;
        Cross *a = nullptr, *b = nullptr;
        int    tip  = -1;
        bool   plus = false;// what follows `a` going round the triangle is on the plus side
    };
    std::vector<Tip>   tips;
    std::vector<Chord> chords;
    for (auto& [e, c] : s.cross) c.chords = 0;
    for (const int t : s.hit) {
        Cross* c[3];
        int    n = 0;
        for (int k = 0; k < 3; ++k) n += (c[k] = crossing(t, k)) != nullptr;
        if (n == 0) continue;
        if (n == 3) {
            int l = 0;
            for (int k = 1; k < 3; ++k) {
                if (c[k]->v > c[l]->v) l = k;
            }
            c[l] = nullptr;
            n    = 2;
        }
        const Tri& T = baseTris_[t];
        Chord      d;
        d.tri = t;
        if (n == 2) {
            d.i = c[0] ? 0 : 1;
            d.j = c[2] ? 2 : 1;
            d.a = c[d.i];
            d.b = c[d.j];
            ++d.b->chords;
        } else {
            d.i = c[0] ? 0 : c[1] ? 1 : 2;
            d.a = c[d.i];
            const V3 &   A = base_[T.v[0]].X, &B = base_[T.v[1]].X, &C = base_[T.v[2]].X;
            const V3     N = cross(B - A, C - A), from = crossingAt(t, d.i);
            const double nn = dot(N, N);
            Tip          best;
            double       far = 1e30;
            for (std::size_t k = 0; k < rim.size(); ++k) {
                const V3 &   p = s.p[rim[k].r0 * nu + rim[k].i0], &e = s.p[rim[k].r1 * nu + rim[k].i1];
                const double dp = dot(N, p - A), de = dot(N, e - A);
                if ((dp >= 0) == (de >= 0)) continue;
                const double f = dp / (dp - de);
                const V3     X = p + (e - p) * f;
                if (dot(cross(B - A, X - A), N) <= 1e-9 * nn || dot(cross(C - B, X - B), N) <= 1e-9 * nn || dot(cross(A - C, X - C), N) <= 1e-9 * nn) continue;
                const double l = length(X - from);
                if (l >= far) continue;
                far  = l;
                best = {X, rim[k].i0 + (rim[k].i1 - rim[k].i0) * f, rim[k].r0 + (rim[k].r1 - rim[k].r0) * f, f, static_cast<int>(k), -1};
            }
            if (best.rim < 0) continue;
            d.tip = static_cast<int>(tips.size());
            tips.push_back(best);
        }
        ++d.a->chords;
        const Edge& E = edges_[triEdge_[t * 3 + d.i]];
        d.plus = (base_[E.a].topo == base_[T.v[(d.i + 1) % 3]].topo) == d.a->firstPlus;
        chords.push_back(d);
    }
    for (auto& [e, c] : s.cross) {
        if (c.chords == 1 && edges_[e].t[1] < 0) c.chords = 2;
    }
    std::erase_if(chords, [](const Chord& d) {// a slit inside one triangle
        if (d.tip < 0 || d.a->chords > 1) return false;
        d.a->chords = 0;
        return true;
    });
    // Two next to each other on the outline and closer than the sheet is rough: in which order they come is chance. One point.
    for (auto& [e, c] : s.cross) {
        const V3 &A = base_[edges_[e].a].X, &B = base_[edges_[e].b].X;
        c.X    = A + (B - A) * c.t;
        c.same = nullptr;
    }
    for (const auto& d : chords) {
        if (d.tip >= 0 || d.a->chords != 2 || d.b->chords != 2) continue;
        Cross *a = d.a->root(), *b = d.b->root();
        if (a != b && length(a->X - b->X) < 1e-4 * h) b->same = a;
    }
    const int firstId = points_;// the points of the outline
    for (auto& [e, c] : s.cross) {
        if (c.chords == 0 || c.same) continue;
        c.id[0] = points_++;
        c.id[1] = c.chords > 1 ? points_++ : c.id[0];
    }
    for (auto& [e, c] : s.cross) {
        if (c.chords == 0 || !c.same) continue;
        const Cross* r = c.root();
        c.id[0] = r->id[0], c.id[1] = r->id[1], c.X = r->X;
    }
    std::unordered_map<int, int> chordOf;
    for (std::size_t i = 0; i < chords.size(); ++i) {
        chordOf[chords[i].tri] = static_cast<int>(i);
        if (chords[i].tip >= 0) tips[chords[i].tip].topo = points_++;
    }
    const int lastId = points_;

    // The triangles it goes through, split.
    std::map<std::array<int, 3>, int> made;
    const auto on = [&](const Cross& c, int side, int a, int b) {
        if (comesFirst(base_[b].X, base_[a].X)) std::swap(a, b);
        auto [it, isNew] = made.try_emplace({c.id[side], a, b}, static_cast<int>(s.v.size()));
        if (isNew) {
            const Vert &A = base_[a], &B = base_[b];
            Vert        v = A;
            v.X    = c.X;
            v.N    = unit(A.N + (B.N - A.N) * c.t);
            blend(v, {&A, &B}, {1 - c.t, c.t});
            v.topo = c.id[side];
            v.twin = -1;
            s.v.push_back(v);
        }
        return ~it->second;
    };
    std::vector<int>                id;
    std::vector<V3>                 X;
    std::vector<std::array<int, 3>> out;
    for (const int t : s.hit) {
        const Tri& T = baseTris_[t];
        const V3   N = unit(cross(base_[T.v[1]].X - base_[T.v[0]].X, base_[T.v[2]].X - base_[T.v[0]].X));
        const auto add  = [&](int v) { id.push_back(v), X.push_back(v >= 0 ? base_[v].X : s.v[~v].X); };
        const auto stop = [&](int e, int side) { add(on(*crossing(t, e), side, T.v[e], T.v[(e + 1) % 3])); };
        const auto walk = [&](int e, int to, int side, int sideAtEnd) {
            id.clear(), X.clear();
            stop(e, side);
            for (;;) {
                e = (e + 1) % 3;
                add(T.v[e]);
                if (e == to) break;
                const Cross* c = crossing(t, e);
                if (c && c->chords > 0) stop(e, 0);
            }
            stop(to, sideAtEnd);
        };
        out.clear();
        const auto it = chordOf.find(t);
        if (it == chordOf.end()) {
            id.clear(), X.clear();
            for (int e = 0; e < 3; ++e) {
                add(T.v[e]);
                const Cross* c = crossing(t, e);
                if (c && c->chords > 0) stop(e, 0);
            }
            slice(id, X, N, out);
        } else {
            const Chord& d    = chords[it->second];
            const int    side = d.plus ? 0 : 1;
            if (d.tip < 0) {
                walk(d.i, d.j, side, side);
                slice(id, X, N, out);
                walk(d.j, d.i, 1 - side, 1 - side);
                slice(id, X, N, out);
            } else {
                const Tip& tip = tips[d.tip];
                const Vert &A = base_[T.v[0]], &B = base_[T.v[1]], &C = base_[T.v[2]];
                const V3     F = cross(B.X - A.X, C.X - A.X);
                const double b = dot(cross(tip.X - A.X, C.X - A.X), F) / dot(F, F), c = dot(cross(B.X - A.X, tip.X - A.X), F) / dot(F, F), a = 1 - b - c;
                Vert         v = A;
                v.X    = tip.X;
                v.N    = unit(A.N * a + B.N * b + C.N * c);
                blend(v, {&A, &B, &C}, {a, b, c});
                v.topo = tip.topo;
                v.twin = -1;
                s.v.push_back(v);
                const int end = ~static_cast<int>(s.v.size() - 1);
                walk(d.i, d.i, side, 1 - side);
                for (std::size_t k = 0; k + 1 < id.size(); ++k) out.push_back({id[k], id[k + 1], end});
            }
        }
        const auto topo = [&](int v) { return v >= 0 ? base_[v].topo : s.v[~v].topo; };
        for (const auto& o : out) {
            const int a = topo(o[0]), b = topo(o[1]), c = topo(o[2]);
            if (a != b && b != c && c != a) s.t.push_back({{o[0], o[1], o[2]}, T.part, T.inner});
        }
    }
    if (chords.empty()) return;

    // The outline, laid flat: along the blade's edge and on the way it went, in metres. Flesh is on the left of each line.
    const auto flat = [&](double u, double v) { return P2{u * s.wide, way(s, u, v)}; };
    struct End {
        const Cross* c   = nullptr;
        int          tip = -1;
    };
    struct Line {
        int              a = 0, b = 0;
        End              from, to;
        std::vector<int> along;
    };
    double lo = 1e30, hi = -1e30;
    for (std::size_t k = 0; k < s.S.size(); ++k) {
        if (s.ok[k]) lo = std::min(lo, s.S[k]), hi = std::max(hi, s.S[k]);
    }
    Triangulation     T({0., lo}, {(nu - 1) * s.wide, hi});
    std::vector<Line> lines;
    for (const auto& d : chords) {
        Line         l;
        const Cross *a = d.a->root(), *b = d.b ? d.b->root() : nullptr;
        if (a == b) continue;
        l.from = {a, -1};
        l.to   = {b, d.tip};
        l.a    = T.insert(flat(a->u, a->v));
        l.b    = d.tip < 0 ? T.insert(flat(b->u, b->v)) : T.insert(flat(tips[d.tip].u, tips[d.tip].v));
        if (d.plus) std::swap(l.a, l.b), std::swap(l.from, l.to);
        lines.push_back(l);
    }
    std::vector<int> onRim;
    std::vector<std::pair<int, int>> ties;
    for (const auto& t : tips) {
        if (t.topo >= 0) rim[t.rim].stops.emplace_back(t.along, T.insert(flat(t.u, t.v)));
    }
    bool ends = std::any_of(tips.begin(), tips.end(), [](const Tip& t) { return t.topo >= 0; });
    for (const auto& [e, c] : s.cross) {
        if (c.chords != 1) continue;
        // The slit ends on an edge: from there straight to the rim.
        ++s.odd;
        ends = true;
        const P2 p = flat(c.u, c.v);
        double   best = 1e30, along = 0;
        int      which = 0;
        for (std::size_t k = 0; k < rim.size(); ++k) {
            const P2     a = flat(rim[k].i0, rim[k].r0), b = flat(rim[k].i1, rim[k].r1);
            const double dx = b.x - a.x, dy = b.y - a.y, f = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy), 0., 1.);
            const double d = std::hypot(a.x + dx * f - p.x, a.y + dy * f - p.y);
            if (d < best) best = d, along = f, which = static_cast<int>(k);
        }
        const auto& R = rim[which];
        const int   b = T.insert(flat(R.i0 + (R.i1 - R.i0) * along, R.r0 + (R.r1 - R.r0) * along));
        rim[which].stops.emplace_back(along, b);
        ties.emplace_back(T.insert(p), b);
    }
    for (auto& l : lines) T.connect(l.a, l.b, &l.along);
    if (ends) {
        for (auto& r : rim) {
            std::sort(r.stops.begin(), r.stops.end());
            int at = T.insert(flat(r.i0, r.r0));
            onRim.push_back(at);
            r.stops.emplace_back(1., T.insert(flat(r.i1, r.r1)));
            for (const auto& [f, p] : r.stops) T.connect(at, p, &onRim), at = p;
        }
        for (const auto& [a, b] : ties) T.connect(a, b, &onRim);
    }
    s.odd += T.met;

    // Which of the regions are flesh: those the outline has on its left.
    std::vector<char> flesh;
    std::map<std::pair<int, int>, std::array<int, 2>> outline;// its edges, and how often it goes along each, either way
    const auto sort = [&] {
        for (auto& t : T.tris) t.region = -1;
        const int           n = T.regions();
        std::vector<double> in(n, 0), no(n, 0);
        outline.clear();
        for (const auto& l : lines)
            for (std::size_t k = 0; k + 1 < l.along.size(); ++k) ++outline[std::minmax(l.along[k], l.along[k + 1])][l.along[k] < l.along[k + 1] ? 0 : 1];
        for (const auto& [e, way] : outline) {
            const double len = std::hypot(T.points[e.first].x - T.points[e.second].x, T.points[e.first].y - T.points[e.second].y);
            const int    a = T.leftOf(e.first, e.second), b = T.leftOf(e.second, e.first);
            if (a >= 0) (way[0] ? in : no)[T.tris[a].region] += len;
            if (b >= 0) (way[1] ? in : no)[T.tris[b].region] += len;
        }
        flesh.assign(n, 0);
        for (int r = 0; r < n; ++r) flesh[r] = in[r] > no[r];
        for (const auto& t : T.tris) {
            if (T.outer(t.v[0]) || T.outer(t.v[1]) || T.outer(t.v[2])) flesh[t.region] = 0;
        }
    };
    sort();

    // Points inside, evenly, on places of their own so that they stay where they are as the cut grows.
    const double    e = h / 3, high = e * std::sqrt(.75);
    std::vector<P2> inner;
    for (const auto& t : T.tris) {
        if (!flesh[t.region]) continue;
        const P2 &   a = T.points[t.v[0]], &b = T.points[t.v[1]], &c = T.points[t.v[2]];
        const int    y0 = static_cast<int>(std::ceil(std::min({a.y, b.y, c.y}) / high)), y1 = static_cast<int>(std::floor(std::max({a.y, b.y, c.y}) / high));
        for (int y = y0; y <= y1; ++y) {
            const double shift = y & 1 ? .5 : 0.;
            const int    x0 = static_cast<int>(std::ceil(std::min({a.x, b.x, c.x}) / e - shift)), x1 = static_cast<int>(std::floor(std::max({a.x, b.x, c.x}) / e - shift));
            for (int x = x0; x <= x1; ++x) {
                const P2 p{(x + shift) * e, y * high};
                bool     in = true;
                for (int k = 0; k < 3 && in; ++k) {
                    const P2 &f = T.points[t.v[k]], &g = T.points[t.v[(k + 1) % 3]];
                    in = exact::turn(f, g, p) >= 0 && std::hypot(p.x - f.x, p.y - f.y) > .5 * e;
                    if (in && t.fixed[k]) in = std::abs((g.x - f.x) * (p.y - f.y) - (g.y - f.y) * (p.x - f.x)) > .4 * e * std::hypot(g.x - f.x, g.y - f.y);
                }
                if (in) inner.push_back(p);
            }
        }
    }
    for (const auto& p : inner) T.insert(p);
    sort();

    // One side and the other. A point is as many points as the outline parts the flesh round it into.
    Sets corner(T.tris.size() * 3);
    for (std::size_t t = 0; t < T.tris.size(); ++t) {
        if (!flesh[T.tris[t].region]) continue;
        for (int k = 0; k < 3; ++k) {
            const int a = T.tris[t].v[k], b = T.tris[t].v[(k + 1) % 3], o = T.tris[t].n[k];
            if (o < 0 || !flesh[T.tris[o].region] || (T.tris[t].fixed[k] && outline.count(std::minmax(a, b)))) continue;
            for (int j = 0; j < 3; ++j) {
                if (T.tris[o].v[j] == a) corner.join(static_cast<int>(t) * 3 + k, o * 3 + j);
                if (T.tris[o].v[j] == b) corner.join(static_cast<int>(t) * 3 + (k + 1) % 3, o * 3 + j);
            }
        }
    }
    const auto cornerAt = [&](int t, int p) {
        for (int k = 0; k < 3; ++k) {
            if (T.tris[t].v[k] == p) return corner.root(t * 3 + k);
        }
        return -1;
    };
    std::unordered_map<int, End> endAt;
    for (const auto& l : lines) {
        if (l.along.size() < 2) continue;
        const int a = T.leftOf(l.along[0], l.along[1]), b = T.leftOf(l.along[l.along.size() - 2], l.along.back());
        if (a >= 0) endAt[cornerAt(a, l.along.front())] = l.from;
        if (b >= 0) endAt[cornerAt(b, l.along.back())] = l.to;
    }
    std::vector<char> atRim(T.points.size(), 0);
    for (const int p : onRim) atRim[p] = 1;
    s.n.assign(s.v.size(), {});
    std::unordered_map<int, int> twins;// the plus one; the minus one follows it
    const auto vertex = [&](int t, int k) {
        const int at0 = corner.root(t * 3 + k), p = T.tris[t].v[k];
        auto [it, isNew] = twins.try_emplace(at0, static_cast<int>(s.v.size()));
        if (!isNew) return it->second;
        Vert   v;
        double a, b;
        int    plus, minus;
        unflat(s, T.points[p].x, T.points[p].y, a, b);
        const auto at = endAt.find(at0);
        if (at != endAt.end() && at->second.tip >= 0) {
            const Tip& tip = tips[at->second.tip];
            a = tip.u, b = tip.v;
            v.X  = tip.X;
            plus = minus = tip.topo;
        } else if (at != endAt.end()) {
            const Cross* c = at->second.c;
            a = c->u, b = c->v;
            v.X   = sheetPoint(s, a, b);
            plus  = c->id[0];
            minus = c->id[1];
        } else {
            v.X   = sheetPoint(s, a, b);
            plus  = points_++;
            minus = atRim[p] ? plus : points_++;
        }
        const V3  n = sheetNormal(s, a, b);
        const int i = std::clamp(static_cast<int>(a), 0, nu - 2), r = std::clamp(static_cast<int>(b), 0, s.rows - 2);
        int       id[3];
        corners(s, 2 * (r * (nu - 1) + i) + (b - r <= a - i ? 0 : 1), id);
        V3 square = cross(s.p[id[1]] - s.p[id[0]], s.p[id[2]] - s.p[id[0]]);
        if (length(square) < 1e-3 * h * h / 32) square = n;
        v.u        = static_cast<float>(T.points[p].x);
        v.v        = static_cast<float>(T.points[p].y);
        if (uvOf_) {
            const Vector2 uv = uvOf_({static_cast<float>(v.X.x), static_cast<float>(v.X.y), static_cast<float>(v.X.z)});
            v.u = uv.x, v.v = uv.y;
        }
        v.inner    = 1;
        v.sheet    = si;
        v.side     = 1;
        v.N        = -n;
        v.topo     = plus;
        v.twin     = static_cast<int>(s.v.size()) + 1;
        s.v.push_back(v);
        v.side = -1;
        v.N    = n;
        v.topo = minus;
        v.twin = static_cast<int>(s.v.size()) - 1;
        s.v.push_back(v);
        s.n.resize(s.v.size(), unit(square));
        return it->second;
    };
    for (int t = 0; t < static_cast<int>(T.tris.size()); ++t) {
        if (!flesh[T.tris[t].region]) continue;
        const int a = vertex(t, 0), b = vertex(t, 1), c = vertex(t, 2);
        s.t.push_back({{~a, ~c, ~b}, s.part, 1});
        s.t.push_back({{~(a + 1), ~(b + 1), ~(c + 1)}, s.part, 1});
    }
    part(s, firstId, lastId);
}

// Two pieces may meet in a point of the outline and nowhere else round it. Each gets one of its own: points from `first`
// up to `last` become as many as there are fans of triangles round them.
void Cutter::part(Sheet& s, int first, int last) {
    struct Side {
        int a, b;// points, the lower one first
        int at;  // the corner at a, the corner at b: 3 t + k
        int bt;
        bool operator<(const Side& o) const { return std::tie(a, b, at) < std::tie(o.a, o.b, o.at); }
    };
    const auto topo = [&](int v) { return v >= 0 ? base_[v].topo : s.v[~v].topo; };
    std::vector<Side> sides;
    for (int t = 0; t < static_cast<int>(s.t.size()); ++t) {
        int p[3];
        for (int k = 0; k < 3; ++k) p[k] = topo(s.t[t].v[k]);
        for (int k = 0; k < 3; ++k) {
            const int j = (k + 1) % 3, a = p[k], b = p[j];
            if ((a < first || a >= last) && (b < first || b >= last)) continue;
            sides.push_back(a < b ? Side{a, b, t * 3 + k, t * 3 + j} : Side{b, a, t * 3 + j, t * 3 + k});
        }
    }
    std::sort(sides.begin(), sides.end());
    Sets fan(s.t.size() * 3);
    for (std::size_t i = 0; i < sides.size();) {
        std::size_t e = i + 1;
        while (e < sides.size() && sides[e].a == sides[i].a && sides[e].b == sides[i].b) ++e;
        if (e - i == 2) fan.join(sides[i].at, sides[i + 1].at), fan.join(sides[i].bt, sides[i + 1].bt);// with four of them two pieces meet along it
        i = e;
    }
    std::vector<int>                                 kept(last - first, -1);
    std::map<int, int>                               point; // by fan: its point, if that is a new one
    std::map<std::pair<int, int>, int>               copy;  // by fan and vertex
    for (int t = 0; t < static_cast<int>(s.t.size()); ++t) {
        for (int k = 0; k < 3; ++k) {
            const int v = s.t[t].v[k], p = topo(v);
            if (p < first || p >= last) continue;
            const int f = fan.root(t * 3 + k);
            int&      at = kept[p - first];
            if (at < 0) at = f;
            if (at == f) continue;
            const auto [it, isNew] = point.try_emplace(f, points_);
            points_ += isNew;
            const auto [c, first_] = copy.try_emplace({f, v}, static_cast<int>(s.v.size()));
            if (first_) {
                Vert w = s.v[~v];
                w.topo = it->second;
                s.v.push_back(w);
                s.n.push_back(s.n[~v]);
            }
            s.t[t].v[k] = ~c->second;
        }
    }
}

// own: the sheet this surface is a face of. What is drawn of it lies on it only as well as its triangles follow it, so the
// place has to be seen to lie on the flesh's side of it.
bool Cutter::under(const V3& on, const V3& in, double depth, const std::vector<char>& use, int own, V3& probe) const {
    for (int k = 0; k < 4; ++k, depth *= .25) {
        probe = on + in * depth;
        if (!blocked(on, probe, use, -1, own) && (own < 0 || blocked(on - in * depth, probe, {}, own))) return true;
    }
    return false;
}

// The sample a place hangs on: the nearest it can see, in its own cell if there is one; -1 if it sees none.
int Cutter::tie(const V3& probe, const std::vector<char>& use) const {
    int g[3];
    for (int i = 0; i < 3; ++i) g[i] = std::clamp(static_cast<int>(std::floor((probe[i] - o_[i]) / h)), 0, n_[i] - 1);
    struct Near {
        double d2;
        int    sample;
        bool   operator<(const Near& o) const { return d2 < o.d2 || (d2 == o.d2 && sample < o.sample); }
    };
    Near       near[512];
    int        n = 0;
    const auto take = [&]() {
        // mostly the first will do
        for (int i = 0; i < n; ++i) {
            std::swap(near[i], *std::min_element(near + i, near + n));
            if (!blocked(probe, place(near[i].sample), use)) return near[i].sample;
        }
        return -1;
    };
    const int own = cellAt(g[0], g[1], g[2]);
    if (own >= 0) {
        for (std::uint64_t m = cells_[own].inside; m; m &= m - 1) {
            const int s = own * 64 + std::countr_zero(m);
            const V3  d = place(s) - probe;
            near[n++]   = {dot(d, d), s};
        }
        if (const int s = take(); s >= 0) return s;
    }
    n = 0;
    int p[3];
    for (int i = 0; i < 3; ++i) p[i] = static_cast<int>(std::floor((probe[i] - o_[i]) / q));
    for (int z = -3; z <= 3; ++z)
        for (int y = -3; y <= 3; ++y)
            for (int x = -3; x <= 3; ++x) {
                const int e[3] = {p[0] + x, p[1] + y, p[2] + z};
                if (e[0] < 0 || e[1] < 0 || e[2] < 0) continue;
                const int c = cellAt(e[0] >> 2, e[1] >> 2, e[2] >> 2), b = (e[0] & 3) + 4 * (e[1] & 3) + 16 * (e[2] & 3);
                if (c < 0 || c == own || !(cells_[c].inside >> b & 1)) continue;
                const V3 d = place(c * 64 + b) - probe;
                near[n++]  = {dot(d, d), c * 64 + b};
            }
    return take();
}

// Ties what the open sheets made or passed.
void Cutter::settle() {

    sampleOf_.resize(points_, -1);
    probeOf_.resize(points_);
    for (std::size_t i = basePoints_; i < sampleOf_.size(); ++i) sampleOf_[i] = -1;

    // What was tied across a new piece of a sheet.
    std::vector<char> seen(fresh_.size(), 0);
    std::vector<int>  again;
    const int         sx = n_[0] + 4, sy = n_[1] + 4, sz = n_[2] + 4;
    for (const int f : freshList_) {
        const int x = f % sx, y = f / sx % sy, z = f / (sx * sy);
        for (int c = std::max(z - 1, 0); c <= std::min(z + 1, sz - 1); ++c)
            for (int b = std::max(y - 1, 0); b <= std::min(y + 1, sy - 1); ++b)
                for (int a = std::max(x - 1, 0); a <= std::min(x + 1, sx - 1); ++a) {
                    const int at = a + sx * (b + sy * c);
                    if (!seen[at]) seen[at] = 1, again.insert(again.end(), pointNear_[at].begin(), pointNear_[at].end());
                }
        fresh_[f] = 0;
    }
    freshList_.clear();
    std::vector<int> sheetOfPart(m_.parts.size(), -1);
    for (std::size_t i = 0; i < sheets.size(); ++i) {
        if (sheets[i].open) sheetOfPart[sheets[i].part] = static_cast<int>(i);
    }
    std::vector<std::vector<char>> use(sheets.size());
    for (std::size_t i = 0; i < sheets.size(); ++i) {
        if (sheets[i].open) use[i] = sheetsOf(sheets[i].part), use[i][i] = 1;
    }
    std::vector<char> lost(points_, 0);// what it was tied by is not good any more
    if (dropped_) {
        for (int p = 0; p < basePoints_; ++p) {
            if (sampleOf_[p] >= 0 && !there(sampleOf_[p]) && aroundStart_[p] < aroundStart_[p + 1]) again.push_back(p), lost[p] = 1;
        }
        dropped_ = false;
    }
    each(static_cast<int>(again.size()), [&](int i) {
        const int  p = again[i];
        const Tri& t = baseTris_[around_[aroundStart_[p]]];
        const int  si = sheetOfPart[t.part];
        if (si < 0 || sampleOf_[p] < 0 || lost[p]) return;
        const V3& X = base_[t.v[base_[t.v[0]].topo == p ? 0 : base_[t.v[1]].topo == p ? 1 : 2]].X;
        lost[p]     = blocked(X, probeOf_[p], {}, si) || blocked(probeOf_[p], place(sampleOf_[p]), {}, si);
    });

    struct Best {
        double size = -1;// of the largest triangle round the point: the radius of the circle in it
        bool   sure = false;
        V3     on, in;   // in that triangle, and into the flesh from there
        double depth = 0;
        int    own   = -1;
    };
    std::vector<Best> best(points_);
    std::vector<int>  todo;
    for (std::size_t si = 0; si < sheets.size(); ++si) {
        const Sheet& s = sheets[si];
        if (!s.open) continue;
        todo.clear();
        const auto vert = [&](int v) -> const Vert& { return v >= 0 ? base_[v] : s.v[~v]; };
        const auto size = [](const Vert* const v[3]) {
            const double a = length(v[1]->X - v[0]->X), b = length(v[2]->X - v[1]->X), c = length(v[0]->X - v[2]->X);
            return length(cross(v[1]->X - v[0]->X, v[2]->X - v[0]->X)) / std::max(a + b + c, 1e-30);
        };
        // From the largest triangle round a point: a bit into it, and a hair under it. That is in the right flesh, unless
        // all there is are splinters.
        const auto look = [&](const Vert* const v[3], int k, double r) {
            const int p = v[k]->topo;
            if (best[p].size < 0) todo.push_back(p), best[p].size = 0;
            if (r <= best[p].size) return;
            const V3 in = (v[0]->X + v[1]->X + v[2]->X) * (1. / 3) - v[k]->X;
            best[p]     = {r, r > .1 * q, v[k]->X + in * .3, -unit(cross(v[1]->X - v[0]->X, v[2]->X - v[0]->X)), v[0]->inner ? kBeside * q : .01 * r, v[0]->inner ? v[0]->sheet : -1};
        };
        for (const auto& t : s.t) {
            const Vert* v[3] = {&vert(t.v[0]), &vert(t.v[1]), &vert(t.v[2])};
            if (v[0]->sheet == static_cast<int>(si) && v[0]->inner) continue;
            const double r = size(v);
            for (int k = 0; k < 3; ++k) look(v, k, r);
        }
        for (const int p : again) {
            if (lost[p] && best[p].size < 0 && sheetOfPart[baseTris_[around_[aroundStart_[p]]].part] == static_cast<int>(si)) best[p].size = 0, todo.push_back(p);
        }
        const std::size_t split = todo.size();
        for (std::size_t i = 0; i < split; ++i) {
            const int p = todo[i];
            if (p >= basePoints_) continue;
            for (int j = aroundStart_[p]; j < aroundStart_[p + 1]; ++j) {
                if (hitBy_[around_[j]] >= 0) continue;
                const Tri&  t    = baseTris_[around_[j]];
                const Vert* v[3] = {&base_[t.v[0]], &base_[t.v[1]], &base_[t.v[2]]};
                for (int k = 0; k < 3; ++k) {
                    if (v[k]->topo == p) look(v, k, size(v));
                }
            }
        }
        // What lies on the sheet: a hair off it.
        for (std::size_t k = 0; k < s.v.size(); ++k) {
            const Vert& v = s.v[k];
            if (v.sheet != static_cast<int>(si) || !v.inner || v.twin < 0 || best[v.topo].size >= 0) continue;
            todo.push_back(v.topo);
            best[v.topo] = {0, true, v.X, s.n[k] * v.side, kBeside * q, static_cast<int>(si)};
        }
        each(static_cast<int>(todo.size()), [&](int i) {
            const int p = todo[i];
            Best&     b = best[p];
            if (b.sure) b.sure = under(b.on, b.in, b.depth, use[si], b.own, probeOf_[p]);
            if (!b.sure) return;
            const int a = tie(probeOf_[p], use[si]);
            if (a >= 0) sampleOf_[p] = a;
            else b.sure = false;
        });

        // A point among splinters, or so far out in a thin edge that it sees no sample, goes with the nearest one along the
        // surface that is sure: that is the same flesh.
        std::unordered_map<int, std::vector<std::pair<int, double>>> beside;
        const auto sure = [&](int p) { return best[p].size < 0 || best[p].sure; };
        const auto join = [&](const Vert& a, const Vert& b) {
            if (sure(a.topo) && sure(b.topo)) return;
            const double d = length(b.X - a.X);
            beside[a.topo].emplace_back(b.topo, d);
            beside[b.topo].emplace_back(a.topo, d);
        };
        for (const auto& t : s.t)
            for (int k = 0; k < 3; ++k) join(vert(t.v[k]), vert(t.v[(k + 1) % 3]));
        for (const int p : todo) {
            if (sure(p) || p >= basePoints_) continue;
            for (int j = aroundStart_[p]; j < aroundStart_[p + 1]; ++j) {
                if (hitBy_[around_[j]] >= 0) continue;
                const Tri& t = baseTris_[around_[j]];
                for (int k = 0; k < 3; ++k) join(base_[t.v[k]], base_[t.v[(k + 1) % 3]]);
            }
        }
        using Way = std::pair<double, std::pair<int, int>>;// how far, the point, from which
        std::priority_queue<Way, std::vector<Way>, std::greater<>> open;
        for (const auto& [p, l] : beside) {
            if (sure(p)) open.push({0., {p, p}});
        }
        std::unordered_map<int, char> done;
        while (!open.empty()) {
            const auto [d, w] = open.top();
            open.pop();
            if (!done.try_emplace(w.first, 1).second) continue;
            if (!sure(w.first)) sampleOf_[w.first] = sampleOf_[w.second], probeOf_[w.first] = probeOf_[w.second];
            for (const auto& [o, l] : beside[w.first]) {
                if (!sure(o) && !done.count(o)) open.push({d + l, {o, w.first}});
            }
        }
        // A speck with no sample in it at all: with whatever is nearest.
        std::vector<int> alone;
        for (const int p : todo) {
            if (!sure(p) && !done.count(p)) alone.push_back(p);
        }
        if (!alone.empty()) {
            for (const int p : alone) {
                if (done.count(p)) continue;
                std::vector<int> all{p};
                done[p] = 1;
                for (std::size_t i = 0; i < all.size(); ++i) {
                    for (const auto& [o, l] : beside[all[i]]) {
                        if (done.try_emplace(o, 1).second) all.push_back(o);
                    }
                }
                int    nearest = -1;
                double d2 = 1e30;
                int    g[3];
                for (int i = 0; i < 3; ++i) g[i] = static_cast<int>(std::floor((probeOf_[p][i] - o_[i]) / h));
                for (int far = 1; nearest < 0 && far <= std::max({n_[0], n_[1], n_[2]}); far *= 2)
                    for (int z = -far; z <= far; ++z)
                        for (int y = -far; y <= far; ++y)
                            for (int x = -far; x <= far; ++x) {
                                const int c = cellAt(g[0] + x, g[1] + y, g[2] + z);
                                if (c < 0) continue;
                                for (std::uint64_t m = cells_[c].inside; m; m &= m - 1) {
                                    const int a = c * 64 + std::countr_zero(m);
                                    const V3  e = place(a) - probeOf_[p];
                                    if (!s.owner[groups[groupOf(a)].part] || dot(e, e) >= d2) continue;
                                    d2 = dot(e, e), nearest = a;
                                }
                            }
                for (const int o : all) sampleOf_[o] = nearest;
            }
        }
    }
}

void Cutter::gather(bool sorted) {
    verts = base_;
    tris.clear();
    for (std::size_t t = 0; t < baseTris_.size(); ++t) {
        if (hitBy_[t] < 0) tris.push_back(baseTris_[t]);
    }
    for (const auto& s : sheets) {
        if (!s.open) continue;
        const int from = static_cast<int>(verts.size());
        for (auto v : s.v) {
            if (v.twin >= 0) v.twin += from;
            verts.push_back(v);
        }
        for (auto t : s.t) {
            for (int& v : t.v) v = v >= 0 ? v : from + ~v;
            tris.push_back(t);
        }
    }
    if (!sorted) return;
    // No triangle is strung from one piece to another: one between two that lie as good as on each other goes with the
    // piece most of its corners are on.
    const int              made = static_cast<int>(tris.size());
    std::vector<int>       on(points_, -1);
    each(points_, [&](int p) {
        const int g = groupOf(sampleOf_[p]);
        if (g >= 0) on[p] = groups[g].part;
    }, 512);
    for (int i = 0; i < made; ++i) {
        Tri&      t = tris[i];
        const int p[3] = {verts[t.v[0]].topo, verts[t.v[1]].topo, verts[t.v[2]].topo};
        t.part = on[p[0]];
        if (on[p[0]] == on[p[1]] && on[p[1]] == on[p[2]]) continue;
        const int k = on[p[1]] == on[p[2]] ? 1 : 0;
        t.part = on[p[k]];
        for (int j = 0; j < 3; ++j) {
            if (on[p[j]] == t.part) continue;
            Vert v = verts[t.v[j]];
            v.topo = points_++;
            v.twin = -1;
            sampleOf_.push_back(sampleOf_[p[k]]);
            probeOf_.push_back(probeOf_[p[k]]);
            on.push_back(t.part);
            t.v[j] = static_cast<int>(verts.size());
            verts.push_back(v);
        }
    }
}

// The surface and what it touches with, as the solvers read them.
void Cutter::publish() {

    const auto at = [&](const Vert& v, int g) {
        const V3 a = (v.X - corner(cells_[groups[g].cell])) * (1 / h);
        return F4{static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z), std::bit_cast<float>(static_cast<std::uint32_t>(g))};
    };
    const int        nv = static_cast<int>(verts.size());
    std::vector<int> group(nv), place(nv);
    int              n = 0;
    for (const int inner : {0, 1}) {
        for (int v = 0; v < nv; ++v) {
            if (verts[v].inner == inner) place[v] = n++;
        }
        if (!inner) m_.outer = static_cast<std::uint32_t>(n);
    }
    m_.skin.resize(nv);
    m_.skinNormal.resize(nv);
    each(nv, [&](int i) {
        const Vert& v = verts[i];
        group[i]      = std::max(0, groupOf(sampleOf_[v.topo]));
        m_.skin[place[i]]       = at(v, group[i]);
        m_.skinNormal[place[i]] = f4(v.N);
    }, 512);

    // What touches: one point in every quarter of a cell, for each piece. On a cut face first.
    std::vector<char> cutNow(m_.parts.size(), 0), used(nv, 0);
    for (const auto& s : sheets) {
        for (std::size_t p = 0; s.open && p < cutNow.size(); ++p) cutNow[p] |= !s.asleep && s.owner[p];
    }
    for (const auto& t : tris) {
        for (const int i : t.v) used[i] = 1;
    }
    std::size_t room = 1024;
    while (room < 2 * verts.size()) room *= 2;
    std::vector<std::uint64_t> taken(room, ~0ull);
    m_.points.clear();
    for (const bool faces : {true, false}) {
        for (int i = 0; i < nv; ++i) {
            const Vert& v = verts[i];
            if (!used[i] || (v.side != 0) != faces) continue;
            const int  part = groups[group[i]].part;
            const V3   g = (v.X - o_) * (1 / q);
            const auto key = (std::uint64_t(part) << 48) | (std::uint64_t(static_cast<std::uint16_t>(g.x + 64)) << 32) | (std::uint64_t(static_cast<std::uint16_t>(g.y + 64)) << 16) | static_cast<std::uint16_t>(g.z + 64);
            std::size_t at = (key * 0x9e3779b97f4a7c15ull) >> 32 & (room - 1);
            while (taken[at] != ~0ull && taken[at] != key) at = (at + 1) & (room - 1);
            if (taken[at] == key) continue;
            taken[at] = key;
            int side = SoftMesh::Impl::kAnySide;
            if (const Sheet* s = faces ? &sheets[v.sheet] : nullptr; s && s->open && !s->asleep) {
                side = v.twin >= 0 && group[v.twin] == group[i] ? SoftMesh::Impl::kNotYet : v.side * (s->turned ? -1 : 1) * (SoftMesh::Impl::kFace + s->blade);
            } else if (cutNow[part]) {
                side = SoftMesh::Impl::kNotYet;
            }
            m_.points.push_back(m_.skin[place[i]]);
            m_.points.push_back(f4(v.N, static_cast<float>(side)));
        }
    }
    ++m_.version;
}

void Cutter::close(Sheet& s) {
    s.open = s.asleep = false;
    s.cross.clear();
    s.hit.clear();
    s.v.clear();
    s.t.clear();
}

void Cutter::lift() {
    Before was = now();
    for (std::size_t i = 0; i < sheets.size(); ++i) {
        if (!sheets[i].open) continue;
        was.sheets.push_back(static_cast<int>(i));
        close(sheets[i]);
    }
    if (was.sheets.empty()) return;
    before_.push_back(std::move(was));
    if (before_.size() > kBefore) before_.erase(before_.begin());
    base_       = verts;
    baseTris_   = tris;
    basePoints_ = points_;
    prepared_   = false;
    prepare();
    margins();
}

Check Cutter::check() const {
    Check c;
    c.parts  = static_cast<int>(m_.parts.size());
    c.groups = static_cast<int>(groups.size());
    c.nodes  = static_cast<int>(m_.rest.size());
    c.tets   = static_cast<int>(m_.tets.size());
    c.tris   = static_cast<int>(tris.size());
    c.aslant = static_cast<int>(aslant_.size());
    for (const auto& s : sheets) c.odd += s.odd;
    c.partMass.assign(c.parts, 0);
    c.partVolume.assign(c.parts, 0);
    std::map<std::pair<int, int>, int> edge;
    for (const auto& t : tris) {
        int part[3];
        for (int k = 0; k < 3; ++k) {
            const int a = verts[t.v[k]].topo, b = verts[t.v[(k + 1) % 3]].topo;
            const int g = groupOf(sampleOf_[a]);
            part[k] = g < 0 ? -1 : groups[g].part;
            edge[std::minmax(a, b)] += a < b ? 1 : -1;
        }
        c.mixed += part[0] != part[1] || part[1] != part[2];
        c.innerTris += t.inner;
        c.partVolume[t.part] += dot(verts[t.v[0]].X, cross(verts[t.v[1]].X, verts[t.v[2]].X)) / 6;
    }
    for (const auto& [e, n] : edge) c.openEdges += n != 0;
    Sets shell(points_);
    for (const auto& t : tris)
        for (int k = 0; k < 3; ++k) shell.join(verts[t.v[k]].topo, verts[t.v[(k + 1) % 3]].topo);
    std::map<int, double> size, area;
    for (const auto& t : tris) {
        const V3 &A = verts[t.v[0]].X, &B = verts[t.v[1]].X, &C = verts[t.v[2]].X;
        size[shell.root(verts[t.v[0]].topo)] += dot(A, cross(B, C)) / 6;
        area[shell.root(verts[t.v[0]].topo)] += length(cross(B - A, C - A)) / 2;
    }
    std::map<int, int> on, small;
    for (const auto& t : tris) {
        const int r = shell.root(verts[t.v[0]].topo), g = groupOf(sampleOf_[verts[t.v[0]].topo]), part = g < 0 ? t.part : groups[g].part;
        c.untied += g < 0;
        if (size.at(r) > .5 * h * h * h && 2 * size.at(r) > .5 * q * area.at(r)) c.shells += on.try_emplace(r, part).second;
        else small.try_emplace(r, part);
    }
    c.specks = static_cast<int>(small.size());
    std::vector<int> has(c.parts, 0), bits(c.parts, 0);
    for (const auto& [r, part] : on) ++has[part];
    for (const auto& [r, part] : small) ++bits[part];
    for (int p = 0; p < c.parts; ++p) c.unlike += has[p] > 1 || (has[p] == 0 && bits[p] == 0);
    for (std::size_t i = 0; i < m_.info.size(); ++i) c.partMass[static_cast<std::size_t>(m_.rest[i].w)] += m_.info[i].x;
    for (const double v : c.partMass) c.mass += v;
    for (const double v : c.partVolume) c.volume += v;
    return c;
}
