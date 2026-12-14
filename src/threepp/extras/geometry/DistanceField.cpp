
#include "threepp/extras/geometry/DistanceField.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/BVH.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

using namespace threepp;

namespace {

    constexpr float infinity = std::numeric_limits<float>::infinity();

    struct PositionHash {
        std::size_t operator()(const std::array<std::uint32_t, 3>& k) const {
            std::uint64_t h = 1469598103934665603ull;
            for (const auto v : k) h = (h ^ v) * 1099511628211ull;
            return static_cast<std::size_t>(h ^ (h >> 29));
        }
    };

    std::array<std::uint32_t, 3> key(const Vector3& v) {
        const std::array<float, 3> f{v.x + 0.f, v.y + 0.f, v.z + 0.f};// -0 is 0
        std::array<std::uint32_t, 3> k{};
        std::memcpy(k.data(), f.data(), sizeof(k));
        return k;
    }

    std::uint64_t edgeKey(int a, int b) {
        return static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32 | static_cast<std::uint32_t>(b);
    }

    struct Soup {
        std::vector<Vector3> vertices;        // no two at the same place
        std::vector<std::array<int, 3>> faces;// none with a corner twice
    };

    Soup weld(const BufferGeometry& geometry, const Matrix4& transform) {
        Soup s;
        const auto position = geometry.getAttribute<float>("position");
        if (!position) return s;

        std::unordered_map<std::array<std::uint32_t, 3>, int, PositionHash> seen;
        const auto count = static_cast<std::size_t>(position->count());
        std::vector<int> to(count);
        for (std::size_t i = 0; i < count; ++i) {
            const Vector3 v(position->getX(i), position->getY(i), position->getZ(i));
            const auto [it, fresh] = seen.try_emplace(key(v), static_cast<int>(s.vertices.size()));
            if (fresh) s.vertices.push_back(v);
            to[i] = it->second;
        }
        for (auto& v : s.vertices) v.applyMatrix4(transform);

        const auto face = [&](std::size_t a, std::size_t b, std::size_t c) {
            if (a >= count || b >= count || c >= count) {
                throw std::out_of_range("SurfaceSet: a triangle refers to vertex " + std::to_string(std::max({a, b, c})) +
                                        " of " + std::to_string(count));
            }
            const std::array<int, 3> f{to[a], to[b], to[c]};
            if (f[0] != f[1] && f[1] != f[2] && f[2] != f[0]) s.faces.push_back(f);
        };
        if (const auto index = geometry.getIndex()) {
            for (std::size_t i = 0; i + 2 < static_cast<std::size_t>(index->count()); i += 3) {
                face(index->getX(i), index->getX(i + 1), index->getX(i + 2));
            }
        } else {
            for (std::size_t i = 0; i + 2 < count; i += 3) face(i, i + 1, i + 2);
        }
        return s;
    }

    using Walked = std::unordered_map<std::uint64_t, int>;

    // How much more often each edge is walked one way than the other. All zero is a
    // surface that is closed, and wound alike all over.
    Walked walk(const std::vector<std::array<int, 3>>& faces) {
        Walked walked;
        for (const auto& f : faces) {
            for (int k = 0; k < 3; ++k) {
                const int a = f[k], b = f[(k + 1) % 3];
                walked[a < b ? edgeKey(a, b) : edgeKey(b, a)] += a < b ? 1 : -1;
            }
        }
        return walked;
    }

    // Close the seams that rounding left open. A sphere's first meridian and its last
    // are at sin(0) and at sin(2 pi), which are not the same number. Only vertices on
    // an open edge are looked at, and only ones that are as good as in one place move
    // together.
    void closeSeams(Soup& s) {
        std::vector<int> open;
        for (const auto& [edge, n] : walk(s.faces)) {
            if (n == 0) continue;
            open.push_back(static_cast<int>(edge >> 32));
            open.push_back(static_cast<int>(edge & 0xffffffffu));
        }
        if (open.empty()) return;
        std::ranges::sort(open);
        open.erase(std::unique(open.begin(), open.end()), open.end());

        Box3 box;
        for (const auto& v : s.vertices) box.expandByPoint(v);
        const float near = 1e-5f * box.getSize().length();
        if (!(near > 0.f) || !std::isfinite(near)) return;

        const auto cell = [&](float v) { return static_cast<std::uint32_t>(static_cast<std::int64_t>(std::floor(v / near))); };
        std::unordered_map<std::array<std::uint32_t, 3>, std::vector<int>, PositionHash> grid;
        std::unordered_map<int, int> to;
        for (const int i : open) {
            const auto v = s.vertices[i] - box.min();
            const std::array<std::uint32_t, 3> c{cell(v.x), cell(v.y), cell(v.z)};
            int found = -1;
            for (std::uint32_t k = 0; k < 27 && found < 0; ++k) {
                const auto it = grid.find({c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1});
                if (it == grid.end()) continue;
                for (const int j : it->second) {
                    if (s.vertices[j].distanceTo(s.vertices[i]) <= near) {
                        found = j;
                        break;
                    }
                }
            }
            if (found < 0) {
                grid[c].push_back(i);
            } else {
                to[i] = found;
            }
        }
        if (to.empty()) return;
        for (auto& f : s.faces) {
            for (auto& v : f) {
                if (const auto it = to.find(v); it != to.end()) v = it->second;
            }
        }
        std::erase_if(s.faces, [](const auto& f) { return f[0] == f[1] || f[1] == f[2] || f[2] == f[0]; });
    }

    // Which connected part each vertex belongs to: union-find over the faces.
    std::vector<int> components(const Soup& s) {
        std::vector<int> parent(s.vertices.size());
        std::iota(parent.begin(), parent.end(), 0);
        const auto root = [&](int i) {
            while (parent[i] != i) i = parent[i] = parent[parent[i]];
            return i;
        };
        for (const auto& f : s.faces) {
            parent[root(f[1])] = root(f[0]);
            parent[root(f[2])] = root(f[0]);
        }
        for (std::size_t i = 0; i < parent.size(); ++i) parent[i] = root(static_cast<int>(i));
        return parent;
    }

    bool closed(const std::vector<std::array<int, 3>>& faces) {
        return std::ranges::all_of(walk(faces), [](const auto& e) { return e.second == 0; });
    }

}// namespace

// A solid, or everything that is not one: sheets, or points.
struct SurfaceSet::Part {

    BVH bvh{4};
    Box3 box;
    bool solid = false;
    float radius = 0.f;

    // For a solid: the outward normal of each face, of its three edges (ab, bc, ca)
    // and of its three corners. The edges take the mean of their two faces and the
    // corners that of theirs weighed by angle, which is what makes the side a point
    // is on come out right whatever it is nearest to (Baerentzen and Aanaes, 2005).
    std::vector<std::array<Vector3, 7>> normals;

    void build(const Soup& soup, const std::vector<std::array<int, 3>>& faces) {
        std::vector<float> positions;
        std::vector<unsigned int> index;
        std::unordered_map<int, unsigned int> local;
        for (const auto& f : faces) {
            for (const int v : f) {
                const auto [it, fresh] = local.try_emplace(v, static_cast<unsigned int>(positions.size() / 3));
                if (fresh) {
                    const auto& p = soup.vertices[v];
                    positions.insert(positions.end(), {p.x, p.y, p.z});
                }
                index.push_back(it->second);
            }
        }
        bvh.build(positions, index);
        box = bvh.boundingBox();
    }

    void orient(const Soup& soup, const std::vector<std::array<int, 3>>& faces) {
        solid = true;
        normals.resize(faces.size());
        std::unordered_map<int, Vector3> corners;
        std::unordered_map<std::uint64_t, Vector3> edges;

        const auto edgeOf = [](const std::array<int, 3>& f, int k) {
            const int u = f[k], v = f[(k + 1) % 3];
            return u < v ? edgeKey(u, v) : edgeKey(v, u);
        };

        double volume = 0.0;
        const auto middle = box.getCenter();
        const float reach = std::max({std::abs(box.min().x), std::abs(box.min().y), std::abs(box.min().z),
                                      std::abs(box.max().x), std::abs(box.max().y), std::abs(box.max().z)});
        std::vector<std::size_t> inLine;// faces with their corners in line, whose own normal is rounding
        for (std::size_t i = 0; i < faces.size(); ++i) {
            const auto& f = faces[i];
            const auto a = soup.vertices[f[0]] - middle, b = soup.vertices[f[1]] - middle, c = soup.vertices[f[2]] - middle;
            auto n = Vector3().crossVectors(b - a, c - a);
            const float longest = std::sqrt(std::max({a.distanceToSquared(b), b.distanceToSquared(c), c.distanceToSquared(a)}));
            if (!(n.length() > std::min(1e-6f * reach, 1e-2f * longest) * longest)) {
                inLine.push_back(i);
                continue;
            }
            volume += static_cast<double>(n.dot(a));
            n.normalize();
            normals[i][0] = n;
            for (int k = 0; k < 3; ++k) edges[edgeOf(f, k)] += n;
        }
        // Such a face turns the way the faces round it do; one that has only others
        // like it round it has to wait for them.
        for (std::size_t left = 0; left != inLine.size();) {
            left = inLine.size();
            std::erase_if(inLine, [&](std::size_t i) {
                Vector3 n;
                for (int k = 0; k < 3; ++k) n += edges[edgeOf(faces[i], k)];
                if (n.lengthSq() == 0.f) return false;
                n.normalize();
                normals[i][0] = n;
                for (int k = 0; k < 3; ++k) edges[edgeOf(faces[i], k)] += n;
                return true;
            });
        }
        for (std::size_t i = 0; i < faces.size(); ++i) {
            const auto& f = faces[i];
            for (int k = 0; k < 3; ++k) {
                const auto& p = soup.vertices[f[k]];
                const auto e1 = soup.vertices[f[(k + 1) % 3]] - p, e2 = soup.vertices[f[(k + 2) % 3]] - p;
                const float angle = std::atan2(Vector3().crossVectors(e1, e2).length(), e1.dot(e2));
                corners[f[k]] += normals[i][0] * angle;
            }
        }

        const float outward = volume < 0.0 ? -1.f : 1.f;
        for (std::size_t i = 0; i < faces.size(); ++i) {
            const auto& f = faces[i];
            for (int k = 0; k < 3; ++k) {
                normals[i][1 + k] = edges[edgeOf(f, k)];
                normals[i][4 + k] = corners[f[k]];
            }
            for (auto& n : normals[i]) n.multiplyScalar(outward);
        }
    }

    // Whether `point` is inside, given what it is nearest to.
    [[nodiscard]] bool inside(const Vector3& point, const BVH::PointHit& hit) const {
        const auto& n = normals[static_cast<std::size_t>(hit.triangleIndex)];
        const auto& w = hit.barycentric;
        const int corner = w.x == 1.f ? 0 : w.y == 1.f ? 1 : w.z == 1.f ? 2 : -1;
        const int edge = w.z == 0.f ? 0 : w.x == 0.f ? 1 : w.y == 0.f ? 2 : -1;
        const auto& normal = corner >= 0 ? n[4 + corner] : edge >= 0 ? n[1 + edge] : n[0];
        return (point - hit.point).dot(normal) < 0.f;
    }
};

SurfaceSet::SurfaceSet() = default;
SurfaceSet::~SurfaceSet() = default;
SurfaceSet::SurfaceSet(SurfaceSet&&) noexcept = default;
SurfaceSet& SurfaceSet::operator=(SurfaceSet&&) noexcept = default;

SurfaceSet& SurfaceSet::addGeometry(const BufferGeometry& geometry, const Matrix4& transform, bool solid) {

    auto soup = weld(geometry, transform);
    if (solid) closeSeams(soup);
    if (soup.faces.empty()) return *this;

    const auto keep = [&](const std::vector<std::array<int, 3>>& faces, bool filled) {
        auto part = std::make_unique<Part>();
        part->build(soup, faces);
        if (filled) part->orient(soup, faces);
        if (part->box.isEmpty()) return;// nothing but NaNs
        bounds_.union_(part->box);
        parts_.push_back(std::move(part));
    };

    if (!solid) {
        keep(soup.faces, false);
        return *this;
    }

    const auto component = components(soup);
    std::unordered_map<int, std::vector<std::array<int, 3>>> pieces;
    std::vector<int> order;// as they come in the geometry, so that the result does not hang on the hash
    for (const auto& f : soup.faces) {
        auto& piece = pieces[component[f[0]]];
        if (piece.empty()) order.push_back(component[f[0]]);
        piece.push_back(f);
    }
    std::vector<std::array<int, 3>> sheets;
    for (const int c : order) {
        const auto& piece = pieces[c];
        if (closed(piece)) {
            keep(piece, true);
        } else {
            sheets.insert(sheets.end(), piece.begin(), piece.end());
        }
    }
    if (!sheets.empty()) keep(sheets, false);
    return *this;
}

SurfaceSet& SurfaceSet::addObject(Object3D& root, bool solid) {
    root.updateWorldMatrix(true, true);
    root.traverseVisible([&](Object3D& o) {
        const auto mesh = o.as<Mesh>();
        if (!mesh || !mesh->geometry()) return;
        if (const auto instanced = o.as<InstancedMesh>()) {
            for (std::size_t i = 0; i < instanced->count(); ++i) {
                Matrix4 m;
                instanced->getMatrixAt(i, m);
                addGeometry(*mesh->geometry(), m.premultiply(*o.matrixWorld), solid);
            }
            return;
        }
        addGeometry(*mesh->geometry(), *o.matrixWorld, solid);
    });
    return *this;
}

SurfaceSet& SurfaceSet::addPoints(const std::vector<Vector3>& points, float radius) {
    if (points.empty()) return *this;
    // A point is a triangle with its corners in one place.
    std::vector<float> positions;
    std::vector<unsigned int> index;
    positions.reserve(points.size() * 3);
    index.reserve(points.size() * 3);
    for (const auto& p : points) {
        const auto i = static_cast<unsigned int>(positions.size() / 3);
        positions.insert(positions.end(), {p.x, p.y, p.z});
        index.insert(index.end(), {i, i, i});
    }
    auto part = std::make_unique<Part>();
    part->bvh.build(positions, index);
    part->radius = radius;
    part->box = part->bvh.boundingBox();
    if (part->box.isEmpty()) return *this;
    part->box.expandByScalar(radius);
    bounds_.union_(part->box);
    parts_.push_back(std::move(part));
    return *this;
}

bool SurfaceSet::empty() const {
    return parts_.empty();
}

const Box3& SurfaceSet::bounds() const {
    return bounds_;
}

float SurfaceSet::distance(const Vector3& point, float maxDistance) const {

    float best = maxDistance;
    for (const auto& part : parts_) {

        const bool within = part->box.containsPoint(point);
        if (!within && part->box.distanceToPoint(point) >= best) continue;

        if (!part->solid) {
            // Nothing to find when it is deeper than that inside something else.
            if (const auto hit = part->bvh.closestPoint(point, best + part->radius)) {
                best = std::min(best, hit->distance - part->radius);
            }
            continue;
        }

        // Inside, what is nearest is how deep, and that may be further than `best`.
        if (const auto hit = part->bvh.closestPoint(point, within ? infinity : best)) {
            best = std::min(best, part->inside(point, *hit) ? -hit->distance : hit->distance);
        }
    }
    return best;
}


DistanceField::DistanceField(const SurfaceSet& surfaces, float cellSize, float margin) {
    auto box = surfaces.bounds();
    sample(surfaces, cellSize, box.expandByScalar(std::max(margin, 0.f)));
}

DistanceField::DistanceField(const SurfaceSet& surfaces, float cellSize, const Box3& bounds) {
    sample(surfaces, cellSize, bounds);
}

DistanceField::DistanceField(ScalarField values): values_(std::move(values)) {
    const auto nodes = static_cast<std::size_t>(std::max(values_.nx, 0)) * std::max(values_.ny, 0) * std::max(values_.nz, 0);
    if (values_.data.size() != nodes || (nodes > 0 && !(values_.cellSize > 0.f))) {
        throw std::invalid_argument("DistanceField: the values do not fill the grid, or it has no cell size");
    }
}

void DistanceField::sample(const SurfaceSet& surfaces, float cellSize, const Box3& bounds) {

    if (surfaces.empty() || bounds.isEmpty()) throw std::invalid_argument("DistanceField: nothing to measure to");
    if (!(cellSize > 0.f)) throw std::invalid_argument("DistanceField: the cell size must be positive");

    const auto size = bounds.getSize();
    double nodes = 1.0;
    std::array<int, 3> n{};
    for (unsigned k = 0; k < 3; ++k) {
        const double along = std::ceil(static_cast<double>(size[k]) / cellSize) + 1.0;
        nodes *= along;
        if (!(nodes <= 268435456.0)) {
            throw std::length_error("DistanceField: cells of " + std::to_string(cellSize) + " over " +
                                    std::to_string(size.x) + " x " + std::to_string(size.y) + " x " +
                                    std::to_string(size.z) + " are too many");
        }
        n[k] = std::max(2, static_cast<int>(along));
    }

    values_.nx = n[0];
    values_.ny = n[1];
    values_.nz = n[2];
    values_.cellSize = cellSize;
    values_.origin = bounds.min();
    values_.data.resize(static_cast<std::size_t>(n[0]) * n[1] * n[2]);

    ThreadPool::shared().parallelFor(0, n[1] * n[2], [&](int row) {
        const int y = row % n[1], z = row / n[1];
        auto* out = values_.data.data() + static_cast<std::size_t>(row) * n[0];
        for (int x = 0; x < n[0]; ++x) {
            const Vector3 p(values_.origin.x + cellSize * static_cast<float>(x),
                            values_.origin.y + cellSize * static_cast<float>(y),
                            values_.origin.z + cellSize * static_cast<float>(z));
            out[x] = surfaces.distance(p);
        }
    });
}

Box3 DistanceField::bounds() const {
    if (empty()) return {};
    const auto& v = values_;
    return {v.origin, v.origin + Vector3(static_cast<float>(v.nx - 1), static_cast<float>(v.ny - 1),
                                         static_cast<float>(v.nz - 1)) *
                                         v.cellSize};
}

namespace {

    // Where a point falls in the grid: the node below it, how far it is past that
    // node, and how far it was outside.
    struct Spot {
        std::size_t node;
        std::array<float, 3> t;
        Vector3 out;
    };

    Spot spot(const ScalarField& v, const Vector3& p) {
        Spot s{};
        const std::array<int, 3> n{v.nx, v.ny, v.nz};
        std::array<std::size_t, 3> cell{};
        for (unsigned k = 0; k < 3; ++k) {
            const float g = (p[k] - v.origin[k]) / v.cellSize;
            const float in = std::clamp(g, 0.f, static_cast<float>(n[k] - 1));
            cell[k] = static_cast<std::size_t>(std::min(static_cast<int>(in), n[k] - 2));
            s.t[k] = in - static_cast<float>(cell[k]);
            s.out[k] = (g - in) * v.cellSize;
        }
        s.node = cell[0] + cell[1] * v.nx + cell[2] * v.nx * v.ny;
        return s;
    }

    std::array<float, 8> corners(const ScalarField& v, std::size_t node) {
        const std::size_t y = v.nx, z = y * v.ny;
        const float* d = v.data.data() + node;
        return {d[0], d[1], d[y], d[y + 1], d[z], d[z + 1], d[z + y], d[z + y + 1]};
    }

    float mix(float a, float b, float t) {
        return a + (b - a) * t;
    }

    bool finite(const Vector3& p) {
        return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    }

}// namespace

float DistanceField::distance(const Vector3& point) const {
    if (empty() || !finite(point)) return infinity;
    const auto s = spot(values_, point);
    const auto c = corners(values_, s.node);
    const auto& t = s.t;
    const float d = mix(mix(mix(c[0], c[1], t[0]), mix(c[2], c[3], t[0]), t[1]),
                        mix(mix(c[4], c[5], t[0]), mix(c[6], c[7], t[0]), t[1]), t[2]);
    const float out = s.out.length();
    return out > 0.f ? std::max(d - out, out) : d;
}

Vector3 DistanceField::gradient(const Vector3& point) const {
    if (empty() || !finite(point)) return {};
    const auto s = spot(values_, point);
    const auto c = corners(values_, s.node);
    const auto& t = s.t;
    const float h = values_.cellSize;
    if (const float out = s.out.length(); out > 0.f) {
        const float d = mix(mix(mix(c[0], c[1], t[0]), mix(c[2], c[3], t[0]), t[1]),
                            mix(mix(c[4], c[5], t[0]), mix(c[6], c[7], t[0]), t[1]), t[2]);
        if (out >= d - out) return s.out / out;
    }
    return {mix(mix(c[1] - c[0], c[3] - c[2], t[1]), mix(c[5] - c[4], c[7] - c[6], t[1]), t[2]) / h,
            mix(mix(c[2] - c[0], c[3] - c[1], t[0]), mix(c[6] - c[4], c[7] - c[5], t[0]), t[2]) / h,
            mix(mix(c[4] - c[0], c[5] - c[1], t[0]), mix(c[6] - c[2], c[7] - c[3], t[0]), t[1]) / h};
}
