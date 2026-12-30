// The terrain's side of it: the land as it was, and the mesh brought to the new ground.

#include "CorridorsImpl.hpp"

#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <array>
#include <stdexcept>

using namespace threepp;
using namespace threepp::terrain;

// ── the land as it was ──────────────────────────────────────────────────────

OldLand::OldLand(const Mesh& terrain) {

    const auto fail = [] {
        throw std::invalid_argument("Corridors: the terrain is not a grid of vertices along x and z. "
                                    "(One that shape() has given finer cells no longer is: add roads to the Corridors that shaped it.)");
    };
    const auto geometry = terrain.geometry();
    const auto* position = geometry ? geometry->getAttribute<float>("position") : nullptr;
    if (!position || position->count() < 9) fail();
    const int count = static_cast<int>(position->count());

    const_cast<Mesh&>(terrain).updateWorldMatrix(true, false);// it may have been moved since the last frame
    const Matrix4 world = *terrain.matrixWorld;
    std::vector<Vector3> v(count);
    ThreadPool::shared().parallelFor(0, count, [&](int i) {
        position->setFromBufferAttribute(v[i], i);
        v[i].applyMatrix4(world);
    });

    aIsX = std::abs(v[1].x - v[0].x) > std::abs(v[1].z - v[0].z);
    const auto a = [&](int i) { return aIsX ? v[i].x : v[i].z; };
    const auto b = [&](int i) { return aIsX ? v[i].z : v[i].x; };
    da = a(1) - a(0);
    const float slack = 1e-2f * std::abs(da);
    if (slack <= 0.f) fail();
    na = 1;
    while (na < count && std::abs(b(na) - b(0)) < slack) ++na;
    if (na < 2 || na >= count || count % na != 0) fail();
    nb = count / na;
    a0 = a(0);
    b0 = b(0);
    da = (a(na - 1) - a0) / static_cast<float>(na - 1);
    db = (b(count - 1) - b0) / static_cast<float>(nb - 1);

    y_.resize(count);
    for (int i = 0; i < count; ++i) {
        const auto ia = static_cast<float>(i % na), ib = static_cast<float>(i / na);
        if (std::abs(a(i) - (a0 + ia * da)) > slack || std::abs(b(i) - (b0 + ib * db)) > slack) fail();
        y_[i] = v[i].y;
    }

    // Which way the squares are split: PlaneGeometry's run from the second vertex to the row below the first.
    if (const auto* index = geometry->getIndex(); index && index->count() >= 6) {
        bool first = false, across = false;
        for (int k = 0; k < 3; ++k) {
            const auto i = static_cast<int>(index->getX(k));
            first |= i == 0;
            across |= i == na + 1;
        }
        otherDiagonal = first && across;
    }
}

float OldLand::lattice(float x, float z) const {

    if (!std::isfinite(x) || !std::isfinite(z)) return std::numeric_limits<float>::quiet_NaN();
    const float fa = std::clamp(((aIsX ? x : z) - a0) / da, 0.f, static_cast<float>(na - 1));
    const float fb = std::clamp(((aIsX ? z : x) - b0) / db, 0.f, static_cast<float>(nb - 1));
    const int ia = std::min(static_cast<int>(fa), na - 2), ib = std::min(static_cast<int>(fb), nb - 2);
    const float u = fa - static_cast<float>(ia), v = fb - static_cast<float>(ib);
    const float* p = &y_[static_cast<std::size_t>(ib) * na + ia];
    const float a = p[0], d = p[1], b = p[na], c = p[na + 1];
    if (otherDiagonal) {
        return u > v ? a + (d - a) * u + (c - d) * v : a + (c - b) * u + (b - a) * v;
    }
    return u + v < 1.f ? a + (d - a) * u + (b - a) * v : c + (b - c) * (1.f - u) + (d - c) * (1.f - v);
}

float Corridors::Impl::drawnAt(float x, float z) const {

    if (land.na == 0) return heightAt(x, z);
    const float da = land.da / static_cast<float>(partsOf(land.da)), db = land.db / static_cast<float>(partsOf(land.db));
    const float fa = ((land.aIsX ? x : z) - land.a0) / da, fb = ((land.aIsX ? z : x) - land.b0) / db;
    const float ia = std::floor(fa), ib = std::floor(fb), u = fa - ia, v = fb - ib;
    if ((dug && rimAway(x, z) < kFineAround) || trailDistance(x, z) < kTrailAround || streamDistance(x, z) < kStreamAround) return heightAt(x, z);// where open() makes the triangles smaller
    const auto h = [&](float i, float j) {
        const float a = land.a0 + (ia + i) * da, b = land.b0 + (ib + j) * db;
        return land.aIsX ? heightAt(a, b) : heightAt(b, a);
    };
    const float a = h(0, 0), c = h(1, 1), d = h(1, 0), b = h(0, 1);
    if (land.otherDiagonal) return u > v ? a + (d - a) * u + (c - d) * v : a + (c - b) * u + (b - a) * v;
    return u + v < 1.f ? a + (d - a) * u + (b - a) * v : c + (b - c) * (1.f - u) + (d - c) * (1.f - v);
}

// ── the mesh ────────────────────────────────────────────────────────────────

// Cells that a road or its slopes touch are divided until their vertices are kFinest apart. A cell beside
// such a one keeps its shape and is laid out as a fan, so the finer edge has no gaps. The vertices the mesh
// had come first and in their order. Where the ground has not moved the surface has not either, and is shaded as the coarse one is.
// For a renderer that draws simpler ground far away (VulkanRenderer::setVirtualizedGeometry): it is to be so many times
// nearer the truth along a road, whose edge lies on it, than a pixel.
std::shared_ptr<FloatBufferAttribute> Corridors::Impl::detailOf(const std::vector<float>& positions, const Matrix4& world) const {

    constexpr float kFiner = 12.f;
    std::vector<float> detail(positions.size() / 3, 1.f);
    ThreadPool::shared().parallelFor(0, static_cast<int>(detail.size()), [&](int i) {
        const Vector3 v = Vector3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]).applyMatrix4(world);
        if (roadDistance(v.x, v.z) < 2.f || stepAway(v.x, v.z) < 2.f || trailDistance(v.x, v.z) < kTrailAround || streamDistance(v.x, v.z) < kStreamAround) detail[i] = kFiner;
    });
    return FloatBufferAttribute::create(detail, 1);
}

std::shared_ptr<BufferGeometry> Corridors::Impl::refine(const BufferGeometry& from, const OldLand& grid, const Matrix4& world) const {

    const int na = grid.na, nb = grid.nb, cellsA = na - 1, cellsB = nb - 1;
    const int ka = partsOf(grid.da), kb = partsOf(grid.db);
    const auto placeOf = [&](float ia, float ib) {// in cells
        const float a = grid.a0 + ia * grid.da, b = grid.b0 + ib * grid.db;
        return grid.aIsX ? Vector2(a, b) : Vector2(b, a);
    };

    // Which cells have work in them.
    std::vector<char> fine(static_cast<std::size_t>(cellsA) * cellsB, 0);
    ThreadPool::shared().parallelFor(0, cellsB, [&](int ib) {
        for (int ia = 0; ia < cellsA; ++ia) {
            const Vector2 p = placeOf(static_cast<float>(ia), static_cast<float>(ib)), q = placeOf(static_cast<float>(ia + 1), static_cast<float>(ib + 1));
            bool any = false;
            for (int z = squareOf(std::min(p.y, q.y)); !any && z <= squareOf(std::max(p.y, q.y)); ++z) {
                for (int x = squareOf(std::min(p.x, q.x)); !any && x <= squareOf(std::max(p.x, q.x)); ++x) {
                    any = refs((static_cast<float>(x) + 0.5f) * kSquare, (static_cast<float>(z) + 0.5f) * kSquare) != nullptr;
                }
            }
            any |= !trails.empty() || !streams.empty();
            for (int j = 0; any && j <= kb && !fine[ib * cellsA + ia]; ++j) {
                for (int i = 0; i <= ka; ++i) {
                    const Vector2 v = placeOf(static_cast<float>(ia) + static_cast<float>(i) / static_cast<float>(ka),
                                              static_cast<float>(ib) + static_cast<float>(j) / static_cast<float>(kb));
                    if (trailDistance(v.x, v.y) < kTrailAround || streamDistance(v.x, v.y) < kStreamAround || std::abs(heightAt(v.x, v.y) - land.at(v.x, v.y)) > 0.005f) {
                        fine[ib * cellsA + ia] = 1;
                        break;
                    }
                }
            }
        }
    });
    const auto isFine = [&](int ia, int ib) { return ia >= 0 && ib >= 0 && ia < cellsA && ib < cellsB && fine[ib * cellsA + ia]; };

    // The new vertices, by where they are in cells. Those of the old mesh keep their numbers.
    std::vector<Vector2> at;
    std::vector<char> moved(static_cast<std::size_t>(na) * nb, 0);
    std::unordered_map<std::int64_t, unsigned int> known;
    const auto vertex = [&](int i, int j) {// in parts of a cell
        if (i % ka == 0 && j % kb == 0) return static_cast<unsigned int>((j / kb) * na + i / ka);
        const auto [found, added] = known.try_emplace((static_cast<std::int64_t>(j) << 32) | i, static_cast<unsigned int>(moved.size() + at.size()));
        if (added) at.emplace_back(static_cast<float>(i) / static_cast<float>(ka), static_cast<float>(j) / static_cast<float>(kb));
        return found->second;
    };

    const auto& was = from.getIndex()->array();
    std::vector<unsigned int> index;
    index.reserve(was.size());
    const auto cellOf = [&](std::size_t t) {
        const unsigned int u = was[t], v = was[t + 1], w = was[t + 2], n = na;
        return std::pair{static_cast<int>(std::min({u % n, v % n, w % n})), static_cast<int>(std::min({u / n, v / n, w / n}))};
    };
    // Which way round its triangles go.
    const auto area = [&](unsigned int u, unsigned int v, unsigned int w) {
        const int n = na, iu = static_cast<int>(u), iv = static_cast<int>(v), iw = static_cast<int>(w);
        return (iv % n - iu % n) * (iw / n - iu / n) - (iw % n - iu % n) * (iv / n - iu / n);
    };
    const bool turned = area(was[0], was[1], was[2]) < 0;
    const auto triangle = [&](unsigned int u, unsigned int v, unsigned int w) {// given from a towards b
        index.insert(index.end(), {u, turned ? w : v, turned ? v : w});
    };

    for (std::size_t t = 0; t + 2 < was.size(); t += 3) {
        const auto [ia, ib] = cellOf(t);
        if (isFine(ia, ib) || isFine(ia - 1, ib) || isFine(ia + 1, ib) || isFine(ia, ib - 1) || isFine(ia, ib + 1)) continue;
        index.insert(index.end(), {static_cast<unsigned int>(was[t]), static_cast<unsigned int>(was[t + 1]), static_cast<unsigned int>(was[t + 2])});
    }
    std::vector<unsigned int> ring;
    for (int ib = 0; ib < cellsB; ++ib) {
        for (int ia = 0; ia < cellsA; ++ia) {
            const int i0 = ia * ka, j0 = ib * kb, i1 = i0 + ka, j1 = j0 + kb;
            if (isFine(ia, ib)) {
                for (const unsigned int v : {vertex(i0, j0), vertex(i1, j0), vertex(i0, j1), vertex(i1, j1)}) moved[v] = 1;
                for (int j = j0; j < j1; ++j) {
                    for (int i = i0; i < i1; ++i) {
                        const unsigned int a = vertex(i, j), d = vertex(i + 1, j), b = vertex(i, j + 1), c = vertex(i + 1, j + 1);
                        if (grid.otherDiagonal) {
                            triangle(a, d, c);
                            triangle(a, c, b);
                        } else {
                            triangle(a, d, b);
                            triangle(d, c, b);
                        }
                    }
                }
                continue;
            }
            const bool low = isFine(ia, ib - 1), high = isFine(ia, ib + 1), before = isFine(ia - 1, ib), after = isFine(ia + 1, ib);
            if (!low && !high && !before && !after) continue;
            ring.clear();
            for (int i = 0; i < ka; i += low ? 1 : ka) ring.push_back(vertex(i0 + i, j0));
            for (int j = 0; j < kb; j += after ? 1 : kb) ring.push_back(vertex(i1, j0 + j));
            for (int i = 0; i < ka; i += high ? 1 : ka) ring.push_back(vertex(i1 - i, j1));
            for (int j = 0; j < kb; j += before ? 1 : kb) ring.push_back(vertex(i0, j1 - j));
            const auto middle = static_cast<unsigned int>(moved.size() + at.size());
            at.emplace_back(static_cast<float>(ia) + 0.5f, static_cast<float>(ib) + 0.5f);
            for (std::size_t k = 0; k < ring.size(); ++k) triangle(middle, ring[k], ring[(k + 1) % ring.size()]);
        }
    }

    // What the vertices carry, between those of the old mesh.
    const std::size_t old = moved.size(), count = old + at.size();
    auto out = BufferGeometry::create();
    const auto lit = from.clone();
    lit->computeVertexNormals();
    const auto* shading = lit->getAttribute<float>("normal");
    const auto between = [&](const std::vector<float>& values, int size, std::size_t i, float* to) {
        const Vector2& p = at[i];
        const int ia = std::min(static_cast<int>(p.x), na - 2), ib = std::min(static_cast<int>(p.y), nb - 2);
        const float u = p.x - static_cast<float>(ia), v = p.y - static_cast<float>(ib);
        const std::size_t k = static_cast<std::size_t>(ib) * na + ia;
        for (int c = 0; c < size; ++c) {
            to[c] = mix(mix(values[k * size + c], values[(k + 1) * size + c], u), mix(values[(k + na) * size + c], values[(k + na + 1) * size + c], u), v);
        }
    };
    for (const auto& [name, attribute] : from.getAttributes()) {
        const auto* values = dynamic_cast<const FloatBufferAttribute*>(attribute.get());
        if (!values || name == "position" || name == "normal") continue;
        const int size = values->itemSize();
        std::vector<float> all = values->array();
        all.resize(count * size);
        for (std::size_t i = 0; i < at.size(); ++i) between(values->array(), size, i, &all[(old + i) * size]);
        out->setAttribute(name, FloatBufferAttribute::create(all, size, values->normalized()));
    }

    std::vector<float> position = from.getAttribute<float>("position")->array(), normal = shading->array();
    position.resize(count * 3);
    normal.resize(count * 3);
    Matrix4 back = world;
    back.invert();
    Matrix3 toWorld, toLocal;
    toWorld.getNormalMatrix(world);
    toLocal.getNormalMatrix(back);
    const std::vector<float>& normals = shading->array();
    ThreadPool::shared().parallelFor(0, static_cast<int>(count), [&](int i) {
        const auto n = static_cast<std::size_t>(i);
        if (n < old && !moved[n]) return;
        const Vector2 p = n < old ? placeOf(static_cast<float>(i % na), static_cast<float>(i / na)) : placeOf(at[n - old].x, at[n - old].y);
        const PortalSide side = sideOf(p.x, p.y);
        const float y = heightAt(p.x, p.y);
        const Vector3 v = Vector3(p.x, y, p.y).applyMatrix4(back);
        for (int c = 0; c < 3; ++c) position[n * 3 + c] = v[c];

        // Shaded as before where the ground is as before, else by its own slope.
        if (n >= old) between(normals, 3, n - old, &normal[n * 3]);
        Vector3 m(normal[n * 3], normal[n * 3 + 1], normal[n * 3 + 2]);
        m.applyMatrix3(toWorld).normalize();
        m = facingFrom(m, p.x, p.y, side, y - land.at(p.x, p.y)).applyMatrix3(toLocal).normalize();
        for (int c = 0; c < 3; ++c) normal[n * 3 + c] = m[c];
    });
    out->setAttribute("position", FloatBufferAttribute::create(position, 3));
    out->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
    out->setIndex(std::move(index));
    out->name = from.name;
    open(*out, world);
    out->setAttribute("detail", detailOf(out->getAttribute<float>("position")->array(), world));
    return out;
}

Vector3 Corridors::Impl::facingFrom(const Vector3& before, float x, float z, const PortalSide& side, float moved) const {

    const float by = std::min(trailDistance(x, z), streamDistance(x, z));
    const bool isNear = by < kTrailMost;
    Vector3 out(before);
    out.lerp(facingAt(x, z, side, isNear ? 0.2f : 0.6f), std::max(smooth(0.f, 0.3f, std::abs(moved)), 1.f - smooth(0.5f, kTrailMost, by)));
    return out;
}

Vector3 Corridors::Impl::facingAt(float x, float z, const PortalSide& side, float e) const {

    // How much it falls for each metre along an axis. The hill ends at a step: past it there is none to go by.
    const bool isHill = side.road >= 0 && side.zone == Zone::Open;
    const auto fall = [&](float dx, float dz) {
        std::array<float, 2> on{0.f, 0.f};
        for (const int k : {0, 1}) {
            const float sign = k == 0 ? -1.f : 1.f, px = x + sign * dx, pz = z + sign * dz;
            if (!isHill || sideOf(px, pz).zone == Zone::Open) on[k] = sign;
        }
        if (on[0] == on[1]) on = {-1.f, 1.f};
        return (heightAt(x + on[0] * dx, z + on[0] * dz, side) - heightAt(x + on[1] * dx, z + on[1] * dz, side)) / ((on[1] - on[0]) * e);
    };
    return Vector3(fall(e, 0.f), 1.f, fall(0.f, e)).normalize();
}

// The terrain's triangles are made smaller along the trails, so that these are there at all, and by a tunnel's openings, so
// that they follow the concrete round. Between the two zones the ground makes a step there, along a line that has nothing
// to do with them: those that it goes through are cut, and each part ends at its own height. One drives through between them.
void Corridors::Impl::open(BufferGeometry& terrain, const Matrix4& world) const {

    if (!dug && trails.empty() && streams.empty()) return;
    std::vector<unsigned int> index = terrain.getIndex()->array();
    struct Values {
        std::string name;
        int size;
        bool normalized;
        std::vector<float> all;
    };
    std::vector<Values> values;
    int position = -1, normal = -1;
    for (const auto& [name, attribute] : terrain.getAttributes()) {
        const auto* v = dynamic_cast<const FloatBufferAttribute*>(attribute.get());
        if (!v) continue;
        if (name == "position") position = static_cast<int>(values.size());
        if (name == "normal") normal = static_cast<int>(values.size());
        values.push_back({name, v->itemSize(), v->normalized(), v->array()});
    }
    Matrix4 back = world;
    back.invert();
    Matrix3 toLocal, toWorld;
    toLocal.getNormalMatrix(back);
    toWorld.getNormalMatrix(world);
    const auto add = [&](unsigned int a, unsigned int b, float t, const Vector3& at, const Vector3& facing) {
        const auto made = static_cast<unsigned int>(values[position].all.size() / 3);
        const Vector3 p = Vector3(at).applyMatrix4(back), n = Vector3(facing).applyMatrix3(toLocal).normalize();
        for (int v = 0; v < static_cast<int>(values.size()); ++v) {
            auto& to = values[v];
            const auto size = static_cast<std::size_t>(to.size);
            for (std::size_t c = 0; c < size; ++c) {
                to.all.push_back(v == position ? p[c] : v == normal ? n[c] : mix(to.all[a * size + c], to.all[b * size + c], t));
            }
        }
        return made;
    };

    // Where the vertices are, and how far from the concrete, the trails, the streams and the walls by these. Asked for again
    // it adds the new ones.
    std::vector<Vector3> at;
    std::vector<float> away, trail, stream, wall;
    const auto locate = [&] {
        const auto known = static_cast<int>(at.size()), all = static_cast<int>(values[position].all.size() / 3);
        at.resize(all);
        away.resize(all);
        trail.resize(all);
        stream.resize(all);
        wall.resize(all);
        ThreadPool::shared().parallelFor(known, all, [&](int i) {
            const float* p = &values[position].all[3 * static_cast<std::size_t>(i)];
            at[i].set(p[0], p[1], p[2]).applyMatrix4(world);
            away[i] = rimAway(at[i].x, at[i].z);
            trail[i] = trailDistance(at[i].x, at[i].z);
            stream[i] = streamDistance(at[i].x, at[i].z);
            wall[i] = wallAway(at[i].x, at[i].z);
        });
    };

    // The edges that something is to be done with, and the triangles that have them.
    struct Work {
        struct Triangle {
            std::size_t first;        // in the index
            std::array<int, 3> edge{};// from each corner to the next, or none (-1)
        };
        std::vector<std::array<unsigned int, 2>> edges;// the lower number first
        std::vector<Triangle> triangles;
    };
    const auto workOn = [&](const auto& isMeant) {
        Work work;
        std::vector<char> meant(index.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(index.size() / 3), [&](int t) {
            for (int c = 0; c < 3; ++c) {
                const auto [a, b] = std::minmax(index[3 * t + c], index[3 * t + (c + 1) % 3]);
                meant[3 * t + c] = isMeant(a, b);
            }
        });
        std::unordered_map<std::uint64_t, int> places;
        for (std::size_t i = 0; i < index.size(); i += 3) {
            Work::Triangle triangle{i, {-1, -1, -1}};
            for (int c = 0; c < 3; ++c) {
                if (!meant[i + c]) continue;
                const auto [a, b] = std::minmax(index[i + c], index[i + (c + 1) % 3]);
                const auto [found, isNew] = places.try_emplace((static_cast<std::uint64_t>(a) << 32) | b, static_cast<int>(work.edges.size()));
                if (isNew) work.edges.push_back({a, b});
                triangle.edge[c] = found->second;
            }
            if (triangle.edge != std::array<int, 3>{-1, -1, -1}) work.triangles.push_back(triangle);
        }
        return work;
    };
    // How the ground was shaded, so far along an edge.
    const auto facingOn = [&](const std::array<unsigned int, 2>& edge, float t) {
        const auto& n = values[normal].all;
        const auto of = [&](unsigned int i) { return Vector3(n[3 * i], n[3 * i + 1], n[3 * i + 2]); };
        return (of(edge[0]) * (1.f - t) + of(edge[1]) * t).applyMatrix3(toWorld).normalize();
    };
    // What a triangle is divided into takes its place.
    bool any = false;
    std::vector<unsigned int> made;
    const auto replace = [&](std::size_t first) {
        std::copy_n(made.begin(), 3, index.begin() + static_cast<std::ptrdiff_t>(first));
        index.insert(index.end(), made.begin() + 3, made.end());
        any = true;
    };

    // Near these every edge is halved until it is short, whichever triangle it belongs to.
    for (int round = 0; round < 7; ++round) {
        locate();
        const Work work = workOn([&](unsigned int a, unsigned int b) {
            constexpr float kLong = 1.5f * kFineCell, kLongOnTrail = 1.5f * kTrailCell, kOff = 0.006f;
            const float dx = at[a].x - at[b].x, dz = at[a].z - at[b].z, l = std::sqrt(dx * dx + dz * dz);
            if (l > kLong && (std::min(away[a], away[b]) < kFineAround + 0.5f * l || std::min(wall[a], wall[b]) < 1.f + 0.5f * l)) return true;
            const auto bends = [&] { return std::abs(heightAt(0.5f * (at[a].x + at[b].x), 0.5f * (at[a].z + at[b].z)) - 0.5f * (at[a].y + at[b].y)); };
            if (std::min(stream[a], stream[b]) < kStreamAround + 0.5f * l && (l > 2.f * kLong || (l > 0.8f * kLong && bends() > 0.015f))) return true;
            if (std::min(trail[a], trail[b]) > kTrailAround + 0.5f * l) return false;
            // On a trail also shorter ones, where the ground bends under them.
            return l > kLongOnTrail || (l > 0.5f * kLongOnTrail && bends() > kOff);
        });
        if (work.edges.empty()) break;
        struct Middle {
            Vector3 at, facing;
            unsigned int vertex = 0;
        };
        std::vector<Middle> middles(work.edges.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(middles.size()), [&](int i) {
            const auto [a, b] = work.edges[i];
            Middle& m = middles[i];
            m.at = (at[a] + at[b]) * 0.5f;
            const float before = land.at(m.at.x, m.at.z);
            m.at.y = heightAt(m.at.x, m.at.z);
            if (normal < 0) return;
            m.facing = facingFrom(facingOn(work.edges[i], 0.5f), m.at.x, m.at.z, sideOf(m.at.x, m.at.z), m.at.y - before);
        });
        for (std::size_t i = 0; i < middles.size(); ++i) middles[i].vertex = add(work.edges[i][0], work.edges[i][1], 0.5f, middles[i].at, middles[i].facing);
        for (const auto& triangle : work.triangles) {
            const auto first = triangle.first;
            const auto& edge = triangle.edge;
            const std::array<unsigned int, 3> v{index[first], index[first + 1], index[first + 2]};
            const auto middle = [&](int c) { return middles[edge[c]].vertex; };
            const auto halved = 3 - std::count(edge.begin(), edge.end(), -1);
            if (halved == 3) {
                const unsigned int a = middle(0), b = middle(1), c = middle(2);
                made = {v[0], a, c, a, v[1], b, c, b, v[2], a, b, c};
            } else {// a fan from a corner or a middle
                int c = 0;
                while (edge[c] < 0 || (halved == 2 && edge[(c + 1) % 3] < 0)) ++c;
                const unsigned int p = v[c], q = v[(c + 1) % 3], r = v[(c + 2) % 3], m = middle(c);
                if (halved == 1) made = {p, m, r, m, q, r};
                else made = {m, q, middle((c + 1) % 3), p, m, middle((c + 1) % 3), p, middle((c + 1) % 3), r};
            }
            replace(first);
        }
    }

    // `zoneOf` a place: 0 or 1, or kNone where there is no step near. `sideOf` one of these: what heightAt() is to be asked by.
    constexpr int kNone = -1;
    const auto cutAlong = [&](const std::vector<float>& near, float around, const auto& zoneOf, const auto& sideIn) {
        locate();
        std::vector<signed char> zones(at.size(), kNone);
        ThreadPool::shared().parallelFor(0, static_cast<int>(zones.size()), [&](int i) {
            if (near[i] < around) zones[i] = static_cast<signed char>(zoneOf(at[i].x, at[i].z));
        });

        // Where the line goes through an edge, and the ground there on either side of it.
        const Work work = workOn([&](unsigned int a, unsigned int b) { return zones[a] != zones[b] && std::min(zones[a], zones[b]) != kNone; });
        struct Cut {
            float t = 0;
            Vector3 at;
            std::array<float, 2> high{};
            std::array<Vector3, 2> facing;
            std::array<unsigned int, 2> vertex{};// once it is there, plus one
            bool isStep = true;
        };
        std::vector<Cut> cuts(work.edges.size());
        ThreadPool::shared().parallelFor(0, static_cast<int>(cuts.size()), [&](int i) {
            const auto [a, b] = work.edges[i];
            Cut& cut = cuts[i];
            float lo = 0, hi = 1;
            for (int k = 0; k < 14; ++k) {
                const float m = 0.5f * (lo + hi);
                (zoneOf(mix(at[a].x, at[b].x, m), mix(at[a].z, at[b].z, m)) == zones[a] ? lo : hi) = m;
            }
            cut.t = 0.5f * (lo + hi);
            cut.at = at[a] + (at[b] - at[a]) * cut.t;
            for (const int k : {0, 1}) {
                const PortalSide side = sideIn(zones[work.edges[i][k]]);
                cut.high[k] = heightAt(cut.at.x, cut.at.z, side);
                cut.facing[k] = facingAt(cut.at.x, cut.at.z, side);
            }
            cut.isStep = std::abs(cut.high[0] - cut.high[1]) > 2e-3f;
            if (cut.isStep) return;// else both sides stay together
            cut.high[0] = cut.at.y;
            if (normal >= 0) cut.facing[0] = facingOn(work.edges[i], cut.t);
        }, 1);
        for (const auto& [first, edge] : work.triangles) {
            const std::array<unsigned int, 3> v{index[first], index[first + 1], index[first + 2]};
            const std::array<int, 3> z{zones[v[0]], zones[v[1]], zones[v[2]]};
            if (std::min({z[0], z[1], z[2]}) == kNone) continue;
            made.clear();
            for (const int zone : {z[0], z[1] != z[0] ? z[1] : z[2]}) {
                std::vector<unsigned int> round;
                for (int c = 0; c < 3; ++c) {
                    if (z[c] == zone) round.push_back(v[c]);
                    if (edge[c] < 0) continue;
                    const auto [a, b] = work.edges[edge[c]];
                    Cut& cut = cuts[edge[c]];
                    const int k = !cut.isStep || zone == zones[a] ? 0 : 1;
                    if (cut.vertex[k] == 0) cut.vertex[k] = 1 + add(a, b, cut.t, Vector3(cut.at.x, cut.high[k], cut.at.z), cut.facing[k]);
                    round.push_back(cut.vertex[k] - 1);
                }
                for (std::size_t c = 1; c + 1 < round.size(); ++c) made.insert(made.end(), {round[0], round[c], round[c + 1]});
            }
            replace(first);
        }
    };
    for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
        if (roads[r].bores.empty()) continue;
        cutAlong(away, kFineAround, [&](float x, float z) {
            const auto* around = refs(x, z);
            if (!around) return kNone;
            std::array<ByTunnel, 4> by;
            const int n = byTunnels(x, z, *around, {}, by);
            for (int k = 0; k < n; ++k) {
                if (by[k].road == r) return static_cast<int>(by[k].zone);
            }
            return kNone;
        }, [&](int zone) { return PortalSide{r, static_cast<Zone>(zone)}; });
    }
    for (int w = 0; w < 2 * static_cast<int>(culverts.size()); ++w) {
        cutAlong(wall, 1.5f, [&](float x, float z) {
            const PortalSide side = wallSide(x, z);
            return side.wall != w ? kNone : side.isBefore ? 1 : 0;
        }, [&](int zone) { return PortalSide{-1, Zone::Open, w, zone == 1}; });
    }
    if (!any) return;
    for (auto& v : values) terrain.setAttribute(v.name, FloatBufferAttribute::create(v.all, v.size, v.normalized));
    terrain.setIndex(std::move(index));
}

void Corridors::shape(Mesh& terrain) const {

    auto geometry = terrain.geometry();
    if (!geometry || !geometry->getAttribute<float>("position")) throw std::invalid_argument("Corridors: the terrain has no vertices");
    auto& refined = laid().refined;
    std::erase_if(refined, [](const Impl::Refined& r) { return r.made.expired(); });

    terrain.updateWorldMatrix(true, false);
    const Matrix4 world = *terrain.matrixWorld;

    // One that was given finer cells before is made again from what it was.
    const auto again = std::find_if(refined.begin(), refined.end(), [&](const Impl::Refined& r) { return r.made.lock() == geometry; });
    const auto from = again != refined.end() ? again->from : geometry;
    if (from->getIndex() && from->groups.empty()) {
        const OldLand grid = [&] {
            const auto asItWas = Mesh::create(from, terrain.material());
            asItWas->applyMatrix4(world);
            try {
                return OldLand(*asItWas);
            } catch (const std::invalid_argument&) {
                return OldLand();// not a grid, so its vertices are all there is
            }
        }();
        if (grid.na > 0 && (grid.cell() > kFinest || laid().dug || !laid().trails.empty() || !laid().streams.empty())) {
            const auto made = laid().refine(*from, grid, world);
            made->computeBoundingBox();
            made->computeBoundingSphere();
            if (again != refined.end()) again->made = made;
            else refined.push_back({made, from});
            terrain.setGeometry(made);
            return;
        }
    }

    if (laid().dug) throw std::invalid_argument("Corridors: only a terrain that is one grid of vertices with an index can be opened for a tunnel");

    Matrix4 back = world;
    back.invert();
    auto* position = geometry->getAttribute<float>("position");
    ThreadPool::shared().parallelFor(0, static_cast<int>(position->count()), [&](int i) {
        Vector3 v;
        position->setFromBufferAttribute(v, i);
        v.applyMatrix4(world);
        v.y = laid().heightAt(v.x, v.z);
        v.applyMatrix4(back);
        position->setXYZ(i, v.x, v.y, v.z);
    });
    position->needsUpdate();
    geometry->computeVertexNormals();
    if (!(laid().trails.empty() && laid().streams.empty()) && geometry->getIndex()) {
        const auto opened = geometry->clone();
        laid().open(*opened, world);
        geometry = opened;
        terrain.setGeometry(opened);
        position = geometry->getAttribute<float>("position");
    }
    geometry->setAttribute("detail", laid().detailOf(position->array(), world));
    if (auto* normal = geometry->getAttribute<float>("normal")) normal->needsUpdate();
    geometry->computeBoundingBox();
    geometry->computeBoundingSphere();
}
