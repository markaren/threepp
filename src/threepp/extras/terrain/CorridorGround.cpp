// The terrain's side of it: the land as it was, and the mesh brought to the new ground.

#include "CorridorsImpl.hpp"

#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <array>
#include <stdexcept>

using namespace threepp;
using namespace threepp::terrain;

// ── the land as it was ──────────────────────────────────────────────────────

Land::Land(const Mesh& terrain) {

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

float Land::lattice(float x, float z) const {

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
        if (roadDistance(v.x, v.z) < 2.f) detail[i] = kFiner;
    });
    return FloatBufferAttribute::create(detail, 1);
}

std::shared_ptr<BufferGeometry> Corridors::Impl::refine(const BufferGeometry& from, const Land& grid, const Matrix4& world) const {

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
            for (int j = 0; any && j <= kb && !fine[ib * cellsA + ia]; ++j) {
                for (int i = 0; i <= ka; ++i) {
                    const Vector2 v = placeOf(static_cast<float>(ia) + static_cast<float>(i) / static_cast<float>(ka),
                                              static_cast<float>(ib) + static_cast<float>(j) / static_cast<float>(kb));
                    if (std::abs(heightAt(v.x, v.y) - land.at(v.x, v.y)) > 0.005f) {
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
        const float y = heightAt(p.x, p.y);
        const Vector3 v = Vector3(p.x, y, p.y).applyMatrix4(back);
        for (int c = 0; c < 3; ++c) position[n * 3 + c] = v[c];

        // Shaded as before where the ground is as before, else by its own slope.
        if (n >= old) between(normals, 3, n - old, &normal[n * 3]);
        Vector3 m(normal[n * 3], normal[n * 3 + 1], normal[n * 3 + 2]);
        m.applyMatrix3(toWorld).normalize();
        constexpr float e = 0.6f;
        const Vector3 own(heightAt(p.x - e, p.y) - heightAt(p.x + e, p.y), 2.f * e, heightAt(p.x, p.y - e) - heightAt(p.x, p.y + e));
        m.lerp(Vector3(own).normalize(), smooth(0.f, 0.3f, std::abs(y - land.at(p.x, p.y)))).applyMatrix3(toLocal).normalize();
        for (int c = 0; c < 3; ++c) normal[n * 3 + c] = m[c];
    });
    out->setAttribute("position", FloatBufferAttribute::create(position, 3));
    out->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
    out->setAttribute("detail", detailOf(position, world));
    out->setIndex(std::move(index));
    out->name = from.name;
    return out;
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
        const Land grid = [&] {
            const auto asItWas = Mesh::create(from, terrain.material());
            asItWas->applyMatrix4(world);
            try {
                return Land(*asItWas);
            } catch (const std::invalid_argument&) {
                return Land();// not a grid, so its vertices are all there is
            }
        }();
        if (grid.na > 0 && grid.cell() > kFinest) {
            const auto made = laid().refine(*from, grid, world);
            made->computeBoundingBox();
            made->computeBoundingSphere();
            if (again != refined.end()) again->made = made;
            else refined.push_back({made, from});
            terrain.setGeometry(made);
            return;
        }
    }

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
    geometry->setAttribute("detail", laid().detailOf(position->array(), world));
    geometry->computeVertexNormals();
    if (auto* normal = geometry->getAttribute<float>("normal")) normal->needsUpdate();
    geometry->computeBoundingBox();
    geometry->computeBoundingSphere();
}
