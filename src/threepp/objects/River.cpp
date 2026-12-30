#include "threepp/objects/River.hpp"

#include "RiverCpu.hpp"
#include "RiverModel.hpp"

#include "threepp/extras/DataUtils.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/renderers/common/OceanFoamTile.hpp"
#include "threepp/textures/Texture.hpp"

#include <array>
#include <queue>
#include <random>
#include <stdexcept>

using namespace threepp;
using threepp::river::kTile;

namespace {

    constexpr float kCfl        = 0.45f;// of a cell a substep, at the fastest wave
    constexpr float kMaxStep    = 0.1f; // s
    constexpr float kMaxSubstep = 1.f / 60;
    constexpr float kTuck       = 0.06f;// m under the ground, for a vertex that is dry
    constexpr float kLedge      = 0.18f;// m: a step in the bed that water falls from

    // The ripples' slopes (rg), their height (b) and the foam (a) that a stream carries, one tile. The foam's value at a
    // texel is the share of the tile that is less foamy, so foam that covers a share s is where it exceeds 1 - s.
    std::shared_ptr<Texture> streamTexture() {

        static std::weak_ptr<Texture> kept;
        if (auto texture = kept.lock()) return texture;

        constexpr int size = oceanfoam::kTileSize;
        // Waves from all round, whole numbers of them across the tile; a crest narrower than a trough
        struct Wave {
            float kx, kz, amplitude, phase;
        };
        std::vector<Wave>                     waves;
        std::mt19937                          rng(71);
        std::uniform_real_distribution<float> unit(0.f, 1.f);
        while (waves.size() < 72) {
            const float n     = 3.f * std::pow(9.f, unit(rng));
            const float angle = 2.f * math::PI * unit(rng);
            const float kx = std::round(n * std::cos(angle)), kz = std::round(n * std::sin(angle));
            const float k = std::hypot(kx, kz);
            if (k < 2.5f) continue;
            waves.push_back({kx, kz, std::pow(k, -1.25f), 2.f * math::PI * unit(rng)});
        }
        std::vector<std::array<float, 3>> texels(size * size);// slope x, slope z, height; of a tile one long
        ThreadPool::shared().parallelFor(0, size, [&](int j) {
            for (int i = 0; i < size; ++i) {
                const float x = 2.f * math::PI * static_cast<float>(i) / size, z = 2.f * math::PI * static_cast<float>(j) / size;
                auto&       t = texels[j * size + i];
                t             = {0.f, 0.f, 0.f};
                for (const auto& w : waves) {
                    const float p = w.kx * x + w.kz * z + w.phase, s = std::sin(p), c = std::cos(p);
                    const float d = w.amplitude * std::exp(s - 1.f) * c;
                    t[0] += d * w.kx;
                    t[1] += d * w.kz;
                    t[2] += w.amplitude * std::exp(s - 1.f);
                }
            }
        });
        double slope = 0.0, mean = 0.0, square = 0.0;
        for (const auto& t : texels) {
            slope += t[0] * t[0] + t[1] * t[1];
            mean += t[2];
            square += t[2] * t[2];
        }
        const double count = static_cast<double>(texels.size());
        const auto   bySlope  = static_cast<float>(0.32 / std::sqrt(slope / count));// rms
        const auto   middle   = static_cast<float>(mean / count);
        const auto   byHeight = static_cast<float>(0.18 / std::sqrt(square / count - mean / count * mean / count));

        std::vector<unsigned char> data(4 * texels.size());
        const auto*                foam = oceanfoam::tile();
        for (std::size_t c = 0; c < texels.size(); ++c) {
            const float sx = -texels[c][0] * bySlope, sz = -texels[c][1] * bySlope, inv = 1.f / std::sqrt(1.f + sx * sx + sz * sz);
            const auto  byte = [](float v) { return static_cast<unsigned char>(std::clamp(v, 0.f, 1.f) * 255.f + 0.5f); };
            data[4 * c]      = byte(0.5f + 0.5f * sx * inv);
            data[4 * c + 1]  = byte(0.5f + 0.5f * sz * inv);
            data[4 * c + 2]  = byte(0.5f + (texels[c][2] - middle) * byHeight);
            data[4 * c + 3]  = foam[c];
        }
        auto texture             = Texture::create(Image(std::move(data), size, size));
        texture->wrapS           = TextureWrapping::Repeat;
        texture->wrapT           = TextureWrapping::Repeat;
        texture->magFilter       = Filter::Linear;
        texture->minFilter       = Filter::LinearMipmapLinear;
        texture->generateMipmaps = true;
        texture->anisotropy      = 8;
        texture->needsUpdate();
        kept = texture;
        return texture;
    }

    // The highest point of every triangle under `object` over each cell's middle, and of every corner over its cell
    void raise(const Object3D& object, const River::Impl& grid, std::vector<float>& top) {

        const auto at = [&](float x, float z, float& i, float& j) {
            i = (x - grid.x0) / grid.dx - 0.5f;
            j = (z - grid.z0) / grid.dx - 0.5f;
        };
        const auto lift = [&](int i, int j, float y) {
            if (i < 0 || j < 0 || i >= grid.nx || j >= grid.nz) return;
            auto& t = top[static_cast<std::size_t>(j) * grid.nx + i];
            t       = std::max(t, y);
        };
        const auto stand = [&](const BufferGeometry& geometry, const Matrix4& place) {
            const auto* position = geometry.getAttribute<float>("position");
            if (!position) return;
            const auto*          index = geometry.getIndex();
            std::vector<Vector3> points(position->count());
            for (int v = 0; v < position->count(); ++v) {
                Vector3 p(position->getX(v), position->getY(v), position->getZ(v));
                p.applyMatrix4(place);
                at(p.x, p.z, points[v].x, points[v].z);
                points[v].y = p.y;
                lift(static_cast<int>(std::floor(points[v].x + 0.5f)), static_cast<int>(std::floor(points[v].z + 0.5f)), p.y);
            }
            const int corners = index ? index->count() : position->count();
            for (int k = 0; k + 2 < corners; k += 3) {
                const auto&  a = points[index ? index->getX(k) : k];
                const auto&  b = points[index ? index->getX(k + 1) : k + 1];
                const auto&  c = points[index ? index->getX(k + 2) : k + 2];
                const int    i0 = static_cast<int>(std::ceil(std::min({a.x, b.x, c.x}))), i1 = static_cast<int>(std::floor(std::max({a.x, b.x, c.x})));
                const int    j0 = static_cast<int>(std::ceil(std::min({a.z, b.z, c.z}))), j1 = static_cast<int>(std::floor(std::max({a.z, b.z, c.z})));
                const float  area = (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z);
                if (i1 < i0 || j1 < j0 || std::abs(area) < 1e-9f) continue;
                for (int j = std::max(j0, 0); j <= std::min(j1, grid.nz - 1); ++j) {
                    for (int i = std::max(i0, 0); i <= std::min(i1, grid.nx - 1); ++i) {
                        const float x = static_cast<float>(i), z = static_cast<float>(j);
                        const float u = ((x - a.x) * (c.z - a.z) - (c.x - a.x) * (z - a.z)) / area;
                        const float v = ((b.x - a.x) * (z - a.z) - (x - a.x) * (b.z - a.z)) / area;
                        if (u >= -1e-4f && v >= -1e-4f && u + v <= 1.0001f) lift(i, j, a.y + u * (b.y - a.y) + v * (c.y - a.y));
                    }
                }
            }
        };
        if (const auto* planted = dynamic_cast<const vegetation::Stand*>(&object)) {// its meshes hold what a camera sees of it
            if (planted->forms().empty()) return;
            for (const auto& part : {planted->forms().front().trunk, planted->forms().front().foliage}) {
                if (!part) continue;
                for (const Matrix4& place : planted->places()) stand(*part, Matrix4().multiplyMatrices(*object.matrixWorld, place));
            }
            return;
        }
        if (const auto* mesh = dynamic_cast<const Mesh*>(&object); mesh && mesh->geometry()) {
            if (const auto* many = dynamic_cast<const InstancedMesh*>(mesh)) {
                for (std::size_t k = 0; k < many->count(); ++k) {
                    Matrix4 place;
                    many->getMatrixAt(k, place);
                    stand(*mesh->geometry(), Matrix4().multiplyMatrices(*object.matrixWorld, place));
                }
            } else {
                stand(*mesh->geometry(), *object.matrixWorld);
            }
        }
        if (const auto* levels = dynamic_cast<const LOD*>(&object)) {// one form of it is there, the nearest
            if (!levels->children.empty()) raise(*levels->children.front(), grid, top);
            return;
        }
        for (const auto& child : object.children) raise(*child, grid, top);
    }

}// namespace

River::Impl::Impl()  = default;
River::Impl::~Impl() = default;

void River::Impl::build(const River::Site& site) {

    if (!site.bed) throw std::invalid_argument("River: the site has no bed");
    if (!(site.cellSize > 0.f) || !(site.width > 0.f) || !(site.length > 0.f)) throw std::invalid_argument("River: the site has no extent");
    if (site.inflows.size() > 254) throw std::invalid_argument("River: more than 254 inflows");
    if (site.gates.size() > river::kMaxGates) throw std::invalid_argument("River: more than 8 gates");

    dx = site.cellSize;
    x0 = site.x0;
    z0 = site.z0;
    const auto cellsAlong = [&](float metres) { return (static_cast<int>(std::ceil(metres / dx - 1e-3f)) + kTile - 1) / kTile * kTile; };
    nx = cellsAlong(site.width);
    nz = cellsAlong(site.length);
    if (nx < kTile || nz < kTile || nx > 65535 || nz > 65535 || static_cast<std::int64_t>(nx) * nz > (std::int64_t{1} << 28)) {
        throw std::invalid_argument("River: the site has too few cells or too many");
    }

    const std::size_t cells = static_cast<std::size_t>(nx) * nz;
    const auto        xOf   = [&](int i) { return x0 + (static_cast<float>(i) + 0.5f) * dx; };
    const auto        zOf   = [&](int j) { return z0 + (static_cast<float>(j) + 0.5f) * dx; };
    const auto        within = [&](const auto& area, int c) {
        const float x = xOf(c % nx), z = zOf(c / nx);
        return x >= std::min(area.x0, area.x1) && x <= std::max(area.x0, area.x1) && z >= std::min(area.z0, area.z1) && z <= std::max(area.z0, area.z1);
    };

    bed.resize(cells);
    hide.resize(cells);
    rough.assign(cells, 0.045f);
    sinkLevel.assign(cells, 0.f);
    start.assign(cells, 0.f);
    flags.assign(cells, 0);
    std::vector<float> level(cells, -1e9f);
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int   c = j * nx + i;
            const float x = xOf(i), z = zOf(j);
            bed[c]  = site.bed(x, z);
            hide[c] = site.ground ? std::min(bed[c], site.ground(x, z)) : bed[c];
            if (site.level) level[c] = site.level(x, z);
            if (site.roughness) rough[c] = site.roughness(x, z);
        }
    }
    // A dry vertex goes under the lowest ground beside it too: from under a narrow ridge its triangles would show
    for (const int step : {1, nx}) {
        const auto from = hide;
        for (int c = step; c < static_cast<int>(cells) - step; ++c) hide[c] = std::min(from[c], std::min(from[c - step], from[c + step]));
    }
    for (float& y : hide) y -= kTuck;

    if (!site.obstacles.empty()) {
        std::vector<float> top(cells, -1e9f);
        for (auto* object : site.obstacles) {
            object->updateWorldMatrix(true, true);
            raise(*object, *this, top);
        }
        for (std::size_t c = 0; c < cells; ++c) bed[c] = std::max(bed[c], top[c]);
    }

    // The gates, each a run of faces between two rows of cells
    for (std::size_t k = 0; k < site.gates.size(); ++k) {
        const auto& gate   = site.gates[k];
        const bool  alongX = std::abs(gate.x1 - gate.x0) >= std::abs(gate.z1 - gate.z0);
        const int   bits   = (alongX ? RV_WGATE : RV_UGATE) | static_cast<int>(k) << RV_GATE_SHIFT;
        const int   line   = static_cast<int>(std::lround(alongX ? (0.5f * (gate.z0 + gate.z1) - z0) / dx : (0.5f * (gate.x0 + gate.x1) - x0) / dx));
        const float from = alongX ? std::min(gate.x0, gate.x1) : std::min(gate.z0, gate.z1), to = alongX ? std::max(gate.x0, gate.x1) : std::max(gate.z0, gate.z1);
        if (line < 0 || line >= (alongX ? nz : nx)) continue;
        for (int a = 0; a < (alongX ? nx : nz); ++a) {
            const float at = alongX ? xOf(a) : zOf(a);
            if (at < from || at > to) continue;
            flags[alongX ? line * nx + a : a * nx + line] |= bits;
        }
        gates.push_back(std::max(gate.opening, 0.f));
    }
    // Whether a gate lies between two neighbouring cells
    const auto gated = [&](int a, int b) {
        const int high = std::max(a, b);
        return (flags[high] & (std::abs(a - b) == 1 ? RV_UGATE : RV_WGATE)) != 0;
    };

    // Where the water can go. `spill`: the level a cell fills to before it runs over, its gates shut (a flood from the
    // way out, always over the lowest rim left). From where water is and comes in, a cell can then be reached if its bed
    // lies under the water's highest level there: `freeboard` over the lowest spill on the way to it.
    struct Node {
        float level;
        int   cell;
    };
    // Two rows of cells round it stay dry, three where z is highest: the surface reaches a cell further than the water, looks
    // at the cells beside that, and at the velocity through their far sides.
    const auto inside = [&](int c) { return c % nx > 1 && c % nx < nx - 2 && c / nx > 1 && c / nx < nz - 3; };
    std::vector<float> spill(cells, 1e9f), reached(cells, -1e9f);
    {
        const auto                                                       higher = [](const Node& a, const Node& b) { return a.level > b.level; };
        std::priority_queue<Node, std::vector<Node>, decltype(higher)>   open(higher);
        const auto                                                       put = [&](int c, float at) {
            if (at >= spill[c]) return;
            spill[c] = at;
            open.push({at, c});
        };
        for (int c = 0; c < static_cast<int>(cells); ++c) {
            if (!inside(c)) put(c, bed[c]);
            for (const auto& out : site.outflows) {
                if (within(out, c)) put(c, std::max(bed[c], out.level));
            }
        }
        while (!open.empty()) {
            const auto [at, c] = open.top();
            open.pop();
            if (at > spill[c]) continue;
            for (const int n : {c - 1, c + 1, c - nx, c + nx}) {
                if (n < 0 || n >= static_cast<int>(cells) || (std::abs(n - c) == 1 && n / nx != c / nx) || gated(c, n)) continue;
                put(n, std::max(at, bed[n]));
            }
        }
    }
    if (site.reach) {
        for (int c = 0; c < static_cast<int>(cells); ++c) {
            if (inside(c) && site.reach(xOf(c % nx), zOf(c / nx))) flags[c] |= RV_ACTIVE;
        }
    } else {
        const auto                                                     lower = [](const Node& a, const Node& b) { return a.level < b.level; };
        std::priority_queue<Node, std::vector<Node>, decltype(lower)>  open(lower);
        const auto                                                     put = [&](int c, float at) {
            if (!inside(c) || at <= bed[c] || at <= reached[c]) return;
            reached[c] = at;
            open.push({at, c});
        };
        for (int c = 0; c < static_cast<int>(cells); ++c) {
            if (level[c] > bed[c]) put(c, std::max(level[c], spill[c]) + site.freeboard);
            for (const auto& in : site.inflows) {
                if (within(in, c)) put(c, spill[c] + site.freeboard);
            }
        }
        while (!open.empty()) {
            const auto [at, c] = open.top();
            open.pop();
            if (at < reached[c]) continue;
            for (const int n : {c - 1, c + 1, c - nx, c + nx}) put(n, std::min(at, std::max(spill[n], level[n]) + site.freeboard));
        }
        for (std::size_t c = 0; c < cells; ++c) {
            if (reached[c] > bed[c]) flags[c] |= RV_ACTIVE;
        }
    }

    // The start, the ways in and the ways out
    for (std::size_t c = 0; c < cells; ++c) {
        if ((flags[c] & RV_ACTIVE) == 0) continue;
        ++active;
        start[c] = std::max(0.f, level[c] - bed[c]);
        for (const auto& out : site.outflows) {
            if (!within(out, static_cast<int>(c))) continue;
            flags[c] |= RV_SINK;
            sinkLevel[c] = out.level;
        }
    }
    if (active == 0) throw std::invalid_argument("River: the water has nowhere to be: no cell starts wet or has an inflow, or none is within reach");
    for (std::size_t k = 0; k < site.inflows.size(); ++k) {
        std::vector<int> wet, all;
        for (int c = 0; c < static_cast<int>(cells); ++c) {
            if ((flags[c] & RV_ACTIVE) == 0 || !within(site.inflows[k], c)) continue;
            all.push_back(c);
            if (start[c] > 0.f) wet.push_back(c);
        }
        const auto& into = wet.empty() ? all : wet;
        for (const int c : into) flags[c] = (flags[c] & ~(RV_INFLOW_MASK << RV_INFLOW_SHIFT)) | static_cast<int>(k + 1) << RV_INFLOW_SHIFT;
        inflows.push_back(std::max(site.inflows[k].rate, 0.f));
        inflowShares.push_back(into.empty() ? 0.f : 1.f / (static_cast<float>(into.size()) * dx * dx));
    }

    // Tiles, vertices (a cell further than the water, for its edge to go under the ground) and ledges
    for (int tz = 0; tz < nz / kTile; ++tz) {
        for (int tx = 0; tx < nx / kTile; ++tx) {
            bool any = false;
            for (int c = 0; c < kTile * kTile && !any; ++c) any = (flags[(tz * kTile + c / kTile) * nx + tx * kTile + c % kTile] & RV_ACTIVE) != 0;
            if (any) tiles.push_back(static_cast<std::uint32_t>(tx) | static_cast<std::uint32_t>(tz) << 16);
        }
    }
    for (int c = 0; c < static_cast<int>(cells); ++c) {
        if (c % nx < 1 || c % nx > nx - 2 || c / nx < 1 || c / nx > nz - 2) continue;
        bool any = false;
        for (int k = 0; k < 9 && !any; ++k) any = (flags[c + (k / 3 - 1) * nx + k % 3 - 1] & RV_ACTIVE) != 0;
        if (any) vertices.push_back(static_cast<std::uint32_t>(c));
        if ((flags[c] & RV_ACTIVE) == 0) continue;
        for (const int step : {-1, 1, -nx, nx}) {
            if ((flags[c + step] & RV_ACTIVE) != 0 && bed[c] - bed[c + step] > kLedge) lips.push_back({c, step});
        }
    }

    seen.assign(2 * cells, 0u);
    for (std::size_t c = 0; c < cells; ++c) seen[2 * c] = DataUtils::toHalfFloat(start[c]);
    facts.assign(tiles.size(), {});
}

int River::Impl::cellAt(float x, float z) const {
    const int i = static_cast<int>(std::floor((x - x0) / dx)), j = static_cast<int>(std::floor((z - z0) / dx));
    return i < 0 || j < 0 || i >= nx || j >= nz ? -1 : j * nx + i;
}

river::Work River::Impl::take(int most) {

    river::Work work;
    work.restart = std::exchange(restart, false);
    float fastest = 2.5f;
    for (const auto& f : facts) fastest = std::max(fastest, 1.25f * f.fastest);
    float& left = settling > 0.f ? settling : due;
    if (settling > 0.f) fastest = std::max(fastest, 6.f);// it starts far from how it ends
    if (!(left > 0.f)) return work;
    const float longest = std::min(kCfl * dx / fastest, kMaxSubstep);
    const int   wanted  = std::max(1, static_cast<int>(std::ceil(left / longest - 1e-3f)));
    work.dt             = left / static_cast<float>(wanted);
    work.substeps       = std::min(wanted, std::max(most, 1));
    left                = wanted > work.substeps ? left - work.dt * static_cast<float>(work.substeps) : 0.f;
    return work;
}

void River::Impl::learn(const std::uint32_t* newest) {
    fresh = newest;
    // The tiles' at once: the next substep's length hangs on them, and it must not hang on who asks
    std::memcpy(static_cast<void*>(facts.data()), newest + 2 * bed.size(), facts.size() * sizeof(river::TileFacts));
    landed = false;
}

void River::Impl::fetch() {
    if (!fresh) return;
    std::memcpy(seen.data(), fresh, seen.size() * sizeof(std::uint32_t));
    fresh = nullptr;
}

River::Impl::State River::Impl::state(int c) const {
    if (cpu) return {cpu->h[c], 0.5f * (cpu->u[c] + cpu->u[c + 1]), 0.5f * (cpu->w[c] + cpu->w[c + nx]), cpu->foam[c]};
    const auto low  = [](std::uint32_t v) { return DataUtils::fromHalfFloat(static_cast<std::uint16_t>(v & 0xffffu)); };
    const auto high = [](std::uint32_t v) { return DataUtils::fromHalfFloat(static_cast<std::uint16_t>(v >> 16)); };
    return {low(seen[2 * c]), high(seen[2 * c]), low(seen[2 * c + 1]), high(seen[2 * c + 1])};
}

std::shared_ptr<River> River::create(const Site& site, const std::shared_ptr<Material>& material) {

    return std::make_shared<River>(site, material);
}

River::River(const Site& site, const std::shared_ptr<Material>& material)
    : Mesh(BufferGeometry::create(), material ? material : streamMaterial()), pimpl_(std::make_shared<Impl>()) {

    auto& m = *pimpl_;
    m.build(site);

    // The surface as it stands at the start
    const std::size_t  n = m.vertices.size();
    std::vector<float> position(3 * n), normal(3 * n), water(2 * n), velocity(2 * n);
    river::Cpu         start(m);
    start.surface(position, normal, water, velocity);

    std::vector<int> vertexOf(m.bed.size(), -1);
    for (std::size_t v = 0; v < n; ++v) vertexOf[m.vertices[v]] = static_cast<int>(v);
    std::vector<unsigned int> index;
    const auto                active = [&](int c) { return (m.flags[c] & RV_ACTIVE) != 0; };
    for (const auto cell : m.vertices) {
        const int a = static_cast<int>(cell), b = a + 1, c = a + m.nx, d = c + 1;
        if (vertexOf[b] < 0 || vertexOf[c] < 0 || vertexOf[d] < 0) continue;
        if (!active(a) && !active(b) && !active(c) && !active(d)) continue;
        for (const int corner : {a, c, b, b, c, d}) index.push_back(static_cast<unsigned int>(vertexOf[corner]));
    }

    auto& geometry = *this->geometry();
    geometry.setIndex(index);
    // Where the surface can be, whatever it comes to: nobody measures it again
    Box3 box;
    for (std::size_t v = 0; v < n; ++v) {
        const auto  c = m.vertices[v];
        const float x = position[3 * v], z = position[3 * v + 2];
        box.expandByPoint({x, m.hide[c], z});
        box.expandByPoint({x, std::max(m.bed[c], position[3 * v + 1]) + site.freeboard, z});
    }
    geometry.boundingBox    = box;
    geometry.boundingSphere = Sphere();
    box.getBoundingSphere(*geometry.boundingSphere);
    geometry.setAttribute("position", FloatBufferAttribute::create(position, 3));
    geometry.setAttribute("normal", FloatBufferAttribute::create(normal, 3));
    geometry.setAttribute("uv", FloatBufferAttribute::create(water, 2));
    geometry.setAttribute("uv2", FloatBufferAttribute::create(velocity, 2));
    for (const auto* name : {"position", "normal", "uv", "uv2"}) geometry.getAttribute(name)->setUsage(DrawUsage::Dynamic);

    castShadow    = false;
    receiveShadow = true;
}

River::~River() = default;

const std::string& River::type() const {

    static const std::string name = "River";
    return name;
}

std::shared_ptr<MeshPhysicalMaterial> River::streamMaterial(const Color& tint, float clarity) {

    auto m                 = MeshPhysicalMaterial::create();
    m->color               = Color(1.f, 1.f, 1.f);
    m->roughness           = 0.05f;
    m->metalness           = 0.f;
    m->transmission        = 1.f;
    m->ior                 = 1.333f;
    m->side                = Side::Double;// it is seen from under water too
    m->thickness           = 0.3f;
    m->attenuationColor    = tint;
    m->attenuationDistance = clarity;
    m->normalMap           = streamTexture();
    m->flow                = 1.f;
    m->flowTile            = 1.1f;
    m->flowPeriod          = 1.1f;
    m->flowFoam            = 1.f;
    m->flowFoamAlbedo      = 0.8f;
    return m;
}

void River::step(float dt) {
    dt = std::clamp(dt, 0.f, kMaxStep);
    pimpl_->due = std::min(pimpl_->due + dt, 2.f * kMaxStep);// not drawn for a while: what was missed is not made up for
    if (auto* m = dynamic_cast<MeshStandardMaterial*>(material().get())) m->flowTime += dt;
}

void River::settle(float seconds) {
    pimpl_->settling += std::max(seconds, 0.f);
    pimpl_->settled += std::max(seconds, 0.f);
}

void River::solve() {

    auto& m = *pimpl_;
    if (m.gpu) return;
    if (!m.cpu) {
        if (!m.restart && !(m.settling > 0.f) && !(m.due > 0.f)) return;
        m.cpu = std::make_unique<river::Cpu>(m);
    }
    m.cpu->g      = gravity;
    m.cpu->life   = std::max(foamLife, 1e-3f);
    m.cpu->amount = foamAmount;
    bool any      = false;
    while (m.restart || m.settling > 0.f || m.due > 0.f) {
        const auto work = m.take(64);
        if (work.restart) m.cpu->start();
        m.cpu->run(work);
        for (std::size_t t = 0; t < m.facts.size(); ++t) m.facts[t] = m.cpu->facts(t);
        any = true;
    }
    if (!any) return;
    m.landed = false;
    auto& g = *geometry();
    m.cpu->surface(g.getAttribute<float>("position")->array(), g.getAttribute<float>("normal")->array(),
                   g.getAttribute<float>("uv")->array(), g.getAttribute<float>("uv2")->array());
    for (const auto* name : {"position", "normal", "uv", "uv2"}) g.getAttribute(name)->needsUpdate();
}

void River::reset() {
    pimpl_->restart  = true;
    pimpl_->settling = pimpl_->due = pimpl_->settled = 0.f;
}

void River::setInflow(int i, float rate) { pimpl_->inflows.at(static_cast<std::size_t>(i)) = std::max(rate, 0.f); }
float River::inflow(int i) const { return pimpl_->inflows.at(static_cast<std::size_t>(i)); }
void  River::setGate(int i, float opening) { pimpl_->gates.at(static_cast<std::size_t>(i)) = std::max(opening, 0.f); }
float River::gate(int i) const { return pimpl_->gates.at(static_cast<std::size_t>(i)); }

River::Water River::at(float x, float z) const {

    auto& m = *pimpl_;
    m.fetch();
    Water     water;
    const int c = m.cellAt(x, z);
    if (c < 0) {
        water.level = -1e9f;
        return water;
    }
    water.level = m.bed[c];
    if ((m.flags[c] & RV_ACTIVE) == 0) return water;
    // Between the cells' middles, of those that are wet
    const float fx = (x - m.x0) / m.dx - 0.5f, fz = (z - m.z0) / m.dx - 0.5f;
    const int   i = static_cast<int>(std::floor(fx)), j = static_cast<int>(std::floor(fz));
    const float tx = fx - static_cast<float>(i), tz = fz - static_cast<float>(j);
    float       sum = 0.f, level = 0.f;
    if (m.state(c).h <= RV_SHOWN) return water;
    for (int k = 0; k < 4; ++k) {
        const int   n     = (j + k / 2) * m.nx + i + k % 2;// an active cell is two or more from the edge
        const float share = (k % 2 ? tx : 1.f - tx) * (k / 2 ? tz : 1.f - tz);
        const auto  s     = m.state(n);
        if (s.h <= RV_SHOWN) continue;
        sum += share;
        level += share * (m.bed[n] + s.h);
        water.velocity.x += share * s.u;
        water.velocity.z += share * s.w;
        water.foam += share * s.foam;
    }
    water.level = level / sum;
    water.velocity.divideScalar(sum);
    water.foam /= sum;
    water.depth = std::max(0.f, water.level - m.bed[c]);
    return water;
}

float River::volume() const {
    double sum = 0.0;
    for (const auto& f : pimpl_->facts) sum += f.volume;
    return static_cast<float>(sum);
}

float River::gateFlow(int i) const {
    float sum = 0.f;
    for (const auto& f : pimpl_->facts) {
        if (f.gate == static_cast<std::uint32_t>(i)) sum += f.gateFlow;
    }
    return std::abs(sum);
}

const std::vector<River::Landing>& River::landings() const {

    auto& m = *pimpl_;
    if (m.landed) return m.landings;
    m.landed = true;
    m.fetch();
    m.landings.clear();
    std::vector<int> from, passed;// the cells the falls come from, and those they fly over
    for (const auto& lip : m.lips) {
        const auto  s      = m.state(lip.cell);
        const bool  alongX = std::abs(lip.step) == 1;
        const float toward = (alongX ? s.u : s.w) * (lip.step > 0 ? 1.f : -1.f);
        if (s.h <= RV_SHOWN || toward < 0.15f) continue;
        // Along the parabola until there is water, or a rock, in the way
        const float x = m.x0 + (static_cast<float>(lip.cell % m.nx) + 0.5f) * m.dx, z = m.z0 + (static_cast<float>(lip.cell / m.nx) + 0.5f) * m.dx;
        const float top = m.bed[lip.cell] + s.h;
        const float dt  = 0.5f * m.dx / std::hypot(s.u, s.w);
        for (float t = dt; t < 3.f; t += dt) {
            const float px = x + s.u * t, pz = z + s.w * t, y = top - 0.5f * gravity * t * t;
            const int   c = m.cellAt(px, pz);
            if (c < 0 || (m.flags[c] & RV_ACTIVE) == 0) break;
            const float below = m.bed[c] + m.state(c).h;
            if (c == lip.cell) continue;
            if (y > below) {
                passed.push_back(c);
                continue;
            }
            if (top - below > kLedge) {
                from.push_back(lip.cell);
                m.landings.push_back({{px, below, pz}, {s.u, -gravity * t, s.w}, s.h * toward});
            }
            break;
        }
    }
    // The solver has the water that flies past a step on the step as well: it does not fall off that a second time
    std::sort(passed.begin(), passed.end());
    std::size_t kept = 0;
    for (std::size_t k = 0; k < from.size(); ++k) {
        if (!std::binary_search(passed.begin(), passed.end(), from[k])) m.landings[kept++] = m.landings[k];
    }
    m.landings.resize(kept);
    return m.landings;
}

std::size_t River::cellCount() const { return pimpl_->active; }
