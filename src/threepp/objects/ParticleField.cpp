
#include "threepp/objects/ParticleField.hpp"

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>

using namespace threepp;

namespace {

    // The placeholder a ParticleField carries as its Mesh geometry: three
    // COINCIDENT vertices, i.e. exactly zero area.
    //
    // It is not a representation and it is not a proxy — it exists so that a
    // ParticleField is a structurally valid Mesh everywhere a Mesh is assumed.
    // GLRenderer dereferences object->geometry() unconditionally (projectObject
    // → Frustum::intersectsObject → geometry->computeBoundingSphere), so a null
    // geometry is a crash on the GL backend, which this type must survive
    // without rendering anything. Zero area is what makes "survive" and "render
    // nothing" the same statement: a zero-area triangle covers no sample on any
    // rasteriser, and a zero-area primitive in a BLAS is measure-zero to every
    // ray. The Vulkan backend consequently gets its one harmless MeshEntry /
    // GeometryDesc / MaterialDesc / TLAS-instance slot for free, with no
    // special-casing beyond the isParticleField flag.
    //
    // Per field rather than shared: a shared function-local static would tie a
    // BufferGeometry's lifetime to static destruction order, which runs after
    // the renderer has torn the device down.
    std::shared_ptr<BufferGeometry> makePlaceholderGeometry() {

        auto geometry = BufferGeometry::create();
        const std::vector<float> zeros(9, 0.f);
        geometry->setAttribute("position", FloatBufferAttribute::create(zeros, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(zeros, 3));
        return geometry;
    }

}// namespace

ParticleField::ParticleField(const Config& config)
    : Mesh(makePlaceholderGeometry(), MeshBasicMaterial::create()),
      config_(config) {

    if (config_.ownership == Ownership::Interop) {
        // No host staging either, and for the same reason as Renderer below:
        // the positions are written on the device by a foreign API and the host
        // never sees them. The one path that needs a staging block is the
        // no-external-memory fallback, and setHostFallback() allocates it there
        // — so a working Interop field costs the host nothing at all.
        //
        // liveCount stays 0 rather than becoming capacity: unlike the stateless
        // emitter, a sim HAS a real live count, only the application knows it,
        // and it publishes it with setLiveCount() every frame.
    } else if (config_.ownership == Ownership::Renderer) {
        // No host staging at all: the positions are written by the device and
        // the host never sees them. Allocating capacity * 16 B of unreachable
        // staging for a 1M-particle weather field would be 16 MB of memory
        // whose only purpose is to be ignored.
        //
        // liveCount = capacity, ONCE. A stateless emitter has no compaction:
        // every slot is dispatched every frame and the ones outside their
        // lifetime window write w < 0, which is the predicate every consumer
        // already tests. See setLiveCount in the header.
        liveCount_ = config_.capacity;
    } else {
        host_.resize(config_.capacity);
    }
}

std::shared_ptr<ParticleField> ParticleField::create(const Config& config) {

    if (config.capacity == 0) {
        throw std::invalid_argument(
                "ParticleField::create: capacity must be > 0 — a field is created once at "
                "its final capacity and is never resized (see the churn contract in "
                "ParticleField.hpp)");
    }
    return std::make_shared<ParticleField>(config);
}

std::shared_ptr<ParticleField> ParticleField::createGridSmoke(const Vector3& center, const Vector3& halfExtent,
                                                              std::uint32_t resolution) {

    if (halfExtent.x <= 0.f || halfExtent.y <= 0.f || halfExtent.z <= 0.f) {
        throw std::invalid_argument(
                "ParticleField::createGridSmoke: halfExtent must be positive on every axis "
                "— it is the world box the solved smoke fills");
    }
    Config cfg;
    cfg.capacity  = 1;// the field machinery wants one; the smoke has no particles
    cfg.ownership = Ownership::HostRing;
    auto f        = create(cfg);
    // One dead slot (w < 0 is the one liveness rule), so nothing draws and nothing scatters.
    const ParticlePos dead{0.f, 0.f, 0.f, -1.f};
    f->submit(&dead, 1, 1.f / 60.f);
    f->setDensityRepr(center, halfExtent, 1.f, resolution);
    f->gridSmoke_.enabled = true;
    return f;
}

std::shared_ptr<Mesh> ParticleField::createGridLiquidSurface(std::shared_ptr<Material> material,
                                                            std::uint32_t maxTriangles) {
    auto& gl = gridLiquid_;
    if (gl.surface) return gl.surface;
    // Fixed capacity, written on the device (the renderer marks the mesh by its userData and keeps its geometry
    // unpacked, rebuilt every frame and world-static to the temporal passes: a marching-cubes soup has no
    // per-vertex history). The host arrays only size it. The whole of it is drawn: the device writes the triangles
    // it does not make as NaN, so no draw range ever lags behind a surface that grows.
    const std::size_t verts = std::size_t(std::max(maxTriangles, 1u)) * 3u;
    auto geo = BufferGeometry::create();
    geo->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(verts * 3u, 0.f), 3));
    geo->setAttribute("normal", FloatBufferAttribute::create(std::vector<float>(verts * 3u, 0.f), 3));
    // The surface stays in the box, which grows to whole cells: two cells of slack.
    const Vector3 slack(2.f * gl.cellSize, 2.f * gl.cellSize, 2.f * gl.cellSize);
    const Vector3 lo = gl.center.clone().sub(gl.halfExtent).sub(slack);
    const Vector3 hi = gl.center.clone().add(gl.halfExtent).add(slack);
    geo->boundingBox    = Box3(lo, hi);
    geo->boundingSphere = Sphere(gl.center, gl.halfExtent.clone().add(slack).length());
    auto mesh = Mesh::create(geo, std::move(material));
    mesh->userData["threepp.gpuSurface"] = true;
    gl.surface = mesh;
    return mesh;
}

std::shared_ptr<ParticleField> ParticleField::createGridLiquid(const Vector3& center, const Vector3& halfExtent,
                                                               std::uint32_t resolution, std::uint32_t whitewater) {

    if (halfExtent.x <= 0.f || halfExtent.y <= 0.f || halfExtent.z <= 0.f) {
        throw std::invalid_argument(
                "ParticleField::createGridLiquid: halfExtent must be positive on every axis "
                "— it is the world box the water lives in");
    }
    if (resolution < 4) {
        throw std::invalid_argument("ParticleField::createGridLiquid: resolution must be at least 4 cells");
    }
    // The field's own particles are the whitewater, written on the device by the solver (Ownership::Renderer with
    // no emitter: ParticleFieldPass runs the solver in its place), w their radius.
    Config cfg;
    cfg.capacity      = std::max(whitewater, 1u);
    cfg.ownership     = Ownership::Renderer;
    cfg.wSemantic     = WSemantic::Radius;
    cfg.uniformRadius = 0.006f;
    auto f            = create(cfg);
    f->gridLiquid_.whitewater.enabled = whitewater > 1;

    // White, lit, alpha-over sprites that cover what is behind them, with no age (the solver's particles have no
    // closed-form life), no hot core and a soft fade into the surfaces they touch.
    auto& bb       = f->billboardRepr();
    bb.enabled     = whitewater > 1;
    bb.colorHot    = Color(0.93f, 0.95f, 0.97f);
    bb.colorCool   = bb.colorHot;
    bb.intensity   = 1.f;
    bb.alphaOver   = true;
    bb.lit         = true;
    bb.litPhaseG   = 0.3f;
    bb.litAmbient  = 0.35f;
    bb.opacity     = 0.55f;
    bb.softness    = 0.6f;
    bb.coreWeight  = 0.f;
    bb.fadePower   = 0.f;
    bb.sizeTaper   = 0.f;
    bb.brightJitter = 0.15f;
    bb.softDistance = 0.01f;

    // Cubic cells: `resolution` along the longest axis, whole cells along the others, the box grown to fit them.
    auto&       gl   = f->gridLiquid_;
    const float span = 2.f * std::max(halfExtent.x, std::max(halfExtent.y, halfExtent.z));
    gl.cellSize      = span / static_cast<float>(resolution);
    const auto whole = [&](float h) { return 0.5f * gl.cellSize * std::max(1.f, std::ceil(2.f * h / gl.cellSize - 1e-4f)); };
    gl.center        = center;
    gl.halfExtent    = Vector3(whole(halfExtent.x), whole(halfExtent.y), whole(halfExtent.z));
    gl.enabled       = true;
    return f;
}

std::shared_ptr<ParticleField> ParticleField::createSpray(std::uint32_t capacity) {

    Config cfg;
    cfg.capacity      = std::clamp(capacity, 64u, 1'048'575u);// the depth order's 20 bits (shaders/spray_update.comp)
    cfg.ownership     = Ownership::Renderer;
    cfg.wSemantic     = WSemantic::Radius;
    auto f            = create(cfg);
    f->spray_.enabled = true;

    auto& bb         = f->billboardRepr();
    bb.enabled       = true;
    bb.texture       = sprayAtlas();
    bb.colorHot      = Color(0.98f, 0.985f, 0.985f);// the whitecaps' own white
    bb.colorCool     = bb.colorHot;
    bb.alphaOver     = true;
    bb.lit           = true;
    bb.litPhaseG     = 0.78f;
    bb.litAmbient    = 0.f;// the sky's light is the environment's
    bb.softDistance  = 0.35f;
    bb.nearFade      = 12.f;// a drop at arm's length from the lens is a white disc, and a wisp a grey one
    bb.stretchMax    = 30.f;
    bb.stretchMaxScreen = 0.2f;
    bb.sunGeometryShadow = true;
    bb.fadePower = bb.sizeTaper = bb.brightJitter = bb.coreWeight = 0.f;
    return f;
}

// Drawn, not photographed. The columns are waters of their own: four of drops, four of mist. The rows are how much water
// still stands in a parcel's way, its optical depth from 4 down to 0.01. A column of drops is one sheet of water thrown
// upward (+v, the way the parcel flies), fourteen thousand drops that each keep the way they were given: where those ways
// cross they gather into threads and knots, where they part they leave holes, and each thread runs on as far as it was
// thrown (the same sum that draws the web of the galaxies: Zel'dovich 1970). Down the rows it is later in the same throw.
std::shared_ptr<Texture> ParticleField::sprayAtlas() {

    static std::weak_ptr<Texture> made;
    if (auto t = made.lock()) return t;

    constexpr int kTile = 256, kSide = 8, kSize = kTile * kSide;
    std::vector<unsigned char> px(std::size_t(kSize) * kSize * 4, 0);
    const auto smooth = [](float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    };
    const auto noise = [&smooth](float x, float y) {// value noise, -1..1
        const auto at = [](int i, int j) {
            std::uint32_t h = static_cast<std::uint32_t>(i) * 374761393u + static_cast<std::uint32_t>(j) * 668265263u;
            h = (h ^ (h >> 13)) * 1274126177u;
            return static_cast<float>((h ^ (h >> 16)) & 0xffffu) * (2.f / 65535.f) - 1.f;
        };
        const float fx = std::floor(x), fy = std::floor(y), u = smooth(0.f, 1.f, x - fx), v = smooth(0.f, 1.f, y - fy);
        const int   i = static_cast<int>(fx), j = static_cast<int>(fy);
        return (at(i, j) * (1.f - u) + at(i + 1, j) * u) * (1.f - v) + (at(i, j + 1) * (1.f - u) + at(i + 1, j + 1) * u) * v;
    };
    const auto texel = [](int i) { return (static_cast<float>(i) + 0.5f) / kTile * 2.f - 1.f; };

    for (int col = 0; col < kSide; ++col) {
        const bool   dropsColumn = col < kSide / 2;
        std::mt19937 rng(7001u + 97u * static_cast<unsigned>(col));
        const auto   rnd  = [&] { return static_cast<float>(rng() >> 8) * (1.f / 16777216.f); };
        const auto   norm = [&] { return std::sqrt(-2.f * std::log(std::max(rnd(), 1e-6f))) * std::cos(6.2831853f * rnd()); };
        const float  ox = 100.f * rnd(), oy = 100.f * rnd(), dir = 6.2831853f * rnd(), along = 1.4f + 0.9f * rnd();
        const float  c = std::cos(dir), s = std::sin(dir);

        // Two fields, smooth noise folded over itself and drawn out one way: the sheet (its ridges are what is left
        // when a sheet tears) and the mist (its wisps).
        std::vector<float> sheet(std::size_t(kTile) * kTile), mist(std::size_t(kTile) * kTile);
        double mistSum = 0, area = 0;
        for (int j = 0; j < kTile; ++j)
            for (int i = 0; i < kTile; ++i) {
                const float x = texel(i), y = texel(j), r2 = x * x + y * y, r = std::sqrt(r2);
                float u = (c * x + s * y) / along, v = -s * x + c * y;
                const float wx = noise(1.8f * u + ox, 1.8f * v + oy), wy = noise(1.8f * u + oy + 31.f, 1.8f * v + ox);
                u += 0.50f * wx;
                v += 0.50f * wy;
                const float ridge = 1.f - std::abs(noise(2.6f * u + oy, 2.6f * v + ox) + 0.45f * noise(5.7f * u + ox, 5.7f * v)) +
                                    0.30f * noise(11.f * u, 11.f * v + oy) + 0.18f * noise(23.f * u + ox, 23.f * v);
                sheet[std::size_t(j) * kTile + i] = ridge - 1.15f * r2;
                const float f = noise(2.2f * u + oy, 2.2f * v + ox) + 0.50f * noise(4.7f * u + ox, 4.7f * v) +
                                0.22f * noise(10.1f * u, 10.1f * v + oy) + 0.1f * noise(21.f * u + ox, 21.f * v);
                const float m = std::max(0.50f + 0.62f * f - 0.60f * r2, 0.f) * (1.f - smooth(0.30f, 0.98f, r));
                mist[std::size_t(j) * kTile + i] = m;
                mistSum += m;
                if (r < 1.f) area += 1.;
            }
        std::vector<float> order = sheet;
        std::sort(order.begin(), order.end(), std::greater<>());

        // The drops, anywhere on the disc: most strung along bent threads, the rest loose. (Gathered about the middle
        // they would make every thin parcel a snowflake.) So many that one is a few millimetres on a parcel half a metre
        // wide: from where a burst of spray is seen whole no drop is, only the threads and the veil they add up to.
        // A thread does not last: as the water thins it breaks up, and its drops wander off to places of their own
        // (Drop::u, v), or a thin parcel near the eye would look like a scratch on the lens.
        struct Drop { float x, y, r, u, v; };
        std::vector<Drop> drops;
        const int   count = dropsColumn ? 1700 : 3200;// (the mist's are finer, and hang where its wisps are)
        float x = 0.f, y = 0.f, way = 0.f;
        double squares = 0;
        for (int k = 0; k < count; ++k) {
            if (!dropsColumn) {
                for (int tries = 0; tries < 24; ++tries) {
                    const float l = 0.97f * std::sqrt(rnd()), a = 6.2831853f * rnd();
                    x = l * std::cos(a); y = l * std::sin(a);
                    const int i = std::clamp(static_cast<int>((x + 1.f) * 0.5f * kTile), 0, kTile - 1), j = std::clamp(static_cast<int>((y + 1.f) * 0.5f * kTile), 0, kTile - 1);
                    if (mist[std::size_t(j) * kTile + i] > 0.9f * rnd()) break;
                }
            } else if (k % 64 == 0 || k > count * 4 / 5) {
                const float l = 0.93f * std::sqrt(rnd()), a = 6.2831853f * rnd();
                x = l * std::cos(a); y = l * std::sin(a); way = dir + 0.7f * norm();
            } else {
                const float step = 0.010f + 0.024f * rnd();
                x += step * std::cos(way) + 0.0025f * norm(); y += step * std::sin(way) + 0.0025f * norm();
                way += 0.07f * norm();
            }
            const float l = std::hypot(x, y);
            if (l > 0.93f) { x *= 0.93f / l; y *= 0.93f / l; }
            const float away = 0.93f * std::sqrt(rnd()), to = 6.2831853f * rnd();
            drops.push_back({x, y, std::exp(0.62f * norm()), dropsColumn ? away * std::cos(to) : x, dropsColumn ? away * std::sin(to) : y});
            squares += double(drops.back().r) * drops.back().r;
        }

        if (dropsColumn) {
            struct Thrown { float x, y, gx, gy, run, sx, sy, w; };
            std::vector<Thrown> thrown;
            const auto layered = [&](float a, float b) {// the sheet's unevenness, drawn out along the throw
                return noise(3.1f * a + ox, b + oy) / 3.1f + 0.55f * noise(7.3f * a + oy, 2.4f * b + ox) / 7.3f +
                       0.30f * noise(15.f * a + ox, 5.5f * b + oy) / 15.f;
            };
            while (thrown.size() < 14000) {
                const float a = 0.56f * (2.f * rnd() - 1.f), b = 0.70f * (2.f * rnd() - 1.f);
                const float in = 1.f - (a / 0.56f) * (a / 0.56f) - (b / 0.70f) * (b / 0.70f);
                if (in < 0.f) continue;
                constexpr float e = 1e-3f;
                const float     r = std::exp(0.55f * norm());
                thrown.push_back({a, b, (layered(a + e, b) - layered(a - e, b)) / (2.f * e), (layered(a, b + e) - layered(a, b - e)) / (2.f * e),
                                  0.34f * noise(3.5f * a + oy, 0.9f * b + ox) + 0.20f * noise(9.f * a + ox, 1.6f * b + oy) +
                                          0.10f * noise(21.f * a + oy, 3.f * b + ox),
                                  norm(), norm(), r * r * std::sqrt(in)});
            }
            constexpr float kTime[kSide]  = {0.10f, 0.13f, 0.17f, 0.21f, 0.25f, 0.29f, 0.33f, 0.37f};
            constexpr float kWide[kSide]  = {4.0f, 3.2f, 2.4f, 1.8f, 1.4f, 1.1f, 1.0f, 0.9f};// texels: how far it still holds together
            constexpr float kShare[kSide] = {1.f, 1.f, 1.f, 1.f, 0.8f, 0.5f, 0.3f, 0.2f};
            const auto blurred = [&](const std::vector<float>& in, float sigma) {
                const int          n = std::max(1, static_cast<int>(std::ceil(3.f * sigma)));
                std::vector<float> k(std::size_t(n) + 1), tmp(in.size(), 0.f), out(in.size(), 0.f);
                float              sum = 0.f;
                for (int i = 0; i <= n; ++i) sum += (k[i] = std::exp(-0.5f * float(i * i) / (sigma * sigma))) * (i ? 2.f : 1.f);
                for (int pass = 0; pass < 2; ++pass) {
                    const std::vector<float>& from = pass ? tmp : in;
                    std::vector<float>&       to   = pass ? out : tmp;
                    for (int j = 0; j < kTile; ++j)
                        for (int i = 0; i < kTile; ++i) {
                            float s = 0.f;
                            for (int d = -n; d <= n; ++d) {
                                const int p = pass ? i : i + d, q = pass ? j + d : j;
                                if (p >= 0 && q >= 0 && p < kTile && q < kTile) s += k[std::abs(d)] * from[std::size_t(q) * kTile + p];
                            }
                            to[std::size_t(j) * kTile + i] = s / sum;
                        }
                }
                return out;
            };
            for (int row = 0; row < kSide; ++row) {
                const float tau = 4.f * std::pow(0.01f / 4.f, float(row) / float(kSide - 1)), t = kTime[row];
                std::vector<float> g(std::size_t(kTile) * kTile, 0.f);
                for (std::size_t k = 0; k < static_cast<std::size_t>(kShare[row] * float(thrown.size())); ++k) {
                    const Thrown& d = thrown[k];
                    const float   u = d.x + t * (1.15f * d.gx + 0.07f * d.sx);
                    const float   v = d.y + t * (0.8f * d.gy + 1.5f * d.run + 0.12f * d.sy - 0.18f * (0.6f - d.y) * (0.6f - d.y));
                    const float   far = std::max(std::abs(u), std::abs(v));
                    if (far >= 0.96f) continue;
                    const float px1 = (u + 1.f) * 0.5f * kTile - 0.5f, py1 = (v + 1.f) * 0.5f * kTile - 0.5f;
                    const int   i = static_cast<int>(std::floor(px1)), j = static_cast<int>(std::floor(py1));
                    const float fx = px1 - float(i), fy = py1 - float(j), w = d.w * std::min((0.96f - far) / 0.25f, 1.f);
                    for (int c4 = 0; c4 < 4; ++c4) {
                        const int p = i + (c4 & 1), q = j + (c4 >> 1);
                        if (p >= 0 && q >= 0 && p < kTile && q < kTile)
                            g[std::size_t(q) * kTile + p] += w * ((c4 & 1) ? fx : 1.f - fx) * ((c4 >> 1) ? fy : 1.f - fy);
                    }
                }
                const std::vector<float> fine = blurred(g, 0.8f), wide = blurred(g, kWide[row]), veil = blurred(g, 11.f);
                std::vector<float>       rho(g.size());
                double                   veils = 0;
                for (std::size_t k = 0; k < g.size(); ++k) {
                    rho[k] = 0.45f * fine[k] + 0.55f * wide[k];
                    veils += veil[k];
                }
                // What it hides in the mean is what its depth says, over the disc it stands for.
                const double goal = 0.5 * 0.785 * std::min(1.0 - std::exp(-double(tau)), 0.88);
                float        lo = 0.f, hi = 4000.f;
                for (int it = 0; it < 26; ++it) {
                    const float m = 0.5f * (lo + hi);
                    double      s = 0;
                    for (int j = 1; j < kTile; j += 3)
                        for (int i = 1; i < kTile; i += 3) s += 1.0 - std::exp(-m * rho[std::size_t(j) * kTile + i]);
                    (s * 9.0 / double(g.size()) < goal ? lo : hi) = m;
                }
                for (int j = 0; j < kTile; ++j)
                    for (int i = 0; i < kTile; ++i) {
                        const std::size_t k = std::size_t(j) * kTile + i;
                        unsigned char*    o = &px[(std::size_t(row * kTile + j) * kSize + col * kTile + i) * 4];
                        const float       m = veils > 0 ? static_cast<float>(veil[k] * 0.785 * double(g.size()) / veils) / 4.f : 0.f;
                        o[0] = o[1] = o[2] = static_cast<unsigned char>(std::clamp(m, 0.f, 1.f) * 255.f + 0.5f);
                        o[3] = static_cast<unsigned char>(std::clamp(1.f - std::exp(-hi * rho[k]), 0.f, 1.f) * 255.f + 0.5f);
                    }
            }
            continue;
        }

        for (int row = 0; row < kSide; ++row) {
            const float tau   = 4.f * std::pow(0.01f / 4.f, float(row) / float(kSide - 1));
            const float cover = 1.f - std::exp(-tau);
            const float torn  = dropsColumn ? 0.80f * cover * (1.f - smooth(1.2f, 3.6f, float(row))) : 0.f;// the sheet's share of the disc
            const float rest  = dropsColumn ? std::max(std::min(tau, 0.9f) - torn, 0.08f * tau) : 0.80f * std::min(tau, 0.9f);
            const float unit  = std::sqrt(rest / static_cast<float>(squares));// a drop's radius, as a share of the disc's
            const std::size_t most = static_cast<std::size_t>(torn * area);
            const float level = most > 0 ? order[std::min(most, order.size() - 1)] : 1e9f;
            const float loose = smooth(1.f, 4.5f, float(row));
            std::vector<float> wet(std::size_t(kTile) * kTile, 0.f);
            for (const Drop& d : drops) {
                const float dx = d.x + (d.u - d.x) * loose, dy = d.y + (d.v - d.y) * loose;
                const float rp = std::max(d.r * unit, 1e-4f) * 0.5f * kTile;// texels
                const float cx = (dx + 1.f) * 0.5f * kTile - 0.5f, cy = (dy + 1.f) * 0.5f * kTile - 0.5f;
                for (int j = std::max(0, static_cast<int>(cy - rp - 1.5f)); j <= std::min(kTile - 1, static_cast<int>(cy + rp + 2.f)); ++j)
                    for (int i = std::max(0, static_cast<int>(cx - rp - 1.5f)); i <= std::min(kTile - 1, static_cast<int>(cx + rp + 2.f)); ++i) {
                        const float e = std::hypot(float(i) - cx, float(j) - cy);
                        float&      a = wet[std::size_t(j) * kTile + i];
                        a = std::max(a, rp >= 0.6f ? std::clamp(rp + 0.5f - e, 0.f, 1.f)
                                                   : std::max(1.f - e / 1.1f, 0.f) * rp * rp * 2.6f);// under a texel: its area
                    }
            }
            for (int j = 0; j < kTile; ++j)
                for (int i = 0; i < kTile; ++i) {
                    const float a = std::max(wet[std::size_t(j) * kTile + i],
                                             smooth(-0.16f, 0.16f, sheet[std::size_t(j) * kTile + i] - level));
                    unsigned char* o = &px[(std::size_t(row * kTile + j) * kSize + col * kTile + i) * 4];
                    const float    m = mistSum > 0 ? mist[std::size_t(j) * kTile + i] * float(area / mistSum) / 4.f : 0.f;
                    o[0] = o[1] = o[2] = static_cast<unsigned char>(std::clamp(m, 0.f, 1.f) * 255.f + 0.5f);
                    o[3] = static_cast<unsigned char>(std::clamp(a, 0.f, 1.f) * 255.f + 0.5f);
                }
        }
    }
    auto t             = DataTexture::create(std::move(px), kSize, kSize);
    t->format          = Format::RGBA;
    t->type            = Type::UnsignedByte;
    t->minFilter       = Filter::LinearMipmapLinear;
    t->magFilter       = Filter::Linear;
    t->generateMipmaps = true;
    t->needsUpdate();
    made = t;
    return t;
}

void ParticleField::submit(const void* pxVec4Array, std::uint32_t n, float dtSec) {

    // The mode split, enforced rather than documented. A Renderer field's
    // positions are device-local — there is no host buffer to memcpy into and
    // no mapping to write through — so accepting this call would leave the
    // caller believing it had supplied positions that the emitter overwrites
    // every frame anyway.
    if (config_.ownership == Ownership::Renderer) {
        throw std::invalid_argument(
                "ParticleField::submit: this field is Ownership::Renderer — its positions "
                "are written on the device by the emitter. Use setEmitter()/"
                "setEmitterTime(), or create the field with Ownership::HostRing");
    }
    // Same rule, one exception. An Interop field's positions are written device
    // to device by the foreign API that imported the renderer's exported
    // buffer, so host bytes handed in here would be written to a block nothing
    // reads — except on a device that cannot export at all, where the renderer
    // has said so and switched this field to the host ring (see hostFallback).
    if (config_.ownership == Ownership::Interop && !hostFallback_) {
        throw std::invalid_argument(
                "ParticleField::submit: this field is Ownership::Interop — its positions "
                "are written device-to-device by the foreign API that imported the "
                "renderer's exported buffer (VulkanRenderer::enableParticleFieldInterop). "
                "Publish the count with setLiveCount(); submit() is legal here only after "
                "the renderer reports hostFallback()");
    }
    if (n > config_.capacity) n = config_.capacity;
    if (n > 0) {
        if (!pxVec4Array) {
            throw std::invalid_argument("ParticleField::submit: null source with n > 0");
        }
        std::memcpy(host_.data(), pxVec4Array, std::size_t(n) * sizeof(ParticlePos));
    }
    liveCount_ = n;
    // Only a POSITIVE step is a step. 0 keeps the previous answer rather than
    // dividing the stretch by zero, and a caller that never passes one keeps
    // the 1/60 default it has always had.
    if (dtSec > 0.f) hostDt_ = dtSec;
    ++dataSerial_;
}

void ParticleField::setMeshRepr(std::shared_ptr<BufferGeometry> proxy,
                                std::shared_ptr<Material> material) {

    if (!proxy || !material) {
        throw std::invalid_argument(
                "ParticleField::setMeshRepr: the mesh representation needs both a proxy "
                "geometry and a material");
    }
    meshRepr_.geometry = std::move(proxy);
    meshRepr_.material = material;
    meshRepr_.enabled  = true;
    // The G-buffer shades a particle through the field ENTRY's MaterialDesc,
    // which the backend derives from Object3D::material() exactly as it does
    // for any other mesh. The Mesh geometry stays the zero-area placeholder —
    // only the material has to follow the representation.
    setMaterial(material);
}

void ParticleField::setDensityRepr(const Vector3& center, const Vector3& halfExtent,
                                   float sigmaPerParticle, std::uint32_t resolution) {

    if (halfExtent.x <= 0.f || halfExtent.y <= 0.f || halfExtent.z <= 0.f) {
        throw std::invalid_argument(
                "ParticleField::setDensityRepr: halfExtent must be positive on every axis "
                "— it is the world box the density volume covers");
    }
    if (!(sigmaPerParticle > 0.f)) {
        throw std::invalid_argument(
                "ParticleField::setDensityRepr: sigmaPerParticle must be > 0 (it is the "
                "extinction, in 1/m, one particle contributes to its voxel)");
    }
    densityRepr_.center           = center;
    densityRepr_.halfExtent       = halfExtent;
    densityRepr_.sigmaPerParticle = sigmaPerParticle;
    // Clamped rather than rejected: the bound is the image the backend
    // allocates (256^3 of r32ui is 64 MB), not a semantic limit.
    densityRepr_.resolution = std::max(8u, std::min(256u, resolution));
    densityRepr_.enabled    = true;
}

void ParticleField::setBillboardRepr(const Color& colorHot, const Color& colorCool,
                                     float intensity, float sizeScale) {

    if (!(intensity >= 0.f)) {
        throw std::invalid_argument(
                "ParticleField::setBillboardRepr: intensity must be >= 0 (it is the HDR "
                "radiance scale on both colours)");
    }
    if (!(sizeScale > 0.f)) {
        throw std::invalid_argument(
                "ParticleField::setBillboardRepr: sizeScale must be > 0 (it multiplies the "
                "particle's own world radius)");
    }
    billboardRepr_.colorHot  = colorHot;
    billboardRepr_.colorCool = colorCool;
    billboardRepr_.intensity = intensity;
    billboardRepr_.sizeScale = sizeScale;
    billboardRepr_.enabled   = true;
}

void ParticleField::setOrientations(const float* quatXyzw, std::uint32_t n) {

    if (!config_.orientations) {
        throw std::invalid_argument(
                "ParticleField::setOrientations: Config::orientations was not set, so no "
                "orientation buffer exists (it is fixed at create, like capacity)");
    }
    if (n > config_.capacity) n = config_.capacity;
    if (n > 0 && !quatXyzw) {
        throw std::invalid_argument("ParticleField::setOrientations: null source with n > 0");
    }
    ori_.assign(std::size_t(config_.capacity) * 4u, 0);
    for (std::uint32_t i = 0; i < n; ++i) {
        for (int c = 0; c < 4; ++c) {
            const float v = std::max(-1.f, std::min(1.f, quatXyzw[std::size_t(i) * 4u + c]));
            // Round-to-nearest over the 32767 half-range: the same convention
            // unpackSnorm2x16 inverts, so a decoded quaternion is within
            // 1/32767 of the authored one per component. That quantisation is
            // the documented reason a ParticleField capture is not expected to
            // be bit-identical to the InstancedMesh it replaces.
            ori_[std::size_t(i) * 4u + c] =
                    static_cast<std::int16_t>(std::lround(v * 32767.f));
        }
    }
    // Slots past n keep the all-zero quaternion, which decodes to a zero matrix
    // — the same "no pixels" collapse a dead slot gets, and unreachable anyway
    // because instanceCount never exceeds the live count.
    ++oriSerial_;
}

void ParticleField::setAttributes(const float* rgba, std::uint32_t n) {

    if (!config_.attributes) {
        throw std::invalid_argument(
                "ParticleField::setAttributes: Config::attributes was not set, so no "
                "attribute buffer exists (it is fixed at create, like capacity)");
    }
    // The mode split, exactly as submit() enforces it for positions: an interop
    // field's attributes are written device-to-device by the foreign API that
    // imported the renderer's exported buffer, so host bytes here would land in
    // a block nothing reads.
    if (config_.ownership == Ownership::Interop && !hostFallback_) {
        throw std::invalid_argument(
                "ParticleField::setAttributes: this field is Ownership::Interop — its "
                "attributes are written device-to-device through the second handle "
                "VulkanRenderer::enableParticleFieldInterop returns. setAttributes() is "
                "legal here only after the renderer reports hostFallback()");
    }
    if (n > config_.capacity) n = config_.capacity;
    if (n > 0 && !rgba) {
        throw std::invalid_argument("ParticleField::setAttributes: null source with n > 0");
    }
    // Sized to CAPACITY and zero-filled past n: the backend uploads the whole
    // buffer once, and a slot the host never wrote must read as black rather
    // than as whatever the allocator handed us.
    attr_.assign(std::size_t(config_.capacity) * 4u, 0.f);
    if (n > 0) {
        std::memcpy(attr_.data(), rgba, std::size_t(n) * 4u * sizeof(float));
    }
    ++attrSerial_;
}

void ParticleField::setEmitter(const EmitterParams& params) {

    if (config_.ownership != Ownership::Renderer) {
        throw std::invalid_argument(
                "ParticleField::setEmitter: the device emitter only exists for "
                "Ownership::Renderer fields; a HostRing field's positions come from "
                "submit()");
    }
    emitter_ = params;
    // Floors, applied here rather than in the shader for the same reason
    // DensityRepr::tempFalloff is clamped host-side: a division by a period of
    // zero would poison every slot in the field, and the host pays for it once
    // instead of once per particle per frame.
    emitter_.lifetime       = std::max(emitter_.lifetime, 1e-3f);
    emitter_.lifetimeJitter = std::max(0.f, std::min(1.f, emitter_.lifetimeJitter));
    emitter_.dutyCycle      = std::max(1e-3f, std::min(1.f, emitter_.dutyCycle));
    emitter_.driftGrowth    = std::max(0.f, std::min(1.f, emitter_.driftGrowth));
    emitter_.sizeJitter     = std::max(0.f, std::min(1.f, emitter_.sizeJitter));
    emitter_.size           = std::max(emitter_.size, 0.f);
}

void ParticleField::setEmitterTime(float timeSec, float dtSec) {

    if (config_.ownership != Ownership::Renderer) {
        throw std::invalid_argument(
                "ParticleField::setEmitterTime: only an Ownership::Renderer field has an "
                "emitter clock to advance");
    }
    emitTime_ = timeSec;
    // A negative dt would put prevPositions in the FUTURE and reverse every
    // motion vector — the exact defect the plan says numbers will not catch.
    emitDt_ = std::max(dtSec, 0.f);
}

void ParticleField::setFollowCenter(const Vector3& worldCenter) {

    if (config_.ownership != Ownership::Renderer) {
        throw std::invalid_argument(
                "ParticleField::setFollowCenter: only an Ownership::Renderer field has a "
                "device emitter to re-centre");
    }
    // floor(), not round(): floor is monotone and has no tie, so a camera
    // creeping across a lattice line crosses it ONCE. round()'s tie at .5 puts
    // the boundary where float noise can flip it back and forth between two
    // frames, which is a whole box of snow teleporting twice for no motion.
    const float g = emitter_.followSnap;
    if (g > 1e-4f) {
        followCenter_.set(std::floor(worldCenter.x / g) * g,
                          worldCenter.y,// unsnapped: the wrap is lateral only
                          std::floor(worldCenter.z / g) * g);
    } else {
        followCenter_.copy(worldCenter);
    }
}

void ParticleField::setLiveCount(std::uint32_t n) {

    if (n > config_.capacity) n = config_.capacity;
    if (n == liveCount_) return;
    liveCount_ = n;
    ++dataSerial_;
}
