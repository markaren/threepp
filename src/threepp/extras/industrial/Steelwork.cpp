#include "Steelwork.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <map>
#include <mutex>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    // Noise that repeats after `across` cells along x and `up` along y.
    float tiled(float x, float y, int across, int up, unsigned int seed) {

        const int i = static_cast<int>(std::floor(x)), j = static_cast<int>(std::floor(y));
        const float fx = noise::smooth(x - static_cast<float>(i)), fy = noise::smooth(y - static_cast<float>(j));
        const auto at = [&](int a, int b) { return noise::hash2((a % across + across) % across, (b % up + up) % up, seed); };
        return noise::lerp(noise::lerp(at(i, j), at(i + 1, j), fx), noise::lerp(at(i, j + 1), at(i + 1, j + 1), fx), fy);
    }

    float ramp(float from, float to, float x) { return noise::smooth(std::clamp((x - from) / (to - from), 0.f, 1.f)); }

    std::shared_ptr<DataTexture> bakePaint(const Color& paint) {

        using namespace industrial::build;
        constexpr int wide = 2048, high = 512;
        constexpr float texel = kPaintLong / wide;// metres
        struct Line {
            float x, y, half, width, turn, strength;
            bool rubber;
        };
        math::Rng rng(41);
        std::vector<Line> lines;
        for (int i = 0; i < 260; ++i) {
            Line l{};
            l.rubber = i % 3 == 0;
            l.y = rng.nextFloat(0.f, kPaintHigh);
            const bool foot = l.y < kPaintSplit && rng.nextFloat() < 0.75f;
            l.x = rng.nextFloat(0.f, foot ? 1.f : kPaintLong);
            if (foot) l.x *= rng.nextFloat(0.3f, 1.25f);
            l.half = l.rubber ? rng.nextFloat(0.03f, 0.16f) : rng.nextFloat(0.008f, 0.075f);
            l.width = l.rubber ? rng.nextFloat(0.004f, 0.016f) : rng.nextFloat(0.0007f, 0.0016f);
            // Along the steel or across it, as the pallets and the forks go.
            l.turn = rng.nextFloat() < 0.6f ? 0.f : 0.5f * math::PI;
            l.turn += rng.nextFloatSpread(0.7f);
            l.strength = l.rubber ? rng.nextFloat(0.15f, 0.5f) : rng.nextFloat(0.25f, 0.8f);
            lines.push_back(l);
        }

        std::vector<unsigned char> px(static_cast<std::size_t>(wide) * high * 4, 255);
        ThreadPool::shared().parallelFor(0, high, [&](int j) {
            std::vector<float> scratched(wide, 0.f), rubbed(wide, 0.f);
            const float y = (static_cast<float>(j) + 0.5f) * texel;
            for (const auto& l : lines) {
                const float c = std::cos(l.turn), s = std::sin(l.turn);
                const float reach = std::abs(c) * l.half + std::abs(s) * l.width + texel, rise = std::abs(s) * l.half + std::abs(c) * l.width + texel;
                for (const float up : {-kPaintHigh, 0.f, kPaintHigh}) {
                    const float dy = y + up - l.y;
                    if (std::abs(dy) > rise) continue;
                    for (int i = static_cast<int>((l.x - reach) / texel); i <= static_cast<int>((l.x + reach) / texel) + 1; ++i) {
                        const float dx = (static_cast<float>(i) + 0.5f) * texel - l.x;
                        const float along = (dx * c + dy * s) / l.half, across = std::abs(dy * c - dx * s);
                        if (std::abs(along) >= 1.f) continue;
                        const float ends = 1.f - along * along;
                        auto& to = (l.rubber ? rubbed : scratched)[static_cast<std::size_t>((i % wide + wide) % wide)];
                        if (l.rubber) {
                            const float streak = tiled((dx * c + dy * s) * 40.f + l.x * 90.f, (dy * c - dx * s) * 900.f, 1 << 12, 1 << 12, 77);
                            to = std::max(to, l.strength * ends * ramp(1.f, 0.35f, across / l.width) * ramp(0.2f, 0.75f, streak));
                        } else {
                            to = std::max(to, l.strength * ends * std::clamp((l.width - across) / texel + 0.5f, 0.f, 1.f));
                        }
                    }
                }
            }
            for (int i = 0; i < wide; ++i) {
                const float x = (static_cast<float>(i) + 0.5f) * texel;
                const auto cloud = [&](float cell, unsigned int seed) {
                    const int across = static_cast<int>(std::lround(kPaintLong / cell)), up = static_cast<int>(std::lround(kPaintHigh / cell));
                    return tiled(x / kPaintLong * static_cast<float>(across), y / kPaintHigh * static_cast<float>(up), across, up, seed);
                };
                // How hard this part is used.
                const float foot = y < kPaintSplit ? 0.2f + 0.8f * ramp(1.3f, 0.35f, x) * ramp(0.f, 0.05f, x) : 0.5f;
                const float where = ramp(0.45f, 0.8f, 0.6f * cloud(0.135f, 1) + 0.4f * cloud(0.045f, 2));
                const float grain = 0.55f * cloud(0.0225f, 3) + 0.28f * cloud(0.009f, 4) + 0.17f * cloud(0.0045f, 5);
                const float limit = 0.99f - 0.27f * foot * (0.25f + 0.75f * where);
                const float chip = ramp(limit, limit + 0.02f, grain), deep = ramp(limit + 0.05f, limit + 0.09f, grain);

                const float tone = 1.f + 0.07f * (cloud(0.225f, 6) - 0.5f) + 0.05f * (cloud(0.045f, 7) - 0.5f);
                const float dust = 0.05f * ramp(0.35f, 0.9f, cloud(0.135f, 8)), fine = noise::hash2(i, j, 9);
                const auto put = [&](float base, float dusty, float primer, float steel) {
                    float v = base * tone;
                    v += (dusty - v) * dust;
                    v += (0.55f * primer + 0.45f * v - v) * scratched[static_cast<std::size_t>(i)];
                    v += (primer * (0.85f + 0.3f * fine) - v) * chip;
                    v += (steel * (0.7f + 0.6f * fine) - v) * deep;
                    v += (0.022f - v) * rubbed[static_cast<std::size_t>(i)] * (1.f - 0.5f * chip);
                    v = std::clamp(v, 0.f, 1.f);
                    return noise::toByte(v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f);
                };
                auto* p = &px[(static_cast<std::size_t>(j) * wide + static_cast<std::size_t>(i)) * 4];
                p[0] = put(paint.r, 0.36f, 0.30f, 0.15f);
                p[1] = put(paint.g, 0.34f, 0.30f, 0.105f);
                p[2] = put(paint.b, 0.30f, 0.29f, 0.075f);
            }
        });
        auto t = DataTexture::create(ImageData{std::move(px)}, wide, high);
        texgen::finishTexture(t, true, true, 8);
        return t;
    }

}// namespace

std::shared_ptr<DataTexture> industrial::build::zincTexture() {

    static std::mutex mutex;
    static std::weak_ptr<DataTexture> made;
    const std::lock_guard lock(mutex);
    if (auto t = made.lock()) return t;

    constexpr int size = 256, cells = 20;
    math::Rng rng(5);
    std::vector<Vector3> seeds;// place in the cell, and shade
    for (int i = 0; i < cells * cells; ++i) {
        const float x = rng.nextFloat(), y = rng.nextFloat();
        seeds.emplace_back(x, y, rng.nextFloat());
    }
    const auto cloud = texgen::noiseLattice(rng, 5);
    std::vector<unsigned char> px(static_cast<std::size_t>(size) * size * 4);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / size, v = (static_cast<float>(y) + 0.5f) / size;
            const float fu = u * cells, fv = v * cells;
            const int iu = static_cast<int>(fu), iv = static_cast<int>(fv);
            float nearest = 1e9f, shade = 0.f;
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    const auto& s = seeds[static_cast<std::size_t>((iv + j + cells) % cells) * cells + (iu + i + cells) % cells];
                    const float dx = static_cast<float>(iu + i) + s.x - fu, dy = static_cast<float>(iv + j) + s.y - fv;
                    const float d = dx * dx + dy * dy;
                    if (d < nearest) {
                        nearest = d;
                        shade = s.z;
                    }
                }
            }
            const float value = 0.86f + 0.09f * shade + 0.05f * texgen::sampleLattice(cloud, 5, u, v);
            auto* p = &px[(static_cast<std::size_t>(y) * size + x) * 4];
            p[0] = p[1] = p[2] = noise::toByte(value);
            p[3] = 255;
        }
    }
    auto t = DataTexture::create(ImageData{std::move(px)}, size, size);
    texgen::finishTexture(t, true, true, 4);
    made = t;
    return t;
}

std::shared_ptr<MeshStandardMaterial> build::finish(const char* name, const Color& colour, float roughness, float metalness) {

    auto m = MeshStandardMaterial::create();
    m->name = name;
    m->color = colour;
    m->roughness = roughness;
    m->metalness = metalness;
    m->vertexColors = true;
    return m;
}

std::shared_ptr<MeshStandardMaterial> build::wornPaint(const char* name, const Color& colour, float roughness) {

    static std::mutex mutex;
    static std::map<unsigned int, std::weak_ptr<DataTexture>> made;// one for each colour in use
    const std::lock_guard lock(mutex);
    std::erase_if(made, [](const auto& each) { return each.second.expired(); });
    auto& kept = made[colour.getHex()];
    auto t = kept.lock();
    if (!t) kept = t = bakePaint(colour);
    auto m = finish(name, Color(1.f, 1.f, 1.f), roughness);
    m->map = t;
    return m;
}

std::shared_ptr<MeshStandardMaterial> build::galvanised(const Color& colour) {

    auto m = finish("galvanised steel", colour, 0.5f, 0.35f);
    m->map = zincTexture();
    return m;
}

void build::addSolid(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material) {

    if (b.empty()) return;
    auto mesh = Mesh::create(b.build(), material);
    mesh->name = name;
    mesh->castShadow = mesh->receiveShadow = true;
    to.add(mesh);
}

void build::addMany(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material, const std::vector<Matrix4>& where) {

    if (b.empty() || where.empty()) return;
    auto mesh = InstancedMesh::create(b.build(), material, where.size());
    mesh->name = name;
    for (std::size_t i = 0; i < where.size(); ++i) mesh->setMatrixAt(i, where[i]);
    mesh->instanceMatrix()->needsUpdate();
    mesh->computeBoundingSphere();
    mesh->castShadow = mesh->receiveShadow = true;
    to.add(mesh);
}

void build::anchor(SolidBuilder& b, const Vector3& at, float across) {

    b.prism(at, across, across * 0.16f, 20, true);
    b.prism({at.x, at.y + across * 0.16f, at.z}, across * 0.8f, across * 0.62f, 6);
    b.prism({at.x, at.y + across * 0.78f, at.z}, across * 0.42f, across * 0.45f, 12, true);
}

void build::hexBolt(SolidBuilder& b, const Vector3& at, float across) {

    const Matrix4 was = b.frame;
    Matrix4 m, turn;
    m.makeTranslation(at.x, at.y, at.z);
    b.frame.multiply(m.multiply(turn.makeRotationX(math::PI * 0.5f)));
    b.prism({0, 0, 0}, across, across * 0.16f, 16, true);
    b.prism({0, across * 0.16f, 0}, across * 0.8f, across * 0.62f, 6);
    b.frame = was;
}

std::vector<Vector3> build::rounded(const std::vector<Vector3>& points, float bend, int steps) {

    std::vector<Vector3> out{points.front()};
    for (std::size_t i = 1; i + 1 < points.size(); ++i) {
        const float before = points[i].distanceTo(points[i - 1]), after = points[i].distanceTo(points[i + 1]);
        const Vector3 a = (points[i] - points[i - 1]) / std::max(before, 1e-6f), b = (points[i + 1] - points[i]) / std::max(after, 1e-6f);
        const float turn = std::acos(std::clamp(a.dot(b), -1.f, 1.f));
        if (turn < 1e-3f || turn > 3.1f) {
            out.push_back(points[i]);
            continue;
        }
        const float slope = std::tan(turn * 0.5f), r = std::min(bend, 0.45f * std::min(before, after) / slope), cut = r * slope;
        const Vector3 in = (b - a * a.dot(b)).normalize();// from the arc's start to its centre
        const Vector3 centre = points[i] - a * cut + in * r;
        for (int k = 0; k <= steps; ++k) {
            const float t = turn * static_cast<float>(k) / static_cast<float>(steps);
            out.push_back(centre - in * (r * std::cos(t)) + a * (r * std::sin(t)));
        }
    }
    out.push_back(points.back());
    return out;
}

std::vector<Vector2> build::tidied(const std::vector<Vector2>& path, bool closed, std::vector<int>* became) {

    std::vector<Vector2> out;
    std::vector<int> now;
    for (const auto& p : path) {
        if (out.empty() || p.distanceTo(out.back()) >= 0.05f) out.push_back(p);
        now.push_back(static_cast<int>(out.size()) - 1);
    }
    while (closed && out.size() > 1 && out.front().distanceTo(out.back()) < 0.05f) out.pop_back();
    for (auto& i : now) {
        if (i >= static_cast<int>(out.size())) i = 0;
    }
    if (became) *became = std::move(now);
    return out;
}

std::vector<build::Leg> build::sidesOf(const std::vector<Vector2>& path, bool closed) {

    std::vector<Leg> out;
    const std::size_t n = path.size();
    for (std::size_t i = 0; i + (closed && n > 2 ? 0 : 1) < n; ++i) {
        Leg s;
        s.from = path[i];
        s.to = path[(i + 1) % n];
        s.length = s.from.distanceTo(s.to);
        s.way.set((s.to.x - s.from.x) / s.length, (s.to.y - s.from.y) / s.length);
        s.front.set(-s.way.y, s.way.x);
        out.push_back(s);
    }
    return out;
}
