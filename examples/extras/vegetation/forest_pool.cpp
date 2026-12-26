// A calm pool in a forest stream, seen with the lens at the waterline: the autumn wood above, and under it the bed of
// round stones and sunken leaves with the sun's net on it. A dipper (fauna::Dipper) stands on the mossy stone,
// dives in, swims by and goes about on the bottom.
//
// Everything in it is made by the generators under extras, from seeds, as in forest_patch. The water is a River
// (objects/River.hpp), let in over a riffle at the back. The picture this is made for is the path-traced one: only there is
// the lens a dome port, half in the water and half out of it.
//
//   forest_pool --shot out.png [--pathtrace SAMPLES] [--size W H] [--cam x y z] [--target x y z] [--fov degrees]
//               [--sun ELEVATION AZIMUTH] [--exposure E] [--ripples STRENGTH] [--inflow M3/S] [--no-dome] [--no-dof] [--bare]
//
//               [--focus METRES] [--no-bird] [--at SECONDS]
//               [--film FOLDER [--pathtrace SAMPLES] [--seconds S] [--from N] [--every N]]
//
// Heights are over the water of the pool, which stands at y = 0. --bare leaves out the wood and the litter. --at says
// how long the bird has been at it. --film writes a picture for each 1/30 s from then on, or for every Nth from the one on
// that --from says: as it runs live, or path traced with --pathtrace, with what moves blurred over 0.4 of that time.

#include "renderer_factory.hpp"

#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/extras/fauna/Dipper.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/ForestLitter.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/objects/Sky.hpp"
#include "threepp/threepp.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    constexpr float kMidZ = -1.8f; // the middle of what is laid piece by piece ...
    constexpr float kPatch = 5.6f; // ... and half its side (m)
    constexpr float kWood = 78.f;  // how far the trees go
    constexpr float kDeep = 0.50f; // the pool (m)

    float ramp(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }
    float noiseAt(float x, float z, unsigned int seed, int octaves = 3) { return noise::fbm(x + 256.f, z + 256.f, 4096, seed, octaves); }

    // How far out from the middle of the pool, 1 at its shore.
    float outOf(float x, float z) {
        const float dx = (x - 0.05f) / 2.15f, dz = (z + 1.55f) / 2.55f, r = std::hypot(dx, dz);
        return r * (1.f + 0.34f * (noiseAt(0.75f * x, 0.75f * z, 81, 2) - 0.5f));
    }
    // The stream that runs into it, back and to the right: how far x is from its middle there.
    float streamX(float z) { return 1.15f - 0.35f * (z + 4.f) + 0.18f * std::sin(1.1f * z); }

    // The ground without what lies on it.
    float groundAt(float x, float z) {
        const float away = std::hypot(x, z - kMidZ);
        float land = 0.20f + 0.34f * (noiseAt(0.42f * x, 0.42f * z, 11) - 0.5f) + 0.10f * (noiseAt(1.7f * x, 1.7f * z, 12) - 0.5f) + 0.022f * (noiseAt(8.f * x, 8.f * z, 13) - 0.5f);
        land += 0.30f * ramp(1.4f, 4.6f, -x) + 0.34f * ramp(-3.6f, -7.5f, z);
        land += 3.2f * ramp(7.f, 45.f, away) * (noiseAt(0.045f * x, 0.045f * z, 14) - 0.38f);
        land = std::max(land, 0.07f);
        const float bed = -kDeep + 0.10f * (noiseAt(1.1f * x, 1.1f * z, 15, 2) - 0.5f) + 0.05f * (noiseAt(3.1f * x, 3.1f * z, 16, 2) - 0.5f);
        // A shelf under water, then a low cut bank.
        const float out = outOf(x, z);
        float h = std::lerp(bed, -0.10f, ramp(0.50f, 0.94f, out));
        h = std::lerp(h, land, ramp(0.93f, 1.10f, out));
        // The bed of the stream, a hand deep, and a sill where it falls into the pool.
        if (z < -3.2f) {
            const float side = std::abs(x - streamX(z)) / (0.42f + 0.10f * std::sin(2.3f * z)), run = 0.055f + 0.075f * std::max(0.f, -4.05f - z) + 0.03f * (noiseAt(4.f * x, 4.f * z, 17, 2) - 0.5f);
            const float channel = std::lerp(run, h, ramp(0.55f, 1.35f, side));
            h = std::lerp(h, std::min(h, channel), ramp(-3.6f, -4.0f, z));
        }
        return h;
    }
    Vector3 groundNormal(float x, float z, float e = 0.05f) {
        return Vector3{groundAt(x - e, z) - groundAt(x + e, z), 2.f * e, groundAt(x, z - e) - groundAt(x, z + e)}.normalize();
    }
    // Under water, or where it is wetted: 0 dry .. 1.
    float wetAt(float x, float z) {
        const float shore = ramp(1.06f, 0.97f, outOf(x, z));
        const float stream = z < -3.4f ? ramp(1.25f, 0.8f, std::abs(x - streamX(z)) / 0.45f) : 0.f;
        return std::max(shore, stream);
    }

    // A square of ground about the middle with a cell of `cell` metres, less a square hole.
    // Of all of it, or only of what is dry (0) or wet (1).
    std::shared_ptr<BufferGeometry> groundMesh(float half, float cell, float hole, float tile, int wetOnly = -1) {
        const int n = static_cast<int>(std::ceil(2.f * half / cell));
        const float step = 2.f * half / static_cast<float>(n);
        std::vector<float> position, normal, uv, color;
        std::vector<unsigned int> index;
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                const float x = static_cast<float>(i) * step - half, dz = static_cast<float>(j) * step - half, z = dz + kMidZ;
                const float under = hole > 0.f && std::max(std::abs(x), std::abs(dz)) < hole + 0.5f * cell ? 0.03f : 0.f;
                position.insert(position.end(), {x, groundAt(x, z) - under, z});
                const Vector3 up = groundNormal(x, z, std::max(0.5f * step, 0.02f));
                normal.insert(normal.end(), {up.x, up.y, up.z});
                uv.insert(uv.end(), {x / tile, z / tile});
                const float tone = 0.80f + 0.45f * noiseAt(0.31f * x, 0.31f * z, 21);
                Vector3 c{tone, tone, tone};
                const float silt = 0.55f + 0.9f * noiseAt(1.3f * x, 1.3f * z, 23) * (0.7f + 0.6f * noiseAt(21.f * x, 21.f * z, 24, 2));
                if (wetOnly == 1) {
                    // Sand, and in the hollows the mud that settles out of the water, but not where the dipper feeds: its feet
                    // would not show. The map halves it (sandMaps).
                    const float mud = 0.85f * ramp(0.12f, 0.42f, std::hypot(x + 0.21f, z + 0.68f)) * ramp(0.44f, 0.66f, 0.7f * noiseAt(1.9f * x + 5.f, 1.9f * z, 25, 3) + 0.3f * noiseAt(9.f * x, 9.f * z, 26, 2));
                    c = Vector3{std::lerp(0.460f, 0.175f, mud), std::lerp(0.370f, 0.138f, mud), std::lerp(0.240f, 0.082f, mud)} * silt;
                }
                else c.multiplyScalar(1.f - 0.5f * ramp(1.25f, 1.02f, outOf(x, z)));// damp by the water
                color.insert(color.end(), {c.x, c.y, c.z});
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const float x = (static_cast<float>(i) + 0.5f) * step - half, z = (static_cast<float>(j) + 0.5f) * step - half;
                if (std::max(std::abs(x), std::abs(z)) < hole - step) continue;
                if (wetOnly >= 0 && (wetAt(x, z + kMidZ) > 0.35f ? 1 : 0) != wetOnly) continue;
                const unsigned int a = static_cast<unsigned int>(j * (n + 1) + i), b = a + static_cast<unsigned int>(n + 1);
                index.insert(index.end(), {a, b, a + 1, a + 1, b, b + 1});
            }
        }
        auto g = BufferGeometry::create();
        g->setIndex(index);
        g->setAttribute("position", FloatBufferAttribute::create(position, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setAttribute("color", FloatBufferAttribute::create(color, 3));
        return g;
    }

    // Upright on the ground, turned any way, leaning a little with the slope.
    Matrix4 standing(float x, float y, float z, float yaw, float scale, float lean = 0.5f) {
        const Vector3 n = groundNormal(x, z);
        Quaternion tilt, turn;
        tilt.setFromUnitVectors({0.f, 1.f, 0.f}, Vector3{lean * n.x, 1.f, lean * n.z}.normalize());
        turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
        Matrix4 m;
        m.compose({x, y, z}, tilt.multiply(turn), {scale, scale, scale});
        return m;
    }

    // Ripples of still water, in the channels of the river's own map (its foam is kept): smooth waves of a few lengths and
    // none finer, so that the sun is gathered into lines on the bed. The river lays the map down twice, at the tile and at
    // 0.31 of it: with waves of a quarter to a ninth of a 2 m tile, those are swells of 22-50 cm and ripples of 7-15 cm.
    void calmRipples(Texture& map) {
        struct Wave {
            float kx, kz, height, phase;
        };
        math::Rng dice(77u);
        std::vector<Wave> waves;
        float steep = 0.f;
        while (waves.size() < 26) {
            const float kx = std::round(dice.nextFloat(-9.f, 9.f)), kz = std::round(dice.nextFloat(-9.f, 9.f)), k = std::hypot(kx, kz), phase = dice.nextFloat(0.f, math::TWO_PI);
            if (k < 4.f || k > 9.f) continue;
            waves.push_back({kx, kz, 1.f / (k * k), phase});
            steep += 0.5f / (k * k);
        }
        const float scale = 0.42f / std::sqrt(0.5f * steep);// the slope's root mean square along each axis
        auto& texels = map.image().data();
        const int n = static_cast<int>(map.image().width());
        const auto byte = [](float v) { return static_cast<unsigned char>(std::lround(255.f * std::clamp(v, 0.f, 1.f))); };
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                float sx = 0.f, sz = 0.f, h = 0.f;
                for (const Wave& w : waves) {
                    const float a = math::TWO_PI * (w.kx * static_cast<float>(i) + w.kz * static_cast<float>(j)) / static_cast<float>(n) + w.phase;
                    sx += w.height * w.kx * std::sin(a), sz += w.height * w.kz * std::sin(a), h += w.height * std::cos(a);
                }
                auto* t = &texels[4 * static_cast<size_t>(j * n + i)];
                t[0] = byte(0.5f + 0.5f * scale * sx), t[1] = byte(0.5f + 0.5f * scale * sz), t[2] = byte(0.5f + 2.f * h);
            }
        }
        map.needsUpdate();
    }

    // What lies on the bed: grains of sand and grit, and in between them the dark mud of old leaves. A square of kSand metres
    // that repeats; its colour is a share of the ground's own, a half where it is that.
    constexpr float kSand = 0.6f;
    std::pair<std::shared_ptr<Texture>, std::shared_ptr<Texture>> sandMaps() {
        constexpr int n = 1536;
        constexpr float mm = static_cast<float>(n) / (1000.f * kSand);
        math::Rng dice(53u);
        std::vector<float> height(static_cast<size_t>(n) * n, 0.f);
        std::vector<Vector3> tone(height.size());
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const float fine = dice.nextFloat(0.30f, 0.46f);
                tone[static_cast<size_t>(j) * n + i] = Vector3{0.92f, 0.86f, 0.76f} * fine;
            }
        }
        for (int k = 0; k < 150000; ++k) {
            const float t = dice.nextFloat(), radius = std::lerp(0.35f, 2.1f, t * t * t * t) * mm, cx = dice.nextFloat(0.f, n), cz = dice.nextFloat(0.f, n);
            const float slim = dice.nextFloat(0.6f, 1.f), a = dice.nextFloat(0.f, 3.14f), ca = std::cos(a), sa = std::sin(a), kind = dice.nextFloat(), light = dice.nextFloat(0.75f, 1.3f);
            const Vector3 c = (kind < 0.50f ? Vector3{0.60f, 0.56f, 0.50f} : kind < 0.68f ? Vector3{0.78f, 0.76f, 0.74f} : kind < 0.80f ? Vector3{0.62f, 0.42f, 0.28f} : kind < 0.93f ? Vector3{0.24f, 0.23f, 0.23f} : Vector3{0.20f, 0.13f, 0.07f}) * light;
            const int reach = static_cast<int>(std::ceil(radius));
            for (int j = -reach; j <= reach; ++j) {
                for (int i = -reach; i <= reach; ++i) {
                    const float x = (ca * static_cast<float>(i) + sa * static_cast<float>(j)) / radius, z = (ca * static_cast<float>(j) - sa * static_cast<float>(i)) / (radius * slim), d = x * x + z * z;
                    if (d > 1.f) continue;
                    const size_t at = static_cast<size_t>(((static_cast<int>(cz) + j) % n + n) % n) * n + static_cast<size_t>(((static_cast<int>(cx) + i) % n + n) % n);
                    const float h = radius * 0.8f * std::sqrt(1.f - d);
                    if (h > height[at]) height[at] = h, tone[at] = c * (0.80f + 0.20f * (1.f - d));
                }
            }
        }
        std::vector<unsigned char> color(height.size() * 4), normal(height.size() * 4);
        const auto byte = [](float v) { return static_cast<unsigned char>(std::lround(255.f * std::clamp(v, 0.f, 1.f))); };
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const auto h = [&](int x, int z) { return height[static_cast<size_t>((z + n) % n) * n + static_cast<size_t>((x + n) % n)]; };
                const Vector3 up = Vector3{h(i - 1, j) - h(i + 1, j), h(i, j - 1) - h(i, j + 1), 3.2f}.normalize();
                const size_t at = static_cast<size_t>(j) * n + i;
                for (int c = 0; c < 3; ++c) color[4 * at + c] = byte(std::pow(tone[at][c], 1.f / 2.2f));
                normal[4 * at] = byte(0.5f + 0.5f * up.x), normal[4 * at + 1] = byte(0.5f + 0.5f * up.y), normal[4 * at + 2] = byte(0.5f + 0.5f * up.z);
                color[4 * at + 3] = normal[4 * at + 3] = 255;
            }
        }
        const auto make = [&](std::vector<unsigned char>&& px, bool seen) {
            std::shared_ptr<Texture> t = DataTexture::create(ImageData{std::move(px)}, n, n);
            t->wrapS = t->wrapT = TextureWrapping::Repeat;
            t->magFilter = Filter::Linear, t->minFilter = Filter::LinearMipmapLinear;
            t->generateMipmaps = true, t->anisotropy = 8;
            if (seen) t->colorSpace = ColorSpace::sRGB;
            t->needsUpdate();
            return t;
        };
        auto seen = make(std::move(color), true), felt = make(std::move(normal), false);
        return {seen, felt};
    }

    // What grows on a stone that has lain in the water: a brown film with olive in it, in blotches, worn through here and there.
    void overgrow(Texture& map, int seed) {
        auto& px = map.image().data();
        const int n = static_cast<int>(map.image().width()), rows = static_cast<int>(map.image().height());
        for (int j = 0; j < rows; ++j) {
            for (int i = 0; i < n; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(n), v = static_cast<float>(j) / static_cast<float>(rows);
                const float film = ramp(0.40f, 0.62f, 0.62f * noiseAt(7.f * u, 7.f * v, seed, 3) + 0.38f * noiseAt(34.f * u, 34.f * v, seed + 1, 2));
                const float olive = noiseAt(4.f * u, 4.f * v, seed + 2, 2), speck = 0.72f + 0.56f * noiseAt(150.f * u, 150.f * v, seed + 3);
                const float on = 0.06f + 0.62f * film;
                const Vector3 grown = Vector3{std::lerp(104.f, 86.f, olive), std::lerp(80.f, 79.f, olive), std::lerp(52.f, 42.f, olive)} * speck;
                auto* t = &px[4 * (static_cast<size_t>(j) * n + i)];
                for (int c = 0; c < 3; ++c) t[c] = static_cast<unsigned char>(std::clamp(std::lerp(static_cast<float>(t[c]), grown[c], on), 0.f, 255.f));
            }
        }
        map.needsUpdate();
    }

    // The film's camera: at the waterline as in the still, down through the surface with the bird, round after it as it passes,
    // and by its side on the bottom.
    struct Follow {
        struct Key {
            float t;
            Vector3 at;
        };
        static inline const std::vector<Key> way{{0.f, {0.f, 0.005f, 0.f}}, {2.3f, {0.f, 0.005f, -0.05f}}, {3.4f, {-0.01f, 0.005f, -0.17f}}, {4.35f, {0.f, 0.001f, -0.27f}}, {5.1f, {0.02f, -0.095f, -0.25f}}, {5.8f, {0.035f, -0.155f, -0.16f}}, {6.6f, {0.04f, -0.170f, -0.07f}}, {7.8f, {0.04f, -0.225f, -0.13f}}, {9.0f, {0.045f, -0.330f, -0.29f}}, {10.5f, {0.040f, -0.365f, -0.36f}}, {12.5f, {0.030f, -0.372f, -0.375f}}, {16.f, {-0.010f, -0.376f, -0.400f}}};
        float t = 0.f, lens = 64.f;
        Vector3 looks, speed, bird;
        bool known = false;

        static Vector3 at(float t) {
            size_t i = 0;
            while (i + 2 < way.size() && t > way[i + 1].t) ++i;
            const auto slope = [](size_t k) { return k == 0 || k + 1 == way.size() ? Vector3() : (way[k + 1].at - way[k - 1].at) * (1.f / (way[k + 1].t - way[k - 1].t)); };
            const float h = way[i + 1].t - way[i].t, u = std::clamp((t - way[i].t) / h, 0.f, 1.f), u2 = u * u, u3 = u2 * u;
            return way[i].at * (2.f * u3 - 3.f * u2 + 1.f) + slope(i) * (h * (u3 - 2.f * u2 + u)) + way[i + 1].at * (3.f * u2 - 2.f * u3) + slope(i + 1) * (h * (u3 - u2));
        }
        void update(PerspectiveCamera& camera, const Vector3& start, const Vector3& now, float dt) {
            if (dt <= 0.f) return;
            if (!known) known = true, bird = now, looks = start;
            t += dt;
            // It looks a little ahead of the bird, by as much as it lags.
            const Vector3 v = (now - bird) * (1.f / dt);
            bird = now;
            constexpr float quick = 7.f;
            const Vector3 goal = start.clone().lerp(now + v * 0.24f + Vector3(0.f, 0.012f, 0.f), ramp(2.5f, 4.2f, t));
            speed += ((goal - looks) * (quick * quick) - speed * (2.f * quick)) * dt;
            looks += speed * dt;
            camera.position.copy(at(t));
            camera.lookAt(looks);
            camera.fov = std::lerp(lens, 42.f, ramp(4.0f, 9.5f, t));
            camera.updateProjectionMatrix();
            camera.updateMatrixWorld(true);
        }
    };

    // One kind of thing in `seeds` shapes, each at its levels.
    class Kinds: public Group {

    public:
        using Make = std::function<std::shared_ptr<BufferGeometry>(int seed, int level)>;
        Kinds(int seeds, const Make& make, const std::array<float, 3>& from, const std::shared_ptr<Material>& material, const std::vector<ScatterField::Place>& places) {
            std::vector<std::vector<ScatterField::Place>> of(static_cast<size_t>(seeds));
            for (size_t i = 0; i < places.size(); ++i) of[i % of.size()].push_back(places[i]);
            for (int s = 0; s < seeds; ++s) {
                if (of[static_cast<size_t>(s)].empty()) continue;
                std::vector<ScatterField::Level> levels;
                for (int l = 0; l < 4; ++l) levels.push_back({make(s, l), l == 0 ? 0.f : from[static_cast<size_t>(l - 1)]});
                fields_.push_back(std::make_shared<ScatterField>(levels, material, of[static_cast<size_t>(s)]));
                add(fields_.back());
            }
        }
        void update(const Vector3& camera, bool compact) {
            for (const auto& f : fields_) f->update(camera, compact);
        }

    private:
        std::vector<std::shared_ptr<ScatterField>> fields_;
    };

    // What the bird throws up where it goes in, and the air it takes down in its feathers: that streams off it behind, rolled
    // up by the wings, and rises.
    class Splash: public Group {

    public:
        Splash() {
            auto water = MeshPhysicalMaterial::create();
            water->transmission = 1.f, water->ior = 1.33f, water->roughness = 0.f;
            auto silver = MeshPhysicalMaterial::create();// under water light hardly gets into a bubble: it is a mirror
            silver->color = Color(0.92f, 0.95f, 0.95f), silver->metalness = 1.f, silver->roughness = 0.10f;
            auto foam = MeshPhysicalMaterial::create();// the finest are so many that they are white, and bright against the light
            foam->color = Color(0.98f, 0.98f, 0.97f), foam->roughness = 0.35f, foam->translucency = 0.6f;
            const auto ball = IcosahedronGeometry::create(1.f, 2);
            for (auto& [kind, material, count] : std::vector<std::tuple<Kind*, std::shared_ptr<Material>, int>>{{&drops_, water, 500}, {&spray_, foam, 2600}, {&bubbles_, silver, 4000}, {&fine_, foam, 30000}}) {
                kind->mesh = InstancedMesh::create(ball, material, static_cast<size_t>(count));
                kind->mesh->frustumCulled = false;
                kind->all.resize(static_cast<size_t>(count));
                add(kind->mesh);
            }
            show();
        }
        void update(const fauna::Dipper& bird, float dt) {
            const Vector3 at = bird.joint(fauna::DipperRig::Trunk);
            const Vector3 v = dt > 0.f && known_ ? (at - was_) * (1.f / dt) : Vector3();
            if (known_ && bird.swimming()) {
                if (was_.y > 0.02f && at.y <= 0.02f) {
                    air_ = 1.f, due_ += 6500.f;// the hollow it leaves breaks up at once
                    throws_ = kThrows;
                }
                if (throws_ > 0.f) {
                    // A crown about where it goes in, leaning the way it goes, its water the slower the later.
                    const Vector3 ahead = Vector3(v.x, 0.f, v.z).normalize();
                    const float strong = throws_ / kThrows;
                    for (thrown_ += 2600.f / kThrows * dt; thrown_ > 1.f; thrown_ -= 1.f) {
                        const float a = dice_.nextFloat(0.f, math::TWO_PI), t = dice_.nextFloat(), high = dice_.nextFloat(), out = dice_.nextFloat(0.12f, 0.75f) * (0.5f + 0.5f * strong);
                        const bool clear = dice_.nextFloat() < 0.17f;
                        const Vector3 way{std::cos(a), 0.f, std::sin(a)};
                        start(clear ? drops_ : spray_, Vector3(at.x, 0.003f, at.z) + ahead * dice_.nextFloat(-0.01f, 0.06f) + way * 0.035f, way * out + ahead * 0.35f + Vector3(0.f, std::lerp(0.6f, 2.2f, high * high * high) * (0.45f + 0.55f * strong), 0.f), clear ? std::lerp(0.0012f, 0.0042f, t * t * t) : std::lerp(0.0005f, 0.0021f, t * t * t));
                    }
                    throws_ -= dt;
                }
                if (at.y < 0.015f) {
                    air_ *= std::exp(-0.75f * dt);
                    const Vector3 z = v.clone().normalize(), x = Vector3().crossVectors({0.f, 1.f, 0.f}, z).normalize(), y = Vector3().crossVectors(z, x);
                    for (due_ += (6000.f + 9000.f * air_ * air_) * dt; due_ > 1.f; due_ -= 1.f) {
                        const float t = dice_.nextFloat(), side = dice_.nextFloat() < 0.5f ? -1.f : 1.f;
                        const bool burst = air_ > 0.98f, fine = dice_.nextFloat() < (burst ? 0.75f : 0.95f);
                        // From its back and flanks, or off the wings, whose eddies turn against each other.
                        const float wide = burst ? 1.7f : 1.f, out = side * wide * (fine ? dice_.nextFloat(0.012f, 0.045f) : dice_.nextFloat(0.f, 0.022f)), up = wide * dice_.nextFloat(-0.012f, 0.030f);
                        Bit& b = start(fine ? fine_ : bubbles_, was_ + (at - was_) * dice_.nextFloat() + x * out + y * up - z * dice_.nextFloat(0.045f, burst ? 0.15f : 0.10f), v * dice_.nextFloat(-0.10f, 0.35f), fine ? std::lerp(0.0003f, burst ? 0.0026f : 0.0012f, t * t * t) : std::lerp(0.0005f, burst ? 0.0050f : 0.0021f, t * t * t));
                        b.axis = z * (side * dice_.nextFloat(5.f, 10.f)), b.middle = x * (side * 0.030f) + y * 0.008f, b.from = x * out + y * up;
                    }
                }
            }
            was_ = at, known_ = true;
            for (Kind* kind : {&drops_, &spray_}) {
                for (Bit& b : kind->all) {
                    if (b.size <= 0.f) continue;
                    b.v.y -= 9.81f * dt;
                    b.v *= 1.f - std::min(1.f, 0.0012f / b.size * dt);// the finest are soon held up by the air
                    b.at += b.v * dt;
                    if (b.at.y < 0.f) b.size = 0.f;
                }
            }
            for (Kind* kind : {&bubbles_, &fine_}) {
                for (Bit& b : kind->all) {
                    if (b.size <= 0.f) continue;
                    b.age += dt;
                    if (kind == &fine_ && b.age > 1.6f) b.size -= 0.0005f * dt;// they dissolve
                    // The larger the faster up; an eddy dies out in half a second.
                    const float rise = std::min(0.24f, 0.015f + 130.f * b.size), wag = 0.25f * rise * std::sin(30.f * b.age + 9000.f * b.size), eddy = std::exp(-2.2f * b.age);
                    const Vector3 arm = b.from - b.middle, turns = Vector3().crossVectors(b.axis, arm) * eddy;
                    b.from += turns * dt;
                    b.v += (Vector3(wag, rise * (1.f - 0.6f * eddy), 0.6f * wag) + turns - b.v) * std::min(1.f, (kind == &fine_ ? 22.f : 9.f) * dt);
                    b.at += b.v * dt;
                    if (b.at.y > -b.size) b.at.y = -b.size, b.up += dt;
                    if (b.up > 0.3f + 900.f * b.size) b.size = 0.f;// the larger stand on the water as foam
                }
            }
            show();
        }

    private:
        struct Bit {
            Vector3 at, v, axis, middle, from;// `axis`: of the eddy it is in, about `middle`; `from` where it is in that
            float size = 0.f, age = 0.f, up = 0.f;
        };
        static constexpr float kThrows = 0.13f;
        struct Kind {
            std::shared_ptr<InstancedMesh> mesh;
            std::vector<Bit> all;
            size_t next = 0;
        } drops_, spray_, bubbles_, fine_;
        float throws_ = 0.f, thrown_ = 0.f;// for how long yet it throws water up (s); what is due of that
        math::Rng dice_{5u};
        Vector3 was_;
        bool known_ = false;
        float air_ = 0.f, due_ = 0.f;

        static Bit& start(Kind& kind, const Vector3& at, const Vector3& v, float size) {
            Bit& b = kind.all[kind.next];
            b = Bit(), b.at = at, b.v = v, b.size = size;
            kind.next = (kind.next + 1) % kind.all.size();
            return b;
        }
        void show() {
            for (Kind* kind : {&drops_, &spray_, &bubbles_, &fine_}) {
                for (size_t i = 0; i < kind->all.size(); ++i) {
                    const Bit& b = kind->all[i];
                    const bool is = b.size > 0.f;
                    const float r = is ? b.size : 1e-4f;
                    Matrix4 m;
                    m.compose(is ? b.at : Vector3(0.f, -3.f, 0.f), Quaternion(), {r, r, r});// out of sight, under the ground
                    kind->mesh->setMatrixAt(i, m);
                }
                kind->mesh->instanceMatrix()->needsUpdate();
            }
        }
    };

}// namespace

int main(int argc, char** argv) {

    std::string shot, film;
    [[maybe_unused]] float when = 0.f, seconds = 10.f;
    [[maybe_unused]] int every = 1, from = 0;
    std::optional<GraphicsAPI> api;
    int width = 1600, height = 900, frames = 60;
    [[maybe_unused]] int samples = 0;
    [[maybe_unused]] bool dome = true, dof = true;
    bool bare = false, withBird = true;
    [[maybe_unused]] float focus = 1.25f;
    float fov = 64.f, sunElevation = 34.f, sunAzimuth = 34.f, exposure = 1.15f, ripples = 3.f, inflow = 0.05f;
    Vector3 cam{0.f, 0.005f, 0.f}, target{-0.06f, -0.03f, -1.5f};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
        if (a == "--shot") shot = next();
        else if (a == "--film") film = next();
        else if (a == "--at") when = number();
        else if (a == "--seconds") seconds = number();
        else if (a == "--from") from = static_cast<int>(number());
        else if (a == "--every") every = std::max(1, static_cast<int>(number()));
        else if (a == "--frames") frames = static_cast<int>(number());
        else if (a == "--pathtrace") samples = static_cast<int>(number());
        else if (a == "--size") width = static_cast<int>(number()), height = static_cast<int>(number());
        else if (a == "--cam") cam.x = number(), cam.y = number(), cam.z = number();
        else if (a == "--target") target.x = number(), target.y = number(), target.z = number();
        else if (a == "--fov") fov = number();
        else if (a == "--sun") sunElevation = number(), sunAzimuth = number();
        else if (a == "--exposure") exposure = number();
        else if (a == "--ripples") ripples = number();
        else if (a == "--inflow") inflow = number();
        else if (a == "--no-dome") dome = false;
        else if (a == "--no-dof") dof = false;
        else if (a == "--bare") bare = true;
        else if (a == "--no-bird") withBird = false;
        else if (a == "--focus") focus = number();
        else if (a == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (a == "--gl") api = GraphicsAPI::OpenGL;
    }
    if (!film.empty() && shot.empty()) shot = film + "/live.png", std::filesystem::create_directories(film);
    const auto began = std::chrono::steady_clock::now();
    const auto said = [&](const std::string& what) {
        std::cout << what << ", " << std::chrono::duration<float>(std::chrono::steady_clock::now() - began).count() << " s" << std::endl;
    };

    Canvas canvas("Forest pool", {{"size", WindowSize{width, height}}, {"vsync", false}, {"headless", !shot.empty()}});
    auto renderer = createRenderer(canvas, api);
#ifdef THREEPP_WITH_VULKAN
    auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get());
#else
    void* vk = nullptr;
#endif
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;
    renderer->toneMapping = ToneMapping::AgX;
    renderer->toneMappingExposure = exposure;

    Scene scene;

    // ---- the light: a low sun ahead and to the right, and the sky it makes ----
    const float up = math::degToRad(sunElevation), round = math::degToRad(sunAzimuth);
    const Vector3 toSun{std::cos(up) * std::sin(round), std::sin(up), -std::cos(up) * std::cos(round)};
    auto sky = Sky::create();
    sky->scale.setScalar(4000.f);
    auto& air = sky->materialAs<ShaderMaterial>()->uniforms;
    air.at("turbidity").value<float>() = 6.f;
    air.at("rayleigh").value<float>() = 1.6f;
    air.at("mieCoefficient").value<float>() = 0.005f;
    air.at("mieDirectionalG").value<float>() = 0.8f;
    air.at("sunPosition").value<Vector3>().copy(toSun);
    scene.add(sky);
    auto sun = DirectionalLight::create(Color(1.f, 0.80f, 0.58f), 17.f);
    sun->position.copy(toSun * 60.f);
    sun->castShadow = true;
    {
        auto* box = sun->shadow->camera->as<OrthographicCamera>();
        box->left = box->bottom = -14.f;
        box->right = box->top = 14.f;
        box->nearPlane = 1.f;
        box->farPlane = 160.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0004f;
    }
    scene.add(sun);
    if (!vk) scene.add(HemisphereLight::create(Color(0.80f, 0.86f, 1.f), Color(0.42f, 0.28f, 0.15f), 2.6f));
    scene.fog = FogExp2(Color(0.80f, 0.74f, 0.60f), 0.0065f);

    math::Rng dice(20261225u);
    const auto anywhere = [&](float half) { return std::pair{dice.nextFloat(-half, half), kMidZ + dice.nextFloat(-half, half)}; };
    LitterBed bed({-kPatch - 0.3f, kMidZ - kPatch - 0.3f}, {kPatch + 0.3f, kMidZ + kPatch + 0.3f}, groundAt, 0.01f);
    const auto inPatch = [](float x, float z, float room = 0.f) { return std::max(std::abs(x), std::abs(z - kMidZ)) < kPatch + room; };

    // ---- the stones that stand: the bird's, those of the shore and those of the riffle ----
    struct Stone {
        float x, z, size, yaw, top;// top: of it, over the water
        std::uint64_t seed;
        terrain::RockLook look;
        terrain::RockShape shape = terrain::RockShape::Boulder;
    };
    using Look = terrain::RockLook;
    std::vector<Object3D*> inWater;      // those the stream runs round
    std::vector<std::function<void()>> pool;// those of the pool, which stand among its pebbles: they come into the bed after them
    std::vector<std::pair<std::shared_ptr<BufferGeometry>, Matrix4>> drowned;// the mossy ones of the pool
    std::vector<Vector3> keep;           // x, z and how much room those keep from the cobbles
    const std::vector<Stone> stones{
                 Stone{-0.60f, -1.50f, 1.22f, 0.6f, 0.25f, 9, Look::Mossy},// where the bird lands
                 Stone{0.62f, -2.35f, 0.66f, 2.2f, -0.05f, 14, Look::Weathered}, Stone{-1.75f, -2.85f, 0.95f, 1.1f, 0.34f, 4, Look::Mossy},
                 Stone{1.72f, -1.65f, 0.85f, 3.9f, 0.20f, 12, Look::Mossy}, Stone{-2.05f, -0.95f, 0.70f, 0.2f, 0.26f, 31, Look::Weathered},
                 Stone{0.25f, -3.80f, 0.55f, 2.9f, 0.09f, 22, Look::Mossy}, Stone{2.05f, -3.70f, 0.85f, 5.1f, 0.44f, 17, Look::Mossy},
                 Stone{-0.75f, -4.20f, 0.75f, 0.9f, 0.36f, 27, Look::Mossy}, Stone{1.42f, -4.20f, 0.30f, 0.9f, 0.17f, 41, Look::Weathered, terrain::RockShape::Cobble},
                 Stone{0.92f, -4.35f, 0.34f, 4.0f, 0.20f, 43, Look::Weathered, terrain::RockShape::Cobble}, Stone{0.66f, -0.72f, 0.26f, 1.7f, -0.30f, 45, Look::Weathered}};
    std::vector<std::future<terrain::Rock>> hewn;
    for (const Stone& s : stones) {
        terrain::RockParams p;
        p.seed = s.seed;
        p.size = s.size;
        p.shape = s.shape;
        p.dress(s.look);
        p.wear = 0.85f;
        p.textureSize = s.seed == 9 ? 4096 : 2048;// the bird's is seen from close by
        if (s.seed == 45) p.wear = 0.75f, p.coarseness = 0.55f, p.lichen = 0.f;
        hewn.push_back(std::async(std::launch::async, [p] {
            auto rock = terrain::makeRock(p);
            if (p.seed == 45) overgrow(*rock.material->map, 390);
            return rock;
        }));
    }
    for (size_t i = 0; i < stones.size(); ++i) {
        const Stone& s = stones[i];
        const auto rock = hewn[i].get();
        auto mesh = Mesh::create(rock.levels[0], rock.material);
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->position.set(s.x, 0.f, s.z);
        mesh->rotation.y = s.yaw;
        mesh->updateMatrixWorld(true);
        Box3 box = Box3().setFromObject(*mesh);
        mesh->position.y += s.top - box.max().y;
        mesh->updateMatrixWorld(true);
        box.setFromObject(*mesh);
        std::cout << "stone at " << s.x << ", " << s.z << ": foot " << box.min().y - groundAt(s.x, s.z) << " over the bed" << std::endl;
        const auto shape = rock.levels[std::min<size_t>(1, rock.levels.size() - 1)];
        scene.add(mesh);
        // The water stands still about the pool's stones and may as well run on inside them: cut out round one that
        // overhangs, its edge would hang down as a curtain.
        if (s.z > -3.4f) {
            pool.emplace_back([&bed, shape, mesh] { bed.settle(*shape, *mesh->matrixWorld); });
            keep.emplace_back(s.x, s.z, 0.45f * s.size);
            if (s.look == Look::Mossy) drowned.emplace_back(rock.levels[std::min<size_t>(1, rock.levels.size() - 1)], *mesh->matrixWorld);
        } else {
            bed.settle(*shape, *mesh->matrixWorld);
            inWater.push_back(mesh.get());
        }
    }

    // ---- the water ----
    River::Site site;
    site.x0 = -3.2f, site.z0 = -7.4f, site.width = 6.6f, site.length = 9.2f;
    site.cellSize = 0.03f;
    site.bed = [](float x, float z) { return groundAt(x, z); };
    site.obstacles = inWater;
    site.level = [](float x, float z) { return outOf(x, z) < 1.04f && z > -4.3f ? 0.f : -1e9f; };
    site.freeboard = 0.12f;
    const float head = -7.0f;
    site.inflows = {{streamX(head) - 0.25f, head - 0.2f, streamX(head) + 0.25f, head + 0.2f, inflow}};
    site.outflows = {{-1.4f, 0.55f, 1.4f, 1.2f, 0.f}};
    auto river = River::create(site);
    {
        auto* m = river->material()->as<MeshPhysicalMaterial>();
        m->flow = ripples;
        m->flowTile = 2.f;
        calmRipples(*m->normalMap);
        m->roughness = 0.02f;
    }
    river->settle(25.f);
    scene.add(river);
    said("stones and water");

    std::vector<std::shared_ptr<Kinds>> kinds;

    // ---- the bed: stones of every size, packed against each other and sunk in between ----
    {
        // Broken and worn, not all round: what a small stream moves has not been rolled far.
        struct Cut {
            terrain::RockShape shape;
            terrain::Stone stone;
            float wear;
        };
        using Shape = terrain::RockShape;
        using Of = terrain::Stone;
        const std::vector<Cut> cuts{{Shape::Boulder, Of::Gneiss, 0.75f}, {Shape::Boulder, Of::Basalt, 0.80f}, {Shape::Boulder, Of::Basalt, 0.85f}, {Shape::Boulder, Of::Gneiss, 0.65f},
                                    {Shape::Cobble, Of::Sandstone, 0.70f}, {Shape::Cobble, Of::Gneiss, 0.80f}, {Shape::Boulder, Of::Sandstone, 0.90f}, {Shape::Cobble, Of::Basalt, 0.85f},
                                    {Shape::Cobble, Of::Gneiss, 0.55f}, {Shape::Boulder, Of::Basalt, 0.70f}, {Shape::Boulder, Of::Sandstone, 0.75f}, {Shape::Boulder, Of::Gneiss, 0.90f}};
        constexpr float kSize = 0.16f;
        std::vector<std::future<terrain::Rock>> cut;
        for (size_t k = 0; k < cuts.size(); ++k) {
            cut.push_back(std::async(std::launch::async, [k, c = cuts[k]] {
                terrain::RockParams p;
                p.shape = c.shape, p.stone = c.stone, p.wear = c.wear;
                p.seed = 170u + static_cast<unsigned>(k);
                p.size = kSize;
                p.moss = 0.f, p.lichen = 0.f, p.weathering = 0.35f, p.coarseness = 0.35f;
                p.textureSize = 1024;
                auto rock = terrain::makeRock(p);
                if (rock.material->map) overgrow(*rock.material->map, 300 + 10 * static_cast<int>(k));
                // Down between the others it is black with silt.
                for (const auto& level : rock.levels) {
                    const auto& at = level->getAttribute<float>("position")->array();
                    std::vector<float> shade;
                    shade.reserve(at.size());
                    for (size_t i = 0; i + 2 < at.size(); i += 3) {
                        const float v = std::lerp(0.22f, 1.f, ramp(-0.10f, 0.55f, at[i + 1] / rock.max.y));
                        shade.insert(shade.end(), {v, v, 0.96f * v});
                    }
                    level->setAttribute("color", FloatBufferAttribute::create(shade, 3));
                }
                rock.material->vertexColors = true;
                return rock;
            }));
        }
        std::vector<terrain::Rock> rocks;
        for (auto& c : cut) rocks.push_back(c.get());
        std::vector<std::array<std::vector<ScatterField::Place>, 3>> places(rocks.size());// by size: a pebble needs no fine mesh
        math::Rng own(4711u);// its own dice, so that the wood round it stays as it is
        const std::array<Vector3, 7> hues{Vector3{0.92f, 0.95f, 1.00f}, {0.50f, 0.52f, 0.56f}, {0.96f, 0.68f, 0.54f}, {0.74f, 0.82f, 0.62f}, {1.15f, 0.94f, 0.62f}, {1.75f, 1.70f, 1.60f}, {0.72f, 0.56f, 0.50f}};
        const auto lay = [&](int count, float least, float most, float share, float sunk, float over) {
            for (int i = 0; i < count; ++i) {
                const float x = own.nextFloat(-2.8f, 2.8f), z = own.nextFloat(-5.6f, 1.6f);
                const float chance = own.nextFloat(), t = own.nextFloat(), yaw = own.nextFloat(0.f, 6.28f), tone = own.nextFloat(0.55f, 1.25f), deep = own.nextFloat(0.6f, 1.4f), pick = own.nextFloat(), wide = own.nextFloat(0.80f, 1.25f), tall = own.nextFloat(0.75f, 1.2f);
                const auto k = static_cast<size_t>(own.nextInt(0, static_cast<int>(rocks.size()) - 1));
                const float size = std::lerp(least, most, t * t);
                // Sand only shows where the water is slack, and where the dipper feeds.
                const float slack = std::max(ramp(0.60f, 0.70f, noiseAt(1.1f * x, 1.1f * z, 91, 2)), ramp(0.20f, 0.13f, std::hypot(x + 0.21f, z + 0.68f)));
                if (chance > share * wetAt(x, z) * (1.f - (size > 0.03f ? 0.97f : 0.55f) * slack)) continue;
                if (std::hypot(x - cam.x, z - cam.z) < 0.10f + 0.4f * size || bed.height(x, z) - bed.depth(x, z) - groundAt(x, z) > over * size) continue;
                if (size > 0.05f && std::any_of(keep.begin(), keep.end(), [&](const Vector3& k) { return std::hypot(k.x - x, k.y - z) < k.z + 0.3f * size; })) continue;
                LitterBed::Piece p;
                p.x = x, p.z = z, p.yaw = yaw;
                p.scale = size / kSize;
                p.size = {0.8f * kSize, 0.7f * kSize};
                p.loft = 0.f;
                p.steepest = 1.2f;
                auto at = bed.drop(p);
                if (!at) continue;
                at->scale({wide, tall, 1.f / wide});
                at->elements[13] -= sunk * deep * size;
                if (size > 0.022f) bed.settle(*rocks[k].levels.back(), *at);
                const Vector3& hue = hues[pick < 0.30f ? 0 : pick < 0.50f ? 1 : pick < 0.63f ? 2 : pick < 0.77f ? 3 : pick < 0.90f ? 4 : pick < 0.93f ? 5 : 6];
                places[k][size > 0.075f ? 0 : size > 0.028f ? 1 : 2].push_back({*at, Color(tone * hue.x, tone * hue.y, tone * hue.z)});
            }
        };
        lay(700, 0.14f, 0.30f, 0.60f, 0.10f, 0.10f);
        lay(5000, 0.07f, 0.16f, 0.85f, 0.08f, 0.16f);
        lay(30000, 0.032f, 0.08f, 0.95f, 0.05f, 0.35f);
        lay(110000, 0.012f, 0.036f, 1.f, 0.03f, 1.2f);
        lay(110000, 0.006f, 0.016f, 1.f, 0.f, 2.0f);
        for (const auto& settle : pool) settle();
        for (int i = 0; i < 104900; ++i) {// what this once took from the common dice
            for (int k = 0; k < 7; ++k) (void) dice.nextFloat();
            (void) dice.nextInt(0, 9);
        }
        size_t all = 0;
        for (size_t k = 0; k < rocks.size(); ++k) {
            const auto& levels = rocks[k].levels;
            const auto plain = thinGeometry(*levels.back(), 0.03f * kSize);// drawn where that is half a pixel
            for (size_t coarse = 0; coarse < places[k].size(); ++coarse) {
                if (places[k][coarse].empty()) continue;
                all += places[k][coarse].size();
                auto field = std::make_shared<Kinds>(1, [&](int, int l) { return static_cast<size_t>(l) + coarse > 2 ? plain : levels[std::min(static_cast<size_t>(l) + coarse, levels.size() - 1)]; }, std::array<float, 3>{0.9f, 2.2f, 4.f}, rocks[k].material, places[k][coarse]);
                scene.add(field);
                kinds.push_back(field);
            }
        }
        said("bed, " + std::to_string(all) + " stones");
    }

    // ---- the dipper, at the water's edge of the mossy stone, where that is flattest on the sunny side ----
    std::optional<Vector3> perch;
    std::shared_ptr<fauna::Dipper> dipper;
    std::shared_ptr<Splash> splash;
    constexpr float kFacing = 1.25f;// toward the open water, its breast to the sun
    if (withBird) {
        float best = -1e9f;
        for (float x = -1.05f; x < 0.05f; x += 0.01f) {
            for (float z = -1.95f; z < -0.9f; z += 0.01f) {
                const float y = bed.height(x, z);
                if (y < 0.06f) continue;
                float uneven = 0.f;
                for (int k = 0; k < 8; ++k) uneven = std::max(uneven, std::abs(bed.height(x + 0.028f * std::cos(0.7854f * static_cast<float>(k)), z + 0.028f * std::sin(0.7854f * static_cast<float>(k))) - y));
                const float good = 0.5f * x + 0.5f * z - 9.f * std::max(0.f, uneven - 0.006f);
                if (good > best) best = good, perch = Vector3(x, y, z);
            }
        }
        fauna::DipperParams p;
        p.headYaw = -0.30f, p.headPitch = 0.04f;
        // It goes on what lies there now: the leaves come later, and none of them where it stands.
        dipper = std::make_shared<fauna::Dipper>(p, [now = bed](const Vector3& q) { return 0.8f * (q.y - now.height(q.x, q.z)); });
        dipper->water(0.f);
        dipper->place(*perch, {std::sin(kFacing), 0.f, std::cos(kFacing)});
        scene.add(dipper);
        splash = std::make_shared<Splash>();
        scene.add(splash);
        const Vector3 n = Vector3(bed.height(perch->x - 0.03f, perch->z) - bed.height(perch->x + 0.03f, perch->z), 0.06f, bed.height(perch->x, perch->z - 0.03f) - bed.height(perch->x, perch->z + 0.03f)).normalize();
        std::cout << "dipper at " << perch->x << ", " << perch->y << ", " << perch->z << ", the stone's slope there " << math::radToDeg(std::acos(n.y)) << " degrees" << std::endl;
    }
    const auto dive = [&] {
        using fauna::Dipper;
        const auto low = [&](float x, float z) { return Vector3(x, bed.height(x, z), z); };
        dipper->act(Dipper::Act::Stand, 2.6f)
                .swim({{-0.06f, 0.00f, -1.38f}, {0.14f, -0.15f, -1.12f}, {0.17f, -0.19f, -0.80f}, {0.06f, -0.165f, -0.50f}, {-0.14f, -0.150f, -0.37f}, {-0.38f, -0.20f, -0.46f}, {-0.49f, -0.30f, -0.65f}, low(-0.33f, -0.77f)}, true)
                .act(Dipper::Act::Stand, 0.3f)
                .walk({low(-0.25f, -0.72f), low(-0.19f, -0.66f)}, 0.12f)
                .act(Dipper::Act::Peer, 6.f);
    };
    if (dipper) dive();
    // What would lie under its feet is kept out of sight, not left out: so all the rest stays as it is without the bird.
    const auto underfoot = [&](float x, float z, float room) { return perch && std::hypot(x - perch->x, z - perch->z) < room; };

    // ---- the trees, each kind grown while the rest is laid out ----
    struct Species {
        int preset;
        unsigned int seed;
        float autumn;
    };
    const std::vector<Species> species{{2, 404u, 0.50f}, {2, 606u, 0.62f}, {1, 303u, 0.f}, {1, 505u, 0.f}, {0, 101u, 0.45f}, {5, 1u, 0.40f}, {5, 3u, 0.55f}};
    std::vector<std::future<std::vector<TreeLevel>>> grown;
    std::vector<std::vector<Matrix4>> at(species.size());
    std::vector<Vector3> taken;// x, z and how much room it keeps
    if (!bare) {
        for (const Species& s : species) {
            grown.push_back(std::async(std::launch::async, [s] {
                TreeParams p;
                applyPreset(s.preset, p);
                p.seed = s.seed;
                applyAutumn(s.preset, p, s.autumn);
                if (s.preset == 0) p.barkColor = {0.46f, 0.41f, 0.34f};// weathered
                TreeLodOptions close;
                if (s.preset != 5) close.closeBark = 7.f;
                return buildTreeLevels(p, makeTreeSkin(p, 1024), close);
            }));
        }
    }
    const auto put = [&](size_t kind, float x, float z, float size, float room) {
        for (const Vector3& t : taken) {
            if (std::hypot(t.x - x, t.y - z) < 0.5f * (t.z + room)) return false;
        }
        taken.emplace_back(x, z, room);
        Matrix4 m = standing(x, groundAt(x, z) - 0.02f, z, dice.nextFloat(0.f, 6.28f), size, 0.f);
        followSlope(m, (groundAt(x + 0.5f, z) - groundAt(x - 0.5f, z)), (groundAt(x, z + 0.5f) - groundAt(x, z - 0.5f)));
        at[kind].push_back(m);
        return true;
    };
    // An old oak's bark is no one brown: crusts of grey lichen, more to one side, and green algae low down and in its lee.
    const auto age = [](BufferGeometry& trunk) {
        auto* color = trunk.getAttribute<float>("color");
        if (!color) return;
        const auto& at = trunk.getAttribute<float>("position")->array();
        auto& c = color->array();
        const auto step = static_cast<size_t>(color->itemSize());
        for (size_t i = 0; 3 * i + 2 < at.size(); ++i) {
            const float x = at[3 * i], y = at[3 * i + 1], z = at[3 * i + 2], u = x + 0.6f * z, v = 0.55f * y + 0.4f * x - 0.5f * z;
            const float broad = noiseAt(2.6f * u, 2.6f * v, 111), fine = noiseAt(17.f * u, 17.f * v, 112);
            const float crust = 0.85f * ramp(0.50f, 0.62f, 0.60f * broad + 0.40f * fine + 0.05f * std::clamp(2.f * x, -1.f, 1.f));
            const float algae = 0.80f * ramp(0.46f, 0.64f, 0.65f * noiseAt(1.9f * u + 31.f, 1.4f * v, 113) + 0.35f * noiseAt(11.f * u, 11.f * v, 114, 2) + 0.16f * ramp(1.6f, 0.f, y));
            const float tone = 0.82f + 0.36f * noiseAt(5.f * u + 9.f, 2.f * v, 115);
            const Vector3 t = Vector3{1.f, 1.f, 1.f}.lerp(Vector3{0.74f, 0.98f, 0.52f}, algae).lerp(Vector3{1.55f, 1.68f, 1.72f}, crust) * tone;
            c[step * i] *= t.x, c[step * i + 1] *= t.y, c[step * i + 2] *= t.z;
        }
    };
    std::vector<std::vector<TreeLevel>> levelsOf(species.size());
    const auto levels = [&](size_t kind) -> const std::vector<TreeLevel>& {
        if (levelsOf[kind].empty()) {
            levelsOf[kind] = grown[kind].get();
            if (kind == 4) for (auto& l : levelsOf[kind]) age(*l.trunk);
        }
        return levelsOf[kind];
    };
    if (!bare) {
        put(4, -2.35f, -5.3f, 1.05f, 3.2f);// the old oak over the far bank
        put(0, 0.10f, -7.6f, 1.25f, 3.f);
        put(1, -0.9f, -9.6f, 1.35f, 3.f);
        put(2, 6.9f, -6.6f, 1.55f, 3.f);
        for (size_t kind = 0; kind < at.size(); ++kind) {
            for (const Matrix4& m : at[kind]) {
                if (inPatch(m.elements[12], m.elements[14], 1.f)) bed.settle(*levels(kind)[1].trunk, m, 0.8f);
            }
        }
        said("the trees by it");
    }

    const auto raised = [&](float x, float z) { return bed.height(x, z) - bed.depth(x, z) - groundAt(x, z); };
    const auto mossy = [&](float x, float z) { return ramp(0.46f, 0.58f, noiseAt(0.75f * x, 0.75f * z, 31) + 0.05f * noiseAt(4.f * x, 4.f * z, 32) + 0.16f * ramp(1.7f, 1.05f, outOf(x, z))); };
    // What stands farther than `far` from where the lens goes never has the finest level: nothing changes as it passes.
    const auto grow = [&](WildPlant plant, int seeds, const std::vector<ScatterField::Place>& places, float far = 1e9f) {
        const auto material = makeWildPlantMaterial(plant);
        std::array<std::vector<ScatterField::Place>, 2> lots;
        for (const auto& p : places) lots[std::hypot(p.at.elements[12] - cam.x, p.at.elements[14] - cam.z + 0.2f) > far].push_back(p);
        for (int less = 0; less < 2; ++less) {
            const auto& lot = lots[static_cast<size_t>(less)];
            if (lot.empty()) continue;
            auto from = wildPlantDistances(plant);
            from[0] = std::max(from[0], 4.f);
            if (less) from = {from[1], from[2], 1e9f};
            auto k = std::make_shared<Kinds>(seeds, [plant, less](int s, int l) { return makeWildPlant(plant, s, std::min(l + less, 3)); }, from, material, lot);
            scene.add(k);
            kinds.push_back(k);
        }
    };

    // Moss: over the stones down to a finger above the water, and in cushions on the bank. It is never one green: yellow where
    // it gets light, dark in the damp, rusty where it dried out last summer.
    const auto mossColor = [](float x, float z, float tone, float own) {
        const float dry = ramp(0.50f, 0.66f, 0.65f * noiseAt(2.6f * x + 3.f, 2.6f * z, 101) + 0.35f * noiseAt(13.f * x, 13.f * z, 102, 2) + 0.16f * (own - 0.5f));
        const float gold = ramp(0.42f, 0.62f, 0.7f * noiseAt(1.6f * x + 21.f, 1.6f * z, 103) + 0.3f * noiseAt(9.f * x, 9.f * z, 104, 2) + 0.12f * (0.5f - own));
        const Vector3 green = Vector3{0.52f, 0.66f, 0.62f}.lerp(Vector3{1.18f, 1.02f, 0.70f}, gold), c = Vector3(green).lerp(Vector3{1.15f, 0.62f, 0.46f}, 0.85f * dry) * tone;
        return Color(c.x, c.y, c.z);
    };
    if (!bare) {
        std::vector<ScatterField::Place> places;
        for (int i = 0; i < 46000; ++i) {
            const auto [x, z] = anywhere(kPatch);
            const float over = raised(x, z), chance = dice.nextFloat(), scale = dice.nextFloat(0.70f, 1.15f), yaw = dice.nextFloat(0.f, 6.28f), tone = dice.nextFloat(0.80f, 1.25f), y = bed.height(x, z);
            if (y < 0.035f + 0.03f * noiseAt(5.f * x, 5.f * z, 36)) continue;
            const Vector3 n = bed.normal(x, z);
            const bool on = over > 0.05f;
            const float share = on ? 0.95f * ramp(0.55f, 0.85f, n.y) * ramp(0.34f, 0.50f, noiseAt(1.9f * x, 1.9f * z, 35)) : 0.62f * mossy(x, z) * (1.f - wetAt(x, z));
            if (chance > share) continue;
            bool lies = true;
            for (int k = 0; k < 6 && lies; ++k) {
                const float a = 1.0472f * static_cast<float>(k), dx = 0.06f * std::cos(a), dz = 0.06f * std::sin(a);
                lies = bed.height(x + dx, z + dz) > y - (n.x * dx + n.z * dz) / std::max(n.y, 0.3f) - 0.08f;
            }
            if (!lies) continue;
            Quaternion tilt, turn;
            tilt.setFromUnitVectors({0.f, 1.f, 0.f}, n);
            turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
            const float s = (on ? 0.70f : 1.20f) * scale, tall = on ? 0.80f : 1.15f;
            auto& p = places.emplace_back();
            p.at.compose({x, y - 0.006f, z}, tilt.multiply(turn), {s, tall * s, s});
            p.color = mossColor(x, z, tone, chance / share);
            if (underfoot(x, z, 0.036f)) p.at.elements[13] -= 3.f;
        }
        std::cout << "moss " << places.size() << std::endl;
        grow(WildPlant::FeatherMoss, 8, places, 1.6f);
    }

    // Under water it is another moss, dark and long, combed by the current: on the stones' sides, thinning out downward.
    if (!bare) {
        math::Rng own(77u);
        std::vector<ScatterField::Place> places;
        for (const auto& [shape, at] : drowned) {
            const auto& p = shape->getAttribute<float>("position")->array();
            const auto& index = shape->getIndex()->array();
            const auto corner = [&](size_t i) { return Vector3(p[3 * index[i]], p[3 * index[i] + 1], p[3 * index[i] + 2]).applyMatrix4(at); };
            for (size_t i = 0; i + 2 < index.size(); i += 3) {
                const Vector3 a = corner(i), b = corner(i + 1), c = corner(i + 2);
                if (std::min({a.y, b.y, c.y}) > 0.f || b.y < -0.42f) continue;
                Vector3 n = Vector3().crossVectors(b - a, c - a);
                const float area = 0.5f * n.length(), much = 5200.f * area;
                if (area <= 0.f) continue;
                n.normalize();
                for (int k = 0, m = static_cast<int>(much) + (own.nextFloat() < much - std::floor(much) ? 1 : 0); k < m; ++k) {
                    float u = own.nextFloat(), v = own.nextFloat();
                    if (u + v > 1.f) u = 1.f - u, v = 1.f - v;
                    const Vector3 q = a + (b - a) * u + (c - a) * v;
                    const float chance = own.nextFloat(), yaw = own.nextFloat(0.f, 6.28f), scale = own.nextFloat(0.55f, 1.05f), tone = own.nextFloat(0.6f, 1.25f), long_ = own.nextFloat(0.8f, 1.6f), brown = own.nextFloat();
                    const float patch = noiseAt(3.1f * (q.x + 0.7f * q.y), 3.1f * (q.z - 0.7f * q.y), 37) + 0.10f * (noiseAt(19.f * (q.x + q.y), 19.f * q.z, 38, 2) - 0.5f);
                    if (q.y > -0.03f || n.y < -0.25f || chance > ramp(-0.40f, -0.10f, q.y) * ramp(0.50f, 0.60f, patch)) continue;
                    Quaternion tilt, turn;
                    tilt.setFromUnitVectors({0.f, 1.f, 0.f}, Vector3(n.x + 0.10f, n.y - 0.15f, n.z + 0.55f).normalize());
                    turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
                    auto& place = places.emplace_back();
                    place.at.compose(q - n * 0.004f, tilt.multiply(turn), {scale, long_ * scale, scale});
                    place.color = Color(tone * std::lerp(0.42f, 0.70f, brown), tone * std::lerp(0.46f, 0.44f, brown), tone * std::lerp(0.38f, 0.40f, brown));
                }
            }
        }
        std::cout << "moss under water " << places.size() << std::endl;
        grow(WildPlant::FeatherMoss, 8, places, 1.1f);

        // And up the foot of the old oak, higher between its roots, in tongues.
        places.clear();
        const auto& wood = *levels(4)[1].trunk;
        const auto& p = wood.getAttribute<float>("position")->array();
        const auto& index = wood.getIndex()->array();
        for (const Matrix4& at_ : at[4]) {
            if (!inPatch(at_.elements[12], at_.elements[14], 1.f)) continue;
            const auto corner = [&](size_t i) { return Vector3(p[3 * index[i]], p[3 * index[i] + 1], p[3 * index[i] + 2]).applyMatrix4(at_); };
            for (size_t i = 0; i + 2 < index.size(); i += 3) {
                const Vector3 a = corner(i);
                if (a.y > at_.elements[13] + 1.3f || std::hypot(a.x - at_.elements[12], a.z - at_.elements[14]) > 1.6f) continue;
                const Vector3 b = corner(i + 1), c = corner(i + 2);
                Vector3 n = Vector3().crossVectors(b - a, c - a);
                const float area = 0.5f * n.length(), much = 1500.f * area;
                if (area <= 0.f) continue;
                n.normalize();
                for (int k = 0, m = static_cast<int>(much) + (own.nextFloat() < much - std::floor(much) ? 1 : 0); k < m; ++k) {
                    float u = own.nextFloat(), v = own.nextFloat();
                    if (u + v > 1.f) u = 1.f - u, v = 1.f - v;
                    const Vector3 q = a + (b - a) * u + (c - a) * v;
                    const float chance = own.nextFloat(), yaw = own.nextFloat(0.f, 6.28f), scale = own.nextFloat(0.50f, 0.90f), tone = own.nextFloat(0.70f, 1.15f);
                    const float high = q.y - groundAt(q.x, q.z), tongue = noiseAt(4.f * (q.x + 0.6f * q.z), 1.6f * q.y + 2.f * q.x, 116);
                    if (high < -0.02f || chance > ramp(0.10f + 1.5f * (tongue - 0.30f), -0.05f + 0.9f * (tongue - 0.30f), high)) continue;
                    Quaternion tilt, turn;
                    tilt.setFromUnitVectors({0.f, 1.f, 0.f}, Vector3(n.x, n.y + 0.35f, n.z).normalize());
                    turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
                    auto& place = places.emplace_back();
                    place.at.compose(q - n * 0.004f, tilt.multiply(turn), {scale, 0.7f * scale, scale});
                    place.color = mossColor(q.x + q.y, q.z, tone, chance);
                }
            }
        }
        std::cout << "moss up the oak " << places.size() << std::endl;
        grow(WildPlant::FeatherMoss, 6, places, 0.f);
    }

    // ---- the litter: on the ground the oldest first, sunken in the pool, and afloat on it ----
    std::map<Litter, std::vector<ScatterField::Place>> lying;
    const auto fall = [&](Litter kind, int count, float youngest, float oldest, float loft, float inPool) {
        const bool leaves = isLeaf(kind);
        for (int i = 0; i < count; ++i) {
            const auto [x, z] = anywhere(kPatch);
            LitterBed::Piece p;
            p.x = x, p.z = z;
            p.yaw = dice.nextFloat(0.f, 6.28f), p.scale = dice.nextFloat(0.72f, 1.2f);
            p.size = litterSize(kind), p.loft = loft;
            const float chance = dice.nextFloat(), age = dice.nextFloat(youngest, oldest), hue = dice.nextFloat(), stands = dice.nextFloat(), how = dice.nextFloat(0.25f, 1.05f);
            const float wet = wetAt(x, z), stream = z < -3.5f ? wet : 0.f;
            if (leaves && oldest < 0.7f && stands < 0.34f && wet < 0.1f) p.prop = stands < 0.17f ? how : -how;
            float share = leaves ? 0.35f + 0.9f * noiseAt(0.9f * x, 0.9f * z, 41) : 0.8f;
            if (leaves) share *= 1.f - 0.80f * mossy(x, z) * (1.f - wet);
            // Under water they gather in drifts, in the lee of the stones; the stream washes its bed clean.
            share *= std::lerp(1.f, inPool * ramp(0.42f, 0.66f, noiseAt(1.4f * x, 1.4f * z, 43)), wet) * (1.f - stream);
            if (raised(x, z) > 0.05f) share *= wet > 0.5f ? 0.8f : 0.30f;
            if (std::hypot(x - cam.x, z - cam.z) < 0.16f && wet > 0.5f) share = 0.f;
            if (chance > share) continue;
            if (auto m = bed.drop(p)) {
                if (wet > 0.5f && leaves) m->elements[13] += 0.004f;// over the round tops of the pebbles
                Color c = litterColor(kind, age, hue);
                if (wet > 0.5f && leaves) c.multiplyScalar(0.80f);// soaked
                if (underfoot(x, z, 0.075f)) m->elements[13] -= 3.f;
                lying[kind].push_back({*m, c});
            }
        }
    };
    if (!bare) {
        fall(Litter::Crumbs, 21000, 0.f, 1.f, 0.0015f, 0.f);// the water has taken those that fell in it
        fall(Litter::Needles, 9000, 0.f, 1.f, 0.0008f, 0.10f);
        fall(Litter::OakLeaf, 17000, 0.62f, 1.f, 0.0042f, 0.12f);
        fall(Litter::BirchLeaf, 15000, 0.60f, 1.f, 0.0026f, 0.10f);
        fall(Litter::HazelLeaf, 5000, 0.60f, 1.f, 0.0036f, 0.10f);
        fall(Litter::BarkFlake, 1500, 0.f, 1.f, 0.004f, 0.1f);
        fall(Litter::Twig, 1100, 0.f, 1.f, 0.004f, 0.25f);
        fall(Litter::OakLeaf, 9000, 0.20f, 0.66f, 0.0060f, 0.30f);
        fall(Litter::BirchLeaf, 14000, 0.f, 0.55f, 0.0036f, 0.40f);
        fall(Litter::HazelLeaf, 3000, 0.05f, 0.5f, 0.0055f, 0.22f);
        fall(Litter::AspenLeaf, 2600, 0.f, 0.5f, 0.0040f, 0.8f);
        // Afloat: a loose raft along the lee shore, and single ones out on the pool.
        int afloat = 0;
        for (int i = 0; i < 2600; ++i) {
            const auto [x, z] = anywhere(3.2f);
            const float out = outOf(x, z), chance = dice.nextFloat(), yaw = dice.nextFloat(0.f, 6.28f), scale = dice.nextFloat(0.75f, 1.15f), age = dice.nextFloat(0.f, 0.35f), hue = dice.nextFloat(), pick = dice.nextFloat();
            const float raft = ramp(0.78f, 0.95f, out) * ramp(0.50f, 0.62f, noiseAt(0.8f * x + 9.f, 0.8f * z, 44));
            if (out > 0.97f || z < -3.3f || bed.height(x, z) > -0.02f || std::hypot(x - cam.x, z - cam.z) < 0.22f || chance > 0.030f + 0.55f * raft) continue;
            const Litter kind = pick < 0.6f ? Litter::BirchLeaf : pick < 0.85f ? Litter::AspenLeaf : Litter::OakLeaf;
            Matrix4 m;
            m.compose({x, 0.0008f, z}, Quaternion().setFromAxisAngle({0.f, 1.f, 0.f}, yaw), {scale, 0.6f * scale, scale});
            lying[kind].push_back({m, litterColor(kind, age, hue)});
            ++afloat;
        }
        if (perch) {
            // Round the bird a low nap of it, trodden flat where it stands. None over a leaf. Its own dice: the rest stays as it is.
            math::Rng own(9u);
            std::vector<ScatterField::Place> nap;
            for (int i = 0; i < 9200; ++i) {
                const bool tiny = i >= 2200;// close about the feet
                const float a = own.nextFloat(0.f, 6.28f), away = (tiny ? 0.10f : 0.19f) * std::sqrt(own.nextFloat()), x = perch->x + away * std::cos(a), z = perch->z + away * std::sin(a);
                const float yaw = own.nextFloat(0.f, 6.28f), scale = own.nextFloat(0.26f, 0.42f), tone = own.nextFloat(0.75f, 1.15f), chance = own.nextFloat(), y = bed.height(x, z) - bed.depth(x, z);
                const Vector3 n = bed.normal(x, z);
                // Its two feet are 14 mm to a side, their toes from 12 mm behind to 24 before: those hold on to the stone itself.
                const float dx = x - perch->x, dz = z - perch->z, lx = std::cos(kFacing) * dx - std::sin(kFacing) * dz, lz = std::sin(kFacing) * dx + std::cos(kFacing) * dz;
                const float foot = std::hypot(std::abs(lx) - 0.014f, lz - std::clamp(lz, -0.012f, 0.024f));
                if (foot < (tiny ? 0.009f : 0.015f) || (tiny && foot > 0.065f)) continue;
                if (y < 0.075f || n.y < 0.62f || chance > ramp(0.19f, 0.08f, away) * ramp(0.075f, 0.12f, y)) continue;
                const auto near = [&](const ScatterField::Place& p) { return std::hypot(p.at.elements[12] - x, p.at.elements[14] - z) < 0.055f && p.at.elements[13] > 0.f; };
                if (std::any_of(lying.begin(), lying.end(), [&](const auto& of) { return isLeaf(of.first) && std::any_of(of.second.begin(), of.second.end(), near); })) continue;
                Quaternion tilt, turn;
                tilt.setFromUnitVectors({0.f, 1.f, 0.f}, n);
                turn.setFromAxisAngle({0.f, 1.f, 0.f}, yaw);
                auto& p = nap.emplace_back();
                const float small = scale * std::lerp(0.24f, tiny ? 0.55f : 1.f, ramp(0.018f, 0.075f, foot));// a sprig reaches 3 cm: not over the toes
                p.at.compose({x, y - 0.0015f, z}, tilt.multiply(turn), {small, std::lerp(0.06f, 0.24f, ramp(0.02f, 0.09f, foot)), small});
                p.color = Color(tone, tone, tone);
            }
            grow(WildPlant::FeatherMoss, 6, nap, 0.f);// tiny as it is
        }
        size_t pieces = 0;
        math::Rng deal(5u);
        for (int i = 0; i < 41012; ++i) (void) dice.nextFloat();// what this once took from the common dice
        for (auto& [kind, all] : lying) {
            pieces += all.size();
            deal.shuffle(all.begin(), all.end());
            auto k = std::make_shared<Kinds>(isLeaf(kind) ? 16 : 6, [kind = kind](int s, int l) { return makeLitter(kind, s, l); }, litterDistances(kind), makeLitterMaterial(kind), all);
            scene.add(k);
            kinds.push_back(k);
        }
        said("litter, " + std::to_string(pieces) + " pieces, " + std::to_string(afloat) + " afloat");
    }

    // ---- what the water carries: specks that hang in it, going slowly round with it, and crumbs of leaf that have sunk ----
    std::array<std::shared_ptr<InstancedMesh>, 2> hanging;
    {
        math::Rng own(31u);
        const auto flake = IcosahedronGeometry::create(1.f, 0);
        auto matter = MeshStandardMaterial::create();
        matter->roughness = 0.95f;
        std::array<std::vector<std::pair<Matrix4, Color>>, 3> bits;// two lots that hang, and what lies
        const auto add = [&](const Vector3& where, float size, bool lies, float slim = 1.f) {
            Quaternion turn, flat;
            turn.setFromAxisAngle(Vector3(own.nextFloat(-1.f, 1.f), own.nextFloat(-1.f, 1.f), own.nextFloat(-1.f, 1.f) + 0.01f).normalize(), own.nextFloat(0.f, 6.28f));
            flat.setFromAxisAngle({0.f, 1.f, 0.f}, own.nextFloat(0.f, 6.28f));
            if (lies) flat.premultiply(Quaternion().setFromUnitVectors({0.f, 1.f, 0.f}, bed.normal(where.x, where.z)));
            const float tone = own.nextFloat(0.5f, 1.3f);
            auto& [at, color] = bits[lies ? 2 : own.nextFloat() < 0.5f ? 0 : 1].emplace_back();
            at.compose(where, lies ? flat : turn, {size, (lies ? 0.16f : 0.35f * slim) * size, own.nextFloat(0.4f, 0.8f) * slim * size});
            color = lies ? Color(0.110f * tone, 0.068f * tone, 0.034f * tone) : Color(0.60f * tone, 0.50f * tone, 0.34f * tone);
        };
        for (int i = 0; i < 150000; ++i) {
            const float x = own.nextFloat(-2.4f, 2.4f), z = own.nextFloat(-4.f, 0.8f), y = own.nextFloat(-0.55f, -0.004f), t = own.nextFloat();
            if (wetAt(x, z) < 0.9f || y < bed.height(x, z) + 0.004f || Vector3(x - cam.x, y - cam.y, z - cam.z).length() < 0.16f || std::any_of(Follow::way.begin(), Follow::way.end(), [&](const Follow::Key& k) { return (k.at - Vector3(x, y, z)).length() < 0.19f; })) continue;
            // Most are too small to have a shape; one in thirty is a thread, of a root or of algae.
            if (i % 30 == 0) add({x, y, z}, std::lerp(0.0015f, 0.0050f, t * t), false, 0.10f);
            else add({x, y, z}, std::lerp(0.00025f, 0.0016f, t * t * t * t), false);
        }
        for (int i = 0; i < 260000; ++i) {
            const float x = own.nextFloat(-2.6f, 2.6f), z = own.nextFloat(-4.2f, 1.f), chance = own.nextFloat(), t = own.nextFloat();
            if (wetAt(x, z) < 0.9f || bed.height(x, z) > -0.03f || chance > 0.16f + 0.84f * ramp(0.44f, 0.62f, noiseAt(1.4f * x, 1.4f * z, 43))) continue;// where the leaves drift
            const bool stone = bed.height(x, z) - groundAt(x, z) > 0.03f;// there only what is fine stays, and close against it
            if (stone && bed.normal(x, z).y < 0.75f) continue;
            add({x, bed.height(x, z) + (stone ? 0.f : 0.0006f), z}, std::lerp(0.0008f, stone ? 0.0022f : 0.0080f, t * t * t * t), true);
        }
        for (size_t k = 0; k < bits.size(); ++k) {
            auto drift = InstancedMesh::create(flake, matter, bits[k].size());
            for (size_t i = 0; i < bits[k].size(); ++i) drift->setMatrixAt(i, bits[k][i].first), drift->setColorAt(i, bits[k][i].second);
            drift->receiveShadow = true;
            drift->frustumCulled = false;
            scene.add(drift);
            if (k < 2) hanging[k] = drift;
        }
        std::cout << "in the water " << bits[0].size() + bits[1].size() << " bits, on the bed " << bits[2].size() << std::endl;
    }

    // ---- the ground under it, and on beyond it ----
    {
        const auto carpet = makeLitterGround({{Litter::OakLeaf, 1.f, 0.35f, 1.f}, {Litter::BirchLeaf, 0.75f, 0.05f, 1.f}, {Litter::HazelLeaf, 0.3f, 0.2f, 1.f}, {Litter::Needles, 0.25f}}, 7u, 3.f, 3072, 3.2f);
        auto soil = MeshStandardMaterial::create();
        soil->map = carpet.color;
        soil->normalMap = carpet.normal;
        soil->vertexColors = true;
        soil->roughness = 0.88f;
        for (const auto& g : {groundMesh(kPatch + 0.4f, 0.03f, 0.f, carpet.size, 0), groundMesh(24.f, 0.16f, kPatch, carpet.size), groundMesh(110.f, 1.2f, 23.f, carpet.size)}) {
            auto mesh = Mesh::create(g, soil);
            mesh->receiveShadow = mesh->castShadow = true;
            scene.add(mesh);
        }
        auto silt = MeshStandardMaterial::create();
        silt->vertexColors = true;
        silt->roughness = 0.95f;
        std::tie(silt->map, silt->normalMap) = sandMaps();
        auto mesh = Mesh::create(groundMesh(kPatch + 0.4f, 0.03f, 0.f, kSand, 1), silt);
        mesh->receiveShadow = mesh->castShadow = true;
        scene.add(mesh);
    }

    // ---- what grows on the banks ----
    if (!bare) {
        std::vector<ScatterField::Place> sorrel, bilberry, grass, sedge, fern;
        const auto dry = [&](float x, float z) { return wetAt(x, z) < 0.05f && (!inPatch(x, z) || raised(x, z) < 0.04f); };
        for (int i = 0; i < 9000; ++i) {
            const auto [x, z] = anywhere(kPatch + 3.f);
            const float chance = dice.nextFloat(), scale = dice.nextFloat(0.7f, 1.15f), yaw = dice.nextFloat(0.f, 6.28f), tone = dice.nextFloat(0.85f, 1.2f);
            if (chance > 0.42f * ramp(0.52f, 0.63f, noiseAt(0.62f * x + 40.f, 0.62f * z, 33)) || !dry(x, z)) continue;
            sorrel.push_back({standing(x, groundAt(x, z) + (inPatch(x, z) ? 0.4f * bed.depth(x, z) : 0.f), z, yaw, scale, 0.9f), Color(tone, tone, 0.9f * tone)});
        }
        for (int i = 0; i < 5600; ++i) {
            const auto [x, z] = anywhere(26.f);
            const float chance = dice.nextFloat(), pick = dice.nextFloat(), scale = dice.nextFloat(0.7f, 1.1f), yaw = dice.nextFloat(0.f, 6.28f);
            if (!dry(x, z) || std::hypot(x, z) < 2.6f) continue;
            const float patch = noiseAt(0.24f * x, 0.24f * z, 51);
            if (pick < 0.7f && chance < ramp(0.50f, 0.62f, patch)) bilberry.push_back({standing(x, groundAt(x, z), z, yaw, scale)});
            else if (pick >= 0.7f && chance < 0.6f * ramp(0.52f, 0.40f, patch)) grass.push_back({standing(x, groundAt(x, z), z, yaw, 0.8f * scale), Color(1.25f, 1.05f, 0.75f)});
        }
        const auto plant = [&](float x, float z, float scale) { fern.push_back({standing(x, groundAt(x, z) - 0.01f, z, dice.nextFloat(0.f, 6.28f), scale, 0.4f), Color(1.f, 1.f, 1.f)}); };
        plant(-1.35f, -4.35f, 0.85f);
        plant(2.55f, -3.15f, 0.95f);
        plant(-2.65f, -2.35f, 0.90f);
        plant(2.45f, -4.9f, 0.85f);
        plant(-0.25f, -4.95f, 0.75f);
        for (int i = 0; i < 900; ++i) {
            const auto [x, z] = anywhere(26.f);
            const float chance = dice.nextFloat(), scale = dice.nextFloat(0.75f, 1.2f);
            if (!dry(x, z) || std::hypot(x, z - kMidZ) < 3.8f || chance > ramp(0.50f, 0.64f, noiseAt(0.21f * x + 70.f, 0.21f * z, 52))) continue;
            plant(x, z, scale);
        }
        grow(WildPlant::WoodSorrel, 6, sorrel);
        grow(WildPlant::Bilberry, 4, bilberry);
        grow(WildPlant::HairGrass, 3, grass);
        grow(WildPlant::WoodFern, 5, fern);
        said("plants");

        // The wood, as in forest_patch: spruce in groups, birch and hazel round the gap, and a lane where the sun comes in.
        const Vector2 way{std::sin(round), -std::cos(round)};
        for (int i = 0; i < 9000; ++i) {
            const auto [x, z] = anywhere(kWood);
            const float away = std::hypot(x, z - kMidZ), chance = dice.nextFloat(), pick = dice.nextFloat(), grow_ = dice.nextFloat(0.85f, 1.2f);
            if (away > kWood || away < 5.5f || wetAt(x, z) > 0.f) continue;
            const float along = x * way.x + z * way.y, across = std::abs(x * way.y - z * way.x), lane = along > 0.f ? 4.4f + 0.05f * along : 0.f;
            if (across < lane && along < 44.f) continue;
            const float edge = std::min(ramp(16.f, 5.f, away) + (along > 0.f ? ramp(lane + 5.f, lane, across) : 0.f), 1.f);
            const float dark = noiseAt(0.06f * x, 0.06f * z, 61);
            if (chance > 0.25f + 0.75f * ramp(0.3f, 0.6f, noiseAt(0.09f * x, 0.09f * z, 62))) continue;
            if (pick < 0.16f * edge) put(5 + static_cast<size_t>(i % 2), x, z, 0.9f * grow_, 2.6f);
            else if (pick < 0.16f + 0.62f * std::clamp(edge + 0.9f - 1.2f * ramp(0.42f, 0.56f, dark), 0.f, 1.f)) put(static_cast<size_t>(i % 2), x, z, 1.35f * grow_, 3.6f);
            else if (pick > 0.96f) put(4, x, z, 1.25f * grow_, 9.f);
            else if (dark > 0.44f || pick > 0.8f) put(2 + static_cast<size_t>(i % 2), x, z, (edge > 0.6f ? 0.45f : 1.5f) * grow_, 3.6f);
        }
        for (size_t s = 0; s < species.size(); ++s) {
            if (!at[s].empty()) scene.add(makeStand(levels(s), at[s], 9.f));
        }
        said("wood, " + std::to_string(taken.size()) + " trees");
    }

    // ---- the camera ----
    // The near plane is the glass the camera looks out through, as far out as the dome's: where the water stands against
    // it, the picture is split.
    PerspectiveCamera camera(fov, canvas.aspect(), dome ? 0.08f : 0.02f, 6000.f);
    camera.position.copy(cam);
    OrbitControls controls{camera, canvas};
    controls.target.copy(target);
    controls.update();

#ifdef THREEPP_WITH_VULKAN
    if (vk) {
        if (!shot.empty()) vk->setRenderScale(1.f);
        vk->setSunAngularRadius(0.27f);
        vk->setFogAnisotropy(0.72f);
        vk->setBloomIntensity(0.10f);
        vk->setBloomThreshold(1.1f);
        vk->setDepthOfField(dof);
        vk->setCameraExposure(7.f, 1.f / 125.f, 100.f);// only its blur counts here
        vk->setFocusDistance(focus);
        vk->setColorGrade({{0.f, 0.f, 0.f}, {1.f, 1.f, 1.f}, {1.f, 1.f, 1.f}, 1.18f, 1.08f});
        // Water off a peaty wood: the colour of tea, which takes the blue first, and never quite clear. The sky's light goes
        // through it as the sun's does.
        vk->setFogWaterSurfaceY(0.f);
        vk->setUnderwaterMurk(Vector3{0.30f, 0.41f, 0.86f}, Color(0.070f, 0.049f, 0.018f));
        vk->setUnderwaterAmbientFalloff(1.f);
    }
#endif

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    float stirred = 0.f;
    const auto stir = [&](float t) {// a centimetre or two a second, one lot not as the other
        stirred += t;
        for (int k = 0; k < 2; ++k) {
            const float a = stirred * (k == 0 ? 0.23f : 0.31f) + 2.f * static_cast<float>(k);
            hanging[static_cast<size_t>(k)]->position.set(0.055f * std::sin(a), 0.010f * std::sin(1.7f * a), 0.050f * std::cos(0.8f * a));
        }
    };
    const auto move = [&](float t) { stir(t), dipper->update(t), splash->update(*dipper, t); };
    const auto advance = [&](float t) {// the bird alone, in the steps of a film
        for (; dipper && t > 1e-6f; t -= 1.f / 120.f) move(std::min(t, 1.f / 120.f));
    };
    if (!shot.empty()) advance(when);
    // Out, once the last picture is back: a driver whose program ends while it still draws has to be reset.
    const auto leave = [&] {
        (void) renderer->readRGBPixels();
        std::exit(0);
    };
    // The pool is not quite level, and its waves pass the lens: the picture is split, and the glass is wet, where the water stands
    // against the port just then.
    const auto split = [&] {
#ifdef THREEPP_WITH_VULKAN
        if (!vk) return;
        Vector3 ahead;
        camera.getWorldDirection(ahead);
        ahead.setY(0.f).normalize();
        const float x = camera.position.x + camera.nearPlane * ahead.x, z = camera.position.z + camera.nearPlane * ahead.z;
        const float near_ = ramp(0.20f, 0.08f, std::abs(camera.position.y));// well under it, or over it, the mean will do
        vk->setFogWaterSurfaceY(near_ > 0.f ? near_ * river->at(x, z).level : 0.f);
#endif
    };
    Clock clock;
    int frame = 0;
    canvas.animate([&] {
        const float dt = shot.empty() ? clock.getDelta() : 1.f / 60.f;
        controls.update();
        river->step(dt);
        if (dipper && shot.empty()) {
            move(dt);
            if (!dipper->busy()) {// back to its stone, and again
                dipper->swim({{0.12f, -0.12f, -1.15f}, {0.02f, 0.06f, -1.36f}, {-0.14f, 0.22f, -1.44f}, *perch}, true);
                dive();
            }
        }
        for (const auto& k : kinds) k->update(camera.position, !vk);
        split();
        renderer->render(scene, camera);
        if (++frame == 1) said("first frame");
        if (shot.empty() || frame < frames) return;
        for (const auto& [x, z] : {std::pair{0.f, 0.f}, std::pair{0.f, -1.f}, std::pair{0.f, -3.f}, std::pair{streamX(-4.4f), -4.4f}, std::pair{streamX(-5.5f), -5.5f}}) {
            const auto w = river->at(x, z);
            std::cout << "water at " << x << ", " << z << ": level " << w.level << ", depth " << w.depth << ", speed " << w.velocity.length() << ", foam " << w.foam << std::endl;
        }
        const std::filesystem::path out{shot};
        renderer->writeFramebuffer(out);
        said("wrote " + out.string());
#ifdef THREEPP_WITH_VULKAN
        if (vk && (samples > 0 || !film.empty())) {
            std::filesystem::path traced = out;
            traced.replace_extension(".pt.png");
            VulkanRenderer::PathTraceParams p;
            p.samplesPerFrame = film.empty() ? 4 : 1;// many small passes: each brings its own photons
            p.maxBounces = 24;
            p.fireflyClamp = 12.f;
            p.domePort = dome ? 0.08f : 0.f;
            if (!film.empty()) {
                constexpr float period = 1.f / 30.f, open = 0.4f * period;
                std::vector<std::future<void>> writes;
                float sharp = -1.f;
                Follow follow;
                follow.lens = fov;
                const auto on = [&](float t) {
                    if (dipper) move(t), follow.update(camera, target, dipper->joint(fauna::DipperRig::Trunk), t);
                };
                // The water goes by a clock of its own, in steps all alike, each solved by the picture after it: small steps
                // while the shutter is open and one long one after it would shake it at the film's own beat, and a wave of
                // half that beat grows till the light flickers. So a picture that is not wanted is drawn too, the quick way.
                constexpr int beats = 8, lit = 3;// steps a picture, and those of them with the shutter open
                camera.position.copy(cam), camera.lookAt(target);
                if (samples <= 0) {
                    // As it runs live: sixty pictures a second, each second one kept.
                    std::filesystem::create_directories(film);
                    std::vector<float> spent;
                    for (int f = 0; f < static_cast<int>(seconds / period); ++f) {
                        for (int half = 0; half < 2; ++half) {
                            on(0.25f * period), on(0.25f * period);
                            river->step(0.5f * period);
                            Vector3 ahead;
                            camera.getWorldDirection(ahead);
                            if (dipper) {
                                const float far = std::max(0.15f, (dipper->joint(fauna::DipperRig::Head) - camera.position).dot(ahead));
                                sharp = sharp < 0.f ? far : sharp + (far - sharp) * 0.37f;
                                vk->setFocusDistance(std::lerp(focus, sharp, ramp(75.f, 130.f, static_cast<float>(f))));
                            }
                            const auto began = std::chrono::steady_clock::now();
                            for (const auto& k : kinds) k->update(camera.position, false);
                            split();
                            renderer->render(scene, camera);
                            if (half == 1 && f >= from && (f - from) % every == 0) {
                                const std::string n = std::to_string(f);
                                vk->writeFramebuffer(std::filesystem::path(film) / (std::string(4 - std::min<size_t>(4, n.size()), '0') + n + ".png"));
                            } else if (every > 1 && f > 0) {// with few kept, what a picture costs, the wait for the last one in it
                                spent.push_back(std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - began).count());
                            }
                        }
                    }
                    if (!spent.empty()) {
                        std::nth_element(spent.begin(), spent.begin() + static_cast<long>(spent.size() / 2), spent.end());
                        said("film, " + std::to_string(spent[spent.size() / 2]) + " ms a picture");
                    }
                    leave();
                }
                // One set of levels for all of it, the finest where the camera goes.
                for (const auto& k : kinds) k->update({0.f, -0.2f, -0.45f}, false);
                const int count = static_cast<int>(seconds / period), passes = std::max(1, samples / static_cast<int>(p.samplesPerFrame));
                for (int f = 0; f < count; ++f) {
                    // The lens is on the bird.
                    if (dipper) {
                        Vector3 ahead;
                        camera.getWorldDirection(ahead);
                        const float far = std::max(0.15f, (dipper->joint(fauna::DipperRig::Head) - camera.position).dot(ahead));
                        sharp = sharp < 0.f ? far : sharp + (far - sharp) * 0.6f;
                        vk->setFocusDistance(std::lerp(focus, sharp, ramp(75.f, 130.f, static_cast<float>(f))));
                    }
                    const bool wanted = f >= from && (f - from) % every == 0;
                    p.width = static_cast<uint32_t>(width), p.height = static_cast<uint32_t>(height);
                    const float part = open / static_cast<float>(passes);
                    if (wanted) vk->pathTraceBegin(p);
                    int beat = 0;
                    for (int k = 0; k < passes; ++k) {
                        const bool next = beat < lit && k * lit >= beat * passes;
                        if (next) river->step(period / beats), ++beat;
                        if (wanted || next) renderer->render(scene, camera);
                        on(part);
                    }
                    auto rgb = std::make_shared<std::vector<unsigned char>>();
                    int w = 0, h = 0;
                    const bool got = wanted && vk->pathTraceReadRGB(*rgb, w, h);
                    if (wanted) vk->pathTraceStop();
                    for (int k = 0; k < 4; ++k) on(0.25f * (period - open));
                    for (; beat < beats; ++beat) river->step(period / beats), renderer->render(scene, camera);
                    if (!got) continue;
                    const std::string n = std::to_string(f);
                    const std::filesystem::path to = std::filesystem::path(film) / (std::string(4 - std::min<size_t>(4, n.size()), '0') + n + ".ppm");
                    writes.push_back(std::async(std::launch::async, [rgb, w, h, to] {
                        std::ofstream file(to, std::ios::binary);
                        file << "P6\n" << w << " " << h << "\n255\n";
                        file.write(reinterpret_cast<const char*>(rgb->data()), static_cast<std::streamsize>(rgb->size()));
                    }));
                    if (f == from || f % 30 == 0) said("picture " + n);
                }
                for (auto& w : writes) w.get();
                said("film");
                leave();
            }
            vk->pathTraceToFile(scene, camera, traced, static_cast<uint32_t>(samples), p);
            said("path traced " + traced.string());
        }
#endif
        leave();
    });
}
