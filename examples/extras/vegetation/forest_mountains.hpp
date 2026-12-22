// The mountains round forest_demo: ranges laid by hand a couple of kilometres
// off, worn down by the terrain generator's rivers, with rock from a photograph
// on their steep faces.
//
// They stand far beyond anything the demo's camera reaches and its sun never
// moves, so the light, the shadows and the air in front of them are worked out
// once, into one map on an unlit ring. That costs a frame next to nothing and
// looks the same under every renderer.
#ifndef THREEPP_EXAMPLES_FOREST_MOUNTAINS_HPP
#define THREEPP_EXAMPLES_FOREST_MOUNTAINS_HPP

#include "forest_floor.hpp"

#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/loaders/ImageLoader.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace forestmountains {

    using namespace threepp;
    using forestfloor::ramp;

    struct Options {
        std::function<float(float, float)> ground;// the wood's own ground, which runs on past its tile (m)
        float groundHalf = 130.f;                 // half the side of that tile (m)
        int groundEdge = 220;                     // its segments along a side
        Vector3 toSun{0.f, 1.f, 0.f};
        Color haze;             // what the wood fades into
        Color hazeTowardSun;    // and on the sun's side
        float hazeDepth = 180.f;// 63 % haze at this distance down in the wood (m)
        std::filesystem::path rock;// photographed rock, seen square on
    };

    namespace detail {

        constexpr float kSize = 10000.f;// side of the eroded tile (m)
        constexpr float kTall = 1150.f; // its highest peak (m)
        constexpr int kCells = 512;
        constexpr float kNear = 700.f, kFar = 4900.f;// the ring that is drawn (m from the wood)
        constexpr float kLightRange = 2.6f;          // the brightest light the map holds

        // A crooked ridge from a to b (m, x and z), at its full height within `width`.
        struct Ridge {
            float ax, az, bx, bz, width, strength;
        };

        // Five ranges with open valleys between them, so the wood lies in a landscape
        // and not in a crater. The highest is the one the demo opens on.
        constexpr std::array<Ridge, 16> kRidges{{
                {-3900.f, -1000.f, -2750.f, -2100.f, 600.f, 0.86f},
                {-2750.f, -2100.f, -1500.f, -3050.f, 620.f, 1.00f},
                {-1500.f, -3050.f, 150.f, -3550.f, 580.f, 0.80f},
                {-2750.f, -2100.f, -1750.f, -1450.f, 360.f, 0.50f},
                {-1500.f, -3050.f, -850.f, -2050.f, 340.f, 0.46f},
                {1300.f, -3750.f, 2700.f, -2650.f, 560.f, 0.72f},
                {2700.f, -2650.f, 3750.f, -1150.f, 600.f, 0.90f},
                {2700.f, -2650.f, 1850.f, -1750.f, 340.f, 0.44f},
                {3950.f, 150.f, 3150.f, 1950.f, 540.f, 0.78f},
                {3150.f, 1950.f, 2250.f, 1250.f, 320.f, 0.38f},
                {2250.f, 3050.f, 600.f, 3700.f, 540.f, 0.66f},
                {600.f, 3700.f, -1300.f, 3350.f, 580.f, 0.86f},
                {-200.f, 3500.f, 100.f, 2350.f, 330.f, 0.40f},
                {-2350.f, 2750.f, -3500.f, 1450.f, 560.f, 0.78f},
                {-3500.f, 1450.f, -4000.f, 450.f, 480.f, 0.60f},
                {-3500.f, 1450.f, -2350.f, 1000.f, 330.f, 0.40f},
        }};

        inline float fbm(const math::ImprovedNoise& noise, float x, float y, float salt, int octaves) {
            float sum = 0.f, size = 0.5f;
            for (int i = 0; i < octaves; ++i, size *= 0.5f, x *= 2.03f, y *= 2.03f) sum += 2.f * size * noise.noise(x, y, salt + 7.3f * static_cast<float>(i));
            return sum;
        }

        // The land the rivers start from, 0..1.
        inline std::vector<float> layRidges() {
            const math::ImprovedNoise noise;
            const int n = kCells + 1;
            std::vector<float> field(static_cast<size_t>(n) * n);
            ThreadPool::shared().parallelFor(0, n, [&](int row) {
                for (int column = 0; column < n; ++column) {
                    const float x = (static_cast<float>(column) / kCells - 0.5f) * kSize, z = (static_cast<float>(row) / kCells - 0.5f) * kSize;
                    const float wx = x + 620.f * fbm(noise, x / 3200.f, z / 3200.f, 1.f, 4), wz = z + 620.f * fbm(noise, x / 3200.f, z / 3200.f, 40.f, 4);
                    float high = 0.f;
                    for (const Ridge& r : kRidges) {
                        const float dx = r.bx - r.ax, dz = r.bz - r.az;
                        const float t = std::clamp(((wx - r.ax) * dx + (wz - r.az) * dz) / (dx * dx + dz * dz), 0.f, 1.f);
                        const float d = std::hypot(wx - r.ax - dx * t, wz - r.az - dz * t) / r.width;
                        high = std::max(high, r.strength * std::exp(-d * d));
                    }
                    // peaks and saddles along the ridges, and a floor that is not quite flat
                    high *= 0.22f + 1.3f * std::clamp(0.5f + fbm(noise, x / 1150.f, z / 1150.f, 80.f, 5), 0.f, 1.2f);
                    field[static_cast<size_t>(row) * n + column] = std::max(high, 0.004f + 0.012f * std::max(0.f, fbm(noise, x / 1600.f, z / 1600.f, 120.f, 4)));
                }
            });
            const float peak = *std::max_element(field.begin(), field.end());
            for (float& h : field) h /= peak;
            return field;
        }

        // Smoothly between the cells of an (n x n) grid over the tile.
        inline float sample(const std::vector<float>& grid, int n, float x, float z) {
            const float fx = std::clamp((x / kSize + 0.5f) * static_cast<float>(n - 1), 0.f, static_cast<float>(n) - 1.001f);
            const float fz = std::clamp((z / kSize + 0.5f) * static_cast<float>(n - 1), 0.f, static_cast<float>(n) - 1.001f);
            const int ix = static_cast<int>(fx), iz = static_cast<int>(fz);
            const float tx = fx - static_cast<float>(ix), tz = fz - static_cast<float>(iz);
            const float* p = grid.data() + static_cast<size_t>(iz) * n + ix;
            return (p[0] * (1.f - tx) + p[1] * tx) * (1.f - tz) + (p[n] * (1.f - tx) + p[n + 1] * tx) * tz;
        }

        inline float toLinear(unsigned char byte) {
            static const auto table = [] {
                std::array<float, 256> t{};
                for (int i = 0; i < 256; ++i) t[i] = Color().setRGB(static_cast<float>(i) / 255.f, 0.f, 0.f).convertSRGBToLinear().r;
                return t;
            }();
            return table[byte];
        }

        inline unsigned char toByte(float linear) {
            const float c = std::clamp(linear, 0.f, 1.f);
            return static_cast<unsigned char>(std::lround(255.f * (c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f)));
        }

        // How much lighter or darker than its surroundings the photographed rock is, 1 on average.
        class Photo {
        public:
            explicit Photo(const std::filesystem::path& path) {
                const auto image = ImageLoader().load(path, 4, false);
                if (!image) return;
                size_ = static_cast<int>(std::min(image->width(), image->height()));
                const auto& px = image->data<unsigned char>();
                light_.resize(static_cast<size_t>(size_) * size_);
                float sum = 0.f;
                for (int y = 0; y < size_; ++y)
                    for (int x = 0; x < size_; ++x) {
                        const size_t k = (static_cast<size_t>(y) * image->width() + x) * 4;
                        sum += light_[static_cast<size_t>(y) * size_ + x] = (toLinear(px[k]) + toLinear(px[k + 1]) + toLinear(px[k + 2])) / 3.f;
                    }
                for (float& l : light_) l *= static_cast<float>(light_.size()) / sum;
            }

            // `across` and `up` in widths of the picture.
            [[nodiscard]] float at(float across, float up) const {
                if (light_.empty()) return 1.f;
                const float x = (across - std::floor(across)) * static_cast<float>(size_), y = (std::ceil(up) - up) * static_cast<float>(size_);
                const int ix = static_cast<int>(x), iy = static_cast<int>(y);
                const float tx = x - static_cast<float>(ix), ty = y - static_cast<float>(iy);
                const auto p = [&](int i, int j) { return light_[static_cast<size_t>((iy + j) % size_) * size_ + (ix + i) % size_]; };
                return (p(0, 0) * (1.f - tx) + p(1, 0) * tx) * (1.f - ty) + (p(0, 1) * (1.f - tx) + p(1, 1) * tx) * ty;
            }

        private:
            int size_ = 0;
            std::vector<float> light_;
        };

        // A ring of squares-turning-to-circles or plain circles, as `at(i, j)` places it.
        inline std::shared_ptr<BufferGeometry> strip(int around, int out, const std::function<Vector3(int, int)>& at, const std::function<Vector2(const Vector3&)>& uvAt) {
            std::vector<float> position, uv;
            std::vector<unsigned int> index;
            for (int j = 0; j <= out; ++j)
                for (int i = 0; i <= around; ++i) {
                    const Vector3 p = at(i, j);
                    const Vector2 t = uvAt(p);
                    position.insert(position.end(), {p.x, p.y, p.z});
                    uv.insert(uv.end(), {t.x, t.y});
                }
            const auto row = static_cast<unsigned int>(around + 1);
            for (unsigned int j = 0; j < static_cast<unsigned int>(out); ++j)
                for (unsigned int i = 0; i < static_cast<unsigned int>(around); ++i) {
                    const unsigned int a = j * row + i, b = a + 1, c = a + row, d = c + 1;
                    index.insert(index.end(), {a, b, c, b, d, c});
                }
            auto geometry = BufferGeometry::create();
            geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
            geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
            geometry->setIndex(index);
            geometry->computeVertexNormals();
            geometry->computeBoundingSphere();
            return geometry;
        }

        inline std::shared_ptr<DataTexture> texture(std::vector<unsigned char> pixels, int size) {
            auto t = DataTexture::create(ImageData(std::move(pixels)), size, size);
            t->format = Format::RGBA;
            t->type = Type::UnsignedByte;
            t->colorSpace = ColorSpace::sRGB;
            t->wrapS = t->wrapT = TextureWrapping::ClampToEdge;
            t->magFilter = Filter::Linear;
            t->minFilter = Filter::LinearMipmapLinear;
            t->generateMipmaps = true;
            t->anisotropy = 8;
            t->needsUpdate();
            return t;
        }

    }// namespace detail

    // What is worked out: heights and the lit map.
    struct Land {
        std::vector<float> field;
        int n = 0;
        std::vector<unsigned char> map;
        int mapSize = 0;

        // The wood's own ground out to a few hundred metres, then the valley and the mountains (m).
        [[nodiscard]] float height(const Options& o, float x, float z) const {
            const float far = ramp(250.f, 850.f, std::hypot(x, z)), near = far < 1.f ? o.ground(x, z) : 0.f;
            return near + (detail::kTall * detail::sample(field, n, x, z) - near) * far;
        }
    };

    // Two or three seconds, most of it rivers. It makes no scene objects, so it can run on
    // a thread of its own while the wood grows.
    inline Land bake(const Options& o) {
        using namespace detail;

        // ── the land ─────────────────────────────────────────────────────────
        terrain::TerrainParams tp;
        terrain::applyPreset(0, tp);
        tp.seed = 11u;
        tp.worldSize = kSize;
        tp.amplitude = kTall;
        tp.resolution = kCells;
        tp.snowLine = 0.56f;
        tp.forestLine = 0.2f;
        terrain::TerrainGenerator gen(tp.seed);
        gen.setField(layRidges());
        gen.erode(tp);
        const std::vector<float>& field = gen.getField();
        const int n = gen.dim();
        const float cell = kSize / static_cast<float>(n - 1);

        const auto land = [&](float x, float z) { return kTall * sample(field, n, x, z); };

        // ── its light ────────────────────────────────────────────────────────
        // per cell: how much of the sun gets there, and how much of the sky
        std::vector<float> sunlit(field.size()), sky(field.size());
        const Vector3 toSun = Vector3(o.toSun).normalize();
        const float level = std::max(std::hypot(toSun.x, toSun.z), 1e-3f), climb = toSun.y / level;
        ThreadPool::shared().parallelFor(0, n, [&](int row) {
            for (int column = 0; column < n; ++column) {
                const float x = (static_cast<float>(column) / static_cast<float>(n - 1) - 0.5f) * kSize, z = (static_cast<float>(row) / static_cast<float>(n - 1) - 0.5f) * kSize;
                const size_t i = static_cast<size_t>(row) * n + column;
                const float h = kTall * field[i];
                float clear = 1.f;
                for (float d = 1.5f * cell; h + d * climb < kTall && clear > 0.f; d += cell)
                    clear = std::min(clear, 0.5f + 14.f * (h + d * climb - land(x + toSun.x / level * d, z + toSun.z / level * d)) / d);
                sunlit[i] = std::clamp(clear, 0.f, 1.f);
                float open = 0.f;
                for (int k = 0; k < 8; ++k) {
                    const float a = 0.785398f * static_cast<float>(k);
                    float steepest = 0.f;
                    for (float d = 2.f * cell; d < 900.f; d *= 1.5f) steepest = std::max(steepest, (land(x + std::cos(a) * d, z + std::sin(a) * d) - h) / d);
                    open += 1.f / (1.f + steepest * steepest);
                }
                sky[i] = open / 8.f;
            }
        });

        // ── its colours, lit and seen through the air ────────────────────────
        constexpr int size = 4096;
        auto maps = gen.bakeSurfaceMaps(tp, size, true);
        const Photo photo(o.rock);
        const Vector3 sunLight(2.05f, 1.98f, 1.84f), skyLight(0.40f, 0.50f, 0.66f), bounce(0.16f, 0.16f, 0.14f);
        const Vector3 haze(o.haze.r, o.haze.g, o.haze.b), bright(o.hazeTowardSun.r, o.hazeTowardSun.g, o.hazeTowardSun.b);
        const Vector3 air(0.44f, 0.58f, 0.76f);// clear air, toward the sky's own colour at the horizon
        ThreadPool::shared().parallelFor(0, size, [&](int row) {
            const float z = (0.5f - (static_cast<float>(row) + 0.5f) / size) * kSize;
            for (int column = 0; column < size; ++column) {
                const float x = ((static_cast<float>(column) + 0.5f) / size - 0.5f) * kSize;
                const float away = std::max(std::hypot(x, z), 1.f);
                if (away > kFar + 60.f) continue;
                const size_t k = (static_cast<size_t>(row) * size + column) * 4;
                const float y = land(x, z);

                // the way the ground faces, with the broken rock of the normal map
                const float gx = (land(x + cell, z) - land(x - cell, z)) / (2.f * cell), gz = (land(x, z + cell) - land(x, z - cell)) / (2.f * cell);
                const Vector3 N = Vector3(-gx, 1.f, -gz).normalize(), T = Vector3(1.f, gx, 0.f).normalize(), B = Vector3().crossVectors(N, T).normalize();
                const auto of = [&](int c) { return static_cast<float>(maps.normal[k + c]) / 127.5f - 1.f; };
                const Vector3 facing = (Vector3(T) * of(0) + Vector3(B) * of(1) + Vector3(N) * of(2)).normalize();

                Vector3 c(toLinear(maps.albedo[k]), toLinear(maps.albedo[k + 1]), toLinear(maps.albedo[k + 2]));
                // The photograph on what is steep and bare, upright on the face it is on: slabs a
                // few tens of metres high, and broader ones that keep it from repeating.
                const float bare = ramp(0.88f, 0.74f, N.y) * (1.f - ramp(0.35f, 0.6f, c.y));
                if (bare > 0.f) {
                    const float side = N.x * N.x / std::max(N.x * N.x + N.z * N.z, 1e-6f), turn = ramp(0.35f, 0.65f, side);
                    const auto on = [&](float width, float shift) {
                        const float up = 0.8f * y / width + shift;
                        float light = 0.f;
                        if (turn < 1.f) light += (1.f - turn) * photo.at(x / width + shift, up);
                        if (turn > 0.f) light += turn * photo.at(z / width + 0.37f + shift, up);
                        return light;
                    };
                    const float slabs = std::pow(on(330.f, 0.f), 0.8f) * std::pow(on(1130.f, 0.61f), 0.45f);
                    c *= 1.f + bare * (std::clamp(slabs, 0.35f, 2.1f) - 1.f);
                }

                const float sun = std::max(facing.dot(toSun), 0.f) * sample(sunlit, n, x, z), up = 0.5f + 0.5f * facing.y, open = sample(sky, n, x, z);
                Vector3 lit = Vector3(sunLight) * sun + Vector3(skyLight) * (up * open) + Vector3(bounce) * (1.f - up * open);
                lit.multiply(c);

                // The mist the wood stands in lies some twenty metres deep in the valley: the foot
                // of the mountains is lost in it and the ridges stand clear, in thin blue air.
                constexpr float deep = 13.f;
                const float over = std::max(y - 12.f, 0.05f) / deep;
                const float mist = away / o.hazeDepth * (1.f - std::exp(-over)) / over, thin = away / (72.f * o.hazeDepth);
                const float through = std::exp(-mist - thin);
                const float sunward = ramp(-0.25f, 0.52f, (x * toSun.x + z * toSun.z) / away);
                const Vector3 veil = (Vector3(haze).lerp(bright, sunward) * mist + Vector3(air) * thin) / (mist + thin);
                lit = lit * through + veil * (1.f - through);
                maps.albedo[k] = toByte(lit.x / kLightRange);
                maps.albedo[k + 1] = toByte(lit.y / kLightRange);
                maps.albedo[k + 2] = toByte(lit.z / kLightRange);
            }
        });

        return {field, n, std::move(maps.albedo), size};
    }

    inline std::shared_ptr<Group> build(const Options& o, Land land) {
        using namespace detail;
        auto group = Group::create();
        const auto height = [&](float x, float z) { return land.height(o, x, z); };

        auto material = MeshBasicMaterial::create();
        material->map = texture(std::move(land.map), land.mapSize);
        material->color.setRGB(kLightRange, kLightRange, kLightRange);
        material->fog = false;// the air is in the map

        // In eight parts, so those behind the camera are not drawn.
        constexpr int parts = 8, around = 160, out = 280;
        for (int part = 0; part < parts; ++part) {
            group->add(Mesh::create(strip(
                                            around, out, [&](int i, int j) {
                                                const float a = math::TWO_PI * (static_cast<float>(part) + static_cast<float>(i) / around) / parts;
                                                const float r = kNear * std::pow(kFar / kNear, static_cast<float>(j) / out), x = r * std::cos(a), z = r * std::sin(a);
                                                return Vector3(x, height(x, z) - 6.f * ramp(900.f, 750.f, r), z); },
                                            [](const Vector3& p) { return Vector2(p.x / kSize + 0.5f, 0.5f - p.z / kSize); }),
                                    material));
        }

        // ── open ground between the wood and their foot ──────────────────────
        // From the very edge of the wood's tile, vertex on vertex, into the mist.
        constexpr int ground = 512;
        constexpr float groundSize = 2000.f;
        std::vector<unsigned char> turf(static_cast<size_t>(ground) * ground * 4, 255u);
        for (int row = 0; row < ground; ++row)
            for (int column = 0; column < ground; ++column) {
                const float x = static_cast<float>(column) / ground * groundSize, z = static_cast<float>(row) / ground * groundSize;
                const float patch = 0.6f * forestfloor::noise(x / 90.f, z / 90.f, 21) + 0.4f * forestfloor::noise(x / 23.f, z / 23.f, 22);
                Vector3 c{0.052f, 0.078f, 0.018f};
                c.lerp({0.095f, 0.088f, 0.030f}, ramp(0.35f, 0.75f, patch));
                c *= 0.8f + 0.4f * forestfloor::noise(x / 8.f, z / 8.f, 23);
                const size_t k = (static_cast<size_t>(row) * ground + column) * 4;
                turf[k] = toByte(c.x);
                turf[k + 1] = toByte(c.y);
                turf[k + 2] = toByte(c.z);
            }
        auto meadow = MeshStandardMaterial::create();
        meadow->map = texture(std::move(turf), ground);
        meadow->roughness = 0.97f;
        const int side = o.groundEdge;
        group->add(Mesh::create(strip(
                                        4 * side, 36, [&](int i, int j) {
                                            // along the square's edge, and the same way out on the circle
                                            const int which = (i / side) % 4;
                                            const float s = 2.f * static_cast<float>(i % side) / static_cast<float>(side) - 1.f;
                                            const std::array<Vector2, 4> edge{{{1.f, s}, {-s, 1.f}, {-1.f, -s}, {s, -1.f}}};
                                            const Vector2 e = edge[which];
                                            const float t = static_cast<float>(j) / 36.f, r = o.groundHalf * std::pow(900.f / o.groundHalf, t);
                                            const float round = ramp(0.f, 0.6f, t), scale = r * (1.f + (1.f / std::hypot(e.x, e.y) - 1.f) * round);
                                            const float x = e.x * scale, z = e.y * scale;
                                            return Vector3(x, height(x, z), z); },
                                        [](const Vector3& p) { return Vector2(p.x / groundSize + 0.5f, 0.5f - p.z / groundSize); }),
                                meadow));
        return group;
    }

}// namespace forestmountains

#endif//THREEPP_EXAMPLES_FOREST_MOUNTAINS_HPP
