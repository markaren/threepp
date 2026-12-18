// The floor of forest_demo: the painted ground, its grain close up and the
// plants standing on it near the camera. All of it follows what a place is
// (wet or dry, open or under a crown), the same things the trees are planted
// by.
#ifndef THREEPP_EXAMPLES_FOREST_FLOOR_HPP
#define THREEPP_EXAMPLES_FOREST_FLOOR_HPP

#include "threepp/core/Shader.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace forestfloor {

    using namespace threepp;

    // What a place is like. All but `steep` run 0..1 or -1..1.
    struct Ground {
        float height = 0.f; // of the ground (m)
        float wet = 0.f;    // above 0 a moist hollow, below it a dry rise
        float open = 0.f;   // 1 in a glade or at its rim
        float steep = 0.f;  // 0 on the flat, 1 where soil does not hold
        float needles = 0.f;// under conifer crowns
        float leaves = 0.f; // under broadleaf crowns
    };

    struct Crown {
        float x, z, radius;
        bool conifer;
    };

    inline float hash(int x, int y, int z = 0) {
        uint32_t n = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u +
                     static_cast<uint32_t>(z) * 1274126177u;
        n = (n ^ (n >> 13)) * 1274126177u;
        return static_cast<float>((n ^ (n >> 16)) & 0xffffffu) / static_cast<float>(0xffffff);
    }

    // Value noise, 0..1, one period per unit.
    inline float noise(float x, float y, int salt) {
        const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
        float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy);
        fx = fx * fx * (3.f - 2.f * fx);
        fy = fy * fy * (3.f - 2.f * fy);
        const float a = hash(ix, iy, salt), b = hash(ix + 1, iy, salt), c = hash(ix, iy + 1, salt), d = hash(ix + 1, iy + 1, salt);
        return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
    }

    inline float ramp(float from, float to, float x) {
        const float t = std::clamp((x - from) / (to - from), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    // The ground's features on a metre grid, read between its points.
    class GroundMap {

    public:
        GroundMap(float half, const std::function<Ground(float, float)>& site, const std::vector<Crown>& crowns)
            : half_(half), n_(static_cast<int>(2.f * half) + 1), cells_(static_cast<size_t>(n_) * n_) {
            const float step = 2.f * half_ / static_cast<float>(n_ - 1);
            for (int j = 0; j < n_; ++j) {
                for (int i = 0; i < n_; ++i) {
                    cells_[index(i, j)] = site(-half_ + step * static_cast<float>(i), -half_ + step * static_cast<float>(j));
                }
            }
            for (const Crown& c : crowns) {
                const float reach = 1.25f * c.radius;
                const int i0 = cellOf(c.x - reach), i1 = cellOf(c.x + reach), j0 = cellOf(c.z - reach), j1 = cellOf(c.z + reach);
                for (int j = j0; j <= j1; ++j) {
                    for (int i = i0; i <= i1; ++i) {
                        const float dx = -half_ + step * static_cast<float>(i) - c.x, dz = -half_ + step * static_cast<float>(j) - c.z;
                        const float under = 1.f - ramp(0.55f * c.radius, reach, std::sqrt(dx * dx + dz * dz));
                        float& v = c.conifer ? cells_[index(i, j)].needles : cells_[index(i, j)].leaves;
                        v = std::max(v, under);
                    }
                }
            }
        }

        [[nodiscard]] Ground at(float x, float z) const {
            const float u = std::clamp((x + half_) / (2.f * half_), 0.f, 1.f) * static_cast<float>(n_ - 1);
            const float v = std::clamp((z + half_) / (2.f * half_), 0.f, 1.f) * static_cast<float>(n_ - 1);
            const int i = std::min(static_cast<int>(u), n_ - 2), j = std::min(static_cast<int>(v), n_ - 2);
            const float fx = u - static_cast<float>(i), fz = v - static_cast<float>(j);
            const Ground &a = cells_[index(i, j)], &b = cells_[index(i + 1, j)], &c = cells_[index(i, j + 1)], &d = cells_[index(i + 1, j + 1)];
            const auto mix = [&](float Ground::* m) {
                return (a.*m * (1.f - fx) + b.*m * fx) * (1.f - fz) + (c.*m * (1.f - fx) + d.*m * fx) * fz;
            };
            return {mix(&Ground::height), mix(&Ground::wet), mix(&Ground::open), mix(&Ground::steep), mix(&Ground::needles), mix(&Ground::leaves)};
        }

        [[nodiscard]] float half() const { return half_; }

    private:
        float half_;
        int n_;
        std::vector<Ground> cells_;

        [[nodiscard]] size_t index(int i, int j) const { return static_cast<size_t>(j) * n_ + i; }
        [[nodiscard]] int cellOf(float x) const {
            return std::clamp(static_cast<int>(std::lround((x + half_) / (2.f * half_) * static_cast<float>(n_ - 1))), 0, n_ - 1);
        }
    };

    // ── The painted ground ───────────────────────────────────────────────
    // One sRGB texel a little over a decimetre: meadow where it is open, needle
    // litter and moss under conifers, leaf litter under broadleaves, heath on
    // dry rises, dark turf and bog moss in hollows, rock where it is steep.
    // `size` is the terrain's side; row 0 of the image lies at +z.
    inline std::shared_ptr<DataTexture> paintGround(const GroundMap& map, float size, int dim = 2048) {
        std::vector<unsigned char> px(static_cast<size_t>(dim) * dim * 4, 255);
        using Rgb = std::array<float, 3>;
        const auto paint = [&](int first, int last) {
            const float texel = size / static_cast<float>(dim);
            for (int r = first; r < last; ++r) {
                const float z = 0.5f * size - (static_cast<float>(r) + 0.5f) * texel;
                for (int col = 0; col < dim; ++col) {
                    const float x = (static_cast<float>(col) + 0.5f) * texel - 0.5f * size;
                    const Ground g = map.at(x, z);
                    const float broad = noise(x * 0.11f, z * 0.11f, 1), patch = noise(x * 0.55f, z * 0.55f, 2);
                    const float fine = noise(x * 2.3f, z * 2.3f, 3), grain = noise(x * 7.f, z * 7.f, 4);
                    Rgb c{};
                    const auto lay = [&](const Rgb& over, float how) {
                        how = std::clamp(how, 0.f, 1.f);
                        for (int k = 0; k < 3; ++k) c[k] += (over[k] - c[k]) * how;
                    };
                    const auto between = [](const Rgb& a, const Rgb& b, float t) {
                        return Rgb{a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
                    };
                    // Meadow: greens in drifts, straw where it has gone over.
                    c = between({66, 88, 34}, {104, 116, 44}, ramp(0.25f, 0.75f, 0.6f * broad + 0.4f * patch));
                    lay({138, 122, 68}, ramp(0.62f, 0.85f, 0.5f * patch + 0.5f * fine) * 0.8f);
                    // Heath on the dry rises: grey-green, pale lichen.
                    const float dry = ramp(0.05f, 0.45f, -g.wet + 0.25f * (patch - 0.5f));
                    lay(between({78, 78, 46}, {96, 82, 56}, fine), dry);
                    lay({146, 152, 128}, dry * ramp(0.66f, 0.8f, 0.6f * patch + 0.4f * grain));
                    // Hollows: darker turf and rusty bog moss.
                    const float wet = ramp(0.25f, 0.7f, g.wet + 0.3f * (patch - 0.5f));
                    lay({46, 60, 26}, wet);
                    lay({112, 82, 40}, wet * ramp(0.6f, 0.78f, 0.6f * fine + 0.4f * broad));
                    // Under broadleaves: fallen leaves among the grass.
                    lay(between({104, 86, 46}, {78, 82, 36}, fine), 0.75f * g.leaves * ramp(0.2f, 0.7f, patch + 0.3f * grain));
                    // Under conifers: needle litter, moss where it is moist.
                    const float litter = ramp(0.1f, 0.75f, g.needles + 0.35f * (patch - 0.5f));
                    lay(between({72, 62, 38}, {122, 100, 62}, 0.5f * fine + 0.5f * grain), 0.9f * litter);
                    lay(between({54, 78, 26}, {92, 106, 34}, grain), litter * ramp(0.40f, 0.60f, 0.65f * patch + 0.35f * broad + 0.2f * g.wet));
                    // Rock where no soil holds.
                    lay(between({96, 92, 86}, {128, 122, 112}, fine), ramp(0.35f, 0.65f, g.steep + 0.3f * (patch - 0.5f)));

                    const float shade = 0.78f + 0.44f * (0.55f * grain + 0.45f * hash(col, r, 5));
                    const size_t at = (static_cast<size_t>(r) * dim + col) * 4;
                    for (int k = 0; k < 3; ++k) px[at + k] = static_cast<unsigned char>(std::clamp(c[k] * shade, 0.f, 255.f));
                }
            }
        };
#ifdef __EMSCRIPTEN__
        paint(0, dim);// no threads in the web build
#else
        const int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16);
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(paint, dim * t / threads, dim * (t + 1) / threads);
        for (auto& t : pool) t.join();
#endif

        auto tex = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(dim), static_cast<unsigned int>(dim));
        texgen::finishTexture(tex, true, false, 8);
        return tex;
    }

    // ── Grain close up ───────────────────────────────────────────────────
    // A repeating field of short strokes (stalks, blades and needles lying
    // every way) over the painted ground, gone by 60 m. Vulkan has it built in
    // (MaterialWithDetailMap); GLRenderer gets the same through its shader.
    inline void addGrain(MeshStandardMaterial& material, bool gl) {
        constexpr int dim = 512;
        constexpr float repeat = 0.8f, strength = 0.85f;// repeats per metre
        std::vector<float> h(dim * dim, 0.5f);
        const auto at = [&](int x, int y) -> float& { return h[static_cast<size_t>((y + dim) % dim) * dim + (x + dim) % dim]; };
        for (int i = 0; i < 24000; ++i) {
            const float x = hash(i, 0, 91) * dim, y = hash(i, 1, 91) * dim, a = 6.2831853f * hash(i, 2, 91);
            const float length = 6.f + 22.f * hash(i, 3, 91), tone = 0.62f * (hash(i, 4, 91) - 0.5f);
            const float dx = std::cos(a), dy = std::sin(a);
            for (float t = 0.f; t < length; t += 1.f) {
                const int px = static_cast<int>(x + dx * t), py = static_cast<int>(y + dy * t);
                const float v = 0.5f + tone * (1.f - 0.6f * std::abs(2.f * t / length - 1.f));
                at(px, py) = v;
                at(px + static_cast<int>(std::lround(-dy)), py + static_cast<int>(std::lround(dx))) = v;
            }
        }
        std::vector<unsigned char> colour(static_cast<size_t>(dim) * dim * 4, 255), relief(static_cast<size_t>(dim) * dim * 4, 128);
        const auto byte = [](float v) { return static_cast<unsigned char>(std::clamp(v * 255.f, 0.f, 255.f)); };
        for (int y = 0; y < dim; ++y) {
            for (int x = 0; x < dim; ++x) {
                const size_t i = (static_cast<size_t>(y) * dim + x) * 4;
                const float v = at(x, y) + 0.09f * (hash(x, y, 92) - 0.5f);
                colour[i] = byte(v * 1.02f);
                colour[i + 1] = byte(v);
                colour[i + 2] = byte(v * 0.96f);
                Vector3 n{(at(x - 1, y) - at(x + 1, y)) * 2.f, (at(x, y - 1) - at(x, y + 1)) * 2.f, 1.f};
                n.normalize();
                relief[i] = byte(0.5f + 0.5f * n.x);
                relief[i + 1] = byte(0.5f + 0.5f * n.y);
                relief[i + 2] = byte(0.5f + 0.5f * n.z);
            }
        }
        const auto grain = texgen::makeLinearRepeatTexture(std::move(colour), dim);
        material.detailMap = grain;
        material.detailNormalMap = texgen::makeLinearRepeatTexture(std::move(relief), dim);
        material.detailRepeat = repeat;
        material.detailStrength = strength;
        if (!gl) return;

        material.customUniforms["uGrain"] = Uniform(static_cast<Texture*>(grain.get()));
        material.customProgramCacheKey = "forest-floor-grain";
        material.onBeforeCompile = [](Shader& s) {
            const auto replace = [](std::string& src, const std::string& what, const std::string& with) {
                const auto at = src.find(what);
                if (at != std::string::npos) src.replace(at, what.size(), with);
            };
            replace(s.vertexShader, "#include <common>", "#include <common>\nvarying vec3 vGrainWorld;");
            replace(s.vertexShader, "#include <begin_vertex>",
                    "#include <begin_vertex>\nvGrainWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;");
            replace(s.fragmentShader, "#include <common>", "#include <common>\nuniform sampler2D uGrain;\nvarying vec3 vGrainWorld;");
            replace(s.fragmentShader, "#include <map_fragment>", R"(#include <map_fragment>
{
    vec3 near = texture2D(uGrain, vGrainWorld.xz * 0.8).rgb;
    vec3 wide = texture2D(uGrain, vGrainWorld.xz * 0.19 + vec2(0.37, 0.19)).rgb;// breaks up the repeat
    float fade = 1.0 - smoothstep(15.0, 60.0, distance(cameraPosition, vGrainWorld));
    diffuseColor.rgb *= mix(vec3(1.0), 2.0 * mix(near, wide, 0.35), 0.85 * fade);
})");
        };
    }

    // ── Plants ───────────────────────────────────────────────────────────
    namespace plants {

        struct Mesher {
            std::vector<float> position, normal, color;
            std::vector<unsigned int> index;

            // Lit mostly as the ground under it is, from either side.
            void vertex(const Vector3& p, const std::array<float, 3>& c) {
                position.insert(position.end(), {p.x, p.y, p.z});
                normal.insert(normal.end(), {0.f, 1.f, 0.f});
                color.insert(color.end(), c.begin(), c.end());
            }
            [[nodiscard]] unsigned int next() const { return static_cast<unsigned int>(position.size() / 3); }
            void triangle(const Vector3& a, const Vector3& b, const Vector3& c, const std::array<float, 3>& ca,
                          const std::array<float, 3>& cb, const std::array<float, 3>& cc) {
                const auto i = next();
                vertex(a, ca);
                vertex(b, cb);
                vertex(c, cc);
                index.insert(index.end(), {i, i + 1u, i + 2u});
            }
            // A ribbon through the points, w0 wide at the foot, to a point.
            void ribbon(const std::vector<Vector3>& points, const Vector3& across, float w0,
                        const std::array<float, 3>& foot, const std::array<float, 3>& tip) {
                const auto base = next();
                const auto n = points.size() - 1;
                for (size_t i = 0; i < n; ++i) {
                    const float t = static_cast<float>(i) / static_cast<float>(n);
                    const std::array<float, 3> c{foot[0] + (tip[0] - foot[0]) * t, foot[1] + (tip[1] - foot[1]) * t, foot[2] + (tip[2] - foot[2]) * t};
                    for (const float side : {-0.5f, 0.5f}) {
                        Vector3 p = points[i];
                        p.addScaledVector(across, side * w0 * (1.f - 0.6f * t));
                        vertex(p, c);
                    }
                }
                vertex(points.back(), tip);
                for (unsigned int i = 0; i + 1 < n; ++i) {
                    const auto a = base + 2 * i;
                    index.insert(index.end(), {a, a + 1u, a + 2u, a + 1u, a + 3u, a + 2u});
                }
                const auto a = base + 2 * static_cast<unsigned int>(n - 1);
                index.insert(index.end(), {a, a + 1u, a + 2u});
            }
            [[nodiscard]] std::shared_ptr<BufferGeometry> geometry() const {
                auto g = BufferGeometry::create();
                g->setIndex(index);
                g->setAttribute("position", FloatBufferAttribute::create(position, 3));
                g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
                g->setAttribute("color", FloatBufferAttribute::create(color, 3));
                return g;
            }
        };

        // Curved blades from one foot; `dry` turns most of them to straw.
        inline std::shared_ptr<BufferGeometry> grass(int seed, bool dry) {
            Mesher m;
            for (int b = 0; b < 22; ++b) {
                const float a = 6.2831853f * hash(seed, b, 1), lean = 0.15f + 0.75f * hash(seed, b, 2);
                const float h = 0.14f + 0.26f * hash(seed, b, 3);
                const Vector3 out{std::cos(a), 0.f, std::sin(a)}, across{-out.z, 0.f, out.x};
                const float from = 0.22f * std::sqrt(hash(seed, b, 4)), round = 6.2831853f * hash(seed, b, 8);
                Vector3 foot{from * std::cos(round), -0.02f, from * std::sin(round)};
                std::vector<Vector3> points{foot};
                for (int s = 1; s <= 2; ++s) {
                    const float t = static_cast<float>(s) / 2.f, bend = lean * (0.4f + t);
                    foot.addScaledVector(out, h / 2.f * std::sin(bend));
                    foot.y += h / 2.f * std::cos(bend);
                    points.push_back(foot);
                }
                const bool straw = hash(seed, b, 5) < (dry ? 0.75f : 0.12f);
                const float v = 0.8f + 0.45f * hash(seed, b, 6);
                m.ribbon(points, across, 0.012f + 0.008f * hash(seed, b, 7),
                         straw ? std::array<float, 3>{0.10f * v, 0.08f * v, 0.025f * v} : std::array<float, 3>{0.060f * v, 0.110f * v, 0.022f * v},
                         straw ? std::array<float, 3>{0.42f * v, 0.31f * v, 0.10f * v} : std::array<float, 3>{0.27f * v, 0.40f * v, 0.085f * v});
            }
            return m.geometry();
        }

        // Bilberry and heather: a low dome of small leaves.
        inline std::shared_ptr<BufferGeometry> heath(int seed) {
            Mesher m;
            for (int i = 0; i < 140; ++i) {
                const float a = 6.2831853f * hash(seed, i, 1), r = 0.24f * std::sqrt(hash(seed, i, 2));
                const float top = 0.25f * (1.f - (r / 0.27f) * (r / 0.27f));
                const Vector3 c{r * std::cos(a), top * (0.35f + 0.65f * hash(seed, i, 3)) + 0.01f, r * std::sin(a)};
                const float t = 6.2831853f * hash(seed, i, 4), size = 0.022f + 0.016f * hash(seed, i, 5);
                const Vector3 u{std::cos(t) * size, (hash(seed, i, 6) - 0.5f) * size, std::sin(t) * size};
                const Vector3 v{-u.z * 0.55f, (hash(seed, i, 7) - 0.3f) * size, u.x * 0.55f};
                const bool red = hash(seed, i, 8) < 0.16f;
                const float k = 0.6f + 1.4f * c.y / 0.2f;
                const std::array<float, 3> col = red ? std::array<float, 3>{0.11f * k, 0.035f * k, 0.018f * k}
                                                     : std::array<float, 3>{0.030f * k, 0.085f * k, 0.022f * k};
                Vector3 p0 = c, p1 = c, p2 = c;
                p0.sub(u);
                p1.add(v);
                p2.add(u);
                m.triangle(p0, p1, p2, col, col, col);
                Vector3 p3 = c;
                p3.sub(v);
                m.triangle(p2, p3, p0, col, col, col);
            }
            return m.geometry();
        }

        // Arching fronds with their leaflets.
        inline std::shared_ptr<BufferGeometry> fern(int seed) {
            Mesher m;
            for (int f = 0; f < 9; ++f) {
                const float a = 6.2831853f * (static_cast<float>(f) + 0.8f * hash(seed, f, 1)) / 9.f;
                const float reach = 0.26f + 0.3f * hash(seed, f, 2), rise = 0.2f + 0.24f * hash(seed, f, 3);
                const Vector3 out{std::cos(a), 0.f, std::sin(a)}, across{-out.z, 0.f, out.x};
                // Up from the crown and over, the tip hanging.
                const auto along = [&](float t) {
                    return Vector3{out.x * reach * t, rise * std::sin(2.6f * t), out.z * reach * t};
                };
                const float v = 0.75f + 0.5f * hash(seed, f, 4);
                const std::array<float, 3> stem{0.04f * v, 0.06f * v, 0.012f * v}, leaf{0.040f * v, 0.115f * v, 0.020f * v},
                        pale{0.095f * v, 0.21f * v, 0.040f * v};
                m.ribbon({along(0.f), along(0.33f), along(0.66f), along(1.f)}, across, 0.008f, stem, stem);
                for (int l = 2; l < 16; ++l) {
                    const float t = static_cast<float>(l) / 16.f, w = 0.085f * std::sin(3.14159f * (0.1f + 0.86f * t));
                    for (const float side : {-1.f, 1.f}) {
                        Vector3 root0 = along(t - 0.022f), root1 = along(t + 0.026f), tip = along(t + 0.06f);
                        tip.addScaledVector(across, side * w * (0.8f + 0.4f * hash(seed, f * 20 + l, 5)));
                        tip.y -= 0.35f * w;
                        m.triangle(root0, root1, tip, leaf, leaf, pale);
                    }
                }
            }
            return m.geometry();
        }

        // Thin stems with small heads.
        inline std::shared_ptr<BufferGeometry> flowers(int seed, const std::array<float, 3>& petal) {
            Mesher m;
            const std::array<float, 3> stem{0.05f, 0.10f, 0.02f}, eye{0.55f, 0.36f, 0.03f};
            for (int s = 0; s < 7; ++s) {
                const float a = 6.2831853f * hash(seed, s, 1), r = 0.16f * std::sqrt(hash(seed, s, 2));
                const float h = 0.24f + 0.2f * hash(seed, s, 3);
                const Vector3 foot{r * std::cos(a), 0.f, r * std::sin(a)};
                const Vector3 head{foot.x + 0.04f * (hash(seed, s, 4) - 0.5f), h, foot.z + 0.04f * (hash(seed, s, 5) - 0.5f)};
                m.ribbon({foot, head}, {1.f, 0.f, 0.f}, 0.006f, stem, stem);
                const float size = 0.026f + 0.016f * hash(seed, s, 6), turn = 6.2831853f * hash(seed, s, 7);
                for (int p = 0; p < 5; ++p) {
                    const float b = turn + 1.2566f * static_cast<float>(p);
                    const Vector3 left{head.x + size * std::cos(b - 0.55f), head.y + 0.45f * size, head.z + size * std::sin(b - 0.55f)};
                    const Vector3 right{head.x + size * std::cos(b + 0.55f), head.y + 0.45f * size, head.z + size * std::sin(b + 0.55f)};
                    m.triangle(head, left, right, eye, petal, petal);
                }
            }
            return m.geometry();
        }
    }// namespace plants

    // The plants near the camera, one InstancedMesh a kind with room for every
    // cell in reach. Cells are grown as the camera reaches them and their rows
    // packed to the front, so nothing is added to the scene while it moves.
    class PlantCover: public Group {

    public:
        // trimmed: draw only the rows in use (GLRenderer). Otherwise the count
        // stands and the other rows are parked, so the scene does not change.
        PlantCover(float radius, bool trimmed): radius_(radius), trimmed_(trimmed) {
            auto material = MeshStandardMaterial::create(
                    MeshStandardMaterial::Params{}.color(Color::white).roughness(0.9f).metalness(0.f));
            material->vertexColors = true;
            material->side = Side::Double;
            material->envMapIntensity = 0.6f;

            const int across = static_cast<int>(std::ceil((radius_ + cell_) / cell_));
            for (int j = -across; j <= across; ++j) {
                for (int i = -across; i <= across; ++i) {
                    if (std::hypot(static_cast<float>(i), static_cast<float>(j)) * cell_ <= radius_) ring_.emplace_back(i, j);
                }
            }
            const std::array<std::shared_ptr<BufferGeometry>, kKinds> shapes{
                    plants::grass(11, false), plants::grass(23, false), plants::grass(37, true),
                    plants::heath(41), plants::fern(53),
                    plants::flowers(61, {0.80f, 0.80f, 0.72f}), plants::flowers(71, {0.85f, 0.62f, 0.02f}),
                    plants::flowers(83, {0.28f, 0.08f, 0.80f})};
            for (int k = 0; k < kKinds; ++k) {
                capacity_[k] = static_cast<size_t>(densest(k) * cell_ * cell_);
                meshes_[k] = InstancedMesh::create(shapes[k], material, capacity_[k] * ring_.size());
                meshes_[k]->frustumCulled = false;
                meshes_[k]->receiveShadow = true;
                meshes_[k]->sway = InstanceSway{0.22f, 0.05f, 1.7f, {}};
                add(meshes_[k]);
            }
        }

        // New ground: every cell grows again.
        void grow(std::shared_ptr<const GroundMap> map) {
            map_ = std::move(map);
            cells_.clear();
            centre_ = {1 << 20, 1 << 20};
        }

        void update(const Vector3& camera) {
            if (!map_) return;
            // The ring stays put until the camera is a little past its cell, so
            // hovering on a line does not drop and regrow the rim each time.
            const float x = camera.x - static_cast<float>(centre_.first) * cell_;
            const float z = camera.z - static_cast<float>(centre_.second) * cell_;
            if (x > -kHold && x < cell_ + kHold && z > -kHold && z < cell_ + kHold) return;
            centre_ = {static_cast<int>(std::floor(camera.x / cell_)),
                       static_cast<int>(std::floor(camera.z / cell_))};

            std::map<std::pair<int, int>, Cell> kept;
            for (const auto& [i, j] : ring_) {
                const std::pair<int, int> at{centre_.first + i, centre_.second + j};
                const auto old = cells_.find(at);
                kept[at] = old != cells_.end() ? std::move(old->second) : grown(at.first, at.second);
            }
            cells_ = std::move(kept);

            Matrix4 parked;// out of sight, under the ground
            parked.compose({0.f, -200.f, 0.f}, Quaternion(), {0.001f, 0.001f, 0.001f});
            for (int k = 0; k < kKinds; ++k) {
                size_t rows = 0;
                for (const auto& [at, cell] : cells_) {
                    for (const Matrix4& m : cell[k]) meshes_[k]->setMatrixAt(rows++, m);
                }
                if (trimmed_) {
                    meshes_[k]->setCount(rows);
                } else {
                    for (const size_t all = capacity_[k] * ring_.size(); rows < all; ++rows) meshes_[k]->setMatrixAt(rows, parked);
                }
                // The rows hold other plants now; none of them has moved.
                meshes_[k]->markMatrixRows(0, rows, true);
            }
        }

    private:
        static constexpr int kKinds = 8;
        static constexpr float kHold = 1.f;// past its cell before the ring moves (m)
        using Cell = std::array<std::vector<Matrix4>, kKinds>;
        float radius_;
        bool trimmed_;
        float cell_ = 8.f;
        std::shared_ptr<const GroundMap> map_;
        std::array<std::shared_ptr<InstancedMesh>, kKinds> meshes_;
        std::array<size_t, kKinds> capacity_{};
        std::vector<std::pair<int, int>> ring_;
        std::map<std::pair<int, int>, Cell> cells_;
        std::pair<int, int> centre_{1 << 20, 1 << 20};

        // The most of a kind a square metre holds.
        static float densest(int kind) {
            constexpr std::array<float, kKinds> d{2.4f, 2.4f, 1.2f, 1.6f, 0.8f, 0.8f, 0.8f, 0.8f};
            return d[static_cast<size_t>(kind)];
        }

        // How many of a kind a square metre holds here.
        [[nodiscard]] static float density(int kind, const Ground& g, float x, float z) {
            const float soil = 1.f - ramp(0.3f, 0.6f, g.steep);
            const float light = 1.f - 0.92f * ramp(0.1f, 0.8f, g.needles);// little grows in the litter
            const float dry = ramp(0.05f, 0.45f, -g.wet);
            const float patch = noise(x * 0.19f, z * 0.19f, 31 + kind);
            switch (kind) {
                case 0:
                case 1: return soil * light * (1.f - 0.7f * dry) * (0.9f + 1.1f * g.open + 0.8f * patch) * (1.f - 0.35f * g.leaves);
                case 2: return soil * light * (0.25f + 0.75f * dry) * ramp(0.45f, 0.75f, patch) * 1.2f;
                case 3: return soil * (dry * (1.f - 0.45f * g.open) + 0.8f * ramp(0.15f, 0.8f, g.needles) * (1.f - ramp(0.2f, 0.6f, g.wet))) * 1.6f * ramp(0.3f, 0.6f, patch + 0.3f * dry);
                case 4: return soil * ramp(0.08f, 0.5f, g.wet) * (0.4f + 0.6f * std::max(g.needles, g.leaves)) * ramp(0.45f, 0.7f, patch) * 0.8f;
                default: return soil * light * (0.35f + 0.65f * g.open) * (1.f - dry) * ramp(0.52f, 0.72f, patch) * 0.8f;
            }
        }

        [[nodiscard]] Cell grown(int ci, int cj) const {
            Cell cell;
            const float half = map_->half();
            Quaternion q;
            Matrix4 m;
            for (int k = 0; k < kKinds; ++k) {
                // A jittered grid as fine as the densest the kind grows.
                const int side = static_cast<int>(std::ceil(std::sqrt(static_cast<float>(capacity_[k]))));
                for (int n = 0; n < side * side && cell[k].size() < capacity_[k]; ++n) {
                    const float x = (static_cast<float>(ci) + (static_cast<float>(n % side) + hash(ci * side + n, cj, 3 * k)) / static_cast<float>(side)) * cell_;
                    const float z = (static_cast<float>(cj) + (static_cast<float>(n / side) + hash(ci, cj * side + n, 3 * k + 1)) / static_cast<float>(side)) * cell_;
                    if (std::abs(x) > half || std::abs(z) > half) continue;
                    const Ground ground = map_->at(x, z);
                    if (hash(ci * side + n, cj * side + n, 3 * k + 2) * densest(k) >= density(k, ground, x, z)) continue;
                    const float s = 0.7f + 0.65f * hash(n, ci + cj, 7 + k);
                    q.setFromAxisAngle({0.f, 1.f, 0.f}, 6.2831853f * hash(n, ci - cj, 11 + k));
                    m.compose({x, ground.height, z}, q, {s, s, s});
                    cell[k].push_back(m);
                }
            }
            return cell;
        }
    };

}// namespace forestfloor

#endif
