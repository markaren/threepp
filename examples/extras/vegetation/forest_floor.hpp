// The floor of forest_demo: the painted ground, its grain close up and the
// plants standing on it near the camera. All of it follows what a place is
// (wet or dry, open or under a crown), the same things the trees are planted
// by.
#ifndef THREEPP_EXAMPLES_FOREST_FLOOR_HPP
#define THREEPP_EXAMPLES_FOREST_FLOOR_HPP

#include "threepp/core/Shader.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/extras/vegetation/Undergrowth.hpp"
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

    // The plants near the camera, one InstancedMesh a kind with room for every
    // cell in reach. Cells are grown as the camera reaches them and their rows
    // packed to the front, so nothing is added to the scene while it moves.
    class PlantCover: public Group {

    public:
        // trimmed: draw only the rows in use (GLRenderer). Otherwise the count
        // stands and the other rows are parked, so the scene does not change.
        PlantCover(float radius, bool trimmed): radius_(radius), trimmed_(trimmed) {
            const auto material = vegetation::makeUndergrowthMaterial();

            const int across = static_cast<int>(std::ceil((radius_ + cell_) / cell_));
            for (int j = -across; j <= across; ++j) {
                for (int i = -across; i <= across; ++i) {
                    if (std::hypot(static_cast<float>(i), static_cast<float>(j)) * cell_ <= radius_) ring_.emplace_back(i, j);
                }
            }
            const std::array<std::shared_ptr<BufferGeometry>, kKinds> shapes{
                    vegetation::makeGrassTuft(11, false), vegetation::makeGrassTuft(23, false), vegetation::makeGrassTuft(37, true),
                    vegetation::makeBilberry(41), vegetation::makeFern(53),
                    vegetation::makeFlowers(61, {0.80f, 0.80f, 0.72f}), vegetation::makeFlowers(71, {0.85f, 0.62f, 0.02f}),
                    vegetation::makeFlowers(83, {0.28f, 0.08f, 0.80f})};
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
