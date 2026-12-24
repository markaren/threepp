// The floor of forest_demo: the painted ground, its grain close up and the
// plants standing on it near the camera. All of it follows what a place is
// (wet or dry, open or under a crown), the same things the trees are planted
// by.
#ifndef THREEPP_EXAMPLES_FOREST_FLOOR_HPP
#define THREEPP_EXAMPLES_FOREST_FLOOR_HPP

#include "threepp/core/Shader.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/Frustum.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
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

    // ── The plants ───────────────────────────────────────────────────────
    // One level of detail of one kind, drawn between two distances from the
    // camera and faded over a band at each end. Where a level fades out the
    // next fades in on the pixels it leaves, so no plant pops or shows twice.
    // Only the plants of cells that can be seen hold a row of the mesh, packed
    // at its front, and they keep it meanwhile: a step of the camera changes a few.
    class PlantLevel {

    public:
        struct Band {
            float from = 0.f, to = 0.f;
        };

        // `plants` must outlive the level. No `in`: drawn from the camera on.
        // `stands`, one to a plant, when the next level draws the plants many to a
        // mesh: where that mesh stands. They fade out by how far off that is, all
        // of them together, as it fades in. Must outlive the level too.
        PlantLevel(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material,
                   const std::vector<Matrix4>& plants, float half, std::optional<Band> in, Band out, const std::vector<Vector3>* stands = nullptr)
            : plants_(plants), stands_(stands), in_(in), out_(out), half_(half), cell_(std::clamp(out.to / 3.f, 2.f, 30.f)),
              across_(static_cast<int>(2.f * half / cell_) + 1), start_(static_cast<size_t>(across_) * across_ + 1, 0) {

            // The plants by cell: those of cell c are order_[start_[c] .. start_[c + 1]).
            std::vector<uint32_t> cellOf(plants.size());
            for (size_t i = 0; i < plants.size(); ++i) {
                const Vector3 p = outFrom(i);
                cellOf[i] = static_cast<uint32_t>(at(p.z) * across_ + at(p.x));
                ++start_[cellOf[i] + 1];
            }
            for (size_t c = 1; c < start_.size(); ++c) start_[c] += start_[c - 1];
            order_.resize(plants.size());
            auto next = start_;
            for (size_t i = 0; i < plants.size(); ++i) order_[next[cellOf[i]]++] = static_cast<uint32_t>(i);

            for (size_t c = 0; c + 1 < start_.size(); ++c) {
                Box3 box;
                for (size_t i = start_[c]; i < start_[c + 1]; ++i) {
                    box.expandByPoint(foot(order_[i]));
                    box.expandByPoint(outFrom(order_[i]));
                }
                Sphere& bounds = bounds_.emplace_back();
                if (start_[c] < start_[c + 1]) {
                    box.getCenter(bounds.center);
                    bounds.radius = bounds.center.distanceTo(box.max());
                }
            }

            // The cells some point of the camera's cell can reach, and the most
            // plants they hold wherever the camera stands.
            const int k = static_cast<int>(std::ceil(out_.to / cell_)) + 1;
            for (int j = -k; j <= k; ++j) {
                for (int i = -k; i <= k; ++i) {
                    if (std::hypot(std::max(std::abs(i) - 1, 0), std::max(std::abs(j) - 1, 0)) * cell_ < out_.to) window_.emplace_back(i, j);
                }
            }
            size_t most = 1;
            for (int j = 0; j < across_; ++j) {
                for (int i = 0; i < across_; ++i) {
                    size_t held = 0;
                    for (const auto& [di, dj] : window_) {
                        if (inside(i + di, j + dj)) held += count(index(i + di, j + dj));
                    }
                    most = std::max(most, held);
                }
            }

            parked_.compose({0.f, plants.empty() ? 0.f : plants.front().elements[13], 0.f}, Quaternion(), {1e-4f, 1e-4f, 1e-4f});
            mesh = InstancedMesh::create(geometry, material, most);
            for (size_t r = 0; r < most; ++r) mesh->setMatrixAt(r, parked_);
            fades_.assign(most, 0.f);
            incoming_ = std::make_unique<bool[]>(most);
            mesh->setFades(0, most, fades_.data());
            owners_.resize(most);
            mesh->frustumCulled = false;
            mesh->receiveShadow = true;
            mesh->sway = InstanceSway{0.22f, 0.05f, 1.7f, {}};
        }

        // `view`: draw only what is in it. For a renderer that culls instances
        // itself, or traces rays to those out of sight, none.
        void update(const Vector3& camera, const Frustum* view) {
            if (!view && camera == seen_) return;
            seen_ = camera;
            stream(camera, view);

            size_t lo = fades_.size(), hi = 0;
            for (auto& [c, block] : held_) {
                // A cell drawn whole, and so the last time too.
                const float d = camera.distanceTo(bounds_[c].center), nearest = d - bounds_[c].radius, farthest = d + bounds_[c].radius;
                const bool whole = farthest <= out_.from && (!in_ || nearest >= in_->to);
                if (whole && block.whole) continue;
                block.whole = whole;
                for (size_t i = 0; i < block.rows.size(); ++i) {
                    const size_t plant = order_[start_[c] + i];
                    // In 32nds, so that a camera standing nearly still sends nothing.
                    const auto passed = [](const Band& b, float away) { return std::round(32.f * std::clamp((away - b.from) / (b.to - b.from), 0.f, 1.f)) / 32.f; };
                    const float away = camera.distanceTo(foot(plant));
                    const bool incoming = in_ && away < in_->to;
                    const float fade = incoming ? passed(*in_, away) : 1.f - passed(out_, stands_ ? camera.distanceTo(outFrom(plant)) : away);
                    const uint32_t row = block.rows[i];
                    if (fades_[row] == fade && incoming_[row] == incoming) continue;
                    fades_[row] = fade;
                    incoming_[row] = incoming;
                    lo = std::min<size_t>(lo, row);
                    hi = std::max<size_t>(hi, row + 1);
                }
            }
            if (lo < hi) mesh->setFades(lo, hi - lo, fades_.data() + lo, incoming_.get() + lo);
        }

        std::shared_ptr<InstancedMesh> mesh;

    private:
        struct Block {
            std::vector<uint32_t> rows;
            bool whole = false;
        };
        const std::vector<Matrix4>& plants_;
        const std::vector<Vector3>* stands_;
        std::optional<Band> in_;
        Band out_;
        float half_, cell_;
        int across_;
        std::vector<uint32_t> start_, order_;
        std::vector<Sphere> bounds_;// of each cell's plants
        std::vector<std::pair<size_t, uint32_t>> owners_;// of each row: the cell, and which of its plants
        size_t used_ = 0;
        std::vector<std::pair<int, int>> window_;
        std::map<size_t, Block> held_;
        std::vector<float> fades_;
        std::unique_ptr<bool[]> incoming_;
        Matrix4 parked_;
        Vector3 seen_{1e9f, 0.f, 0.f};

        [[nodiscard]] Vector3 foot(size_t plant) const {
            const auto& e = plants_[plant].elements;
            return {e[12], e[13], e[14]};
        }
        // What the distance is taken to that a plant fades out by.
        [[nodiscard]] Vector3 outFrom(size_t plant) const { return stands_ ? (*stands_)[plant] : foot(plant); }

        [[nodiscard]] int at(float x) const { return static_cast<int>(std::floor((x + half_) / cell_)); }
        [[nodiscard]] bool inside(int i, int j) const { return i >= 0 && j >= 0 && i < across_ && j < across_; }
        [[nodiscard]] size_t index(int i, int j) const { return static_cast<size_t>(j) * across_ + i; }
        [[nodiscard]] size_t count(size_t c) const { return start_[c + 1] - start_[c]; }

        // Rows from the cells that can no longer be seen to those that now can.
        void stream(const Vector3& camera, const Frustum* view) {
            constexpr float tall = 2.6f;// what a plant or a stand reaches beyond its place (m)
            const auto seen = [&](size_t c) {
                const Sphere& cell = bounds_[c];
                const float d = camera.distanceTo(cell.center);
                return d - cell.radius < out_.to && !(in_ && d + cell.radius <= in_->from) &&
                       (!view || view->intersectsSphere(Sphere(cell.center, cell.radius + tall)));
            };
            size_t lo = fades_.size(), hi = 0;
            const auto touch = [&](size_t row) {
                lo = std::min(lo, row);
                hi = std::max(hi, row + 1);
            };
            for (auto it = held_.begin(); it != held_.end();) {
                if (seen(it->first)) {
                    ++it;
                    continue;
                }
                // The last row in use moves into each one it leaves.
                for (const uint32_t row : it->second.rows) {
                    const auto last = static_cast<uint32_t>(--used_);
                    if (row != last) {
                        const auto [cell, plant] = owners_[row] = owners_[last];
                        held_.at(cell).rows[plant] = row;
                        mesh->setMatrixAt(row, plants_[order_[start_[cell] + plant]]);
                        fades_[row] = fades_[last];
                        incoming_[row] = incoming_[last];
                        touch(row);
                    }
                    mesh->setMatrixAt(last, parked_);
                    fades_[last] = 0.f;
                    incoming_[last] = false;
                    touch(last);
                }
                it = held_.erase(it);
            }
            const int ci = at(camera.x), cj = at(camera.z);
            for (const auto& [di, dj] : window_) {
                const int i = ci + di, j = cj + dj;
                if (!inside(i, j)) continue;
                const size_t c = index(i, j);
                if (count(c) == 0 || held_.count(c) || !seen(c)) continue;
                Block& block = held_[c];
                for (uint32_t k = 0; k < count(c); ++k) {
                    mesh->setMatrixAt(used_, plants_[order_[start_[c] + k]]);
                    owners_[used_] = {c, k};
                    block.rows.push_back(static_cast<uint32_t>(used_));
                    touch(used_++);
                }
            }
            if (lo < hi) {
                // The rows hold other plants now; none of them has moved.
                mesh->markMatrixRows(lo, hi - lo, true);
                mesh->setFades(lo, hi - lo, fades_.data() + lo, incoming_.get() + lo);
            }
            if (view) {
                mesh->setCount(used_);
                mesh->visible = used_ > 0;
            }
        }
    };

    // What grows on the floor: turf and tall grass where it is open, hair grass
    // and heather on the dry rises, moss under the conifers, bracken in the
    // damp shade, fireweed along the rim of the glades, flowers in the meadow,
    // bilberry under the pines.
    // It is planted in square tiles some two metres wide. A kind has one, laid
    // out once and used all over, and where less of it grows the tile holds only
    // the first of its plants. So a tile far off can be one mesh that is planted
    // as the ground near by is: every plant keeps its place.
    class PlantCover: public Group {

    public:
        // New ground: everything on it grows again.
        void grow(const GroundMap& map) {
            clear();
            levels_.clear();
            plants_.clear();
            using vegetation::WildPlant;
            for (int k = 0; k < static_cast<int>(kinds.size()); ++k) {
                const Kind& kind = kinds[k];
                // Two dozen of turf, half a dozen of what stands wider apart.
                const int many = std::clamp(static_cast<int>(std::lround(4.5f * kind.densest)), 1, 24);
                const int steps = std::min(many, 4);
                const int across = std::max(1, static_cast<int>(std::lround(2.f * map.half() / std::sqrt(static_cast<float>(many) / kind.densest))));
                const float side = 2.f * map.half() / static_cast<float>(across);
                // Turf closes only where its tiles meet. All else would stand in
                // rows so: its tiles lie turned any way, and off their middle.
                const bool closed = kind.plant == WildPlant::Grass;

                std::array<Places*, kSeeds> singles{};
                for (auto& s : singles) s = &plants_.emplace_back();
                const auto tile = layTile(k, many, side, closed ? 32 : 3);
                std::vector<Places*> stands;// the tiles filled to each step
                for (int f = 0; f < steps; ++f) stands.push_back(&plants_.emplace_back());
                const auto held = [&](int fill) { return static_cast<size_t>(std::lround(static_cast<float>(many * fill) / static_cast<float>(steps))); };

                const int s = 97 * k + 7;
                Quaternion q;
                for (int j = 0; j < across; ++j) {
                    for (int i = 0; i < across; ++i) {
                        const float off = closed ? 0.f : 0.7f, turn = 4.f * hash(i, j, s + 1);
                        const float x = (static_cast<float>(i) + 0.5f + off * (hash(i, j, s + 2) - 0.5f)) * side - map.half();
                        const float z = (static_cast<float>(j) + 0.5f + off * (hash(i, j, s + 3) - 0.5f)) * side - map.half();
                        const Ground ground = map.at(x, z);
                        const int fill = std::min(static_cast<int>(density(k, ground, x, z) * static_cast<float>(steps) + hash(i, j, s)), steps);
                        if (fill < 1) continue;
                        q.setFromAxisAngle({0.f, 1.f, 0.f}, 1.57079633f * (closed ? std::floor(turn) : turn));
                        // Laid along the slope, and each single plant on the ground at its own place.
                        Matrix4 lie;
                        lie.compose({x, ground.height - 0.01f, z}, q, {1.f, 1.f, 1.f});
                        vegetation::followSlope(lie, 0.5f * (map.at(x + 1.f, z).height - map.at(x - 1.f, z).height),
                                                0.5f * (map.at(x, z + 1.f).height - map.at(x, z - 1.f).height));
                        std::vector<Matrix4> on;
                        bool over = false;// the edge of the ground: such a tile is left out whole
                        for (size_t n = 0; n < held(fill); ++n) {
                            auto& e = on.emplace_back().multiplyMatrices(lie, tile[n].at).elements;
                            e[13] = map.at(e[12], e[14]).height - 0.01f;
                            over = over || std::max(std::abs(e[12]), std::abs(e[14])) >= map.half();
                        }
                        if (over) continue;
                        stands[static_cast<size_t>(fill - 1)]->at.push_back(lie);
                        for (size_t n = 0; n < on.size(); ++n) {
                            auto& of = *singles[static_cast<size_t>(tile[n].seed)];
                            of.at.push_back(on[n]);
                            of.stand.emplace_back(x, ground.height - 0.01f, z);
                        }
                    }
                }

                const auto material = vegetation::makeWildPlantMaterial(kind.plant);
                const auto level = [&](const std::shared_ptr<BufferGeometry>& shape, const Places& places,
                                       std::optional<PlantLevel::Band> in, PlantLevel::Band out, bool toStands = false) {
                    add(levels_.emplace_back(std::make_unique<PlantLevel>(shape, material, places.at, map.half(), in, out, toStands ? &places.stand : nullptr))->mesh);
                };
                // Each stands among many here, so it gives way to its simpler self sooner than one alone.
                auto hands = vegetation::wildPlantDistances(kind.plant);
                for (float& h : hands) h *= 0.65f;
                std::optional<PlantLevel::Band> in;
                for (int l = 0; l < 3; ++l) {
                    const PlantLevel::Band out{0.85f * hands[l], 1.15f * hands[l]};
                    for (int seed = 0; seed < kSeeds; ++seed) {
                        const auto& places = *singles[static_cast<size_t>(seed)];
                        if (!places.at.empty()) level(vegetation::makeWildPlant(kind.plant, seed, l), places, in, out, l == 2);
                    }
                    in = out;
                }
                // Farther off a tile is one mesh, of the same plants.
                for (int f = 0; f < steps; ++f) {
                    const auto& places = *stands[static_cast<size_t>(f)];
                    if (places.at.empty()) continue;
                    const std::vector<vegetation::WildPlantPlace> on(tile.begin(), tile.begin() + static_cast<std::ptrdiff_t>(held(f + 1)));
                    level(vegetation::mergeWildPlants(kind.plant, on), places, in, {0.72f * kind.reach, kind.reach});
                }
            }
        }

        void update(const Vector3& camera, const Frustum* view) {
            for (const auto& level : levels_) level->update(camera, view);
        }

    private:
        // Single plants, or stands of them.
        struct Places {
            std::vector<Matrix4> at;
            std::vector<Vector3> stand;// where the stand is that each single plant is of
        };
        struct Kind {
            vegetation::WildPlant plant;
            float densest;// the most of it a square metre holds
            float smallest, largest;
            float reach;// how far off it is drawn (m)
        };
        static constexpr int kSeeds = 2;
        static constexpr std::array<Kind, 11> kinds{{
                {vegetation::WildPlant::Grass, 6.f, 0.8f, 1.25f, 90.f},
                {vegetation::WildPlant::MeadowGrass, 4.f, 0.7f, 1.1f, 95.f},
                {vegetation::WildPlant::HairGrass, 2.5f, 0.8f, 1.2f, 70.f},
                {vegetation::WildPlant::Moss, 4.f, 0.9f, 2.f, 50.f},
                {vegetation::WildPlant::Bracken, 1.4f, 0.8f, 1.2f, 100.f},
                {vegetation::WildPlant::Fireweed, 1.4f, 0.8f, 1.15f, 100.f},
                {vegetation::WildPlant::Heather, 3.2f, 1.f, 1.6f, 90.f},
                {vegetation::WildPlant::Buttercup, 1.6f, 0.85f, 1.2f, 70.f},
                {vegetation::WildPlant::Daisy, 1.6f, 0.85f, 1.2f, 70.f},
                {vegetation::WildPlant::Cranesbill, 1.f, 0.9f, 1.2f, 70.f},
                {vegetation::WildPlant::Bilberry, 1.4f, 0.85f, 1.25f, 60.f},
        }};
        std::deque<Places> plants_;// the levels read them
        std::vector<std::unique_ptr<PlantLevel>> levels_;

        // How many of a kind a square metre holds here, as a share of the most.
        [[nodiscard]] static float density(int kind, const Ground& g, float x, float z) {
            const float soil = 1.f - ramp(0.3f, 0.6f, g.steep);
            const float light = 1.f - 0.92f * ramp(0.1f, 0.8f, g.needles);// little grows in the litter
            const float dry = ramp(0.05f, 0.45f, -g.wet);
            const float patch = noise(x * 0.19f, z * 0.19f, 31 + kind);
            using vegetation::WildPlant;
            switch (kinds[static_cast<size_t>(kind)].plant) {
                case WildPlant::Grass: return soil * light * (1.f - 0.75f * dry) * (0.6f + 0.35f * g.open + 0.3f * patch) * (1.f - 0.25f * g.leaves);
                case WildPlant::MeadowGrass: return soil * light * (1.f - dry) * ramp(0.35f, 0.9f, g.open) * ramp(0.42f, 0.66f, patch);
                case WildPlant::HairGrass: return soil * light * (0.08f + 0.92f * dry) * ramp(0.3f, 0.6f, patch);
                case WildPlant::Moss: return soil * (1.f - dry) * ramp(0.2f, 0.7f, g.needles) * ramp(0.42f, 0.62f, patch);
                case WildPlant::Bracken: return soil * ramp(0.f, 0.45f, g.wet) * (0.25f + 0.75f * std::max(0.7f * g.needles, g.leaves)) * ramp(0.5f, 0.7f, patch);
                case WildPlant::Fireweed: return soil * light * ramp(0.1f, 0.5f, g.open) * (1.f - 0.85f * ramp(0.85f, 1.f, g.open)) * ramp(0.56f, 0.72f, patch);
                case WildPlant::Heather: return soil * dry * (1.f - 0.4f * g.needles) * ramp(0.54f, 0.8f, patch);
                case WildPlant::Bilberry:
                    return soil * (dry * (1.f - 0.45f * g.open) + 0.8f * ramp(0.15f, 0.8f, g.needles) * (1.f - ramp(0.2f, 0.6f, g.wet))) *
                           ramp(0.3f, 0.6f, patch + 0.3f * dry);
                default: return soil * light * (0.12f + 0.88f * g.open) * (1.f - dry) * ramp(0.52f, 0.74f, patch);
            }
        }

        // `many` places in a square of `side` metres round the origin, each new
        // one the farthest of so many tries from those before it, also those of
        // the tile beside: the more tries, the evener. The first few of them are
        // spread over all of the tile.
        [[nodiscard]] static std::vector<vegetation::WildPlantPlace> layTile(int kind, int many, float side, int tries) {
            const Kind& of = kinds[static_cast<size_t>(kind)];
            const int s = 1000 + 97 * kind;
            const auto apart = [&](float a, float b) {
                const float d = std::abs(a - b);
                return std::min(d, side - d);
            };
            std::vector<Vector2> spots;
            std::vector<vegetation::WildPlantPlace> places;
            Quaternion q;
            for (int n = 0; n < many; ++n) {
                Vector2 best;
                float farthest = -1.f;
                for (int c = 0; c < tries; ++c) {
                    const Vector2 spot((hash(n, c, s) - 0.5f) * side, (hash(n, c, s + 1) - 0.5f) * side);
                    float nearest = side;
                    for (const auto& other : spots) nearest = std::min(nearest, std::hypot(apart(spot.x, other.x), apart(spot.y, other.y)));
                    if (nearest > farthest) {
                        farthest = nearest;
                        best = spot;
                    }
                }
                spots.push_back(best);
                const float grown = of.smallest + (of.largest - of.smallest) * hash(n, 0, s + 2);
                q.setFromAxisAngle({0.f, 1.f, 0.f}, 6.2831853f * hash(n, 0, s + 3));
                auto& place = places.emplace_back();
                place.seed = n % kSeeds;
                place.at.compose({best.x, 0.f, best.y}, q, {grown, grown, grown});
            }
            return places;
        }
    };

}// namespace forestfloor

#endif
