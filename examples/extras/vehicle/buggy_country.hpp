// The country of the buggy demo: a heath between low hills, under the mountains of forest_demo, with a dirt track
// round it. The track has a jump and a row of whoops, and beside it lies an open yard with bumps to twist over,
// boulders and a mound to climb.
#ifndef THREEPP_EXAMPLES_BUGGY_COUNTRY_HPP
#define THREEPP_EXAMPLES_BUGGY_COUNTRY_HPP

#include "../vegetation/forest_mountains.hpp"

#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/threepp.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace buggydemo {

    using namespace threepp;

    inline float noise(float x, float z, float size, float layer) {
        static const math::ImprovedNoise n;
        return n.noise(x / size, layer, z / size);
    }

    inline float ramp(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }

    using Rgb = std::array<float, 3>;

    inline Rgb mix(const Rgb& a, const Rgb& b, float t) { return {mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)}; }

    // A plant for far off, where its blades and sprigs are thinner than a pixel. Lit each by the way it faces, bright ones
    // beside dark ones, they would flicker there with every move of the camera. These are all lit as level ground is.
    // `sheets`: its leaves are single, and get their other faces here, or they would be lit from below.
    inline std::shared_ptr<BufferGeometry> evenlyLit(const BufferGeometry& plant, bool sheets) {
        auto out = plant.clone();
        if (sheets) {
            auto index = plant.getIndex()->array();
            for (std::size_t i = 0, n = index.size(); i < n; i += 3) {
                const auto a = index[i], b = index[i + 1], c = index[i + 2];
                index.insert(index.end(), {a, c, b});
            }
            out->setIndex(index);
        }
        auto& normals = out->getAttribute<float>("normal")->array();
        for (std::size_t i = 0; i < normals.size(); ++i) normals[i] = i % 3 == 1 ? 1.f : 0.f;
        return out;
    }

    // A way through the country, a point for every metre of it.
    class Way {

    public:
        std::vector<Vector3> points;

        Way(const std::vector<Vector3>& through, bool closed): closed_(closed) {

            const CatmullRomCurve3 curve(through, closed);
            points = curve.getSpacedPoints(static_cast<unsigned int>(std::lround(curve.getLength())));
            if (closed) points.pop_back();// the first one again
            near_.assign(kSide * kSide, -1);
            std::vector<float> away(near_.size(), kReach);
            for (int i = 0; i < static_cast<int>(points.size()); ++i) {
                const int cx = column(points[i].x), cz = column(points[i].z), r = static_cast<int>(kReach);
                for (int z = std::max(cz - r, 0); z <= std::min(cz + r, kSide - 1); ++z) {
                    for (int x = std::max(cx - r, 0); x <= std::min(cx + r, kSide - 1); ++x) {
                        const auto c = static_cast<std::size_t>(z) * kSide + x;
                        const float d = std::hypot(static_cast<float>(x) - kHalf + 0.5f - points[i].x, static_cast<float>(z) - kHalf + 0.5f - points[i].z);
                        if (d < away[c]) {
                            away[c] = d;
                            near_[c] = i;
                        }
                    }
                }
            }
        }

        struct Place {
            float along; // metres from its beginning
            float aside; // to the left of its middle
        };
        // For a place at most some ten metres off it.
        [[nodiscard]] std::optional<Place> at(float x, float z) const {

            const int cx = column(x), cz = column(z);
            if (cx < 0 || cz < 0 || cx >= kSide || cz >= kSide) return std::nullopt;
            const int middle = near_[static_cast<std::size_t>(cz) * kSide + cx];
            if (middle < 0) return std::nullopt;
            std::optional<Place> best;
            float closest = kReach * kReach;
            for (int k = middle - 2; k < middle + 2; ++k) {
                if (!closed_ && (k < 0 || k + 1 >= static_cast<int>(points.size()))) continue;
                const auto &a = point(k), &b = point(k + 1);
                const float dx = b.x - a.x, dz = b.z - a.z, l2 = dx * dx + dz * dz;
                const float t = std::clamp(((x - a.x) * dx + (z - a.z) * dz) / l2, 0.f, 1.f);
                const float ox = x - a.x - t * dx, oz = z - a.z - t * dz, d2 = ox * ox + oz * oz;
                if (d2 >= closest) continue;
                closest = d2;
                best = Place{static_cast<float>(k) + t, std::copysign(std::sqrt(d2), ox * dz - oz * dx)};
            }
            return best;
        }

        [[nodiscard]] const Vector3& point(int i) const {
            const int n = static_cast<int>(points.size());
            return points[closed_ ? (i % n + n) % n : std::clamp(i, 0, n - 1)];
        }

        // One value a metre, between them and round the end.
        [[nodiscard]] float read(const std::vector<float>& values, float along) const {
            const int n = static_cast<int>(values.size()), i = static_cast<int>(std::floor(along));
            const auto value = [&](int k) { return values[closed_ ? (k % n + n) % n : std::clamp(k, 0, n - 1)]; };
            return mix(value(i), value(i + 1), along - static_cast<float>(i));
        }

        // How much it turns at each point, 1/m, to the left.
        [[nodiscard]] std::vector<float> bends() const {
            std::vector<float> out;
            for (int i = 0; i < static_cast<int>(points.size()); ++i) {
                const auto &a = point(i - 4), &b = point(i), &c = point(i + 4);
                const float turned = std::remainder(std::atan2(c.x - b.x, c.z - b.z) - std::atan2(b.x - a.x, b.z - a.z), math::TWO_PI);
                out.push_back(turned / 4.f);
            }
            return out;
        }

        // The mean of what `value` says of the points up to `reach` metres to both sides, the nearest weighing most.
        template<class Value>
        [[nodiscard]] std::vector<float> smoothed(int reach, Value&& value) const {
            std::vector<float> raw, out;
            for (int i = 0; i < static_cast<int>(points.size()); ++i) raw.push_back(value(i));
            for (int i = 0; i < static_cast<int>(points.size()); ++i) {
                float sum = 0.f, all = 0.f;
                for (int k = -reach; k <= reach; ++k) {
                    const float w = 0.5f + 0.5f * std::cos(math::PI * static_cast<float>(k) / static_cast<float>(reach + 1));
                    sum += w * read(raw, static_cast<float>(i + k));
                    all += w;
                }
                out.push_back(sum / all);
            }
            return out;
        }

    private:
        static constexpr int kSide = 240;
        static constexpr float kHalf = 120.f, kReach = 13.f;
        bool closed_;
        std::vector<int> near_;// of each square metre, the closest point

        static int column(float x) { return static_cast<int>(std::floor(x + kHalf)); }
    };

    class Country {

    public:
        static constexpr float size = 240.f;

        std::shared_ptr<Group> scene = Group::create();// all there is to see
        std::shared_ptr<Mesh> ground, outskirts;// where the track is, and on from there to the mountains
        // Rocks and trunks to run into, each a mesh of few triangles. Not to be drawn.
        std::shared_ptr<Group> solid = Group::create();
        Way track;
        float whoops, jump;// where they begin along it

        explicit Country(const Vector3& toSun): track(kTrack, true), whoops(track.at(-19.f, 65.f)->along), jump(track.at(-12.f, -69.f)->along), spur_(kSpur, false), toSun_(toSun) {

            const auto trackBends = track.bends();
            bank_ = track.smoothed(8, [&](int i) { return std::clamp(-2.6f * trackBends[i], -0.13f, 0.13f); });
            trackLevel_ = track.smoothed(14, [&](int i) { return land(track.points[i].x, track.points[i].z); });
            yardLevel_ = 0.25f * (land(48, 40) + land(66, 40) + land(48, 58) + land(66, 58));
            spurLevel_ = spur_.smoothed(7, [&](int i) { return withTrack(spur_.points[i].x, spur_.points[i].z); });
            for (std::size_t i = 0; i < track.points.size(); ++i) trackLevel_[i] += feature(static_cast<float>(i));

            heights_.resize(static_cast<std::size_t>(kCells + 1) * (kCells + 1));
            ThreadPool::shared().parallelFor(0, kCells + 1, [&](int row) {
                for (int column = 0; column <= kCells; ++column) heights_[static_cast<std::size_t>(row) * (kCells + 1) + column] = shape(static_cast<float>(column) * kCell - 0.5f * size, static_cast<float>(row) * kCell - 0.5f * size);
            });
            for (auto& p : track.points) p.y = heightAt(p.x, p.z);

            // Growing the trees, breaking the rocks and wearing down the mountains takes longest, the ground is made
            // meanwhile.
            forestmountains::Options range;
            range.ground = land;
            range.groundHalf = 0.5f * size;
            range.groundEdge = kCells;
            range.toSun = toSun;
            range.haze = Color(0.36f, 0.47f, 0.60f);
            range.hazeTowardSun = Color(0.62f, 0.66f, 0.68f);
            range.hazeDepth = 420.f;
            range.rock = std::string(DATA_FOLDER) + "/models/fjord/terrain/rock_albedo.webp";
            auto mountains = std::async(std::launch::async, [&range] { return forestmountains::bake(range); });
            auto trees = std::async(std::launch::async, growTrees);
            auto rocks = std::async(std::launch::async, breakRocks);
            layGround();
            const auto around = forestmountains::build(range, mountains.get());
            outskirts = std::dynamic_pointer_cast<Mesh>(around->children.back()->shared_from_this());
            outskirts->setMaterial(paintOutskirts());
            outskirts->receiveShadow = true;
            scene->add(around);
            strewRocks(rocks.get());
            plantTrees(trees.get());
            growPlants();
        }

        // Before each frame: every plant and stone in the form for how far off it is. `view`: only what is in it. For a
        // renderer that finds that out itself, none.
        void update(const Vector3& camera, const Frustum* view) {
            for (const auto& field : fields_) field->update(camera, view != nullptr, view);
        }

        // Of the ground as it is drawn.
        [[nodiscard]] float heightAt(float x, float z) const {
            const float u = std::clamp((x + 0.5f * size) / kCell, 0.f, static_cast<float>(kCells) - 0.001f), v = std::clamp((z + 0.5f * size) / kCell, 0.f, static_cast<float>(kCells) - 0.001f);
            const int i = static_cast<int>(u), j = static_cast<int>(v);
            const float s = u - static_cast<float>(i), t = v - static_cast<float>(j);
            const float a = at(i, j), b = at(i + 1, j), c = at(i, j + 1), d = at(i + 1, j + 1);
            return s + t < 1.f ? a + s * (b - a) + t * (c - a) : d + (1.f - s) * (c - d) + (1.f - t) * (b - d);
        }

        // How much of a place is bare soil: 1 on the track, 0 in the heath.
        [[nodiscard]] float bare(float x, float z) const {
            const float ragged = 0.9f * noise(x, z, 3.1f, 21.f) + 0.5f * noise(x, z, 1.1f, 22.f);
            float most = 0.f;
            if (const auto p = track.at(x, z)) most = ramp(3.3f, 2.1f, std::abs(p->aside) + ragged);
            if (const auto p = spur_.at(x, z)) most = std::max(most, ramp(2.9f, 1.8f, std::abs(p->aside) + ragged));
            return std::max(most, ramp(23.f, 19.f, std::hypot(x - kYard.x, z - kYard.y) + 2.5f * ragged + 5.f * noise(x, z, 14.f, 23.f)));
        }

        // Where the yard is level: room for things to stand.
        static constexpr float yardX = 50.f, yardZ = 56.f;

    private:
        static constexpr int kCells = 600;
        static constexpr float kCell = size / kCells;
        inline static const Vector2 kYard{57.f, 48.f};
        inline static const Vector2 kMound{74.f, 56.f};
        static constexpr float kTwistX = 41.f, kTwistZ = 38.f;
        inline static const std::vector<Vector3> kTrack{{6, 0, 4}, {7, 0, 32}, {-1, 0, 54}, {-20, 0, 65}, {-50, 0, 65}, {-71, 0, 54}, {-78, 0, 32}, {-62, 0, 10}, {-60, 0, -14}, {-67, 0, -38}, {-51, 0, -62}, {-22, 0, -69}, {12, 0, -69}, {42, 0, -68}, {66, 0, -54}, {72, 0, -32}, {56, 0, -15}, {34, 0, -21}, {15, 0, -18}};
        inline static const std::vector<Vector3> kSpur{{7.2f, 0, 26}, {17, 0, 35}, {34, 0, 34}, {48, 0, 42}, {62, 0, 30}, {60, 0, 10}, {57, 0, -13}};

        Way spur_;
        Vector3 toSun_;
        std::vector<float> trackLevel_, spurLevel_, bank_, heights_;
        float yardLevel_ = 0.f;

        [[nodiscard]] float at(int column, int row) const { return heights_[static_cast<std::size_t>(row) * (kCells + 1) + column]; }

        // Before anyone drove there: rolling ground, rough underfoot, inside a ring of hills and saddles.
        static float land(float x, float z) {
            const float out = fromMiddle(x, z);
            const float hill = ramp(78.f + 10.f * noise(x, z, 34.f, 3.f), 110.f, out) * ramp(230.f, 122.f, out);
            const float tops = std::max(0.25f, 1.f + 0.9f * noise(x, z, 47.f, 9.f) + 0.35f * noise(x, z, 19.f, 10.f));
            return 6.f * noise(x, z, 92.f, 0.4f) + 2.2f * noise(x, z, 37.f, 5.f) + 11.f * hill * tops +
                   (1.f + 1.6f * hill) * (0.34f * noise(x, z, 9.5f, 12.f) + 0.15f * noise(x, z, 3.9f, 15.f));
        }

        // Metres out on a square with round corners.
        static float fromMiddle(float x, float z) { return std::pow(std::pow(std::abs(x), 4.f) + std::pow(std::abs(z), 4.f), 0.25f); }

        // What was built on the straights of the track: metres up, by the way along it.
        [[nodiscard]] float feature(float along) const {
            const float w = along - whoops, j = along - jump;
            if (w > 0.f && w < 30.f) return 0.19f * (1.f - std::cos(math::TWO_PI * w / 6.f)) * ramp(0.f, 5.f, w) * ramp(30.f, 25.f, w);
            if (j <= 0.f) return 0.f;
            return j < 9.f ? 1.25f * std::pow(j / 9.f, 1.4f) : 1.25f * ramp(26.f, 13.f, j);
        }

        [[nodiscard]] float withTrack(float x, float z) const {
            const float wild = land(x, z);
            const auto p = track.at(x, z);
            if (!p) return wild;
            const float aside = std::abs(p->aside), here = ramp(8.5f, 2.6f, aside);
            const float level = track.read(trackLevel_, p->along) + track.read(bank_, p->along) * std::clamp(p->aside, -3.5f, 3.5f);
            return mix(wild, level + 0.07f * noise(x, z, 2.6f, 31.f) + 0.05f * noise(x, z, 6.f, 33.f), here);
        }

        [[nodiscard]] float shape(float x, float z) const {

            float h = withTrack(x, z);
            const auto on = track.at(x, z);
            const float off = on ? ramp(2.4f, 7.f, std::abs(on->aside)) : 1.f;
            if (const auto p = spur_.at(x, z)) h = mix(h, spur_.read(spurLevel_, p->along) + 0.08f * noise(x, z, 2.8f, 35.f), off * ramp(7.f, 2.3f, std::abs(p->aside)));

            const float yard = off * ramp(31.f, 19.f, std::hypot(x - kYard.x, z - kYard.y));
            if (yard <= 0.f) return h;
            float up = yardLevel_ + 0.10f * noise(x, z, 4.2f, 37.f);
            const float mound = std::hypot(x - kMound.x, z - kMound.y) / (11.5f + 1.5f * noise(x, z, 8.f, 39.f));
            if (mound < 1.f) up += 2.4f * (1.f + std::cos(math::PI * mound));
            for (int k = 0; k < 10; ++k) {// left and right by turns, a wheelbase apart
                const float dx = x - kTwistX - (k % 2 ? 0.8f : -0.8f), dz = z - kTwistZ - 2.5f * static_cast<float>(k);
                up += 0.36f * std::exp(-(dx * dx + dz * dz) / 0.42f);
            }
            return mix(h, up, yard);
        }

        [[nodiscard]] Rgb colourAt(float x, float z) const {

            const float broad = noise(x, z, 27.f, 41.f), mid = noise(x, z, 5.f, 42.f) + 0.6f * noise(x, z, 2.1f, 43.f);
            const float fine = noise(x, z, 0.8f, 44.f) + 0.7f * noise(x, z, 0.31f, 45.f);

            Rgb turf = mix(Rgb{0.33f, 0.38f, 0.17f}, Rgb{0.53f, 0.49f, 0.28f}, ramp(-0.3f, 0.35f, 0.8f * broad + 0.5f * mid + 0.45f * fine));
            // heather, its blossom over brown twigs
            const Rgb ling = mix(Rgb{0.25f, 0.20f, 0.15f}, Rgb{0.42f, 0.27f, 0.36f}, ramp(-0.25f, 0.45f, fine + 0.4f * mid));
            turf = mix(turf, ling, 0.9f * ramp(0.08f, 0.17f, heath(x, z) + 0.10f * mid + 0.09f * fine));

            Rgb soil = mix(Rgb{0.44f, 0.36f, 0.27f}, Rgb{0.56f, 0.48f, 0.37f}, ramp(-0.4f, 0.45f, 0.6f * broad + 0.6f * mid + 0.25f * fine));
            soil = mix(soil, Rgb{0.47f, 0.44f, 0.40f}, 0.6f * ramp(0.1f, 0.5f, noise(x, z, 3.4f, 47.f) + 0.4f * fine));
            float bald = bare(x, z);
            const auto wheels = [&](const std::optional<Way::Place>& p) {
                if (!p) return;
                const float a = std::abs(p->aside + 0.12f * noise(x, z, 7.f, 49.f));
                const float rut = ramp(0.42f, 0.12f, std::abs(a - 0.8f));
                soil = mix(soil, Rgb{0.60f, 0.52f, 0.41f}, 0.55f * rut);
                bald *= 1.f - 0.55f * ramp(0.42f, 0.1f, a) * ramp(-0.15f, 0.35f, mid + 0.3f * fine);// grass keeps to the middle
            };
            wheels(track.at(x, z));
            wheels(spur_.at(x, z));

            auto out = mix(turf, soil, ramp(0.3f, 0.7f, bald + 0.18f * fine));
            for (auto& c : out) c *= 1.f + 0.10f * fine;
            return out;
        }

        // Where heather grows, above 0.1 or so.
        static float heath(float x, float z) { return noise(x, z, 19.f, 51.f) + 0.45f * noise(x, z, 6.5f, 52.f); }

        void layGround() {

            constexpr int n = kCells + 1;
            std::vector<float> positions, uvs;
            positions.reserve(3 * heights_.size());
            uvs.reserve(2 * heights_.size());
            for (int row = 0; row < n; ++row) {
                for (int column = 0; column < n; ++column) {
                    positions.insert(positions.end(), {static_cast<float>(column) * kCell - 0.5f * size, at(column, row), static_cast<float>(row) * kCell - 0.5f * size});
                    uvs.insert(uvs.end(), {static_cast<float>(column) / kCells, 1.f - static_cast<float>(row) / kCells});
                }
            }
            std::vector<unsigned int> index;
            index.reserve(6 * static_cast<std::size_t>(kCells) * kCells);
            for (unsigned int row = 0; row < kCells; ++row) {
                for (unsigned int column = 0; column < kCells; ++column) {
                    const unsigned int a = row * n + column, b = a + 1, c = a + n, d = c + 1;
                    index.insert(index.end(), {a, c, b, b, c, d});
                }
            }
            auto geometry = BufferGeometry::create();
            geometry->setAttribute("position", FloatBufferAttribute::create(std::move(positions), 3));
            geometry->setAttribute("uv", FloatBufferAttribute::create(std::move(uvs), 2));
            geometry->setIndex(std::move(index));
            geometry->computeVertexNormals();

            ground = Mesh::create(geometry, paint(size, 0.f, 0.51f * size));
            ground->castShadow = ground->receiveShadow = true;
            scene->add(ground);
        }

        [[nodiscard]] std::shared_ptr<Material> paintOutskirts() const { return paint(2000.f, 0.48f * size, 920.f); }

        // A map of `width` metres, of the places between `from` and `to` from the middle.
        [[nodiscard]] std::shared_ptr<Material> paint(float width, float from, float to) const {

            constexpr int map = 4096;
            std::vector<unsigned char> colours(static_cast<std::size_t>(map) * map * 4, 255), shares(colours.size() / 4, 255);
            ThreadPool::shared().parallelFor(0, map, [&](int row) {
                const float z = (0.5f - (static_cast<float>(row) + 0.5f) / map) * width;
                for (int column = 0; column < map; ++column) {
                    const float x = ((static_cast<float>(column) + 0.5f) / map - 0.5f) * width;
                    if (const float out = std::max(std::abs(x), std::abs(z)); out < from || out > to) continue;
                    const auto c = colourAt(x, z);
                    auto* to = &colours[(static_cast<std::size_t>(row) * map + column) * 4];
                    for (int k = 0; k < 3; ++k) to[k] = static_cast<unsigned char>(255.f * std::clamp(c[k], 0.f, 1.f));
                }
            });
            // Blades where it is green or straw, stones where it is bare.
            ThreadPool::shared().parallelFor(0, map / 2, [&](int row) {
                for (int column = 0; column < map / 2; ++column) {
                    const auto* c = &colours[(static_cast<std::size_t>(2 * row) * map + 2 * column) * 4];
                    const float grey = static_cast<float>(c[2]) / std::max(1.f, static_cast<float>(c[1]));
                    auto* to = &shares[(static_cast<std::size_t>(row) * (map / 2) + column) * 4];
                    to[1] = static_cast<unsigned char>(255.f * ramp(0.62f, 0.76f, grey));
                    to[0] = static_cast<unsigned char>(255 - to[1]);
                }
            });
            const auto texture = [](std::vector<unsigned char> texels, int side, ColorSpace space) {
                auto t = DataTexture::create(ImageData{std::move(texels)}, side, side);
                t->colorSpace = space;
                t->magFilter = Filter::Linear;
                t->minFilter = Filter::LinearMipmapLinear;
                t->generateMipmaps = true;
                t->anisotropy = 8;
                t->needsUpdate();
                return t;
            };
            auto material = MeshStandardMaterial::create();
            material->roughness = 1.f;
            material->map = texture(std::move(colours), map, ColorSpace::sRGB);
            terrain::addGrain(*material, terrain::Grain::Turf, terrain::Grain::Stones, texture(std::move(shares), map / 2, ColorSpace::NoColorSpace));
            return material;
        }

        // --- rocks

        struct RockKind {
            terrain::Rock rock;
            float size;
            bool small;// too small to stop a wheel
        };

        static std::vector<RockKind> breakRocks() {

            using namespace terrain;
            struct Wanted {
                RockShape shape;
                RockLook look;
                float size;
                int texture;
            };
            const Wanted wanted[] = {{RockShape::Boulder, RockLook::Weathered, 1.5f, 1024}, {RockShape::Boulder, RockLook::Lichened, 1.2f, 1024}, {RockShape::Block, RockLook::Lichened, 1.6f, 1024}, {RockShape::Outcrop, RockLook::Lichened, 5.f, 2048}, {RockShape::Cobble, RockLook::Weathered, 0.3f, 512}, {RockShape::Block, RockLook::Weathered, 0.28f, 512}};
            std::vector<std::future<RockKind>> work;
            std::uint64_t seed = 60;
            for (const auto& w : wanted) {
                RockParams p;
                p.shape = w.shape;
                p.size = w.size;
                p.textureSize = w.texture;
                p.seed = ++seed;
                p.dress(w.look);
                work.push_back(std::async(std::launch::async, [p] { return RockKind{makeRock(p), p.size, p.size < 0.5f}; }));
            }
            std::vector<RockKind> out;
            for (auto& w : work) out.push_back(w.get());
            return out;
        }

        void strewRocks(const std::vector<RockKind>& kinds) {

            math::Rng rng(17);
            std::vector<std::vector<Matrix4>> places(kinds.size());
            const auto put = [&](std::size_t kind, float x, float z, float scale, float sunk) {
                // It lies on the slope, and as deep in it as the ground falls away under its edge.
                const float r = 0.45f * kinds[kind].size * scale, here = heightAt(x, z);
                const Vector3 up = Vector3(heightAt(x - r, z) - heightAt(x + r, z), 2.f * r, heightAt(x, z - r) - heightAt(x, z + r)).normalize();
                float hollow = 0.f;
                for (int k = 0; k < 8; ++k) {
                    const float a = 0.25f * math::PI * static_cast<float>(k), dx = r * std::cos(a), dz = r * std::sin(a);
                    hollow = std::max(hollow, here - (up.x * dx + up.z * dz) / up.y - heightAt(x + dx, z + dz));
                }
                Quaternion q, turned;
                turned.setFromAxisAngle({0.f, 1.f, 0.f}, rng.nextFloat(0.f, math::TWO_PI));
                q.setFromUnitVectors({0.f, 1.f, 0.f}, up).multiply(turned);
                const Vector3 at = Vector3(x, here, z).addScaledVector(up, -sunk - hollow);
                Matrix4 m;
                m.compose(at, q, {scale, scale, scale});
                places[kind].push_back(m);
                if (kinds[kind].small) return;
                const auto& levels = kinds[kind].rock.levels;
                auto body = Mesh::create(levels[std::min<std::size_t>(levels.size() - 1, kinds[kind].size > 3.f ? 2 : 3)]);
                body->position.copy(at);
                body->quaternion.copy(q);
                body->scale.set(scale, scale, scale);
                solid->add(body);
                stones_.emplace_back(x, z, 0.5f * kinds[kind].size * scale);
            };
            const auto wild = [&](float x, float z) {
                const auto on = track.at(x, z), by = spur_.at(x, z);
                return bare(x, z) < 0.05f && (!on || std::abs(on->aside) > 7.f) && (!by || std::abs(by->aside) > 5.f) && std::hypot(x - 6.f, z - 4.f) > 11.f;
            };

            // To climb over, in the yard: only their backs show.
            for (int i = 0; i < 26; ++i) {
                const float x = 53.f + 13.f * rng.nextFloat(), z = 33.5f + 5.f * rng.nextFloat(), scale = rng.nextFloat(0.45f, 0.95f);
                const bool room = std::none_of(stones_.begin(), stones_.end(), [&](const Vector3& s) { return std::hypot(s.x - x, s.y - z) < 0.62f * s.z + 0.35f; });
                if (room) put(static_cast<std::size_t>(i % 2), x, z, scale, scale * rng.nextFloat(0.22f, 0.42f));
            }
            for (int i = 0, found = 0; i < 900 && found < 78; ++i) {
                const float x = rng.nextFloat(-100.f, 100.f), z = rng.nextFloat(-100.f, 100.f);
                if (!wild(x, z) || noise(x, z, 24.f, 61.f) < 0.05f || std::any_of(stones_.begin(), stones_.end(), [&](const Vector3& s) { return std::hypot(s.x - x, s.y - z) < s.z + 4.f; })) continue;
                put(static_cast<std::size_t>(rng.nextInt(0, 2)), x, z, rng.nextFloat(0.4f, 1.f) * (rng.nextFloat() < 0.15f ? 1.7f : 1.f), 0.05f);
                ++found;
            }
            for (const auto& p : {Vector2(-14, 26), Vector2(30, -48), Vector2(-38, -20), Vector2(-90, 60), Vector2(92, -52), Vector2(24, 92), Vector2(-20, -94), Vector2(-44, 90), Vector2(94, 6), Vector2(-96, -22), Vector2(48, -95)}) put(3, p.x, p.y, rng.nextFloat(0.8f, 1.3f), 0.25f);
            // Stones along the track and round the large ones.
            for (int i = 0; i < 1500; ++i) {
                float x, z;
                if (i % 2) {
                    const auto& p = track.points[static_cast<std::size_t>(rng.nextInt(0, static_cast<int>(track.points.size()) - 1))];
                    const float a = rng.nextFloat(0.f, math::TWO_PI), d = rng.nextFloat(1.f, 7.f);
                    x = p.x + d * std::cos(a);
                    z = p.z + d * std::sin(a);
                    if (const auto on = track.at(x, z); on && std::abs(on->aside) < 1.9f) continue;
                } else {
                    const auto& s = stones_[static_cast<std::size_t>(rng.nextInt(0, static_cast<int>(stones_.size()) - 1))];
                    const float a = rng.nextFloat(0.f, math::TWO_PI), d = s.z * rng.nextFloat(0.8f, 1.1f) + 1.6f * rng.nextFloat() * rng.nextFloat();
                    x = s.x + d * std::cos(a);
                    z = s.y + d * std::sin(a);
                }
                put(4 + static_cast<std::size_t>(i / 2 % 2), x, z, rng.nextFloat(0.25f, 0.8f), 0.02f);
            }
            for (std::size_t k = 0; k < kinds.size(); ++k) {
                const auto& rock = kinds[k].rock;
                if (kinds[k].small) {
                    strew(std::move(places[k]), {{rock.levels[0], rock.material, 11.f}, {rock.levels[1], rock.material, 17.f}, {rock.levels[2], rock.material, kFar}});
                    continue;
                }
                std::vector<vegetation::TreeLevel> levels;
                for (std::size_t l = 0; l < rock.levels.size(); ++l) {
                    // Each where its triangles are some three pixels across. The second is cut from 96 quads a side, which go twice across it.
                    const float edge = kinds[k].size / static_cast<float>(96 >> l);
                    levels.push_back({rock.levels[l], nullptr, rock.material, nullptr, l == 0 ? 0.f : 0.5f * edge * 1160.f / 3.f});
                }
                scene->add(vegetation::makeStand(levels, places[k], 5.f));
            }
        }

        // --- trees and plants

        struct TreeKind {
            std::vector<vegetation::TreeLevel> levels;
            float trunk;
        };

        static std::vector<TreeKind> growTrees() {

            std::vector<std::future<TreeKind>> work;
            for (const int preset : {4, 4, 2, 2, 6, 6}) {// pines, birches and grey willow
                const auto seed = 31u + static_cast<unsigned int>(work.size());
                work.push_back(std::async(std::launch::async, [preset, seed] {
                    vegetation::TreeParams p;
                    vegetation::applyPreset(preset, p);
                    p.seed = seed;
                    TreeKind kind{vegetation::buildTreeLevels(p, vegetation::makeTreeSkin(p)), p.trunkRadius};
                    // Each form lasts until its leaves are two pixels long, which is sooner than for a tree of full
                    // size: these are planted smaller.
                    const std::array<float, 4> lasts{1.f, 0.75f, 0.75f, 0.55f};
                    for (std::size_t l = 0; l < lasts.size(); ++l) kind.levels[l].distance *= lasts[l];
                    return kind;
                }));
            }
            std::vector<TreeKind> out;
            for (auto& w : work) out.push_back(w.get());
            return out;
        }

        // In groups at the foot of the hills, and never up on their crests. The willows keep to the hollows.
        void plantTrees(const std::vector<TreeKind>& kinds) {

            math::Rng rng(23);
            std::vector<std::vector<Matrix4>> places(kinds.size());
            std::vector<Vector2> taken;
            for (int i = 0; i < 9000 && taken.size() < 130; ++i) {
                const float x = rng.nextFloat(-108.f, 108.f), z = rng.nextFloat(-108.f, 108.f);
                const float out = fromMiddle(x, z);
                const float group = noise(x, z, 30.f, 71.f) + 0.4f * noise(x, z, 9.f, 72.f);
                if (group < 0.12f + 0.3f * ramp(80.f, 62.f, out) + 0.5f * ramp(88.f, 98.f, out)) continue;
                // none whose shade falls on the place where one begins
                const float level = std::hypot(toSun_.x, toSun_.z), sunward = ((x - 8.f) * toSun_.x + (z - 2.f) * toSun_.z) / level, aside = ((x - 8.f) * toSun_.z - (z - 2.f) * toSun_.x) / level;
                if (sunward > -6.f && sunward < 34.f && std::abs(aside) < 11.f) continue;
                if (bare(x, z) > 0.f || std::hypot(x - kYard.x, z - kYard.y) < 30.f) continue;
                if (const auto on = track.at(x, z); on && std::abs(on->aside) < 6.5f) continue;
                if (std::any_of(taken.begin(), taken.end(), [&](const Vector2& t) { return std::hypot(t.x - x, t.y - z) < 3.6f; })) continue;
                if (std::any_of(stones_.begin(), stones_.end(), [&](const Vector3& s) { return std::hypot(s.x - x, s.y - z) < s.z + 0.5f; })) continue;
                taken.emplace_back(x, z);
                const auto kind = static_cast<std::size_t>((noise(x, z, 45.f, 74.f) > 0.f ? 0 : 2) + (rng.nextFloat() < 0.5f));
                const float scale = rng.nextFloat(0.55f, 0.95f);
                Quaternion q;
                q.setFromAxisAngle({0.f, 1.f, 0.f}, rng.nextFloat(0.f, math::TWO_PI));
                Matrix4 m;
                m.compose({x, heightAt(x, z) - 0.1f, z}, q, {scale, scale, scale});
                places[kind].push_back(m);
                auto body = Mesh::create(CylinderGeometry::create(0.8f * kinds[kind].trunk * scale, 1.1f * kinds[kind].trunk * scale, 3.f, 10));
                body->position.set(x, heightAt(x, z) + 1.2f, z);
                solid->add(body);
                stones_.emplace_back(x, z, 0.35f);
            }
            for (int i = 0, found = 0; i < 9000 && found < 90; ++i) {
                const float x = rng.nextFloat(-112.f, 112.f), z = rng.nextFloat(-112.f, 112.f), h = heightAt(x, z);
                const float hollow = 0.25f * (heightAt(x + 7.f, z) + heightAt(x - 7.f, z) + heightAt(x, z + 7.f) + heightAt(x, z - 7.f)) - h;
                if (hollow + 0.5f * noise(x, z, 11.f, 76.f) < 0.36f || bare(x, z) > 0.f || std::hypot(x - kYard.x, z - kYard.y) < 27.f) continue;
                const auto on = track.at(x, z), by = spur_.at(x, z);
                if ((on && std::abs(on->aside) < 6.f) || (by && std::abs(by->aside) < 5.f)) continue;
                if (std::any_of(taken.begin(), taken.end(), [&](const Vector2& t) { return std::hypot(t.x - x, t.y - z) < 2.3f; })) continue;
                if (std::any_of(stones_.begin(), stones_.end(), [&](const Vector3& s) { return std::hypot(s.x - x, s.y - z) < s.z + 0.8f; })) continue;
                taken.emplace_back(x, z);
                Quaternion q;
                q.setFromAxisAngle({0.f, 1.f, 0.f}, rng.nextFloat(0.f, math::TWO_PI));
                const float scale = rng.nextFloat(0.4f, 0.8f);
                Matrix4 m;
                m.compose({x, h - 0.05f, z}, q, {scale, scale, scale});
                places[4 + static_cast<std::size_t>(found++ % 2)].push_back(m);
            }
            for (std::size_t k = 0; k < kinds.size(); ++k) scene->add(vegetation::makeStand(kinds[k].levels, places[k], 8.f));
        }

        // From the nearest place where one is likely to drive.
        [[nodiscard]] float fromWays(float x, float z) const {
            const auto on = track.at(x, z), by = spur_.at(x, z);
            return std::min({on ? std::abs(on->aside) : 99.f, by ? std::abs(by->aside) : 99.f, std::max(0.f, std::hypot(x - kYard.x, z - kYard.y) - 19.f)});
        }

        void growPlants() {

            using vegetation::WildPlant;
            struct Kind {
                WildPlant plant;
                int seed, patch;// how many of them make a patch
            };
            constexpr std::array<Kind, 6> kinds{{{WildPlant::Grass, 3, 16}, {WildPlant::Grass, 4, 16}, {WildPlant::HairGrass, 5, 9}, {WildPlant::Heather, 6, 14}, {WildPlant::Heather, 7, 14}, {WildPlant::Bilberry, 8, 10}}};
            std::array<std::vector<Matrix4>, kinds.size()> plants, patches;
            const auto plant = [](std::vector<Matrix4>& on, float x, float y, float z, float turn, float grown, float riseX, float riseZ) {
                Quaternion q;
                q.setFromAxisAngle({0.f, 1.f, 0.f}, turn);
                vegetation::followSlope(on.emplace_back().compose({x, y, z}, q, {grown, grown, grown}), riseX, riseZ, 1.f);
            };
            constexpr float cell = 0.55f;
            constexpr int n = static_cast<int>(size / cell);
            math::Rng rng(29);
            for (int row = 0; row < n; ++row) {
                for (int column = 0; column < n; ++column) {
                    const float x = (static_cast<float>(column) + rng.nextFloat()) * cell - 0.5f * size, z = (static_cast<float>(row) + rng.nextFloat()) * cell - 0.5f * size;
                    const float chance = rng.nextFloat(), turn = rng.nextFloat(0.f, math::TWO_PI), grown = rng.nextFloat(0.75f, 1.35f);
                    // Only as far from where one drives as they can be told apart.
                    const float away = fromWays(x, z);
                    if (away > 13.f || chance > 1.3f - 0.09f * away) continue;
                    const float bald = bare(x, z);
                    if (bald > 0.35f + 0.4f * chance) continue;
                    if (std::any_of(stones_.begin(), stones_.end(), [&](const Vector3& s) { return std::hypot(s.x - x, s.y - z) < 0.75f * s.z; })) continue;
                    const float heather = heath(x, z);
                    std::size_t kind = chance < 0.5f ? 0 : 1;
                    if (heather > 0.12f) kind = chance < 0.42f ? 3 : chance < 0.84f ? 4 : 2;
                    else if (heather > 0.02f && chance < 0.5f) kind = 5;
                    else if (chance > 0.8f) kind = 2;
                    if (bald > 0.1f && kind > 2) kind = 0;
                    plant(plants[kind], x, heightAt(x, z) - 0.015f, z, turn, grown, heightAt(x + 0.5f, z) - heightAt(x - 0.5f, z), heightAt(x, z + 0.5f) - heightAt(x, z - 0.5f));
                }
            }
            // Further away a dozen of them are one mesh, as far as the hills go.
            constexpr float wide = 2.1f;
            constexpr int m = static_cast<int>(size / wide);
            for (int row = 0; row < m; ++row) {
                for (int column = 0; column < m; ++column) {
                    const float x = (static_cast<float>(column) + rng.nextFloat()) * wide - 0.5f * size, z = (static_cast<float>(row) + rng.nextFloat()) * wide - 0.5f * size;
                    const float chance = rng.nextFloat(), turn = rng.nextFloat(0.f, math::TWO_PI), grown = rng.nextFloat(0.85f, 1.35f);
                    if (std::max(std::abs(x), std::abs(z)) > 0.5f * size - 1.5f || chance > ramp(5.f, 12.f, fromWays(x, z)) || bare(x, z) > 0.02f) continue;
                    if (std::any_of(stones_.begin(), stones_.end(), [&](const Vector3& s) { return std::hypot(s.x - x, s.y - z) < 0.7f * s.z + 0.6f; })) continue;
                    const float heather = heath(x, z), which = rng.nextFloat();
                    const std::size_t kind = heather > 0.12f ? (which < 0.45f ? 3 : which < 0.9f ? 4 : 2) : heather > 0.f && which < 0.5f ? 5 : which < 0.42f ? 0 : which < 0.84f ? 1 : 2;
                    plant(patches[kind], x, heightAt(x, z) - 0.02f, z, turn, grown, 0.4f * (heightAt(x + 1.25f, z) - heightAt(x - 1.25f, z)), 0.4f * (heightAt(x, z + 1.25f) - heightAt(x, z - 1.25f)));
                }
            }

            for (std::size_t k = 0; k < kinds.size(); ++k) {
                const auto& kind = kinds[k];
                const auto hands = vegetation::wildPlantDistances(kind.plant);
                const auto material = vegetation::makeWildPlantMaterial(kind.plant), matt = vegetation::makeWildPlantMaterial(kind.plant);
                matt->roughness = 1.f;
                matt->specularIntensity = 0.f;
                matt->side = Side::Front;
                const auto forms = [&](const auto& grow, float end) {
                    const auto last = grow(3);
                    return std::vector<Form>{{grow(1), material, 0.5f * hands[1]}, {grow(2), material, 0.5f * hands[2]}, {last, material, 32.f}, {evenlyLit(*last, material->side == Side::Double), matt, end}};
                };
                strew(std::move(plants[k]), forms([&](int level) { return vegetation::makeWildPlant(kind.plant, kind.seed, level); }, 80.f));// and then the ground's own colour does
                strew(std::move(patches[k]), forms([&](int level) { return vegetation::makeWildPlantStand(kind.plant, kind.seed, kind.patch, 1.35f, level); }, kFar));
            }
        }

        // Many small things of a kind, each in the form for how far off it is, as forest_demo draws its plants.
        struct Form {
            std::shared_ptr<BufferGeometry> geometry;
            std::shared_ptr<Material> material;
            float until;// metres off
        };
        static constexpr float kFar = 200.f;
        void strew(std::vector<Matrix4> places, const std::vector<Form>& forms) {

            using vegetation::ScatterField;
            std::vector<ScatterField::Place> at;
            for (const auto& place : places) at.push_back({place});
            // Each takes over from the one before it round the distance where that ends.
            std::vector<ScatterField::Level> levels;
            float from = 0.f;
            for (const auto& [geometry, material, until] : forms) {
                levels.push_back({geometry, 0.92f * from, 1.08f * from, material});
                from = until;
            }
            fields_.push_back(std::make_shared<ScatterField>(levels, nullptr, std::move(at), 1.08f * from, 0.16f * from));
            scene->add(fields_.back());
        }

        std::vector<Vector3> stones_;// x, z and the reach of what stands in the way
        std::vector<std::shared_ptr<vegetation::ScatterField>> fields_;
    };

}// namespace buggydemo

#endif//THREEPP_EXAMPLES_BUGGY_COUNTRY_HPP
