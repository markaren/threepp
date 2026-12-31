// A whole valley from one number: worn hills, the streams that drain them, a road that finds its way through, poles along
// it, and a wood that grows where the ground suits each kind of tree. No place in it was typed in.
//
//   valley [--seed N] [--vulkan | --gl] [--view over | road | stream | fork | bridge | wood | map] [--cam ex ey ez tx ty tz] [--labels]
//
// terrain::Land knows the ground: its height with the erosion in it, where the water gathers, how wet, steep and sunny each
// place is, and how far it is to the road and to water. The streams, the road, the trees, the plants and the ground's
// colours all come from that. `--labels` prints how much of the picture each class of thing takes, as a data set would have
// it. The heights of `--cam` are above the ground.

#include "renderer_factory.hpp"

#include "../vegetation/forest_floor.hpp"

#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/extras/terrain/Land.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/extras/vegetation/ForestPlan.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;
using vegetation::Species;

namespace {

    constexpr float worldSize = 900.f;
    constexpr int mapSize = 4096;

    using forestfloor::ramp;

    // Old, rounded hills on both sides of a valley that winds through them. The seed says which way it goes and how it
    // winds. The rivers of the erosion then cut the side valleys. They wear in from the edges of what they are given, so that is
    // wider than the land, which is its middle.
    TerrainGenerator hillsOf(unsigned int seed, TerrainParams& p) {
        constexpr float wide = 1.5f * worldSize;
        p.seed = seed;
        applyPreset(1, p);
        p.worldSize = wide;
        p.resolution = 720;
        p.featureScale = 300.f;
        p.amplitude = 210.f;
        TerrainGenerator out(seed);
        out.buildField(p);

        math::Rng rng(seed * 977u + 3u);
        const float way = rng.nextFloat(0.f, math::PI), field = rng.nextFloat(0.f, 200.f) + 0.37f, side = rng.nextFloatSpread(0.12f * worldSize);
        const float ax = std::cos(way), az = std::sin(way);
        const math::ImprovedNoise noise;
        auto heights = out.getField();
        const int n = out.dim();
        ThreadPool::shared().parallelFor(0, n, [&](int j) {
            for (int i = 0; i < n; ++i) {
                const float x = (static_cast<float>(i) / static_cast<float>(n - 1) - 0.5f) * wide, z = (static_cast<float>(j) / static_cast<float>(n - 1) - 0.5f) * wide;
                const float along = x * ax + z * az, across = z * ax - x * az;
                const float off = std::abs(across - side - 170.f * noise.noise(along / 330.f, field, 0.5f) - 50.f * noise.noise(along / 120.f, field + 9.f, 0.5f));
                const float flat = 26.f + 24.f * noise.noise(along / 210.f, field + 20.f, 0.5f);
                const float up = ramp(flat, 470.f, off), rolling = heights[static_cast<std::size_t>(j) * n + i];
                heights[static_cast<std::size_t>(j) * n + i] = 0.06f + 0.05f * (along / wide + 0.5f) + (0.40f + 0.75f * rolling) * up + 0.05f * rolling;
            }
        });
        out.setField(std::move(heights));
        out.erode(p);

        const auto& worn = out.getField();
        const int kept = (n - 1) * 2 / 3 + 1, from = (n - kept) / 2;
        std::vector<float> middle(static_cast<std::size_t>(kept) * kept);
        for (int j = 0; j < kept; ++j) {
            for (int i = 0; i < kept; ++i) middle[static_cast<std::size_t>(j) * kept + i] = worn[static_cast<std::size_t>(j + from) * n + i + from];
        }
        out.setField(std::move(middle));
        p.worldSize = worldSize;
        p.resolution = kept - 1;
        return out;
    }

    // ── the trees ───────────────────────────────────────────────────────────

    struct Model {
        Species species;
        int variant;
        std::vector<vegetation::TreeLevel> levels;
    };

    std::vector<Model> growModels() {
        std::vector<std::future<Model>> work;
        for (const auto species : vegetation::kSpecies) {
            for (int v = 0; v < vegetation::variantsOf(species); ++v) {
                work.push_back(std::async(std::launch::async, [species, v] {
                    const std::map<Species, std::string> names{{Species::Oak, "oak"}, {Species::Spruce, "spruce"}, {Species::Birch, "birch"}, {Species::Pine, "pine"}, {Species::Hazel, "hazel"}, {Species::GreyWillow, "grey_willow"}};
                    const auto params = vegetation::treeOf(species, v);
                    const auto skin = vegetation::loadTreeSkin(std::string(DATA_FOLDER) + "/textures/trees", names.at(species), params);
                    return Model{species, v, vegetation::buildTreeLevels(params, skin)};
                }));
            }
        }
        std::vector<Model> out;
        for (auto& w : work) out.push_back(w.get());
        return out;
    }

    // ── what grows under them ───────────────────────────────────────────────

    // How much of a square metre each kind takes at a place, from what the place is.
    struct Undergrowth {
        vegetation::WildPlant plant;
        float densest;          // to a square metre
        float smallest, largest;// of its model
        float farthest;         // metres it is drawn at
        float (*share)(const forestfloor::Ground& ground, float patch);
    };

    const std::array<Undergrowth, 7> undergrowth{{
            {vegetation::WildPlant::Grass, 2.6f, 1.f, 1.7f, 75.f, [](const forestfloor::Ground& g, float patch) {
                 return (1.f - 0.9f * ramp(0.1f, 0.8f, g.needles)) * (1.f - 0.7f * ramp(0.1f, 0.5f, -g.wet)) * (0.45f + 0.5f * g.open + 0.3f * patch);
             }},
            {vegetation::WildPlant::MeadowGrass, 0.8f, 0.7f, 1.1f, 75.f, [](const forestfloor::Ground& g, float patch) { return ramp(0.35f, 0.9f, g.open) * ramp(0.42f, 0.66f, patch) * (1.f - g.needles); }},
            {vegetation::WildPlant::Bilberry, 0.9f, 0.85f, 1.3f, 60.f, [](const forestfloor::Ground& g, float patch) {
                 return (0.9f * ramp(0.1f, 0.7f, g.needles) + 0.6f * ramp(0.f, 0.4f, -g.wet)) * (1.f - g.open) * (1.f - ramp(0.2f, 0.6f, g.wet)) * ramp(0.3f, 0.6f, patch);
             }},
            {vegetation::WildPlant::Heather, 0.8f, 1.f, 1.6f, 70.f, [](const forestfloor::Ground& g, float patch) { return ramp(0.05f, 0.45f, -g.wet) * (1.f - 0.5f * g.needles) * ramp(0.5f, 0.75f, patch); }},
            {vegetation::WildPlant::Moss, 1.4f, 0.9f, 2.f, 40.f, [](const forestfloor::Ground& g, float patch) { return ramp(0.2f, 0.7f, g.needles) * (1.f - ramp(0.05f, 0.45f, -g.wet)) * ramp(0.42f, 0.62f, patch); }},
            {vegetation::WildPlant::Bracken, 0.35f, 0.8f, 1.2f, 85.f, [](const forestfloor::Ground& g, float patch) { return ramp(0.f, 0.45f, g.wet) * (0.3f + 0.7f * g.leaves) * ramp(0.55f, 0.72f, patch); }},
            {vegetation::WildPlant::Fireweed, 0.3f, 0.8f, 1.15f, 85.f, [](const forestfloor::Ground& g, float patch) { return ramp(0.1f, 0.5f, g.open) * (1.f - 0.85f * ramp(0.85f, 1.f, g.open)) * ramp(0.58f, 0.74f, patch); }},
    }};

    std::vector<std::shared_ptr<vegetation::ScatterField>> growUnder(const Land& land, const forestfloor::GroundMap& ground, std::uint64_t seed) {
        std::vector<std::shared_ptr<vegetation::ScatterField>> out;
        for (std::size_t k = 0; k < undergrowth.size(); ++k) {
            const auto& kind = undergrowth[k];
            const float cell = 1.f / std::sqrt(kind.densest);
            const int n = static_cast<int>(worldSize / cell);
            std::vector<std::vector<vegetation::ScatterField::Place>> rows(n);
            ThreadPool::shared().parallelFor(0, n, [&](int j) {
                math::Rng rng(seed * 7919u + k * 104729u + static_cast<std::uint64_t>(j) * 15485863u);
                for (int i = 0; i < n; ++i) {
                    const float aside = rng.nextFloat(), along = rng.nextFloat(), chance = rng.nextFloat(), turn = rng.nextFloat(0.f, math::TWO_PI), grown = rng.nextFloat(kind.smallest, kind.largest);
                    const float x = (static_cast<float>(i) + aside) * cell - 0.5f * worldSize, z = (static_cast<float>(j) + along) * cell - 0.5f * worldSize;
                    const auto g = ground.at(x, z);
                    const float patch = forestfloor::noise(x * 0.19f, z * 0.19f, 31 + static_cast<int>(k));
                    if (chance >= kind.share(g, patch) * (1.f - ramp(0.3f, 0.6f, g.steep)) || land.blocks(x, z, 0.3f)) continue;
                    Quaternion q;
                    q.setFromAxisAngle({0, 1, 0}, turn);
                    Matrix4 m;
                    m.compose({x, land.heightAt(x, z) - 0.02f, z}, q, {grown, grown, grown});
                    vegetation::followSlope(m, land.heightAt(x + 0.5f, z) - land.heightAt(x - 0.5f, z), land.heightAt(x, z + 0.5f) - land.heightAt(x, z - 0.5f), 1.f);
                    rows[j].push_back({m});
                }
            });
            std::vector<vegetation::ScatterField::Place> places;
            for (auto& row : rows) places.insert(places.end(), row.begin(), row.end());
            if (places.empty()) continue;
            std::vector<vegetation::ScatterField::Level> levels;
            const auto far = vegetation::wildPlantDistances(kind.plant);
            for (int l = 0; l < vegetation::kWildPlantLevels; ++l) levels.push_back({vegetation::makeWildPlant(kind.plant, static_cast<int>(k) + 3, l), l == 0 ? 0.f : std::max(far[l - 1], 4.f * static_cast<float>(l))});
            auto field = std::make_shared<vegetation::ScatterField>(levels, vegetation::makeWildPlantMaterial(kind.plant), std::move(places), kind.farthest);
            for (const auto& mesh : field->meshes()) mesh->receiveShadow = true;
            out.push_back(std::move(field));
        }
        return out;
    }

    // ── the ground ──────────────────────────────────────────────────────────

    // What the ground is like for a painter, metre by metre.
    forestfloor::GroundMap groundOf(const Land& land, const vegetation::ForestRules& rules, const vegetation::ForestPlan& wood) {
        constexpr int n = static_cast<int>(worldSize) + 1;
        std::vector<forestfloor::Ground> cells(static_cast<std::size_t>(n) * n);
        ThreadPool::shared().parallelFor(0, n, [&](int j) {
            for (int i = 0; i < n; ++i) {
                const float x = static_cast<float>(i) - 0.5f * worldSize, z = static_cast<float>(j) - 0.5f * worldSize;
                const auto site = land.at(x, z);
                const auto forest = vegetation::forestSite(land, rules, x, z);
                // Along the road the wood was cleared.
                const float open = std::max(forest.glade ? 1.f : forest.edge, 1.f - ramp(3.f, 9.f, site.road));
                cells[static_cast<std::size_t>(j) * n + i] = {site.height, forest.moist, open, ramp(0.62f, 0.95f, site.slope)};
            }
        });
        std::vector<forestfloor::Crown> crowns;
        for (const auto* plants : {&wood.trees, &wood.bushes}) {
            for (const auto& t : *plants) crowns.push_back({t.foot.x, t.foot.z, t.crown, t.species == Species::Spruce || t.species == Species::Pine});
        }
        return {0.5f * worldSize, [&](float x, float z) {
                    const auto of = [](float v) { return std::clamp(static_cast<int>(std::lround(v + 0.5f * worldSize)), 0, n - 1); };
                    return cells[static_cast<std::size_t>(of(z)) * n + of(x)];
                },
                crowns};
    }

    // Where blades are drawn close up, red, and where stones, green: on what has little colour in the painted ground.
    std::vector<unsigned char> grainShares(const std::vector<unsigned char>& colours) {
        constexpr int n = mapSize / 2;
        std::vector<unsigned char> out(static_cast<std::size_t>(n) * n * 4, 255);
        ThreadPool::shared().parallelFor(0, n, [&](int row) {
            for (int column = 0; column < n; ++column) {
                const auto* px = &colours[(static_cast<std::size_t>(2 * row) * mapSize + 2 * column) * 4];
                const float most = std::max({px[0], px[1], px[2]}), least = std::min({px[0], px[1], px[2]});
                auto* to = &out[(static_cast<std::size_t>(row) * n + column) * 4];
                to[1] = static_cast<unsigned char>(255.f * (1.f - ramp(0.2f, 0.42f, (most - least) / std::max(most, 1.f))));
                to[0] = static_cast<unsigned char>(255 - to[1]);
            }
        });
        return out;
    }

    // ── all of it ───────────────────────────────────────────────────────────

    struct Valley {
        std::shared_ptr<Group> all = Group::create();
        std::unique_ptr<Land> land;
        std::shared_ptr<Corridors> ways;
        std::vector<StreamCourse> courses;
        std::vector<int> streams;// their numbers in `ways`
        int road = -1;
        vegetation::ForestPlan wood;
        struct Stream {
            std::shared_ptr<River> water;
            std::vector<Vector3> line;// a point every few metres

            // Its waves are lost to the eye from farther away. There it stands, and only its ripples run on.
            void step(float dt, const Vector3& eye) const {
                constexpr float farthest = 150.f;
                if (std::any_of(line.begin(), line.end(), [&](const Vector3& p) { return p.distanceTo(eye) < farthest; })) {
                    water->step(dt);
                } else if (auto* m = dynamic_cast<MeshStandardMaterial*>(water->material().get())) {
                    m->flowTime += dt;
                }
            }
        };
        std::vector<Stream> rivers;
        std::vector<std::shared_ptr<vegetation::ScatterField>> plants;
        std::string told;
    };

    Valley grow(unsigned int seed, const std::vector<Model>& models) {

        const auto t0 = std::chrono::steady_clock::now();
        auto before = t0;
        const auto say = [&](const char* what) {
            const auto now = std::chrono::steady_clock::now();
            std::cout << "  " << what << ": " << std::chrono::duration<double, std::milli>(now - before).count() << " ms\n";
            before = now;
        };
        std::cout << "seed " << seed << "\n";
        Valley out;

        TerrainParams params;
        const auto generator = hillsOf(seed, params);
        auto material = MeshStandardMaterial::create();
        material->roughness = 1.f;
        const auto terrain = Mesh::create(generator.makeGeometry(params), material);
        terrain->receiveShadow = terrain->castShadow = true;
        say("hills");

        out.land = std::make_unique<Land>(generator, params);
        Land& land = *out.land;
        say("what the land is like");

        // The water first: the road looks for a way across it.
        out.ways = std::make_shared<Corridors>(*terrain);
        out.courses = land.streams({.catchment = 25000.f, .shortest = 120.f, .most = 5, .rain = 3.f});
        out.streams = addStreams(*out.ways, out.courses);
        land.lay(out.ways);
        say("streams");
        out.road = out.ways->addRoad(land.road({.maxGrade = 0.08f, .minRadius = 40.f}), {.width = 6.f, .speedLimit = 60, .maxGrade = 0.09f, .minRadius = 40.f});
        out.ways->addPoleLine(out.ways->beside(out.road, 8.f, 42.f), {.wires = 2});
        land.lay(out.ways);
        out.ways->shape(*terrain);
        say("road");

        const vegetation::ForestRules rules{.seed = seed, .treeline = 125.f, .thins = 50.f};// the tops are bare
        out.wood = vegetation::planForest(land, rules);
        say("wood");

        const auto ground = groundOf(land, rules, out.wood);
        auto colours = forestfloor::paintGround(ground, worldSize, mapSize);
        auto& pixels = colours->image().data<unsigned char>();
        out.ways->paint(pixels, mapSize, worldSize);
        const auto shares = DataTexture::create(ImageData{grainShares(pixels)}, mapSize / 2, mapSize / 2);
        shares->colorSpace = ColorSpace::NoColorSpace;
        shares->magFilter = Filter::Linear;
        shares->minFilter = Filter::LinearMipmapLinear;
        shares->generateMipmaps = true;
        shares->needsUpdate();
        colours->needsUpdate();
        material->map = colours;
        addGrain(*material, Grain::Turf, Grain::Stones, shares);
        say("painted ground");

        // Everything goes through place(), so that each thing has its class and what one runs into.
        land.place(terrain, LandClass::Ground);
        const auto built = out.ways->build();
        for (const auto& thing : out.ways->things(built)) land.place(thing);
        out.all->add(built);
        std::vector<std::future<Valley::Stream>> laying;
        for (const int s : out.streams) {
            if (s < 0) continue;
            laying.push_back(std::async(std::launch::async, [&ways = *out.ways, s] {
                Valley::Stream one{ways.river(s), {}};
                const auto line = ways.stream(s);
                for (std::size_t i = 0; i < line.size(); i += 8) one.line.push_back(line[i]);
                one.line.push_back(line.back());
                return one;
            }));
        }
        for (auto& r : laying) {
            out.rivers.push_back(r.get());
            land.place(out.rivers.back().water, LandClass::Water);
        }
        say("road and streams built");
        for (const auto& m : models) {
            const auto places = out.wood.places(m.species, m.variant);
            if (places.empty()) continue;
            const bool bush = vegetation::isBush(m.species);
            const auto stand = vegetation::makeStand(m.levels, places, bush ? 12.f : 24.f);
            stand->traverseType<InstancedMesh>([](InstancedMesh& mesh) { mesh.castShadow = mesh.receiveShadow = true; });
            land.place(stand, bush ? LandClass::Bush : LandClass::Tree, {.posts = out.wood.trunks(m.species, m.variant)});
        }
        out.plants = growUnder(land, ground, seed);
        std::size_t count = 0;
        for (const auto& p : out.plants) {
            count += p->places().size();
            land.place(p, LandClass::Plant);
        }
        for (const auto& thing : land.placed()) {
            if (!thing.object->parent) out.all->add(thing.object);
        }
        say("plants");

        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.told = std::to_string(std::count_if(out.streams.begin(), out.streams.end(), [](int s) { return s >= 0; })) + " streams, " +
                   std::to_string(static_cast<int>(out.ways->centreline(out.road).size())) + " m of road, " + std::to_string(out.wood.trees.size()) + " trees, " +
                   std::to_string(out.wood.bushes.size()) + " bushes, " + std::to_string(count) + " plants in " + std::to_string(took).substr(0, 4) + " s";
        std::cout << out.told << std::endl;
        return out;
    }

    struct Spot {
        float x, z;
    };

    // From where to where one looks, both above the ground.
    using View = std::array<float, 6>;

    View viewOf(const Valley& valley, const std::string& name) {
        const Land& land = *valley.land;
        const auto along = [&](const std::vector<Vector3>& line, float from, float ahead, float aside, float up, float at) -> View {// `ahead` in metres
            const auto n = static_cast<float>(line.size() - 1);
            const float step = std::hypot(line[1].x - line[0].x, line[1].z - line[0].z);
            const auto &p = line[static_cast<std::size_t>(from * n)], &q = line[static_cast<std::size_t>(std::clamp(from * n + ahead / step, 0.f, n))];
            const float dx = q.x - p.x, dz = q.z - p.z, d = std::max(std::hypot(dx, dz), 0.1f);
            return {p.x - dz / d * aside, up, p.z + dx / d * aside, q.x, at, q.z};
        };
        const auto road = valley.ways->centreline(valley.road);
        if (name == "road") return along(road, 0.35f, 60.f, 1.5f, 1.7f, 1.2f);
        if (name == "stream") return along(valley.ways->stream(valley.streams.front()), 0.62f, -14.f, 2.6f, 1.7f, 0.2f);
        // How far it is to the nearest crown.
        const auto room = [&](float x, float z) {
            float out = 30.f;
            for (const auto* plants : {&valley.wood.trees, &valley.wood.bushes}) {
                for (const auto& t : *plants) out = std::min(out, std::hypot(t.foot.x - x, t.foot.z - z) - t.crown);
            }
            return out;
        };
        if (name == "fork") {// where one stream runs out into another, from a clear place beside both
            for (std::size_t k = 1; k < valley.streams.size(); ++k) {
                if (valley.streams[k] < 0 || valley.courses[k].into < 0) continue;
                const auto end = valley.ways->stream(valley.streams[k]).back();
                View best{end.x + 8.f, 1.7f, end.z, end.x, 0.f, end.z};
                float most = -1e9f;
                for (int i = 0; i < 32; ++i) {
                    const float a = static_cast<float>(i) / 32.f * math::TWO_PI, d = i % 2 ? 8.f : 6.f, x = end.x + d * std::cos(a), z = end.z + d * std::sin(a);
                    const float good = std::min(room(x, z), 2.f) + std::min(land.waterDistance(x, z), 1.5f) + std::min(land.roadDistance(x, z), 1.f);
                    if (good > most) {
                        most = good;
                        best = {x, 1.7f, z, end.x, 0.2f, end.z};
                    }
                }
                return best;
            }
        }
        if (name == "bridge") {
            for (const auto& c : valley.ways->streamCrossings()) {
                const auto line = valley.ways->stream(c.stream);
                const auto near = static_cast<std::size_t>(std::min_element(line.begin(), line.end(), [&](const Vector3& a, const Vector3& b) { return std::hypot(a.x - c.position.x, a.z - c.position.z) < std::hypot(b.x - c.position.x, b.z - c.position.z); }) - line.begin());
                const auto &p = line[std::min<std::size_t>(near + 60, line.size() - 1)], &q = line[near];
                const float dx = p.x - q.x, dz = p.z - q.z, d = 2.f / std::max(std::hypot(dx, dz), 0.1f);
                return {p.x - dz * d, 1.7f, p.z + dx * d, q.x, 0.8f, q.z};
            }
        }
        if (name == "wood") {// among the most trees, away from the road
            const Spot deep = [&] {
                Spot out{0.f, 0.f};
                int most = 0;
                for (std::size_t i = 0; i < valley.wood.trees.size(); i += 40) {
                    const auto& t = valley.wood.trees[i].foot;
                    if (land.roadDistance(t.x, t.z) < 60.f || std::max(std::abs(t.x), std::abs(t.z)) > 0.35f * worldSize) continue;
                    int near = 0;
                    for (const auto& o : valley.wood.trees) near += std::hypot(o.foot.x - t.x, o.foot.z - t.z) < 25.f;
                    if (near > most) {
                        most = near;
                        out = {t.x, t.z};
                    }
                }
                return out;
            }();
            // A clear place there, and the way one sees farthest from it.
            Spot at = deep, to = deep;
            float widest = -1e9f, farthest = -1.f;
            for (int i = 0; i < 200; ++i) {
                const float a = 2.4f * static_cast<float>(i), d = 1.2f * std::sqrt(static_cast<float>(i)), x = deep.x + d * std::cos(a), z = deep.z + d * std::sin(a);
                if (const float r = std::min(room(x, z), 1.5f) - 0.02f * d; r > widest) {
                    widest = r;
                    at = {x, z};
                }
            }
            for (int i = 0; i < 24; ++i) {
                const float a = static_cast<float>(i) / 24.f * math::TWO_PI;
                float d = 1.f;
                while (d < 40.f && room(at.x + d * std::cos(a), at.z + d * std::sin(a)) > -0.6f) d += 1.f;
                if (d > farthest) {
                    farthest = d;
                    to = {at.x + 20.f * std::cos(a), at.z + 20.f * std::sin(a)};
                }
            }
            return {at.x, 1.7f, at.z, to.x, 2.2f, to.z};
        }
        if (name == "map") return {0, 1050.f, 1.f, 0, 0, 0};
        const auto &a = road.front(), &b = road[road.size() / 2];// from over the road's end
        return {a.x * 0.98f, 95.f, a.z * 0.98f, b.x, 0.f, b.z};
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string view = "over";
    std::optional<View> cam;
    float seed = 1.f;
    bool labels = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--labels") labels = true;
        else if (arg == "--seed" && i + 1 < argc) seed = static_cast<float>(std::atoi(argv[++i]));
        else if (arg == "--view" && i + 1 < argc) view = argv[++i];
        else if (arg == "--cam" && i + 6 < argc) {
            cam.emplace();
            for (auto& v : *cam) v = static_cast<float>(std::atof(argv[++i]));
        }
    }

    Canvas canvas("Valley", {{"aa", 4}, {"vsync", false}});
    auto renderer = createRenderer(canvas, api);
    bool isVulkan = false;
#ifdef THREEPP_WITH_VULKAN
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get())) {
        isVulkan = true;
        if (canvas.headless()) vk->setRenderScale(1.f);
    }
#endif
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFC;

    Scene scene;
    RGBELoader hdr;
    if (auto sky = hdr.load(std::string(DATA_FOLDER) + "/textures/env/kloofendal_48d_partly_cloudy_puresky_2k.hdr")) {
        scene.environment = sky;
        scene.background = sky;
    }
    scene.fog = FogExp2(Color(0.52f, 0.62f, 0.76f), 0.0008f);
    auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.87f), 3.f);
    const Vector3 sunWay = Vector3(-0.62f, 0.58f, 0.53f).normalize();
    sun->castShadow = true;
    {
        auto* box = sun->shadow->camera->as<OrthographicCamera>();
        box->left = box->bottom = -170.f;
        box->right = box->top = 170.f;
        box->nearPlane = 1.f;
        box->farPlane = 700.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0006f;
        sun->shadow->normalBias = 0.06f;
    }
    scene.add(sun);
    auto sunTarget = Object3D::create();
    scene.add(sunTarget);
    sun->setTarget(*sunTarget);

    const auto models = growModels();
    Valley valley;
    PerspectiveCamera camera(45.f, canvas.aspect(), 0.1f, 4000.f);
    OrbitControls controls{camera, canvas};
    const auto look = [&](const View& v) {
        const auto& land = *valley.land;
        std::cout << "seen with --cam";
        for (const float f : v) std::cout << ' ' << f;
        std::cout << std::endl;
        camera.position.set(v[0], land.heightAt(v[0], v[2]) + v[1], v[2]);
        controls.target.set(v[3], land.heightAt(v[3], v[5]) + v[4], v[5]);
        controls.update();
    };
    const auto start = [&] {
        if (valley.all) scene.remove(*valley.all);
        valley = grow(static_cast<unsigned int>(std::max(seed, 0.f)), models);
        scene.add(valley.all);
        valley.land->label(*renderer);
        scene.fog = view == "map" ? FogExp2(Color(0.52f, 0.62f, 0.76f), 0.f) : FogExp2(Color(0.52f, 0.62f, 0.76f), 0.0008f);
        look(cam ? *cam : viewOf(valley, view));
    };
    start();

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    bool again = false;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Valley");
        panel.setStyle("width: 320px");
        panel.body().add<ui::Label>([&] { return valley.told; });
        panel.slider("Seed", seed, 0.f, 99.f, 1.f);
        panel.button("Grow this one", [&] { again = true; });
        panel.button("The next one", [&] {
            seed += 1.f;
            again = true;
        });
        for (const auto& [title, name] : {std::pair{"From above", "over"}, {"On the road", "road"}, {"By the stream", "stream"}, {"In the wood", "wood"}}) {
            panel.button(title, [&, name = std::string(name)] { look(viewOf(valley, name)); });
        }
        panel.body().add<ui::RendererSettings>(*renderer, scene);
    }

    Clock clock;
    int frame = 0;
    canvas.animate([&] {
        if (again) {
            again = false;
            cam.reset();
            start();
        }
        const float dt = std::min(clock.getDelta(), 0.1f);
        for (const auto& river : valley.rivers) river.step(dt, camera.position);
        for (const auto& field : valley.plants) field->update(camera.position, !isVulkan);

        // The shadows go where one looks.
        Vector3 at = controls.target;
        const float reach = camera.position.distanceTo(controls.target);
        at.lerp(camera.position, std::clamp(1.f - 120.f / std::max(reach, 1.f), 0.f, 0.5f));
        const float step = 170.f / 2048.f;
        at.set(std::round(at.x / step) * step, std::round(at.y / step) * step, std::round(at.z / step) * step);
        sunTarget->position.copy(at);
        sun->position.copy(at).addScaledVector(sunWay, 350.f);

        renderer->render(scene, camera);
        if (labels && ++frame == 10) {
            Renderer::LabelImage image;
            if (renderer->readLabels(scene, camera, image)) {
                std::map<std::uint32_t, std::size_t> count;
                for (const auto c : image.classIds) ++count[c];
                for (const auto& [c, n] : count) std::cout << "class " << c << ": " << 100.0 * static_cast<double>(n) / static_cast<double>(image.classIds.size()) << " %" << std::endl;
            }
        }
        if (!shot) ui.render(*renderer);
    });
}
