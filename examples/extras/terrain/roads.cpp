// Roads, walkways, forest trails, streams and pole lines across wooded hills, and what they do to the ground and the trees.
//
//   roads [--vulkan | --gl] [--view over | junction | roundabout | crossing | poles | gravel | cutting | bank | tunnel | inside |
//                                   walkway | trail | slope | stream | bridge | footbridge | logs | culvert | brook]
//         [--before] [--cam ex ey ez tx ty tz]
//
// Pick what to lay in the panel, click its points on the ground and press Enter: the road finds its own
// height, the ground is graded to it, the trees in the way go and the marks are laid out where it meets
// another road. A walkway gives way to every road and gets a zebra crossing over a slow one, and a trail finds its
// own way from click to click, round the trees. A stream is drawn from its source on down and digs its own bed, and what
// crosses it gets over it: a road on a bridge or over a pipe, a walkway on a footbridge, a trail on logs. A tunnel takes two clicks, about where a road is to go into a
// hill and where it is to come out. Backspace takes the last point back. `--before` shows the land without any
// of it, and the heights of `--cam` are above the ground, or above the road in a tunnel.

#include "renderer_factory.hpp"

#include "threepp/extras/terrain/Corridors.hpp"
#include "threepp/extras/terrain/GroundGrain.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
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
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    constexpr float worldSize = 720.f;
    constexpr int mapSize = 4096;

    float noise(float x, float z, float size, float layer) {
        static const math::ImprovedNoise n;
        return n.noise(x / size, layer, z / size);
    }

    float ramp(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    // How thick the wood stands, 0 in the fields to 1.
    float woodAt(float x, float z) {
        return ramp(-0.02f, 0.16f, noise(x, z, 130.f, 3.7f) + 0.35f * noise(x, z, 38.f, 9.1f));
    }

    // The ground's colours, sRGB: grass in the fields, and under the trees moss, needles and old leaves.
    std::vector<unsigned char> paintGround() {
        std::vector<unsigned char> out(mapSize * mapSize * 4, 255);
        ThreadPool::shared().parallelFor(0, mapSize, [&](int row) {
            const float z = (0.5f - (static_cast<float>(row) + 0.5f) / mapSize) * worldSize;
            for (int column = 0; column < mapSize; ++column) {
                const float x = ((static_cast<float>(column) + 0.5f) / mapSize - 0.5f) * worldSize;
                const float broad = 0.5f + noise(x, z, 45.f, 1.f), mid = 0.5f + 0.6f * noise(x, z, 6.f, 2.f) + 0.4f * noise(x, z, 2.3f, 8.f);
                const float fine = 0.5f + 0.5f * noise(x, z, 1.3f, 4.f) + 0.5f * noise(x, z, 0.5f, 6.f);
                // One gives way to the other in patches: a smooth passage looks like a blurred picture.
                const float wood = ramp(0.4f, 0.55f, woodAt(x, z) + 0.5f * (mid - 0.5f) + 0.7f * (fine - 0.5f));
                const float dry = ramp(0.52f, 0.7f, 0.55f * broad + 0.3f * mid + 0.15f * fine);
                const std::array<float, 3> grass{0.27f + 0.12f * dry, 0.35f + 0.03f * dry, 0.15f + 0.05f * dry};
                const float moss = ramp(0.46f, 0.58f, 0.5f * mid + 0.5f * fine);
                const std::array<float, 3> floor{0.27f - 0.06f * moss, 0.22f + 0.05f * moss, 0.14f - 0.03f * moss};
                for (int c = 0; c < 3; ++c) {
                    const float v = (grass[c] + (floor[c] - grass[c]) * wood) * (0.91f + 0.18f * fine);
                    out[(static_cast<std::size_t>(row) * mapSize + column) * 4 + c] = static_cast<unsigned char>(255.f * std::clamp(v, 0.f, 1.f));
                }
            }
        });
        return out;
    }

    std::shared_ptr<Texture> mapTexture(std::vector<unsigned char> pixels) {
        auto texture = DataTexture::create(ImageData{std::move(pixels)}, mapSize, mapSize);
        texture->colorSpace = ColorSpace::sRGB;
        texture->magFilter = Filter::Linear;
        texture->minFilter = Filter::LinearMipmapLinear;
        texture->generateMipmaps = true;
        texture->anisotropy = 8;
        texture->needsUpdate();
        return texture;
    }

    // Where blades are drawn close up, red, and where stones, green: on what has little colour in the painted ground.
    std::vector<unsigned char> grainShares(const std::vector<unsigned char>& colours) {
        constexpr int n = mapSize / 2;
        std::vector<unsigned char> out(n * n * 4, 255);
        ThreadPool::shared().parallelFor(0, n, [&](int row) {
            for (int column = 0; column < n; ++column) {
                const auto* px = &colours[(static_cast<std::size_t>(2 * row) * mapSize + 2 * column) * 4];
                const float most = std::max({px[0], px[1], px[2]}), least = std::min({px[0], px[1], px[2]});
                const float stones = 1.f - ramp(0.2f, 0.42f, (most - least) / std::max(most, 1.f));
                auto* to = &out[(static_cast<std::size_t>(row) * n + column) * 4];
                to[1] = static_cast<unsigned char>(255.f * stones);
                to[0] = static_cast<unsigned char>(255 - to[1]);
            }
        });
        return out;
    }

    // One kind of tree: its levels of detail, and where it stands on the land as it was.
    struct Kind {
        std::vector<vegetation::TreeLevel> levels;
        std::vector<Matrix4> places;
        float height = 10.f;
    };

    enum { Spruce,
           YoungSpruce,
           Birch,
           OtherBirch,
           Pine,
           Kinds };

    std::array<Kind, Kinds> growTrees() {
        const auto grow = [](int kind) {
            vegetation::TreeParams p;
            vegetation::applyPreset(kind <= YoungSpruce ? 1 : kind <= OtherBirch ? 2 : 4, p);
            p.seed = 11u + static_cast<unsigned int>(kind);
            if (kind == Spruce) {// grown among others: slim
                p.trunkHeight = 1.8f;
                p.trunkRadius = 0.18f;
                p.crownRadiusX = p.crownRadiusZ = 2.4f;
                p.crownHeight = 11.f;
            }
            Kind out;
            out.levels = vegetation::buildTreeLevels(p, vegetation::makeTreeSkin(p));
            out.levels[0].foliage->computeBoundingBox();
            out.height = out.levels[0].foliage->boundingBox->max().y;
            return out;
        };
        std::array<std::future<Kind>, Kinds> work;
        for (int k = 0; k < Kinds; ++k) work[k] = std::async(std::launch::async, grow, k);
        std::array<Kind, Kinds> out;
        for (int k = 0; k < Kinds; ++k) out[k] = work[k].get();
        return out;
    }

    // Trees in stands of one kind and about one age, thinner and lower toward the fields.
    void plantTrees(std::array<Kind, Kinds>& kinds, const TerrainGenerator& gen, const TerrainParams& params) {
        math::Rng rng(5);
        const auto u01 = [&] { return rng.nextFloat(); };
        std::map<std::pair<int, int>, std::vector<Vector2>> taken;// 5 m squares
        const auto room = [&](float x, float z, float r) {
            const int ix = static_cast<int>(std::floor(x / 5.f)), iz = static_cast<int>(std::floor(z / 5.f));
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    const auto found = taken.find({ix + i, iz + j});
                    if (found == taken.end()) continue;
                    for (const auto& q : found->second) {
                        if (std::hypot(q.x - x, q.y - z) < r) return false;
                    }
                }
            }
            taken[{ix, iz}].emplace_back(x, z);
            return true;
        };
        const float half = 0.48f * worldSize;
        for (int i = 0; i < 26000; ++i) {
            const float x = (2.f * u01() - 1.f) * half, z = (2.f * u01() - 1.f) * half;
            const float wood = woodAt(x, z);
            const float thick = std::clamp(0.55f + 1.6f * noise(x, z, 22.f, 5.f), 0.05f, 1.f);
            if (u01() > wood * thick) continue;
            const float conifer = noise(x, z, 70.f, 12.f) + 0.25f * (wood - 0.6f), dry = noise(x, z, 80.f, 21.f);
            const float edge = 1.f - ramp(0.4f, 0.95f, wood);
            int kind = conifer > 0.f && edge < 0.7f ? (dry > 0.12f ? Pine : Spruce) : Birch;
            if (u01() < 0.12f) kind = kind == Birch ? Spruce : Birch;
            if (kind == Spruce && (edge > 0.3f || u01() < 0.2f)) kind = YoungSpruce;
            if (kind == Birch && u01() < 0.5f) kind = OtherBirch;
            if (!room(x, z, kind == Spruce ? 3.2f : kind == Pine ? 4.4f : 3.6f)) continue;

            const float age = std::clamp(0.5f + 1.2f * noise(x, z, 40.f, 17.f), 0.f, 1.f);
            const float size = (0.75f + 0.5f * age + 0.25f * (u01() - 0.5f)) * (1.f - 0.35f * edge) * (kind == YoungSpruce ? 0.7f : 1.f);
            Quaternion q;
            q.setFromAxisAngle({0, 1, 0}, u01() * math::TWO_PI);
            Matrix4 m;
            m.compose(Vector3(x, gen.heightAt(x, z, params) - 0.12f, z), q, Vector3(size, size, size));
            vegetation::followSlope(m, 0.5f * (gen.heightAt(x + 1.f, z, params) - gen.heightAt(x - 1.f, z, params)),
                                    0.5f * (gen.heightAt(x, z + 1.f, params) - gen.heightAt(x, z - 1.f, params)));
            kinds[kind].places.push_back(m);
        }
    }

    // Turf in the fields and bilberry in the wood, for some metres to each side of the roads.
    class Verge {

    public:
        Verge() {
            for (std::size_t k = 0; k < kinds_.size(); ++k) {
                const auto plant = k < 2 ? vegetation::WildPlant::Grass : vegetation::WildPlant::Bilberry;
                const auto far = vegetation::wildPlantDistances(plant);
                const auto material = vegetation::makeWildPlantMaterial(plant);
                for (int l = 0; l < vegetation::kWildPlantLevels; ++l) {
                    kinds_[k].push_back({nullptr, vegetation::makeWildPlant(plant, static_cast<int>(k) + 3, l), nullptr, material, l == 0 ? 0.f : far[l - 1]});
                }
                kinds_[k].push_back({nullptr, nullptr, nullptr, nullptr, 75.f});// nothing: the ground's own colour does
            }
        }

        [[nodiscard]] std::shared_ptr<Group> grow(const Corridors& land, const std::vector<std::vector<Vector3>>& lines) const {
            constexpr float cell = 0.62f;
            constexpr int reach = 24;
            const auto n = static_cast<int>(worldSize / cell);
            std::vector<float> here(static_cast<std::size_t>(n) * n, 0.f);// 1 on a road, 0 where the plants end
            for (const auto& middle : lines) {
                for (std::size_t i = 0; i < middle.size(); i += 3) {
                    const int x = static_cast<int>((middle[i].x / worldSize + 0.5f) * static_cast<float>(n)), z = static_cast<int>((middle[i].z / worldSize + 0.5f) * static_cast<float>(n));
                    for (int j = std::max(z - reach, 0); j < std::min(z + reach, n); ++j) {
                        for (int k = std::max(x - reach, 0); k < std::min(x + reach, n); ++k) {
                            auto& h = here[static_cast<std::size_t>(j) * n + k];
                            h = std::max(h, 1.f - std::hypot(static_cast<float>(j - z), static_cast<float>(k - x)) / static_cast<float>(reach));
                        }
                    }
                }
            }
            math::Rng rng(9);
            std::array<std::vector<Matrix4>, 3> places;
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) {
                    const float share = here[static_cast<std::size_t>(j) * n + k];
                    if (share <= 0.f || rng.nextFloat() > 3.f * share) continue;
                    const float x = (static_cast<float>(k) + rng.nextFloat()) * cell - 0.5f * worldSize, z = (static_cast<float>(j) + rng.nextFloat()) * cell - 0.5f * worldSize;
                    const float wood = woodAt(x, z), chance = rng.nextFloat(), size = rng.nextFloat(1.f, 1.7f);
                    const bool turf = wood < 0.2f + 0.5f * chance;
                    if ((!turf && chance > 0.5f) || land.blocks(x, z, 0.3f)) continue;
                    Quaternion q;
                    q.setFromAxisAngle({0, 1, 0}, rng.nextFloat(0.f, math::TWO_PI));
                    Matrix4 m;
                    m.compose({x, land.heightAt(x, z) - 0.02f, z}, q, {size, size, size});
                    vegetation::followSlope(m, land.heightAt(x + 0.5f, z) - land.heightAt(x - 0.5f, z), land.heightAt(x, z + 0.5f) - land.heightAt(x, z - 0.5f), 1.f);
                    places[turf ? k % 2 : 2].push_back(m);
                }
            }
            auto out = Group::create();
            for (std::size_t k = 0; k < kinds_.size(); ++k) out->add(vegetation::makeStand(kinds_[k], places[k], 10.f));
            out->traverseType<InstancedMesh>([](InstancedMesh& m) { m.receiveShadow = true; });
            return out;
        }

    private:
        std::array<std::vector<vegetation::TreeLevel>, 3> kinds_;
    };

    struct RoadPlan {
        std::vector<Vector3> points;
        RoadOptions options;
    };

    struct WalkwayPlan {
        std::vector<Vector3> points;
        WalkwayOptions options;
    };

    struct TrailPlan {
        std::vector<Vector3> points;
        TrailOptions options;
    };

    struct StreamPlan {
        std::vector<Vector3> points;
        StreamOptions options;
    };

    struct TunnelPlan {
        int road;
        Vector3 from, to;
    };

    enum class Tool { None,
                      Road,
                      Gravel,
                      Walkway,
                      Trail,
                      Stream,
                      Poles,
                      Tunnel };

    // Where the low ground has filled with water, and to what level: the streams run out there.
    struct Tarn {
        float x, z, wide, high, level;
    };
    constexpr std::array<Tarn, 2> tarns{{{140, 335, 100, 50, 26.f}, {-25, -12, 90, 80, 40.f}}};

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string view = "over";
    bool before = false;
    std::optional<std::array<float, 6>> cam;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--before") before = true;
        else if (arg == "--view" && i + 1 < argc) view = argv[++i];
        else if (arg == "--cam" && i + 6 < argc) {
            cam.emplace();
            for (auto& v : *cam) v = static_cast<float>(std::atof(argv[++i]));
        }
    }

    Canvas canvas("Roads", {{"aa", 4}, {"vsync", false}});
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
    scene.fog = FogExp2(Color(0.52f, 0.62f, 0.76f), 0.0011f);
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

    // ── the land as it is ───────────────────────────────────────────────────
    TerrainParams params;
    params.seed = 8;
    params.worldSize = worldSize;
    params.resolution = 360;
    params.noiseType = NoiseType::fBm;
    params.featureScale = 260.f;
    params.octaves = 4;
    params.gain = 0.42f;
    params.warp = 0.3f;
    params.amplitude = 90.f;
    params.heightExponent = 1.f;
    TerrainGenerator gen(params.seed);
    gen.buildField(params);

    auto ground = MeshStandardMaterial::create();
    ground->roughness = 1.f;
    const auto shares = DataTexture::create(ImageData{std::vector<unsigned char>(mapSize * mapSize, 0)}, mapSize / 2, mapSize / 2);
    shares->colorSpace = ColorSpace::NoColorSpace;
    shares->magFilter = Filter::Linear;
    shares->minFilter = Filter::LinearMipmapLinear;
    shares->generateMipmaps = true;
    addGrain(*ground, Grain::Turf, Grain::Stones, shares);
    const auto wild = Mesh::create(gen.makeGeometry(params), ground);// never drawn: what each plan starts from
    const auto wildColours = paintGround();
    auto terrain = Mesh::create(wild->geometry(), ground);
    terrain->receiveShadow = terrain->castShadow = true;
    scene.add(terrain);

    auto trees = growTrees();
    plantTrees(trees, gen, params);
    std::vector<Vector3> standing;
    for (const auto& kind : trees) {
        for (const auto& m : kind.places) standing.push_back(Vector3().setFromMatrixPosition(m));
    }

    // ── the plan ────────────────────────────────────────────────────────────
    std::vector<RoadPlan> roads;
    std::vector<WalkwayPlan> walkways;
    std::vector<TrailPlan> trails;
    std::vector<StreamPlan> streams;
    std::vector<TunnelPlan> tunnels;
    std::vector<std::vector<Vector3>> poleLines;
    const auto start = [&] {
        std::vector<Vector3> ring;
        for (int i = 0; i < 12; ++i) {
            const float a = static_cast<float>(i) / 12.f * math::TWO_PI;
            ring.emplace_back(90.f + 15.f * std::cos(a), 0.f, 20.f + 15.f * std::sin(a));
        }
        ring.push_back(ring.front());
        roads = {{ring, {.width = 7.f, .oneWay = true, .minRadius = 10.f}},
                 {{{75, 0, 17}, {20, 0, 5}, {-90, 0, -30}, {-200, 0, 10}, {-358, 0, -20}}, {.speedLimit = 50}},
                 {{{105, 0, 22}, {170, 0, 45}, {260, 0, 5}, {358, 0, 30}}, {}},
                 {{{88, 0, 35}, {80, 0, 110}, {130, 0, 220}, {95, 0, 358}}, {}},
                 {{{-90, 0, -30}, {-75, 0, -110}, {-140, 0, -220}, {-100, 0, -358}}, {.width = 6.f}},
                 {{{-200, 0, 10}, {-205, 0, 70}, {-140, 0, 150}, {-190, 0, 250}}, {.width = 3.5f, .gravel = true, .maxGrade = 0.13f, .minRadius = 12.f}},
                 {{{-143, 0, -11}, {-80, 0, 80}, {10, 0, 180}, {123, 0, 272}}, {.speedLimit = 50}}};
        tunnels = {{6, {-110, 0, 36}, {40, 0, 206}}};
        walkways = {{{{50, 0, -90}, {52, 0, -35}, {48, 0, 11}, {52, 0, 50}, {30, 0, 95}}, {}},
                    {{{118, 0, 252}, {84, 0, 262}, {52, 0, 268}, {10, 0, 300}}, {}}};
        trails = {{{{30, 0, 95}, {-40, 0, 60}, {-110, 0, 36}}, {}},
                  {{{50, 0, -90}, {45, 0, -140}, {76, 0, -150}, {100, 0, -110}, {52, 0, -35}}, {}},
                  {{{30, 0, 95}, {46, 0, 140}, {62, 0, 184}, {112, 0, 182}}, {}}};
        streams = {{{{68, 0, 150}, {78, 0, 192}, {84, 0, 214}, {70, 0, 240}, {72, 0, 262}, {88, 0, 288}, {114, 0, 297}, {130, 0, 303}, {139, 0, 318}, {137, 0, 336}}, {.width = 2.6f, .mouth = tarns[0].level}},
                   {{{-19, 0, 82}, {-24, 0, 58}, {-34, 0, 38}, {-32, 0, 9}}, {.width = 1.1f, .depth = 0.22f, .mouth = tarns[1].level}},
                   {{{-122, 0, -160}, {-90, 0, -128}, {-52, 0, -98}, {-32, 0, -44}}, {.width = 1.3f, .depth = 0.25f, .mouth = tarns[1].level}}};
        poleLines = {{{-355, 0, 120}, {-60, 0, 108}, {60, 0, 100}, {355, 0, 150}}};
    };
    start();
    const Verge verge;

    std::unique_ptr<Corridors> land;
    std::shared_ptr<Object3D> built, forest, plants;
    std::vector<std::shared_ptr<River>> rivers;
    std::size_t felled = 0;
    double took = 0;
    const auto lay = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        land = std::make_unique<Corridors>(*wild);
        for (const auto& s : streams) land->addStream(s.points, s.options);
        for (const auto& r : roads) land->addRoad(r.points, r.options);
        for (const auto& t : tunnels) land->addTunnel(t.road, t.from, t.to);
        for (const auto& w : walkways) land->addWalkway(w.points, w.options);
        for (auto t : trails) {
            t.options.trees = standing;
            t.options.clearing = 1.3f;// a spruce has branches down to the ground
            land->addTrail(t.points, t.options);
        }
        for (const auto& points : poleLines) land->addPoleLine(points);
        if (roads.size() > 5) land->addPoleLine(land->beside(4, 8.f, 42.f), {.wires = 1});

        terrain->setGeometry(wild->geometry()->clone());
        land->shape(*terrain);

        auto colours = wildColours;
        land->paint(colours, mapSize, worldSize);
        shares->setData(ImageData{grainShares(colours)});
        shares->needsUpdate();
        ground->map = mapTexture(std::move(colours));
        ground->needsUpdate();

        if (forest) scene.remove(*forest);
        forest = Group::create();
        felled = 0;
        for (const auto& kind : trees) {
            auto places = kind.places;
            felled += land->clear(places, kind.height);
            forest->add(vegetation::makeStand(kind.levels, places, 24.f));
        }
        forest->traverseType<InstancedMesh>([](InstancedMesh& m) { m.castShadow = m.receiveShadow = true; });
        scene.add(forest);

        if (plants) scene.remove(*plants);
        std::vector<std::vector<Vector3>> lines;
        for (std::size_t r = 0; r < roads.size() + walkways.size(); ++r) lines.push_back(land->centreline(static_cast<int>(r)));
        for (std::size_t t = 0; t < trails.size(); ++t) {
            const auto line = land->trail(static_cast<int>(t));
            auto& some = lines.emplace_back();
            for (std::size_t i = 0; i < line.size(); i += 2) some.push_back(line[i]);
        }
        for (std::size_t s = 0; s < streams.size(); ++s) {
            const auto line = land->stream(static_cast<int>(s));
            auto& some = lines.emplace_back();
            for (std::size_t i = 0; i < line.size(); i += 4) some.push_back(line[i]);
        }
        plants = verge.grow(*land, lines);
        scene.add(plants);

        if (built) scene.remove(*built);
        built = land->build();
        scene.add(built);
        for (const auto& river : rivers) scene.remove(*river);
        rivers.clear();
        for (std::size_t s = 0; s < streams.size(); ++s) scene.add(rivers.emplace_back(land->river(static_cast<int>(s))));
        if (!isVulkan) {// which lights the tunnels from their lamps' glass
            std::vector<std::shared_ptr<Group>> lights;
            built->traverseType<Tunnel>([&](Tunnel& tunnel) { lights.push_back(tunnel.createLights()); });
            for (const auto& l : lights) built->add(l);
        }
        took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << roads.size() << " roads, " << walkways.size() << " walkways, " << trails.size() << " trails and " << streams.size() << " streams laid in " << took << " ms, " << felled << " trees felled" << std::endl;
    };
    lay();

    {// still water, brown from the bogs
        auto water = MeshStandardMaterial::create();
        water->color = Color(0.035f, 0.032f, 0.02f);
        water->roughness = 0.04f;
        for (const auto& t : tarns) {
            auto mesh = Mesh::create(PlaneGeometry::create(t.wide, t.high), water);
            mesh->rotateX(-math::PI / 2.f);
            mesh->position.set(t.x, t.level, t.z);
            mesh->receiveShadow = true;
            scene.add(mesh);
        }
    }

    // ── looking at it ───────────────────────────────────────────────────────
    PerspectiveCamera camera(45.f, canvas.aspect(), 0.2f, 4000.f);
    const std::map<std::string, std::array<float, 6>> views{
            {"over", {-30, 95, 215, -5, 0, 0}},
            {"junction", {-62, 7, -66, -92, 0, -26}},
            {"roundabout", {92, 6, 64, 88, 0, 22}},
            {"crossing", {25, 1.7f, 8.5f, 70, 0.5f, 15}},
            {"poles", {-250, 5, 120, -60, 6, 108}},
            {"gravel", {-186, 5, -8, -204, 0, 40}},
            {"cutting", {-205, 2, 9.5f, -255, 1, 6}},
            {"bank", {-62, 9, 44, 4, 7, -4}},
            {"tunnel", {-103, 2, 51, -78, 3, 82}},
            {"inside", {-64, 1.4f, 102, -23, 1.8f, 146}},
            {"walkway", {30, 3, 2, 52, 0, 14}}};
    auto v = cam ? *cam : views.contains(view) ? views.at(view) : views.at("over");
    if (const auto number = view == "trail" ? 0u : 1u; !cam && (view == "trail" || view == "slope") && number < trails.size()) {// as one who walks there sees it
        const auto line = land->trail(static_cast<int>(number));
        const std::size_t at = line.size() * (number == 0 ? 8 : 7) / 20;
        const auto &p = line[at], &q = line[std::min(at + 14, line.size() - 1)];
        v = {p.x, 1.7f, p.z, q.x, 0.3f, q.z};
    }
    if (!cam && (view == "stream" || view == "brook") && !streams.empty()) {// up it, from its bank
        const auto line = land->stream(view == "stream" ? 0 : 1);
        const std::size_t at = line.size() * (view == "stream" ? 13 : 9) / 20;
        const auto &p = line[at], &q = line[at - 40];
        const float dx = p.x - q.x, dz = p.z - q.z, d = 2.6f / std::hypot(dx, dz);
        v = {p.x - dz * d, 1.7f, p.z + dx * d, q.x, 0.2f, q.z};
    }
    if (!cam) {
        const std::map<std::string, std::pair<Passage, bool>> over{{"bridge", {Passage::Bridge, false}}, {"footbridge", {Passage::Bridge, true}}, {"logs", {Passage::Logs, false}}, {"culvert", {Passage::Culvert, false}}};
        for (const auto& c : land->streamCrossings()) {
            if (!over.contains(view) || c.passage != over.at(view).first || (!c.isTrail && c.way >= static_cast<int>(roads.size())) != over.at(view).second) continue;
            const auto line = land->stream(c.stream);
            std::size_t near = 0;
            for (std::size_t i = 0; i < line.size(); ++i) {
                if (std::hypot(line[i].x - c.position.x, line[i].z - c.position.z) < std::hypot(line[near].x - c.position.x, line[near].z - c.position.z)) near = i;
            }
            while (near + 60 < line.size() && land->heightAt(line[near].x, line[near].z) > line[near].y + 0.3f) ++near;// out of the pipe
            const auto &p = line[std::min<std::size_t>(near + (c.isTrail ? 22 : 40), line.size() - 1)], &q = line[near];// from below it, beside the water
            const float dx = p.x - q.x, dz = p.z - q.z, d = 1.6f / std::hypot(dx, dz);
            v = {p.x - dz * d, 1.7f, p.z + dx * d, q.x, 0.8f, q.z};
            break;
        }
    }
    const auto level = [&](float x, float z) {// of the ground, or of the road under it
        float y = land->heightAt(x, z);
        for (const auto& t : tunnels) {
            for (const auto& q : land->centreline(t.road)) {
                if (std::hypot(q.x - x, q.z - z) < 4.f) y = std::min(y, q.y);
            }
        }
        return y;
    };
    camera.position.set(v[0], level(v[0], v[2]) + v[1], v[2]);
    OrbitControls controls{camera, canvas};
    controls.target.set(v[3], level(v[3], v[5]) + v[4], v[5]);
    controls.update();
    const auto clear = [&] {
        roads.clear();
        walkways.clear();
        trails.clear();
        streams.clear();
        tunnels.clear();
        poleLines.clear();
        lay();
    };
    if (before) clear();

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    // ── laying more ─────────────────────────────────────────────────────────
    int tool = 0;
    int meets = 0;
    RoadOptions options;
    auto limit = static_cast<float>(options.speedLimit);
    float trailWidth = TrailOptions{}.width, wander = TrailOptions{}.wander, streamWidth = StreamOptions{}.width;
    std::vector<Vector3> points;
    std::string refused;
    auto marks = Group::create();
    scene.add(marks);
    auto markMaterial = MeshBasicMaterial::create();
    markMaterial->color = Color(1.f, 0.35f, 0.05f);
    const auto markGeometry = SphereGeometry::create(0.8f, 16, 12);
    const auto showPoints = [&] {
        marks->clear();
        for (const auto& p : points) {
            auto m = Mesh::create(markGeometry, markMaterial);
            m->position.copy(p);
            marks->add(m);
        }
    };
    const auto nearestRoad = [&](const Vector3& p) {
        int road = -1;
        float nearest = 1e9f;
        for (int r = 0; r < static_cast<int>(roads.size()); ++r) {
            for (const auto& q : land->centreline(r)) {
                if (const float d = std::hypot(q.x - p.x, q.z - p.z); d < nearest) {
                    nearest = d;
                    road = r;
                }
            }
        }
        return road;
    };
    const auto finish = [&] {
        if (points.size() > 1) {
            const auto was = std::tuple(roads, walkways, trails, streams, tunnels, poleLines);
            options.junction = static_cast<Junction>(meets);
            auto o = options;
            switch (static_cast<Tool>(tool)) {
                case Tool::Walkway: walkways.push_back({points, {}}); break;
                case Tool::Trail: trails.push_back({points, {.width = trailWidth, .wander = wander}}); break;
                case Tool::Stream: streams.push_back({points, {.width = streamWidth}}); break;
                case Tool::Poles: poleLines.push_back(points); break;
                case Tool::Tunnel:
                    if (!roads.empty()) tunnels.push_back({nearestRoad(points.front()), points.front(), points.back()});
                    break;
                case Tool::Gravel:
                    o.gravel = true;
                    o.width = std::min(o.width, 4.f);
                    [[fallthrough]];
                default: roads.push_back({points, o});
            }
            try {
                refused.clear();
                lay();
            } catch (const std::invalid_argument& e) {// too sharp a turn, across itself, or not enough hill for a tunnel
                refused = e.what();
                std::tie(roads, walkways, trails, streams, tunnels, poleLines) = was;
                lay();
            }
        }
        points.clear();
        showPoints();
    };

    Raycaster raycaster;
    std::optional<Vector2> pressed;
    struct Clicks: MouseListener {
        std::function<void(int, const Vector2&)> down, up;
        void onMouseDown(int button, const Vector2& pos) override { down(button, pos); }
        void onMouseUp(int button, const Vector2& pos) override { up(button, pos); }
    } clicks;
    clicks.down = [&](int button, const Vector2& pos) {
        if (button == 0) pressed = pos;
    };
    // A click, and not the end of a drag that turned the view.
    clicks.up = [&](int button, const Vector2& pos) {
        if (button != 0 || !pressed || std::hypot(pos.x - pressed->x, pos.y - pressed->y) > 4.f || tool == 0) return;
        pressed.reset();
        const auto size = canvas.size();
        raycaster.setFromCamera({2.f * pos.x / static_cast<float>(size.width()) - 1.f, 1.f - 2.f * pos.y / static_cast<float>(size.height())}, camera);
        const auto hits = raycaster.intersectObject(*terrain, false);
        if (hits.empty()) return;
        points.push_back(hits.front().point);
        showPoints();
    };
    canvas.addMouseListener(clicks);
    KeyAdapter keys(KeyAdapter::Mode::KEY_PRESSED, [&](KeyEvent e) {
        if (e.key == Key::ENTER) finish();
        else if (e.key == Key::BACKSPACE && !points.empty()) {
            points.pop_back();
            showPoints();
        }
    });
    canvas.addKeyListener(keys);

    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Roads");
        panel.setStyle("width: 320px");
        panel.select("Lay", tool, {"Nothing", "Road", "Gravel road", "Walkway", "Forest trail", "Stream", "Pole line", "Tunnel"}).onChange([&](int) {
            points.clear();
            showPoints();
        });
        panel.body().add<ui::Label>([&] {
            if (!refused.empty()) return refused;
            return tool == 0 ? ui::format(static_cast<double>(felled), 0) + " trees felled, laid in " + ui::format(took, 0) + " ms"
                             : "Click points on the ground, then Enter. " + ui::format(static_cast<double>(points.size()), 0) + " so far";
        });
        panel.slider("Width", options.width, 3.f, 9.f);
        panel.select("Where it meets a road", meets, {"By its width", "Give way", "Stop", "Equal", "Drive"});
        panel.slider("Steepest grade", options.maxGrade, 0.03f, 0.15f);
        panel.slider("Tightest bend (m)", options.minRadius, 8.f, 80.f);
        panel.slider("Side slopes (deg)", options.cutAngle, 20.f, 45.f).onChange([&](float) { options.fillAngle = options.cutAngle; });
        panel.slider("Wear", options.wear, 0.f, 1.f);
        panel.slider("Speed limit (km/h)", limit, 30.f, 90.f, 10.f).onChange([&](float) { options.speedLimit = static_cast<int>(std::lround(limit)); });
        panel.slider("Trail width", trailWidth, 0.5f, 1.5f);
        panel.slider("How much a trail winds", wander, 0.f, 2.f);
        panel.slider("Stream width (m)", streamWidth, 0.6f, 6.f);
        panel.checkbox("Guardrails", options.guardrails);
        panel.checkbox("Signs", options.signs);
        panel.button("Take the last road away", [&] {
            if (roads.empty()) return;
            roads.pop_back();
            std::erase_if(tunnels, [&](const TunnelPlan& p) { return p.road == static_cast<int>(roads.size()); });
            lay();
        });
        panel.button("Clear all", clear);
        panel.button("Start over", [&] {
            start();
            lay();
        });
        panel.body().add<ui::RendererSettings>(*renderer, scene);
    }

    Clock clock;
    canvas.animate([&] {
        const float dt = std::min(clock.getDelta(), 0.1f);
        for (const auto& river : rivers) river->step(dt);

        // The shadows go where one looks.
        Vector3 at = controls.target;
        const float reach = camera.position.distanceTo(controls.target);
        at.lerp(camera.position, std::clamp(1.f - 120.f / std::max(reach, 1.f), 0.f, 0.5f));
        const float step = 170.f / 2048.f;
        at.set(std::round(at.x / step) * step, std::round(at.y / step) * step, std::round(at.z / step) * step);
        sunTarget->position.copy(at);
        sun->position.copy(at).addScaledVector(sunWay, 350.f);

        renderer->render(scene, camera);
        if (!shot) ui.render(*renderer);
    });
}
