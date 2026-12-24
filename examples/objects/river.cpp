// A stream through a wood: a run over cobbles, a ledge it falls from into a pool, a rapid among boulders, a bend and a
// still pool at the end. The water is a River (objects/River.hpp): simulated on the GPU, by VulkanRenderer inside its
// frame or for GLRenderer through Vulkan compute, and on the CPU where there is neither.
//
//   river [--gl | --vulkan] [--view bank|fall|rapid|pool|above|close] [--flow m3/s]
//         [--shot folder [--frames N]] [--size WxH] [--bench N]
//
// The keys 1 to 6 are the views; Up and Down let in more or less water. --shot writes a picture of each view named, or of
// all of them (--view all), after N frames, and exits.

#include "../extras/vegetation/forest_floor.hpp"
#include "renderer_factory.hpp"

#include "threepp/canvas/Canvas.hpp"
#include "threepp/controls/OrbitControls.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/threepp.hpp"
#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <chrono>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <optional>
#include <random>

using namespace threepp;

namespace {

    // The site: 36 by 60 m, the water runs toward +z
    constexpr float kWidth = 36.f, kLength = 60.f;
    constexpr float kFall = -10.f;// z of the ledge

    float smooth(float a, float b, float v) {
        const float t = std::clamp((v - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    float noise(float x, float z, float salt) {
        static const math::ImprovedNoise n;
        return n.noise(x, salt, z);
    }

    float middle(float z) { return 1.6f * std::sin(0.13f * z + 0.6f) + 2.4f * smooth(2.f, 16.f, z) * std::sin(0.16f * (z - 2.f)); }

    float halfWidth(float z) {
        return 1.7f + 0.35f * std::sin(0.7f * z) + 1.9f * std::exp(-0.12f * (z + 7.f) * (z + 7.f)) + 3.4f * smooth(14.f, 20.f, z);
    }

    // The bed along the middle of the stream
    float thalweg(float z) {
        float y = 2.35f - 0.018f * (z + 30.f);                                   // the run
        y -= 1.45f * smooth(kFall - 0.05f, kFall + 0.25f, z);                    // the ledge
        y -= 0.75f * std::exp(-0.35f * (z - kFall - 1.7f) * (z - kFall - 1.7f)); // its pool
        y -= 0.075f * std::clamp(z + 4.f, 0.f, 15.f);                            // the rapid
        y -= 0.28f * smooth(1.6f, 1.95f, z) + 0.22f * smooth(6.8f, 7.1f, z);     // steps in it
        y -= 0.85f * smooth(12.f, 19.f, z);                                      // the still pool
        return y;
    }

    float ground(float x, float z) {
        const float a = std::abs(x - middle(z)), w = halfWidth(z), out = std::max(0.f, a - w);
        const float in = std::min(a / w, 1.f);
        const float bed = thalweg(z) + (0.10f + 0.5f * smooth(14.f, 20.f, z)) * in * in + 0.05f * noise(0.9f * x, 0.9f * z, 3.f) +
                          0.025f * noise(2.7f * x, 2.7f * z, 5.f);
        // Banks: a lip half a metre up, then the wood's floor
        const float bank = bed + 0.75f * smooth(0.f, 1.3f, out) + 0.05f * out + 0.0065f * out * out;
        const float lumps = 0.35f * noise(0.23f * x, 0.23f * z, 9.f) + 0.12f * noise(0.8f * x, 0.8f * z, 11.f);
        // Across the ledge the ground steps down too, but slower
        const float beside = 1.2f * smooth(kFall, kFall + 5.f, z) - 1.2f * smooth(kFall - 0.05f, kFall + 0.25f, z);
        return bank + smooth(0.2f, 2.f, out) * lumps - smooth(0.f, 2.8f, out) * beside;
    }

    std::shared_ptr<Texture> texture(const std::string& name, bool color) {
        TextureLoader loader;
        auto          t = loader.load(std::string(DATA_FOLDER) + name, color ? ColorSpace::sRGB : ColorSpace::Linear);
        if (t) {
            t->wrapS = t->wrapT = TextureWrapping::Repeat;
            t->anisotropy = 8;
        }
        return t;
    }

    std::shared_ptr<Mesh> makeGround() {
        constexpr float cell = 0.12f;
        const int       nx = static_cast<int>(kWidth * 1.6f / cell), nz = static_cast<int>(kLength * 1.05f / cell);
        std::vector<float> position, color, uv;
        for (int j = 0; j <= nz; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const float x = (static_cast<float>(i) / static_cast<float>(nx) - 0.5f) * kWidth * 1.6f;
                const float z = (static_cast<float>(j) / static_cast<float>(nz) - 0.5f) * kLength * 1.05f;
                position.insert(position.end(), {x, ground(x, z), z});
                // along the ground, down the ledge and up the banks, so that nothing steep is stretched
                const float up = ground(x, z) - thalweg(z);
                uv.insert(uv.end(), {(x + (x > middle(z) ? up : -up)) / 1.7f, (z - thalweg(z)) / 1.7f});
                // gravel in the stream, dark and wet at its edge, moss and litter beyond
                const float out  = std::abs(x - middle(z)) - halfWidth(z) + 0.25f * noise(1.3f * x, 1.3f * z, 17.f);
                const float wood = smooth(0.35f, 1.1f, out), moss = wood * smooth(-0.25f, 0.35f, noise(0.6f * x, 0.6f * z, 21.f));
                const Vector3 gravel(0.62f, 0.56f, 0.46f), litter(0.62f, 0.52f, 0.38f), green(0.42f, 0.55f, 0.20f);
                Vector3 c = gravel;
                c.lerp(litter, wood).lerp(green, moss);
                c.multiplyScalar(1.f - 0.35f * std::exp(-4.f * (out - 0.1f) * (out - 0.1f)));
                color.insert(color.end(), {c.x, c.y, c.z});
            }
        }
        std::vector<unsigned int> index;
        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nx; ++i) {
                const auto a = static_cast<unsigned int>(j * (nx + 1) + i), b = a + 1, c = a + nx + 1, d = c + 1;
                index.insert(index.end(), {a, c, b, b, c, d});
            }
        }
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
        geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        geometry->setAttribute("color", FloatBufferAttribute::create(color, 3));
        geometry->setIndex(index);
        geometry->computeVertexNormals();
        auto material          = MeshStandardMaterial::create();
        material->map          = texture("/models/fjord/terrain/scree_albedo.webp", true);
        material->vertexColors = true;
        material->roughness    = 0.95f;
        auto mesh              = Mesh::create(geometry, material);
        mesh->receiveShadow    = true;
        return mesh;
    }

    // The same thing many times, each at its place
    std::shared_ptr<InstancedMesh> many(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material, const std::vector<Matrix4>& places) {
        auto mesh = InstancedMesh::create(geometry, material, places.size());
        for (std::size_t i = 0; i < places.size(); ++i) mesh->setMatrixAt(i, places[i]);
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->computeBoundingSphere();
        return mesh;
    }

    Matrix4 placed(float x, float y, float z, float yaw, float size, float tilt = 0.f) {
        Matrix4 m;
        m.compose({x, y, z}, Quaternion().setFromEuler(Euler(tilt, yaw, 0.6f * tilt)), {size, size, size});
        return m;
    }

    struct Stones {
        std::shared_ptr<Group> boulders = Group::create();// what the water goes round
        std::shared_ptr<Group> cobbles  = Group::create();// what it runs over
        std::vector<Vector4>   at;                        // x, z, radius
    };

    Stones makeStones() {
        Stones                                stones;
        std::mt19937                          rng(12);
        std::uniform_real_distribution<float> u(0.f, 1.f);

        struct Kind {
            terrain::Rock        rock;
            std::vector<Matrix4> places;
        };
        std::vector<Kind> big, small;
        for (unsigned k = 0; k < 4; ++k) {
            terrain::RockParams p;
            p.shape       = k == 2 ? terrain::RockShape::Slab : k == 3 ? terrain::RockShape::Block : terrain::RockShape::Boulder;
            p.stone       = terrain::Stone::Gneiss;
            p.seed        = 40 + k;
            p.size        = 0.9f;
            p.wear        = 0.75f;
            p.moss        = 0.25f;
            p.textureSize = 512;
            big.push_back({terrain::makeRock(p), {}});
        }
        for (unsigned k = 0; k < 5; ++k) {
            terrain::RockParams p;
            p.shape       = terrain::RockShape::Cobble;
            p.stone       = k == 1 ? terrain::Stone::Granite : k == 3 ? terrain::Stone::Basalt : k == 4 ? terrain::Stone::Sandstone : terrain::Stone::Gneiss;
            p.seed        = 70 + k;
            p.size        = 0.2f;
            p.wear        = 1.f;
            p.moss        = 0.f;
            p.lichen      = 0.f;
            p.textureSize = 256;
            small.push_back({terrain::makeRock(p), {}});
        }
        const auto boulder = [&](float x, float z, float size, std::size_t kind) {
            for (const auto& o : stones.at) {
                if (std::hypot(o.x - x, o.y - z) < 0.36f * (o.z + size)) return false;
            }
            const float steep = std::max(std::abs(ground(x + 0.4f, z) - ground(x - 0.4f, z)), std::abs(ground(x, z + 0.4f) - ground(x, z - 0.4f)));
            if (steep > 0.62f) return false;// it would have rolled down
            stones.at.emplace_back(x, z, size, 0.f);
            big[kind].places.push_back(placed(x, ground(x, z) - 0.10f * size, z, 6.28f * u(rng), size / 0.9f, 0.15f * (u(rng) - 0.5f)));
            return true;
        };
        // The ledge: slabs along it, one of them awash
        for (float off = -3.6f; off < 3.7f; off += 0.95f) {
            const float x = middle(kFall) + off + 0.2f * (u(rng) - 0.5f);
            if (std::abs(off) > 1.5f) boulder(x, kFall - 0.55f - 0.3f * u(rng), 1.0f + 0.5f * u(rng), 2 + rng() % 2);
        }
        // The rapid, close together; the run and the banks, here and there
        for (int k = 0, n = 0; k < 600 && n < 34; ++k) {
            const float z = -3.8f + 15.f * u(rng), x = middle(z) + (2.3f * u(rng) - 1.15f) * halfWidth(z);
            n += boulder(x, z, 0.3f + 0.85f * u(rng) * u(rng), rng() % 4);
        }
        for (int k = 0, n = 0; k < 900 && n < 46; ++k) {
            const float z = -29.f + 58.f * u(rng), side = u(rng) < 0.5f ? -1.f : 1.f;
            const float x = middle(z) + side * halfWidth(z) * (0.75f + 0.75f * u(rng));
            n += boulder(x, z, 0.3f + 1.1f * u(rng) * u(rng), rng() % 4);
        }
        for (int k = 0; k < 16000; ++k) {
            const float z = -30.f + 60.f * u(rng), r = 2.3f * u(rng) - 1.15f, x = middle(z) + r * (halfWidth(z) + 0.15f);
            if ((z > 16.f && u(rng) < 0.6f) || std::abs(z - kFall) < 0.5f) continue;
            const float size = 0.05f + 0.24f * std::pow(u(rng), 4.f);
            small[rng() % small.size()].places.push_back(placed(x, ground(x, z) - 0.18f * size, z, 6.28f * u(rng), size / 0.2f, 0.5f * (u(rng) - 0.5f)));
        }
        for (const auto& kind : big) {
            if (!kind.places.empty()) stones.boulders->add(many(kind.rock.levels[std::min<std::size_t>(1, kind.rock.levels.size() - 1)], kind.rock.material, kind.places));
        }
        for (const auto& kind : small) stones.cobbles->add(many(kind.rock.levels.back(), kind.rock.material, kind.places));
        return stones;
    }

    void plant(Scene& scene) {
        std::mt19937                          rng(5);
        std::uniform_real_distribution<float> u(0.f, 1.f);

        // Trees, their kinds in groups, back from the water
        std::vector<Vector3> trunks;
        for (const auto& [preset, seed, wanted, size] : {std::tuple{1, 303u, 46, 1.15f}, {2, 404u, 26, 0.8f}, {4, 8u, 16, 1.1f}}) {
            vegetation::TreeParams params;
            vegetation::applyPreset(preset, params);
            params.seed            = seed;
            const char*          names[]{"oak", "spruce", "birch", "willow", "pine"};
            const auto           levels = vegetation::buildTreeLevels(params, vegetation::loadTreeSkin(std::string(DATA_FOLDER) + "/textures/trees", names[preset], params));
            std::vector<Matrix4> places;
            for (int k = 0; k < 4000 && static_cast<int>(places.size()) < wanted; ++k) {
                const float x = (u(rng) - 0.5f) * kWidth * 1.5f, z = (u(rng) - 0.5f) * kLength;
                const float out = std::abs(x - middle(z)) - halfWidth(z);
                if (out < (preset == 2 ? 2.2f : 3.4f) || noise(0.09f * x, 0.09f * z, static_cast<float>(40 + preset)) < -0.05f) continue;
                if (std::any_of(trunks.begin(), trunks.end(), [&](const Vector3& t) { return std::hypot(t.x - x, t.z - z) < 2.6f; })) continue;
                trunks.emplace_back(x, 0.f, z);
                places.push_back(placed(x, ground(x, z) - 0.15f, z, 6.28f * u(rng), size * (0.7f + 0.5f * u(rng))));
            }
            scene.add(vegetation::makeStand(levels, places));
        }

    }

    // What grows on the banks. Each kind stands the way it grows: the stems upright on ground that slopes, the moss lying
    // on the ground whichever way that faces.
    class Banks: public Group {

    public:
        Banks() {
            using vegetation::WildPlant;
            struct Kind {
                WildPlant plant;
                int       count;
                float     from, patch;// how far from the water it begins, and how much of the ground it leaves bare
            };
            std::mt19937                          rng(7);
            std::uniform_real_distribution<float> u(0.f, 1.f);
            for (const auto& kind : {Kind{WildPlant::Grass, 5200, 0.35f, 0.05f}, {WildPlant::Moss, 1700, 0.15f, -0.3f}, {WildPlant::Bilberry, 1300, 1.1f, -0.1f},
                                     {WildPlant::Bracken, 260, 1.4f, 0.f}, {WildPlant::SedgeTussock, 130, 0.1f, -0.1f}}) {
                auto& places = plants_.emplace_back();
                for (int k = 0, n = 0; k < 60000 && n < kind.count; ++k) {
                    const float z = (u(rng) - 0.5f) * kLength, side = u(rng) < 0.5f ? -1.f : 1.f;
                    const float out = kind.from + 12.f * u(rng) * u(rng), x = middle(z) + side * (halfWidth(z) + out);
                    if (noise(0.35f * x, 0.35f * z, static_cast<float>(60 + static_cast<int>(kind.plant))) < kind.patch) continue;
                    const float yaw = 6.28f * u(rng), size = 0.75f + 0.5f * u(rng);
                    ++n;
                    if (kind.plant == WildPlant::Moss) {
                        cushion(places, x, z, yaw, size);
                        continue;
                    }
                    const float riseX = rise(x, z, 0.25f, 0.f), riseZ = rise(x, z, 0.f, 0.25f);
                    if (std::hypot(riseX, riseZ) > 1.1f) continue;// nothing with a stem holds there
                    auto m = placed(x, ground(x, z) - 0.02f, z, yaw, size);
                    vegetation::followSlope(m, riseX, riseZ, 1.1f);
                    places.push_back(m);
                }
                const auto                                   hands = vegetation::wildPlantDistances(kind.plant);
                const auto                                   material = vegetation::makeWildPlantMaterial(kind.plant);
                std::optional<forestfloor::PlantLevel::Band> in;
                for (int l = 0; l < vegetation::kWildPlantLevels; ++l) {
                    const auto out = l < 3 ? forestfloor::PlantLevel::Band{0.85f * hands[l], 1.15f * hands[l]} : forestfloor::PlantLevel::Band{80.f, 100.f};
                    auto&      level = levels_.emplace_back(std::make_unique<forestfloor::PlantLevel>(vegetation::makeWildPlant(kind.plant, 3, l), material, places, 32.f, in, out));
                    level->mesh->castShadow = true;
                    if (kind.plant == WildPlant::Moss) level->mesh->sway.reset();
                    add(level->mesh);
                    in = out;
                }
            }
        }

        // `view`: draw only what is in it (forest_floor.hpp)
        void update(const Vector3& eye, const Frustum* view) {
            for (const auto& level : levels_) level->update(eye, view);
        }

    private:
        std::deque<std::vector<Matrix4>>                      plants_;// the levels read them
        std::vector<std::unique_ptr<forestfloor::PlantLevel>> levels_;

        static float rise(float x, float z, float dx, float dz) {
            return (ground(x + dx, z + dz) - ground(x - dx, z - dz)) / (2.f * (dx + dz));
        }

        // A cushion of moss, flat on the ground. It is stiff and a hand and a half wide: where the ground falls away from
        // under its rim, some small ones grow in its place, each lying its own way.
        static void cushion(std::vector<Matrix4>& places, float x, float z, float yaw, float size) {
            const float   reach = 0.17f * size;
            const Vector3 at(x, ground(x, z), z);
            const Vector3 up = Vector3(-rise(x, z, reach, 0.f), 1.f, -rise(x, z, 0.f, reach)).normalize();
            Quaternion    lie;
            lie.setFromUnitVectors({0.f, 1.f, 0.f}, up);
            float gap = 0.f;// under the rim, square to the ground
            for (int k = 0; k < 8; ++k) {
                const float   a   = 0.7854f * static_cast<float>(k);
                const Vector3 rim = Vector3(reach * std::cos(a), 0.f, reach * std::sin(a)).applyQuaternion(lie).add(at);
                gap               = std::max(gap, (rim.y - ground(rim.x, rim.z)) * up.y);
            }
            if (gap > 0.016f * size && size > 0.45f) {
                for (int k = 0; k < 5; ++k) {
                    const float   a     = yaw + 2.4f * static_cast<float>(k);
                    const Vector3 child = Vector3(0.75f * reach * std::cos(a), 0.f, 0.75f * reach * std::sin(a)).applyQuaternion(lie).add(at);
                    cushion(places, child.x, child.z, a, size * (0.5f + 0.04f * static_cast<float>(k)));
                }
                return;
            }
            Matrix4 m;
            m.compose(Vector3(up).multiplyScalar(-0.004f * size - std::min(gap, 0.02f * size)).add(at), lie.multiply(Quaternion().setFromAxisAngle({0.f, 1.f, 0.f}, yaw)), {size, size, size});
            places.push_back(m);
        }
    };

    struct View {
        Vector3 eye, target;
    };
    const std::vector<std::pair<std::string, View>> views{
            {"bank", {{4.6f, 2.6f, 12.5f}, {0.6f, 0.4f, 1.f}}},
            {"fall", {{3.0f, 1.75f, -3.6f}, {-0.2f, 1.1f, -10.f}}},
            {"rapid", {{-2.2f, 1.75f, 9.8f}, {1.1f, 0.15f, 2.f}}},
            {"pool", {{2.2f, 0.55f, 27.f}, {-0.4f, -0.4f, 14.f}}},
            {"above", {{2.f, 11.f, 9.f}, {0.5f, 0.f, -1.f}}},
            {"close", {{1.9f, 1.0f, 5.4f}, {0.8f, 0.05f, 3.2f}}}};

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string                shot, view = "bank";
    int                        frames = 240, bench = 0;
    float                      flow = 1.1f;
    WindowSize                 size{1600, 900};
    for (int i = 1; i < argc; ++i) {
        const std::string a    = argv[i];
        const auto        next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--gl") api = GraphicsAPI::OpenGL;
        else if (a == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (a == "--shot") shot = next();
        else if (a == "--view") view = next();
        else if (a == "--frames") frames = std::stoi(next());
        else if (a == "--bench") bench = std::stoi(next());
        else if (a == "--flow") flow = std::stof(next());
        else if (a == "--size") {
            const auto s = next();
            size         = {std::stoi(s), std::stoi(s.substr(s.find('x') + 1))};
        }
    }
    const bool headless = !shot.empty() || bench > 0;

    Canvas canvas(Canvas::Parameters().title("River").size(size).antialiasing(4).vsync(false).headless(headless));
    auto   renderer = createRenderer(canvas, api);
    renderer->toneMapping              = ToneMapping::AgX;
    renderer->toneMappingExposure      = 1.25f;
    renderer->shadowMap().enabled      = true;
    renderer->shadowMap().type         = ShadowMap::PFC;
#ifdef THREEPP_WITH_VULKAN
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get()); vk && headless) vk->setRenderScale(bench > 0 ? 0.67f : 1.f);
#endif

    Scene scene;
    if (auto sky = RGBELoader().load(std::string(DATA_FOLDER) + "/textures/env/kloofendal_48d_partly_cloudy_puresky_2k.hdr")) {
        scene.background  = sky;
        scene.environment = sky;
    }
    auto sun = DirectionalLight::create(Color(1.f, 0.94f, 0.83f), 5.5f);
    sun->position.set(18.f, 34.f, 14.f);
    sun->castShadow = true;
    {
        auto* camera = sun->shadow->camera->as<OrthographicCamera>();
        camera->left = camera->bottom = -34.f;
        camera->right = camera->top = 34.f;
        camera->farPlane            = 110.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias       = -0.0004f;
        sun->shadow->normalBias = 0.03f;
    }
    scene.add(sun);
    scene.add(makeGround());
    const auto stones = makeStones();
    scene.add(stones.boulders);
    scene.add(stones.cobbles);
    plant(scene);
    const auto banks = std::make_shared<Banks>();
    scene.add(banks);

    // ---- the river ---------------------------------------------------------------------------------------------------
    River::Site site;
    site.x0 = -0.5f * kWidth, site.z0 = -0.5f * kLength + 0.5f;
    site.width = kWidth, site.length = kLength - 1.f;
    site.cellSize  = 0.1f;
    site.bed       = ground;
    site.obstacles = {stones.boulders.get()};
    site.freeboard = 0.45f;
    const float still = thalweg(29.f) + 1.05f;
    site.level        = [&](float x, float z) { return z > 12.f && std::abs(x - middle(z)) < halfWidth(z) + 1.f ? still : -1e9f; };
    site.inflows      = {{middle(-29.f) - 1.4f, -29.3f, middle(-29.f) + 1.4f, -28.6f, flow}};
    site.outflows     = {{-0.5f * kWidth, 28.4f, 0.5f * kWidth, 30.f, still}};
    const auto t0     = std::chrono::steady_clock::now();
    auto       river  = River::create(site);
    river->settle(45.f);
    std::cout << "river: " << river->cellCount() << " cells, made in "
              << std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count() << " ms" << std::endl;
    scene.add(river);

    PerspectiveCamera camera(50.f, canvas.aspect(), 0.05f, 400.f);
    OrbitControls     controls(camera, canvas);
    const auto        look = [&](const std::string& name) {
        for (const auto& [n, v] : views) {
            if (n != name) continue;
            camera.position.copy(v.eye);
            controls.target.copy(v.target);
            controls.update();
        }
    };
    std::vector<std::string> wanted;// to photograph
    if (!shot.empty()) {
        for (const auto& [n, v] : views) {
            if (view == "all" || (',' + view + ',').find(',' + n + ',') != std::string::npos) wanted.push_back(n);
        }
        if (wanted.empty()) wanted = {"bank"};
        view = wanted.front();
    }
    look(view);

    canvas.onKeyPressed([&](KeyEvent e) {
        const int number = static_cast<int>(e.key) - static_cast<int>(Key::NUM_1);
        if (number >= 0 && number < static_cast<int>(views.size())) look(views[number].first);
        if (e.key == Key::UP) river->setInflow(0, std::min(6.f, river->inflow(0) * 1.3f));
        if (e.key == Key::DOWN) river->setInflow(0, river->inflow(0) / 1.3f);
    });
    canvas.onWindowResize([&](WindowSize s) {
        camera.aspect = s.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(s);
    });

    Clock  clock;
    int    frame = 0;
    double stepMs = 0.0, frameMs = 0.0;
    auto   last = std::chrono::steady_clock::now();
    canvas.animate([&] {
        const float dt = headless ? 1.f / 60.f : std::min(clock.getDelta(), 0.05f);
        const auto  s0 = std::chrono::steady_clock::now();
        river->step(dt);
        const auto s1 = std::chrono::steady_clock::now();
        camera.updateMatrixWorld();
        const Frustum inView = Frustum().setFromProjectionMatrix(Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
        banks->update(camera.position, dynamic_cast<GLRenderer*>(renderer.get()) ? &inView : nullptr);
        renderer->render(scene, camera);
        const auto s2 = std::chrono::steady_clock::now();
        ++frame;
        if (bench > 0) {
            if (frame > 60) {
                stepMs += std::chrono::duration<double, std::milli>(s1 - s0).count();
                frameMs += std::chrono::duration<double, std::milli>(s2 - last).count();
            }
            if (frame == 60 + bench) {
                std::cout << "bench " << bench << " frames: " << frameMs / bench << " ms a frame, step " << stepMs / bench << " ms" << std::endl;
                if (shot.empty()) canvas.close();
            }
        }
        last = s2;
        if (!shot.empty() && frame >= std::max(frames, bench > 0 ? 60 + bench : 0)) {
            renderer->writeFramebuffer(shot + "/river_" + wanted.front() + ".png");
            wanted.erase(wanted.begin());
            if (!wanted.empty()) {
                look(wanted.front());
                frame -= std::min(frames, 24);// for what the picture gathers over time
                return;
            }
            const auto w = river->at(middle(4.f), 4.f);
            std::cout << "volume " << river->volume() << " m3, at the rapid " << w.depth << " m deep, " << w.velocity.length() << " m/s; "
                      << river->landings().size() << " landings" << std::endl;
            canvas.close();
        }
    });
}
