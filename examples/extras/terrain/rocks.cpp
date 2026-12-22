// Generated rocks: every shape and stone, with a panel for their parameters.
//
//   rocks [--vulkan | --gl] [--seed N] [--look N] [--stone N] [--texture N] [--level N] [--moss f] [--wear f]
//         [--view shapes | looks | field | stones | scans | <shape>] [--bare] [--wire]
//
// `--view looks` shows the same boulder and the same block newly broken, weathered, textured, lichened
// and mossy, from left to right, and `--view stones` the four stones. `--view scans` puts a row of
// generated boulders in front of scanned ones (Poly Haven's Rock Moss Set 02, CC0). `--view boulder`,
// `block`, `slab`, `cobble` and `outcrop` show one rock up close. `--view field` stands instanced rocks
// of every kind in a clearing, with wild plants round them. `--level` shows one level of detail, 0 the
// finest. `--bare` leaves the colour off, for the shape alone. The android is 1.78 m tall.

#include "renderer_factory.hpp"

#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>

using namespace threepp;
using namespace threepp::terrain;

namespace {

    const std::vector<std::string> shapeNames{"boulder", "block", "slab", "cobble", "outcrop"};
    const std::vector<std::string> stoneNames{"gneiss", "granite", "basalt", "sandstone"};
    const std::vector<std::string> lookNames{"broken", "weathered", "textured", "lichened", "mossy"};
    // The sizes a shape is shown at (m).
    constexpr float shapeSizes[] = {1.5f, 1.6f, 1.7f, 0.35f, 4.5f};

    // A clearing on a slope: its height, turf, and bare soil in patches.
    float groundHeight(float x, float z) {

        static const math::ImprovedNoise noise;
        return 1.1f * noise.noise(x * 0.055f, 0.3f, z * 0.055f) + 0.16f * noise.noise(x * 0.31f, 4.1f, z * 0.31f) - 0.045f * z;
    }

    // How much turf covers the soil, 0..1.
    float turfAt(float x, float z) {

        static const math::ImprovedNoise noise;
        return std::clamp(0.62f + 1.1f * noise.noise(x * 0.21f, 7.f, z * 0.21f) + 0.5f * noise.noise(x * 0.9f, 2.f, z * 0.9f), 0.f, 1.f);
    }

    std::shared_ptr<Mesh> makeClearing() {

        static const math::ImprovedNoise noise;
        auto g = PlaneGeometry::create(70.f, 70.f, 350, 350);
        g->rotateX(-math::PI / 2);
        auto* p = g->getAttribute<float>("position");
        std::vector<float> colours;
        for (int i = 0; i < p->count(); ++i) {
            const float x = p->getX(i), z = p->getZ(i);
            p->setY(i, groundHeight(x, z) + 0.015f * noise.noise(x * 2.3f, 1.f, z * 2.3f));
            const float turf = turfAt(x, z);
            const float grain = 1.f + 0.35f * noise.noise(x * 4.1f, 3.f, z * 4.1f);
            const Vector3 soil(0.062f, 0.045f, 0.028f), grass(0.062f, 0.080f, 0.022f);
            for (int c = 0; c < 3; ++c) colours.push_back(grain * (soil[c] + (grass[c] - soil[c]) * turf));
        }
        g->setAttribute("color", FloatBufferAttribute::create(colours, 3));
        g->computeVertexNormals();
        auto m = MeshStandardMaterial::create();
        m->vertexColors = true;
        m->roughness = 1.f;
        auto ground = Mesh::create(g, m);
        ground->receiveShadow = true;
        return ground;
    }

    // One kind of plant: its four levels of detail, an InstancedMesh each, which hold the plants that stand at their
    // distance from the camera. Two levels share the plants between them, each drawing the pixels the other leaves.
    // `packed`: draw only the rows in use, for OpenGL, where every row costs its vertices. On Vulkan the meshes keep
    // their size and the other rows are parked, so that a step of the camera changes a few rows and not the scene.
    class Plants: public Group {

    public:
        Plants(vegetation::WildPlant plant, int seed, const std::shared_ptr<Material>& material, std::vector<Matrix4> places, bool packed)
            : hands_(vegetation::wildPlantDistances(plant)), places_(std::move(places)) {

            for (std::size_t l = 0; l < levels_.size(); ++l) {
                levels_[l].init(vegetation::makeWildPlant(plant, seed, static_cast<int>(l)), material, places_.size(), l < hands_.size() ? most((1.f + kBand) * hands_[l]) : places_.size(), packed);
                add(levels_[l].mesh);
            }
        }

        void update(const Vector3& camera) {

            if (seen_ && *seen_ == camera) return;
            seen_ = camera;
            // Those that leave a level first: their rows are there for those that come.
            for (const bool coming : {false, true}) {
                for (std::size_t i = 0; i < places_.size(); ++i) {
                    const auto& e = places_[i].elements;
                    const float away = camera.distanceTo({e[12], e[13], e[14]});
                    for (std::size_t l = 0; l < levels_.size(); ++l) {
                        // How far the level before has handed over to this one, and this one to the next.
                        const float in = l > 0 ? passed(away, hands_[l - 1]) : 1.f, out = l < hands_.size() ? passed(away, hands_[l]) : 0.f;
                        const float fade = in < 1.f ? in : 1.f - out;
                        if (coming == (fade > 0.f)) levels_[l].put(i, places_, fade, in < 1.f);
                    }
                }
            }
            for (auto& level : levels_) level.send();
        }

    private:
        static constexpr float kBand = 0.3f;// of the distance, to either side

        // In 32nds, so that a camera standing nearly still sends nothing.
        static float passed(float away, float hand) {
            return std::round(32.f * std::clamp((away / hand - 1.f + kBand) / (2.f * kBand), 0.f, 1.f)) / 32.f;
        }

        // The most plants within `reach` of the camera, wherever it stands: counted from the points of a grid on the ground.
        [[nodiscard]] std::size_t most(float reach) const {
            constexpr float step = 1.f, slack = 0.71f * step;
            std::size_t found = 1;
            for (float z = -20.f; z <= 10.f; z += step) {
                for (float x = -16.f; x <= 16.f; x += step) {
                    std::size_t held = 0;
                    for (const auto& place : places_) {
                        if (std::hypot(place.elements[12] - x, place.elements[14] - z) < reach + slack) ++held;
                    }
                    found = std::max(found, held);
                }
            }
            return found;
        }

        struct Level {
            std::shared_ptr<InstancedMesh> mesh;

            void init(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material, std::size_t places, std::size_t room, bool packed) {
                packed_ = packed;
                room_ = room;
                rowOf_.assign(places, -1);
                parked_.makeScale(1e-4f, 1e-4f, 1e-4f);
                mesh = InstancedMesh::create(geometry, material, room);
                for (std::size_t row = 0; row < room; ++row) {
                    mesh->setMatrixAt(row, parked_);
                    mesh->setFadeAt(row, 0.f);
                }
                mesh->castShadow = mesh->receiveShadow = true;
                mesh->sway = InstanceSway{0.22f, 0.05f, 1.7f, {}};
                mesh->frustumCulled = false;// it goes round the camera
            }

            void put(std::size_t plant, const std::vector<Matrix4>& places, float fade, bool incoming) {
                int& row = rowOf_[plant];
                if (fade > 0.f) {
                    if (row < 0) {
                        if (plants_.size() == room_) return;
                        row = static_cast<int>(plants_.size());
                        plants_.push_back(plant);
                        write(static_cast<std::size_t>(row), places[plant]);
                    }
                    const auto r = static_cast<std::size_t>(row);
                    if (mesh->getFadeAt(r) != fade || mesh->getFadeComplementAt(r) != incoming) mesh->setFadeAt(r, fade, incoming);
                } else if (row >= 0) {
                    // The last row in use moves into the one it leaves.
                    const auto r = static_cast<std::size_t>(row), last = plants_.size() - 1;
                    row = -1;
                    if (r != last) {
                        plants_[r] = plants_[last];
                        rowOf_[plants_[r]] = static_cast<int>(r);
                        write(r, places[plants_[r]]);
                        mesh->setFadeAt(r, mesh->getFadeAt(last), mesh->getFadeComplementAt(last));
                    }
                    plants_.pop_back();
                    write(last, parked_);
                    mesh->setFadeAt(last, 0.f);
                }
            }

            void send() {
                // The rows hold other plants now: none has moved.
                if (lo_ < hi_) mesh->markMatrixRows(lo_, hi_ - lo_, true);
                lo_ = hi_ = 0;
                if (!packed_) return;
                mesh->setCount(plants_.size());
                mesh->visible = !plants_.empty();
            }

        private:
            bool packed_ = false;
            std::size_t room_ = 0;
            std::vector<int> rowOf_;         // of each plant, or -1
            std::vector<std::size_t> plants_;// of each row in use
            Matrix4 parked_;
            std::size_t lo_ = 0, hi_ = 0;

            void write(std::size_t row, const Matrix4& m) {
                mesh->setMatrixAt(row, m);
                lo_ = lo_ < hi_ ? std::min(lo_, row) : row;
                hi_ = std::max(hi_, row + 1);
            }
        };
        std::array<float, 3> hands_;
        std::vector<Matrix4> places_;
        std::array<Level, vegetation::kWildPlantLevels> levels_;
        std::optional<Vector3> seen_;
    };

    // A few rocks of every kind, instanced over the clearing, and plants where no rock stands.
    std::shared_ptr<Group> makeField(int seed, int textureSize, Stone stone, std::vector<std::shared_ptr<Plants>>& plants, bool packed) {

        auto field = Group::create();
        field->add(makeClearing());
        math::Rng rng(static_cast<std::uint64_t>(seed) + 100u);

        struct Kind {
            RockShape shape;
            RockLook look;
            float size, from, to;// made at, and scaled between
            int count;
        };
        const Kind kinds[] = {{RockShape::Outcrop, RockLook::Lichened, 5.f, 0.9f, 1.1f, 2},
                              {RockShape::Boulder, RockLook::Mossy, 1.7f, 0.5f, 1.2f, 9},
                              {RockShape::Boulder, RockLook::Weathered, 1.3f, 0.4f, 1.1f, 12},
                              {RockShape::Block, RockLook::Lichened, 1.6f, 0.5f, 1.2f, 9},
                              {RockShape::Block, RockLook::Textured, 1.1f, 0.4f, 1.1f, 12},
                              {RockShape::Slab, RockLook::Mossy, 1.6f, 0.6f, 1.2f, 8},
                              {RockShape::Cobble, RockLook::Weathered, 0.3f, 0.4f, 1.3f, 150},
                              {RockShape::Block, RockLook::Weathered, 0.3f, 0.35f, 1.2f, 170}};
        std::vector<Vector3> taken;// x, z and the reach of the large ones
        std::uint64_t nth = static_cast<std::uint64_t>(seed);
        for (const auto& kind : kinds) {
            RockParams p;
            p.shape = kind.shape;
            p.stone = stone;
            p.size = kind.size;
            p.seed = ++nth;
            p.textureSize = kind.size > 3.f ? 2 * textureSize : kind.size < 0.5f ? textureSize / 2 : textureSize;
            const auto rock = makeRock(p.dress(kind.look));
            const bool large = kind.size > 0.5f;
            // Seen from a few metres, where the second level is enough.
            auto mesh = InstancedMesh::create(rock.levels[1], rock.material, static_cast<std::size_t>(kind.count));
            mesh->castShadow = mesh->receiveShadow = true;
            std::size_t put = 0;
            for (int tries = 0; tries < 40 * kind.count && put < static_cast<std::size_t>(kind.count); ++tries) {
                const float scale = rng.nextFloat(kind.from, kind.to), reach = 0.5f * kind.size * scale;
                float x, z;
                if (large) {
                    x = rng.nextFloat(-13.f, 13.f);
                    z = rng.nextFloat(-17.f, 5.f);
                } else {
                    // Stones lie round the rocks they came off.
                    const auto& by = taken[static_cast<std::size_t>(rng.nextInt(0, static_cast<int>(taken.size()) - 1))];
                    const float a = rng.nextFloat(0.f, 2.f * math::PI), d = by.z * rng.nextFloat(0.75f, 1.f) + 1.3f * rng.nextFloat() * rng.nextFloat();
                    x = by.x + d * std::cos(a);
                    z = by.y + d * std::sin(a);
                }
                bool room = !large || std::hypot(x - 0.4f, z - 6.f) > 4.f;
                for (const auto& t : taken) room = room && (!large || std::hypot(t.x - x, t.y - z) > 0.8f * (t.z + reach));
                if (!room) continue;
                if (large) taken.emplace_back(x, z, reach);
                Quaternion q;
                q.setFromAxisAngle({0.f, 1.f, 0.f}, rng.nextFloat(0.f, 2.f * math::PI));
                Matrix4 m;
                m.compose({x, groundHeight(x, z) - 0.03f * reach, z}, q, {scale, scale, scale});
                mesh->setMatrixAt(put++, m);
            }
            mesh->setCount(put);
            field->add(mesh);
        }

        using vegetation::WildPlant;
        const auto material = vegetation::makeWildPlantMaterial();
        const auto place = [&](std::vector<Matrix4>& places, float x, float z, float smallest, float largest) {
            for (const auto& t : taken) {
                if (std::hypot(t.x - x, t.y - z) < 0.72f * t.z) return;
            }
            const float s = rng.nextFloat(smallest, largest);
            Quaternion q;
            q.setFromAxisAngle({0.f, 1.f, 0.f}, rng.nextFloat(0.f, 2.f * math::PI));
            Matrix4 m;
            m.compose({x, groundHeight(x, z), z}, q, {s, s, s});
            places.push_back(m);
        };
        const auto grow = [&](WildPlant plant, int s, std::vector<Matrix4> places) {
            plants.push_back(std::make_shared<Plants>(plant, s, material, std::move(places), packed));
            field->add(plants.back());
        };

        // Turf, a patch to each cell of a grid, moved about in it: strewn anyhow it would leave holes.
        constexpr float cell = 0.42f;
        std::array<std::vector<Matrix4>, 3> turf;
        for (float z0 = -19.f; z0 < 9.f; z0 += cell) {
            for (float x0 = -15.f; x0 < 15.f; x0 += cell) {
                const float x = x0 + cell * rng.nextFloat(), z = z0 + cell * rng.nextFloat(), chance = rng.nextFloat();
                const auto k = static_cast<std::size_t>(rng.nextInt(0, 2));
                if (turfAt(x, z) > 0.25f + 0.35f * chance) place(turf[k], x, z, 0.65f, 1.1f);
            }
        }
        for (int k = 0; k < 3; ++k) grow(WildPlant::Grass, 11 + k, std::move(turf[static_cast<std::size_t>(k)]));

        struct Strewn {
            WildPlant plant;
            int seed, count;
            float smallest, largest;
            float patchy;// how much of the clearing they keep to: higher, smaller patches
            float byRocks;// the share at the rocks' feet
        };
        const Strewn strewn[] = {{WildPlant::HairGrass, 23, 420, 0.7f, 1.1f, 0.12f, 0.f}, {WildPlant::Bilberry, 41, 260, 0.75f, 1.15f, 0.12f, 0.35f},
                                 {WildPlant::Bilberry, 42, 260, 0.75f, 1.15f, 0.12f, 0.35f}, {WildPlant::Moss, 47, 260, 0.8f, 1.6f, -0.2f, 0.9f},
                                 {WildPlant::Bracken, 53, 45, 0.5f, 0.8f, -0.1f, 0.8f}, {WildPlant::Bracken, 54, 45, 0.5f, 0.8f, -0.1f, 0.8f},
                                 {WildPlant::Daisy, 61, 110, 0.7f, 1.f, 0.1f, 0.f}};
        static const math::ImprovedNoise noise;
        for (const auto& kind : strewn) {
            std::vector<Matrix4> places;
            for (int tries = 0; tries < 12 * kind.count && static_cast<int>(places.size()) < kind.count; ++tries) {
                float x = rng.nextFloat(-15.f, 15.f), z = rng.nextFloat(-19.f, 9.f);
                if (rng.nextFloat() < kind.byRocks) {
                    const auto& by = taken[static_cast<std::size_t>(rng.nextInt(0, static_cast<int>(taken.size()) - 1))];
                    const float a = rng.nextFloat(0.f, 2.f * math::PI), d = by.z * rng.nextFloat(0.85f, 1.f) + 0.5f * rng.nextFloat();
                    x = by.x + d * std::cos(a);
                    z = by.y + d * std::sin(a);
                }
                if (noise.noise(x * 0.35f, 0.37f * static_cast<float>(kind.seed), z * 0.35f) < kind.patchy) continue;
                place(places, x, z, kind.smallest, kind.largest);
            }
            grow(kind.plant, kind.seed, std::move(places));
        }
        return field;
    }

    std::shared_ptr<Mesh> makeGround() {

        auto g = PlaneGeometry::create(80.f, 80.f, 1, 1);
        g->rotateX(-math::PI / 2);
        auto m = MeshStandardMaterial::create();
        m->color.setRGB(0.10f, 0.095f, 0.075f);
        m->roughness = 1.f;
        auto ground = Mesh::create(g, m);
        ground->receiveShadow = true;
        return ground;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string view = "shapes";
    int seed = 1;
    bool bare = false, wire = false;
    int level = -1;
    RockParams params;
    int stone = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool more = i + 1 < argc;
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--bare") bare = true;
        else if (arg == "--wire") wire = true;
        else if (arg == "--seed" && more) seed = std::atoi(argv[++i]);
        else if (arg == "--view" && more) view = argv[++i];
        else if (arg == "--stone" && more) stone = std::atoi(argv[++i]);
        else if (arg == "--texture" && more) params.textureSize = std::atoi(argv[++i]);
        else if (arg == "--level" && more) level = std::atoi(argv[++i]);
        else if (arg == "--look" && more) params.dress(static_cast<RockLook>(std::clamp(std::atoi(argv[++i]), 0, 4)));
        else if (arg == "--moss" && more) params.moss = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--wear" && more) params.wear = static_cast<float>(std::atof(argv[++i]));
    }
    int single = -1;
    for (std::size_t i = 0; i < shapeNames.size(); ++i) {
        if (view == shapeNames[i]) single = static_cast<int>(i);
    }

    Canvas canvas("Rocks", {{"aa", 4}});
    auto renderer = createRenderer(canvas, api);
    bool vulkanBackend = false;
#ifdef THREEPP_WITH_VULKAN
    vulkanBackend = dynamic_cast<VulkanRenderer*>(renderer.get()) != nullptr;
#endif
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;

    Scene scene;
    RGBELoader hdrLoader;
    const std::string data = DATA_FOLDER;
    if (auto sky = hdrLoader.load(data + "/textures/env/kloofendal_48d_partly_cloudy_puresky_2k.hdr")) {
        scene.environment = sky;
        scene.background = sky;
    }

    auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.88f), 2.6f);
    sun->position.set(-6.f, 9.f, 7.f);
    sun->castShadow = true;
    {
        auto* cam = sun->shadow->camera->as<OrthographicCamera>();
        cam->left = cam->bottom = -9.f;
        cam->right = cam->top = 9.f;
        cam->nearPlane = 1.f;
        cam->farPlane = 40.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0004f;
        sun->shadow->normalBias = 0.012f;
    }
    scene.add(sun);
    if (view != "field") scene.add(makeGround());

    auto rocks = Group::create();
    scene.add(rocks);

    std::vector<std::shared_ptr<Plants>> plants;
    double made = 0.0;
    int count = 0;
    const auto put = [&](RockParams p, float x, float z, float yaw) {
        const auto start = std::chrono::steady_clock::now();
        const auto rock = makeRock(p);
        made += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        ++count;
        if (bare) {
            rock.material->map = rock.material->roughnessMap = nullptr;
            rock.material->color.setRGB(0.22f, 0.22f, 0.21f);
        }
        rock.material->wireframe = wire;
        std::shared_ptr<Object3D> object;
        const auto one = [&](const std::shared_ptr<BufferGeometry>& g) {
            auto mesh = Mesh::create(g, rock.material);
            mesh->castShadow = mesh->receiveShadow = true;
            return mesh;
        };
        object = one(rock.levels[level < 0 ? 0 : std::min<std::size_t>(level, rock.levels.size() - 1)]);
        object->position.set(x, 0.f, z);
        object->rotation.y = yaw;
        rocks->add(object);
    };

    const auto build = [&] {
        rocks->clear();
        plants.clear();
        made = 0.0;
        count = 0;
        params.stone = static_cast<Stone>(stone);
        params.seed = static_cast<std::uint64_t>(seed);
        if (single >= 0) {
            params.shape = static_cast<RockShape>(single);
            params.size = shapeSizes[single];
            put(params, 0.f, 0.f, 0.f);
        } else if (view == "scans") {
            for (int i = 0; i < 6; ++i) {
                params.shape = i % 2 == 0 ? RockShape::Boulder : RockShape::Block;
                params.size = 1.9f;
                params.seed = static_cast<std::uint64_t>(seed + i);
                put(params, -5.5f + 2.2f * static_cast<float>(i), 1.6f, 0.6f * static_cast<float>(i));
            }
            GLTFLoader loader;
            if (auto gltf = loader.load(data + "/models/gltf/rock_moss_set_02/rock_moss_set_02_1k.gltf")) {
                gltf->scene->updateMatrixWorld(true);
                std::vector<std::shared_ptr<Mesh>> scans;
                gltf->scene->traverseType<Mesh>([&](Mesh& m) {
                    auto g = m.geometry()->clone();
                    Vector3 t, s;
                    Quaternion q;
                    m.matrixWorld->decompose(t, q, s);
                    g->applyMatrix4(Matrix4().compose({}, q, s));
                    g->computeBoundingBox();
                    const auto& b = *g->boundingBox;
                    g->translate(-0.5f * (b.min().x + b.max().x), -b.min().y - 0.15f, -0.5f * (b.min().z + b.max().z));
                    auto mesh = Mesh::create(g, m.material());
                    if (bare) mesh->setMaterial(MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.22f, 0.22f, 0.21f)).roughness(0.9f)));
                    mesh->castShadow = mesh->receiveShadow = true;
                    scans.push_back(mesh);
                });
                for (std::size_t i = 0; i < scans.size() && i < 6; ++i) {
                    scans[i]->position.set(-5.5f + 2.2f * static_cast<float>(i), 0.f, -1.7f);
                    rocks->add(scans[i]);
                }
            }
        } else if (view == "field") {
            const auto start = std::chrono::steady_clock::now();
            rocks->add(makeField(seed, params.textureSize, params.stone, plants, !vulkanBackend));
            made = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            count = 8;
        } else if (view == "looks") {
            for (int l = 0; l < 5; ++l) {
                for (int k = 0; k < 2; ++k) {
                    auto p = params;
                    p.dress(static_cast<RockLook>(l));
                    p.shape = k == 0 ? RockShape::Block : RockShape::Boulder;
                    p.size = 1.6f;
                    p.seed = static_cast<std::uint64_t>(seed + k);
                    put(p, -4.2f + 2.1f * static_cast<float>(l), k == 0 ? -1.f : 1.2f, 0.4f);
                }
            }
        } else if (view == "stones") {
            for (int s = 0; s < 4; ++s) {
                for (int k = 0; k < 2; ++k) {
                    params.shape = k == 0 ? RockShape::Block : RockShape::Boulder;
                    params.stone = static_cast<Stone>(s);
                    params.size = 1.6f;
                    params.seed = static_cast<std::uint64_t>(seed + s + 4 * k);
                    put(params, -3.3f + 2.2f * static_cast<float>(s), k == 0 ? -0.9f : 1.f, 0.3f * static_cast<float>(s));
                }
            }
        } else {
            const float at[][2] = {{-3.4f, 0.4f}, {-1.4f, 0.6f}, {0.7f, 0.9f}, {-0.4f, 2.4f}, {1.2f, -2.6f}};
            for (int i = 0; i < 5; ++i) {
                params.shape = static_cast<RockShape>(i);
                params.size = shapeSizes[i];
                put(params, at[i][0], at[i][1], 0.f);
            }
        }
        std::cout << count << " rocks in " << made << " ms" << std::endl;
    };
    build();

    if (single < 0 && view != "looks") {
        auto person = HumanoidModel::create();
        person->position.set(view == "shapes" ? 3.4f : 6.6f, 0.f, 0.2f);
        if (view == "field") person->position.set(2.6f, groundHeight(2.6f, 0.5f), 0.5f);
        person->rotation.y = -0.6f;
        scene.add(person);
    }

    PerspectiveCamera camera(45.f, canvas.aspect(), 0.05f, 200.f);
    OrbitControls controls{camera, canvas};
    if (single >= 0) {
        const float s = shapeSizes[single];
        camera.position.set(-0.75f * s, 0.75f * s, 1.45f * s);
        controls.target.set(0.f, 0.2f * s, 0.f);
    } else if (view == "field") {
        camera.position.set(0.4f, groundHeight(0.4f, 8.f) + 1.7f, 8.f);
        controls.target.set(-0.4f, groundHeight(0.f, -2.f) + 0.5f, -2.f);
    } else if (view == "looks") {
        camera.position.set(0.f, 4.2f, 8.f);
        controls.target.set(0.f, 0.1f, 0.f);
    } else if (view == "scans" || view == "stones") {
        camera.position.set(0.f, view == "scans" ? 8.f : 3.f, view == "scans" ? 11.f : 7.f);
        controls.target.set(0.f, 0.f, -0.1f);
    } else {
        camera.position.set(-0.6f, 2.3f, 6.8f);
        controls.target.set(-0.1f, 0.45f, 0.f);
    }
    controls.update();

    bool editing = false, changed = false;
    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Rocks");
        panel.onEdit([&] { editing = true; }, [&] { editing = false; });
        panel.onChange([&] { changed = true; });
        panel.slider("Seed", seed, 0, 100);
        panel.select("Stone", stone, stoneNames);
        for (int l = 0; l < 5; ++l) {
            panel.button(lookNames[l], [&, l] {
                params.dress(static_cast<RockLook>(l));
                changed = true;
            });
        }
        panel.slider("Wear", params.wear, 0.f, 1.f);
        panel.slider("Weathering", params.weathering, 0.f, 1.f);
        panel.slider("Coarseness", params.coarseness, 0.f, 1.f);
        panel.slider("Moss", params.moss, 0.f, 1.f);
        panel.slider("Lichen", params.lichen, 0.f, 1.f);
        panel.checkbox("Bare", bare);
        panel.checkbox("Wireframe", wire);
        panel.body().add<ui::RendererSettings>(*renderer);
    }

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    canvas.animate([&] {
        if (changed && !editing) {
            build();
            changed = false;
        }
        for (const auto& kind : plants) kind->update(camera.position);
        renderer->render(scene, camera);
        if (!shot) ui.render(*renderer);
    });
}
