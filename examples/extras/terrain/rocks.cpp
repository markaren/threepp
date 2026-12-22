// Generated rocks: every shape and stone, with a panel for their parameters.
//
//   rocks [--vulkan | --gl] [--seed N] [--look N] [--stone N] [--texture N] [--level N] [--moss f] [--wear f]
//         [--view shapes | looks | field | stones | scans | <shape>] [--bare] [--wire]
//
// `--view looks` shows the same boulder and the same block newly broken, weathered, textured, lichened
// and mossy, from left to right, and `--view stones` the four stones. `--view scans` puts a row of
// generated boulders in front of scanned ones (Poly Haven's Rock Moss Set 02, CC0). `--view boulder`,
// `block`, `slab`, `cobble` and `outcrop` show one rock up close. `--view field` stands instanced rocks
// of every kind in a clearing, with undergrowth round them. `--level` shows one level of detail, 0 the
// finest. `--bare` leaves the colour off, for the shape alone. The android is 1.78 m tall.

#include "renderer_factory.hpp"

#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/Undergrowth.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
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

    std::shared_ptr<Mesh> makeClearing() {

        static const math::ImprovedNoise noise;
        auto g = PlaneGeometry::create(70.f, 70.f, 350, 350);
        g->rotateX(-math::PI / 2);
        auto* p = g->getAttribute<float>("position");
        std::vector<float> colours;
        for (int i = 0; i < p->count(); ++i) {
            const float x = p->getX(i), z = p->getZ(i);
            p->setY(i, groundHeight(x, z) + 0.015f * noise.noise(x * 2.3f, 1.f, z * 2.3f));
            const float turf = std::clamp(0.62f + 1.1f * noise.noise(x * 0.21f, 7.f, z * 0.21f) + 0.5f * noise.noise(x * 0.9f, 2.f, z * 0.9f), 0.f, 1.f);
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

    // A few rocks of every kind, instanced over the clearing, and plants where no rock stands.
    std::shared_ptr<Group> makeField(int seed, int textureSize, Stone stone) {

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

        const auto material = vegetation::makeUndergrowthMaterial();
        const std::pair<std::shared_ptr<BufferGeometry>, int> plants[] = {
                {vegetation::makeGrassTuft(11), 5200}, {vegetation::makeGrassTuft(23), 5200}, {vegetation::makeGrassTuft(37, true), 2600},
                {vegetation::makeBilberry(41), 1500}, {vegetation::makeFern(53), 420}, {vegetation::makeFern(54), 420},
                {vegetation::makeFlowers(61, {0.80f, 0.80f, 0.72f}), 130}};
        static const math::ImprovedNoise noise;
        float salt = 0.f;
        for (const auto& [geometry, count] : plants) {
            auto mesh = InstancedMesh::create(geometry, material, static_cast<std::size_t>(count));
            mesh->receiveShadow = true;
            mesh->sway = InstanceSway{0.22f, 0.05f, 1.7f, {}};
            salt += 3.7f;
            const bool fern = count < 500 && count > 200;
            std::size_t put = 0;
            for (int tries = 0; tries < 12 * count && put < static_cast<std::size_t>(count); ++tries) {
                float x = rng.nextFloat(-15.f, 15.f), z = rng.nextFloat(-19.f, 9.f);
                if (fern && rng.nextFloat() < 0.8f) {// ferns keep to the rocks' feet
                    const auto& by = taken[static_cast<std::size_t>(rng.nextInt(0, static_cast<int>(taken.size()) - 1))];
                    const float a = rng.nextFloat(0.f, 2.f * math::PI);
                    x = by.x + (by.z + 0.35f * rng.nextFloat()) * std::cos(a);
                    z = by.y + (by.z + 0.35f * rng.nextFloat()) * std::sin(a);
                }
                if (noise.noise(x * 0.35f, salt, z * 0.35f) + (fern ? 0.4f : 0.05f) < 0.35f * rng.nextFloat()) continue;
                bool room = true;
                for (const auto& t : taken) room = room && std::hypot(t.x - x, t.y - z) > 0.72f * t.z;
                if (!room) continue;
                const float s = rng.nextFloat(0.6f, 1.25f);
                Quaternion q;
                q.setFromAxisAngle({0.f, 1.f, 0.f}, rng.nextFloat(0.f, 2.f * math::PI));
                Matrix4 m;
                m.compose({x, groundHeight(x, z), z}, q, {s, s, s});
                mesh->setMatrixAt(put++, m);
            }
            mesh->setCount(put);
            field->add(mesh);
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
            rocks->add(makeField(seed, params.textureSize, params.stone));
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
        renderer->render(scene, camera);
        if (!shot) ui.render(*renderer);
    });
}
