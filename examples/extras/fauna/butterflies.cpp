// Generated butterflies of a Norwegian summer over a patch of meadow, where they flutter, glide, feed and dance. S puts up
// those near where you look.
//
//   butterflies [--vulkan | --gl] [--view meadow | close | board | under | one] [--species NAME] [--count N] [--seed N]
//               [--size W H] [--shot FILE.png] [--film FOLDER --seconds S] [--at SECONDS]
//
//   --view close    one of --species on a flower, near; its film shows it come, sit and be put up (--seconds 8)
//   --view board    all seven laid out, their upper sides (under: their other sides)
//   --view one      a single one: --pose spread | shut | PHASE (0..1 of a beat), --angle top | side | front | quarter | head
//
// A film is a picture for every 1/60 s: a wingbeat takes a tenth of a second.

#include "renderer_factory.hpp"

#include "threepp/extras/fauna/Butterflies.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/threepp.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>

using namespace threepp;
using vegetation::WildPlant;

namespace {

    float ground(float x, float z) {
        return 0.045f * std::sin(0.9f * x + 0.4f) * std::cos(0.7f * z) + 0.015f * std::sin(2.3f * x + 1.7f * z);
    }

    // A patch of meadow: turf, grasses and flowers, and where on the flowers something may sit.
    struct Meadow {

        std::vector<std::shared_ptr<vegetation::ScatterField>> fields;
        std::vector<fauna::ButterflyFlower> flowers;

        Meadow(Scene& scene, std::uint64_t seed) {

            auto earth = PlaneGeometry::create(80.f, 80.f, 320, 320);
            earth->rotateX(-math::PI / 2.f);
            auto* p = earth->getAttribute<float>("position");
            for (size_t i = 0; i < static_cast<size_t>(p->count()); ++i) p->setY(i, ground(p->getX(i), p->getZ(i)) - 0.005f);
            earth->computeVertexNormals();
            auto soil = Mesh::create(earth, MeshStandardMaterial::create({{"color", Color(0x46521f)}, {"roughness", 1.f}}));
            soil->receiveShadow = true;
            scene.add(soil);

            math::Rng rng(seed);

            // How many of each, between which distances from the middle.
            struct Kind {
                WildPlant plant;
                int count;
                float inner, outer;
                int seeds;
            };
            const Kind kinds[]{
                    {WildPlant::MeadowGrass, 900, 1.6f, 17.f, 4},
                    {WildPlant::HairGrass, 120, 0.9f, 6.f, 3},
                    {WildPlant::Daisy, 85, 0.f, 3.4f, 5},
                    {WildPlant::Buttercup, 100, 0.f, 4.f, 5},
                    {WildPlant::Clover, 180, 0.f, 3.6f, 5},
                    {WildPlant::Cranesbill, 30, 0.5f, 4.f, 3},
                    {WildPlant::CowParsley, 16, 2.4f, 6.f, 3}};

            std::vector<std::pair<WildPlant, std::vector<std::vector<vegetation::ScatterField::Place>>>> laid;
            const auto place = [&](float x, float z, float size, float yaw) {
                vegetation::ScatterField::Place at;
                at.at.compose({x, ground(x, z), z}, Quaternion().setFromAxisAngle({0.f, 1.f, 0.f}, yaw), {size, size, size});
                const float tone = rng.nextFloat(0.86f, 1.12f);
                at.color.setRGB(tone, tone, tone * rng.nextFloat(0.9f, 1.05f));
                return at;
            };

            // The turf: a grid of patches, each moved about in its cell.
            {
                std::vector<std::vector<vegetation::ScatterField::Place>> seeds(6);
                constexpr float cell = 0.34f, reach = 21.f;
                for (float x = -reach; x < reach; x += cell) {
                    for (float z = -reach; z < reach; z += cell) {
                        const float px = x + rng.nextFloat(0.f, cell), pz = z + rng.nextFloat(0.f, cell);
                        if (px * px + pz * pz > reach * reach) continue;
                        const auto seed = static_cast<size_t>(rng.nextFloat() * 5.999f);
                        seeds[seed].push_back(place(px, pz, rng.nextFloat(0.75f, 1.15f), rng.nextFloat(0.f, math::TWO_PI)));
                    }
                }
                laid.emplace_back(WildPlant::Grass, std::move(seeds));
            }

            for (const Kind& kind : kinds) {
                std::vector<std::vector<vegetation::ScatterField::Place>> seeds(kind.seeds);
                std::vector<std::vector<vegetation::WildPlantFlower>> blooms;
                for (int s = 0; s < kind.seeds; ++s) blooms.push_back(vegetation::wildPlantFlowers(kind.plant, s));
                for (int i = 0; i < kind.count; ++i) {
                    const float r = std::sqrt(rng.nextFloat(kind.inner * kind.inner, kind.outer * kind.outer)), a = rng.nextFloat(0.f, math::TWO_PI);
                    const int s = static_cast<int>(rng.nextFloat() * (static_cast<float>(kind.seeds) - 0.001f));
                    const auto at = place(r * std::cos(a), r * std::sin(a), rng.nextFloat(0.82f, 1.12f), rng.nextFloat(0.f, math::TWO_PI));
                    // Nothing tall stands right before the camera.
                    const bool tall = kind.plant == WildPlant::MeadowGrass || kind.plant == WildPlant::HairGrass || kind.plant == WildPlant::CowParsley;
                    if (tall && r * std::sin(a) > 0.5f && std::abs(r * std::cos(a)) < 1.4f) continue;
                    seeds[s].push_back(at);
                    for (const auto& bloom : blooms[s]) {
                        Vector3 where = bloom.position, up = bloom.normal;
                        where.applyMatrix4(at.at);
                        up.transformDirection(at.at);
                        flowers.push_back({where, up, true});
                    }
                }
                laid.emplace_back(kind.plant, std::move(seeds));
            }

            for (auto& [plant, seeds] : laid) {
                const auto material = vegetation::makeWildPlantMaterial(plant);
                const auto distances = vegetation::wildPlantDistances(plant);
                for (int s = 0; s < static_cast<int>(seeds.size()); ++s) {
                    if (seeds[s].empty()) continue;
                    std::vector<vegetation::ScatterField::Level> levels;
                    for (int l = 0; l < vegetation::kWildPlantLevels; ++l) {
                        vegetation::ScatterField::Level level;
                        level.geometry = vegetation::makeWildPlant(plant, s, l);
                        level.from = l == 0 ? 0.f : 1.3f * distances[l - 1];
                        levels.push_back(level);
                    }
                    auto field = std::make_shared<vegetation::ScatterField>(levels, material, std::move(seeds[s]));
                    scene.add(field);
                    fields.push_back(field);
                }
            }
        }

        void update(const Vector3& camera) {
            for (auto& field : fields) field->update(camera);
        }
    };

    struct Options {
        std::optional<GraphicsAPI> api;
        std::string view = "meadow", species = "peacock", pose = "spread", angle = "quarter", shot, film;
        int count = 36, width = 1600, height = 900;
        std::uint64_t seed = 3;
        float at = 9.f, seconds = 8.f;

        [[nodiscard]] bool capturing() const { return !shot.empty() || !film.empty(); }
    };

    fauna::ButterflySpecies speciesOf(const std::string& name) {
        const auto squeeze = [](const std::string& s) {
            std::string out;
            for (const char c : s) {
                if (std::isalnum(static_cast<unsigned char>(c))) out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return out;
        };
        for (const auto species : fauna::butterflySpecies) {
            if (squeeze(fauna::butterflyTraits(species).name) == squeeze(name)) return species;
        }
        std::cerr << "no such butterfly: " << name << std::endl;
        return fauna::ButterflySpecies::Peacock;
    }

    // Renders one picture, or a film of `seconds`; `step` moves the world on and places the camera.
    void capture(Renderer& renderer, Scene& scene, Camera& camera, const Options& options, const std::function<void(float t, float dt)>& step) {

#ifdef THREEPP_WITH_VULKAN
        if (auto* vk = dynamic_cast<VulkanRenderer*>(&renderer)) vk->setRenderScale(1.f);
#endif
        step(0.f, 0.f);
        for (int i = 0; i < 24; ++i) renderer.render(scene, camera);
        if (options.film.empty()) {
            renderer.writeFramebuffer(options.shot);
            return;
        }
        std::filesystem::create_directories(options.film);
        const int frames = static_cast<int>(options.seconds * 60.f);
        for (int f = 0; f < frames; ++f) {
            step(static_cast<float>(f) / 60.f, 1.f / 60.f);
            renderer.render(scene, camera);
            const std::string n = std::to_string(f);
            renderer.writeFramebuffer(std::filesystem::path(options.film) / (std::string(4 - std::min<size_t>(4, n.size()), '0') + n + ".png"));
        }
    }

    // A summer's sky and its sun, shading `half` metres round the origin.
    std::shared_ptr<DirectionalLight> daylight(Scene& scene, float half) {

        RGBELoader loader;
        if (auto sky = loader.load(std::string(DATA_FOLDER) + "/textures/env/kloofendal_48d_partly_cloudy_puresky_2k.hdr")) {
            scene.environment = sky;
            scene.background = sky;
        } else {
            scene.background = Color(0x9fb8d0);
        }
        auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.86f), 2.8f);
        sun->position.set(2.5f, 3.7f, 2.25f);
        sun->castShadow = true;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0002f;
        sun->shadow->normalBias = 0.0015f;
        auto* reach = sun->shadow->camera->as<OrthographicCamera>();
        reach->left = reach->bottom = -half;
        reach->right = reach->top = half;
        reach->nearPlane = 0.5f;
        reach->farPlane = 12.f;
        scene.add(sun);
        return sun;
    }

    // When one of a species next comes down on a flower that can be seen well and basks there, found by flying a twin of the
    // swarm ahead: the same parameters and the same steps give the same flight.
    struct Landing {
        int butterfly = -1;
        float at = 0.f;  // seconds from the start
        Vector3 seat;
        Quaternion facing;
    };

    std::optional<Landing> nextLanding(const fauna::ButterfliesParams& params, const Meadow& meadow, fauna::ButterflySpecies species,
                                       float after, float sits) {

        fauna::Butterflies twin(params);
        twin.setGround(ground);
        twin.setFlowers(meadow.flowers);
        std::vector<bool> sat(static_cast<size_t>(twin.count()), false);
        // Those that have just sat down, and how many steps each has had its wings open since.
        struct Watched {
            Landing landing;
            int open = 0, steps = 0;
        };
        std::vector<Watched> watched;
        const int whole = static_cast<int>(sits * 60.f);
        for (int step = 1; step < 60 * 600; ++step) {
            twin.update(1.f / 60.f);
            const float t = static_cast<float>(step) / 60.f;
            for (int i = 0; i < twin.count(); ++i) {
                const auto& f = twin.flier(i);
                const bool sitting = f.state == fauna::ButterflyState::Settled;
                if (sitting && !sat[i] && f.species == species && t > after) {
                    const auto& flower = meadow.flowers[f.flower];
                    // High among the plants, facing up, not far out.
                    if (flower.position.y > 0.3f && flower.normal.y > 0.85f && std::hypot(flower.position.x, flower.position.z) < 1.3f) {
                        watched.push_back({{i, t, f.position, f.rotation}});
                    }
                }
                sat[i] = sitting;
            }
            for (auto w = watched.begin(); w != watched.end();) {
                const auto& f = twin.flier(w->landing.butterfly);
                if (f.state != fauna::ButterflyState::Settled) {
                    w = watched.erase(w);
                    continue;
                }
                w->open += f.pose.raise < 0.35f;
                // A second after landing it sits as it will, turned the way it faces.
                if (++w->steps == 60) {
                    w->landing.seat = f.position;
                    w->landing.facing = f.rotation;
                }
                if (w->steps >= whole) {
                    if (w->open > whole * 6 / 10) return w->landing;
                    w = watched.erase(w);
                    continue;
                }
                ++w;
            }
        }
        return std::nullopt;
    }

    int meadowViews(Canvas& canvas, Renderer& renderer, const Options& options) {

        const bool close = options.view == "close";
        renderer.toneMappingExposure = 1.25f;
        Scene scene;
        auto sun = daylight(scene, close ? 0.35f : 4.f);
        auto aim = Object3D::create();
        sun->setTarget(*aim);
        scene.add(aim);

        Meadow meadow(scene, options.seed);

        fauna::ButterfliesParams params;
        params.count = options.count;
        params.radius = 1.6f;
        params.height = 1.f;
        params.seed = static_cast<std::uint32_t>(options.seed);
        auto butterflies = fauna::Butterflies::create(params);
        butterflies->setGround(ground);
        butterflies->setFlowers(meadow.flowers);
        scene.add(butterflies);
        std::cout << meadow.flowers.size() << " flowers" << std::endl;

        // Low, about where they fly.
        PerspectiveCamera camera(close ? 26.f : 40.f, canvas.aspect(), 0.01f, 200.f);
        Vector3 target(0.f, 0.44f, -0.1f);
        camera.position.set(0.22f, 0.76f, 1.12f);

        // The close view: a picture has one sitting, a film shows it come, sit and leave.
        std::optional<Landing> landing;
        constexpr float kBefore = 2.2f, kSits = 4.5f;// of the film, before it lands and while it sits
        if (close) landing = nextLanding(params, meadow, speciesOf(options.species), options.at, kSits);
        const float warm = !landing ? options.at : options.film.empty() ? landing->at + 1.f : landing->at - kBefore;
        for (int step = 0; step < static_cast<int>(std::lround(warm * 60.f)); ++step) butterflies->update(1.f / 60.f);

        int hero = -1;
        if (landing) {
            hero = landing->butterfly;
            // A picture waits for the wings to be open.
            for (int step = 0; options.film.empty() && step < 180 && butterflies->flier(hero).pose.raise > 0.2f; ++step) {
                butterflies->update(1.f / 60.f);
            }
            target = landing->seat;
            Vector3 from(0.62f, 0.85f, 0.52f);
            from.applyQuaternion(landing->facing);
            from.y = std::abs(from.y) + 0.25f;
            from.normalize();
            camera.position = target + from * 0.23f;
            std::cout << "it lands after " << landing->at << " s" << std::endl;
        }
        camera.lookAt(target);
        aim->position.copy(target);
        sun->position.copy(target + Vector3(2.5f, 3.7f, 2.25f));

        if (options.capturing()) {
            const Vector3 start = camera.position, look = target;
            capture(renderer, scene, camera, options, [&](float t, float dt) {
                butterflies->update(dt);
                if (close) {
                    // It sits a while, then something puts it up and it is gone. The camera stays on the flower.
                    const float off = kBefore + kSits;
                    if (hero >= 0 && dt > 0.f && t >= off && t - dt < off) butterflies->startle(landing->seat - Vector3(0.05f, 0.1f, 0.05f), 0.2f);
                    const float turn = options.film.empty() ? 0.f : 0.3f * (t / std::max(options.seconds, 1.f) - 0.5f);
                    Vector3 round = start - look;
                    round.applyAxisAngle({0.f, 1.f, 0.f}, turn);
                    camera.position = look + round;
                } else {
                    const float turn = options.film.empty() ? 0.f : 0.04f * t;
                    Vector3 round = start - look;
                    round.applyAxisAngle({0.f, 1.f, 0.f}, turn);
                    camera.position = look + round * (1.f - 0.012f * t);
                }
                camera.lookAt(target);
                meadow.update(camera.position);
            });
            return 0;
        }

        OrbitControls controls{camera, canvas};
        controls.target.copy(target);
        controls.update();
        canvas.onWindowResize([&](WindowSize size) {
            camera.aspect = size.aspect();
            camera.updateProjectionMatrix();
            renderer.setSize(size);
        });
        KeyAdapter keys(KeyAdapter::Mode::KEY_PRESSED, [&](KeyEvent e) {
            if (e.key == Key::S) butterflies->startle(controls.target, 0.9f);
        });
        canvas.addKeyListener(keys);
        Clock clock;
        canvas.animate([&] {
            butterflies->update(std::min(clock.getDelta(), 0.05f));
            controls.update();
            meadow.update(camera.position);
            renderer.render(scene, camera);
        });
        return 0;
    }

    // All seven on a pale board, or one of them close up.
    int stillViews(Canvas& canvas, Renderer& renderer, const Options& options) {

        const bool one = options.view == "one", under = options.view == "under";
        Scene scene;
        scene.background = Color(0xcfc8b8);
        RGBELoader loader;
        if (auto hall = loader.load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) scene.environment = hall;
        auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.88f), 1.4f);
        sun->position.set(0.5f, 1.2f, 0.7f);
        sun->castShadow = true;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0002f;
        sun->shadow->normalBias = 0.001f;
        auto* reach = sun->shadow->camera->as<OrthographicCamera>();
        reach->left = reach->bottom = -0.25f;
        reach->right = reach->top = 0.25f;
        reach->nearPlane = 0.2f;
        reach->farPlane = 4.f;
        scene.add(sun);
        auto board = Mesh::create(PlaneGeometry::create(2.f, 2.f), MeshStandardMaterial::create({{"color", Color(0xbdb6a6)}, {"roughness", 0.95f}}));
        board->rotation.x = -math::PI / 2.f;
        board->receiveShadow = true;
        scene.add(board);

        std::vector<std::shared_ptr<fauna::Butterfly>> shown;
        PerspectiveCamera camera(20.f, canvas.aspect(), 0.005f, 20.f);
        Vector3 target(0.f, 0.f, 0.f);

        if (one) {
            const auto butterfly = fauna::Butterfly::create(speciesOf(options.species));
            fauna::ButterflyPose pose;
            if (options.pose == "shut") {
                pose.raise = pose.hindRaise = 1.6f;
                pose.sweep = -0.24f;
            } else if (options.pose == "spread") {
                pose.raise = 0.06f;
                pose.hindRaise = 0.03f;
                pose.sweep = 0.06f;
            } else {
                pose = fauna::butterflyBeat(butterfly->species(), std::strtof(options.pose.c_str(), nullptr));
            }
            butterfly->pose(pose);
            const float span = fauna::butterflyTraits(butterfly->species()).span;
            butterfly->position.y = butterfly->body().stand;
            scene.add(butterfly);
            shown.push_back(butterfly);
            target.set(0.f, butterfly->body().stand + (options.pose == "shut" ? 0.3f * span : 0.f), -0.04f * span);
            Vector3 off(0.55f, 0.62f, 0.55f);
            if (options.angle == "top") off = {0.f, 1.f, -0.001f}, camera.up.set(0.f, 0.f, 1.f);
            else if (options.angle == "side") off = {1.f, 0.12f, 0.f};
            else if (options.angle == "front") off = {0.1f, 0.22f, 1.f};
            else if (options.angle == "low") off = {0.75f, 0.2f, 0.55f};
            else if (options.angle == "head") off = {0.5f, 0.28f, 0.8f};
            off.normalize();
            const float far = (options.angle == "head" ? 1.1f : 3.6f) * span;
            if (options.angle == "head") target.set(0.f, butterfly->body().stand + 0.001f, 0.004f);
            camera.position = target + off * far;
        } else {
            for (int i = 0; i < 7; ++i) {
                const auto butterfly = fauna::Butterfly::create(fauna::butterflySpecies[static_cast<size_t>(i)]);
                fauna::ButterflyPose pose;
                pose.raise = 0.02f;
                pose.sweep = 0.06f;
                pose.legs = 0.f;
                butterfly->pose(pose);
                const int row = i / 4, col = i % 4;
                butterfly->position.set((row == 0 ? 1.5f - static_cast<float>(col) : 1.f - static_cast<float>(col)) * 0.090f, 0.015f, (0.5f - static_cast<float>(row)) * 0.072f);
                if (under) butterfly->rotation.z = math::PI;
                scene.add(butterfly);
                shown.push_back(butterfly);
            }
            // Farther off where the window is narrow, so all seven stay in.
            camera.position.set(0.f, std::max(0.68f, 1.16f / canvas.aspect()), -0.0001f);
            camera.up.set(0.f, 0.f, 1.f);
        }
        camera.lookAt(target);

        if (options.capturing()) {
            capture(renderer, scene, camera, options, [&](float t, float) {
                if (!options.film.empty() && one) {
                    shown[0]->pose(fauna::butterflyBeat(shown[0]->species(), t * 3.f));
                }
            });
            return 0;
        }
        OrbitControls controls{camera, canvas};
        controls.target.copy(target);
        controls.update();
        canvas.onWindowResize([&](WindowSize size) {
            camera.aspect = size.aspect();
            camera.updateProjectionMatrix();
            renderer.setSize(size);
        });
        canvas.animate([&] {
            controls.update();
            renderer.render(scene, camera);
        });
        return 0;
    }

}// namespace

int main(int argc, char** argv) {

    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
        if (arg == "--vulkan") options.api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") options.api = GraphicsAPI::OpenGL;
        else if (arg == "--view") options.view = next();
        else if (arg == "--species") options.species = next();
        else if (arg == "--pose") options.pose = next();
        else if (arg == "--angle") options.angle = next();
        else if (arg == "--count") options.count = static_cast<int>(number());
        else if (arg == "--seed") options.seed = static_cast<std::uint64_t>(number());
        else if (arg == "--size") options.width = static_cast<int>(number()), options.height = static_cast<int>(number());
        else if (arg == "--shot") options.shot = next();
        else if (arg == "--film") options.film = next();
        else if (arg == "--at") options.at = number();
        else if (arg == "--seconds") options.seconds = number();
    }

    Canvas canvas("Butterflies", {{"size", WindowSize{options.width, options.height}}, {"antialiasing", 4}, {"vsync", false}, {"headless", options.capturing()}});
    auto renderer = createRenderer(canvas, options.api);
    // Neutral keeps the wings' colours as they are.
    renderer->toneMapping = ToneMapping::Neutral;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;

    if (options.view == "board" || options.view == "under" || options.view == "one") return stillViews(canvas, *renderer, options);
    return meadowViews(canvas, *renderer, options);
}
