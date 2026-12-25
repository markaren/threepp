// A generated red squirrel that sits, eats, looks about, hops and climbs.
//
//   squirrel [--vulkan | --gl] [--act stand | sit | eat | rise | forage | dig | cling | hop | climb | all] [--view side | front | head | back | quarter]
//            [--level 0..3] [--winter f] [--seed N] [--at seconds] [--size W H] [--bare]
//            [--shot FILE.png]           one picture, taken `--at` seconds in, without a window
//            [--film FOLDER --seconds s] a picture for every 1/30 s from `--at` on
//
// `--act all`, the default, goes through everything it can do round a log and a trunk. `--bare` leaves its fur off.

#include "renderer_factory.hpp"

#include "threepp/extras/fauna/Squirrel.hpp"
#include "threepp/extras/geometry/DistanceField.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/threepp.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

using namespace threepp;
using fauna::Squirrel;

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    fauna::SquirrelParams params;
    std::string what = "all", view = "quarter", shot, film;
    int width = 1280, height = 800, level = -1;
    float at = 2.f, seconds = 4.f;
    bool bare = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--act") what = next();
        else if (arg == "--view") view = next();
        else if (arg == "--level") level = static_cast<int>(number());
        else if (arg == "--winter") params.winter = number();
        else if (arg == "--seed") params.seed = static_cast<std::uint64_t>(number());
        else if (arg == "--at") at = number();
        else if (arg == "--seconds") seconds = number();
        else if (arg == "--size") width = static_cast<int>(number()), height = static_cast<int>(number());
        else if (arg == "--shot") shot = next();
        else if (arg == "--film") film = next();
        else if (arg == "--bare") bare = true;
    }
    const bool capturing = !shot.empty() || !film.empty();

    Canvas canvas("Squirrel", {{"size", WindowSize{width, height}}, {"antialiasing", 4}, {"vsync", false}, {"headless", capturing}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;

    Scene scene;
    scene.background = Color(0x9aa3a0);
    RGBELoader loader;
    if (auto hall = loader.load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) scene.environment = hall;
    auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.88f), 2.6f);
    sun->position.set(1.6f, 2.4f, 2.f);
    sun->castShadow = true;
    {
        auto* reach = sun->shadow->camera->as<OrthographicCamera>();
        reach->left = reach->bottom = -1.1f;
        reach->right = reach->top = 1.1f;
        reach->nearPlane = 0.5f;
        reach->farPlane = 7.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0004f;
        sun->shadow->normalBias = 0.002f;
    }
    scene.add(sun);

    // Something to walk on: the floor, a log and a trunk.
    const auto wood = MeshStandardMaterial::create({{"color", Color(0x6b5a48)}, {"roughness", 0.9f}}), soil = MeshStandardMaterial::create({{"color", Color(0x77705f)}, {"roughness", 0.95f}});
    auto floor = Mesh::create(PlaneGeometry::create(8.f, 8.f), soil);
    floor->rotation.x = -math::PI / 2.f;
    floor->receiveShadow = true;
    scene.add(floor);
    auto log = Mesh::create(CylinderGeometry::create(0.10f, 0.12f, 1.6f, 48, 8), wood);
    log->position.set(0.f, 0.085f, -0.55f);
    log->rotation.z = math::PI / 2.f;
    auto trunk = Mesh::create(CylinderGeometry::create(0.15f, 0.19f, 2.6f, 48, 12), wood);
    trunk->position.set(-0.75f, 1.3f, 0.25f);
    SurfaceSet solids;
    for (const auto& m : {log, trunk}) {
        m->castShadow = m->receiveShadow = true;
        m->updateMatrixWorld(true);
        solids.addObject(*m);
        scene.add(m);
    }

    auto squirrel = std::make_shared<Squirrel>(params, [&](const Vector3& p) { return std::min(p.y, solids.distance(p, 0.5f)); });
    scene.add(squirrel);
    size_t triangles = 0;
    for (const auto& g : {squirrel->body().levels[0].skin, squirrel->body().levels[0].fur, squirrel->body().levels[0].eyes}) triangles += static_cast<size_t>(g->getIndex()->count()) / 3;
    std::cout << "squirrel " << triangles << " triangles, " << squirrel->body().levels[0].fur->getAttribute<float>("position")->count() / 5 << " hairs or so" << std::endl;
    if (bare) {
        for (size_t l = 0; l < 4; ++l) squirrel->levels().children[l]->children[1]->visible = false;
        squirrel->body().skin->vertexColors = false;
        squirrel->body().skin->color.setHex(0xb8a294);
    }
    if (level >= 0) {
        squirrel->levels().autoUpdate = false;
        for (size_t l = 0; l < 4; ++l) squirrel->levels().children[l]->visible = static_cast<int>(l) == level;
    }

    const auto everything = [&] {
        squirrel->act(Squirrel::Act::Eat, 6.f)
                .act(Squirrel::Act::Rise, 2.5f)
                .go({{0.45f, 0.f, 0.35f}})
                .act(Squirrel::Act::Forage, 2.5f)
                .go({{0.35f, 0.18f, -0.55f}, {-0.35f, 0.18f, -0.55f}})
                .act(Squirrel::Act::Sit, 3.f)
                .go({{-0.35f, 0.f, 0.25f}, {-0.56f, 0.30f, 0.25f}, {-0.57f, 1.0f, 0.25f}}, 0.17f)
                .act(Squirrel::Act::Cling, 2.5f)
                .go({{-0.56f, 0.25f, 0.25f}, {-0.35f, 0.f, 0.3f}, {0.f, 0.f, 0.f}});
    };
    const Vector3 ahead{0.35f, 0.f, 1.f};
    squirrel->place({0.f, 0.f, 0.f}, ahead);
    if (what == "stand") squirrel->act(Squirrel::Act::Stand, 1e6f);
    else if (what == "sit") squirrel->act(Squirrel::Act::Sit, 1e6f);
    else if (what == "eat") squirrel->act(Squirrel::Act::Eat, 1e6f);
    else if (what == "rise") squirrel->act(Squirrel::Act::Rise, 1e6f);
    else if (what == "forage") squirrel->act(Squirrel::Act::Forage, 1e6f);
    else if (what == "dig") squirrel->act(Squirrel::Act::Dig, 1e6f);
    else if (what == "cling") squirrel->place({-0.56f, 0.55f, 0.25f}, {0.f, 1.f, 0.f}), squirrel->act(Squirrel::Act::Cling, 1e6f);
    else if (what == "hop") squirrel->place({-0.4f, 0.f, 1.6f}, {0.45f, 0.f, -1.f}), squirrel->go({{0.5f, 0.f, 0.2f}, {0.5f, 0.f, 1.6f}, {-0.4f, 0.f, 1.6f}, {0.5f, 0.f, 0.2f}});
    else if (what == "climb") squirrel->place({-0.1f, 0.f, 0.25f}, {-1.f, 0.f, 0.f}), squirrel->go({{-0.36f, 0.f, 0.25f}, {-0.56f, 0.32f, 0.25f}, {-0.57f, 1.2f, 0.25f}}, 0.17f);
    else everything();

    PerspectiveCamera camera(26.f, canvas.aspect(), 0.02f, 40.f);
    OrbitControls controls{camera, canvas};
    const auto follow = [&](bool jump) {
        // Beside it, wherever it goes.
        const Vector3 middle = squirrel->joint(fauna::SquirrelRig::Back), head = squirrel->joint(fauna::SquirrelRig::Head);
        const bool climbs = what == "cling" || what == "climb";
        Vector3 offset{0.72f, 0.16f, 0.06f};
        if (view == "front") offset = {0.30f, 0.12f, 0.68f};
        else if (view == "back") offset = {-0.42f, 0.26f, -0.60f};
        else if (view == "head") offset = {0.27f, 0.04f, 0.15f};
        else if (view == "quarter") offset = {0.54f, 0.18f, 0.46f};
        if (climbs) offset = view == "head" ? Vector3(0.18f, 0.12f, 0.36f) : Vector3(0.36f, 0.08f, 0.66f);
        const Vector3 look = view == "head" ? head : middle + Vector3(0.f, 0.01f, 0.f);
        controls.target.lerp(look, jump ? 1.f : 0.08f);
        if (jump) camera.position.copy(look + offset);
        else camera.position += (look - controls.target) * 0.f;
        controls.update();
    };

#ifdef THREEPP_WITH_VULKAN
    auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get());
    if (vk && capturing) vk->setRenderScale(1.f);
#endif

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    if (capturing) {
        for (float t = 0.f; t < at - 0.5f; t += 1.f / 60.f) squirrel->update(1.f / 60.f);
        if (!film.empty()) std::filesystem::create_directories(film);
        const int warm = 30, count = film.empty() ? 1 : static_cast<int>(seconds * 30.f);
        Vector3 off;
        for (int f = 0; f < warm; ++f) {
            squirrel->update(1.f / 60.f);
            follow(true);
            renderer->render(scene, camera);
        }
        off = camera.position - controls.target;
        for (int f = 0; f < count; ++f) {
            if (!film.empty()) {
                squirrel->update(1.f / 30.f);
                controls.target.lerp(squirrel->joint(fauna::SquirrelRig::Back), 0.12f);
                camera.position.copy(controls.target + off);
                camera.lookAt(controls.target);
                renderer->render(scene, camera);
            }
            const std::filesystem::path to = film.empty() ? std::filesystem::path(shot) : std::filesystem::path(film) / (std::string(4 - std::min<size_t>(4, std::to_string(f).size()), '0') + std::to_string(f) + ".png");
            renderer->writeFramebuffer(to);
        }
        std::cout << "wrote " << (film.empty() ? shot : film) << std::endl;
        return 0;
    }

    follow(true);
    Clock clock;
    canvas.animate([&] {
        const float dt = std::min(clock.getDelta(), 0.05f);
        if (what == "all" && !squirrel->busy()) everything();
        squirrel->update(dt);
        // The camera goes along with it and turns as the mouse says.
        const Vector3 went = (squirrel->joint(fauna::SquirrelRig::Back) - controls.target) * std::min(1.f, 3.f * dt);
        controls.target += went;
        camera.position += went;
        controls.update();
        renderer->render(scene, camera);
    });
}
