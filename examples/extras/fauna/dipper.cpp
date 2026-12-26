// A generated white-throated dipper: close up, or bobbing, walking and swimming at the edge of a pool.
//
//   dipper [--vulkan | --gl] [--view side | front | quarter | back | head | breast | feet] [--head YAW PITCH] [--seed N] [--grey]
//          [--size W H] [--shot FILE.png [--pathtrace SAMPLES]]
//
//   dipper --act stand | peer | walk | wade | swim | all [--view side | front | quarter | top | head] [--at SECONDS]
//          [--film FOLDER --seconds S]      a picture for every 1/30 s from `--at` on
//
// --grey leaves its feathers and its colours off.

#include "renderer_factory.hpp"

#include "threepp/extras/fauna/Dipper.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/threepp.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <string>

using namespace threepp;

namespace {

    // A bank that goes down into a pool, whose water stands at y = 0.
    float bank(float x, float z) {
        const float t = std::clamp((z - 0.02f) / 0.62f, 0.f, 1.f), bumps = 0.006f * std::sin(17.f * x + 1.f) * std::sin(13.f * z + 0.4f) + 0.003f * std::sin(41.f * x + 9.f * z);
        return 0.055f - 0.36f * t * t * (3.f - 2.f * t) + bumps;
    }

    int move(Canvas& canvas, Renderer& renderer, const fauna::DipperParams& params, const std::string& act, const std::string& view, const std::string& shot, const std::string& film, float at, float seconds) {

        using fauna::Dipper;
        Scene scene;
        scene.background = Color(0x8f9896);
        RGBELoader loader;
        if (auto hall = loader.load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) scene.environment = hall;
        auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.88f), 2.8f);
        sun->position.set(1.6f, 2.2f, 0.9f);
        sun->castShadow = true;
        scene.add(sun);
        auto earth = PlaneGeometry::create(2.4f, 2.4f, 240, 240);
        earth->rotateX(-math::PI / 2.f);
        auto* p = earth->getAttribute<float>("position");
        for (size_t i = 0; i < static_cast<size_t>(p->count()); ++i) p->setY(i, bank(p->getX(i), p->getZ(i)));
        earth->computeVertexNormals();
        auto stone = Mesh::create(earth, MeshStandardMaterial::create({{"color", Color(0x77746c)}, {"roughness", 0.95f}}));
        stone->receiveShadow = true;
        scene.add(stone);
        // Where the water stands: a sheet too thin to hide what goes on under it.
        auto water = Mesh::create(PlaneGeometry::create(2.4f, 2.4f), MeshBasicMaterial::create({{"color", Color(0x6fa3ad)}, {"transparent", true}, {"opacity", 0.16f}, {"side", Side::Double}}));
        water->rotation.x = -math::PI / 2.f;
        scene.add(water);

        auto dipper = std::make_shared<Dipper>(params, [](const Vector3& q) { return 0.8f * (q.y - bank(q.x, q.z)); });
        dipper->water(0.f);
        scene.add(dipper);
        const auto on = [](float x, float z) { return Vector3(x, bank(x, z), z); };
        const std::vector<Vector3> round{{0.02f, -0.12f, 0.50f}, {0.22f, -0.19f, 0.72f}, {0.10f, -0.20f, 0.98f}, {-0.22f, -0.17f, 0.88f}, {-0.28f, -0.13f, 0.62f}, on(-0.22f, 0.40f)};
        const auto everything = [&] {
            dipper->act(Dipper::Act::Stand, 5.f)
                    .walk({on(0.05f, -0.02f), on(0.02f, 0.10f)})
                    .act(Dipper::Act::Peer, 2.6f)
                    .act(Dipper::Act::Stand, 0.8f)
                    .swim(round, true)
                    .walk({on(-0.20f, 0.24f), on(-0.10f, 0.04f), on(0.f, -0.16f)})
                    .act(Dipper::Act::Stand, 4.f);
        };
        dipper->place(on(0.f, -0.16f), {0.25f, 0.f, 1.f});
        if (act == "walk") dipper->place(on(-0.35f, -0.30f), {1.f, 0.f, 0.f}), dipper->walk({on(0.35f, -0.30f), on(0.40f, -0.10f), on(-0.3f, -0.05f), on(-0.35f, -0.30f)});
        else if (act == "wade") dipper->walk({on(0.f, 0.10f), on(0.f, 0.45f), on(0.25f, 0.62f), on(0.3f, 0.2f)});
        else if (act == "swim") dipper->place(on(0.f, 0.08f), {0.f, 0.f, 1.f}), dipper->act(Dipper::Act::Stand, 0.6f).swim(round, true);
        else if (act == "peer") dipper->place(on(0.f, 0.11f), {0.f, 0.f, 1.f}), dipper->act(Dipper::Act::Peer, 1e6f);
        else if (act == "all") everything();

        PerspectiveCamera camera(24.f, canvas.aspect(), 0.01f, 20.f);
        OrbitControls controls{camera, canvas};
        const auto middle = [&] { return view == "head" ? dipper->joint(fauna::DipperRig::UpperLidLeft) : dipper->joint(fauna::DipperRig::Trunk) + Vector3(0.f, 0.015f, 0.f); };
        Vector3 off{0.50f, 0.12f, 0.29f};
        if (view == "side") off = {0.84f, 0.07f, 0.f};
        else if (view == "front") off = {0.12f, 0.10f, 0.84f};
        else if (view == "top") off = {0.10f, 0.84f, 0.02f};
        else if (view == "back") off = {-0.45f, 0.26f, -0.62f};
        else if (view == "head") off = {0.21f, 0.03f, 0.13f};
        const auto look = [&](float share) {
            controls.target.lerp(middle(), share);
            camera.position.copy(controls.target + off);
            camera.lookAt(controls.target);
        };
        canvas.onWindowResize([&](WindowSize size) {
            camera.aspect = size.aspect();
            camera.updateProjectionMatrix();
            renderer.setSize(size);
        });

        if (!shot.empty() || !film.empty()) {
            for (float t = 0.f; t < at; t += 1.f / 60.f) dipper->update(1.f / 60.f);
            if (!film.empty()) std::filesystem::create_directories(film);
            for (int i = 0; i < 20; ++i) look(1.f), renderer.render(scene, camera);
            const int count = film.empty() ? 1 : static_cast<int>(seconds * 30.f);
            for (int f = 0; f < count; ++f) {
                if (!film.empty()) dipper->update(1.f / 30.f), look(0.20f), renderer.render(scene, camera);
                const std::string n = std::to_string(f);
                renderer.writeFramebuffer(film.empty() ? std::filesystem::path(shot) : std::filesystem::path(film) / (std::string(4 - std::min<size_t>(4, n.size()), '0') + n + ".png"));
            }
            return 0;
        }
        look(1.f);
        Clock clock;
        canvas.animate([&] {
            const float dt = std::min(clock.getDelta(), 0.05f);
            if (act == "all" && !dipper->busy()) everything();
            dipper->update(dt);
            const Vector3 went = (middle() - controls.target) * std::min(1.f, 4.f * dt);
            controls.target += went;
            camera.position += went;
            controls.update();
            renderer.render(scene, camera);
        });
        return 0;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    fauna::DipperParams params;
    std::string view = "quarter", shot, act, film;
    float when = 0.f, seconds = 4.f;
    int width = 1280, height = 960;
    [[maybe_unused]] int samples = 0;
    bool grey = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--view") view = next();
        else if (arg == "--head") params.headYaw = number(), params.headPitch = number();
        else if (arg == "--seed") params.seed = static_cast<std::uint64_t>(number());
        else if (arg == "--grey") grey = true;
        else if (arg == "--size") width = static_cast<int>(number()), height = static_cast<int>(number());
        else if (arg == "--shot") shot = next();
        else if (arg == "--act") act = next();
        else if (arg == "--film") film = next();
        else if (arg == "--at") when = number();
        else if (arg == "--seconds") seconds = number();
        else if (arg == "--pathtrace") samples = static_cast<int>(number());
    }

    Canvas canvas("Dipper", {{"size", WindowSize{width, height}}, {"antialiasing", 4}, {"vsync", false}, {"headless", !shot.empty() || !film.empty()}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::AgX;
    renderer->toneMappingExposure = 1.1f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;
    if (!act.empty()) {
#ifdef THREEPP_WITH_VULKAN
        if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get()); vk && (!shot.empty() || !film.empty())) vk->setRenderScale(1.f);
#endif
        return move(canvas, *renderer, params, act, view, shot, film, when, seconds);
    }

    Scene scene;
    scene.background = Color(0x8f9896);
    RGBELoader loader;
    if (auto hall = loader.load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) scene.environment = hall;
    auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.88f), 2.8f);
    sun->position.set(1.2f, 1.9f, 1.5f);
    sun->castShadow = true;
    {
        auto* reach = sun->shadow->camera->as<OrthographicCamera>();
        reach->left = reach->bottom = -0.25f;
        reach->right = reach->top = 0.25f;
        reach->nearPlane = 0.5f;
        reach->farPlane = 6.f;
        sun->shadow->mapSize.set(2048, 2048);
        sun->shadow->bias = -0.0004f;
    }
    scene.add(sun);
    auto floor = Mesh::create(PlaneGeometry::create(4.f, 4.f), MeshStandardMaterial::create({{"color", Color(0x77746c)}, {"roughness", 0.95f}}));
    floor->rotation.x = -math::PI / 2.f;
    floor->receiveShadow = true;
    scene.add(floor);

    const auto dipper = fauna::makeDipper(params);
    std::cout << "dipper: " << dipper.plumage->getIndex()->count() / 3 << " triangles of feathers, " << dipper.skin->getIndex()->count() / 3 << " under them" << std::endl;
    for (const auto& part : dipper.meshes()) {
        if (grey && part->geometry() == dipper.plumage) continue;
        scene.add(part);
    }
    if (grey) {
        dipper.feather->vertexColors = false;
        dipper.feather->color.setHex(0xb0aba4);
    }

    PerspectiveCamera camera(20.f, canvas.aspect(), 0.01f, 20.f);
    const std::map<std::string, std::pair<Vector3, Vector3>> views{// from, and what it looks at
            {"side", {{0.62f, 0.10f, 0.f}, {0.f, 0.062f, -0.008f}}},
            {"front", {{0.10f, 0.10f, 0.60f}, {0.f, 0.062f, 0.f}}},
            {"quarter", {{0.44f, 0.15f, 0.42f}, {0.f, 0.062f, -0.004f}}},
            {"back", {{-0.40f, 0.24f, -0.42f}, {0.f, 0.062f, -0.012f}}},
            {"head", {{0.21f, 0.115f, 0.15f}, {0.f, 0.098f, 0.042f}}},
            {"breast", {{-0.12f, 0.035f, 0.27f}, {0.f, 0.050f, 0.020f}}},
            {"feet", {{0.16f, 0.07f, 0.20f}, {0.f, 0.020f, 0.004f}}}};
    const auto at = views.contains(view) ? views.at(view) : views.at("quarter");
    camera.position.copy(at.first);
    OrbitControls controls{camera, canvas};
    controls.target.copy(at.second);
    controls.update();

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    if (!shot.empty()) {
#ifdef THREEPP_WITH_VULKAN
        if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get())) {
            vk->setRenderScale(1.f);
            for (int i = 0; i < 20; ++i) renderer->render(scene, camera);
            renderer->writeFramebuffer(shot);
            if (samples > 0) {
                std::filesystem::path traced = shot;
                VulkanRenderer::PathTraceParams p;
                p.samplesPerFrame = 8;
                p.maxBounces = 12;
                p.fireflyClamp = 12.f;
                vk->pathTraceToFile(scene, camera, traced.replace_extension(".pt.png"), static_cast<uint32_t>(samples), p);
            }
            return 0;
        }
#endif
        renderer->render(scene, camera);
        renderer->writeFramebuffer(shot);
        return 0;
    }
    canvas.animate([&] {
        controls.update();
        renderer->render(scene, camera);
    });
}
