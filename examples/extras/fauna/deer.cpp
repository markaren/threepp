// Generated red deer that graze, look up, walk, trot and flee over rolling ground.
//
//   deer [--vulkan | --gl] [--kind stag | hind | calf | herd] [--act stand | graze | watch | roar | walk | trot | canter | gallop | turn | all]
//        [--view side,front,back,quarter,head,profile,face,feet,far,herd] [--level 0..3] [--winter f] [--points n] [--texture n] [--seed N]
//        [--at seconds] [--size W H] [--clay] [--bare]
//        [--shot FILE.png]           pictures, taken `--at` seconds in, without a window: one for each view, its name before the dot
//        [--film FOLDER --seconds s] a picture for every 1/30 s from `--at` on
//
// Several acts, `--act walk,trot`, are taken one after the other, each named after its act or in a folder of its own.
// `--kind herd`, the default, is a stag, three hinds that share one body, and a calf. `--clay` shows the shape alone and
// `--bare` leaves out the hairs that stand on the skin near by, so that what is baked into it is seen.

#include "renderer_factory.hpp"

#include "threepp/extras/fauna/Deer.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/threepp.hpp"
#include "threepp/utils/ThreadPool.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace threepp;
using fauna::Deer;

namespace {

    float ground(float x, float z) { return 0.35f * std::sin(0.11f * x + 0.4f) * std::cos(0.09f * z) + 0.10f * std::sin(0.31f * z + 0.23f * x) - 0.13f; }

    std::shared_ptr<Mesh> meadow() {
        auto g = PlaneGeometry::create(160.f, 160.f, 320, 320);
        g->rotateX(-math::PI / 2.f);
        auto& p = g->getAttribute<float>("position")->array();
        for (size_t i = 0; i < p.size(); i += 3) p[i + 1] = ground(p[i], p[i + 2]);
        g->computeVertexNormals();
        auto m = Mesh::create(g, MeshStandardMaterial::create({{"color", Color(0x6d6b4c)}, {"roughness", 0.95f}}));
        m->receiveShadow = true;
        return m;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    fauna::DeerParams params;
    std::string kind = "herd", what = "all", views = "quarter", shot, film;
    int width = 1280, height = 800, level = -1;
    float at = 2.f, seconds = 4.f;
    bool bare = false, clay = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--kind") kind = next();
        else if (arg == "--act") what = next();
        else if (arg == "--view") views = next();
        else if (arg == "--level") level = static_cast<int>(number());
        else if (arg == "--winter") params.winter = number();
        else if (arg == "--points") params.points = static_cast<int>(number());
        else if (arg == "--texture") params.texture = static_cast<int>(number());
        else if (arg == "--seed") params.seed = static_cast<std::uint64_t>(number());
        else if (arg == "--at") at = number();
        else if (arg == "--seconds") seconds = number();
        else if (arg == "--size") width = static_cast<int>(number()), height = static_cast<int>(number());
        else if (arg == "--shot") shot = next();
        else if (arg == "--film") film = next();
        else if (arg == "--bare") bare = true;
        else if (arg == "--clay") clay = true;
    }
    const bool capturing = !shot.empty() || !film.empty();

    Canvas canvas("Deer", {{"size", WindowSize{width, height}}, {"antialiasing", 4}, {"vsync", false}, {"headless", capturing}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 0.9f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFC;

    Scene scene;
    RGBELoader loader;
    if (auto sky = loader.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr")) scene.environment = sky, scene.background = sky;
    else scene.background = Color(0x9aa3a0);
    auto sun = DirectionalLight::create(Color(1.f, 0.93f, 0.84f), 2.6f);
    sun->castShadow = true;
    {
        auto* reach = sun->shadow->camera->as<OrthographicCamera>();
        reach->left = reach->bottom = -9.f;
        reach->right = reach->top = 9.f;
        reach->nearPlane = 1.f;
        reach->farPlane = 50.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0004f;
        sun->shadow->normalBias = 0.012f;
    }
    auto lit = Object3D::create();
    sun->setTarget(*lit);
    scene.add(sun);
    scene.add(lit);
    scene.add(meadow());

    const auto solid = [](const Vector3& p) { return p.y - ground(p.x, p.z); };
    const auto made = std::chrono::steady_clock::now();
    const auto bodyOf = [&](fauna::DeerKind k) {
        auto p = params;
        p.kind = k;
        return std::make_shared<const fauna::DeerBody>(fauna::makeDeer(p));
    };
    std::vector<std::shared_ptr<Deer>> herd;
    if (kind == "herd") {
        std::array<std::shared_ptr<const fauna::DeerBody>, 3> bodies;
        ThreadPool::shared().parallelFor(0, 3, [&](int i) { bodies[static_cast<size_t>(i)] = bodyOf(std::array{fauna::DeerKind::Stag, fauna::DeerKind::Hind, fauna::DeerKind::Calf}[static_cast<size_t>(i)]); }, 1);
        herd.push_back(std::make_shared<Deer>(bodies[0], solid, 1));
        for (std::uint64_t i = 0; i < 3; ++i) herd.push_back(std::make_shared<Deer>(bodies[1], solid, 2 + i));
        herd.push_back(std::make_shared<Deer>(bodies[2], solid, 9));
    } else {
        herd.push_back(std::make_shared<Deer>(bodyOf(kind == "hind" ? fauna::DeerKind::Hind : (kind == "calf" ? fauna::DeerKind::Calf : fauna::DeerKind::Stag)), solid, params.seed));
    }
    std::cout << "made in " << std::chrono::duration<float>(std::chrono::steady_clock::now() - made).count() << " s" << std::endl;
    for (const auto& l : herd[0]->body().levels) {
        std::cout << "  skin " << l.skin->getIndex()->count() / 3 << " triangles, fur " << (l.fur ? l.fur->getIndex()->count() / 3 : 0) << std::endl;
    }

    const auto plain = MeshPhysicalMaterial::create();
    plain->color.setHex(0xb8a294);
    plain->roughness = 0.7f;
    for (const auto& deer : herd) {
        scene.add(deer);
        for (size_t l = 0; l < 4; ++l) {
            auto* group = deer->levels().children[l];
            if (level >= 0) group->visible = static_cast<int>(l) == level;
            for (auto* part : group->children) {
                auto* mesh = part->as<SkinnedMesh>();
                const bool fur = mesh->material().get() == deer->body().fur.get(), skin = mesh->material().get() == deer->body().skin.get();
                if (fur && (bare || clay)) mesh->visible = false;
                if (skin && clay) mesh->setMaterial(plain);
            }
        }
        if (level >= 0) deer->levels().autoUpdate = false;
    }

    // What each does, and again when it is done.
    const std::vector<std::pair<Vector3, Vector3>> places{{{0.f, 0.f, 0.f}, {0.2f, 0.f, 1.f}}, {{-2.6f, 0.f, 1.2f}, {1.f, 0.f, 0.5f}}, {{-3.4f, 0.f, -2.4f}, {0.3f, 0.f, 1.f}}, {{2.6f, 0.f, -2.8f}, {-1.f, 0.f, 0.3f}}, {{-1.5f, 0.f, 0.1f}, {1.f, 0.f, 0.9f}}};
    const auto busy = [&](size_t i) {
        auto& d = *herd[i];
        const Vector3 home = places[i % places.size()].first;
        if (what == "graze") d.act(Deer::Act::Graze, 1e6f);
        else if (what == "watch") d.act(Deer::Act::Watch, 1e6f);
        else if (what == "stand") d.act(Deer::Act::Stand, 1e6f);
        else if (what == "roar") d.act(Deer::Act::Roar, 1e6f);
        else if (what == "walk") d.go({home + Vector3(0.f, 0.f, 60.f)}, 1.2f);
        else if (what == "trot") d.go({home + Vector3(0.f, 0.f, 70.f)}, 3.4f);
        else if (what == "canter") d.go({home + Vector3(0.f, 0.f, 75.f)}, 6.2f);
        else if (what == "gallop") d.go({home + Vector3(0.f, 0.f, 75.f)}, 11.f);
        else if (what == "turn") d.go({home + Vector3(3.f, 0.f, 3.f), home + Vector3(0.f, 0.f, 6.f), home + Vector3(-3.f, 0.f, 3.f), home}, 1.2f);
        else if (i == 0) {
            d.act(Deer::Act::Watch, 3.f).act(Deer::Act::Roar, 6.8f).act(Deer::Act::Stand, 3.f).go({home + Vector3(1.5f, 0.f, 4.f), home + Vector3(4.f, 0.f, 6.f)}, 1.2f).act(Deer::Act::Graze, 9.f).act(Deer::Act::Watch, 2.f);
            d.go({home + Vector3(8.f, 0.f, 0.f), home + Vector3(0.f, 0.f, -12.f)}, 3.4f).go({home + Vector3(-10.f, 0.f, -2.f), home}, 1.3f);
        } else {
            const auto wait = 5.f + 2.3f * static_cast<float>(i);
            d.act(Deer::Act::Graze, wait).act(Deer::Act::Watch, 3.f).go({home + Vector3(1.6f, 0.f, 2.5f)}, 1.0f).act(Deer::Act::Graze, wait).go({home}, 1.0f);
        }
    };
    const auto begin = [&](const std::string& act) {
        what = act;
        for (size_t i = 0; i < herd.size(); ++i) {
            const auto [there, heading] = places[i % places.size()];
            const bool goes = what == "walk" || what == "trot" || what == "canter" || what == "gallop";
            herd[i]->place(there, goes ? Vector3(0.f, 0.f, 1.f) : heading);
            busy(i);
        }
    };
    const auto listed = [](const std::string& all) {
        std::vector<std::string> names;
        std::stringstream in(all);
        for (std::string v; std::getline(in, v, ',');) names.push_back(v);
        return names;
    };
    const auto acts = listed(what), names = listed(views);
    begin(acts[0]);

    Deer& first = *herd[0];
    const float size = first.body().height / 1.22f;
    PerspectiveCamera camera(26.f, canvas.aspect(), 0.05f, 300.f);
    OrbitControls controls{camera, canvas};
    const auto offset = [&](const std::string& view) {
        // Beside it, the way it faces.
        const bool head = view == "head" || view == "profile" || view == "face";
        const Vector3 chest = first.joint(fauna::DeerRig::Chest), hips = first.joint(fauna::DeerRig::Pelvis), eyes = first.joint(fauna::DeerRig::LidLeft) - first.joint(fauna::DeerRig::LidRight);
        const float yaw = head ? std::atan2(-eyes.z, eyes.x) : std::atan2(chest.x - hips.x, chest.z - hips.z);
        Vector3 o{6.4f, 0.4f, 0.f};
        if (view == "front") o = {1.0f, 0.4f, 6.2f};
        else if (view == "back") o = {-1.4f, 0.8f, -5.6f};
        else if (view == "quarter") o = {4.4f, 0.6f, 4.6f};
        else if (view == "head") o = {1.15f, 0.05f, 1.15f};
        else if (view == "profile") o = {1.6f, 0.f, 0.f};
        else if (view == "face") o = {0.f, -0.1f, 1.7f};
        else if (view == "feet") o = {1.5f, 0.35f, 1.3f};
        else if (view == "rump") o = {1.5f, 0.45f, -1.5f};
        else if (view == "tail") o = {2.1f, 0.f, 0.f};
        else if (view == "flank") o = {2.4f, -0.1f, 0.5f};
        else if (view == "behind") o = {2.3f, 0.5f, -2.7f};
        else if (view == "far") o = {17.f, 3.f, 17.f};
        else if (view == "herd") o = {7.5f, 1.4f, 9.f};
        return (o * size).applyAxisAngle({0.f, 1.f, 0.f}, yaw);
    };
    const auto middle = [&](const std::string& view) {
        const Vector3 body = (first.joint(fauna::DeerRig::Chest) + first.joint(fauna::DeerRig::Pelvis)) * 0.5f;
        if (view == "head" || view == "profile" || view == "face") return (first.joint(fauna::DeerRig::LidLeft) + first.joint(fauna::DeerRig::LidRight)) * 0.5f;
        if (view == "rump" || view == "tail") return first.joint(fauna::DeerRig::Tail);
        if (view == "flank") return (first.joint(fauna::DeerRig::Pelvis) + first.joint(fauna::DeerRig::GaskinLeft)) * 0.5f;
        if (view == "feet") return (first.sole(0) + first.sole(1)) * 0.5f + Vector3(0.f, 0.14f * size, 0.f);
        return body + Vector3(0.f, 0.08f * size, 0.f);
    };
    const auto light = [&](const Vector3& around) {
        sun->position.copy(around + Vector3(14.f, 15.f, 10.f));
        lit->position.copy(around);
    };

#ifdef THREEPP_WITH_VULKAN
    auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get());
    if (vk && capturing) vk->setRenderScale(1.f);
#endif

    canvas.onWindowResize([&](WindowSize s) {
        camera.aspect = s.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(s);
    });

    const auto update = [&](float dt) {
        for (size_t i = 0; i < herd.size(); ++i) {
            if (!herd[i]->busy()) busy(i);
            herd[i]->update(dt);
        }
    };

    if (capturing) {
        for (const auto& act : acts) {
            begin(act);
            for (float t = 0.f; t < at; t += 1.f / 60.f) update(1.f / 60.f);
            if (!shot.empty()) {
                for (const auto& view : names) {
                    const Vector3 look = middle(view);
                    light(look);
                    camera.position.copy(look + offset(view));
                    camera.lookAt(look);
                    for (int f = 0; f < 30; ++f) renderer->render(scene, camera);
                    const std::filesystem::path to(shot);
                    const std::string name = to.stem().string() + (acts.size() > 1 ? "_" + act : "") + (names.size() > 1 ? "_" + view : "");
                    renderer->writeFramebuffer(to.parent_path() / (name + to.extension().string()));
                }
                continue;
            }
            const std::filesystem::path folder = acts.size() > 1 ? std::filesystem::path(film) / act : std::filesystem::path(film);
            std::filesystem::create_directories(folder);
            Vector3 look = middle(names[0]);
            const Vector3 off = offset(names[0]);
            for (int f = 0; f < static_cast<int>(seconds * 30.f); ++f) {
                update(1.f / 30.f);
                look = first.speed() > 0.3f ? middle(names[0]) : look + (middle(names[0]) - look) * 0.2f;
                light(look);
                camera.position.copy(look + off);
                camera.lookAt(look);
                for (int k = 0; k < (f == 0 ? 20 : 1); ++k) renderer->render(scene, camera);
                const std::string number = std::to_string(f);
                renderer->writeFramebuffer(folder / (std::string(4 - std::min<size_t>(4, number.size()), '0') + number + ".png"));
            }
        }
        return 0;
    }

    controls.target.copy(middle(names[0]));
    camera.position.copy(controls.target + offset(names[0]));
    controls.update();
    Clock clock;
    canvas.animate([&] {
        const float dt = std::min(clock.getDelta(), 0.05f);
        update(dt);
        // The camera goes along with the first and turns as the mouse says.
        const Vector3 went = (middle(names[0]) - controls.target) * std::min(1.f, 4.f * dt);
        controls.target += went;
        camera.position += went;
        controls.update();
        light(controls.target);
        renderer->render(scene, camera);
    });
}
