// A generated white-tailed eagle that perches on a rock, takes off, flies and comes back.
//
//   eagle [--vulkan | --gl] [--act perch | takeoff | land | flap | glide | fly | all] [--texture n] [--seed N] [--size W H] [--clay]
//         [--shot FILE.png --at seconds]  pictures without a window, one for each view, its name before the dot
//         [--view side,front,back,quarter,head,profile,face,bill,breast,feet,above,below]
//         [--film FOLDER --seconds s]     a picture for every 1/30 s from `--at` on
//
// Several acts, `--act perch,glide`, are taken one after the other, each named after its act or in a folder of its own.
// `--clay` shows the shape alone.

#include "renderer_factory.hpp"

#include "threepp/extras/fauna/Eagle.hpp"
#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/threepp.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace threepp;
using fauna::Eagle;
using Act = fauna::Eagle::Act;

namespace {

    // How it is looked at: from what side of the bird, how high, how far off, and what is in the middle.
    struct View {
        Vector3 at;
        float around, up, away;
    };
    const std::map<std::string, View> kViews{
            {"quarter", {{0.f, 0.21f, -0.02f}, 38.f, 6.f, 1.95f}},
            {"side", {{0.f, 0.20f, -0.06f}, 78.f, 4.f, 2.05f}},
            {"front", {{0.f, 0.21f, 0.f}, 0.f, 4.f, 1.95f}},
            {"back", {{0.f, 0.20f, -0.06f}, 155.f, 14.f, 2.05f}},
            {"breast", {{0.f, 0.27f, 0.04f}, 30.f, 4.f, 0.95f}},
            {"feet", {{0.f, 0.03f, 0.02f}, 32.f, 14.f, 0.62f}},
            {"head", {{0.f, 0.445f, 0.165f}, 62.f, 4.f, 0.52f}},
            {"profile", {{0.f, 0.440f, 0.175f}, 92.f, 2.f, 0.46f}},
            {"face", {{0.f, 0.445f, 0.165f}, 12.f, 3.f, 0.52f}},
            {"bill", {{0.015f, 0.440f, 0.200f}, 70.f, 6.f, 0.26f}},
            {"above", {{}, 180.f, 60.f, 5.6f}},
            {"below", {{}, 25.f, -42.f, 5.4f}},
            {"wings", {{}, 40.f, 14.f, 5.4f}}};

    // The top of a tall stone, round enough for its talons to reach over and its tail to hang free.
    std::shared_ptr<Mesh> rock() {
        constexpr int rings = 160, around = 128;
        std::vector<float> places, colours;
        std::vector<unsigned int> index;
        for (int i = 0; i <= rings; ++i) {
            const float t = static_cast<float>(i) / rings, down = 5.f * t * t * t * t, r = 0.115f * std::pow(down / 0.04f, 0.4f), rough = std::min(1.f, down / 0.5f);
            for (int j = 0; j < around; ++j) {
                const float a = math::TWO_PI * static_cast<float>(j) / around;
                const Vector3 p(std::cos(a) * r, -down, std::sin(a) * r);
                const float n = sdf::fbm(p * 3.f, 4, 3), grain = sdf::fbm(p * 22.f, 4, 8);
                const Vector3 q(p.x * (1.f + 0.7f * rough * n), p.y - 0.006f * std::min(1.f, down / 0.02f) * (1.f + grain), p.z * (1.f + 0.7f * rough * n) + 0.022f);
                places.insert(places.end(), {q.x, q.y, q.z});
                const Color c = Color(0x6a665f).lerp(Color(0xa09a86), std::clamp(0.5f + 1.6f * grain + 0.6f * n, 0.f, 1.f));
                colours.insert(colours.end(), {c.r, c.g, c.b});
                if (i == rings) continue;
                const auto k = static_cast<unsigned int>(i * around + j), l = static_cast<unsigned int>(i * around + (j + 1) % around);
                index.insert(index.end(), {k, l, k + around, l, l + around, k + around});
            }
        }
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(places, 3));
        g->setAttribute("color", FloatBufferAttribute::create(colours, 3));
        g->setIndex(index);
        g->computeVertexNormals();
        auto m = Mesh::create(g, MeshStandardMaterial::create({{"vertexColors", true}, {"roughness", 0.95f}}));
        m->castShadow = m->receiveShadow = true;
        return m;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    fauna::EagleParams params;
    std::string what = "all", views = "quarter", shot, film;
    int width = 1280, height = 800;
    float at = 0.f, seconds = 4.f;
    bool clay = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--act") what = next();
        else if (arg == "--view") views = next();
        else if (arg == "--texture") params.texture = static_cast<int>(number());
        else if (arg == "--seed") params.seed = static_cast<std::uint64_t>(number());
        else if (arg == "--at") at = number();
        else if (arg == "--seconds") seconds = number();
        else if (arg == "--size") width = static_cast<int>(number()), height = static_cast<int>(number());
        else if (arg == "--shot") shot = next();
        else if (arg == "--film") film = next();
        else if (arg == "--clay") clay = true;
    }
    const bool capturing = !shot.empty() || !film.empty();

    Canvas canvas("Eagle", {{"size", WindowSize{width, height}}, {"antialiasing", 4}, {"vsync", false}, {"headless", capturing}});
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
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0004f;
    sun->shadow->normalBias = 0.002f;
    auto lit = Object3D::create();
    sun->setTarget(*lit);
    scene.add(sun);
    scene.add(lit);
    const auto perch = rock();
    scene.add(perch);

    const auto made = std::chrono::steady_clock::now();
    const auto eagle = std::make_shared<Eagle>(params);
    std::cout << "made in " << std::chrono::duration<float>(std::chrono::steady_clock::now() - made).count() << " s" << std::endl;
    scene.add(eagle);
    size_t triangles = 0;
    for (const auto& part : eagle->body().parts) triangles += part.geometry->getIndex()->count() / 3;
    std::cout << eagle->body().parts.size() << " parts, " << triangles << " triangles" << std::endl;
    if (clay) {
        const auto plain = MeshPhysicalMaterial::create();
        plain->color.setHex(0xb8a294);
        plain->roughness = 0.7f;
        plain->morphTargets = plain->morphNormals = true;
        const auto feathers = std::max_element(eagle->body().parts.begin(), eagle->body().parts.end(), [](const auto& a, const auto& b) { return a.geometry->getIndex()->count() < b.geometry->getIndex()->count(); })->material;
        eagle->traverseType<SkinnedMesh>([&](SkinnedMesh& mesh) {
            if (mesh.material() != feathers) mesh.setMaterial(plain);
        });
    }

    const std::map<std::string, Act> named{{"perch", Act::Perch}, {"takeoff", Act::TakeOff}, {"land", Act::Land}, {"flap", Act::Flap}, {"glide", Act::Glide}, {"fly", Act::Fly}};
    const auto actOf = [&](const std::string& name) {
        const auto it = named.find(name);
        return it == named.end() ? Act::Perch : it->second;
    };
    const auto listed = [](const std::string& all) {
        std::vector<std::string> names;
        std::stringstream in(all);
        for (std::string v; std::getline(in, v, ',');) names.push_back(v);
        return names;
    };
    const auto acts = listed(what), names = listed(views);

    PerspectiveCamera camera(20.f, canvas.aspect(), 0.02f, 200.f);
    // The trunk is in the middle of it, or what the view says of the perched bird.
    const auto middle = [&](const std::string& view, Act act) {
        const Vector3 trunk = eagle->joint(fauna::EagleRig::Root);
        if (act == Act::Perch) return kViews.count(view) ? kViews.at(view).at : Vector3(0.f, 0.21f, 0.f);
        if (view == "head" || view == "profile" || view == "face" || view == "bill") return eagle->joint(fauna::EagleRig::Head) + Vector3(0.f, 0.f, 0.09f);
        if (view == "feet") return (eagle->joint(fauna::EagleRig::FootLeft) + eagle->joint(fauna::EagleRig::FootRight)) * 0.5f;
        return trunk;
    };
    const auto look = [&](const std::string& name, const Vector3& there, Act act) {
        const View view = kViews.count(name) ? kViews.at(name) : kViews.at("quarter");
        const float a = view.around * math::DEG2RAD, e = view.up * math::DEG2RAD, away = view.away * (act != Act::Perch && view.away > 1.9f && view.away < 2.1f ? 2.6f : 1.f);
        camera.position.copy(there + Vector3(std::sin(a) * std::cos(e), std::sin(e), std::cos(a) * std::cos(e)) * away);
        camera.lookAt(there);
        // The sun over the left shoulder.
        const float s = a + 38.f * math::DEG2RAD, reach = std::max(0.25f, away * 0.6f);
        sun->position.copy(there + Vector3(std::sin(s) * 0.75f, 0.66f, std::cos(s) * 0.75f) * 6.f);
        lit->position.copy(there);
        auto* shade = sun->shadow->camera->as<OrthographicCamera>();
        shade->left = shade->bottom = -reach, shade->right = shade->top = reach;
        shade->nearPlane = 1.f, shade->farPlane = 12.f;
        shade->updateProjectionMatrix();
    };

#ifdef THREEPP_WITH_VULKAN
    auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get());
    if (vk && capturing) vk->setRenderScale(1.f);
#endif

    if (capturing) {
        for (const auto& name : acts) {
            const Act act = actOf(name);
            perch->visible = act == Act::Perch || act == Act::TakeOff || act == Act::Land;
            eagle->pose(act, at);
            if (!shot.empty()) {
                for (const auto& view : names) {
                    look(view, middle(view, act), act);
                    for (int f = 0; f < 30; ++f) renderer->render(scene, camera);
                    const std::filesystem::path to(shot);
                    renderer->writeFramebuffer(to.parent_path() / (to.stem().string() + (acts.size() > 1 ? "_" + name : "") + (names.size() > 1 ? "_" + view : "") + to.extension().string()));
                }
                continue;
            }
            const std::filesystem::path folder = acts.size() > 1 ? std::filesystem::path(film) / name : std::filesystem::path(film);
            std::filesystem::create_directories(folder);
            for (int f = 0; f < static_cast<int>(seconds * 30.f); ++f) {
                eagle->pose(act, at + static_cast<float>(f) / 30.f);
                look(names[0], middle(names[0], act), act);
                for (int k = 0; k < (f == 0 ? 20 : 1); ++k) renderer->render(scene, camera);
                const std::string number = std::to_string(f);
                renderer->writeFramebuffer(folder / (std::string(4 - std::min<size_t>(4, number.size()), '0') + number + ".png"));
            }
        }
        return 0;
    }

    canvas.onWindowResize([&](WindowSize s) {
        camera.aspect = s.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(s);
    });

    OrbitControls controls{camera, canvas};
    if (what != "all") eagle->act(actOf(acts[0]));
    look(names[0], middle(names[0], eagle->doing()), eagle->doing());
    controls.target.copy(middle(names[0], eagle->doing()));
    controls.update();
    Clock clock;
    float since = 0.f;
    canvas.animate([&] {
        const float dt = std::min(clock.getDelta(), 0.05f);
        const Act before = eagle->doing();
        eagle->update(dt);
        since = eagle->doing() == before ? since + dt : 0.f;
        if (what == "all") {// sit, fly off, and come back
            const Act next = eagle->doing() == Act::Perch && since > 8.f ? Act::TakeOff : (eagle->doing() == Act::Fly && since > 7.f ? Act::Land : eagle->doing());
            if (next != eagle->doing()) eagle->act(next), since = 0.f;
        }
        // The camera goes along with it and turns as the mouse says.
        const Vector3 went = (eagle->joint(fauna::EagleRig::Root) - controls.target) * std::min(1.f, 5.f * dt);
        controls.target += went;
        camera.position += went;
        controls.update();
        sun->position.copy(controls.target + Vector3(3.6f, 4.f, 2.6f));
        lit->position.copy(controls.target);
        auto* shade = sun->shadow->camera->as<OrthographicCamera>();
        shade->left = shade->bottom = -1.6f, shade->right = shade->top = 1.6f;
        shade->nearPlane = 1.f, shade->farPlane = 12.f;
        shade->updateProjectionMatrix();
        renderer->render(scene, camera);
    });
}
