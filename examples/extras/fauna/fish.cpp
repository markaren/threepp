// Generated fish: saithe, cod and mackerel.
//
//   fish [--vulkan | --gl] [--view all | side | head | front | above | seeds | levels] [--species 0..2] [--seed N]
//        [--condition f] [--spread f] [--mouth f] [--morph f] [--texture N] [--width N] [--bare]
//        [--camera x,y,z,X,Y,Z]
//
// `--view all` shows the three from the side, each at the same length in the picture, `side`, `head`, `front`
// and `above` one of them, `seeds` six of a kind and `levels` the levels of detail side by side. `--mouth` opens it, 0 to 1,
// and `--morph` does so with the morph target; without either the mouths open and shut. `--bare` leaves the colour off.
// `--camera` looks from one point to another.

#include "renderer_factory.hpp"

#include "threepp/extras/fauna/Fish.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/threepp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    FishParams params;
    params.textureSize = 2048;// it is looked at from close by
    std::string view = "all";
    bool bare = false;
    int width = 0;
    std::optional<float> morph;
    bool still = false;
    std::optional<std::array<float, 6>> look;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool more = i + 1 < argc;
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--bare") bare = true;
        else if (arg == "--width" && more) width = std::atoi(argv[++i]);
        else if (arg == "--view" && more) view = argv[++i];
        else if (arg == "--species" && more) params.species = static_cast<FishSpecies>(std::clamp(std::atoi(argv[++i]), 0, 2));
        else if (arg == "--seed" && more) params.seed = static_cast<std::uint64_t>(std::atoi(argv[++i]));
        else if (arg == "--condition" && more) params.condition = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--spread" && more) params.spread = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--mouth" && more) params.mouth = static_cast<float>(std::atof(argv[++i])), still = true;
        else if (arg == "--morph" && more) morph = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--camera" && more) {
            look.emplace();
            const char* next = argv[++i];
            for (auto& f : *look) {
                char* rest = nullptr;
                f = std::strtof(next, &rest);
                next = *rest == ',' ? rest + 1 : rest;
            }
        } else if (arg == "--texture" && more) params.textureSize = std::atoi(argv[++i]);
    }

    auto window = Canvas::Parameters().title("Fish").antialiasing(4);
    if (width > 0) window.size(width, width * 5 / 8);
    Canvas canvas(window);
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFC;

    Scene scene;
    scene.background = Color(0x9aa3a8);
    RGBELoader loader;
    if (auto hall = loader.load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) scene.environment = hall;

    // from behind the camera, over its left shoulder
    auto sun = DirectionalLight::create(Color(1.f, 0.96f, 0.90f), 2.2f);
    sun->position.set(3.f, 2.6f, 1.6f);
    sun->castShadow = true;
    auto* reach = sun->shadow->camera->as<OrthographicCamera>();
    reach->left = reach->bottom = -1.2f;
    reach->right = reach->top = 1.2f;
    reach->nearPlane = 0.5f;
    reach->farPlane = 8.f;
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0004f;
    sun->shadow->normalBias = 0.004f;
    scene.add(sun);

    params.mouthMorph = !still;
    std::vector<std::shared_ptr<Mesh>> meshes;
    const char* names[] = {"saithe", "cod", "mackerel"};
    // The fish lie along z, the snout to the left of a camera that looks down -x.
    const auto put = [&](FishParams p, float y, float z, float scale, int level = 0) {
        const Fish fish = makeFish(p);
        if (bare) {
            fish.material->map = fish.material->metalnessMap = nullptr;
            fish.material->color.setRGB(0.4f, 0.4f, 0.4f);
            fish.material->metalness = 0.f;
        }
        auto mesh = Mesh::create(fish.levels[static_cast<std::size_t>(level)], fish.material);
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->position.set(0.f, y, z);
        mesh->scale.setScalar(scale / fish.length);
        if (p.mouthMorph) mesh->morphTargetInfluences().assign(1, morph.value_or(0.f));
        meshes.push_back(mesh);
        scene.add(mesh);
        std::cout << names[static_cast<int>(p.species)] << " " << fish.length << " m, " << fish.mass << " kg, " << mesh->geometry()->getIndex()->count() / 3 << " triangles" << std::endl;
    };

    PerspectiveCamera camera(24.f, canvas.aspect(), 0.02f, 50.f);
    OrbitControls controls{camera, canvas};
    if (view == "all") {
        for (int i = 0; i < 3; ++i) {
            params.species = static_cast<FishSpecies>(i);
            put(params, 0.30f - 0.30f * static_cast<float>(i), 0.f, 1.f);
        }
        camera.position.set(2.45f, 0.f, 0.f);
    } else if (view == "seeds") {
        for (int i = 0; i < 6; ++i) {
            auto p = params;
            p.seed = params.seed + static_cast<std::uint64_t>(i);
            put(p, 0.30f - 0.30f * static_cast<float>(i / 2), i % 2 ? -0.52f : 0.52f, 0.96f);
        }
        camera.position.set(3.5f, 0.f, 0.f);
    } else if (view == "levels") {
        for (int i = 0; i < 4; ++i) put(params, i < 2 ? 0.2f : -0.2f, i % 2 ? -0.52f : 0.52f, 0.96f, i);
        camera.position.set(3.5f, 0.f, 0.f);
    } else {
        put(params, 0.f, 0.f, 1.f);
        if (view == "head") {
            camera.position.set(0.72f, 0.10f, 0.62f);
            controls.target.set(0.f, 0.f, 0.36f);
        } else if (view == "front") {
            camera.position.set(0.42f, 0.03f, 1.12f);
            controls.target.set(0.f, -0.01f, 0.42f);
        } else if (view == "above") {
            camera.position.set(1.1f, 1.7f, 0.9f);
        } else {
            camera.position.set(1.55f, 0.f, 0.f);
        }
    }
    if (look) {
        camera.position.set((*look)[0], (*look)[1], (*look)[2]);
        controls.target.set((*look)[3], (*look)[4], (*look)[5]);
    }
    controls.update();

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });
    Clock clock;
    canvas.animate([&] {
        if (!still && !morph) {
            // a breath every two seconds
            const float open = 0.18f - 0.18f * std::cos(math::PI * clock.getElapsedTime());
            for (const auto& mesh : meshes) mesh->morphTargetInfluences()[0] = open;
        }
        renderer->render(scene, camera);
    });
}
