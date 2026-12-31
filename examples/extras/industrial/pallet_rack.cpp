// A warehouse aisle between two runs of pallet racking, with a panel for the rack's parameters.
//
//   pallet_rack [--vulkan | --gl] [--seed N] [--view aisle | front | close | joint | foot | end | pallets | pallet]
//
// `--view pallets` shows one pallet of each kind of load on the floor instead of the racks, and
// `--view pallet` the empty one up close. The android is 1.78 m tall.

#include "renderer_factory.hpp"

#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    struct View {
        const char* name;
        Vector3 from, to;
    };

    const View views[] = {
            {"aisle", {-7.2f, 2.1f, 0.9f}, {1.f, 1.7f, -0.9f}},
            {"front", {0.f, 2.6f, 6.6f}, {0.f, 2.5f, -2.f}},
            {"close", {-1.05f, 2.15f, 0.55f}, {0.25f, 1.55f, -1.5f}},
            {"joint", {-1.0f, 1.95f, -1.0f}, {-1.42f, 1.55f, -1.55f}},
            {"foot", {-4.95f, 0.55f, -2.0f}, {-4.2f, 0.12f, -2.5f}},
            {"end", {-7.4f, 2.4f, 1.6f}, {-4.2f, 1.9f, -2.1f}},
            {"pallets", {-0.5f, 2.1f, 4.6f}, {-0.3f, 0.35f, 0.f}},
            {"pallet", {-1.65f, 0.62f, 2.45f}, {-2.05f, 0.06f, 1.25f}}};

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    PalletRack::Params params;
    params.bays = 3;
    int seed = 1;
    const View* view = &views[0];
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--vulkan") == 0) api = GraphicsAPI::Vulkan;
        else if (std::strcmp(argv[i], "--gl") == 0) api = GraphicsAPI::OpenGL;
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--view") == 0 && i + 1 < argc) {
            ++i;
            for (const auto& v : views) {
                if (std::strcmp(argv[i], v.name) == 0) view = &v;
            }
        }
    }
    const bool palletsOnly = std::strncmp(view->name, "pallet", 6) == 0;

    Canvas canvas("Pallet rack", {{"aa", 4}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;

    Scene scene;
    RGBELoader hdrLoader;
    if (auto hall = hdrLoader.load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) {
        scene.environment = hall;
    }
    scene.background = Color(0x8d9499);

    auto lamp = DirectionalLight::create(Color(1.f, 0.97f, 0.92f), 2.2f);
    lamp->position.set(-5.f, 12.f, 7.f);
    lamp->castShadow = true;
    {
        auto* cam = lamp->shadow->camera->as<OrthographicCamera>();
        cam->left = cam->bottom = -9.f;
        cam->right = cam->top = 9.f;
        cam->nearPlane = 1.f;
        cam->farPlane = 40.f;
        lamp->shadow->mapSize.set(4096, 4096);
        lamp->shadow->bias = -0.0004f;
        lamp->shadow->normalBias = 0.01f;
    }
    scene.add(lamp);

    auto floorMaterial = MeshStandardMaterial::create();
    floorMaterial->color = Color(0x8a8c8b);
    floorMaterial->roughness = 0.55f;
    auto floor = Mesh::create(PlaneGeometry::create(60.f, 60.f), floorMaterial);
    floor->rotation.x = -math::PI / 2.f;
    floor->receiveShadow = true;
    scene.add(floor);

    auto person = HumanoidModel::create();
    person->position.set(palletsOnly ? 3.1f : 2.1f, 0.f, palletsOnly ? -0.4f : -0.35f);
    person->rotation.y = -math::PI / 2.f;
    scene.add(person);

    // Two runs facing each other over a 3 m aisle.
    auto racks = Group::create();
    scene.add(racks);
    const auto build = [&] {
        racks->clear();
        if (palletsOnly) {
            constexpr LoadKind kinds[] = {LoadKind::None, LoadKind::Cartons, LoadKind::Crates, LoadKind::EmptyPallets,
                                          LoadKind::Sacks, LoadKind::Cartons};
            for (int i = 0; i < 6; ++i) {
                auto pallet = createPallet(kinds[i], 1.1f, static_cast<std::uint64_t>(seed + i));
                pallet->position.set(-2.1f + 1.7f * static_cast<float>(i % 3), 0.f, i < 3 ? 1.2f : -1.f);
                pallet->rotation.y = 0.25f;
                racks->add(pallet);
            }
            return;
        }
        params.seed = static_cast<std::uint64_t>(seed);
        auto far = PalletRack::create(params);
        far->position.z = -1.5f - params.depth * 0.5f;
        racks->add(far);
        ++params.seed;
        auto near = PalletRack::create(params);
        near->position.z = 1.5f + params.depth * 0.5f;
        near->rotation.y = math::PI;
        near->visible = std::strcmp(view->name, "front") != 0;
        racks->add(near);
    };
    build();

    PerspectiveCamera camera(50.f, canvas.aspect(), 0.1f, 100.f);
    camera.position.copy(view->from);
    OrbitControls controls{camera, canvas};
    controls.target.copy(view->to);
    controls.update();

    bool editing = false, changed = false;
    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Pallet rack");
        panel.onEdit([&] { editing = true; }, [&] { editing = false; });
        panel.onChange([&] { changed = true; });
        panel.slider("Seed", seed, 0, 100);
        panel.slider("Bays", params.bays, 1, 8);
        panel.slider("Levels", params.levels, 1, 6);
        panel.slider("Bay width (m)", params.bayWidth, 0.9f, 3.6f, 0.1f);
        panel.slider("Level height (m)", params.levelHeight, 0.8f, 2.4f, 0.1f);
        panel.slider("Fill", params.fill, 0.f, 1.f);
        panel.checkbox("Pallets on the floor", params.floorPallets);
        panel.checkbox("Column guards", params.guards);
        panel.body().add<ui::RendererSettings>(*renderer, scene);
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
