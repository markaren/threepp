// A factory hall with a run of racking, a conveyor, a robot in a fenced cell and a platform in it, and a
// panel for the hall's parameters.
//
//   factory_hall [--vulkan | --gl] [--seed N] [--empty] [--night] [--view hall | aisle | roof | gate |
//                dock | door | foot | robot | wall | floor | lamp | outside | corner |
//                cell | cell-back | mesh | switch | sliding | barrier | beam | rack-end | platform |
//                rail | rail-foot | swing-gate]
//                [--bays N] [--span M] [--height M] [--pitch P] [--open 0..1] [--ambient A]
//
// --empty leaves out everything but the hall, --night the sky. --ambient is how much light comes from
// everywhere where light is not traced.

#include "renderer_factory.hpp"

#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/conveyor/ConveyorGeometry.hpp"
#include "threepp/extras/industrial/FactoryHall.hpp"
#include "threepp/extras/industrial/GuardRail.hpp"
#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/extras/industrial/SafetyFence.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/loaders/URDFLoader.hpp"
#include "threepp/objects/Robot.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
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
            {"hall", {-17.2f, 3.4f, 8.2f}, {2.f, 1.9f, -2.2f}},
            {"aisle", {-17.f, 1.7f, 0.4f}, {4.f, 2.5f, -0.2f}},
            {"roof", {-7.5f, 1.8f, 2.6f}, {0.5f, 6.9f, -1.6f}},
            {"gate", {10.6f, 1.9f, 1.6f}, {18.f, 2.4f, -0.5f}},
            {"dock", {-6.1f, 1.8f, -4.f}, {-9.2f, 2.f, -10.f}},
            {"door", {-8.6f, 1.65f, 5.6f}, {-10.7f, 1.35f, 10.f}},
            {"foot", {-11.2f, 0.75f, 8.4f}, {-12.f, 0.25f, 9.7f}},
            {"robot", {-0.6f, 1.9f, -2.3f}, {-3.6f, 0.9f, -5.4f}},
            {"wall", {-14.4f, 2.6f, 5.4f}, {-15.6f, 3.6f, 10.f}},
            {"floor", {-10.5f, 1.65f, 5.2f}, {-6.5f, 0.f, 0.6f}},
            {"lamp", {-1.6f, 4.9f, 1.3f}, {-0.6f, 6.1f, -0.2f}},
            {"outside", {-31.f, 3.4f, 21.f}, {-6.f, 3.2f, 2.f}},
            {"corner", {-22.f, 1.9f, 14.f}, {-18.4f, 2.2f, 10.2f}},
            {"cell", {-9.6f, 2.1f, -0.9f}, {-3.6f, 0.9f, -5.2f}},
            {"cell-back", {2.9f, 2.f, -9.3f}, {-2.6f, 0.9f, -6.f}},
            {"mesh", {-7.3f, 1.55f, -5.0f}, {-6.2f, 1.35f, -5.45f}},
            {"switch", {-6.95f, 1.5f, -6.25f}, {-6.2f, 1.25f, -6.72f}},
            {"sliding", {-0.6f, 1.6f, -9.7f}, {-1.9f, 1.2f, -7.6f}},
            {"barrier", {-8.4f, 1.6f, -0.6f}, {-4.4f, 0.3f, -2.5f}},
            {"beam", {-5.2f, 0.75f, -1.35f}, {-4.55f, 0.25f, -2.3f}},
            {"rack-end", {-1.6f, 1.7f, 2.f}, {1.6f, 0.7f, 4.4f}},
            {"platform", {1.3f, 2.6f, -4.f}, {5.1f, 2.4f, -8.4f}},
            {"rail", {3.0f, 4.4f, -6.2f}, {4.9f, 3.1f, -7.9f}},
            {"rail-foot", {5.0f, 3.5f, -8.5f}, {5.5f, 2.75f, -7.5f}},
            {"swing-gate", {5.3f, 4.3f, -9.3f}, {5.9f, 3.3f, -7.45f}}};

    std::shared_ptr<MeshStandardMaterial> paint(unsigned int colour, float roughness, float metalness = 0.f) {

        auto m = MeshStandardMaterial::create();
        m->color = Color(colour);
        m->roughness = roughness;
        m->metalness = metalness;
        return m;
    }

    std::shared_ptr<Mesh> solid(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material) {

        auto mesh = Mesh::create(geometry, material);
        mesh->castShadow = true;
        mesh->receiveShadow = true;
        return mesh;
    }

    // A belt with a bend in it that ends in a bed of rollers, and cartons on the way.
    std::shared_ptr<Group> makeConveyor() {

        namespace cv = threepp::conveyor;
        constexpr float width = 0.7f, deck = 0.8f, roller = 0.03f;
        const std::vector<cv::Waypoint> path{
                {{-13.f, deck, -4.f}},
                {{2.f, deck, -4.f}, 1.2f},
                {{2.f, deck, -6.2f}, 0.f, cv::SegKind::Rollers},
                {{2.f, deck, -8.6f}}};
        const auto line = cv::resamplePath(path, false);
        const auto profile = cv::FrameProfile::forWidth(width);

        auto out = Group::create();
        const auto frame = paint(0x3f6f8f, 0.45f), steel = paint(0xa9aeb2, 0.35f, 0.6f);
        auto belt = paint(0xffffff, 0.8f);
        belt->map = cv::beltTexture();
        belt->map->repeat.set(std::round(width / cv::kBeltTileLength), 1.f / cv::kBeltTileLength);
        belt->side = Side::Double;

        const auto cylinder = CylinderGeometry::create(roller, roller, width, 20);
        for (const auto& run : cv::resamplePathByKind(path, false)) {
            if (run.kind != cv::SegKind::Rollers) {
                out->add(solid(cv::ribbonGeometry(run.pts, width), belt));
                continue;
            }
            for (const auto& r : cv::rollerTransforms(run.pts, roller, 0.1f)) {
                auto mesh = solid(cylinder, steel);
                mesh->position.copy(r.center);
                mesh->quaternion.copy(r.orientation);
                out->add(mesh);
            }
        }
        for (const int side : {-1, 1}) out->add(solid(cv::railGeometry(line, width, side, profile), frame));
        const auto post = BoxGeometry::create(profile.legThickness, 1.f, profile.legThickness);
        for (const auto& leg : cv::legTransforms(line, width, 0.f, profile)) {
            auto mesh = solid(post, frame);
            mesh->position.copy(leg.center);
            mesh->quaternion.copy(leg.orientation);
            mesh->scale.y = leg.length;
            out->add(mesh);
        }
        const auto drum = CylinderGeometry::create(profile.drumRadius, profile.drumRadius, width + 2.f * profile.railThickness, 32);
        for (const auto& d : cv::endDrumTransforms(line, profile)) {
            auto mesh = solid(drum, steel);
            mesh->position.copy(d.center);
            mesh->quaternion.copy(d.orientation);
            out->add(mesh);
        }

        const auto card = paint(0xa98256, 0.85f), tape = paint(0xc7aa7c, 0.4f);
        for (int i = 0; i < 8; ++i) {
            const float s = 1.2f + 2.05f * static_cast<float>(i), tall = i % 3 == 1 ? 0.22f : 0.3f, wide = i % 2 ? 0.3f : 0.38f;
            const auto at = cv::pointAlong(line, s), ahead = cv::pointAlong(line, s + 0.1f);
            auto box = solid(BoxGeometry::create(0.4f, tall, wide), card);
            box->position.set(at.x, deck + tall * 0.5f + 0.002f, at.z);
            box->rotation.y = std::atan2(-(ahead.z - at.z), ahead.x - at.x) + (i % 2 ? 0.05f : -0.04f);
            auto strip = solid(BoxGeometry::create(0.402f, tall + 0.002f, 0.05f), tape);
            box->add(strip);
            out->add(box);
        }
        return out;
    }

    // Someone who stands about.
    struct Person {
        std::shared_ptr<Group> model;
        std::unique_ptr<HumanoidAnimator> animator;
        HumanoidAnimator::Motion motion;

        Person(float x, float z, float yaw): model(HumanoidModel::create()), animator(HumanoidAnimator::create(*model)) {
            motion.position.set(x, 0.f, z);
            motion.yaw = yaw;
            model->position.copy(motion.position);
            model->rotation.y = yaw;
            animator->reset(motion);
        }
    };

    // Part of the lamps' light straight down with shadows, which area lights do not cast on OpenGL.
    void addShadows(Object3D& lights, const FactoryHall& hall) {

        constexpr float share = 0.45f;
        float down = 0.f;
        for (auto* child : lights.children) {
            if (auto* area = child->as<RectAreaLight>()) {
                down += share * area->intensity * area->width * area->height;
                area->intensity *= 1.f - share;
            }
        }
        const float length = hall.innerLength(), width = hall.innerWidth(), top = hall.params().clearHeight - 0.2f;
        auto light = DirectionalLight::create(Color(1.f, 0.985f, 0.95f), 0.8f * math::PI * down / (length * width));
        // From under the trusses: what is over the shadow camera casts nothing.
        light->position.set(0.f, top, 0.f);
        light->castShadow = true;
        light->shadow->mapSize.set(4096, 4096);
        light->shadow->radius = 5.f;
        light->shadow->bias = -0.0005f;
        light->shadow->normalBias = 0.02f;
        auto* camera = light->shadow->camera->as<OrthographicCamera>();
        const float half = std::max(length, width) * 0.5f;
        camera->left = camera->bottom = -half;
        camera->right = camera->top = half;
        camera->nearPlane = 0.01f;
        camera->farPlane = top + 0.5f;
        lights.add(light);
    }

    std::shared_ptr<Group> makeContents(std::uint64_t seed) {

        auto out = Group::create();

        // Two runs of racking that face each other.
        PalletRack::Params rack;
        rack.bays = 5;
        rack.seed = seed;
        for (const float z : {8.85f, 4.75f}) {
            auto run = PalletRack::create(rack);
            run->position.set(8.6f, 0.f, z);
            run->rotation.y = z > 6.f ? math::PI : 0.f;
            out->add(run);
            ++rack.seed;
        }

        out->add(makeConveyor());

        // A robot that moves the cartons to a pallet.
        auto pedestal = Group::create();
        pedestal->position.set(-3.f, 0.f, -5.35f);
        const auto dark = paint(0x2f3438, 0.5f);
        auto foot = solid(BoxGeometry::create(0.55f, 0.025f, 0.55f), dark);
        foot->position.y = 0.0125f;
        auto post = solid(CylinderGeometry::create(0.13f, 0.13f, 0.6f, 48), dark);
        post->position.y = 0.325f;
        auto flange = solid(CylinderGeometry::create(0.17f, 0.17f, 0.025f, 48), dark);
        flange->position.y = 0.6375f;
        for (const auto& part : {foot, post, flange}) pedestal->add(part);
        URDFLoader loader;
        if (auto robot = loader.load(std::filesystem::path(DATA_FOLDER) / "urdf" / "lbr_iiwa_14_r820.urdf")) {
            const std::vector<float> pose{-1.45f, 0.55f, 0.f, -1.35f, 0.f, 1.2f, 0.f};
            for (std::size_t i = 0; i < std::min(pose.size(), robot->numDOF()); ++i) robot->setJointValue(i, pose[i]);
            robot->showColliders(false);
            robot->traverseType<Mesh>([](Mesh& m) { m.castShadow = m.receiveShadow = true; });
            robot->rotation.x = -math::PI / 2.f;// the file has z up
            robot->position.y = 0.65f;
            pedestal->add(robot);
        }
        out->add(pedestal);

        // The robot's cell. The conveyor goes through it, people in at one end and pallets at the back.
        using Way = SafetyFence::Opening;
        auto fence = SafetyFence::Params::cell(6.8f, 4.5f);
        fence.openings = {Way{Way::Kind::Gap, 1, 0.9f, 1.f, 1.35f}, Way{Way::Kind::DoubleDoor, 1, 3.05f, 1.8f},
                          Way{Way::Kind::SlidingDoor, 2, 2.f, 1.8f}, Way{Way::Kind::Door, 3, 1.4f, 0.9f}, Way{Way::Kind::Gap, 3, 3.6f, 1.f, 1.35f}};
        auto cell = SafetyFence::create(fence);
        cell->position.set(-2.8f, 0.f, -5.35f);
        out->add(cell);

        // Barriers between the lane and the cell, and round the end of the racking.
        auto low = GuardRail::Params::barrier();
        low.path = {{-6.6f, -2.35f}, {1.f, -2.35f}};
        auto high = GuardRail::Params::barrier(2);
        high.path = {{3.f, 3.7f}, {0.95f, 3.7f}, {0.95f, 5.8f}};
        for (const auto& p : {low, high}) out->add(GuardRail::create(p));

        // A platform on the back wall with a ladder up to it, and a gate to load it through.
        constexpr float x0 = 3.6f, x1 = 6.8f, z0 = -9.85f, z1 = -7.4f, up = 2.6f, in = 0.06f;
        const auto frame = paint(0x5f7480, 0.45f), deck = paint(0x8d9294, 0.6f, 0.3f);
        const auto part = [&](float ax, float ay, float az, float bx, float by, float bz, const std::shared_ptr<Material>& m) {
            auto mesh = solid(BoxGeometry::create(bx - ax, by - ay, bz - az), m);
            mesh->position.set(0.5f * (ax + bx), 0.5f * (ay + by), 0.5f * (az + bz));
            out->add(mesh);
        };
        part(x0, up - 0.02f, z0, x1, up, z1, deck);
        for (const float z : {z0, 0.5f * (z0 + z1) - 0.04f, z1 - 0.08f}) part(x0, up - 0.2f, z, x1, up - 0.02f, z + 0.08f, frame);
        for (const float x : {x0, x1 - 0.08f}) {
            part(x, up - 0.2f, z0 + 0.08f, x + 0.08f, up - 0.02f, z1 - 0.08f, frame);
            for (const float z : {z0 + 0.02f, z1 - 0.14f}) part(x - 0.02f, 0.f, z, x + 0.1f, up - 0.2f, z + 0.12f, frame);
        }
        Ladder::Params climb;
        climb.height = up;
        const float ladderAt = 4.45f;
        auto ladder = Ladder::create(climb);
        ladder->position.set(ladderAt, 0.f, z1 + climb.standoff);
        out->add(ladder);
        GuardRail::Params rail;// its front, with the toe board, towards the platform
        rail.path = {{x1 - in, z0}, {x1 - in, z1 - in}, {x0 + in, z1 - in}, {x0 + in, z0}};
        rail.openings = {{1, 0.9f, 1.1f, true}, {1, x1 - in - ladderAt, GuardRail::ladderOpening}};
        auto edge = GuardRail::create(rail);
        edge->position.y = up;
        out->add(edge);

        struct Loose {
            LoadKind kind;
            float height, x, z, yaw;
        };
        for (const auto& p : {Loose{LoadKind::Cartons, 0.6f, -4.4f, -5.9f, 1.57f}, Loose{LoadKind::EmptyPallets, 1.f, -1.3f, -6.f, 1.55f},
                              Loose{LoadKind::Cartons, 1.3f, 9.4f, -5.2f, 0.05f}, Loose{LoadKind::Crates, 1.1f, 7.7f, -5.1f, -0.04f},
                              Loose{LoadKind::Sacks, 0.8f, 11.2f, -5.4f, 1.6f}, Loose{LoadKind::EmptyPallets, 1.4f, 15.4f, -8.4f, 0.03f},
                              Loose{LoadKind::None, 0.f, 2.f, -9.3f, 0.f}}) {
            auto pallet = createPallet(p.kind, p.height, seed + static_cast<std::uint64_t>(p.x * 10.f + 200.f));
            pallet->position.set(p.x, 0.f, p.z);
            pallet->rotation.y = p.yaw;
            out->add(pallet);
        }

        return out;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    FactoryHall::Params params;
    int seed = 1;
    bool empty = false, night = false;
    float ambient = 0.12f;
    const View* view = &views[0];
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--vulkan") == 0) api = GraphicsAPI::Vulkan;
        else if (std::strcmp(argv[i], "--gl") == 0) api = GraphicsAPI::OpenGL;
        else if (std::strcmp(argv[i], "--empty") == 0) empty = true;
        else if (std::strcmp(argv[i], "--night") == 0) night = true;
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bays") == 0 && i + 1 < argc) params.bays = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--span") == 0 && i + 1 < argc) params.span = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) params.clearHeight = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--pitch") == 0 && i + 1 < argc) params.roofPitch = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--open") == 0 && i + 1 < argc) params.gateOpen = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--ambient") == 0 && i + 1 < argc) ambient = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--view") == 0 && i + 1 < argc) {
            ++i;
            for (const auto& v : views) {
                if (std::strcmp(argv[i], v.name) == 0) view = &v;
            }
        }
    }
    if (night) params.daylight = 0.f;

    Canvas canvas("Factory hall", {{"aa", 4}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;

    bool traced = false;
#ifdef THREEPP_WITH_VULKAN
    if (auto* vulkan = dynamic_cast<VulkanRenderer*>(renderer.get())) traced = vulkan->rayTracingSupported();
#endif

    // Traced light finds its own way in through the windows. Without it the surroundings light the
    // hall's inside too, so there they are those of a hall.
    Scene scene;
    RGBELoader hdrLoader;
    const std::string env = std::string(DATA_FOLDER) + "/textures/env/";
    const auto sky = night ? nullptr : hdrLoader.load(env + "kloofendal_48d_partly_cloudy_puresky_2k.hdr");
    scene.environment = traced ? sky : hdrLoader.load(env + "empty_warehouse_01_2k.hdr");
    if (!traced) scene.environmentIntensity = ambient;
    if (sky) scene.background = sky;
    else scene.background = Color(0x05070a);

    auto ground = Mesh::create(PlaneGeometry::create(400.f, 400.f), paint(0x6a6a66, 0.9f));
    ground->rotation.x = -math::PI / 2.f;
    ground->position.y = -0.04f;
    ground->receiveShadow = true;
    scene.add(ground);

    if (!traced && sky) {
        auto sun = DirectionalLight::create(Color(1.f, 0.95f, 0.86f), 5.f);
        sun->position.set(50.f, 74.f, 45.f);
        sun->castShadow = true;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0004f;
        sun->shadow->normalBias = 0.03f;
        auto* view = sun->shadow->camera->as<OrthographicCamera>();
        view->left = view->bottom = -32.f;
        view->right = view->top = 32.f;
        view->nearPlane = 20.f;
        view->farPlane = 180.f;
        scene.add(sun);
    }

    std::shared_ptr<FactoryHall> hall;
    std::shared_ptr<Group> lights;
    const auto build = [&] {
        if (hall) scene.remove(*hall);
        if (lights) scene.remove(*lights);
        params.seed = static_cast<std::uint64_t>(seed);
        hall = FactoryHall::create(params);
        scene.add(hall);
        lights = nullptr;
        if (traced) return;
        const bool gl = dynamic_cast<GLRenderer*>(renderer.get()) != nullptr;
        lights = hall->createLights(gl);
        scene.add(lights);
        if (gl) addShadows(*lights, *hall);
    };
    Clock clock;
    clock.start();
    build();
    std::cout << "hall built in " << clock.getElapsedTime() << " s\n";
    std::size_t triangles = 0;
    hall->traverseType<Mesh>([&](Mesh& m) {
        const auto each = static_cast<std::size_t>(m.geometry()->getIndex()->count() / 3);
        const auto* many = dynamic_cast<const InstancedMesh*>(&m);
        triangles += each * (many ? many->count() : 1);
    });
    std::cout << triangles << " triangles in " << hall->children.size() << " meshes\n";
    std::vector<Person> people;
    if (!empty) {
        scene.add(makeContents(1));
        people.emplace_back(-6.f, -1.1f, 2.6f);
        people.emplace_back(0.6f, 2.9f, -1.9f);
        for (const auto& p : people) scene.add(p.model);
    }

    PerspectiveCamera camera(60.f, canvas.aspect(), 0.1f, 400.f);
    camera.position.copy(view->from);
    OrbitControls controls{camera, canvas};
    controls.target.copy(view->to);
    controls.update();

    bool editing = false, changed = false;
    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Factory hall");
        panel.onEdit([&] { editing = true; }, [&] { editing = false; });
        panel.onChange([&] { changed = true; });
        panel.slider("Bays", params.bays, 1, 12);
        panel.slider("Bay length (m)", params.bayLength, 4.f, 9.f, 0.5f);
        panel.slider("Span (m)", params.span, 10.f, 36.f, 0.5f);
        panel.slider("Clear height (m)", params.clearHeight, 3.5f, 12.f, 0.25f);
        panel.slider("Roof pitch", params.roofPitch, 0.02f, 0.4f, 0.01f);
        panel.slider("Gates open", params.gateOpen, 0.f, 1.f, 0.05f);
        panel.slider("Loading gates", params.docks, 0, 6);
        panel.checkbox("Windows", params.windows);
        panel.checkbox("Rooflights", params.rooflights);
        panel.slider("Lamp rows", params.lampRows, 0, 5);
        panel.slider("Lamps per bay", params.lampsPerBay, 1, 4);
        panel.slider("Lamps", params.lampIntensity, 0.f, 300.f);
        panel.slider("Daylight", params.daylight, 0.f, 20.f);
        panel.slider("Aisle (m)", params.aisleWidth, 0.f, 6.f, 0.25f);
        panel.slider("Seed", seed, 0, 100);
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
        for (auto& p : people) p.animator->update(1.f / 60.f, p.motion);
        renderer->render(scene, camera);
        if (!shot) ui.render(*renderer);
    });
}
