// A warehouse laid out from its size, its trucks and its docks, with a panel for them. Pick one of its places
// and the way there is drawn on the floor; drive goes along it.
//
//   warehouse [--vulkan | --gl] [--length M] [--width M] [--height M] [--truck reach | turret | counterbalance]
//             [--docks N] [--levels N] [--open 0..1] [--seed N] [--to 05-07-1-2] [--drive] [--night]
//             [--view hall | aisle | docks | crossing | label | yard | ramp | above]
//
// --to is the code on a place's label: aisle, bay, level and place.

#include "hall_light.hpp"
#include "renderer_factory.hpp"

#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/industrial/Warehouse.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    // Where to look from: x and z as shares of the hall's half length and width, y in metres over the floor.
    struct View {
        const char* name;
        Vector3 from, to;
    };

    const View views[] = {
            {"hall", {-0.86f, 3.4f, -0.42f}, {0.2f, 1.2f, -0.86f}},
            {"aisle", {-0.1f, 1.7f, -0.5f}, {-0.1f, 2.2f, 0.5f}},
            {"docks", {0.5f, 2.f, -0.5f}, {0.2f, 1.3f, -1.f}},
            {"crossing", {-0.3f, 2.6f, -0.72f}, {-0.09f, 0.f, -0.3f}},
            {"label", {-0.103f, 1.7f, 0.06f}, {-0.165f, 1.72f, 0.11f}},
            {"yard", {-0.95f, 2.4f, -1.95f}, {0.1f, 1.4f, -1.f}},
            {"ramp", {1.45f, 3.f, 0.2f}, {1.05f, 0.4f, -0.5f}},
            {"above", {0.16f, 7.2f, -0.72f}, {-0.36f, 0.f, -0.24f}}};

    std::shared_ptr<MeshStandardMaterial> paint(unsigned int colour, float roughness) {

        auto m = MeshStandardMaterial::create();
        m->color = Color(colour);
        m->roughness = roughness;
        return m;
    }

    // The way along the lanes from the first dock to a place in the racks.
    struct Trip {
        std::vector<Vector2> way;
        float length = 0.f, stand = 0.f;// the last is how one who has arrived is turned

        Trip() = default;
        Trip(const Warehouse& warehouse, const Warehouse::Location& to): stand(to.heading) {
            const auto& docks = warehouse.docks();
            way = warehouse.route(docks.empty() ? warehouse.nodes().front() : docks.front().stand, to.stand);
            for (std::size_t i = 1; i < way.size(); ++i) length += way[i].distanceTo(way[i - 1]);
        }

        // Where a driver is after so many metres.
        [[nodiscard]] Vector2 at(float gone) const {
            for (std::size_t i = 1; i < way.size(); ++i) {
                const float leg = way[i].distanceTo(way[i - 1]);
                if (gone <= leg) return way[i - 1] + (way[i] - way[i - 1]) * (gone / std::max(leg, 1e-6f));
                gone -= leg;
            }
            return way.empty() ? Vector2() : way.back();
        }
    };

    // A line on the floor along a trip, and a frame round the place at its end.
    std::shared_ptr<Group> drawn(const Trip& trip, const Warehouse::Location& to) {

        auto out = Group::create();
        auto glow = MeshBasicMaterial::create();
        glow->color = Color(0.05f, 0.75f, 0.35f);
        const auto box = [&](Object3D& in, const Vector3& at, const Vector3& size) {
            auto mesh = Mesh::create(BoxGeometry::create(size.x, size.y, size.z), glow);
            mesh->position.copy(at);
            in.add(mesh);
            return mesh;
        };
        for (std::size_t i = 1; i < trip.way.size(); ++i) {
            const auto &a = trip.way[i - 1], &b = trip.way[i];
            box(*out, {0.5f * (a.x + b.x), 0.004f, 0.5f * (a.y + b.y)}, {a.distanceTo(b) + 0.1f, 0.006f, 0.1f})->rotation.y = -std::atan2(b.y - a.y, b.x - a.x);
        }
        auto frame = Group::create();
        constexpr float w = 0.92f, h = 1.5f, d = 1.32f, thin = 0.02f;
        for (const float a : {-0.5f, 0.5f}) {
            for (const float b : {-0.5f, 0.5f}) {
                box(*frame, {0.f, h * (0.5f + a), d * b}, {w + thin, thin, thin});
                box(*frame, {w * a, 0.5f * h, d * b}, {thin, h, thin});
                box(*frame, {w * a, h * (0.5f + b), 0.f}, {thin, thin, d});
            }
        }
        frame->position.copy(to.position);
        frame->rotation.y = to.heading;
        out->add(frame);
        return out;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    Warehouse::Params params;
    int seed = 1, truck = static_cast<int>(params.truck);
    bool night = false, drive = false;
    std::string code;
    const View* view = &views[0];
    for (int i = 1; i < argc; ++i) {
        const auto is = [&](const char* name) { return std::strcmp(argv[i], name) == 0; };
        const auto takes = [&](const char* name) { return is(name) && i + 1 < argc; };
        if (is("--vulkan")) api = GraphicsAPI::Vulkan;
        else if (is("--gl")) api = GraphicsAPI::OpenGL;
        else if (is("--night")) night = true;
        else if (is("--drive")) drive = true;
        else if (takes("--length")) params.length = std::stof(argv[++i]);
        else if (takes("--width")) params.width = std::stof(argv[++i]);
        else if (takes("--height")) params.clearHeight = std::stof(argv[++i]);
        else if (takes("--docks")) params.docks = std::atoi(argv[++i]);
        else if (takes("--levels")) params.levels = std::atoi(argv[++i]);
        else if (takes("--open")) params.dockOpen = std::stof(argv[++i]);
        else if (takes("--seed")) seed = std::atoi(argv[++i]);
        else if (takes("--to")) code = argv[++i];
        else if (takes("--truck")) {
            ++i;
            truck = argv[i][0] == 'c' ? 0 : argv[i][0] == 't' ? 2 : 1;
        } else if (takes("--view")) {
            ++i;
            for (const auto& v : views) {
                if (is(v.name)) view = &v;
            }
        }
    }
    if (night) params.daylight = 0.f;

    Canvas canvas("Warehouse", {{"aa", 4}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;
    const bool gl = dynamic_cast<GLRenderer*>(renderer.get()) != nullptr;
    bool traced = false;
#ifdef THREEPP_WITH_VULKAN
    if (auto* vulkan = dynamic_cast<VulkanRenderer*>(renderer.get())) traced = vulkan->rayTracingSupported();
#endif

    // Traced light finds its own way in through the windows. Without it the surroundings light the hall's
    // inside too, so there they are those of a hall.
    Scene scene;
    RGBELoader loader;
    const std::string env = std::string(DATA_FOLDER) + "/textures/env/";
    const auto sky = night ? nullptr : loader.load(env + "kloofendal_48d_partly_cloudy_puresky_2k.hdr");
    scene.environment = traced ? sky : loader.load(env + "empty_warehouse_01_2k.hdr");
    if (!traced) scene.environmentIntensity = 0.12f;
    if (sky) scene.background = sky;
    else scene.background = Color(0x05070a);
    if (!traced && sky) scene.add(makeSun(60.f));

    auto ground = Mesh::create(PlaneGeometry::create(600.f, 600.f), paint(0x6d6c67, 0.95f));
    ground->rotation.x = -math::PI / 2.f;
    ground->receiveShadow = true;
    scene.add(ground);

    // Someone on the way for people, to show how large it all is.
    auto person = HumanoidModel::create();
    auto animator = HumanoidAnimator::create(*person);
    HumanoidAnimator::Motion motion;
    scene.add(person);

    std::shared_ptr<Warehouse> warehouse;
    std::shared_ptr<Group> lights, guide;
    Trip trip;
    math::Rng rng(7);
    int place = -1;
    float gone = 0.f;
    const auto show = [&](int i) {
        if (guide) scene.remove(*guide);
        guide = nullptr;
        gone = 0.f;
        const auto& places = warehouse->locations();
        place = places.empty() ? -1 : std::clamp(i, -1, static_cast<int>(places.size()) - 1);
        if (place < 0) return;
        const auto& to = places[static_cast<std::size_t>(place)];
        code = to.code;
        trip = Trip(*warehouse, to);
        guide = drawn(trip, to);
        scene.add(guide);
    };
    const auto build = [&] {
        if (warehouse) scene.remove(*warehouse);
        if (lights) scene.remove(*lights);
        params.seed = static_cast<std::uint64_t>(seed);
        params.truck = static_cast<Warehouse::Truck>(truck);
        warehouse = Warehouse::create(params);
        scene.add(warehouse);
        lights = traced ? nullptr : warehouse->createLights(gl);
        if (lights && gl) addShadows(*lights, warehouse->hall());
        if (lights) scene.add(lights);
        ground->position.y = warehouse->groundLevel() - 0.04f;
        const auto& doors = warehouse->exits();
        if (!doors.empty()) motion.position.set(doors.front().x * 0.45f, 0.f, doors.front().y);
        motion.yaw = 0.5f * math::PI;
        animator->reset(motion);
        show(std::min(place, static_cast<int>(warehouse->locations().size()) - 1));
    };
    Clock clock;
    clock.start();
    build();
    std::cout << "built in " << clock.getElapsedTime() << " s: " << warehouse->aisles() << " aisles of " << warehouse->aisleWidth() << " m, "
              << warehouse->locations().size() << " places for pallets, " << std::lround(warehouse->farthestFromExit()) << " m at most to a way out" << std::endl;
    if (const auto* to = warehouse->find(code)) show(static_cast<int>(to - warehouse->locations().data()));
    else if (!code.empty()) std::cerr << "there is no place " << code << std::endl;

    PerspectiveCamera camera(60.f, canvas.aspect(), 0.1f, 500.f);
    const auto seen = [&](const Vector3& v) { return Vector3(v.x * 0.5f * warehouse->hall().innerLength(), v.y, v.z * 0.5f * warehouse->hall().innerWidth()); };
    camera.position.copy(seen(view->from));
    OrbitControls controls{camera, canvas};
    controls.target.copy(seen(view->to));
    controls.update();

    bool editing = false, changed = false;
    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Warehouse");
        panel.onEdit([&] { editing = true; }, [&] { editing = false; });
        panel.slider("Lamps", params.lampIntensity, 0.f, 400.f).onChange([&](float v) { warehouse->setLampIntensity(v); });
        panel.slider("Daylight", params.daylight, 0.f, 20.f).onChange([&](float v) { warehouse->setDaylight(v); });
        auto& go = panel.section("Find a place");
        go.textField("Code", code).onChange([&](const std::string& typed) {
            if (const auto* to = warehouse->find(typed)) show(static_cast<int>(to - warehouse->locations().data()));
        });
        go.button("Any place", [&] {
            if (const auto n = warehouse->locations().size()) show(static_cast<int>(rng.nextFloat() * static_cast<float>(n)));
        });
        go.checkbox("Drive there", drive);
        go.label("").setSource([&] {
            if (place < 0) return std::string("no place picked");
            std::ostringstream text;
            text << std::fixed << std::setprecision(1) << trip.length << " m from dock 1";
            return text.str();
        });
        auto& size = panel.section("Size");
        const auto again = [&](auto&&) { changed = true; };
        size.slider("Length (m)", params.length, 15.f, 120.f, 1.f).onChange(again);
        size.slider("Width (m)", params.width, 20.f, 80.f, 1.f).onChange(again);
        size.slider("Clear height (m)", params.clearHeight, 5.f, 14.f, 0.25f).onChange(again);
        size.select("Trucks", truck, {"counterbalance", "reach", "turret"}).onChange(again);
        size.slider("Levels, 0 for all", params.levels, 0, 7).onChange(again);
        size.slider("Level height (m)", params.levelHeight, 1.f, 2.5f, 0.05f).onChange(again);
        auto& docks = panel.section("Docks");
        docks.slider("Docks", params.docks, 0, 16).onChange(again);
        docks.slider("Gates open", params.dockOpen, 0.f, 1.f, 0.05f).onChange(again);
        docks.slider("Dock height (m)", params.dockHeight, 1.f, 1.35f, 0.05f).onChange(again);
        docks.checkbox("Gate with a ramp", params.driveIn).onChange(again);
        auto& goods = panel.section("Goods");
        goods.slider("In the racks", params.fill, 0.f, 1.f, 0.01f).onChange(again);
        goods.slider("By the docks", params.stagingFill, 0.f, 1.f, 0.01f).onChange(again);
        goods.slider("Seed", seed, 0, 100).onChange(again);
        panel.body().add<ui::RendererSettings>(*renderer, scene);
    }

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    clock.getDelta();
    canvas.animate([&] {
        const float dt = std::min(clock.getDelta(), 0.1f);
        if (changed && !editing) {
            build();
            changed = false;
        }
        animator->update(dt, motion);
        if (drive && place >= 0 && trip.length > 0.f) {
            // At two metres a second, the eyes a little ahead of the truck, and a look at the place in the end.
            gone += 2.f * dt;
            if (gone > trip.length + 5.f) gone = 0.f;
            const float s = std::min(gone, trip.length);
            const Vector2 here = trip.at(s), ahead = trip.at(std::min(s + 2.5f, trip.length));
            Vector3 look(ahead.x, 1.35f, ahead.y);
            const float left = trip.length - s;
            const Vector3 there = warehouse->locations()[static_cast<std::size_t>(place)].position + Vector3(0.f, 0.6f, 0.f);
            if (left < 2.5f) look.lerp(there, 1.f - left / 2.5f);
            camera.position.set(here.x, 1.7f, here.y);
            controls.target.lerp(look, 1.f - std::exp(-3.f * dt));
            camera.lookAt(controls.target);
        }
        renderer->render(scene, camera);
        if (!shot) ui.render(*renderer);
    });
}
