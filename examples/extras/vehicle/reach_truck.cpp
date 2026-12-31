// A reach truck at work in a warehouse: every pallet is a body that it really lifts, carries and sets down.
//
// It works by itself, from one place to another. Fetch and Store in the panel tell it where to go, by the codes
// on the racks' labels, and with the first key of the ones below it is yours to drive.
//
//   W S drive   A D steer   R F forks up and down   T G mast out and in   Z X forks aside   C tilt
//   1 follow it   2 the driver's place   3 the forks   4 look round freely      L lamps   Space let it work
//
// --vulkan or --gl: the renderer    --view follow|driver|forks|free    --fetch CODE    --store CODE
// --after S: begin so many seconds into its work    --seed N    --night

#include "../industrial/hall_light.hpp"
#include "renderer_factory.hpp"

#include "threepp/extras/industrial/WarehousePhysics.hpp"
#include "threepp/extras/vehicle/ReachTruckPhysics.hpp"
#include "threepp/extras/vehicle/ReachTruckPilot.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::vehicle;

namespace {

    enum class View { Follow,
                      Driver,
                      Forks,
                      Free };

    // A camera that comes after something along the way that it has gone, so that it stays in the lanes.
    class Follower {

    public:
        // As if the truck had come from there. The camera stays this far inside a hall of that size.
        Follower(const Vector3& from, const Vector3& truck, float length, float width): trail_{from, truck}, x_(0.5f * length - 0.6f), z_(0.5f * width - 0.6f) {}

        void follow(PerspectiveCamera& camera, const Vector3& truck, float lift, float dt) {

            // Where it comes back by, even beside its own way, that much of the way is taken up again.
            const auto leg = [&](std::size_t i) { return trail_[i].distanceTo(trail_[i - 1]); };
            std::size_t keep = trail_.size();
            float gone = truck.distanceTo(trail_.back());
            for (std::size_t i = trail_.size() - 1; i > 0 && gone < 12.f; gone += leg(i--)) {
                const float off = truck.distanceTo(trail_[i]);
                if (off < 1.f && gone > 1.5f * off + 0.3f) keep = i + 1;
            }
            trail_.resize(std::max<std::size_t>(keep, 2));
            if (truck.distanceTo(trail_.back()) > 0.1f) trail_.push_back(truck);
            if (trail_.size() > 2000) trail_.erase(trail_.begin(), trail_.begin() + 1000);

            // It is always long enough: before where it began it goes straight on.
            float all = 0.f;
            for (std::size_t i = trail_.size() - 1; i > 0 && all < 8.f; --i) all += leg(i);
            if (all < 8.f) {
                const Vector3 first = trail_[0], back = (trail_[0] - trail_[1]).normalize() * 0.1f;
                std::vector<Vector3> more;
                for (int i = 80; i > 0; --i) more.push_back(first + back * static_cast<float>(i));
                trail_.insert(trail_.begin(), more.begin(), more.end());
            }

            float left = 5.2f;
            Vector3 at = truck;
            for (std::size_t i = trail_.size(); i-- > 0 && left > 0.f;) {
                const float far = at.distanceTo(trail_[i]);
                if (far > 1e-4f) at.lerp(trail_[i], std::min(left / far, 1.f));
                left -= far;
            }
            at.x = std::clamp(at.x, -x_, x_);
            at.z = std::clamp(at.z, -z_, z_);
            at.y = 2.1f + 0.38f * lift;
            const Vector3 to(truck.x, 1.0f + 0.52f * lift, truck.z);
            const float k = started_ ? 1.f - std::exp(-2.5f * dt) : 1.f;
            eye_.lerp(at, k);
            look_.lerp(to, started_ ? 1.f - std::exp(-5.f * dt) : 1.f);
            started_ = true;
            camera.position.copy(eye_);
            camera.lookAt(look_);
        }

    private:
        std::vector<Vector3> trail_;
        Vector3 eye_, look_;
        float x_, z_;
        bool started_ = false;
    };

    // Finds it something to do: a pallet somewhere, and a place somewhere else that is free.
    class Orders {

    public:
        Orders(const Warehouse& warehouse, ReachTruckPilot& pilot, int seed): warehouse_(&warehouse), pilot_(&pilot), rng_(static_cast<std::uint64_t>(seed)) {}

        void more(bool carrying) {

            const auto& places = warehouse_->locations();
            const auto any = [&](bool taken) -> const Warehouse::Location* {
                for (int i = 0; i < 400; ++i) {
                    const auto& l = places[static_cast<std::size_t>(rng_.nextFloat() * static_cast<float>(places.size() - 1))];
                    if (pilot_->eyes.pallet(at(l.position)).has_value() == taken) return &l;
                }
                return nullptr;
            };
            if (!carrying) {
                // now and then from the goods that have come in
                const auto& staged = warehouse_->staged();
                std::optional<std::size_t> in;
                if (rng_.nextFloat() < 0.4f) {
                    for (std::size_t i = 0; i < staged.size(); ++i) {
                        if (reachable(i) && (!in || rng_.nextFloat() < 0.3f)) in = i;
                    }
                }
                if (in) pilot_->fetchStaged(*in);
                else if (const auto* l = any(true)) pilot_->fetch(l->code);
            }
            if (const auto* l = any(false)) pilot_->store(l->code);
        }

    private:
        const Warehouse* warehouse_;
        ReachTruckPilot* pilot_;
        math::Rng rng_;

        [[nodiscard]] Vector3 at(Vector3 p) const { return p.applyMatrix4(*warehouse_->matrixWorld); }

        // Whether there is a pallet, with none before it or beside that.
        [[nodiscard]] bool reachable(std::size_t i) const {
            const auto& staged = warehouse_->staged();
            const auto& p = staged[i].position;
            if (!pilot_->eyes.pallet(at(p))) return false;
            return std::none_of(staged.begin(), staged.end(), [&](const auto& s) {
                return std::abs(s.position.x - p.x) < 1.1f && s.position.z > p.z + 0.3f && pilot_->eyes.pallet(at(s.position));
            });
        }
    };

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    View view = View::Follow;
    std::string from, to;
    float after = 0.f;
    int seed = 3;
    bool night = false;
    for (int i = 1; i < argc; ++i) {
        const auto is = [&](const char* name) { return std::strcmp(argv[i], name) == 0; };
        const auto takes = [&](const char* name) { return is(name) && i + 1 < argc; };
        if (is("--vulkan")) api = GraphicsAPI::Vulkan;
        else if (is("--gl")) api = GraphicsAPI::OpenGL;
        else if (is("--night")) night = true;
        else if (takes("--fetch")) from = argv[++i];
        else if (takes("--store")) to = argv[++i];
        else if (takes("--after")) after = std::stof(argv[++i]);
        else if (takes("--seed")) seed = std::atoi(argv[++i]);
        else if (takes("--view")) {
            ++i;
            view = is("driver") ? View::Driver : is("forks") ? View::Forks
                                         : is("free")        ? View::Free
                                                             : View::Follow;
        }
    }

    Canvas canvas("Reach truck", {{"aa", 4}});
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;
    const bool gl = dynamic_cast<GLRenderer*>(renderer.get()) != nullptr;
    bool traced = false;
#ifdef THREEPP_WITH_VULKAN
    if (auto* vulkan = dynamic_cast<VulkanRenderer*>(renderer.get())) traced = vulkan->rayTracingSupported();
#endif

    Scene scene;
    RGBELoader loader;
    const std::string env = std::string(DATA_FOLDER) + "/textures/env/";
    const auto sky = night ? nullptr : loader.load(env + "kloofendal_48d_partly_cloudy_puresky_2k.hdr");
    scene.environment = traced ? sky : loader.load(env + "empty_warehouse_01_2k.hdr");
    if (!traced) scene.environmentIntensity = 0.12f;
    if (sky) scene.background = sky;
    else scene.background = Color(0x05070a);

    Warehouse::Params params;
    if (night) params.daylight = 0.f;
    auto warehouse = Warehouse::create(params);
    scene.add(warehouse);
    if (!traced) {
        auto lights = warehouse->createLights(gl);
        if (gl) addShadows(*lights, warehouse->hall());
        scene.add(lights);
    }
    scene.updateMatrixWorld(true);

    PhysxWorld world;
    addWarehouse(world, *warehouse, true);

    auto truck = ReachTruck::create();
    scene.add(truck);
    ReachTruckPhysics drive(world, *truck);
    const auto& dock = warehouse->docks()[2];
    const float lane = warehouse->nodes()[static_cast<std::size_t>(warehouse->lanes().front().from)].y;
    drive.place({dock.stand.x, 0.f, lane}, 0.5f * math::PI);
    truck->setHeadlights(night);

    ReachTruckPilot pilot(*warehouse);
    pilot.eyes = drive.eyes();
    Orders orders(*warehouse, pilot, seed);
    bool alone = true;// it finds its own work
    std::string unknown;// what was asked for and is not there
    const auto told = [&] {
        alone = false;
        unknown.clear();
        pilot.stop();
        drive.input = pilot.step(drive.state(), 0.f);
    };
    const auto work = [&] {
        told();
        for (const auto& code : {from, to}) {
            if (!code.empty() && !warehouse->find(code)) unknown = "there is no place " + code;
        }
        if (!unknown.empty()) return;
        if (!from.empty()) pilot.fetch(from);
        if (!to.empty()) pilot.store(to);
    };
    if (!from.empty() || !to.empty()) work();
    if (!unknown.empty()) std::cerr << unknown << std::endl;

    const std::array driving{Key::W, Key::A, Key::S, Key::D, Key::R, Key::F, Key::T, Key::G, Key::Z, Key::X, Key::C};
    const auto step = [&](float dt) {
        const auto held = [&](Key key) { return canvas.isKeyDown(key) ? 1.f : 0.f; };
        if (std::any_of(driving.begin(), driving.end(), [&](Key k) { return canvas.isKeyDown(k); }) && (pilot.busy() || alone)) told();
        if (!pilot.busy() && alone) orders.more(drive.load() > 60.f);
        if (pilot.busy()) {
            drive.input = pilot.step(drive.state(), dt);
        } else {
            auto& in = drive.input;
            const auto go = [&](float& value, float way, float speed, float low, float high) { value = std::clamp(value + way * speed * dt, low, high); };
            in.speed = (held(Key::W) - held(Key::S)) * ReachTruck::topSpeed;
            in.steer = math::damp(in.steer, (held(Key::D) - held(Key::A)) * 1.5f, 5.f, dt);
            go(in.lift, held(Key::R) - held(Key::F), 0.5f, 0.f, truck->params().lift);
            go(in.reach, held(Key::T) - held(Key::G), 0.24f, 0.f, ReachTruck::reach);
            go(in.shift, held(Key::Z) - held(Key::X), 0.06f, -ReachTruck::sideshift, ReachTruck::sideshift);
            go(in.tilt, held(Key::C) > 0.f ? 1.f : -1.f, 0.05f, 0.f, ReachTruck::tiltBack);
        }
        world.step(dt);
        drive.update();
    };

    PerspectiveCamera camera(58.f, canvas.aspect(), 0.08f, 400.f);
    Follower follower(truck->position - Vector3(0.1f, 0.f, 0.f), truck->position, warehouse->hall().innerLength(), warehouse->hall().innerWidth());
    OrbitControls controls{camera, canvas};
    const auto look = [&](float dt) {
        const auto& pose = truck->pose();
        const auto in = [&](Vector3 p) { return p.applyMatrix4(*truck->matrixWorld); };
        truck->updateMatrixWorld();
        controls.enabled = view == View::Free;
        if (view == View::Follow) {
            follower.follow(camera, truck->position, pose.lift, dt);
        } else if (view == View::Driver) {
            camera.position.copy(in({-0.28f, 1.62f, -1.36f}));
            camera.lookAt(in({0.05f, 1.35f + 0.75f * pose.lift, 2.0f}));
        } else if (view == View::Forks) {
            camera.position.copy(in({0.95f, 1.0f + pose.lift, -0.95f}));
            camera.lookAt(in({0.f, 0.15f + pose.lift, 0.35f + pose.reach}));
        }
        if (view != View::Free) {
            controls.target.set(truck->position.x, 1.f, truck->position.z);
        }
    };

    for (float t = 0.f; t < after; t += 1.f / 60.f) {
        step(1.f / 60.f);
        look(1.f / 60.f);
    }
    if (view == View::Free) {
        controls.target.set(truck->position.x, 1.2f, truck->position.z);
        camera.position.copy(controls.target + Vector3(4.5f, 1.6f, 4.8f));
        controls.update();
    }

    canvas.onKeyPressed([&](KeyEvent e) {
        if (e.key == Key::NUM_1) view = View::Follow;
        if (e.key == Key::NUM_2) view = View::Driver;
        if (e.key == Key::NUM_3) view = View::Forks;
        if (e.key == Key::NUM_4) view = View::Free;
        if (e.key == Key::L) truck->setHeadlights(!truck->headlights());
        if (e.key == Key::SPACE) {
            alone = true;
            unknown.clear();
        }
    });

    ui::Document ui(canvas);
    const bool shot = std::getenv("THREEPP_SHOT") != nullptr;
    if (!shot) {
        auto& panel = ui.add<ui::Panel>("Reach truck");
        panel.label("").setSource([&] {
            const auto& pose = drive.pose();
            char text[160];
            std::snprintf(text, sizeof text, "%s\n%.1f km/h   forks at %.2f m   %.0f kg on them",
                          !unknown.empty() ? unknown.c_str() : !pilot.problem().empty() ? pilot.problem().c_str()
                                                           : pilot.busy()               ? pilot.doing().c_str()
                                                                                        : "yours to drive",
                          static_cast<double>(std::abs(drive.speed()) * 3.6f), static_cast<double>(pose.lift + ReachTruck::forkLow), static_cast<double>(drive.load()));
            return std::string(text);
        });
        panel.checkbox("Finds its own work", alone);
        panel.textField("From", from);
        panel.textField("To", to);
        panel.button("Fetch and store", work);
        panel.button("Stop", [&] { told(); });
        panel.body().add<ui::Label>("W S drive, A D steer, R F lift, T G reach, Z X aside, C tilt\n1 2 3 4 views, L lamps, Space its own work");
        panel.body().add<ui::RendererSettings>(*renderer, scene);
    }

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    Clock clock;
    canvas.animate([&] {
        const float dt = shot ? 1.f / 60.f : std::min(clock.getDelta(), 0.1f);
        step(dt);
        look(dt);
        renderer->render(scene, camera);
        if (!shot) ui.render(*renderer);
    });
}
