// A buggy to drive over rough country, and the android who drives it.
//
//   buggy [--vulkan | --gl] [--plain] [--tour] [--view chase | driver | wheel | side] [--skip seconds] [--size WxH]
//
// He walks. Beside the buggy, E lets him get in, and then the same keys drive it. Where the build has PhysX the
// car drives in a PhysxWorld, with barrels and tyres to scatter; `--plain` drives it without, as other builds do.
// With `--tour`, or T, he does it all by himself: walks up to it, gets in and goes round the track.

#include "renderer_factory.hpp"

#include "buggy_country.hpp"

#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/vehicle/BuggyDrive.hpp"
#include "threepp/extras/vehicle/BuggyDust.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/ui/ui.hpp"

#ifdef BUGGY_WITH_PHYSX
#include "threepp/extras/vehicle/BuggyPhysics.hpp"
#endif

#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

using namespace threepp;
using buggydemo::Country;
using vehicle::Buggy;

namespace {

    constexpr const char* kStyle = R"(
        :root { --accent: #ff8a3c }
        #prompt { position: absolute; left: 0; right: 0; bottom: 92px; display: flex; justify-content: center; pointer-events: none }
        #prompt .card { display: flex; align-items: center; gap: 10px; padding: 9px 16px 9px 10px; border-radius: 10px; font-size: 16px;
                        background: rgba(12, 13, 15, 0.72) }
        .key { padding: 3px 10px; border-radius: 6px; font-weight: bold; color: #14110e; background: #f3efe8 }
        #speed { position: absolute; right: 30px; bottom: 22px; display: flex; align-items: baseline; gap: 7px; pointer-events: none }
        #speed .number { font-size: 46px; font-weight: bold }
        .quiet { color: rgba(245, 242, 236, 0.78); font-size: 13px }
        #keys { position: absolute; left: 26px; bottom: 24px; pointer-events: none }
    )";

    // Goes round the track by himself.
    class Tour {

    public:
        explicit Tour(const Country& country): track_(country.track) {

            // What each metre can be driven at.
            const auto bends = track_.smoothed(4, [b = track_.bends()](int i) { return std::abs(b[static_cast<std::size_t>(i)]); });
            for (std::size_t i = 0; i < bends.size(); ++i) {
                const float w = static_cast<float>(i) - country.whoops, j = static_cast<float>(i) - country.jump;
                pace_.push_back(std::min({17.f, std::sqrt(5.4f / std::max(bends[i], 0.001f)), w > -2.f && w < 31.f ? 8.5f : 99.f, j > -4.f && j < 30.f ? 12.5f : 99.f}));
            }
        }

        CharacterController::Input next(const CharacterController& driver, const vehicle::DrivenBuggy& buggy, float dt) {

            CharacterController::Input in;
            const bool pressed = std::exchange(pressed_, false);
            const Vector3& car = buggy.car().position;
            if (!driver.driving()) {
                if (driver.vehicle()) return in;// on his way in
                const Vector3 way = car - driver.position();
                in.viewYaw = std::atan2(way.x, way.z);
                if (driver.vehicleInReach()) in.use = pressed_ = !pressed;
                else in.forward = 1.f;
                return in;
            }
            const auto place = track_.at(car.x, car.z);
            if (place) at_ = place->along;
            const float speed = std::max(0.f, buggy.dynamics().speed());
            in.strafe = buggy.dynamics().steerTo(track_.point(static_cast<int>(at_ + 3.5f + 0.45f * speed)));
            // As fast as it can still brake down to what comes.
            float want = 99.f;
            for (float d = 0.f; d < 40.f; d += 1.f) {
                const float then = track_.read(pace_, at_ + d);
                want = std::min(want, std::sqrt(then * then + 2.f * 4.f * d));
            }
            if (!place || std::abs(place->aside) > 4.f) want = std::min(want, 6.f);
            in.forward = std::clamp(0.45f * (want - speed), -1.f, 1.f);

            // Against something: back, the other way round, and once more.
            held_ = held_ < 0.f ? std::min(0.f, held_ + dt) : speed < 0.5f && in.forward > 0.3f ? held_ + dt : 0.f;
            if (held_ > 1.8f) held_ = -1.7f;
            if (held_ < 0.f) {
                in.forward = -0.8f;
                in.strafe = -in.strafe;
            }
            return in;
        }

    private:
        const buggydemo::Way& track_;
        std::vector<float> pace_;
        float at_ = 0.f, held_ = 0.f;
        bool pressed_ = false;
    };

    // The car in the country, with a physics engine or without one.
    class World {

    public:
        World(Country& country, Buggy& car, [[maybe_unused]] Scene& scene, [[maybe_unused]] bool physics) {

#ifdef BUGGY_WITH_PHYSX
            if (physics) {
                world_ = std::make_unique<PhysxWorld>();
                world_->addStaticTrimesh(*country.ground);
                world_->addStaticTrimesh(*country.outskirts);
                country.solid->updateMatrixWorld(true);
                world_->addStaticTrimeshTree(*country.solid);
                auto driven = std::make_unique<vehicle::BuggyPhysics>(*world_, car);
                driven_ = driven.get();
                drive_ = std::move(driven);
                scatter(country, scene);
                walker_ = world_->physics().createRigidDynamic(::physx::PxTransform(0.f, -50.f, 0.f));
                auto* shape = world_->physics().createShape(::physx::PxCapsuleGeometry(0.24f, 0.55f), world_->defaultMaterial(), true);
                shape->setLocalPose(::physx::PxTransform(::physx::PxVec3(0.f, 0.95f, 0.f), ::physx::PxQuat(::physx::PxHalfPi, ::physx::PxVec3(0.f, 0.f, 1.f))));
                walker_->attachShape(*shape);
                shape->release();
                walker_->setRigidBodyFlag(::physx::PxRigidBodyFlag::eKINEMATIC, true);
                world_->addToScene(*walker_);
                return;
            }
#endif
            auto plain = std::make_unique<vehicle::BuggyDrive>(car);
            plain->addCollider(*country.ground);
            plain->addCollider(*country.outskirts);
            plain->addCollider(*country.solid);
            plain_ = plain.get();
            drive_ = std::move(plain);
        }

        [[nodiscard]] vehicle::DrivenBuggy& drive() const { return *drive_; }

        void step(float dt, [[maybe_unused]] const CharacterController& driver) {

            if (plain_) return plain_->update(dt);
#ifdef BUGGY_WITH_PHYSX
            // On foot he shoves the loose things aside. In the car, or at its door, he is no one's obstacle.
            const auto& p = driver.position();
            walker_->setKinematicTarget(::physx::PxTransform(p.x, p.y - (driver.vehicle() ? 50.f : 0.f), p.z));
            world_->step(dt);
            driven_->update();
#endif
        }

    private:
        std::unique_ptr<vehicle::DrivenBuggy> drive_;
        vehicle::BuggyDrive* plain_ = nullptr;

#ifdef BUGGY_WITH_PHYSX
        std::unique_ptr<PhysxWorld> world_;
        vehicle::BuggyPhysics* driven_ = nullptr;
        ::physx::PxRigidDynamic* walker_ = nullptr;

        // Barrels in the yard, and walls of tyres outside two bends.
        void scatter(const Country& country, Scene& scene) {

            const auto paint = [](int color, float roughness, float metalness) {
                auto m = MeshStandardMaterial::create();
                m->color = Color(color);
                m->roughness = roughness;
                m->metalness = metalness;
                m->side = Side::Double;
                return m;
            };
            const auto put = [&](const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material, const Vector3& at, float turned, float density) {
                auto thing = Mesh::create(geometry, material);
                thing->position.copy(at);
                thing->rotation.y = turned;
                thing->castShadow = thing->receiveShadow = true;
                scene.add(thing);
                world_->addDynamicConvex(*thing, density);
            };

            std::vector<Vector2> side{{0.f, 0.02f}, {0.27f, 0.02f}, {0.275f, 0.f}, {0.29f, 0.f}, {0.29f, 0.02f}};
            for (int i = 0; i <= 40; ++i) {
                const float y = 0.03f + 0.82f * static_cast<float>(i) / 40.f;
                const auto hoop = [&](float at) { return 0.012f * std::exp(-(y - at) * (y - at) / 0.00018f); };
                side.emplace_back(0.283f + hoop(0.30f) + hoop(0.58f), y);
            }
            for (const auto& p : {Vector2(0.29f, 0.86f), Vector2(0.29f, 0.88f), Vector2(0.275f, 0.88f), Vector2(0.27f, 0.86f), Vector2(0.f, 0.86f)}) side.push_back(p);
            const auto barrel = LatheGeometry::create(side, 48);
            const std::shared_ptr<Material> paints[] = {paint(0x1d5c8f, 0.42f, 0.25f), paint(0xb9b3a4, 0.45f, 0.25f), paint(0x9a2f1e, 0.42f, 0.25f)};
            const float bx = Country::yardX, bz = Country::yardZ;
            for (int row = 0, n = 0; row < 4; ++row) {
                for (int k = 0; k < 4 - row; ++k, ++n) {
                    const float x = bx + 0.62f * (static_cast<float>(k) - 0.5f * static_cast<float>(3 - row));
                    float floor = -1e9f;
                    for (int j = 0; j < 4; ++j) floor = std::max(floor, country.heightAt(bx + 0.62f * (static_cast<float>(j) - 1.5f), bz));
                    put(barrel, paints[static_cast<std::size_t>((n * 7 + row) % 3)], {x, floor + 0.01f + 0.885f * static_cast<float>(row), bz}, 1.7f * static_cast<float>(n), 85.f);
                }
            }

            std::vector<Vector2> tread;// a car's tyre lying down, from its bead round to the other one
            for (int i = 0; i <= 64; ++i) {
                const float a = math::DEG2RAD * (-128.f + 256.f * static_cast<float>(i) / 64.f), c = std::cos(a), s = std::sin(a);
                const float round = std::pow(std::pow(std::abs(c), 3.2f) + std::pow(std::abs(s), 3.2f), -1.f / 3.2f);
                const float y = 0.098f * round * s, groove = std::abs(y) < 0.075f && c > 0.f ? 0.008f * std::pow(std::abs(std::sin(y * 105.f)), 0.25f) : 0.008f;
                tread.emplace_back(0.232f + 0.085f * round * c - 0.008f + groove, 0.1f + y);
            }
            const auto tyre = LatheGeometry::create(tread, 56);
            const auto rubber = paint(0x17171a, 0.88f, 0.f), white = paint(0xd8d3c7, 0.7f, 0.f), red = paint(0xb0301c, 0.7f, 0.f);
            const auto bends = country.track.bends();
            for (const auto& bend : {Vector2(-74.f, 48.f), Vector2(66.f, -54.f)}) {
                const auto middle = static_cast<int>(country.track.at(bend.x, bend.y)->along);
                for (int k = 0; k < 9; ++k) {
                    const int i = middle + k - 4;
                    const auto &a = country.track.point(i), &b = country.track.point(i + 1);
                    const Vector3 along = Vector3(b.x - a.x, 0.f, b.z - a.z).normalize();
                    const float out = country.track.read(bends, static_cast<float>(i)) > 0.f ? -1.f : 1.f;// to the outside of the bend
                    const float x = a.x + 4.1f * out * along.z, z = a.z - 4.1f * out * along.x, y = country.heightAt(x, z);
                    for (int level = 0; level < 4; ++level) put(tyre, level == 3 ? ((k & 1) ? white : red) : rubber, {x, y + 0.03f + 0.203f * static_cast<float>(level), z}, 0.9f * static_cast<float>(level + k), 95.f);
                }
            }
        }
#endif
    };

    // Where one looks from: round him on foot and round the car when he drives, wherever the mouse has turned the
    // view, from a place in the car, or from beside its way. Left alone, the view swings back behind the car.
    class Lookout {

    public:
        enum View { Chase,
                    Driver,
                    Wheel,
                    Side,
                    Views };
        View view = Chase;
        PerspectiveCamera camera;

        Lookout(Canvas& canvas, const Country& country): camera(50.f, canvas.aspect(), 0.08f, 7000.f), country_(country), orbit_(aim_, canvas) {
            orbit_.enablePan = false;
            orbit_.enableKeys = false;
            orbit_.minDistance = 1.6f;
            orbit_.maxDistance = 22.f;
            orbit_.maxPolarAngle = 0.52f * math::PI;
        }

        void begin(const Vector3& at, const Vector3& from) {
            orbit_.target.copy(at);
            aim_.position.copy(from);
            orbit_.update();
        }

        [[nodiscard]] float yaw() const {
            const Vector3 way = orbit_.target - aim_.position;
            return std::atan2(way.x, way.z);
        }

        void update(float dt, bool touched, const CharacterController& driver, const vehicle::DrivenBuggy& buggy) {

            const auto& car = buggy.car();
            const bool drives = driver.vehicle() != nullptr;
            const float heading = buggy.heading(), speed = buggy.dynamics().speed();

            // Rides over the bumps instead of following each of them.
            const Vector3 middle = drives ? car.position + Vector3(0.f, 1.15f, 0.f) : driver.position() + Vector3(0.f, 1.2f, 0.f);
            Vector3 step = middle - orbit_.target;
            const float close = 1.f - std::exp(-12.f * dt), rise = 1.f - std::exp(-(drives ? 5.f : 12.f) * dt);
            step.set(step.x * close, step.y * rise, step.z * close);
            orbit_.target += step;
            aim_.position += step;

            Vector3 back = aim_.position - orbit_.target;
            const float far = back.length(), wanted = drives ? 1.55f : 1.f;
            reach_ = std::exchange(eased_, eased_ + (wanted - eased_) * (1.f - std::exp(-2.2f * dt)));
            float length = far * eased_ / reach_, turn = std::atan2(back.x, back.z), lift = std::asin(std::clamp(back.y / far, -1.f, 1.f));
            if (drives) turn += std::remainder(heading - heading_, math::TWO_PI) * (1.f - std::exp(-60.f * dt));
            heading_ = heading;
            left_ = touched ? 0.f : left_ + dt;
            if (drives && left_ > 1.6f && speed > 1.5f) {
                const float ease = (1.f - std::exp(-1.9f * dt)) * std::min(1.f, 0.25f * (left_ - 1.6f)) * std::min(1.f, speed / 6.f);
                turn += std::remainder(heading + math::PI - turn, math::TWO_PI) * ease;
                lift += (0.2f - lift) * ease;
            }
            back.set(std::sin(turn) * std::cos(lift), std::sin(lift), std::cos(turn) * std::cos(lift));
            aim_.position.copy(orbit_.target).addScaledVector(back, length);
            orbit_.update();

            camera.up.set(0.f, 1.f, 0.f);
            if (view == Chase || !drives) {
                show(50.f);
                camera.position.copy(orbit_.target).lerp(aim_.position, std::max(0.12f, driver.clearance(orbit_.target, aim_.position, 0.25f)));
                camera.lookAt(orbit_.target);
                return;
            }
            if (view == Side) {
                // It stands still and turns with the car, until that is well past or something has come between.
                const Vector3 target = car.position + Vector3(0.f, 0.85f, 0.f), ahead(std::sin(heading), 0.f, std::cos(heading));
                const float past = (target - stand_).dot(ahead);
                if (stand_.distanceTo(target) > 32.f || (past > 13.f && speed > 1.f)) stand_ = besideTheWay(car.position, ahead, driver);
                const float away = std::max(1.f, stand_.distanceTo(target));
                show(std::clamp(2.f * math::RAD2DEG * std::atan(2.1f / away), 13.f, 46.f));
                camera.position.copy(stand_);
                camera.lookAt(target);
                return;
            }
            const auto place = [&](const Vector3& p) { return Vector3(p).applyQuaternion(car.quaternion) + car.position; };
            show(view == Driver ? 74.f : 42.f);
            camera.position.copy(view == Driver ? place({0.36f, 1.475f, -0.20f}) : place({2.5f, 0.72f, 3.1f}));
            camera.up.set(0.f, 1.f, 0.f).applyQuaternion(car.quaternion);
            camera.lookAt(view == Driver ? place({0.34f, 1.02f, 2.2f}) : place({0.45f, 0.62f, 0.95f}));
        }

        void resize(float aspect) {
            camera.aspect = aspect;
            camera.updateProjectionMatrix();
        }

    private:
        const Country& country_;
        PerspectiveCamera aim_;
        OrbitControls orbit_;
        Vector3 stand_{0.f, -1000.f, 0.f};
        float heading_ = 0.f, left_ = 0.f, reach_ = 1.f, eased_ = 1.f;

        // Some way on, on the side from which there is the most to see.
        [[nodiscard]] Vector3 besideTheWay(const Vector3& from, const Vector3& ahead, const CharacterController& driver) const {

            const auto on = country_.track.at(from.x, from.z);
            Vector3 best;
            float most = -1.f;
            for (const float further : {21.f, 17.f, 25.f}) {
                Vector3 there = from + ahead * further, way = ahead;
                if (on && std::abs(on->aside) < 5.f) {// round the bends of the track
                    const int turned = Vector3(country_.track.point(static_cast<int>(on->along) + 2) - country_.track.point(static_cast<int>(on->along))).dot(ahead) > 0.f ? 1 : -1;
                    const int i = static_cast<int>(on->along) + turned * static_cast<int>(further);
                    there = country_.track.point(i);
                    way = (country_.track.point(i + turned) - there).normalize();
                }
                for (const float aside : {5.f, -5.f, 6.5f, -6.5f}) {
                    Vector3 at = there + Vector3(way.z, 0.f, -way.x) * aside;
                    at.y = country_.heightAt(at.x, at.z) + 1.15f;
                    const float seen = driver.clearance(from + Vector3(0.f, 0.9f, 0.f), at, 0.35f) + driver.clearance(there + Vector3(0.f, 0.9f, 0.f), at, 0.35f);
                    if (seen <= most + 0.02f) continue;
                    most = seen;
                    best = at;
                }
            }
            return best;
        }

        void show(float fov) {
            if (camera.fov == fov) return;
            camera.fov = fov;
            camera.updateProjectionMatrix();
        }
    };

    // What a tree looks like from close by goes to the GPU when it is first drawn, and that takes longer than a frame.
    // Not to have it happen in the middle of the drive, everything is drawn once before it, in all its levels of detail.
    void drawOnce(Renderer& renderer, Scene& scene) {

        scene.traverseType<LOD>([](LOD& lod) {
            lod.autoUpdate = false;
            for (const auto& level : lod.getLevels()) level.object->visible = false;
        });
        std::unordered_set<const BufferGeometry*> drawn;
        std::vector<Mesh*> culled;
        scene.traverseType<Mesh>([&](Mesh& mesh) {
            if (!drawn.insert(mesh.geometry().get()).second) return;
            for (Object3D* o = &mesh; o->parent; o = o->parent) {
                if (dynamic_cast<LOD*>(o->parent)) o->visible = true;
            }
            if (mesh.frustumCulled) culled.push_back(&mesh);
            mesh.frustumCulled = false;
        });
        PerspectiveCamera up;// it sees only the sky
        up.position.y = 500.f;
        up.lookAt({0.f, 1000.f, 1.f});
        renderer.render(scene, up);
#ifdef THREEPP_WITH_VULKAN
        // Vulkan cuts the heavy ones into clusters besides, and takes them over once they are ready.
        if (auto* vk = dynamic_cast<VulkanRenderer*>(&renderer)) vk->waitForVirtualization();
#endif

        for (auto* mesh : culled) mesh->frustumCulled = true;
        scene.traverseType<LOD>([](LOD& lod) { lod.autoUpdate = true; });
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    bool physics = true, touring = false;
    auto view = Lookout::Chase;
    float skip = 0.f;
    Canvas::Parameters window;
    window.title("Buggy").antialiasing(8).vsync(false);
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i], next = i + 1 < argc ? argv[i + 1] : "";
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--plain") physics = false;
        else if (arg == "--tour") touring = true;
        else if (arg == "--view") view = next == "driver" ? Lookout::Driver : next == "wheel" ? Lookout::Wheel : next == "side" ? Lookout::Side : Lookout::Chase;
        else if (arg == "--skip") skip = static_cast<float>(std::atof(next.c_str()));
        else if (arg == "--size" && next.find('x') != std::string::npos) window.size({std::atoi(next.c_str()), std::atoi(next.c_str() + next.find('x') + 1)});
    }

    Canvas canvas(window);
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFC;

    Scene scene;
    RGBELoader hdr;
    if (auto sky = hdr.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr")) {
        scene.environment = sky;
        scene.background = sky;
    }
    scene.fog = FogExp2(Color(0.66f, 0.74f, 0.82f), 0.0016f);
    const Vector3 sunWay = Vector3(0.705f, 0.486f, 0.517f).normalize();// where the picture has it
    const Vector3 sunRight = Vector3().crossVectors({0.f, 1.f, 0.f}, sunWay).normalize();
    auto sun = DirectionalLight::create(Color(1.f, 0.90f, 0.76f), 3.4f);
    sun->castShadow = true;
    {
        auto* box = sun->shadow->camera->as<OrthographicCamera>();
        box->left = box->bottom = -34.f;
        box->right = box->top = 34.f;
        box->nearPlane = 1.f;
        box->farPlane = 220.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0004f;
        sun->shadow->normalBias = 0.03f;
    }
    scene.add(sun);
    auto sunTarget = Object3D::create();
    scene.add(sunTarget);
    sun->setTarget(*sunTarget);

    Country country(sunWay);
    scene.add(country.scene);

    auto car = Buggy::create();
    scene.add(car);
    for (const auto& ground : {country.ground, country.outskirts}) car->shade(ground->material());
    World world(country, *car, scene, physics);
    auto& drive = world.drive();
    const Vector3 start = country.track.point(0), ahead = country.track.point(3) - start;
    const float startHeading = std::atan2(ahead.x, ahead.z);
    drive.place(start, startHeading);

    auto dust = vehicle::BuggyDust::create();
    dust->params.ground = [&](const Vector3& p) { return 0.12f + 0.88f * country.bare(p.x, p.z); };
    scene.add(dust);

    auto android = HumanoidModel::create();
    scene.add(android);
    CharacterController driver;
    driver.addCollider(*country.ground);
    driver.addCollider(*country.outskirts);
    driver.addCollider(*country.solid);
    driver.addVehicle(drive);
    const Vector3 stand(start.x + 5.2f, 0.f, start.z - 3.6f);
    driver.teleport({stand.x, country.heightAt(stand.x, stand.z), stand.z}, std::atan2(start.x - stand.x, start.z - stand.z));
    auto animator = HumanoidAnimator::create(*android);
    animator->setGround(driver.groundProbe());

    bool vulkan = false;
#ifdef THREEPP_WITH_VULKAN
    // Vulkan samples every emissive mesh as a lamp. The small lights on him and on the dashboard add nothing to
    // daylight, and would cost a shadow ray at every pixel within reach of them.
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get())) {
        vulkan = true;
        if (canvas.headless()) vk->setRenderScale(1.f);
        for (Object3D* lit : {static_cast<Object3D*>(android.get()), static_cast<Object3D*>(car.get())}) {
            lit->traverseType<Mesh>([&](Mesh& mesh) {
                const auto* m = dynamic_cast<MaterialWithEmissive*>(mesh.material().get());
                if (m && (m->emissive.r + m->emissive.g + m->emissive.b > 0.f || m->emissiveMap)) vk->setEmissiveCastsLight(mesh, false);
            });
        }
    }
#endif

    Lookout lookout(canvas, country);
    lookout.view = view;
    lookout.begin(driver.position() + Vector3(0.f, 1.2f, 0.f), driver.position() + Vector3(2.9f, 2.3f, -2.6f));
    Tour tour(country);

    canvas.onWindowResize([&](WindowSize size) {
        lookout.resize(size.aspect());
        renderer->setSize(size);
    });
    canvas.onKeyPressed([&](KeyEvent e) {
        if (e.key == Key::T) touring = !touring;
        if (e.key == Key::C) lookout.view = static_cast<Lookout::View>((lookout.view + 1) % Lookout::Views);
        if (e.key == Key::L) car->setHeadlights(!car->headlights());
        if (e.key == Key::R) {
            drive.recover();
            dust->clear();
        }
    });
    bool dragging = false;
    struct Drags: MouseListener {
        bool* on;
        explicit Drags(bool* on): on(on) {}
        void onMouseDown(int, const Vector2&) override { *on = true; }
        void onMouseUp(int, const Vector2&) override { *on = false; }
    } drags(&dragging);
    canvas.addMouseListener(drags);

    // ── on the screen ───────────────────────────────────────────────────────
    ui::Document ui(canvas);
    ui.addStyleSheet(kStyle);
    auto& prompt = ui.add<ui::Element>();
    prompt.setId("prompt");
    auto& card = prompt.add<ui::Element>();
    card.addClass("card");
    card.add<ui::Label>("E").addClass("key");
    card.add<ui::Label>("Drive");
    auto& speedometer = ui.add<ui::Element>();
    speedometer.setId("speed");
    speedometer.add<ui::Label>([&] { return ui::format(std::abs(3.6 * drive.dynamics().speed()), 0); }).addClass("number");
    speedometer.add<ui::Label>("km/h").addClass("quiet");
    auto& keys = ui.add<ui::Label>([&] {
        if (touring) return std::string("T  take over        C  another view");
        return std::string(driver.driving() ? "WASD  drive        SPACE  handbrake        E  get out        R  back on its wheels        L  lamps        C  another view        T  let him drive"
                                            : "WASD  walk        SHIFT  run        SPACE  jump        T  let him drive");
    });
    keys.setId("keys").addClass("quiet");
    auto& panel = ui.add<ui::Panel>("Buggy");
    panel.setStyle("left: auto; right: 24px; top: 24px");
    panel.setCollapsed(true);
    auto& settings = drive.dynamics().settings;
    panel.slider("Springs (Hz)", settings.ride, 0.8f, 2.4f);
    panel.slider("Dampers", settings.damping, 0.2f, 2.f);
    panel.slider("Anti-roll", settings.antiRoll, 0.f, 2.5f);
    panel.slider("Grip", settings.grip, 0.4f, 1.6f);
    panel.slider("Pull (m/s2)", settings.pull, 2.f, 10.f);
    panel.slider("Power (kW)", settings.power, 30.f, 200.f);
    panel.slider("Drive to the rear", settings.rearDrive, 0.f, 1.f);
    panel.slider("Help", settings.help, 0.f, 1.f);
    panel.body().add<ui::RendererSettings>(*renderer, scene);

    // ── every frame ─────────────────────────────────────────────────────────
    const auto held = [&](Key key) { return canvas.isKeyDown(key) ? 1.f : 0.f; };
    const auto move = [&](float dt) {
        CharacterController::Input input;
        input.forward = held(Key::W) - held(Key::S);
        input.strafe = held(Key::A) - held(Key::D);
        input.run = canvas.isKeyDown(Key::LEFT_SHIFT);
        input.jump = canvas.isKeyDown(Key::SPACE);
        input.use = canvas.isKeyDown(Key::E);
        input.viewYaw = lookout.yaw();
        if (input.forward != 0.f || input.strafe != 0.f || input.use) touring = false;
        if (touring) input = tour.next(driver, drive, dt);

        driver.update(dt, input);
        world.step(dt, driver);
        if (car->position.y < -40.f) drive.place(start, startHeading);// over the edge of the country
        dust->update(dt, drive.dynamics());
        driver.place(*android);
        animator->update(dt, driver.motion());
        // Seen with his own eyes, his head is not there to be seen.
        if (auto* head = animator->rig().node(HumanoidRig::Head)) head->scale.setScalar(lookout.view == Lookout::Driver && driver.driving() ? 0.001f : 1.f);
        lookout.update(dt, dragging, driver, drive);
    };
    for (float t = 0.f; t < skip; t += 1.f / 60.f) move(1.f / 60.f);
    drawOnce(*renderer, scene);

    // Steps of an even length: the time measured from one frame to the next is less even than the frames are shown.
    Clock clock;
    float dt = 1.f / 60.f;
    canvas.animate([&] {
        dt += 0.1f * (std::min(clock.getDelta(), 0.1f) - dt);
        move(canvas.headless() ? 1.f / 60.f : dt);

        // The shadows go where one looks, by whole texels of their map. By any other step the shadow of every leaf
        // would fall on the texels in another way in each frame, and flicker.
        const Vector3 at = drive.car().position.clone().lerp(driver.position(), driver.vehicle() ? 0.f : 1.f);
        const float texel = 68.f / 4096.f;
        sunTarget->position.copy(at);
        for (const auto& across : {sunRight, Vector3().crossVectors(sunWay, sunRight)}) {
            const float off = at.dot(across);
            sunTarget->position.addScaledVector(across, std::round(off / texel) * texel - off);
        }
        sun->position.copy(sunTarget->position).addScaledVector(sunWay, 110.f);

        prompt.setVisible(!touring && !driver.vehicle() && driver.vehicleInReach() != nullptr);
        speedometer.setVisible(driver.driving());

        lookout.camera.updateMatrixWorld();
        Frustum view;
        view.setFromProjectionMatrix(Matrix4().multiplyMatrices(lookout.camera.projectionMatrix, lookout.camera.matrixWorldInverse));
        country.update(lookout.camera.position, vulkan ? nullptr : &view);

        renderer->render(scene, lookout.camera);
        ui.render(*renderer);
    });
}
