// ============================================================================
//  threepp FPS — an AK-12 against drones, in an engine-blockout arena
// ============================================================================
//
//  What it shows, all at once:
//    * Drones that really fly. Each is a PhysX body kept up by the thrust of its
//      four propellers, through a flight controller like a real one's. Shoot a
//      propeller off and nothing is scripted: the machine loses that corner,
//      flips and comes down, on whatever is below, another drone included.
//      (fps_drones.hpp)
//    * A first-person rifle on springs: the kick, the climb that pulling the
//      mouse down holds, a scope, tracers, brass, and sound that begins when
//      the trigger is pulled. (fps_rifle.hpp, fps_audio.hpp)
//    * Dust, smoke and fire as media the renderer marches through and lights, on
//      GL and on Vulkan, and sparks, shards, brass and bullet holes as instances,
//      so that nothing is added to the scene while it runs. (fps_fx.hpp)
//    * The classic engine blockout look: one procedural grid texture with
//      WORLD-SIZED UVs, so the checker is 1 m everywhere. (fps_level.hpp)
//    * A HUD of threepp::ui, with a stylesheet. (fps_hud.hpp)
//
//  Gunners keep their distance and fire bursts, with a rising tone before each.
//  Divers hover, beep, and come at you: shoot them down, step aside, or have
//  a block between you and them.
//
//  Controls:  WASD move   mouse look   left button fire   right button scope
//             R reload    SHIFT run    SPACE jump         ESC quit
// ============================================================================

#include "renderer_factory.hpp"

#include "threepp/threepp.hpp"

#include "threepp/animation/AnimationMixer.hpp"
#include "threepp/audio/Audio.hpp"
#include "threepp/canvas/Monitor.hpp"
#include "threepp/extras/audio/SynthUtil.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/geometries/CapsuleGeometry.hpp"
#include "threepp/geometries/CylinderGeometry.hpp"
#include "threepp/geometries/RoundedBoxGeometry.hpp"
#include "threepp/geometries/TorusGeometry.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/ui/ui.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <PxPhysicsAPI.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace threepp;
using namespace ::physx;
namespace fs = std::filesystem;

// Minimal GLFW FFI for pointer-lock mouse-look (GLFW is compiled into the
// static threepp library, and a shared threepp links the glfw library publicly,
// so these resolve at link time either way).
extern "C" {
void glfwSetInputMode(void* window, int mode, int value);
int glfwRawMouseMotionSupported(void);
}
namespace glfwc {
    constexpr int CURSOR = 0x00033001;
    constexpr int RAW_MOUSE_MOTION = 0x00033005;
    constexpr int CURSOR_NORMAL = 0x00034001;
    constexpr int CURSOR_DISABLED = 0x00034003;
    constexpr int TRUE_ = 1;
}// namespace glfwc

namespace {

// clang-format off
#include "fps_constants.hpp"
#include "fps_audio.hpp"
#include "fps_hud.hpp"
#include "fps_level.hpp"
#include "fps_fx.hpp"
#include "fps_rifle.hpp"
#include "fps_drones.hpp"
#include "fps_game.hpp"
// clang-format on

}// namespace

int main(int argc, char** argv) {

    const Options options(argc, argv);
    rng.seed(options.seed ? *options.seed : options.capturing() ? 1337u : std::random_device{}());
    const bool capturing = options.capturing();

#ifdef __APPLE__
    const float uiScale = 1.f;
#else
    const float uiScale = monitor::contentScale().first;
#endif
    const auto screen = monitor::monitorSize();
    const WindowSize size = capturing ? options.size
                                      : WindowSize{std::min(static_cast<int>(1280 * uiScale), screen.width() * 9 / 10),
                                                   std::min(static_cast<int>(800 * uiScale), screen.height() * 9 / 10)};
    // A capture runs on a hidden canvas, without sound and without taking the
    // pointer, so it never disturbs whoever is using the machine.
    // Without vsync a shot is on the screen a frame or two sooner. Everything
    // here goes by time, so the frame rate changes nothing else.
    Canvas canvas(Canvas::Parameters().title("threepp - FPS (AK-12)").size(size).antialiasing(4).vsync(false).headless(capturing));
    auto renderer = createRenderer(canvas, options.api);
    renderer->shadowMap().enabled = true;
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 0.9f;

    // ===== world =============================================================
    auto scene = Scene::create();

    auto camera = PerspectiveCamera::create(kFovHip, canvas.aspect(), 0.02f, 400.f);
    camera->rotation.setOrder(Euler::YXZ);// FPS: yaw, then pitch
    scene->add(camera);                   // the rifle hangs under the camera

    // HDR sky = background + IBL on every backend
    Vector3 sunDir;
    sunDir.setFromSphericalCoords(1.f, math::degToRad(90.f - 40.f), math::degToRad(35.f));
    RGBELoader hdrLoader;
    if (auto hdr = hdrLoader.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr")) {
        scene->background = hdr;
        scene->environment = hdr;
    }
    auto hemi = HemisphereLight::create(0xbdd4ff, 0x8b8d92, 0.3f);
    hemi->position.set(0, 50, 0);
    scene->add(hemi);
    auto sun = DirectionalLight::create(0xfff1d8, 1.7f);
    sun->position.copy(sunDir * 80.f);
    sun->castShadow = true;
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0004f;
    auto* sunView = sun->shadow->camera->as<OrthographicCamera>();
    sunView->left = sunView->bottom = -kArena * 1.3f;
    sunView->right = sunView->top = kArena * 1.3f;
    sunView->nearPlane = 1.f;
    sunView->farPlane = 240.f;
    sunView->updateProjectionMatrix();
    scene->add(sun);
#ifdef THREEPP_WITH_VULKAN
    // ONE SUN: the Vulkan renderer takes the sun out of the HDR sky itself, and
    // this one would override the measured one.
    if (dynamic_cast<VulkanRenderer*>(renderer.get())) sun->visible = false;
#endif

    SoundBank sfx;
    if (!capturing) sfx.init(*camera);

    PhysxWorld::Settings physics;
    physics.gravity = Vector3(0.f, -kGravity, 0.f);// arcade, see fps_constants.hpp
    physics.fixedTimestep = 1.f / 120.f;           // the drones' controllers run at it
    physics.maxSubSteps = 8;
    PhysxWorld world(physics);
    Level level = buildLevel(*scene, world);

    TextureLoader textures;
    auto hole = MeshStandardMaterial::create();
    hole->map = textures.load(std::string(DATA_FOLDER) + "/textures/decal/decal-diffuse.png", ColorSpace::sRGB);
    hole->normalMap = textures.load(std::string(DATA_FOLDER) + "/textures/decal/decal-normal.jpg", ColorSpace::NoColorSpace);
    hole->color = Color(0x1a1a1a);
    hole->roughness = 0.85f;
    hole->transparent = true;
    hole->depthWrite = false;
    hole->polygonOffset = true;
    hole->polygonOffsetFactor = -4.f;

    const auto meshOf = [&](const PxRigidActor* actor) -> Object3D* {
        const auto it = level.actorToMesh.find(actor);
        return it == level.actorToMesh.end() ? nullptr : it->second;
    };

    Effects fx(*scene, world, hole);
    fx.groundMesh = meshOf;
    Bolts bolts(*scene, 48);
    Fleet fleet(*scene, world, sfx, fx);
    Rifle rifle(*camera);
    Hud hud(canvas);

#ifdef THREEPP_WITH_VULKAN
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get())) {
        // They glow, and that is all: as lamps they would be hundreds that
        // come and go every frame. The light of a shot is a PointLight.
        for (const auto& m : {fx.sparks.instances.mesh, fx.tracers.instances.mesh, bolts.instances.mesh}) {
            vk->setEmissiveCastsLight(*m, false);
        }
    }
#endif

    // ===== player ============================================================
    const Vector3 start(0.f, kPlayerHalf, 19.5f);
    auto player = Mesh::create(CapsuleGeometry::create(kPlayerRadius, kPlayerLen), MeshBasicMaterial::create());
    player->visible = false;
    player->position.copy(start);
    scene->add(player);
    auto* playerBody = world.add(*player, 80.f);
    playerBody->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_ANGULAR_X |
                                         PxRigidDynamicLockFlag::eLOCK_ANGULAR_Y |
                                         PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
    playerBody->setMaxLinearVelocity(40.f);
    {
        // our own raycasts must never hit the player's capsule
        PxShape* shape = nullptr;
        playerBody->getShapes(&shape, 1);
        if (shape) shape->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE, false);
    }

    struct State {
        float yaw = 0.f, pitch = 0.f;
        float health = 100.f, sinceHurt = 100.f;
        int ammo = kMagSize, score = 0, best = 0, down = 0, burst = 0, rounds = 0, told = 0;
        float reload = 0.f;// s left of it
        float fireTimer = 0.f;
        bool over = false, dry = false, grounded = true;
        bool trigger = false, scope = false, jump = false;
        float bobPhase = 0.f, bob = 0.f, stepTimer = 0.f;
        bool left = false;
        Vector3 pushed;// by a blast, m/s
        float fallSpeed = 0.f;
    } me;
    Waves waves;
    waves.reset(options.wave);

    Vector2 lastMouse;
    bool haveMouse = false;
    const auto lockCursor = [&](bool locked) {
        haveMouse = false;// skip the first (jumpy) delta after a mode switch
        if (capturing) return;
        if (auto* w = canvas.windowPtr()) {
            glfwSetInputMode(w, glfwc::CURSOR, locked ? glfwc::CURSOR_DISABLED : glfwc::CURSOR_NORMAL);
            if (locked && glfwRawMouseMotionSupported()) glfwSetInputMode(w, glfwc::RAW_MOUSE_MOTION, glfwc::TRUE_);
        }
    };

    // ===== what hurts ========================================================
    const auto hurt = [&](float amount, const Vector3& from) {
        if (me.over || amount < 0.5f) return;
        me.health -= amount;
        me.sinceHurt = 0.f;
        hud.sight->harmed(std::atan2(player->position.x - from.x, player->position.z - from.z));
        sfx.hurt.play(std::clamp(amount / 20.f, 0.4f, 1.f), frand(0.95f, 1.05f));
        if (me.health > 0.f) return;
        me.health = 0.f;
        me.over = true;
        me.best = std::max(me.best, me.score);
        std::ostringstream line, more;
        line << me.score << " points, " << me.down << (me.down == 1 ? " drone" : " drones") << " down, wave " << waves.number;
        more << me.told << " of " << me.rounds << " rounds hit";
        hud.showEnd(true, "They got you", line.str(), more.str());
        lockCursor(false);
        if (capturing) std::cout << "game over: " << line.str() << ", " << more.str() << "\n";
    };
    const auto award = [&](int points, const std::string& why, int drones = 1) {
        if (me.over) return;
        me.score += points;
        me.down += drones;
        hud.tell(points, why);
    };

    fleet.onShoot = [&](const Vector3& from, const Vector3& dir) {
        bolts.add(from, dir);
        sfx.zap.playAt(from, 1.f, frand(0.93f, 1.07f));
    };
    fleet.onBlast = [&](const Vector3& at, const Drone& by) {
        const float strength = by.type->blast;
        const float radius = kBlastRadius * strength;
        fx.explode(at, strength);
        sfx.explosion.playAt(at, 0.6f + 0.4f * strength, frand(0.95f, 1.15f) + (by.diver ? 0.12f : 0.f));

        const int before = fleet.flying();
        fleet.shockwave(at, radius, 9.f * strength);
        const int caught = before - fleet.flying();
        if (caught > 0) award(200 * caught, "Caught in the blast", caught);

        for (auto& c : level.crates) {
            const Vector3 away = fromPxVec3(c.body->getGlobalPose().p) - at;
            const float share = 1.f - away.length() / radius;
            if (share > 0.f) c.body->addForce(toPxVec3((away.clone().normalize() + Vector3(0, 0.5f, 0)) * (90.f * share)), PxForceMode::eIMPULSE);
        }

        const Vector3 to = camera->position - at;
        const float share = 1.f - to.length() / radius;
        if (share <= 0.f) return;
        PxRaycastBuffer wall;
        const bool covered = world.scene().raycast(toPxVec3(at), toPxVec3(to.clone().normalize()), to.length(), wall,
                                                   PxHitFlags(PxHitFlag::eDEFAULT), PxQueryFilterData(PxQueryFlag::eSTATIC));
        hurt(static_cast<float>(by.type->blastDamage) * std::sqrt(share) * (covered ? 0.2f : 1.f), at);
        me.pushed += Vector3(to.x, 0.f, to.z).normalize() * (9.f * share);
    };

    // ===== one round =========================================================
    const auto fire = [&] {
        --me.ammo;
        ++me.rounds;
        rifle.shoot(me.burst++);
        sfx.shot.play(1.f, frand(0.97f, 1.03f));
        if (me.ammo < kLowAmmo) sfx.low.play(1.f, 1.2f + 0.1f * static_cast<float>(kLowAmmo - me.ammo));

        const PxVec3 pv = playerBody->getLinearVelocity();
        const float speed = std::sqrt(pv.x * pv.x + pv.z * pv.z);
        const float spread = (kHipSpread + speed * 0.0012f + (me.grounded ? 0.f : 0.012f)) * (1.f - rifle.aim) + 0.0004f;
        const float turn = frand(0.f, 2.f * math::PI), off = spread * std::sqrt(frand(0.f, 1.f));
        Vector3 dir(std::cos(turn) * off, std::sin(turn) * off, -1.f);
        dir.normalize().applyQuaternion(camera->quaternion);
        const Vector3 from = camera->position;

        PxRaycastBuffer hit;
        const bool hits = world.scene().raycast(toPxVec3(from), toPxVec3(dir), 250.f, hit) && hit.hasBlock;
        const Vector3 end = hits ? fromPxVec3(hit.block.position) : from + dir * 250.f;
        // drawn from the barrel; found from the eye, so that it goes where the
        // crosshair is
        fx.tracers.add(rifle.muzzle(*camera), end);

        Vector3 right(1, 0, 0), up(0, 1, 0);
        right.applyQuaternion(camera->quaternion);
        up.applyQuaternion(camera->quaternion);
        const Vector3 breech = rifle.breech(*camera);
        fx.brass.add(breech, right * frand(1.3f, 2.1f) + up * frand(1.1f, 1.7f) + dir * frand(0.f, 0.4f) + fromPxVec3(pv),
                     fx.floorUnder(breech) + 0.006f);

        if (!hits) return;
        const Vector3 normal = fromPxVec3(hit.block.normal);
        auto* body = hit.block.actor->is<PxRigidDynamic>();
        if (body && body->userData) {// only the drones have any
            auto& d = *static_cast<Drone*>(body->userData);
            const bool wasFlying = d.flying(), wasDiving = d.diving;
            const int part = hit.block.shape ? static_cast<int>(reinterpret_cast<std::intptr_t>(hit.block.shape->userData)) : 0;
            fx.metalHit(end, normal, dir);
            ++me.told;
            const auto result = fleet.hit(d, part, end, dir);
            const bool down = wasFlying && !d.flying();
            if (down) {
                if (wasDiving) award(250, "Stopped in its dive");
                else if (result == Fleet::Hit::Rotor) award(150, "Propeller shot off");
                else award(100, "Shot down");
                sfx.kill.play(1.f, frand(0.95f, 1.05f));
            } else {
                sfx.hit.play(frand(0.85f, 1.f), frand(0.92f, 1.08f));
            }
            hud.sight->hit(down);
            return;
        }
        if (body) PxRigidBodyExt::addForceAtPos(*body, toPxVec3(dir * kBulletImpulse), hit.block.position, PxForceMode::eIMPULSE);
        if (auto* mesh = meshOf(hit.block.actor)) {
            fx.concreteHit(mesh, end, normal, dir);
            sfx.concrete.playAt(end, 1.f, frand(0.9f, 1.1f));
        } else {// a piece of a drone
            fx.metalHit(end, normal, dir, 8);
            sfx.steel.playAt(end, 0.6f, frand(1.1f, 1.4f));
        }
    };

    const auto reload = [&] {
        if (me.reload > 0.f || me.ammo == kMagSize || !rifle.ready() || me.over) return;
        me.reload = kReloadTime;
        sfx.reload.play();
    };

    const auto restart = [&] {
        const int best = me.best;
        me = State{};
        me.best = best;
        waves.reset(1);
        fleet.clear();
        bolts.clear();
        fx.holes.clear();
        fx.scorch.clear();
        rifle.equip();
        hud.showEnd(false);
        playerBody->setGlobalPose(toPxTransform(start));
        playerBody->setLinearVelocity(PxVec3(0));
        for (auto& c : level.crates) {
            c.body->setGlobalPose(toPxTransform(c.home));
            c.body->setLinearVelocity(PxVec3(0));
            c.body->setAngularVelocity(PxVec3(0));
        }
        lockCursor(true);
    };
    hud.onRestart = restart;

    // ===== input =============================================================
    float lookYaw = 0.f, lookPitch = 0.f;// of the mouse since the last frame
    MouseMoveListener look([&](const Vector2& p) {
        if (haveMouse && !me.over) {
            const float gain = kMouseSens * camera->fov / kFovHip;// the same on the screen through the scope
            lookYaw -= (p.x - lastMouse.x) * gain;
            lookPitch -= (p.y - lastMouse.y) * gain;
        }
        lastMouse = p;
        haveMouse = true;
    });
    MouseDownListener press([&](int button, const Vector2&) {
        if (button == 0) me.trigger = true;
        if (button == 1) me.scope = true;
    });
    MouseUpListener release([&](int button, const Vector2&) {
        if (button == 0) me.trigger = false;
        if (button == 1) me.scope = false;
    });
    canvas.addMouseListener(look);
    canvas.addMouseListener(press);
    canvas.addMouseListener(release);
    canvas.onKeyPressed([&](KeyEvent e) {
        if (e.key == Key::R) reload();
        else if (e.key == Key::SPACE) me.jump = true;
        else if (e.key == Key::ENTER && me.over) restart();
    });
    canvas.onWindowResize([&](WindowSize s) {
        camera->aspect = s.aspect();
        camera->updateProjectionMatrix();
        renderer->setSize(s);
    });
    lockCursor(true);

    // ===== main loop =========================================================
    Clock clock;
    int frame = 0;
    float time = 0.f;
    canvas.animate([&] {
        float dt = clock.getDelta();
        if (options.timing) {
            std::cout << "frame " << frame << " " << dt * 1000.f << " ms  flying=" << fleet.flying() << " ammo=" << me.ammo << "\n";
        }
        dt = capturing ? 1.f / 60.f : std::min(dt, 0.05f);
        time += dt;

        // --- what the player wants ---
        float ahead = 0.f, aside = 0.f;
        bool run = false;
        if (!me.over) {
            const auto held = [&](Key k) { return canvas.isKeyDown(k) ? 1.f : 0.f; };
            ahead = held(Key::W) - held(Key::S);
            aside = held(Key::D) - held(Key::A);
            run = canvas.isKeyDown(Key::LEFT_SHIFT) && ahead > 0.f;
        }
        if (options.fire) me.trigger = frame > 200;
        if (options.aim) me.scope = true;
        if (options.bot && me.over && me.sinceHurt > 3.f) restart();
        if (options.bot && !me.over) {
            // plays as a fair player might: the nearest in sight, with a hand
            // that takes its time and is never quite still
            const Drone* target = nullptr;
            float nearest = 1e9f;
            for (const auto& d : fleet.drones) {
                if (!d->flying() || d->unseen > 0.4f) continue;
                const float q = (d->position() - camera->position).length() * (d->diving ? 0.2f : 1.f);
                if (q < nearest) {
                    nearest = q;
                    target = d.get();
                }
            }
            me.trigger = me.scope = false;
            aside = std::sin(time * 0.9f) > 0.f ? 1.f : -1.f;
            ahead = std::sin(time * 0.37f) * 0.6f;
            if (target) {
                // led by as much as the hand is behind
                const Vector3 led = (target->velocity - fromPxVec3(playerBody->getLinearVelocity())) * (1.f / 15.f);
                const Vector3 to = (target->position() + led + Vector3(0.f, 0.05f, 0.f) - camera->position).normalize();
                const float yaw = std::atan2(-to.x, -to.z) - rifle.viewYaw() + 0.012f * std::sin(time * 2.3f);
                const float pitch = std::asin(std::clamp(to.y, -1.f, 1.f)) - rifle.viewPitch() + 0.012f * std::sin(time * 3.1f);
                const float offYaw = wrapPi(yaw - me.yaw), offPitch = pitch - me.pitch;
                lookYaw = offYaw * ease(15.f, dt);
                lookPitch = offPitch * ease(15.f, dt);
                const float off = std::sqrt(offYaw * offYaw + offPitch * offPitch);
                me.trigger = off < 0.05f;
                me.scope = nearest > 13.f && off < 0.3f;
            }
            if (me.ammo < 5 && !target) reload();
        }

        // --- moving ---
        PxRaycastBuffer floor;
        const bool wasGrounded = me.grounded;
        me.grounded = world.scene().raycast(playerBody->getGlobalPose().p, PxVec3(0, -1, 0), kPlayerHalf + 0.18f, floor) && floor.hasBlock;
        PxVec3 velocity = playerBody->getLinearVelocity();
        if (!me.grounded) me.fallSpeed = std::max(0.f, -velocity.y);
        const bool landed = me.grounded && !wasGrounded;
        run = run && !me.trigger && !me.scope;
        float speed = 0.f;
        me.pushed *= std::exp(-6.f * dt);
        if (me.grounded) {
            Vector3 move(-std::sin(me.yaw) * ahead + std::cos(me.yaw) * aside, 0.f, -std::cos(me.yaw) * ahead - std::sin(me.yaw) * aside);
            if (move.length() > 0.01f) {
                speed = run ? kRunSpeed : me.scope ? kAimSpeed : kWalkSpeed;
                move.setLength(speed);
            }
            // a step or two to get going and to stop
            const float grip = ease(16.f, dt);
            velocity.x += (move.x + me.pushed.x - velocity.x) * grip;
            velocity.z += (move.z + me.pushed.z - velocity.z) * grip;
            if (me.jump && !me.over) velocity.y = kJumpSpeed;
            playerBody->setLinearVelocity(velocity);
        }
        me.jump = false;

        // --- the drones, and the world ---
        const Prey prey{player->position + Vector3(0.f, 0.35f, 0.f), Vector3(velocity.x, 0.f, velocity.z), !me.over};
        if (!me.over) {
            waves.timer -= dt;
            if (waves.resting && waves.timer <= 0.f) {
                waves.begin();
                hud.banner("Wave " + std::to_string(waves.number), waves.what(), 2.6f);
                sfx.wave.play();
            }
            if (!waves.resting && !waves.coming.empty() && waves.timer <= 0.f && fleet.launch(waves.coming.back())) {
                waves.coming.pop_back();
                waves.timer = frand(0.5f, 1.3f);
            }
            if (!waves.resting && waves.coming.empty() && fleet.flying() == 0) {
                waves.resting = true;
                waves.timer = kWaveBreak;
                me.health = std::min(100.f, me.health + 30.f);
                hud.banner("Clear", "Next wave in a moment", 2.f);
                sfx.wave.play(1.f, 1.5f);
            }
        }
        fleet.update(dt, prey);
        world.step(dt);
        fleet.settle(dt);

        // --- the view ---
        if (options.yaw) {
            me.yaw = math::degToRad(*options.yaw);
            me.pitch = math::degToRad(*options.pitch);
        }
        me.yaw += lookYaw;
        me.pitch = std::clamp(me.pitch + rifle.holdAgainstClimb(lookPitch), -1.45f, 1.45f);

        me.bob += ((me.grounded && speed > 0.1f ? 1.f : 0.f) - me.bob) * ease(8.f, dt);
        me.bobPhase += dt * (run ? 10.f : 7.5f) * me.bob;

        Rifle::Hold hold;
        hold.firing = me.trigger && me.ammo > 0 && me.reload <= 0.f && !me.over;
        hold.reloading = me.reload > 0.f;
        hold.aiming = me.scope && me.reload <= 0.f && !me.over;
        hold.sprinting = run && speed > 0.1f;
        hold.look = lookYaw;
        hold.lookUp = lookPitch;
        hold.bobPhase = me.bobPhase;
        hold.bob = me.bob;
        hold.fall = landed ? me.fallSpeed : 0.f;
        lookYaw = lookPitch = 0.f;

        const auto placeCamera = [&] {
            camera->position.copy(player->position);
            camera->position.y += kEyeOffset + std::sin(me.bobPhase * 2.f) * 0.015f * me.bob * (1.f - 0.7f * rifle.aim);
            camera->rotation.set(me.pitch + rifle.viewPitch(), me.yaw + rifle.viewYaw(), rifle.viewRoll());
            camera->updateMatrixWorld(true);
        };
        placeCamera();

        // --- the rifle ---
        me.fireTimer = std::max(me.fireTimer - dt, -dt);
        if (me.reload > 0.f) {
            me.reload -= dt;
            if (me.reload <= 0.f) me.ammo = kMagSize;
        }
        if (me.trigger && rifle.ready() && me.reload <= 0.f && !me.over) {
            // the remainder is kept, so the rate does not depend on the frames
            while (me.fireTimer <= 0.f && me.ammo > 0) {
                fire();
                me.fireTimer += kFireInterval;
            }
            if (me.ammo == 0) {
                if (!me.dry) sfx.empty.play();
                me.dry = true;
                if (me.fireTimer <= 0.f) reload();
            }
        }
        if (!me.trigger) {
            me.burst = 0;
            me.dry = false;
        }
        rifle.update(dt, hold);
        placeCamera();
        {
            const float a = rifle.aim * rifle.aim * (3.f - 2.f * rifle.aim);
            const float fov = kFovHip + (kFovAim - kFovHip) * a + rifle.zoomKick() * (1.f - 0.7f * a);
            if (fov != camera->fov) {
                camera->fov = fov;
                camera->updateProjectionMatrix();
            }
        }

        // --- bolts ---
        bolts.update(dt, camera->position, [&](const Vector3& from, const Vector3& dir, float length) {
            // the player: a capsule, a little thinner than the one that walks
            const Vector3 middle = player->position;
            for (int i = 0; i <= 2; ++i) {
                const Vector3 at = from + dir * (length * 0.5f * static_cast<float>(i));
                const float y = std::clamp(at.y, middle.y - kPlayerHalf + 0.3f, middle.y + kPlayerHalf - 0.2f);
                if ((at - Vector3(middle.x, y, middle.z)).length() < 0.34f) {
                    hurt(static_cast<float>(kBoltDamage), from - dir * 5.f);
                    return true;
                }
            }
            PxRaycastBuffer hit;
            if (!world.scene().raycast(toPxVec3(from), toPxVec3(dir), length, hit) || !hit.hasBlock) return false;
            auto* mesh = meshOf(hit.block.actor);
            if (!mesh) return false;// through other drones
            const Vector3 at = fromPxVec3(hit.block.position), normal = fromPxVec3(hit.block.normal);
            fx.metalHit(at, normal, dir, 9);
            fx.holes.add(mesh, at, normal, frand(0.12f, 0.18f));
            sfx.concrete.playAt(at, 0.6f, frand(1.2f, 1.5f));
            if (auto* body = hit.block.actor->is<PxRigidDynamic>())
                PxRigidBodyExt::addForceAtPos(*body, toPxVec3(dir * 5.f), hit.block.position, PxForceMode::eIMPULSE);
            return true;
        });

        fx.update(dt, camera->position, [&](const Vector3&) { sfx.tink.play(frand(0.4f, 0.8f), frand(0.9f, 1.15f)); });

        // --- steps and health ---
        if (landed && me.fallSpeed > 2.f) {
            sfx.step.play(1.2f, frand(0.78f, 0.85f));
            me.stepTimer = 0.25f;
        }
        if (speed > 0.1f) {
            me.stepTimer -= dt;
            if (me.stepTimer <= 0.f) {
                me.left = !me.left;
                sfx.step.play(run ? 1.f : 0.6f, (me.left ? 0.96f : 1.04f) * frand(0.94f, 1.06f));
                me.stepTimer = run ? 0.31f : 0.43f;
            }
        } else {
            me.stepTimer = 0.12f;
        }
        me.sinceHurt += dt;
        if (!me.over && me.sinceHurt > kRegenDelay) me.health = std::min(100.f, me.health + kRegenRate * dt);

        // ===== render: world, then the HUD =====
        renderer->render(*scene, *camera);

        auto& sight = *hud.sight;
        sight.scoped = rifle.scoped();
        sight.aim = rifle.aim;
        sight.health = me.over ? 100.f : me.health;
        sight.yaw = me.yaw;
        sight.sway = rifle.viewPitch() * 60.f;
        const float opened = 6.f + speed * 1.1f + (me.grounded ? 0.f : 8.f) + (rifle.climb + std::abs(rifle.viewPitch())) * 70.f;
        sight.spread += (opened - sight.spread) * ease(22.f, dt);
        sight.threats.clear();
        if (!me.over) {
            const float edge = std::atan(std::tan(math::degToRad(camera->fov * 0.5f)) * camera->aspect);
            for (const auto& d : fleet.drones) {
                if (!d->flying()) continue;
                const Vector3 to = d->position() - camera->position;
                const float angle = wrapPi(me.yaw - std::atan2(-to.x, -to.z));
                if (std::abs(angle) > edge) sight.threats.push_back({angle, d->diving || d->charge > 0.f || d->burst > 0});
            }
        }
        const int drones = fleet.flying() + static_cast<int>(waves.coming.size());
        hud.render(*renderer,
                   {static_cast<int>(std::ceil(me.health)), me.ammo, me.score, me.best, waves.number, drones,
                    me.reload > 0.f ? 1.f - me.reload / kReloadTime : -1.f},
                   dt);

        ++frame;
        if (!capturing) return;
        const bool last = frame >= options.frames;
        if (last || (options.every > 0 && frame >= options.from && frame % options.every == 0)) {
            auto path = fs::path(PROJECT_FOLDER) / "aaa_caps" / options.shot;
            if (options.every > 0) {
                std::ostringstream n;
                n << path.stem().string() << "_" << std::setfill('0') << std::setw(5) << frame << path.extension().string();
                path.replace_filename(n.str());
            }
            renderer->writeFramebuffer(path);
        }
        if (last) {
            std::cout << "wave " << waves.number << "  score " << me.score << "  down " << me.down << "  health " << me.health << "  rounds " << me.rounds << "  hits " << me.told
                      << (me.over ? "  over" : "") << std::endl;
            canvas.close();
        }
    });
    lockCursor(false);
}
