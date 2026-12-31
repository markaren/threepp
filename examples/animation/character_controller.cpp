// A character to walk around with: threepp's own android, a capsule that collides with the scene's
// meshes, and a gait that puts every foot on the actual ground.

#include "renderer_factory.hpp"

#include "character_course.hpp"

#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/input/KeyFromName.hpp"
#include "threepp/threepp.hpp"
#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <cmath>
#include <iostream>
#include <utility>

using namespace threepp;

namespace {

    constexpr std::pair<Key, const char*> kGestures[] = {
            {Key::NUM_1, "wave"}, {Key::NUM_2, "point"}, {Key::NUM_3, "beckon"}, {Key::NUM_4, "thumbs up"}, {Key::NUM_5, "clap"},
            {Key::NUM_6, "cheer"}, {Key::NUM_7, "shrug"}, {Key::NUM_8, "bow"}, {Key::NUM_9, "salute"}, {Key::NUM_0, "dance"},
            {Key::T, "talk"}, {Key::H, "hands on hips"}, {Key::X, "cross arms"}, {Key::Q, "think"}, {Key::K, "kneel"},
            {Key::P, "pick up"}, {Key::Y, "stretch"}, {Key::N, "nod"}, {Key::M, "shake head"}};

}// namespace

int main() {

    Canvas canvas("Character controller", {{"aa", 4}});
    auto renderer = createRenderer(canvas);
    renderer->shadowMap().enabled = true;
    renderer->toneMapping = ToneMapping::ACESFilmic;

    Scene scene;
    scene.background = Color(0xbfd1df);

    scene.add(HemisphereLight::create(0xdfeaf2, 0x8a8378, 1.1f));
    auto sun = DirectionalLight::create(0xfff1dc, 2.8f);
    sun->castShadow = true;
    sun->shadow->mapSize.set(2048, 2048);
    auto* shadowCamera = sun->shadow->camera->as<OrthographicCamera>();
    shadowCamera->left = shadowCamera->bottom = -9.f;
    shadowCamera->right = shadowCamera->top = 9.f;
    shadowCamera->updateProjectionMatrix();
    scene.add(sun);

    auto course = createCharacterCourse();
    scene.add(course.scene);

    auto model = HumanoidModel::create();
    scene.add(model);
    sun->setTarget(*model);

#ifdef THREEPP_WITH_VULKAN
    // Vulkan samples every emissive mesh as a lamp. His eyes and chest light add nothing to
    // daylight, and would cost a shadow ray at every pixel within reach of them.
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get())) {
        model->traverseType<Mesh>([&](Mesh& mesh) {
            if (mesh.material()->name == "glow") vk->setEmissiveCastsLight(mesh, false);
        });
    }
#endif

    CharacterController controller;
    controller.addCollider(*course.scene);
    for (const auto& ladder : course.ladders) controller.addLadder(*ladder);
    controller.teleport({0.f, 0.f, 0.f});

    auto animator = HumanoidAnimator::create(*model);
    animator->setGround(controller.groundProbe());

    PerspectiveCamera camera(50, canvas.aspect(), 0.05f, 200.f);
    camera.position.set(-1.6f, 2.1f, -4.2f);
    OrbitControls orbit(camera, canvas);
    orbit.enablePan = false;
    orbit.enableKeys = false;
    orbit.minDistance = 1.5f;
    orbit.maxDistance = 12.f;
    orbit.maxPolarAngle = 0.53f * math::PI;
    orbit.target.set(0.f, 1.2f, 0.f);

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });
    auto facing = CharacterController::Facing::Movement;
    bool toBench = false;// on its way there to sit down
    bool crawls = false, lies = false;
    canvas.onKeyPressed([&](KeyEvent e) {
        if (e.key == Key::F) {// face the view, and step sideways, or turn to where it walks
            facing = facing == CharacterController::Facing::View ? CharacterController::Facing::Movement
                                                                 : CharacterController::Facing::View;
        }
        if (e.key == Key::R) {
            controller.teleport({0.f, 0.f, 0.f});
            crawls = lies = false;
        }
        // down there it stays until the same key or a jump
        if (e.key == Key::Z || e.key == Key::V || e.key == Key::SPACE) {
            crawls = e.key == Key::Z && (!crawls || lies);
            lies = e.key == Key::V && !lies;
            toBench = false;
        }
        if (e.key == Key::B) {
            toBench = animator->playing() != "sit" && !toBench;
            animator->stop();
        }
        for (const auto& [key, name] : kGestures) {
            if (e.key != key) continue;
            // the same key ends the ones that go on
            if (animator->playing() == name) animator->stop();
            else animator->play(*HumanoidGesture::named(name));
        }
    });

    std::cout << "WASD walk, SHIFT run, SPACE jump, C crouch, F strafe mode, R back to the start\n"
                 "SPACE in front of a fence: over it with a hand on top; in front of a block: up onto it\n"
                 "Z crawl, V lie down and A or D to roll over sideways, G roll forward over a shoulder\n"
                 "Walk to a ladder to climb it: W up, S down, SPACE lets go\n"
                 "Drag to look around, scroll to zoom\n"
                 "B sit on the bench";
    for (const auto& [key, name] : kGestures) std::cout << ", " << keyName(key) << " " << name;
    std::cout << "\n";

    const auto held = [&](Key key) { return canvas.isKeyDown(key) ? 1.f : 0.f; };

    // Steps of an even length. The screen shows the frames evenly, but the time measured from one to
    // the next is not even when the renderer waits for the screen: 13, 13, 24 ms at 60 Hz on Vulkan.
    Clock clock;
    float dt = 1.f / 60;
    canvas.animate([&] {
        dt += 0.1f * (std::min(clock.getDelta(), 0.1f) - dt);

        Vector3 view = orbit.target - camera.position;
        CharacterController::Input input;
        input.forward = held(Key::W) - held(Key::S);
        input.strafe = held(Key::A) - held(Key::D);
        input.run = canvas.isKeyDown(Key::LEFT_SHIFT);
        input.jump = canvas.isKeyDown(Key::SPACE);
        input.crouch = canvas.isKeyDown(Key::C);
        input.crawl = crawls;
        input.lie = lies;
        input.roll = canvas.isKeyDown(Key::G);
        input.viewYaw = std::atan2(view.x, view.z);
        controller.settings.facing = facing;

        if (input.forward != 0.f || input.strafe != 0.f || input.jump) toBench = false;
        if (toBench) {
            // Walk there, turn round over the last step, and sit down.
            const Vector3 way = kBenchPlace - controller.position();
            const float far = std::hypot(way.x, way.z);
            const float turn = std::abs(std::remainder(controller.yaw() - kBenchYaw, math::TWO_PI));
            if (far < 0.04f && turn < 0.05f) {
                toBench = false;
                animator->play(HumanoidGesture::sit());
            } else {
                if (far < 0.7f) controller.settings.facing = CharacterController::Facing::View;
                input.viewYaw = kBenchYaw;
                const float pace = std::min(1.f, 2.2f * far) / std::max(far, 1e-3f);
                input.forward = pace * (way.x * std::sin(kBenchYaw) + way.z * std::cos(kBenchYaw));
                input.strafe = pace * (way.x * std::cos(kBenchYaw) - way.z * std::sin(kBenchYaw));
                input.run = false;
            }
        }

        controller.update(dt, input);
        controller.place(*model);
        animator->update(dt, controller.motion());

        // the camera keeps its place relative to the character
        const Vector3 chest = controller.position() + Vector3(0.f, 1.2f, 0.f);
        const Vector3 step = (chest - orbit.target) * (1.f - std::exp(-12.f * dt));
        orbit.target += step;
        camera.position += step;
        orbit.update();
        sun->position.copy(controller.position() + Vector3(4.f, 9.f, -3.f));

        renderer->render(scene, camera);
    });
}
