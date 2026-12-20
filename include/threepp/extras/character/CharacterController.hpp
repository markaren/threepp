// Moves an upright body through a scene: walking, running, crouching and jumping, up stairs and
// slopes, sliding along walls. No physics engine needed; it collides with the meshes it is given.
//
//     auto model = HumanoidModel::create();
//     scene->add(model);
//     auto animator = HumanoidAnimator::create(*model);
//
//     CharacterController controller;
//     controller.addCollider(*level);
//     animator->setGround(controller.groundProbe());
//
//     // every frame
//     controller.update(dt, {.forward = 1.f, .run = true, .viewYaw = yaw});
//     controller.place(*model);
//     animator->update(dt, controller.motion());

#ifndef THREEPP_CHARACTERCONTROLLER_HPP
#define THREEPP_CHARACTERCONTROLLER_HPP

#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/math/Vector3.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace threepp {

    class Object3D;

    class CharacterController {

    public:
        enum class Facing {
            Movement,// turns towards where it is going
            View     // always faces along the view, and steps sideways and backwards
        };

        // Metres, seconds and radians.
        struct Settings {
            float height = 1.78f;
            float crouchedHeight = 1.42f;
            float radius = 0.27f;

            float walkSpeed = 1.45f;
            float runSpeed = 3.9f;
            float crouchSpeed = 0.95f;

            float acceleration = 13.f;
            float braking = 15.f;
            // How much the body's weight shows at speed. 0: it changes speed and direction at once,
            // like an arcade character. 1: a run builds up, stops over a couple of steps, and a fast
            // turn swings wide, since the feet can only push sideways so hard.
            float momentum = 1.f;
            // Share of the speed lost on a stair or a 30 degree slope, up or down. A walk then takes one
            // tread per step, a run two.
            float climbSlowdown = 0.42f;
            float airControl = 0.25f;// share of the acceleration while off the ground

            float turnSpeed = 9.f;// most it turns per second
            Facing facing = Facing::Movement;

            float jumpHeight = 0.85f;
            float gravity = 17.f;// more than 9.81, as games do: less floating

            float stepHeight = 0.38f;      // what it walks up without jumping
            float slopeLimit = 0.87f;      // steeper ground it slides down, about 50 degrees
        };

        struct Input {
            float forward = 0.f;// -1 to 1, along the view
            float strafe = 0.f; // -1 to 1, positive to the left
            bool run = false;
            bool jump = false;// may stay down: one jump per press
            bool crouch = false;
            float viewYaw = 0.f;// where the view looks, 0 along +Z
        };

        // What steering works on.
        struct Body {
            Vector3 velocity;
            float yaw = 0.f;
            float turning = 0.f;// radians per second
            float climb = 0.f;  // rise over run of the ground it walks on
            bool grounded = true;
            bool crouched = false;

            // Call after moving, with how far it went and the rise over run of the ground just ahead,
            // if known: it eases off before the first step.
            void measureClimb(const Vector3& moved, float dt, float ahead = 0.f);
        };

        // The speed and heading part of update() alone, for a body that something else moves, such
        // as a physics engine's own character. Leaves the vertical speed as it is.
        static void steer(Body& body, const Settings& settings, const Input& input, float dt);

        // Where steer() takes a body from `position` over the next second with this input, on open
        // ground: HumanoidAnimator's path ahead.
        [[nodiscard]] static std::vector<HumanoidAnimator::Motion::Ahead> foresee(
                Body body, const Settings& settings, const Input& input, const Vector3& position);

        CharacterController();
        explicit CharacterController(const Settings& settings);
        ~CharacterController();

        Settings settings;

        // Every mesh under `object`, where it is now, becomes ground and walls. The triangles are
        // copied: call removeCollider and addCollider again after moving it. Without `recursive` only
        // the object itself, if it is a mesh.
        void addCollider(Object3D& object, bool recursive = true);
        void removeCollider(const Object3D& object);

        void teleport(const Vector3& position, float yaw = 0.f);

        void update(float dt, const Input& input);

        // Between the feet.
        [[nodiscard]] const Vector3& position() const;
        [[nodiscard]] const Vector3& velocity() const;
        [[nodiscard]] float yaw() const;
        [[nodiscard]] bool grounded() const;
        [[nodiscard]] bool crouched() const;

        // What HumanoidAnimator::update wants to know.
        [[nodiscard]] HumanoidAnimator::Motion motion() const;

        // The colliders as HumanoidAnimator's ground. Valid for as long as the controller.
        [[nodiscard]] HumanoidAnimator::GroundProbe groundProbe() const;

        // The closest thing on the way from a to b, as a share of it: for a camera that must not go
        // through walls. 1 when the way is free.
        [[nodiscard]] float clearance(const Vector3& a, const Vector3& b, float margin = 0.2f) const;

        // Puts a node where the body is. Its parent may be moved and turned, not tilted.
        void place(Object3D& node) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_CHARACTERCONTROLLER_HPP
