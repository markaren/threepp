// Moves a body through a scene: walking, running, crouching, crawling and jumping, up stairs, slopes and
// ladders, over fences and up walls, sliding along them, and at the wheel of a car. No physics engine needed; it collides with the
// meshes it is given.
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

    class Matrix4;
    class Object3D;

    namespace industrial {
        class Ladder;
    }

    namespace vehicle {
        class DrivenBuggy;
    }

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
            float crawlingHeight = 0.76f;
            float radius = 0.27f;

            float walkSpeed = 1.45f;
            float runSpeed = 3.9f;
            float crouchSpeed = 0.95f;
            float crawlSpeed = 0.55f;// half as fast again with `run`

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

            float ladderSpeed = 0.45f;// up and down; half as fast again with `run`
        };

        struct Input {
            float forward = 0.f;// -1 to 1, along the view
            float strafe = 0.f; // -1 to 1, positive to the left
            bool run = false;
            // May stay down: one jump per press. With a fence in the way it goes over that with a hand on it, and
            // onto what is higher than a step and up to 2.35 m it climbs, if there is room to stand there.
            bool jump = false;
            bool crouch = false;
            float viewYaw = 0.f;// where the view looks, 0 along +Z
            bool use = false;   // gets into a car and out of it; may stay down: once per press
            bool crawl = false; // on hands and knees for as long as it is down, or there is no room to stand up
            bool lie = false;   // flat on the ground for as long as it is down; `strafe` rolls it over sideways
            bool roll = false;  // forward over a shoulder and up again, if there is room; may stay down: once per press
        };

        // A ladder to climb, in the scene: addLadder reads this off an industrial::Ladder.
        struct Climbable {
            Vector3 foot;           // on the floor, half way between the stiles and in line with the rungs
            float yaw = 0.f;        // the way the climber faces
            float lean = 0.f;       // from upright, the top away from the climber
            float first = 0.3f;     // from the foot along the ladder to the middle of the lowest rung
            float spacing = 0.3f;   // from there to the next one
            int rungs = 0;
            float radius = 0.0125f; // a rung's
            float width = 0.45f;    // clear, between the stiles

            // Level with the top of the last rung, with a handrail on both sides to walk between.
            struct Landing {
                float gap = 0.2f;// from the rungs to its edge
                float railOffset = 0.34f, railRadius = 0.02f, railHeight = 1.1f;
            };
            std::optional<Landing> landing;// without one it leads nowhere: up, and down again

            // A ladder that stands at `world`.
            [[nodiscard]] static Climbable of(const industrial::Ladder& ladder, const Matrix4& world);
        };

        // What steering works on.
        struct Body {
            Vector3 velocity;
            float yaw = 0.f;
            float turning = 0.f;// radians per second
            float climb = 0.f;  // rise over run of the ground it walks on
            bool grounded = true;
            bool crouched = false;
            bool crawling = false;
            float round = 0.f;// 0 to 1: it is turning round, which takes it a few steps

            // Call after moving, with how far it went and the rise over run of the ground just ahead,
            // if known: it eases off before the first step.
            void measureClimb(const Vector3& moved, float dt, float ahead = 0.f);
        };

        // The speed and heading part of update() alone, for a body that something else moves, such
        // as a physics engine's own character. Leaves the vertical speed as it is.
        static void steer(Body& body, const Settings& settings, const Input& input, float dt);

        // How fast an input turns the way it goes, radians per second: a bend that is being steered.
        struct Bend {
            float view = 0.f, stick = 0.f;
            void follow(const Input& from, const Input& to, float dt);
        };

        // Where steer() takes a body from `position` over the next second with this input, on open
        // ground: HumanoidAnimator's path ahead. A bend goes on for a while, or the feet would be put
        // down for the way it went before.
        [[nodiscard]] static std::vector<HumanoidAnimator::Motion::Ahead> foresee(
                Body body, const Settings& settings, const Input& input, const Vector3& position, const Bend& bend);
        [[nodiscard]] static std::vector<HumanoidAnimator::Motion::Ahead> foresee(
                Body body, const Settings& settings, const Input& input, const Vector3& position) {
            return foresee(body, settings, input, position, Bend{});
        }

        // The ladders of update() alone, for a body that something else moves. Every step starts with its
        // update(), which says who moves the body.
        class Climber {

        public:
            enum class Step {
                Free,    // no ladder: steer() it
                Approach,// steered already, to where a climb starts: move it
                Climb,   // on a ladder, and moved already: put it at `position`, whatever is in the way
                LetGo    // the same, and then move it with its velocity, which goes up and away
            };

            Climber();
            ~Climber();
            Climber(Climber&&) noexcept;
            Climber& operator=(Climber&&) noexcept;

            // For a body of the height that `settings` has. `source` is what remove() and passing() know it by.
            bool add(const Climbable& ladder, const Settings& settings, const Object3D* source = nullptr);
            void remove(const Object3D& source);

            Step update(Body& body, Vector3& position, const Settings& settings, const Input& input, float dt);
            void reset();// it is somewhere else now

            [[nodiscard]] bool climbing() const;
            // The source of the ladder that it is on, on its way to, or has just left and still stands by. Its
            // colliders must not keep a body off that is as wide as there is room between the handrails.
            [[nodiscard]] const Object3D* passing(const Vector3& position) const;

            // What the animator wants to know of a climb or the way to one. False when there is neither.
            bool describe(HumanoidAnimator::Motion& motion, const Body& body, const Settings& settings) const;

        private:
            struct Impl;
            std::unique_ptr<Impl> pimpl_;
        };

        CharacterController();
        explicit CharacterController(const Settings& settings);
        ~CharacterController();

        Settings settings;

        // Every mesh under `object`, where it is now, becomes ground and walls. The triangles are
        // copied: call removeCollider and addCollider again after moving it. Without `recursive` only
        // the object itself, if it is a mesh.
        void addCollider(Object3D& object, bool recursive = true);
        void removeCollider(const Object3D& object);

        // One to climb, where it is now. Walked up to, at its foot or on its landing, the body takes hold
        // of it; then `forward` is up and back is down, except that what was held to get on goes on the way
        // it went until it is let go. Jumping lets go of the ladder. False if there is no climbing it: too few rungs.
        // It is not a wall for that: see addCollider.
        bool addLadder(industrial::Ladder& ladder);
        bool addLadder(const Climbable& ladder);
        void removeLadder(const industrial::Ladder& ladder);

        // One to drive. With `use` within reach of it, while it stands still, the body walks round to the
        // driver's side and gets in. Then `forward` is the throttle, and back the brakes and after them the
        // reverse gear, `strafe` turns the steering wheel and `jump` is the handbrake. `use` again stops the car
        // and gets out, if there is room to stand beside it. `run` hurries it in and out. Outside, the car is in
        // the body's way. It has to outlast this, or be removed.
        void addVehicle(vehicle::DrivenBuggy& vehicle);
        void removeVehicle(const vehicle::DrivenBuggy& vehicle);
        // At its wheel at once, wherever the body is now.
        void takeWheel(vehicle::DrivenBuggy& vehicle);

        // Also gets it off a ladder, out of a car and up from the floor.
        void teleport(const Vector3& position, float yaw = 0.f);

        void update(float dt, const Input& input);

        // Between the feet.
        [[nodiscard]] const Vector3& position() const;
        [[nodiscard]] const Vector3& velocity() const;
        [[nodiscard]] float yaw() const;
        [[nodiscard]] bool grounded() const;
        [[nodiscard]] bool crouched() const;
        [[nodiscard]] bool crawling() const;// or on its way down or up
        [[nodiscard]] bool climbing() const;// on a ladder; that counts as grounded
        [[nodiscard]] bool vaulting() const;  // over a fence
        [[nodiscard]] bool scrambling() const;// up onto something
        [[nodiscard]] bool tumbling() const;  // over a shoulder; all three count as grounded
        [[nodiscard]] bool lying() const;     // on the ground, or on its way down from hands and knees or up to them
        [[nodiscard]] bool driving() const; // at the wheel, where the input goes to the car
        // The car it is in or gets into, or null; and the one that `use` would take it to from here.
        [[nodiscard]] vehicle::DrivenBuggy* vehicle() const;
        [[nodiscard]] vehicle::DrivenBuggy* vehicleInReach() const;

        // What HumanoidAnimator::update wants to know.
        [[nodiscard]] HumanoidAnimator::Motion motion() const;

        // The colliders as HumanoidAnimator's ground. Valid for as long as the controller.
        [[nodiscard]] HumanoidAnimator::GroundProbe groundProbe() const;

        // The closest thing on the way from a to b, as a share of it: for a camera that must not go
        // through walls. 1 when the way is free.
        [[nodiscard]] float clearance(const Vector3& a, const Vector3& b, float margin = 0.2f) const;

        // Puts a node where the body is. In a car it leans with that; on foot it is upright.
        void place(Object3D& node) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif//THREEPP_CHARACTERCONTROLLER_HPP
