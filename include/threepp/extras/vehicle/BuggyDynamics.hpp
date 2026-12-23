// How the buggy moves: a body on four sprung wheels, with tyres that grip and slide, drive to all four and a
// driver's hands on the wheel. It knows the ground by the rays it casts, whoever answers them: BuggyDrive asks
// the triangles of a scene, BuggyPhysics a PhysxWorld, and both leave everything else to this.
//
// Frames are the car's: x to the left, y up, z ahead, the origin on the ground under its middle.

#ifndef THREEPP_BUGGYDYNAMICS_HPP
#define THREEPP_BUGGYDYNAMICS_HPP

#include "threepp/extras/vehicle/Buggy.hpp"
#include "threepp/math/Quaternion.hpp"

#include <array>
#include <functional>
#include <optional>
#include <vector>

namespace threepp::vehicle {

    struct BuggyInput {
        // 1 is full throttle. Below 0 it brakes, and once it stands it backs away.
        float throttle = 0.f;
        float steer = 0.f;// 1 is all the way to the left
        bool handbrake = false;
    };

    class BuggyDynamics {

    public:
        struct Settings {
            float power = 65.f;    // kW
            float pull = 4.f;      // m/s2 that full throttle speeds it up by, as long as the power lasts
            float topSpeed = 28.f; // m/s
            float grip = 1.15f;    // of the tyres, on ground that has none of its own
            float ride = 1.2f;     // Hz that the body rises and falls at on its springs: lower is softer
            float damping = 1.f;   // a share of what suits it
            float antiRoll = 1.f;  // likewise
            float rearDrive = 0.6f;// the rear wheels' share of the drive
            // How much the car helps, 0 to 1: holds its tail, eases off the gas in a bend and lands a jump on four
            // wheels. The steering wheel it leaves alone.
            float help = 0.6f;
            float gravity = 9.81f;
        };

        struct Hit {
            float distance = 0.f;
            Vector3 normal{0.f, 1.f, 0.f};
            float grip = 1.f;                 // of the ground there: ice 0.1, gravel 0.7
            Vector3 velocity{0.f, 0.f, 0.f};  // of the ground there
            void* body = nullptr;             // whatever the one who answers wants to know it by
        };
        using Ray = std::function<std::optional<Hit>(const Vector3& from, const Vector3& way, float distance)>;

        // The place nearest to a ball's centre, if it is within `radius`.
        struct Touch {
            Vector3 point;
            float distance = 0.f;
        };
        using Near = std::function<std::optional<Touch>(const Vector3& centre, float radius)>;

        struct Body {
            Vector3 position;     // of the origin
            Quaternion rotation{};
            Vector3 velocity;     // of the centre of mass
            Vector3 spin;         // radians per second, in world axes
        };

        struct Wheel {
            float lift = 0.f, steer = 0.f, spin = 0.f;
            float speed = 0.f; // radians per second
            float load = 0.f;  // N, on the ground
            float slide = 0.f; // m/s of the tread over the ground
            bool grounded = false;
            Vector3 contact, normal{0.f, 1.f, 0.f};// in the world
            Vector3 push;      // N s, what the ground got since the last step() began
            void* body = nullptr;
        };

        Settings settings;
        Body body;

        BuggyDynamics();
        explicit BuggyDynamics(const Settings& settings);

        // Metres that a wheel rolls on. Its lugs bite into the ground before the tyre gives, and with what the car
        // weighs on it, it stands Buggy::hubHeight up.
        static constexpr float rollingRadius = 0.4025f;
        // Where the centre of mass is, and the moments of inertia about it.
        static constexpr float massHeight = 0.52f, massAhead = 0.02f;
        [[nodiscard]] static Vector3 inertia();

        // Moves on by dt, in steps of its own. `near` tells the body what it runs into; without it only the
        // wheels meet anything.
        void step(float dt, const BuggyInput& input, const Ray& ray, const Near& near = {});

        // Stands still at `position`, with its nose towards +z turned by `heading`: there, or on the ground that
        // its wheels find from a little above.
        void place(const Vector3& position, float heading);
        void place(const Vector3& position, float heading, const Ray& ray);

        // Balls that stand in for the body and the sides of the wheels where it is likely to touch something.
        struct Ball {
            Vector3 centre;
            float radius;
        };
        [[nodiscard]] static const std::vector<Ball>& balls();

        [[nodiscard]] const std::array<Wheel, 4>& wheels() const { return wheels_; }
        // What to steer with to drive through `place`, for a driver who follows a way: aim at a point of it as
        // far ahead as the car goes in half a second and a few metres.
        [[nodiscard]] float steerTo(const Vector3& place) const;
        // What the car is to look like.
        [[nodiscard]] Buggy::Pose pose() const;

        // m/s along its nose, over the ground.
        [[nodiscard]] float speed() const { return speed_; }
        // 0 to 1 of what the engine turns at most.
        [[nodiscard]] float revs() const { return revs_; }
        [[nodiscard]] float throttle() const { return throttle_; }
        [[nodiscard]] float brake() const { return brake_; }
        // What a driver feels, m/s2 in the car's axes and without gravity, eased.
        [[nodiscard]] const Vector3& acceleration() const { return felt_; }
        [[nodiscard]] int wheelsOnGround() const;

    private:
        static constexpr int kRows = 2, kRays = 7;

        struct Ground {
            float height = 0.f;// over the hub, along the car's y
            float eased = 0.f; // y of the point, in the world
            Vector3 normal{0.f, 1.f, 0.f};
            float grip = 1.f;
            Vector3 velocity;
            void* body = nullptr;
            bool hit = false;
        };
        struct Corner {
            float rate = 0.f;       // of the lift
            Vector3 bristle;        // how far the tread is bent: along x, across y
            float held = 0.f;       // seconds since it was last on the ground
            std::array<std::array<Ground, kRays>, kRows> ground;
            bool known = false;
        };

        std::array<Wheel, 4> wheels_;
        std::array<Corner, 4> corners_;
        float throttle_ = 0.f, brake_ = 0.f, turned_ = 0.f, steer_ = 0.f, steering_ = 0.f;
        float behind_ = 0.f, going_ = 0.f;// m/s: what it is slower by than the foot has asked for, and what it went
        float speed_ = 0.f, revs_ = 0.f, aloft_ = 0.f;
        bool reverse_ = false;
        int tick_ = 0;
        Vector3 felt_, carried_;// by the ground, where that moves

        [[nodiscard]] float mostSteer(float speed) const;
        void drive(float dt, const BuggyInput& input);
        void probe(int i, float dt, const Ray& ray);
        void advance(float dt, bool handbrake);
        void collide(const Near& near);
    };

}// namespace threepp::vehicle

#endif//THREEPP_BUGGYDYNAMICS_HPP
