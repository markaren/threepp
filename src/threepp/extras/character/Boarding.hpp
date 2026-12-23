// The cars of a CharacterController: the way round one to its driver's side, into the seat, at the wheel, and
// out again.

#ifndef THREEPP_BOARDING_HPP
#define THREEPP_BOARDING_HPP

#include "SeatRoute.hpp"

#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/vehicle/DrivenBuggy.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace threepp::character {

    class Boarding {

    public:
        using Body = CharacterController::Body;
        using Input = CharacterController::Input;
        using Settings = CharacterController::Settings;

        enum class Step {
            Free,    // it has nothing to do with a car
            Approach,// steered already, to where it gets in: move it
            Aboard   // it goes with the car
        };

        // What the way out has to be clear of: the ground at a place beside the car, if the body has room on it.
        using Room = std::function<std::optional<Vector3>(const Vector3& place)>;

        void add(vehicle::DrivenBuggy& car);
        void remove(const vehicle::DrivenBuggy& car);
        [[nodiscard]] const std::vector<vehicle::DrivenBuggy*>& cars() const { return cars_; }

        // At its wheel at once.
        void take(vehicle::DrivenBuggy& car, const Settings& settings);
        void reset();

        // Aboard, `position` and the body are where locate() puts them.
        Step update(Body& body, Vector3& position, const Settings& settings, const Input& input, float dt, const Room& room);

        [[nodiscard]] bool aboard() const { return on_ >= On::In; }
        [[nodiscard]] bool driving() const { return on_ == On::Wheel; }
        // The one it is in, or on its way into.
        [[nodiscard]] vehicle::DrivenBuggy* car() const { return on_ == On::Ground ? nullptr : car_; }
        // The one it would get into from here.
        [[nodiscard]] vehicle::DrivenBuggy* inReach(const Vector3& position) const;

        // The one it is about to get into, or has just got out of, when it stands at the door. That must not keep the
        // body off: on a slope the roof hangs over it.
        [[nodiscard]] const vehicle::DrivenBuggy* atDoor(const Vector3& position) const;

        // Where the body is while it is aboard, with the car where it is now.
        void locate(Body& body, Vector3& position) const;
        [[nodiscard]] Quat facing() const;

        // What the animator wants to know. False when there is no car about.
        bool describe(HumanoidAnimator::Motion& motion, const Body& body, const Settings& settings) const;

    private:
        enum class On {
            Ground,
            Approach,
            In,
            Wheel,
            Stopping,// to get out
            Out
        };

        struct Place {
            Vector3 position;
            Quat turn;
            [[nodiscard]] Vector3 toScene(const Vector3& p) const { return position + turn * p; }
            [[nodiscard]] Vector3 fromScene(const Vector3& p) const { return turn.inverse() * (p - position); }
        };

        std::vector<vehicle::DrivenBuggy*> cars_;
        vehicle::DrivenBuggy* car_ = nullptr;
        const vehicle::DrivenBuggy* left_ = nullptr;// it still stands where it got out of this one
        std::shared_ptr<const SeatRoute> route_;
        On on_ = On::Ground;
        float along_ = 0.f;
        Follower<float> rate_;
        Vector3 beside_;// see HumanoidAnimator::Motion::Ride
        float besideYaw_ = 0.f;
        bool held_ = false;                  // `use`, in the last step
        bool pushed_ = false;                // a way to go, ever since the last `use`
        float stuck_ = 0.f, parked_ = 0.f;   // seconds
        Vector3 lastPosition_;

        [[nodiscard]] static Place placeOf(const vehicle::DrivenBuggy& car);
        [[nodiscard]] static bool boardable(const vehicle::DrivenBuggy& car);
        [[nodiscard]] SeatRoute::Ground ground(const Place& at) const;
        void approach(Body& body, const Vector3& position, const Settings& settings, const Input& input, float dt) const;
        void choose(vehicle::DrivenBuggy& car, const Settings& settings);
        [[nodiscard]] bool findWayOut(const Room& room);
        [[nodiscard]] bool otherwise(const Input& input);// it wants to go somewhere after all
    };

}// namespace threepp::character

#endif//THREEPP_BOARDING_HPP
