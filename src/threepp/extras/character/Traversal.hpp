// What CharacterController does with a jump that has something in its way: over a fence with one hand on it, or up
// onto what is too high to jump on; and the roll over a shoulder, which has nothing in its way. It looks at the colliders, so nothing has to be marked.

#ifndef THREEPP_TRAVERSAL_HPP
#define THREEPP_TRAVERSAL_HPP

#include "ObstacleRoute.hpp"

#include "threepp/extras/character/CharacterController.hpp"

#include <functional>

namespace threepp::character {

    class Traversal {

    public:
        using Body = CharacterController::Body;
        using Settings = CharacterController::Settings;
        using Input = CharacterController::Input;

        // The colliders.
        struct World {
            // the surface below a place, and how far away one is in a direction
            std::function<std::optional<HumanoidAnimator::Ground>(const Vector3& from, float distance)> below;
            std::function<std::optional<float>(const Vector3& from, const Vector3& direction, float distance)> hit;
            std::function<bool(const Vector3& centre, float radius)> free;
            // the ground at a place, if a body can stand there
            std::function<std::optional<Vector3>(const Vector3& place)> room;
        };

        enum class Step {
            Free,    // nothing in the way
            Approach,// steered already, to where it begins: move it
            Over     // on the way over, and moved already
        };

        // `jump` and `roll`: just pressed.
        Step update(Body& body, Vector3& position, const Settings& settings, const Input& input, bool jump, bool roll, float dt, const World& world);
        void reset();

        [[nodiscard]] bool over() const { return route_ != nullptr; }
        [[nodiscard]] bool vaults() const { return over() && route_->obstacle().kind == Kind::Vault; }
        [[nodiscard]] bool climbs() const { return over() && route_->obstacle().kind == Kind::Climb; }
        [[nodiscard]] bool rolls() const { return over() && route_->obstacle().kind == Kind::Roll; }

        // What the animator wants to know. False when there is nothing to tell.
        bool describe(HumanoidAnimator::Motion& motion, const Body& body, const Settings& settings) const;

    private:
        using Kind = ObstacleRoute::Kind;

        std::shared_ptr<const ObstacleRoute> route_;
        float along_ = 0.f;// seconds
        Follower<float> offYaw_;

        struct Aim {
            bool vault = true;
            Vector3 place;// a vault: on the near side of the fence; a climb: where it begins
            float yaw = 0.f;
        };
        std::optional<Aim> aim_;
        float tries_ = 0.f;// seconds since the jump

        using Obstacle = ObstacleRoute::Obstacle;
        static std::optional<Obstacle> find(const Body& body, const Vector3& position, const Settings& settings, const Vector3& way, float reach, const World& world);
        bool tumble(Body& body, const Vector3& position, const Vector3& way, const Settings& settings, const World& world);
        bool begin(Body& body, const Vector3& position, const Obstacle& obstacle, const Settings& settings, const World& world);
    };

}// namespace threepp::character

#endif//THREEPP_TRAVERSAL_HPP
