// The way over a fence with one hand on it, up onto something as high as a wall, or over one's own shoulder:
// from running, walking or standing to being on one's feet again. Planned once, when it begins; the pose is a
// function of the time since then. So a hand or a foot that holds cannot slip.
//
// CharacterController moves the body along ObstacleRoute, HumanoidAnimator fits it to ObstacleMoves.

#ifndef THREEPP_OBSTACLEROUTE_HPP
#define THREEPP_OBSTACLEROUTE_HPP

#include "HeldPose.hpp"
#include "Track.hpp"

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace threepp::character {

    // Where the body goes.
    class ObstacleRoute {

    public:
        enum class Kind {
            Vault,// over it
            Climb,// up onto it
            Roll  // there is nothing: over a shoulder on the ground, and up again
        };
        struct Obstacle {
            Kind kind = Kind::Vault;
            Vector3 start;    // where the body stands or passes when it begins, on the ground
            float yaw = 0.f;  // the way over it
            float speed = 0.f;// at the start, that way
            // in the scene's lengths, from the start
            float front = 0.f; // to its near side
            float thick = 0.f; // from there to its far side
            float height = 0.f;
            float beyond = 0.f;// height of the ground it comes down on
            // the top's height where a left and a right hand would take hold; for a vault one will do
            std::array<std::optional<float>, 2> hold;
        };

        // The furthest to the side a vaulting hand is, for a body of the usual size.
        static constexpr float kHold = 0.43f;
        // Lowest and highest to vault, highest to climb.
        static constexpr float kLowest = 0.55f, kVault = 1.25f, kClimb = 2.35f;

        // For a body `size` times the usual one.
        ObstacleRoute(const Obstacle& obstacle, float size);

        [[nodiscard]] const Obstacle& obstacle() const { return obstacle_; }
        [[nodiscard]] float size() const { return size_; }
        [[nodiscard]] float length() const { return end_; }// seconds

        // Where a body of the usual shape has its place on the ground, or would have it: under its hips by the
        // length of its legs.
        [[nodiscard]] Vector3 place(float t) const;

        // How far before a fence it is best to begin at a speed, and in front of a wall.
        [[nodiscard]] static float runUp(float speed, float size);
        static constexpr float kStand = 0.40f;

    private:
        friend class ObstacleMoves;

        Obstacle obstacle_;
        float size_, end_ = 0.f;
        Quat turn_;

        // in lengths of the usual body, seconds; from the start, x left, y up, z ahead
        float front_, middle_, back_, height_, beyond_;
        Track<Vector3> hips_;
        // the vault: the feet leave the ground, the hips are over it, at their highest, and the first foot is down
        float leaves_ = 0.f, over_ = 0.f, highest_ = 0.f, lands_ = 0.f;
        // the climb: hands on it, hanging, chest over the edge, on straight arms, the first foot on top and the second
        float grasps_ = 0.f, hangs_ = 0.f, chest_ = 0.f, props_ = 0.f, first_ = 0.f, second_ = 0.f;
        bool high_ = false;

        // the roll: hands down and off again, shoulders down, sitting, the first foot down; and how the trunk turns, degrees
        float hands_ = 0.f, offs_ = 0.f, shoulders_ = 0.f, sits_ = 0.f, foot_ = 0.f;
        Track<Vector3> pelvisTurns_, chestTurns_, headTurns_;

        void vault();
        void climb();
        void roll();
    };

    // What its limbs do on the way.
    class ObstacleMoves {

    public:
        ObstacleMoves(std::shared_ptr<const ObstacleRoute> route, const HeldBody& body, const std::array<HeldStand, 2>& stands);

        [[nodiscard]] HeldPose at(float t) const;
        [[nodiscard]] const ObstacleRoute& route() const { return *route_; }

        // The foot that came down last before a vault or a roll ends.
        [[nodiscard]] int leads() const { return mirrored_ ? 0 : 1; }

    private:
        struct Contact {
            float from = 0.f, to = 0.f;
            Vector3 base;
            float yaw = 0.f;
        };
        struct Leg {
            std::vector<Contact> contacts;
            Track<Vector3> air; // the ankle, where nothing holds it
            Track<float> pitch; // of a foot that holds, degrees, toes up
            Track<float> stretch;// of one that does not: how far its toes point down from square to the shin
            Track<float> splay;  // how far outwards from straight ahead of the pelvis its knee points, degrees
        };
        struct Arm {
            Track<Vector3> wrist, fingers, palm, elbow;
            Track<float> come, turned, raise, reach, curl;
            float from = 0.f, to = 0.f;// it holds
            // presses with its knuckles there, by so much; the fingers then point that way
            Track<float> press;
            Vector3 knuckles, ahead, down;
            float thick = 0.036f;
        };

        std::shared_ptr<const ObstacleRoute> route_;
        HeldBody body_;// in lengths of the usual one
        bool mirrored_ = false;
        // of the one whose left hand is on the fence; everything the other way round if mirrored
        Track<Vector3> pelvis_, chest_, head_;
        std::array<Leg, 2> leg_;
        std::array<Arm, 2> arm_;

        void vault(std::array<HeldStand, 2> stands);
        void climb(const std::array<HeldStand, 2>& stands);
        void roll(std::array<HeldStand, 2> stands);

        [[nodiscard]] Vector3 ankle(const Contact& c, float pitch) const;
        [[nodiscard]] HeldPose::Foot foot(int i, float t, const Vector3& hips, const Quat& pelvis) const;
        // How far a foot has to give way for the ground and the wall.
        [[nodiscard]] Vector3 giveWay(const Vector3& ankle, const Quat& turn) const;
        [[nodiscard]] Vector3 hipAt(int i, float t) const;
        [[nodiscard]] Vector3 shoulderAt(int i, float t) const;

        // Goes through the air to the next contact or for good: where the ankle is at times between.
        void swing(int i, const std::vector<std::pair<float, Vector3>>& keys, float from, float to);

        // A leg as its joints are bent, degrees: the thigh forward and out from the pelvis and turned outwards, the
        // knee. Gives back where the ankle is, and has the knee point that way then.
        struct Bent {
            float t = 0.f, forward = 0.f, out = 0.f, turned = 0.f, knee = 0.f;
        };
        std::pair<float, Vector3> bent(int i, const Bent& b);
    };

}// namespace threepp::character

#endif//THREEPP_OBSTACLEROUTE_HPP
