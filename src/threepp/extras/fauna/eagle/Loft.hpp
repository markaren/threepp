// The two poses of head, neck and trunk, and the feathers that stand off them.
//
// In metres: z forward, y up, x to the bird's left; the perched one has y = 0 where its toes grip.

#ifndef THREEPP_FAUNA_EAGLE_LOFT_HPP
#define THREEPP_FAUNA_EAGLE_LOFT_HPP

#include "Feathers.hpp"
#include "Shape.hpp"

#include <memory>
#include <vector>

namespace threepp::fauna::eagle {

    // Bends the sculpture, which is on a straight spine: the head as one piece, the rest along the spine of the pose.
    class Loft {
    public:
        enum class Pose {
            Perched,
            Flying
        };
        // The perched one is the measure of the other.
        Loft(std::shared_ptr<const Shape> shape, Pose pose);

        [[nodiscard]] const Shape& shape() const { return *shape_; }
        [[nodiscard]] const std::vector<float>& keys() const { return keys_; }// how far along the spine each of its twelve places is
        [[nodiscard]] float length() const { return keys_.back(); }
        [[nodiscard]] float eyes() const { return keys_[2]; }

        [[nodiscard]] Vector3 centre(float s) const { return read(places_, s); }
        [[nodiscard]] Vector3 radii(float s) const { return read(radii_, s); }// to the side, up, down
        struct Frame {
            Vector3 side, up, ahead;
        };
        [[nodiscard]] Frame frame(float s) const;
        [[nodiscard]] const Frame& headFrame() const { return head_; }
        [[nodiscard]] const Vector3& headAt() const { return headAt_; }
        [[nodiscard]] Vector3 fromHead(const Vector3& p) const { return headAt_ + head_.side * p.x + head_.up * p.y + head_.ahead * p.z; }

        // A place on the sculpture (mm).
        [[nodiscard]] Vector3 place(const Vector3& p) const;
        // The place on it at `s` along this spine and that angle round it, 0 to the left and a quarter turn up.
        [[nodiscard]] Vector3 onShape(float s, float angle) const;
        [[nodiscard]] Vector3 point(float s, float angle) const { return place(onShape(s, angle)); }
        [[nodiscard]] Vector3 normal(float s, float angle) const;
        [[nodiscard]] float girth(float s) const;

    private:
        struct Rest;// the sculpture's own spine
        std::shared_ptr<const Shape> shape_;
        std::shared_ptr<const Rest> rest_;
        std::vector<float> keys_;
        std::vector<Vector3> places_, ways_, radii_;
        Frame head_;
        Vector3 headAt_;

        [[nodiscard]] Vector3 read(const std::vector<Vector3>& table, float s) const;
        void lay(Pose pose);
    };

    // The colour of its coat by the place along the perched spine and the angle round it.
    class Tint {
    public:
        explicit Tint(const Loft& perched);
        [[nodiscard]] Vector3 operator()(float s, float angle) const;
        [[nodiscard]] Vector3 mottled(float s, float angle, const Vector3& p) const;

    private:
        float length_;
        Smooth<3> below_, above_;
    };

    // How large and how close its small feathers are along the perched spine.
    struct Coat {
        float down, across;// mm apart
        float length, width;// mm
        float lift;
    };
    class CoatPlan {
    public:
        explicit CoatPlan(const Loft& perched);
        [[nodiscard]] Coat operator()(float s) const;

    private:
        Smooth<5> f_;
    };

    // How far the bare yellow skin of bill and mouth is in the side view (mm), below zero on it.
    class Bare {
    public:
        Bare();
        [[nodiscard]] float operator()(float z, float y) const { return table_.at(z, y); }

    private:
        Table<> table_;
    };

    // The feathers that stand off the coat, each in both poses.
    struct Standing {
        Sheet flying, perched;
    };
    std::vector<Standing> standing(const Loft& perched, const Loft& flying, const Tint& tint, const CoatPlan& plan, const Bare& bare, std::uint64_t seed);
    // What breaks the outline of the face, on the perched head: a fringe along the bill, the brow, and a beard under the jaw.
    std::vector<Sheet> bristles(const Loft& perched, const Bare& bare, std::uint64_t seed);

}// namespace threepp::fauna::eagle

#endif//THREEPP_FAUNA_EAGLE_LOFT_HPP
