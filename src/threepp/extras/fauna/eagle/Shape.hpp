// The eagle's solid parts as distance functions: head with bill, trunk, feet, thighs and the arms of the wings.
//
// In millimetres. Head and trunk are on a straight spine, in the head's frame, which goes on backwards: x to the bird's left,
// y up, z toward the bill, the origin midway between the eyes. Loft.hpp bends them into the perched and the flying bird. The face
// follows a profile photograph of an adult.

#ifndef THREEPP_FAUNA_EAGLE_SHAPE_HPP
#define THREEPP_FAUNA_EAGLE_SHAPE_HPP

#include "Tools.hpp"

#include "threepp/extras/geometry/Sdf.hpp"

#include <array>
#include <vector>

namespace threepp::fauna::eagle {

    constexpr float kMetre = 1000.f;

    inline const Vector3 kEye{14.6f, 0.f, 0.f};
    constexpr float kEyeRadius = 9.4f;
    inline const Vector3 kGaze = unit({0.88f, -0.03f, 0.47f});
    // The ridge over the eye, from behind it to the bill.
    inline const std::array<Vector3, 5> kBrow{{{20.4f, 6.9f, -14.f}, {24.8f, 8.2f, -4.f}, {24.6f, 7.9f, 5.f}, {19.f, 8.f, 15.f}, {12.f, 10.8f, 26.f}}};
    // In the side view, (z, y).
    inline const Vector2 kNostril{45.f, 12.f};
    inline const Vector2 kSlant{0.5407f, 0.8411f};// its long axis, forward and up

    constexpr float kThigh = 118.f;// the length of the feathered leg

    // The wing's form, spread and level (m): x along the span, z forward.
    namespace wing {
        float lead(float x);       // its front edge
        float chord(float x);      // the depth of its arm
        float camber(float x, float z);// the height of its mean surface
        float top(float x, float z);
        float under(float x, float z);
    }// namespace wing

    // A line of thickness, with a box round it that says when it is too far off to matter.
    class Tube {
    public:
        Tube() = default;
        explicit Tube(std::vector<sdf::Knot> line);
        [[nodiscard]] float operator()(const Vector3& p) const { return sdf::tube(p, line_); }
        // No more than how far it is.
        [[nodiscard]] float atLeast(const Vector3& p) const;
        void include(const Vector3& at, float radius);

    private:
        std::vector<sdf::Knot> line_;
        Vector3 lo_{1e9f, 1e9f, 1e9f}, hi_{-1e9f, -1e9f, -1e9f};
    };

    class Shape {
    public:
        Shape();

        struct Station {// of the trunk: half its width, how far it goes above and below its axis, and how high that is
            float wide, up, down, middle;
        };
        [[nodiscard]] Station station(float z) const;

        [[nodiscard]] float head(const Vector3& p) const;     // with its bill, lips and lids, down to any depth of the neck
        [[nodiscard]] float feathered(const Vector3& p) const;// the head without them; x is not below zero
        [[nodiscard]] float trunk(const Vector3& p) const;    // neck and body as far as the root of the tail
        [[nodiscard]] float foot(const Vector3& p) const;     // the left one, the toes meeting at the origin, z forward
        [[nodiscard]] float thigh(const Vector3& p) const;    // y from 0 at the hip to -kThigh just over the toes
        [[nodiscard]] float arm(const Vector3& p) const;      // the left wing without its large feathers, where it is in flight

        // What the painter asks about the face, x not below zero.
        struct Lids {
            float distance, oval, front;// oval: 1 round the opening; front: above zero before the middle of the eye
        };
        [[nodiscard]] Lids lids(const Vector3& p) const;
        [[nodiscard]] float slit(const Vector3& p) const;// between the lips
        [[nodiscard]] float upperBill(const Vector3& p) const;
        [[nodiscard]] float toCere(const Vector3& p) const { return toCere_.at(p.z, p.y); }// to the edge between it and the horn
        [[nodiscard]] float toMouth(const Vector3& p) const { return toMouth_.at(p.z, p.y); }
        [[nodiscard]] bool beyondCere(const Vector3& p) const;// on the horn

        // The feet: 0 the middle toe, 1 the inner, 2 the outer and 3 the hind one.
        struct Toe {
            std::vector<Vector3> joints;
            std::vector<float> radii;
            Vector3 ahead;
            float claw;
        };
        [[nodiscard]] const std::array<Toe, 4>& toes() const { return toes_; }
        [[nodiscard]] const std::vector<Vector3>& shank() const { return shankLine_; }// from the toes up
        [[nodiscard]] const std::vector<Vector3>& talonLine(int toe) const { return talonLines_[static_cast<std::size_t>(toe)]; }
        [[nodiscard]] float talon(const Vector3& p, int toe) const;

    private:
        // A closed vault over the side view between two lines: widest along `bottom`, round along `top`.
        class Vault {
        public:
            Vault() = default;
            Vault(const std::vector<Vector2>& top, const std::vector<Vector2>& bottom, const Smooth<1>& wide, float power);
            [[nodiscard]] float operator()(const Vector3& p) const;

        private:
            float power_ = 2.f;
            Table<4> side_;// how far to its outline; how far up between the lines (0..1); half its width there; how deep it is
        };

        Vault upper_, lower_;
        std::vector<float> cereY_, cereZ_;
        Table<> toCere_, toMouth_;
        std::vector<float> stationZ_;
        std::vector<Station> stations_;
        Tube lipOver_, lipUnder_, slit_;
        std::array<Toe, 4> toes_;
        std::array<Tube, 4> toeTubes_, talons_, reach_;// reach: all that belongs to a toe
        std::array<std::vector<Vector3>, 4> talonLines_;
        std::vector<Vector3> shankLine_;
        Tube shank_, thigh_;
        std::vector<sdf::Knot> brow_;
    };

    // Against a line in the side view: how far off, and how far along it (0..1) the nearest place is.
    std::pair<float, float> toLine(const Vector2& p, const std::vector<Vector2>& line);
    bool inside(const Vector2& p, const std::vector<Vector2>& outline);

}// namespace threepp::fauna::eagle

#endif//THREEPP_FAUNA_EAGLE_SHAPE_HPP
