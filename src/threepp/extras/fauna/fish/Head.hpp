// A fish's head as a solid, on the body it runs into: the snout and the lower jaw, the lips, the bone of the upper jaw across
// the corner of the mouth, the eye's socket, and a gill cover that is a plate with a gap behind it. What sets a cod's apart from
// a saithe's or a mackerel's are its measures.
//
// In lengths of the fish, as in Fish.cpp: x from the snout (0) to the tips of the tail (1), y up, z to the side. Both sides are
// alike.

#ifndef THREEPP_FAUNA_FISH_HEAD_HPP
#define THREEPP_FAUNA_FISH_HEAD_HPP

#include "threepp/math/Vector3.hpp"

#include <array>
#include <functional>
#include <vector>

namespace threepp::fauna::fish {

    // Where things are on the head.
    struct Landmarks {
        float round;                    // how far back the tip of the snout is rounded
        float eyeX, eyeY, eye;          // the last its radius
        float gillX, gillY;             // the hindmost point of the gill cover
        float mouth, mouthY, mouthFall; // how far back it reaches, where it starts and how it slopes
    };

    // A swelling about (x, y), so wide each way and so high; a hollow if below zero.
    struct Swell {
        float by, x, y, wide, high;
    };

    // The bone of the upper jaw, a strap from the snout to the corner of the mouth: its joints, x and how far over the line of
    // the mouth, and how broad it is at each. The last x is from the corner.
    struct Strap {
        float x0, y0, x1, y1, x2, y2;
        float broad0, broad1, broad2;
        float out;// how far it stands out
    };

    // How it is shaped.
    struct Features {
        // the snout
        float tip;     // the height at which its middle comes out
        float overhang;// how far it hangs over the lower jaw; below zero that is the longer
        // bone and muscle
        Swell muscle;// that shuts the jaw
        Swell cover; // the gill cover's dome
        Swell hollow;// from the nostrils down to the lip
        Swell knob;  // of the snout
        Swell joint; // behind the jaw's joint
        float brow;
        float flat;// between the eyes
        float jaw; // the lower jaw's bone
        float chin;// the soft skin between the two under it
        // the gill cover
        float gillOver, gillUnder;// how fast its edge bends away over and under the hindmost point
        float stands, shoulder;   // how far it stands out, and how far the body behind it lies in
        float skin;               // how wide the skin is that it ends in, low down
        float rays;               // how far those in it stand out
        float bone, slant, step;  // the bone before it: how far ahead of the edge, how much more it leans back, and its height
        // the mouth
        float upperLip, lowerLip;// their radii
        float sunk;              // and how deep their middles lie
        float fold;              // under the lower lip
        Strap strap;
        float plate;             // how far the plate of bone between the mouth and the eye stands out, with a sharp lower edge
        // the eye
        float rim;// the skin about it, in its radii
        float lids;// 0 to 1: clear ones in front of it and behind, as over a mackerel's
        // the nostrils, x ahead of the eye's middle and y over it in the eye's radii, and their own
        std::array<std::array<float, 3>, 2> nostrils;
        float skull;// the ridges that run back over it, 1 a cod's
    };

    class Head {

    public:
        // `section` is the body at x: how far it goes over and under the middle line, and to the side.
        Head(const std::function<std::array<float, 3>(float x)>& section, const Landmarks& landmarks, const Features& features);

        static constexpr float end = 0.36f;// the body is plain from here on

        enum class Detail {
            Large,// bone and muscle: what gives it its shape from afar
            Form, // and the lips, the edge of the gill cover, the rim of the eye: what a mesh can follow
            All   // and the narrow gaps, for the textures
        };

        // How far a point is from the head, below zero inside.
        [[nodiscard]] float distance(const Vector3& p, Detail detail = Detail::All) const;

        // The skin seen from within, from the head's axis: `x` along it and `angle` round it, -90 degrees the middle of the
        // belly and 90 the back. In front of the jaw's middle the lines of sight fan out over the snout.
        [[nodiscard]] Vector3 skin(float x, float angle, Detail detail = Detail::All) const;
        // Which way the skin faces there, taken over `step`.
        [[nodiscard]] Vector3 normal(const Vector3& at, float step, Detail detail = Detail::All) const;

        // The middle of the eye on the side z > 0, where the head would have its skin, and the way it looks.
        [[nodiscard]] const Vector3& eye() const { return eye_; }
        [[nodiscard]] const Vector3& gaze() const { return gaze_; }

        // What a place on the skin is, each 0 to 1, to paint by.
        struct Marks {
            float lip = 0.f, jawbone = 0.f, plate = 0.f, membrane = 0.f, edge = 0.f, socket = 0.f, lid = 0.f, nostril = 0.f, seam = 0.f;
        };
        [[nodiscard]] Marks marks(const Vector3& p) const;

        // The hind edge of the gill cover at height y.
        [[nodiscard]] float gill(float y) const;

        [[nodiscard]] float volume() const;// of the head, up to `end`

    private:
        struct Section {
            float up, down, half, upBy, downBy, halfBy;// and how they change along x
        };
        struct Place;

        Landmarks a_;
        Features f_;
        std::vector<Section> sections_;
        Vector3 eye_, gaze_;

        [[nodiscard]] Section section(float x) const;
        [[nodiscard]] float bare(float x, float y, float z) const;
        [[nodiscard]] Place place(const Vector3& p) const;
        [[nodiscard]] float gill(float y, float& slope) const;
        [[nodiscard]] float strap(const Place& at, float widened) const;
        [[nodiscard]] float plate(const Place& at) const;
        [[nodiscard]] float large(const Place& at) const;
    };

}// namespace threepp::fauna::fish

#endif//THREEPP_FAUNA_FISH_HEAD_HPP
