// A butterfly of a Norwegian summer, generated: one of seven species, its wings painted both sides.
//
//   auto peacock = fauna::Butterfly::create(fauna::ButterflySpecies::Peacock);
//   scene.add(peacock);
//   // every frame, `phase` running on by beat * dt:
//   peacock->pose(fauna::butterflyBeat(peacock->species(), phase));
//
// fauna::Butterflies (Butterflies.hpp) flies many of them by themselves.
//
// The wings' outlines and marks are traced from museum specimens, at their sizes. Each wing is a thin sheet with a face of
// its own on each side, as a butterfly's upper and under sides seldom look alike. Wings and body are rigid pieces that turn
// about their hinges, so a pose costs no more than a few matrices.
//
// Sizes are in metres. It faces +z, y is up, +x is its left, and the origin is in the middle of its thorax.

#ifndef THREEPP_EXTRAS_FAUNA_BUTTERFLY_HPP
#define THREEPP_EXTRAS_FAUNA_BUTTERFLY_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/math/Matrix4.hpp"

#include <array>
#include <memory>
#include <string>

namespace threepp {

    class BufferGeometry;
    class Material;

}// namespace threepp

namespace threepp::fauna {

    enum class ButterflySpecies {
        Peacock,           // Aglais io
        SmallTortoiseshell,// Aglais urticae
        RedAdmiral,        // Vanessa atalanta
        Swallowtail,       // Papilio machaon
        Brimstone,         // Gonepteryx rhamni, the male
        LargeWhite,        // Pieris brassicae, the female
        CommonBlue         // Polyommatus icarus, the male
    };

    inline constexpr std::array<ButterflySpecies, 7> butterflySpecies{
            ButterflySpecies::Peacock, ButterflySpecies::SmallTortoiseshell, ButterflySpecies::RedAdmiral,
            ButterflySpecies::Swallowtail, ButterflySpecies::Brimstone, ButterflySpecies::LargeWhite,
            ButterflySpecies::CommonBlue};

    // What a species is like.
    struct ButterflyTraits {
        const char* name; // in English
        float span;       // wing tip to wing tip, spread flat (m)
        float beat;       // wingbeats a second
        float speed;      // it flies at about (m/s)
        float glide;      // the share of its flight it glides
        bool basks;       // sits with its wings spread; else they stay shut when it rests
        bool quivers;     // keeps its wings going while it feeds
    };

    [[nodiscard]] const ButterflyTraits& butterflyTraits(ButterflySpecies species);

    // How a butterfly holds itself.
    struct ButterflyPose {
        float raise = 0.f;    // the forewings' angle over the flat (rad): 0 spread, 1.55 shut over the back
        float hindRaise = 0.f;// and the hind wings'
        float sweep = 0.f;    // the forewings swung forward (rad)
        float hindSweep = 0.f;
        float twist = 0.f;    // the wings turned about their length, the leading edge down (rad)
        float legs = 1.f;     // let down from 0.5 up, drawn up under it below
        float proboscis = 0.f;// 0 rolled up, 1 out and down to what it stands on
    };

    // The wings as they are `phase` of the way through a beat (0 at the top of the stroke), flying; `glide` from 0, beating,
    // to 1, held still in a shallow V.
    [[nodiscard]] ButterflyPose butterflyBeat(ButterflySpecies species, float phase, float glide = 0.f);

    // The pieces a butterfly is made of.
    struct ButterflyBody {
        enum Part {
            ForeLeft,
            ForeRight,
            HindLeft,
            HindRight,
            Trunk,// head, thorax, abdomen, antennae
            LegsDown,
            LegsUp,
            Proboscis,
            count
        };
        std::array<std::shared_ptr<BufferGeometry>, count> geometry;
        std::array<std::shared_ptr<Material>, count> material;
        float stand = 0.f;// how high its thorax is over its feet (m)

        // Where each piece is, in the butterfly's own frame.
        [[nodiscard]] std::array<Matrix4, count> place(const ButterflyPose& pose) const;

        std::array<Vector3, count> pivot;// what each turns about
    };

    // Made once for each species and kept for as long as somebody has it.
    [[nodiscard]] std::shared_ptr<const ButterflyBody> butterflyBody(ButterflySpecies species);

    class Butterfly: public Object3D {

    public:
        explicit Butterfly(ButterflySpecies species = ButterflySpecies::Peacock);
        ~Butterfly() override;

        static std::shared_ptr<Butterfly> create(ButterflySpecies species = ButterflySpecies::Peacock);

        [[nodiscard]] const std::string& type() const override;

        // Holds itself so. Where it is and which way it faces are the node's position and rotation.
        void pose(const ButterflyPose& pose);

        [[nodiscard]] ButterflySpecies species() const;
        [[nodiscard]] const ButterflyBody& body() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_BUTTERFLY_HPP
