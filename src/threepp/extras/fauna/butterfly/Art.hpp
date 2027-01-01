// What a butterfly's wings look like: for each species their outlines and what is painted on their two sides, in the
// pixels of a photo of a pinned specimen (x to its right, y down), with the scale bar's pixels a millimetre.

#ifndef THREEPP_EXTRAS_FAUNA_BUTTERFLY_ART_HPP
#define THREEPP_EXTRAS_FAUNA_BUTTERFLY_ART_HPP

#include "threepp/extras/fauna/Butterfly.hpp"

#include <cstdint>
#include <vector>

namespace threepp::fauna::butterfly {

    struct P {
        float x, y;
    };

    // One thing painted on a wing, over what is there.
    struct Op {
        enum Kind {
            Fill,   // the whole wing
            Poly,   // inside the points
            Oval,   // round `at`, rx by ry, turned `angle` degrees
            Line,   // along the points, `width` wide
            Band,   // from d0 to d1 inward of the outline between the points nearest to pts[0] and pts[1]
            Zigzag, // a saw-toothed line d0 inward of that stretch, `width` wide, its teeth d1 deep and `period` long
            Fringe, // as Band, in `colour` and `other` by turns, `period` long
            Dust,   // grains within the oval, `density` of them
            Streaks,// short dashes all over, along `angle`: lighter in `colour`, darker in `other`
            Mottle  // blotches `period` across where the noise is over `density`
        };
        Kind kind = Fill;
        std::uint32_t colour = 0, other = 0;
        float alpha = 1.f, soft = 1.5f, rough = 0.f;
        P at{};
        float rx = 0.f, ry = 0.f, angle = 0.f;
        float width = 1.f, d0 = 0.f, d1 = 0.f, period = 10.f, density = 0.5f;
        std::vector<P> pts;
    };

    struct Wing {
        std::vector<P> outline;// from the root along the leading edge, round and back along the other
        std::vector<Op> upper, under;
    };

    // The body's colours and proportions.
    struct Coat {
        std::uint32_t body, fur, side;// the skin, its hairs, and stripes along the abdomen's sides
        bool striped = false;
        bool fourLegged = false;// the brush-footed carry their front pair folded against the breast
    };

    struct Art {
        P middle{};     // where the middle of the thorax is in the photo
        float perMm = 1.f;
        Wing fore, hind;
        Coat coat;
    };

    [[nodiscard]] Art art(ButterflySpecies species);

    // Both sides of both wings in one picture, RGBA, size x size: forewing over hind wing, upper side left of under side.
    // The texture coordinates of a point of a wing are those `atlas` gives for it.
    [[nodiscard]] std::vector<unsigned char> paint(const Art& art, int size);

    // Where a point of a wing, in the photo's pixels, is in the picture: hind wing or fore, under side or upper.
    [[nodiscard]] P atlas(const Art& art, bool hind, bool under, const P& p);

}// namespace threepp::fauna::butterfly

#endif//THREEPP_EXTRAS_FAUNA_BUTTERFLY_ART_HPP
