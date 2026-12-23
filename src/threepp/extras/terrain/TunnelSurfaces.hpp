// What a tunnel's walls are like: blasted rock with sprayed concrete over it, and the cast concrete at its openings.

#ifndef THREEPP_TUNNELSURFACES_HPP
#define THREEPP_TUNNELSURFACES_HPP

#include "TunnelShape.hpp"

#include <memory>
#include <vector>

namespace threepp {

    class Texture;

}// namespace threepp

namespace threepp::terrain {

    // The rock laid out flat: x along the tunnel, y round it from the left foot over the crown to the right one. It
    // repeats along.
    struct RockSheet {
        float length = 0, girth = 0;// metres
        int along = 0, round = 0;   // texels
        std::vector<float> back;    // how far behind the free profile it stands, as fine as a mesh can follow
        std::vector<float> sprayed; // how much concrete is on it

        std::shared_ptr<Texture> colour, relief;
        std::shared_ptr<Texture> shares;// rock, sprayed concrete, and the same two under water
        std::shared_ptr<Texture> gloss; // the roughness of those

        [[nodiscard]] float at(const std::vector<float>& of, float x, float y) const;
    };

    // A stretch of about `length`, for a profile that begins so far below the road and is so far round.
    RockSheet makeRock(float length, float girth, const TunnelShape& shape, const TunnelOptions& options);

    struct CastFace {
        std::shared_ptr<Texture> colour, relief, gloss;
    };
    // The edge of a tunnel's end: x over its thickness from the inside out, y round it as the rock is laid out.
    CastFace makeRim(float width, float girth, const TunnelShape& shape, const TunnelOptions& options);
    // The arch behind it, laid out as the rock is, from the legs inwards.
    CastFace makeBarrel(float length, float girth, const TunnelShape& shape, const TunnelOptions& options);

}// namespace threepp::terrain

#endif//THREEPP_TUNNELSURFACES_HPP
