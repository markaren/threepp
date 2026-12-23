// A road tunnel blown through rock: walls as the blasting left them, sprayed with concrete where the rock was loose,
// kerbs, lamps, and a ladder of cables under the roof. Each end is a pipe of cast concrete that sticks out of the hill
// and is cut off along a slope of 40 degrees: two legs beside the road, and from them its edge leans back with the
// ground that is to lie over it.
//
// It follows the middle of a road's surface and is made for that road's width. Everything from the asphalt's edge
// outwards is the tunnel's, and the kerbs that stand on the last 9 cm of it; the road itself is not. Corridors::addTunnel()
// takes one of its roads through a hill, brings the ground to both ends and builds this in it. By itself it is for ground
// of your own:
//
//   terrain::Tunnel tunnel({.middle = points, .width = 6.5f});
//
// The lamps are emissive surfaces. VulkanRenderer with ray tracing lights the tunnel from them; elsewhere they only
// look lit, and createLights() gives lights to go with them. The same options give the same tunnel. Metres, Y up.

#ifndef THREEPP_EXTRAS_TERRAIN_TUNNEL_HPP
#define THREEPP_EXTRAS_TERRAIN_TUNNEL_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace threepp {

    class MeshStandardMaterial;

}// namespace threepp

namespace threepp::terrain {

    struct TunnelOptions {
        float headroom = 4.6f;// free height over the road, out to its edges
        float verge = 1.f;    // from the road's edge to the wall
        float concrete = 0.4f;// how much of the rock is sprayed, 0 to 1. The roof comes first
        float wet = 0.4f;     // how much water comes through, 0 to 1

        float lampSpacing = 15.f;// 0 for none
        Color lampColor{1.f, 0.56f, 0.2f};// of sodium lamps
        float lampIntensity = 1.f;

        std::uint64_t seed = 1;

        bool operator==(const TunnelOptions&) const = default;
    };

    class Tunnel: public Group {

    public:
        // The road it is for, from the legs of one end to those of the other.
        struct Road {
            std::vector<Vector3> middle;// of its surface
            std::vector<float> bank;    // at each of these, metres up for each metre to the right. Empty: level
            float width = 6.5f;         // of the asphalt
        };

        // Throws std::invalid_argument for a road too short for the two ends, which are about 7 m each.
        explicit Tunnel(const Road& road, const TunnelOptions& options = {});

        static std::shared_ptr<Tunnel> create(const Road& road, const TunnelOptions& options = {}) {

            return std::make_shared<Tunnel>(road, options);
        }

        // Along the road, with both ends.
        [[nodiscard]] float length() const { return length_; }

        // Middles of the lamps' lower faces.
        [[nodiscard]] const std::vector<Vector3>& lamps() const { return lamps_; }

        void setLampIntensity(float intensity);

        // Lights that shine as the lamps do now, for a renderer that does not light the scene from emissive surfaces, as
        // GLRenderer.
        [[nodiscard]] std::shared_ptr<Group> createLights() const;

    private:
        TunnelOptions options_;
        float length_ = 0;
        std::vector<Vector3> lamps_;
        std::shared_ptr<MeshStandardMaterial> glow_;
    };

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_TUNNEL_HPP
