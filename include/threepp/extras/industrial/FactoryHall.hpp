// A steel-framed industrial hall: columns and roof trusses, ribbed cladding inside and out, gates,
// doors, windows, rooflights, rows of lamps, and a concrete floor with saw cuts and painted lanes.
//
// The hall's length lies along x and its span along z. Its origin is on the floor, in the middle of
// the footprint, and the floor's top is y = 0; ground around the hall belongs a little lower. All
// sizes are in metres. The same parameters give the same hall.
//
// The lamps and the rooflights are emissive surfaces. VulkanRenderer with ray tracing lights the hall
// from them; elsewhere they only look lit, and createLights() gives lights to go with them.

#ifndef THREEPP_FACTORYHALL_HPP
#define THREEPP_FACTORYHALL_HPP

#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class MeshStandardMaterial;

}// namespace threepp

namespace threepp::industrial {

    class FactoryHall: public Group {

    public:
        // The hall's four sides, by the direction each lies in from the middle.
        enum class Side {
            Front,// +z, a long side
            Back, // -z, a long side
            Right,// +x, a gable
            Left  // -x, a gable
        };

        // A hole in a wall and what fills it.
        struct Opening {
            enum class Kind {
                Gate,// a sectional overhead gate
                Door,// a steel door for people, with an exit sign over it
                Window
            };

            Kind kind = Kind::Window;
            Side side = Side::Front;
            float at = 0.f;// its middle: x on a long side, z on a gable
            float width = 1.f;
            float height = 1.f;
            float sill = 0.f;// its lower edge over the floor, of a window
            float open = 0.f;// of a gate: 0 shut, 1 all the way up

            bool operator==(const Opening&) const = default;
        };

        // A piece of the floor.
        struct Area {
            float x0 = 0.f, x1 = 0.f, z0 = 0.f, z1 = 0.f;

            bool operator==(const Area&) const = default;
        };

        static constexpr float wallThickness = 0.16f;// over the cladding
        static constexpr float gableDepth = 0.43f;   // from the end frames to the gables' inner faces

        struct Params {
            int bays = 6;
            float bayLength = 6.f;  // between the frames
            float span = 20.f;      // between the long walls
            float clearHeight = 6.f;// floor to the underside of the trusses
            float roofPitch = 0.1f; // rise per metre
            // Rows of columns between the long walls, z: one stands under every truss, and the trusses
            // are as deep as the widest span left needs.
            std::vector<float> innerColumns;
            // The floor's height over the ground outside: the foundation reaches down to the ground, under
            // gates and doors too.
            float raised = 0.f;

            // The openings of standardOpenings(), which the numbers under it steer, or these instead.
            bool standard = true;
            std::vector<Opening> openings;
            float gateWidth = 4.f; // of the gate in the middle of each gable, 0 for none
            float gateHeight = 4.2f;
            float gateOpen = 0.f;
            int docks = 2;         // loading gates in the back wall
            bool windows = true;   // a band of them high up in the long walls
            bool rooflights = true;

            int lampRows = 3;          // along x
            int lampsPerBay = 2;       // in each row
            float lampIntensity = 90.f;// radiance of the lamps' diffusers
            float daylight = 3.f;      // radiance of the rooflights

            float aisleWidth = 4.f;// of the painted lane between the gables, 0 for none
            std::vector<Area> markings;// painted as well
            // Holes in the floor, pitDepth deep. One that reaches the outside of a wall is open there. A
            // loading gate over one has no marks before it.
            std::vector<Area> pits;

            Color steelColor{0x5f7480};
            Color wallColor{0xd9dcda};
            Color outsideColor{0x6b7b86};
            Color gateColor{0xc9cdce};
            Color doorColor{0x4b5a64};
            Color paintColor{0xe3b112};
            std::uint64_t seed = 1;

            bool operator==(const Params&) const = default;
        };

        static constexpr float pitDepth = 0.6f;

        static std::shared_ptr<FactoryHall> create();
        static std::shared_ptr<FactoryHall> create(const Params& params);

        [[nodiscard]] const Params& params() const { return params_; }

        // The openings that were built. One that does not fit between the columns is moved to where it
        // does, and left out if it fits nowhere on its side.
        [[nodiscard]] const std::vector<Opening>& openings() const { return openings_; }
        [[nodiscard]] static std::vector<Opening> openings(const Params& params);
        [[nodiscard]] static std::vector<Opening> standardOpenings(const Params& params);

        // Boxes that stand in for the hall, in its frame: floor, walls with the gates' and doors' leaves
        // in them, roof, steel frame, girts, purlins, bracing, gate tracks and lamps. Windows and
        // rooflights are solid. Gutters, pipes, springs, signs and handles have none.
        // FactoryHallPhysics.hpp makes a PhysX body of them.
        [[nodiscard]] std::vector<ColliderBox> colliders() const;
        [[nodiscard]] static std::vector<ColliderBox> colliders(const Params& params);

        // Middles of the columns inside the hall, on the floor.
        [[nodiscard]] static std::vector<Vector3> innerColumns(const Params& params);

        // Between the walls' inner faces.
        [[nodiscard]] float innerLength() const;
        [[nodiscard]] float innerWidth() const { return params_.span; }
        // Over the walls' outer faces, and floor to ridge.
        [[nodiscard]] float outerLength() const;
        [[nodiscard]] float outerWidth() const;
        [[nodiscard]] float ridgeHeight() const;

        // Middles of the lamps' lower faces.
        [[nodiscard]] const std::vector<Vector3>& lamps() const { return lamps_; }

        // Without building the hall again. What takes Params, here and above, builds none either.
        void setLampIntensity(float radiance);
        void setDaylight(float radiance);

        // Area lights that shine like the lamps and the rooflights do now, for a renderer that does not
        // light the scene from emissive surfaces, as GLRenderer: one along each row of lamps and one under
        // the roof, and a hemisphere light for what the floor and the roof throw back. Only the latter
        // with `direct` false: VulkanRenderer without ray tracing has the lamps' light but nothing
        // bounced. In the hall's frame, not added to it; they cast no shadows.
        [[nodiscard]] std::shared_ptr<Group> createLights(bool direct = true) const;
        [[nodiscard]] static std::shared_ptr<Group> createLights(const Params& params, bool direct = true);

    protected:
        explicit FactoryHall(const Params& params);

    private:
        Params params_;
        std::vector<Opening> openings_;
        std::vector<Vector3> lamps_;
        std::shared_ptr<MeshStandardMaterial> lampMaterial_, rooflightMaterial_;
    };

}// namespace threepp::industrial

#endif//THREEPP_FACTORYHALL_HPP
