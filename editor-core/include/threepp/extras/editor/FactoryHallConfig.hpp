// A factory hall, stored on the object itself.
//
// A hall is a Group carrying userData["factoryHall"]: the parameters of industrial::FactoryHall, its
// lights and how it collides, in the flat key=value format of the other configs. Under it is one
// generated Group tagged userData["factoryHallDerived"] with the hall's meshes and lights. They and their
// textures are document content, so a saved scene shows the hall without the editor. syncDerived()
// replaces them when the parameters change, and an edit made to them by hand does not outlive that.
//
// FactoryHallPlaySession gives the hall its body at Play. A PhysicsConfig on the hall or on its generated
// meshes is not used.
//
// The entry is what makes a Group a hall: write() always writes it.

#ifndef THREEPP_EDITOR_FACTORYHALLCONFIG_HPP
#define THREEPP_EDITOR_FACTORYHALLCONFIG_HPP

#include "threepp/extras/industrial/FactoryHall.hpp"

#include <optional>
#include <string>
#include <vector>

namespace threepp {

    class Object3D;

}// namespace threepp

namespace threepp::editor {

    struct FactoryHallConfig {

        using Params = industrial::FactoryHall::Params;
        using Opening = industrial::FactoryHall::Opening;

        // The lights that go with the hall's glowing lamps and rooflights, by what the renderer makes of
        // these: see FactoryHall::createLights().
        enum class Lights {
            None,   // for VulkanRenderer with ray tracing, which lights the hall from the lamps
            Bounced,// for VulkanRenderer without it: what floor and roof throw back
            All     // for GLRenderer
        };

        // The fields of industrial::FactoryHall::Params, with its defaults.
        int bays = Params{}.bays;
        float bayLength = Params{}.bayLength;
        float span = Params{}.span;
        float clearHeight = Params{}.clearHeight;
        float roofPitch = Params{}.roofPitch;
        bool standard = true;
        std::vector<Opening> openings;
        float gateWidth = Params{}.gateWidth;
        float gateHeight = Params{}.gateHeight;
        float gateOpen = Params{}.gateOpen;
        int docks = Params{}.docks;
        bool windows = Params{}.windows;
        bool rooflights = Params{}.rooflights;
        int lampRows = Params{}.lampRows;
        int lampsPerBay = Params{}.lampsPerBay;
        float lampIntensity = Params{}.lampIntensity;
        float daylight = Params{}.daylight;
        float aisleWidth = Params{}.aisleWidth;
        Color steelColor = Params{}.steelColor;
        Color wallColor = Params{}.wallColor;
        Color outsideColor = Params{}.outsideColor;
        Color gateColor = Params{}.gateColor;
        Color doorColor = Params{}.doorColor;
        Color paintColor = Params{}.paintColor;
        int seed = 1;

        Lights lights = Lights::All;
        bool colliders = true;// at Play
        float friction = 0.6f;

        static constexpr const char* userDataKey = "factoryHall";
        static constexpr const char* derivedKey = "factoryHallDerived";
        static constexpr std::size_t maxOpenings = 200;

        [[nodiscard]] std::string encode() const;
        [[nodiscard]] static std::optional<FactoryHallConfig> decode(const std::string& text);

        // nullopt when the object is not a hall.
        [[nodiscard]] static std::optional<FactoryHallConfig> read(const Object3D& object);
        void write(Object3D& object) const;
        static void erase(Object3D& object);

        [[nodiscard]] static bool isHall(const Object3D& object);
        [[nodiscard]] static bool isDerived(const Object3D& object);
        // The hall's generated group, or nullptr.
        [[nodiscard]] static Object3D* derivedGroup(const Object3D& hall);
        // The hall that `object` is, or is a generated part of. Something the user put under a hall is
        // neither.
        [[nodiscard]] static const Object3D* hallOf(const Object3D& object);

        // What the hall is built from, within the inspector's limits. The same config gives the same hall.
        [[nodiscard]] Params params() const;

        // Whether the two differ in nothing but light and collisions, which take no new hall.
        [[nodiscard]] bool sameBuilding(const FactoryHallConfig& other) const;

        // Makes the generated group under `hall` what this describes. The group's node stays the same.
        void syncDerived(Object3D& hall) const;
        // The same for the light alone: of lamps and rooflights, and of the lights in the group.
        void syncLight(Object3D& hall) const;

        bool operator==(const FactoryHallConfig&) const = default;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_FACTORYHALLCONFIG_HPP
