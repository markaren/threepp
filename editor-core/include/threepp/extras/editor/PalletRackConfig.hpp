// Pallet racking, stored on the object itself.
//
// A rack is a Group carrying userData["palletRack"]: the parameters of industrial::PalletRack and how it
// collides, in the flat key=value format of the other configs. Under it is one generated Group tagged
// userData["palletRackDerived"] with the rack's instanced meshes. They are document content, so a saved
// scene shows the rack without the editor. syncDerived() replaces them whole when the config changes,
// and an edit made to them by hand does not outlive that.
//
// PalletRackPlaySession gives the rack its bodies at Play. A PhysicsConfig on the rack or on its
// generated meshes is not used.
//
// The entry is what makes a Group a rack: write() always writes it.

#ifndef THREEPP_EDITOR_PALLETRACKCONFIG_HPP
#define THREEPP_EDITOR_PALLETRACKCONFIG_HPP

#include "threepp/extras/industrial/PalletRack.hpp"

#include <memory>
#include <optional>
#include <string>

namespace threepp {

    class Object3D;

}// namespace threepp

namespace threepp::editor {

    struct PalletRackConfig {

        // The fields of industrial::PalletRack::Params, with its defaults.
        int bays = industrial::PalletRack::Params{}.bays;
        int levels = industrial::PalletRack::Params{}.levels;
        float bayWidth = industrial::PalletRack::Params{}.bayWidth;
        float depth = industrial::PalletRack::Params{}.depth;
        float levelHeight = industrial::PalletRack::Params{}.levelHeight;
        float headroom = industrial::PalletRack::Params{}.headroom;
        bool floorPallets = industrial::PalletRack::Params{}.floorPallets;
        bool guards = industrial::PalletRack::Params{}.guards;
        float fill = industrial::PalletRack::Params{}.fill;
        int seed = 1;
        Color uprightColor = industrial::PalletRack::Params{}.uprightColor;
        Color beamColor = industrial::PalletRack::Params{}.beamColor;
        Color guardColor = industrial::PalletRack::Params{}.guardColor;

        bool colliders = true;    // at Play
        bool loosePallets = false;// each pallet and its goods a body that can be lifted and pushed
        float friction = 0.5f;

        static constexpr const char* userDataKey = "palletRack";
        static constexpr const char* derivedKey = "palletRackDerived";

        [[nodiscard]] std::string encode() const;
        [[nodiscard]] static std::optional<PalletRackConfig> decode(const std::string& text);

        // nullopt when the object is not a rack.
        [[nodiscard]] static std::optional<PalletRackConfig> read(const Object3D& object);
        void write(Object3D& object) const;
        static void erase(Object3D& object);

        [[nodiscard]] static bool isRack(const Object3D& object);
        [[nodiscard]] static bool isDerived(const Object3D& object);
        // The rack's generated group, or nullptr.
        [[nodiscard]] static Object3D* derivedGroup(const Object3D& rack);
        // The rack that `object` is, or is a generated part of. Something the user put under a rack is
        // neither.
        [[nodiscard]] static const Object3D* rackOf(const Object3D& object);

        // The rack this describes. The same config gives the same rack.
        [[nodiscard]] std::shared_ptr<industrial::PalletRack> build() const;

        // Makes the generated group under `rack` what this describes. The group's node stays the same.
        void syncDerived(Object3D& rack) const;

        bool operator==(const PalletRackConfig&) const = default;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_PALLETRACKCONFIG_HPP
