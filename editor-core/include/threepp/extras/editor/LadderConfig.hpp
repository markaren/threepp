// A ladder, stored on the object itself.
//
// A ladder is a Group carrying userData["ladder"]: the parameters of industrial::Ladder and how it
// collides, in the flat key=value format of the other configs. Under it is one generated Group tagged
// userData["ladderDerived"] with the ladder's meshes. They are document content, so a saved scene shows
// the ladder without the editor. syncDerived() replaces them whole when the config changes, and an edit
// made to them by hand does not outlive that.
//
// LadderPlaySession gives the ladder its body at Play, and CharacterPlaySession has characters on computed
// steps climb it. A PhysicsConfig on the ladder or on its generated meshes is not used.
//
// The entry is what makes a Group a ladder: write() always writes it.

#ifndef THREEPP_EDITOR_LADDERCONFIG_HPP
#define THREEPP_EDITOR_LADDERCONFIG_HPP

#include "threepp/extras/industrial/Ladder.hpp"

#include <memory>
#include <optional>
#include <string>

namespace threepp {

    class Object3D;

}// namespace threepp

namespace threepp::editor {

    struct LadderConfig {

        // The fields of industrial::Ladder::Params, with its defaults.
        industrial::Ladder::Kind kind = industrial::Ladder::Params{}.kind;
        float height = industrial::Ladder::Params{}.height;
        float width = industrial::Ladder::Params{}.width;
        float pitch = industrial::Ladder::Params{}.pitch;
        float lean = industrial::Ladder::Params{}.lean;
        float standoff = industrial::Ladder::Params{}.standoff;
        bool rails = industrial::Ladder::Params{}.rails;
        bool cage = industrial::Ladder::Params{}.cage;
        Color color = industrial::Ladder::Params{}.color;
        bool painted = industrial::Ladder::Params{}.painted;
        int seed = 1;

        bool colliders = true;// at Play
        float friction = 0.5f;

        static constexpr const char* userDataKey = "ladder";
        static constexpr const char* derivedKey = "ladderDerived";

        [[nodiscard]] std::string encode() const;
        [[nodiscard]] static std::optional<LadderConfig> decode(const std::string& text);

        // nullopt when the object is not a ladder.
        [[nodiscard]] static std::optional<LadderConfig> read(const Object3D& object);
        void write(Object3D& object) const;
        static void erase(Object3D& object);

        [[nodiscard]] static bool isLadder(const Object3D& object);
        [[nodiscard]] static bool isDerived(const Object3D& object);
        // The ladder's generated group, or nullptr.
        [[nodiscard]] static Object3D* derivedGroup(const Object3D& ladder);
        // The ladder that `object` is, or is a generated part of. Something the user put under a ladder is
        // neither.
        [[nodiscard]] static const Object3D* ladderOf(const Object3D& object);

        // The ladder this describes. The same config gives the same ladder.
        [[nodiscard]] std::shared_ptr<industrial::Ladder> build() const;

        // Makes the generated group under `ladder` what this describes. The group's node stays the same.
        void syncDerived(Object3D& ladder) const;

        bool operator==(const LadderConfig&) const = default;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_LADDERCONFIG_HPP
