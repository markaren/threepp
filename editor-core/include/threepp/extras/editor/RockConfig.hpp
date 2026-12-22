// A generated rock, stored on the object itself.
//
// A rock is a Group carrying userData["rock"]: the parameters of terrain::makeRock and how the rock
// collides, in the flat key=value format of the other configs. Under it is one generated LOD tagged
// userData["rockDerived"] with the rock's levels of detail. They and their textures are document content,
// so a saved scene shows the rock without the editor. syncDerived() replaces them when the parameters
// change, and an edit made to them by hand does not outlive that.
//
// RockPlaySession gives the rock its body at Play. A PhysicsConfig on the rock or on its generated meshes
// is not used.
//
// The entry is what makes a Group a rock: write() always writes it.

#ifndef THREEPP_EDITOR_ROCKCONFIG_HPP
#define THREEPP_EDITOR_ROCKCONFIG_HPP

#include "threepp/extras/terrain/Rock.hpp"

#include <optional>
#include <string>

namespace threepp {

    class Object3D;

}// namespace threepp

namespace threepp::editor {

    struct RockConfig {

        // The fields of terrain::RockParams, with its defaults.
        terrain::RockShape shape = terrain::RockParams{}.shape;
        terrain::Stone stone = terrain::RockParams{}.stone;
        int seed = 1;
        float size = terrain::RockParams{}.size;
        float wear = terrain::RockParams{}.wear;
        float weathering = terrain::RockParams{}.weathering;
        float coarseness = terrain::RockParams{}.coarseness;
        float moss = terrain::RockParams{}.moss;
        float lichen = terrain::RockParams{}.lichen;
        int textureSize = terrain::RockParams{}.textureSize;

        // It lies on the ground, with its underside at the object's origin, and is a body that can be
        // pushed at Play. Otherwise it stands in the ground and stays.
        bool loose = false;
        bool colliders = true;// at Play
        float friction = 0.7f;

        static constexpr const char* userDataKey = "rock";
        static constexpr const char* derivedKey = "rockDerived";

        [[nodiscard]] std::string encode() const;
        [[nodiscard]] static std::optional<RockConfig> decode(const std::string& text);

        // nullopt when the object is not a rock.
        [[nodiscard]] static std::optional<RockConfig> read(const Object3D& object);
        void write(Object3D& object) const;
        static void erase(Object3D& object);

        [[nodiscard]] static bool isRock(const Object3D& object);
        [[nodiscard]] static bool isDerived(const Object3D& object);
        // The rock's generated node, or nullptr.
        [[nodiscard]] static LOD* derived(const Object3D& rock);
        // The rock that `object` is, or is a generated part of. Something the user put under a rock is
        // neither.
        [[nodiscard]] static const Object3D* rockOf(const Object3D& object);

        // What the levels and the textures depend on, within the limits of the inspector.
        [[nodiscard]] terrain::RockParams params() const;
        // Of the stone (kg/m3).
        [[nodiscard]] float density() const;

        // Makes the generated node under `rock` what this describes, which takes about a second with the
        // default texture size. The node stays the same.
        void syncDerived(Object3D& rock) const;
        // Puts the generated node in the ground or on it. Part of syncDerived(), and all that `loose`
        // changes.
        void place(Object3D& rock) const;

        // Sets what terrain::RockParams::dress() sets.
        RockConfig& dress(terrain::RockLook look);

        bool operator==(const RockConfig&) const = default;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_ROCKCONFIG_HPP
