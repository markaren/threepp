// Safety fences, guard rails, and fences for gardens and farms, each stored on the object itself.
//
// Each is a Group carrying an entry in its userData: "safetyFence" with the parameters of
// industrial::SafetyFence, "guardRail" with those of industrial::GuardRail, or "fence" with those of
// terrain::Fence, and how it collides, in the flat key=value format of the other configs. Under it is one
// generated Group, tagged with the same key and "Derived" after it, with its meshes. They are document
// content, so a saved scene shows them without the editor. syncDerived() replaces them whole when the
// config changes, and an edit made to them by hand does not outlive that.
//
// GuardingPlaySession gives them their bodies at Play. A PhysicsConfig on one of them or on its generated
// meshes is not used.
//
// The entry is what makes a Group a fence or a rail: write() always writes it.

#ifndef THREEPP_EDITOR_GUARDINGCONFIG_HPP
#define THREEPP_EDITOR_GUARDINGCONFIG_HPP

#include "threepp/extras/industrial/GuardRail.hpp"
#include "threepp/extras/industrial/SafetyFence.hpp"
#include "threepp/extras/terrain/Fence.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace threepp {

    class Object3D;

}// namespace threepp

namespace threepp::editor {

    // The openings of a generator's Params, which terrain::Fence calls gates.
    template<class Params>
    [[nodiscard]] auto& openingsOf(Params& p) {

        if constexpr (requires { p.gates; }) return p.gates;
        else return p.openings;
    }

    // What they have in common. Its fields are those of `Generator`::Params, with their defaults, and the
    // two of the collisions.
    template<class Config, class Generator>
    struct GuardingConfig: Generator::Params {

        using Made = Generator;
        using Params = typename Made::Params;
        using Opening = typename std::remove_reference_t<decltype(openingsOf(std::declval<Params&>()))>::value_type;

        bool colliders = true;// at Play
        float friction = 0.5f;

        static constexpr std::size_t maxCorners = 32, maxOpenings = 32;
        static constexpr float farthest = 100.f;// a corner from the origin, along each axis

        // nullopt when the object carries no such entry.
        [[nodiscard]] static std::optional<Config> read(const Object3D& object);
        void write(Object3D& object) const;
        static void erase(Object3D& object);

        [[nodiscard]] static bool is(const Object3D& object);
        // The generated group, or nullptr.
        [[nodiscard]] static Object3D* derivedGroup(const Object3D& owner);
        // The fence or rail that `object` is, or is a generated part of. Something the user put under one
        // is neither.
        [[nodiscard]] static const Object3D* ownerOf(const Object3D& object);

        // Makes the generated group under `owner` what this describes. The group's node stays the same.
        void syncDerived(Object3D& owner) const;

        // The openings there is room for.
        [[nodiscard]] std::vector<Opening> built() const;
        // The least width of one.
        [[nodiscard]] static float narrowest(const Opening&) { return 0.3f; }

        // ------------------------------------------------ the line it stands on. The openings keep their
        // places as well as they can.

        [[nodiscard]] std::size_t sideCount() const;
        [[nodiscard]] float sideLength(std::size_t side) const;

        // One more corner: past the last one, square to the last side and towards the back, or on a closed
        // line in the middle of its last side.
        void addCorner();
        // One more corner in the middle of a side.
        void splitSide(std::size_t side);
        // Two corners are kept.
        void removeCorner(std::size_t corner);
        // An opening beside it keeps its distance to the corner at the other end of its side.
        void moveCorner(std::size_t corner, const Vector2& to);
        // The same line the other way along, so that front and back change places.
        void turnRound();

        // The closed rectangle round the corners, its front outside. A straight line gets 3 m behind it.
        void makeRectangle();
        // Its size along x and z when the line is one that lies along the axes.
        [[nodiscard]] std::optional<Vector2> rectangle() const;
        void resizeRectangle(const Vector2& size);

        bool operator==(const GuardingConfig&) const = default;
    };

    struct SafetyFenceConfig: GuardingConfig<SafetyFenceConfig, industrial::SafetyFence> {

        static constexpr const char* userDataKey = "safetyFence";
        static constexpr const char* derivedKey = "safetyFenceDerived";

        [[nodiscard]] std::string encode() const;
        [[nodiscard]] static std::optional<SafetyFenceConfig> decode(const std::string& text);

        // Within the inspector's limits. The same config gives the same fence.
        [[nodiscard]] Params params() const;

        bool operator==(const SafetyFenceConfig&) const = default;
    };

    struct GuardRailConfig: GuardingConfig<GuardRailConfig, industrial::GuardRail> {

        static constexpr const char* userDataKey = "guardRail";
        static constexpr const char* derivedKey = "guardRailDerived";

        [[nodiscard]] std::string encode() const;
        [[nodiscard]] static std::optional<GuardRailConfig> decode(const std::string& text);

        // Within the inspector's limits. The same config gives the same rail.
        [[nodiscard]] Params params() const;

        bool operator==(const GuardRailConfig&) const = default;
    };

    // For a garden, a farm or along a boundary.
    struct FenceConfig: GuardingConfig<FenceConfig, terrain::Fence> {

        static constexpr const char* userDataKey = "fence";
        static constexpr const char* derivedKey = "fenceDerived";

        [[nodiscard]] std::string encode() const;
        [[nodiscard]] static std::optional<FenceConfig> decode(const std::string& text);

        // Within the inspector's limits, and without the sides that would make it longer than `longest`. The
        // same config gives the same fence.
        [[nodiscard]] Params params() const;
        static constexpr float longest = 1000.f;

        [[nodiscard]] static float narrowest(const Opening& gate) { return gate.twoLeaves ? 1.2f : 0.6f; }

        // Another style in its usual height, spacing, finish and colour, on the same line.
        void restyle(terrain::Fence::Style to);
        // Painted, or bare wood or zinc, in the usual colour of that.
        void refinish(bool paint);

        bool operator==(const FenceConfig&) const = default;
    };

    extern template struct GuardingConfig<SafetyFenceConfig, industrial::SafetyFence>;
    extern template struct GuardingConfig<GuardRailConfig, industrial::GuardRail>;
    extern template struct GuardingConfig<FenceConfig, terrain::Fence>;

}// namespace threepp::editor

#endif//THREEPP_EDITOR_GUARDINGCONFIG_HPP
