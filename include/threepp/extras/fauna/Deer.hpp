// Red deer, generated from a seed, and one that moves: a stag, a hind or a calf.
//
//   auto deer = std::make_shared<fauna::Deer>(fauna::DeerParams{}, solid);
//   deer->place({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f});
//   deer->act(fauna::Deer::Act::Graze, 8.f).act(fauna::Deer::Act::Watch, 3.f).go({{4.f, 0.f, 9.f}}, 1.2f).go({{0.f, 0.f, 40.f}}, 9.f);
//   scene.add(deer);
//   ...
//   deer->update(dt);// each frame
//
// It is sculpted as a solid (Sdf.hpp) and dressed in hairs, and both are baked into the textures of a light skin (Unwrap.hpp,
// Bake.hpp) that bends with one set of bones (SkinWeights.hpp). Near by it wears hairs of its own on top of that, and far off
// the skin alone. Making one takes some seconds; a herd shares a few bodies, each deer with bones of its own:
//
//   const auto hind = std::make_shared<const fauna::DeerBody>(fauna::makeDeer({.kind = fauna::DeerKind::Hind}));
//   for (int i = 0; i < 6; ++i) herd.push_back(std::make_shared<fauna::Deer>(hind, solid, i));
//
// It walks, trots or gallops as its speed asks for, on whatever `solid` says there is, and it plants its feet there: a hoof
// that carries it stays where it was put until it is lifted.

#ifndef THREEPP_EXTRAS_FAUNA_DEER_HPP
#define THREEPP_EXTRAS_FAUNA_DEER_HPP

#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Group.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class LOD;
    class MeshPhysicalMaterial;

}// namespace threepp

namespace threepp::fauna {

    enum class DeerKind {
        Stag,// with antlers, and a mane on its neck
        Hind,
        Calf// of its first summer
    };

    struct DeerParams {
        std::uint64_t seed = 0;
        DeerKind kind = DeerKind::Stag;
        float height = 0.f;  // at the withers (m); 0: as is usual for its kind, 1.22, 1.08 and 0.72
        float winter = 0.35f;// its coat: 0 the summer's, short and red; 1 the winter's, long and grey brown. A calf has its spots in summer
        int points = 12;     // of a stag's antlers, 6 to 14 on both together
        int texture = 2048;  // texels to a side of its pictures

        bool operator==(const DeerParams&) const = default;
    };

    // The bones. They have no turn at rest, where it stands square with its nose along +z, its back up y and the middle
    // between its four hooves at the origin; each is a place in the mesh to turn about.
    struct DeerRig {
        enum Joint {
            Pelvis,
            Loin,
            Back,
            Chest,
            NeckLow,
            NeckMid,
            NeckTop,
            Head,
            Jaw,
            EarLeft,
            EarRight,
            LidLeft,
            LidRight,
            BladeLeft,// the shoulder blade, which slides on the ribs
            ArmLeft,
            ForearmLeft,
            ShinLeft,// below the wrist, which looks like a knee
            PasternLeft,
            HoofLeft,
            BladeRight,
            ArmRight,
            ForearmRight,
            ShinRight,
            PasternRight,
            HoofRight,
            ThighLeft,
            GaskinLeft,
            HockLeft,// below the heel
            HindPasternLeft,
            HindHoofLeft,
            ThighRight,
            GaskinRight,
            HockRight,
            HindPasternRight,
            HindHoofRight,
            Tail,
            TailTip,
            FlankLeft,// the loose skin before the knee, which goes some of the way with it
            FlankRight,
            count
        };

        std::array<Vector3, count> rest;
        std::array<Vector3, 4> soles;// under the middle of each hoof: the hands' and the feet's, the left one first
        Vector3 muzzle;              // the front of its lips
        Vector3 gaze, lids, ear;     // the way the left eye looks, along its lids to the nose, and along the left ear
        float tail = 0.f;            // how far up the tail is, from where it hangs (rad)
    };

    // The parts of one. All have skin indices and weights for the rig's bones.
    struct DeerBody {
        struct Level {
            std::shared_ptr<BufferGeometry> skin, fur, eyes;// there is no fur on the farthest
        };
        std::array<Level, 4> levels;// from the finest
        std::shared_ptr<MeshPhysicalMaterial> skin, fur, eyes;
        DeerRig rig;
        DeerParams params;
        float height = 0.f;// at the withers (m)
    };

    DeerBody makeDeer(const DeerParams& params);

    class Deer: public Group {

    public:
        // How far a point is from the ground, below zero under it (m), in this object's frame.
        using Solid = std::function<float(const Vector3&)>;

        enum class Act {
            Stand,// at ease, looking about, an ear turning here and there
            Graze,// its muzzle in the grass, a step now and then
            Watch,// neck up and still, both ears where it looks
            Roar  // a stag in the rut: neck out, mouth open
        };

        // Without `solid` it walks on the plane y = 0.
        explicit Deer(const DeerParams& params = {}, Solid solid = {});
        // One of many with the same body. `seed` is for what it does by itself, so that no two do it at once.
        explicit Deer(std::shared_ptr<const DeerBody> body, Solid solid = {}, std::uint64_t seed = 0);
        ~Deer() override;

        // Puts it there at once, on the ground under or over `at`, and forgets what it was to do.
        void place(const Vector3& at, const Vector3& heading);

        // What to do next, after all that was asked for before. When there is no more it goes on with the last thing.
        Deer& act(Act what, float seconds);
        // Through these places, on the ground at each, at `speed` (m/s): it walks up to about 2, trots up to about 5 and
        // gallops beyond. It gets up to that speed and slows down before the last of them.
        Deer& go(const std::vector<Vector3>& way, float speed = 1.2f);
        // Drops all that is left to do. If it is on its way it stops as soon as it can.
        void clear();
        [[nodiscard]] bool busy() const;

        // Something for it to keep an eye on; without it, it looks about by itself.
        void watch(const std::optional<Vector3>& what);

        void update(float dt);

        // Where a joint is now, and where the sole of a hoof is and whether it carries: 0 and 1 the front ones, 2 and 3 the
        // hind ones, the left one first. In this object's frame.
        [[nodiscard]] Vector3 joint(DeerRig::Joint which) const;
        [[nodiscard]] Vector3 sole(int foot) const;
        [[nodiscard]] bool planted(int foot) const;
        // How fast it goes (m/s).
        [[nodiscard]] float speed() const;

        [[nodiscard]] const DeerBody& body() const;
        // Holds its levels, and is kept where it is.
        [[nodiscard]] LOD& levels();

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::fauna

#endif//THREEPP_EXTRAS_FAUNA_DEER_HPP
