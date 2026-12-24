// Litter that gives way. What moves among the fallen leaves pushes them aside, turns them over and draws some along behind it, the
// wind takes those that lie open to it, and each comes to rest on the pile again.
//
//   LooseLitter loose(bed);
//   for (const auto& field : fields) loose.add(field, Litter::OakLeaf);
//   ...
//   loose.push(pawBefore, pawNow, 0.008f);// each frame, for everything that moves among them
//   loose.update(dt);
//   for (const auto& field : fields) field->update(camera.position);
//
// A piece lies still, and costs nothing, until something reaches it. From then on it is a thin plate in the air: it falls no
// faster than a leaf does, flutters, slides and tips over on the bed, and when it has come to rest the bed is higher for it. The
// pieces do not feel each other on their way, only what has come to rest.

#ifndef THREEPP_EXTRAS_VEGETATION_LOOSELITTER_HPP
#define THREEPP_EXTRAS_VEGETATION_LOOSELITTER_HPP

#include "threepp/extras/vegetation/ForestLitter.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace threepp::vegetation {

    class ScatterField;

    class LooseLitter {

    public:
        // Which way the air goes at a place (m/s).
        using Air = std::function<Vector3(const Vector3& at)>;

        // The bed is kept, and changes as pieces leave it and come to rest on it.
        explicit LooseLitter(LitterBed& bed, std::uint64_t seed = 0);
        ~LooseLitter();

        // The copies in `field`, pieces of that kind lying on the bed, can move from now on. Needles and Crumbs are many small
        // things in one mesh: those stay where they are. `falls`: whether fall() may take one of its leaves.
        void add(const std::shared_ptr<ScatterField>& field, Litter kind, bool falls = true);

        // A ball that has gone from `from` to `to` since the last update: a paw, a boot, a tail. One that stands still moves
        // nothing. Said again for every update.
        void push(const Vector3& from, const Vector3& to, float radius);

        // The wind down among the leaves; none for still air. Leaves begin to go at about 1.5 m/s, most of them hold on to 4.
        void air(Air wind);

        // Lets a leaf go at `from`, high in a tree. It is one of those here, of which `unseen` says that no one will miss it where
        // it is, or one that others cover, so there are never more of them. False if none was found.
        bool fall(const Vector3& from, const std::function<bool(const Vector3&)>& unseen = {});

        // After the pushes of this step and before the fields' own update().
        void update(float dt);

        [[nodiscard]] size_t size() const;  // pieces
        [[nodiscard]] size_t moving() const;// of them, now

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp::vegetation

#endif//THREEPP_EXTRAS_VEGETATION_LOOSELITTER_HPP
