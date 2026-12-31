// How much each vertex of a mesh follows each bone of a skeleton: what lets a figure bend.
//
//   auto weights = skinWeights(*geometry, *skeleton);
//   weights.of(vertex)[tail] = 0.f;     // change them as you like
//   setSkinWeights(*geometry, weights); // the four strongest of each vertex, as a SkinnedMesh reads them
//   carryWeights(*geometry, *coat);     // and the coat goes along
//
// Each vertex is held by the nearest bone that it can see from inside the body, so nothing reaches across a gap: a finger
// does not pull at the next one, nor a hand at the hip it hangs beside. A thin arm holds little of the thick chest that it
// hangs by, and what is thicker than its neck, as a head is, goes with the last bone as one thing. From there the hold
// spreads over the surface as heat does, until one bone goes over into the next about as softly as the limb is thick (Baran
// and Popovic 2007, "Automatic Rigging and Animation of 3D Characters").
//
// Any mesh will do. It may be of many pieces and have holes, and vertices at the same place, as along a seam of the
// texture, get the same weights.

#ifndef THREEPP_SKINWEIGHTS_HPP
#define THREEPP_SKINWEIGHTS_HPP

#include "threepp/math/Vector3.hpp"

#include <cstddef>
#include <map>
#include <span>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class Skeleton;

    struct SkinWeights {
        int bones = 0;
        std::vector<float> values;// for each vertex one number for each bone

        [[nodiscard]] std::span<float> of(std::size_t vertex) { return std::span(values).subspan(vertex * static_cast<std::size_t>(bones), static_cast<std::size_t>(bones)); }
        [[nodiscard]] std::span<const float> of(std::size_t vertex) const { return std::span(values).subspan(vertex * static_cast<std::size_t>(bones), static_cast<std::size_t>(bones)); }
    };

    // A piece of the skin, and the bones that hold it.
    struct SkinPart {
        std::vector<int> bones;
        std::vector<float> share;// how much of each vertex is of this piece: 0 to 1, and 1 for all the pieces together
        float soft = 1.f;        // so many times as softly as the rest they go over into each other
    };

    struct SkinOptions {
        // How softly one bone goes over into the next. Half of it bends more sharply, and takes half as long about it.
        float soft = 1.f;
        // Where bones end, by their number in the skeleton. The others run to every joint that comes next, and the last one of
        // a limb as far as the limb goes.
        std::map<int, Vector3> ends;
        // Bones that hold nothing: those that you give a share yourself afterwards, such as a cheek or a belly. A jaw is best
        // done so too: its joint is in the middle of the head, and by itself it would take half the face along. A root that
        // stands on the floor is left out without being asked. One that a piece in `parts` names holds that all the same.
        std::vector<int> leaveOut;
        // Which bones each vertex may be held by, one number for each bone and vertex, 0 for no; empty: any. Where two such
        // regions meet, their bones still go over into each other. A vertex that no bone may hold follows those round it.
        std::vector<unsigned char> allow;
        // The pieces that the skin is made of, where that is known, as sdf::Parts::held() tells it. Each is held by its own bones
        // as if there were no others, and where two of them meet, the one goes over into the other just as their shares do: a
        // belly does not go along with the leg beside it, however near that is. Bones that no piece has hold nothing.
        std::vector<SkinPart> parts;
    };

    // The skeleton is taken as it was bound, and the geometry as standing in the same place. Throws std::invalid_argument if
    // there is no surface or no bone, or the options don't fit.
    [[nodiscard]] SkinWeights skinWeights(const BufferGeometry& geometry, const Skeleton& skeleton, const SkinOptions& options = {});

    // Gives the geometry a skinIndex and a skinWeight: the four strongest of each vertex, adding up to 1. What the fifth has
    // is taken off them all, so that nothing jumps where one bone takes over from another. Throws std::invalid_argument if a
    // vertex follows no bone at all.
    void setSkinWeights(BufferGeometry& geometry, const SkinWeights& weights);

    // The other way round, for a skeleton of so many bones.
    [[nodiscard]] SkinWeights getSkinWeights(const BufferGeometry& geometry, int bones);

    struct CarryOptions {
        // What is further from the skin than this goes only by the rest of its own surface, as the hem of a stiff coat does by
        // the coat. 0: everything goes by the skin.
        float reach = 0.f;
        // One place for each vertex, if given, to take its weights from instead of from where it is itself. With its root for
        // each vertex of a hair, the hair stays as stiff as it is.
        std::vector<Vector3> from;
    };

    // Gives another geometry, standing in the same place, the skinIndex and skinWeight that `skin` has where it is nearest:
    // a lighter version of the same figure, its clothes, its hair. What lies on the skin moves with it, and what hangs loose
    // moves the more evenly the further off it is. A sleeve goes by the arm in it and not by the body beside it.
    void carryWeights(const BufferGeometry& skin, BufferGeometry& to, const CarryOptions& options = {});

}// namespace threepp

#endif//THREEPP_SKINWEIGHTS_HPP
