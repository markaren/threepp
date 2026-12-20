// What HumanoidRig knows about a skeleton, and the pose the character code solves before writing it
// to the bones. Everything is in the body's frame, which is the root node's turned to the front:
// +Y up, +Z forward, +X the character's left.

#ifndef THREEPP_HUMANOIDRIGDATA_HPP
#define THREEPP_HUMANOIDRIGDATA_HPP

#include "threepp/extras/character/HumanoidRig.hpp"

#include "CharacterMath.hpp"

#include "threepp/core/Object3D.hpp"

namespace threepp {

    struct HumanoidRig::Data {

        // The body's frame in the scene, the root where it is now.
        [[nodiscard]] Matrix4 world() const {
            Matrix4 turn;
            turn.makeRotationFromQuaternion(Quaternion(facing.x, facing.y, facing.z, facing.w));
            return Matrix4(*root->matrixWorld).multiply(turn);
        }

        struct Bone {
            Object3D* node = nullptr;
            int parent = -1;               // the mapped joint above it
            Vector3 position;              // rest
            character::Quat rotation;      // rest
            character::Quat fromParent;    // parent joint's frame -> this bone's parent node's frame
            Vector3 offset;                // from the parent joint, in the parent joint's frame
            // Rest frame of a limb: y along the bone, z the way the joint folds.
            character::Quat aimed;
        };

        struct Finger {
            Object3D* node = nullptr;
            character::Quat local;// rest, parent-relative
            Vector3 axis;         // what it curls about, in its own frame
            bool thumb = false;
            int digit = 0, segment = 0;
        };

        Object3D* root = nullptr;
        character::Quat facing;// the body's frame in the root's: some models face -Z
        std::array<Bone, JointCount> bones;
        std::array<Finger, kFingerBones> fingers;

        // The pelvis' parent node: position in the body's frame -> the node's own units.
        Matrix4 pelvisParentInverse;

        float thigh = 0.f, calf = 0.f, hipHeight = 0.f, ankleHeight = 0.f;
        float ball = 0.f;// ankle to ball, along the ground
        float heel = 0.f;// ankle to the back of the heel
        float toe = 0.f; // ball to the tip
    };

}// namespace threepp

#endif//THREEPP_HUMANOIDRIGDATA_HPP
