// Which bone of a skinned model is which part of a human body.
//
// find() reads the names used by the common rigs (game-engine style "upperarm_l", Mixamo's
// "mixamorig:LeftArm", and the like) and measures the skeleton in the pose its skin was bound in, which
// should be standing, arms out (T) or lowered (A). It may face any of the four ways; a body is moved and
// measured as if it faced +Z.

#ifndef THREEPP_HUMANOIDRIG_HPP
#define THREEPP_HUMANOIDRIG_HPP

#include "threepp/math/Vector3.hpp"

#include <array>
#include <memory>
#include <string>

namespace threepp {

    class Object3D;

    class HumanoidRig {

    public:
        enum Joint : int {
            Pelvis,
            Spine1,
            Spine2,
            Spine3,
            Neck,
            Head,
            ClavicleL,
            UpperArmL,
            LowerArmL,
            HandL,
            ThighL,
            CalfL,
            FootL,
            ToeL,
            ClavicleR,
            UpperArmR,
            LowerArmR,
            HandR,
            ThighR,
            CalfR,
            FootR,
            ToeR,
            JointCount
        };

        // Thumb, index, middle, ring, little: three bones each, left hand first.
        static constexpr int kFingerBones = 30;

        // Null when the model has no skeleton with two arms, two legs and a head; `problem` then says
        // what is missing. Spine2, Spine3, the neck, the clavicles, the toes and the fingers may be absent.
        static std::unique_ptr<HumanoidRig> find(Object3D& root, std::string* problem = nullptr);

        ~HumanoidRig();

        [[nodiscard]] Object3D& root() const;

        // The node of a joint, or null.
        [[nodiscard]] Object3D* node(Joint joint) const;

        // Where a joint is in the rest pose, in the root's frame turned so that the body faces +Z.
        [[nodiscard]] const Vector3& restPosition(Joint joint) const;

        // Hip to ankle, hip height and height of the ankle over the sole, in the root's units.
        [[nodiscard]] float legLength() const;
        [[nodiscard]] float hipHeight() const;
        [[nodiscard]] float ankleHeight() const;

        struct Data;
        [[nodiscard]] Data& data() const { return *data_; }

    private:
        HumanoidRig();
        std::unique_ptr<Data> data_;
    };

}// namespace threepp

#endif//THREEPP_HUMANOIDRIG_HPP
