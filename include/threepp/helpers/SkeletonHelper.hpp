
#ifndef THREEPP_SKELETONHELPER_HPP
#define THREEPP_SKELETONHELPER_HPP

#include "threepp/core/ObjectRef.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Skeleton.hpp"

namespace threepp {

    class SkeletonHelper: public LineSegments {

    public:
        explicit SkeletonHelper(Object3D& skeleton);

        // The bones found below the skeleton when the helper was made. A pointer is
        // good for as long as its bone lives.
        [[nodiscard]] const std::vector<Bone*>& getBones() const;

        void updateMatrixWorld(bool force) override;

        static std::shared_ptr<SkeletonHelper> create(Object3D& skeleton) {

            return std::make_shared<SkeletonHelper>(skeleton);
        }

    private:
        ObjectRef<Object3D> root;
        std::vector<Bone*> bones;
        std::vector<ObjectRef<Bone>> links;// the bones a line is drawn to, in the order of the lines
    };

}// namespace threepp

#endif//THREEPP_SKELETONHELPER_HPP
