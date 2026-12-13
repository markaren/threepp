// https://github.com/mrdoob/three.js/blob/dev/src/helpers/Box3Helper.js

#ifndef THREEPP_BOX3HELPER_HPP
#define THREEPP_BOX3HELPER_HPP

#include "threepp/objects/LineSegments.hpp"

namespace threepp {

    class Box3Helper: public LineSegments {

    public:
        void updateMatrixWorld(bool force) override;

        // Draws `box` as it is at every updateMatrixWorld(): it has to outlive
        // the helper.
        static std::shared_ptr<Box3Helper> create(const Box3& box, const Color& color = 0xffff00);

        // The same, with a share in the box.
        static std::shared_ptr<Box3Helper> create(std::shared_ptr<const Box3> box, const Color& color = 0xffff00);

    protected:
        Box3Helper(std::shared_ptr<const Box3> box, const Color& color);

    private:
        std::shared_ptr<const Box3> box;
    };

}// namespace threepp

#endif//THREEPP_BOX3HELPER_HPP
