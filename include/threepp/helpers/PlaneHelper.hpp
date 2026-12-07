// https://github.com/mrdoob/three.js/blob/r129/src/helpers/PlaneHelper.js

#ifndef THREEPP_PLANEHELPER_HPP
#define THREEPP_PLANEHELPER_HPP

#include "threepp/objects/Line.hpp"

namespace threepp {

    class Mesh;

    class PlaneHelper: public Line {

    public:
        Plane plane;
        float size;

        void updateMatrixWorld(bool force) override;

        void copy(const Object3D& source, bool recursive = true) override;

        [[nodiscard]] bool isOwnPart(const Object3D& child) const override;

        static std::shared_ptr<PlaneHelper> create(const Plane& plane, float size = 1, const Color& color = 0xffff00);

    protected:
        PlaneHelper(const Plane& plane, float size, const Color& color);

        std::shared_ptr<Object3D> createDefault() override;

    private:
        std::shared_ptr<Mesh> mesh_;
    };

}// namespace threepp

#endif//THREEPP_PLANEHELPER_HPP
