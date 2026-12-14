// https://github.com/mrdoob/three.js/blob/r129/src/helpers/DirectionalLightHelper.js

#ifndef THREEPP_DIRECTIONALLIGHTHELPER_HPP
#define THREEPP_DIRECTIONALLIGHTHELPER_HPP

#include "threepp/core/ObjectRef.hpp"
#include "threepp/math/Color.hpp"

namespace threepp {

    class Line;
    class DirectionalLight;

    class DirectionalLightHelper: public Object3D {

    public:
        void update();

        void updateMatrixWorld(bool force = false) override;

        static std::shared_ptr<DirectionalLightHelper> create(
                DirectionalLight& light,
                float size = 1,
                std::optional<Color> color = std::nullopt);

    private:
        std::optional<Color> color;

        ObjectRef<DirectionalLight> light;
        std::shared_ptr<Line> lightPlane;
        std::shared_ptr<Line> targetLine;

        DirectionalLightHelper(DirectionalLight& light, float size, std::optional<Color> color);
    };

}// namespace threepp

#endif//THREEPP_DIRECTIONALLIGHTHELPER_HPP
