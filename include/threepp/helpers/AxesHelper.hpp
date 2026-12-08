
#ifndef THREEPP_AXESHELPER_HPP
#define THREEPP_AXESHELPER_HPP

#include "threepp/objects/LineSegments.hpp"

#include <memory>

namespace threepp {

    class AxesHelper: public LineSegments {

    public:
        static std::shared_ptr<AxesHelper> create(float size);

    protected:
        explicit AxesHelper(float size);

        std::shared_ptr<Object3D> createDefault() override;
    };

}// namespace threepp

#endif//THREEPP_AXESHELPER_HPP
