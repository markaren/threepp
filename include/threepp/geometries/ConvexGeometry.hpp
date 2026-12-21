// https://github.com/mrdoob/three.js/blob/r150/examples/jsm/geometries/ConvexGeometry.js

#ifndef THREEPP_CONVEXGEOMETRY_HPP
#define THREEPP_CONVEXGEOMETRY_HPP

#include "threepp/core/BufferGeometry.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace threepp {

    class ConvexGeometry: public BufferGeometry {

    public:
        // True if `v` lies in the hull, or outside by no more than `tolerance`.
        // A negative tolerance asks for `v` to lie at least that far inside.
        // Without one, the hull's own is used, the rounding of its points: a
        // millionth of its size, or more far from the origin.
        [[nodiscard]] bool containsPoint(const Vector3& v, std::optional<float> tolerance = std::nullopt) const;

        [[nodiscard]] const std::string& type() const override;

        ~ConvexGeometry() override;

        static std::shared_ptr<ConvexGeometry> create(const std::vector<Vector3>& points);

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;

        explicit ConvexGeometry(const std::vector<Vector3>& points);
    };

}// namespace threepp

#endif//THREEPP_CONVEXGEOMETRY_HPP
