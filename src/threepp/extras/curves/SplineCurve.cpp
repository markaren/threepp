
#include "threepp/extras/curves/SplineCurve.hpp"

#include "threepp/extras/core/Interpolations.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

using namespace threepp;

SplineCurve::SplineCurve(std::vector<Vector2> points)
    : points(std::move(points)) {}


void SplineCurve::getPoint(float t, Vector2& point) const {

    if (points.empty()) throw std::logic_error("SplineCurve: a curve without points has no point to give");

    const auto p = static_cast<float>(points.size() - 1) * t;

    const auto intPoint = static_cast<size_t>(std::floor(p));
    const auto weight = p - static_cast<float>(intPoint);

    const auto p0 = points[intPoint == 0 ? intPoint : intPoint - 1];
    const auto p1 = points[intPoint];
    const auto p2 = points[std::min(intPoint + 1, points.size() - 1)];
    const auto p3 = points[std::min(intPoint + 2, points.size() - 1)];

    point.set(
            interpolants::CatmullRom(weight, p0.x, p1.x, p2.x, p3.x),
            interpolants::CatmullRom(weight, p0.y, p1.y, p2.y, p3.y));
}
