// The two routines a control step stands on: the distance between convex solids,
// and the quadratic program. Each is held against an answer found another way.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/kinematics/ConvexDistance.hpp"
#include "threepp/extras/kinematics/QuadraticProgram.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/math/Quaternion.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace threepp;
using namespace threepp::detail;
using Catch::Matchers::WithinAbs;

namespace {

    std::mt19937 rng(3);

    double uniform(double from, double to) {
        return from + (to - from) * static_cast<double>(rng() % 1000001) / 1e6;
    }

    IkFrame anywhere() {
        Quaternion q(static_cast<float>(uniform(-1, 1)), static_cast<float>(uniform(-1, 1)),
                     static_cast<float>(uniform(-1, 1)), static_cast<float>(uniform(-1, 1)));
        Matrix4 m;
        m.makeRotationFromQuaternion(q.normalize());
        m.setPosition(static_cast<float>(uniform(-1, 1)), static_cast<float>(uniform(-1, 1)), static_cast<float>(uniform(-1, 1)));
        return IkFrame::from(m);
    }

    // How far the shape reaches along `direction`.
    double reach(const ConvexShape& shape, const IkFrame& frame, const IkVector& direction) {
        return ikDot(convexSupport(shape, frame, direction), direction) + shape.radius;
    }

}// namespace

TEST_CASE("The distance from a ball to a box is the one geometry gives") {

    const Vector3 size(.5f, .3f, .9f);
    for (int i = 0; i < 2000; ++i) {
        const auto ball = anywhere(), box = anywhere();
        IkVector guess{};
        const auto gap = convexDistance(ConvexShape::sphere(0.05f), ball, ConvexShape::box(size), box, guess);

        const auto c = ikMinus(ball.origin, box.origin);
        double d = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double out = std::max(0.0, std::abs(ikDot(box.axes[k], c)) - size[static_cast<unsigned>(k)] / 2.0);
            d += out * out;
        }
        REQUIRE_THAT(gap.distance, WithinAbs(std::sqrt(d) - 0.05, 1e-5));
    }
}

TEST_CASE("Two hulls are as far apart as the planes that part them") {

    // The nearest points are an upper bound on the distance and a plane square to
    // the line between them a lower one. Where the two meet there is nothing left to
    // argue about.
    const auto a = ConvexShape::box({.4f, .6f, .2f});
    const auto b = ConvexShape::capsule({0.f, -.3f, 0.f}, {0.f, .3f, .1f}, .07f);
    int apart = 0;
    for (int i = 0; i < 2000; ++i) {
        const auto fa = anywhere(), fb = anywhere();
        IkVector guess{};
        const auto gap = convexDistance(a, fa, b, fb, guess);
        if (gap.distance < 1e-3) continue;
        ++apart;
        const IkVector back{-gap.normal[0], -gap.normal[1], -gap.normal[2]};
        const double between = -reach(a, fa, back) - reach(b, fb, gap.normal);
        const auto line = ikMinus(gap.onFirst, gap.onSecond);
        REQUIRE_THAT(between, WithinAbs(gap.distance, 1e-5));
        REQUIRE_THAT(std::sqrt(ikDot(line, line)), WithinAbs(gap.distance, 1e-5));
        REQUIRE(ikDot(line, gap.normal) > 0.0);
    }
    CHECK(apart > 1000);
}

TEST_CASE("A hull holds every point it was made from") {

    const auto geometry = SphereGeometry::create(0.1f, 48, 32);
    const auto hull = ConvexShape::hull(*geometry, Matrix4().makeScale(1.f, 2.f, 1.f));
    CHECK(hull.points.size() <= 100);
    CHECK(hull.radius < 0.02f);

    const auto position = geometry->getAttribute<float>("position");
    for (int i = 0; i < static_cast<int>(position->count()); ++i) {
        IkVector guess{};
        const Vector3 p(position->getX(i), 2.f * position->getY(i), position->getZ(i));
        REQUIRE(convexDistance({{p}, 0.f}, {}, hull, {}, guess).distance < 1e-3);
    }
}

TEST_CASE("The quadratic program ends at the minimum") {

    // Held against coordinate ascent on the dual, which is slow, short, and has
    // nothing in common with the method under test.
    QuadraticProgram program;
    for (int problem = 0; problem < 400; ++problem) {

        const size_t n = 2 + rng() % 8;
        program.reset(n);
        std::vector<double> diagonal(n), inside(n);
        for (size_t i = 0; i < n; ++i) {
            // A diagonal H keeps the reference simple; the turned rows below make
            // the problem as coupled as any.
            diagonal[i] = uniform(0.2, 2.0);
            program.H[i * n + i] = diagonal[i];
            program.g[i] = uniform(-3, 3);
            inside[i] = uniform(-.3, .3);
        }

        std::vector<std::vector<double>> rows;
        std::vector<double> least;
        for (size_t i = 0; i < n; ++i) {
            std::vector<double> unit(n);
            if (rng() % 3) {
                unit[i] = 1.0;
                least.push_back(program.lower[i] = inside[i] - uniform(0, .5));
                rows.push_back(unit);
            }
            if (rng() % 3) {
                unit[i] = -1.0;
                program.upper[i] = inside[i] + uniform(0, .5);
                least.push_back(-program.upper[i]);
                rows.push_back(unit);
            }
        }
        for (auto k = rng() % 10; k > 0; --k) {
            std::vector<double> row(n);
            double s = 0.0;
            for (size_t i = 0; i < n; ++i) {
                row[i] = uniform(-1, 1);
                s += row[i] * inside[i];
            }
            least.push_back(s - uniform(0, .3));
            std::ranges::copy(row, program.addRow(least.back()));
            rows.push_back(row);
        }

        std::vector<double> x;
        REQUIRE(program.solve(x));

        std::vector<double> y(n), pull(rows.size());
        for (size_t i = 0; i < n; ++i) y[i] = program.g[i] / diagonal[i];
        for (int sweep = 0; sweep < 5000; ++sweep) {
            for (size_t r = 0; r < rows.size(); ++r) {
                double s = least[r], d = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    s -= rows[r][i] * y[i];
                    d += rows[r][i] * rows[r][i] / diagonal[i];
                }
                const double to = std::max(0.0, pull[r] + s / d);
                for (size_t i = 0; i < n; ++i) y[i] += (to - pull[r]) * rows[r][i] / diagonal[i];
                pull[r] = to;
            }
        }

        const auto cost = [&](const std::vector<double>& v) {
            double c = 0.0;
            for (size_t i = 0; i < n; ++i) c += 0.5 * diagonal[i] * v[i] * v[i] - program.g[i] * v[i];
            return c;
        };
        INFO("problem " << problem);
        REQUIRE_THAT(cost(x), WithinAbs(cost(y), 1e-3));
        for (size_t r = 0; r < rows.size(); ++r) {
            double s = -least[r];
            for (size_t i = 0; i < n; ++i) s += rows[r][i] * x[i];
            REQUIRE(s > -1e-8);
        }
    }

    // And it says so when there is none.
    program.reset(1);
    program.H[0] = 1.0;
    program.lower[0] = 1.0;
    *program.addRow(0.0) = -1.0;
    std::vector<double> x;
    CHECK_FALSE(program.solve(x));
}
