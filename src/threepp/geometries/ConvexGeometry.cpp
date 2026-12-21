
#include "threepp/geometries/ConvexGeometry.hpp"

#include "threepp/math/Box3.hpp"

#include "quickhull.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <random>

using namespace threepp;

namespace {

    constexpr std::size_t dim = 3;
    using Points = std::vector<std::array<double, dim>>;
    using Hull = quick_hull<typename Points::const_iterator>;

    // The quickhull takes its points to be in general position. Those of a box,
    // a cylinder or a sphere are not: many share a plane or a line, to within the
    // rounding of a float. So it works on points brought to unit size and moved
    // by up to half of `jitter`, well above that rounding and well below sight;
    // the geometry is made of the points as given. The moves are the same in
    // every run.
    constexpr double jitter = 1e-6;
    constexpr double eps = 1e-13;

    // How far `points` reach from a common plane, as their four farthest apart tell.
    double thickness(const Hull::point_list& simplex) {

        std::array<std::array<double, dim>, dim> edge{};
        const auto& origin = *simplex.front();
        auto it = std::next(simplex.begin());
        for (auto& e : edge) {
            const auto& p = **it++;
            for (std::size_t k = 0; k < dim; ++k) e[k] = p[k] - origin[k];
        }

        const auto& [a, b, c] = edge;
        const std::array<double, dim> n{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        const double area = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);

        return area > 0 ? std::abs(n[0] * c[0] + n[1] * c[1] + n[2] * c[2]) / area : 0;
    }

}// namespace

struct ConvexGeometry::Impl {

    std::vector<Vector3> given;// without duplicates, in the order of `points`
    Points points;
    Hull::facets facets;

    // from the given points to `points`, and how far rounding may put one outside
    std::array<double, dim> middle{};
    double size = 0;
    double ownTolerance = 0;

    explicit Impl(const std::vector<Vector3>& _points): given(_points) {

        const auto key = [](const Vector3& v) { return std::array<float, dim>{v.x, v.y, v.z}; };
        if (!std::ranges::all_of(given, [](const Vector3& v) { return std::isfinite(v.x + v.y + v.z); })) {
            throw std::runtime_error("[ConvexHull] a point is not finite");
        }
        std::ranges::sort(given, {}, key);
        given.erase(std::unique(given.begin(), given.end()), given.end());

        double farthest = 0;
        if (!given.empty()) {

            Box3 box;
            box.setFromPoints(given);
            for (std::size_t k = 0; k < dim; ++k) {
                const double lo = box.min()[k], hi = box.max()[k];
                middle[k] = (lo + hi) / 2;
                size = std::max(size, hi - lo);
                farthest = std::max({farthest, std::abs(lo), std::abs(hi)});
            }
        }
        if (given.size() < dim + 1 || !(size > 0)) {
            throw std::runtime_error("[ConvexHull] degenerated input set");
        }
        ownTolerance = jitter + farthest / size * std::numeric_limits<float>::epsilon();

        std::mt19937 random(1);
        const auto move = [&random] { return jitter * (random() / 4294967296.0 - 0.5); };

        points.reserve(given.size());
        for (const auto& p : given) {
            auto& q = points.emplace_back(unit(p));
            for (auto& x : q) x += move();
        }

        Hull qh{dim, eps};
        qh.add_points(std::cbegin(points), std::cend(points));

        auto initial_simplex = qh.get_affine_basis();
        if (initial_simplex.size() < dim + 1 || thickness(initial_simplex) < 4 * ownTolerance) {
            throw std::runtime_error("[ConvexHull] degenerated input set");
        }

        qh.create_initial_simplex(std::cbegin(initial_simplex), std::prev(std::cend(initial_simplex)));
        qh.create_convex_hull();
        if (!qh.check()) {
            throw std::runtime_error("[ConvexHull] resulted structure is not convex (generally due to precision errors)");
        }

        facets = std::move(qh.facets_);
    }

    [[nodiscard]] std::array<double, dim> unit(const Vector3& v) const {

        return {(v.x - middle[0]) / size, (v.y - middle[1]) / size, (v.z - middle[2]) / size};
    }

    [[nodiscard]] bool containsPoint(const Vector3& v, std::optional<float> tolerance) const {

        const auto p = unit(v);
        const double limit = tolerance ? *tolerance / size : ownTolerance;

        return std::ranges::none_of(facets, [&](const auto& f) { return f.distance(p.begin()) > limit; });
    }
};


ConvexGeometry::ConvexGeometry(const std::vector<Vector3>& _points)
    : pimpl_(std::make_unique<Impl>(_points)) {

    // buffers

    std::vector<float> vertices;
    std::vector<float> normals;

    const auto& facets = pimpl_->facets;
    for (const auto& f : facets) {
        const auto& n = f.normal_;

        // One normal PER VERTEX, not per facet. This used to push a single
        // normal per facet while pushing one position per facet vertex, so
        // "normal" came out at a third the length of "position" (8 vs 24 for a
        // simple hull) and anything binding both as per-vertex attributes read
        // the normal buffer out of bounds. The hull is flat-shaded, so every
        // vertex of a facet simply repeats that facet's normal.
        for (const auto& it : f.vertices_) {
            const auto& v = pimpl_->given[it - pimpl_->points.cbegin()];
            vertices.insert(vertices.end(), {v.x, v.y, v.z});
            normals.insert(normals.end(), {static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2])});
        }
    }

    // build geometry

    this->setAttribute("position", FloatBufferAttribute::create(vertices, 3));
    this->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
}

// Defined out-of-line here, where Impl is complete, so the unique_ptr<Impl>
// deleter is instantiated in this TU rather than at every use site. Without
// this, holders that construct a shared_ptr<ConvexGeometry> from a raw pointer
// in a TU that only sees the forward-declared Impl (e.g. the pybind11 bindings)
// fail with "invalid application of sizeof to incomplete type".
ConvexGeometry::~ConvexGeometry() = default;

std::shared_ptr<ConvexGeometry> ConvexGeometry::create(const std::vector<Vector3>& points) {

    return std::shared_ptr<ConvexGeometry>(new ConvexGeometry(points));
}

bool ConvexGeometry::containsPoint(const Vector3& v, std::optional<float> tolerance) const {

    return pimpl_->containsPoint(v, tolerance);
}

const std::string& ConvexGeometry::type() const {

    static const std::string typeName = "ConvexGeometry";
    return typeName;
}
