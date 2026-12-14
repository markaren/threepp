// Shapes in units of the axes: polygons, circles, ellipses, rectangles, and how far a
// position may be off.

#include "Marks.hpp"

using namespace threepp;
using namespace threepp::plot;

namespace {

    using Outline = std::vector<std::pair<double, double>>;

    class ShapeMark: public Made<Drawing> {

    public:
        // Makes the outlines of it from its numbers. Throws if they are others.
        using Make = std::vector<Outline> (*)(const std::vector<Each>&);

        ShapeStyle style;
        Make make;
        std::vector<Each> numbers;
        std::vector<Outline> outlines;

        ShapeMark(Make make, std::vector<Each> numbers, ShapeStyle s): style(std::move(s)), make(make) {
            label_ = style.label;
            color_ = style.color;
            set(std::move(numbers));
        }

        void set(std::vector<Each> to) override {
            need(to.size() >= 2, "a shape is moved by its x and its y, at least");
            // What is left out at the end stays as it was: a radius, an angle.
            for (size_t i = to.size(); i < numbers.size(); ++i) to.push_back(numbers[i]);
            outlines = make(to);
            numbers = std::move(to);
            ++version_;
        }

        [[nodiscard]] int layer() const override { return 1; }

        void extend(Extent& e, const AxesState&) const override {
            for (const auto& outline : outlines) {
                for (const auto& [x, y] : outline) {
                    e.x.add(x);
                    e.y.add(y);
                }
            }
            e.x.tight = false;
        }

        [[nodiscard]] static Points placed(const Outline& outline, const Frame& f) {
            Points p;
            for (const auto& [x, y] : outline) p.push_back(f.at(x, y));
            return p;
        }

        void draw(const Frame& f) const override {
            for (const auto& outline : outlines) {
                Points p = placed(outline, f);
                if (style.opacity > 0.f && p.size() > 2) f.pen.polygon(p, f.color.faded(style.opacity));
                if (style.edge <= 0.f || p.size() < 2) continue;
                // On past where it began, so that there is no notch in that corner.
                const Vector2 first = p[0], second = p[1];
                p.push_back(first);
                p.push_back(first + (second - first) * 0.5f);
                f.pen.stroke(p, style.edge, f.color, style.dash);
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, f.color.faded(style.edge > 0.f ? 1.f : std::max(0.45f, style.opacity)), LegendKey::Kind::Box}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            if (label_.empty()) return;
            for (const auto& outline : outlines) {
                const Points p = placed(outline, f);
                bool inside = false;
                for (size_t i = 0, k = p.size() - 1; i < p.size(); k = i++) {
                    if ((p[i].y > pick.at.y) != (p[k].y > pick.at.y) && pick.at.x < (p[k].x - p[i].x) * (pick.at.y - p[i].y) / (p[k].y - p[i].y) + p[i].x) inside = !inside;
                }
                if (!inside) continue;
                r.rows.push_back({f.color, label_, "", LegendKey::Kind::Box});
                return;
            }
        }
    };

    // As many as the longest of them, where each has that many or one.
    size_t countOf(const std::vector<Each>& n) {
        size_t count = 1;
        for (const auto& v : n) {
            if (v.size() != 1) count = v.size();
        }
        for (const auto& v : n) need(v.size() == 1 || v.size() == count, "the numbers of a shape are one, or as many as the others: " + std::to_string(v.size()) + " and " + std::to_string(count));
        return count;
    }

    void addEllipse(std::vector<Outline>& out, double x, double y, double a, double b, double angle) {
        if (!std::isfinite(x + y + a + b + angle)) return;
        constexpr int sides = 96;
        const double c = std::cos(angle), s = std::sin(angle);
        auto& outline = out.emplace_back();
        for (int i = 0; i < sides; ++i) {
            const double turn = 2 * std::numbers::pi * i / sides, u = a * std::cos(turn), v = b * std::sin(turn);
            outline.emplace_back(x + u * c - v * s, y + u * s + v * c);
        }
    }

    std::vector<Outline> polygons(const std::vector<Each>& n) {
        need(n.size() == 2 && n[0].size() == n[1].size(), "a polygon is its x and its y, as many of each");
        std::vector<Outline> out(1);
        for (size_t i = 0; i < n[0].size(); ++i) {
            const double x = n[0].data()[i], y = n[1].data()[i];
            if (std::isfinite(x + y)) out.back().emplace_back(x, y);
            else if (!out.back().empty()) out.emplace_back();
        }
        if (out.back().empty()) out.pop_back();
        return out;
    }

    std::vector<Outline> circles(const std::vector<Each>& n) {
        need(n.size() == 3, "a circle is its x, its y and its radius");
        std::vector<Outline> out;
        for (size_t i = 0, count = countOf(n); i < count; ++i) addEllipse(out, n[0][i], n[1][i], n[2][i], n[2][i], 0);
        return out;
    }

    std::vector<Outline> ellipses(const std::vector<Each>& n) {
        need(n.size() == 5, "an ellipse is its x, its y, its two radii and its angle");
        std::vector<Outline> out;
        for (size_t i = 0, count = countOf(n); i < count; ++i) addEllipse(out, n[0][i], n[1][i], n[2][i], n[3][i], n[4][i]);
        return out;
    }

    std::vector<Outline> rectangles(const std::vector<Each>& n) {
        need(n.size() == 5, "a rectangle is the x and y of its middle, its length, its width and its angle");
        std::vector<Outline> out;
        for (size_t i = 0, count = countOf(n); i < count; ++i) {
            const double x = n[0][i], y = n[1][i], a = 0.5 * n[2][i], b = 0.5 * n[3][i], angle = n[4][i], c = std::cos(angle), s = std::sin(angle);
            if (!std::isfinite(x + y + a + b + angle)) continue;
            auto& outline = out.emplace_back();
            for (const auto& [u, v] : {std::pair{a, b}, std::pair{-a, b}, std::pair{-a, -b}, std::pair{a, -b}}) outline.emplace_back(x + u * c - v * s, y + u * s + v * c);
        }
        return out;
    }

    // x, y, the covariances and how many deviations.
    std::vector<Outline> uncertainties(const std::vector<Each>& n) {
        need(n.size() == 4 && n[3].size() == 1, "how far a position may be off is its x, its y and its covariance");
        const size_t count = std::max({n[0].size(), n[1].size(), n[2].size() / 4});
        need((n[0].size() == count || n[0].size() == 1) && (n[1].size() == count || n[1].size() == 1) && (n[2].size() == 4 * count || n[2].size() == 4), "a covariance is four numbers to a position: xx, xy, yx and yy");
        std::vector<Outline> out;
        for (size_t i = 0; i < count; ++i) {
            const double* m = n[2].data().data() + (n[2].size() == 4 ? 0 : 4 * i);
            const double xx = m[0], xy = 0.5 * (m[1] + m[2]), yy = m[3];
            // The variances along the axes of the ellipse, and the way of the larger.
            const double middle = 0.5 * (xx + yy), apart = std::hypot(0.5 * (xx - yy), xy);
            addEllipse(out, n[0][i], n[1][i], n[3][0] * std::sqrt(std::max(0.0, middle + apart)), n[3][0] * std::sqrt(std::max(0.0, middle - apart)), 0.5 * std::atan2(2 * xy, xx - yy));
        }
        return out;
    }

}// namespace

DrawingPtr Axes::polygon(Values xs, Values ys, ShapeStyle style) {
    return put(*state_, std::make_shared<ShapeMark>(polygons, std::vector<Each>{std::move(xs), std::move(ys)}, std::move(style)));
}

DrawingPtr Axes::circle(Each xs, Each ys, Each radii, ShapeStyle style) {
    const auto mark = put(*state_, std::make_shared<ShapeMark>(circles, std::vector<Each>{std::move(xs), std::move(ys), std::move(radii)}, std::move(style)));
    state_->equal = true;
    return mark;
}

DrawingPtr Axes::ellipse(Each xs, Each ys, Each a, Each b, Each angles, ShapeStyle style) {
    return put(*state_, std::make_shared<ShapeMark>(ellipses, std::vector<Each>{std::move(xs), std::move(ys), std::move(a), std::move(b), std::move(angles)}, std::move(style)));
}

DrawingPtr Axes::rectangle(Each xs, Each ys, Each lengths, Each widths, Each angles, ShapeStyle style) {
    return put(*state_, std::make_shared<ShapeMark>(rectangles, std::vector<Each>{std::move(xs), std::move(ys), std::move(lengths), std::move(widths), std::move(angles)}, std::move(style)));
}

DrawingPtr Axes::uncertainty(Each xs, Each ys, Values covariances, double deviations, ShapeStyle style) {
    return put(*state_, std::make_shared<ShapeMark>(uncertainties, std::vector<Each>{std::move(xs), std::move(ys), std::move(covariances), deviations}, std::move(style)));
}
