// What the marks of two dimensions share.

#ifndef THREEPP_PLOT_MARKS_HPP
#define THREEPP_PLOT_MARKS_HPP

#include "Internal.hpp"

#include <initializer_list>
#include <span>
#include <utility>

namespace threepp::plot {

    // A mark: one of the public bases, and what the axes ask of it.
    template<class Base>
    class Made: public Base, public Drawn {

    public:
        [[nodiscard]] const Mark& mark() const override { return *this; }
    };

    // A field that has more to each of its points than the grid says: x and y of their
    // own, other values. Field::set asks it before it takes another grid.
    class Fitted {

    public:
        virtual ~Fitted() = default;

        // Throws std::invalid_argument if `grid` cannot take the place of the one there is.
        virtual void fits(const Grid& grid) const = 0;
    };

    // A line as it is drawn: its points in the frame, parted at the gaps, no more of
    // them than show. `from` has the sample of each, or where between two it is.
    struct Piece {
        Points points;
        std::vector<double> from;
    };
    std::vector<Piece> pieces(const Frame& f, std::span<const double> xs, std::span<const double> ys, bool ascending, Step step = Step::None);

    // Parts of the way from one sample to the next where it comes to Scale::kFar, in
    // order. With a point there, what is further out can be brought back and the line
    // in the plot stays where it is.
    struct Way {
        const Scale& scale;
        double from, to;
    };
    std::vector<double> cuts(std::initializer_list<Way> ways);

    // Between a line and the height `base` of the frame, strongest at its top.
    void fillTo(const Frame& f, const Points& line, float base, const Rgba& color, float opacity);

    // The sample nearest to the pointer along x, or nearest of all where x goes back
    // and forth.
    std::optional<size_t> nearest(const Frame& f, const Pick& pick, std::span<const double> xs, std::span<const double> ys, bool ascending);

    // A field drawn as a picture, one pixel of it to one of the screen, kept until
    // something about it changes.
    class Painted {

    public:
        // `fill` gets the pixels, and the x and y of the middle of each column and row.
        template<class F>
        void draw(const Frame& f, const Rect& where, size_t version, F&& fill) const {

            const Rect r = where.intersect(f.area);
            // No more pixels than a texture can have.
            const float d = std::min(f.pen.density(), 8190.f / std::max({1.f, r.w, r.h}));
            const float x0 = std::round(r.x * d), y0 = std::round(r.y * d), x1 = std::round(r.right() * d), y1 = std::round(r.bottom() * d);
            const int w = static_cast<int>(x1 - x0), h = static_cast<int>(y1 - y0);
            if (w <= 0 || h <= 0) return;

            const std::array<double, 12> key{static_cast<double>(version), x0, y0, x1, y1, d, f.x.lo, f.x.hi, f.y.lo, f.y.hi, f.theme.background.r + 2.0 * f.theme.middle.r, static_cast<double>(f.x.log + 2 * f.y.log)};
            if (key != key_ || pixels_.w != w) {
                key_ = key;
                pixels_ = {w, h, std::vector<unsigned char>(static_cast<size_t>(w) * h * 4, 0), nullptr};
                std::vector<double> xs(w), ys(h);
                for (int i = 0; i < w; ++i) xs[i] = f.x.invert((x0 + static_cast<float>(i) + 0.5f) / d);
                for (int j = 0; j < h; ++j) ys[j] = f.y.invert((y0 + static_cast<float>(j) + 0.5f) / d);
                fill(pixels_, xs, ys);
            }
            f.pen.image({x0 / d, y0 / d, static_cast<float>(w) / d, static_cast<float>(h) / d}, pixels_);
        }

    private:
        mutable std::array<double, 12> key_{};
        mutable Pixels pixels_;
    };

    // A quarter of the way out and back: whiskers, caps.
    void whisker(Pen& pen, const Vector2& from, const Vector2& to, float cap, float width, const Rgba& color);

    void arrowHead(Pen& pen, const Vector2& tip, const Vector2& direction, float size, const Rgba& color);

}// namespace threepp::plot

#endif//THREEPP_PLOT_MARKS_HPP
