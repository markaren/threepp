// What the files of the plots share: the state behind the handles of Figure.hpp,
// what a mark is given to draw with, and what it is drawn on.

#ifndef THREEPP_PLOT_INTERNAL_HPP
#define THREEPP_PLOT_INTERNAL_HPP

#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/plot/Figure.hpp"
#include "threepp/ui/DrawList.hpp"
#include "threepp/ui/FontFace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace threepp {
    class Texture;
}

namespace threepp::plot {

    using ui::Painter;
    using ui::Radii;
    using ui::Rect;
    using ui::Rgba;
    using Points = std::vector<Vector2>;

    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();

    inline float luminance(const Rgba& c) { return 0.2126f * c.r * c.r + 0.7152f * c.g * c.g + 0.0722f * c.b * c.b; }
    inline bool isDark(const Theme& theme) { return theme.background.a > 0.f ? luminance(theme.background) < 0.25f : luminance(theme.text) > 0.25f; }
    // Black or white, whichever can be read on `fill`.
    inline Rgba inkOn(const Rgba& fill) { return luminance(fill) > 0.42f ? Rgba::hex(0x0b0b0b) : Rgba::hex(0xffffff); }

    // ---- Pen: what is drawn on ------------------------------------------------

    struct Pixels {
        int w{0}, h{0};
        std::vector<unsigned char> rgba;// straight alpha, the first row at the top
        mutable std::shared_ptr<Texture> texture;
    };

    enum class Align { Left,
                       Center,
                       Right };

    // y points down. Painter's, plus what a file of vectors wants whole: a line is
    // one line here, and a text is a text.
    class Pen {

    public:
        virtual ~Pen() = default;

        virtual void box(const Rect& rect, const Rgba& fill, const Radii& radii = {}, const Rgba& border = {}, float borderWidth = 0) = 0;
        virtual void stroke(const Points& points, float width, const Rgba& color, Dash dash = Dash::Solid) = 0;
        virtual void stroke(const Points& points, float width, const std::vector<Rgba>& colors) = 0;
        // A soft light around lines, as far out as `reach`. `kept` has what was made of it
        // the last time, and is used again if nothing has changed.
        struct Glow {
            std::uint64_t key{0};
            Rect rect;
            Pixels pixels;
        };
        virtual void glow(const std::vector<Points>& lines, float reach, const Rgba& color, Glow& kept) = 0;
        virtual void band(const Points& above, const Points& below, const std::pair<float, float>& between, const Rgba& first, const Rgba& second, bool upright = false) = 0;
        virtual void triangle(const Vector2& a, const Vector2& b, const Vector2& c, const Rgba& fill) = 0;
        // Any outline that does not cross itself.
        virtual void polygon(const Points& outline, const Rgba& fill) = 0;
        virtual void marker(Marker shape, const Vector2& at, float radius, const Rgba& fill, float ring = 0, const Rgba& ringColor = {}) = 0;
        // Between two radii, from one angle to another, clockwise from +x.
        virtual void sector(const Vector2& center, float inner, float outer, float from, float to, const Rgba& fill) = 0;
        virtual void image(const Rect& rect, const Pixels& pixels) = 0;
        virtual void shadow(const Rect& rect, float radius, float blur, const Rgba& color) = 0;
        // One run of text, without markup.
        virtual void glyphs(std::string_view text, float x, float baseline, float size, const Rgba& color, bool bold, bool upwards) = 0;
        virtual void clip(const Rect& rect) = 0;
        virtual void unclip() = 0;
        // Everything until unfade() is fainter.
        virtual void fade(float) {}
        virtual void unfade() {}

        // Pixels to a unit, for what is drawn as a picture.
        [[nodiscard]] virtual float density() const = 0;

        [[nodiscard]] const ui::FontFace& face(bool bold) const { return bold ? *bold_ : *regular_; }

        // ---- Text with x^{2} and x_{i} in it ----

        [[nodiscard]] float textWidth(std::string_view text, float size, bool bold = false) const;
        void text(std::string_view text, float x, float baseline, float size, const Rgba& color, Align align = Align::Left, bool bold = false);
        // Reading upwards, from (x, y) along the baseline x.
        void textUp(std::string_view text, float x, float y, float size, const Rgba& color, Align align = Align::Left, bool bold = false);
        // Shortened to what fits, with "…".
        [[nodiscard]] std::string fitted(const std::string& text, float size, float width, bool bold = false) const;

    protected:
        std::shared_ptr<ui::FontFace> regular_ = ui::FontFace::defaultRegular();
        std::shared_ptr<ui::FontFace> bold_ = ui::FontFace::defaultBold();
    };

    std::unique_ptr<Pen> makePainterPen(Painter& painter);

    class FilePen: public Pen {
    public:
        // The whole file.
        virtual std::string finish() = 0;
    };
    std::unique_ptr<FilePen> makeSvgPen(float width, float height);
    std::unique_ptr<FilePen> makePdfPen(float width, float height);

    // Cuts a line into the pieces that a dash leaves of it.
    std::vector<Points> dashed(const Points& points, Dash dash, float width);

    std::vector<unsigned char> encodePng(const std::vector<unsigned char>& rgba, int width, int height);

    // ---- Axes -------------------------------------------------------------------

    enum class ScaleKind { Linear,
                           Log,
                           Time };

    // Values of one axis to units of the figure.
    struct Scale {
        double lo{0}, hi{1};
        float from{0}, to{1};
        bool log{false};

        // What is further out than this many times the length of the axis is brought
        // back to there.
        static constexpr double kFar = 40;

        [[nodiscard]] double part(double v) const {
            if (log) return v > 0 ? std::log(v / lo) / std::log(hi / lo) : -kInf;
            return (v - lo) / (hi - lo);
        }
        [[nodiscard]] float at(double part) const { return from + static_cast<float>(std::clamp(part, -kFar, kFar) * (to - from)); }
        [[nodiscard]] float operator()(double v) const { return at(part(v)); }
        // A part of the way from one value to another.
        [[nodiscard]] float between(double a, double b, double way) const { return at(part(a) + (part(b) - part(a)) * way); }
        [[nodiscard]] double invert(float p) const { return value((p - from) / (to - from)); }
        [[nodiscard]] double value(double part) const { return log ? lo * std::pow(hi / lo, part) : lo + part * (hi - lo); }
        // Values in a unit of the figure, near the middle.
        [[nodiscard]] double perUnit() const { return std::abs((hi - lo) / (to - from)); }
    };

    // Of polar axes: x to an angle on the screen, clockwise from the right, and back.
    struct Round {
        Vector2 center;
        float radius{0};
        bool compass{false};
        double per{1};// radians to a unit of x: less than one where x counts names

        [[nodiscard]] float turn(double x) const { return static_cast<float>(compass ? x * per - 0.5 * std::numbers::pi : -x * per); }
        [[nodiscard]] Vector2 out(double x) const { return {std::cos(turn(x)), std::sin(turn(x))}; }
        // The x of a direction, at or after `from`.
        [[nodiscard]] double x(const Vector2& way, double from) const {
            const double a = std::atan2(static_cast<double>(way.y), static_cast<double>(way.x)), x = (compass ? a + 0.5 * std::numbers::pi : -a) / per, once = 2 * std::numbers::pi / per;
            return x + std::ceil((from - x) / once - 1.0e-9) * once;
        }
    };

    struct Tick {
        double at;
        std::string text;
        bool minor{false};
    };

    struct Ticks {
        std::vector<Tick> ticks;
        double step{1};
        std::string exponent;// "×10^{-6}", what all of them are to be multiplied by
        std::string context; // of times: the day they are in
    };

    // At most `most` ticks (a few more or less) of steps 1, 2, 2.5 or 5.
    double niceStep(double lo, double hi, double most);
    // Room about a range that is one value, or differs by no more than rounding.
    Range widened(Range r, bool log);
    Ticks linearTicks(double lo, double hi, double most);
    Ticks logTicks(double lo, double hi, double most);
    Ticks timeTicks(double lo, double hi, double most);
    // "14 Dec 2026", of seconds since 1970.
    std::string dayText(double t);
    // `v` with as many decimals as tell it from v + step; thousands are separated,
    // and what is large gets a K, M or G if `compact`.
    std::string formatNumber(double v, double step, bool compact = false);
    // Four significant figures.
    std::string formatValue(double v);
    // The same of values that rise, or with the decimals that tell them apart.
    std::vector<std::string> formatValues(const std::vector<double>& values);
    std::string formatWith(const std::string& format, double v);
    // The step of the last decimal that any of the values has, of at most `decimals`.
    double commonStep(const std::vector<double>& values, int decimals);
    // Limits with some air, at ticks where one is near.
    Range roomy(double lo, double hi, double most, bool zeroLow, bool zeroHigh);

    struct AxisState {
        std::string label;
        std::optional<Range> limits;
        std::optional<Range> zoomed;// by the mouse
        ScaleKind kind{ScaleKind::Linear};
        std::vector<std::pair<double, std::string>> fixed;
        bool fixedSet{false};
        std::function<std::string(double)> format;
        double step{0};// between its ticks as last laid out, if it is linear
    };

    // What the data covers.
    struct Extent {
        struct Axis {
            double lo{kInf}, hi{-kInf};
            bool log{false};
            bool zero{false};// something stands on zero, and has no room under it
            bool tight{true};// nothing needs room beside it
            bool exact{false};// the data fills the frame
            void add(double v) {
                if (!std::isfinite(v) || (log && v <= 0)) return;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            [[nodiscard]] bool empty() const { return lo > hi; }
        } x, y, z;
    };

    struct ColorScale {
        Colormap map;
        Range range;
        std::string label;
        bool bar{true};// whether it is shown beside the plot
        bool log{false};
        std::vector<double> steps{};// bands of one colour between these

        [[nodiscard]] double part(double v) const {
            if (log) return v > 0 ? std::log(v / range.first) / std::log(range.second / range.first) : 0.0;
            return range.second > range.first ? (v - range.first) / (range.second - range.first) : 0.5;
        }
        [[nodiscard]] Rgba operator()(double v) const { return map(part(v)); }
        // `none` for what has no value.
        [[nodiscard]] Rgba operator()(double v, const Rgba& none) const { return std::isfinite(v) ? (*this)(v) : none; }
    };
    // 1024 colours of it, as bytes.
    std::vector<std::uint32_t> palette(const ColorScale& scale, float opacity);

    // Laid about zero if the map has a middle.
    Range colorRange(const std::optional<Range>& asked, const Colormap& map, Range data);

    // ---- What a mark is given -----------------------------------------------------

    struct Frame {
        Pen& pen;
        const Theme& theme;
        const AxesState& axes;
        Rect area;
        Scale x, y;
        Rgba color; // the mark's
        int slot{0};// of the theme's colours
        bool polar{false};
        Round round;// of polar axes

        [[nodiscard]] Vector2 at(double vx, double vy) const;
        // How far from the middle of polar axes a y is.
        [[nodiscard]] float out(double vy) const { return round.radius * static_cast<float>(std::clamp(y.part(vy), 0.0, 4.0)); }
        // Polar axes that go all the way round, and whether they have a place for a point.
        [[nodiscard]] bool whole() const { return (x.hi - x.lo) * round.per > 2 * std::numbers::pi - 1.0e-6; }
        [[nodiscard]] bool shows(double vx, double vy) const;
        // Between two y and two x of polar axes, as far as they reach.
        void sector(double x0, double x1, double y0, double y1, const Rgba& fill) const;
        // Along the ring at a y of polar axes.
        [[nodiscard]] Points ring(double y, double x0, double x1) const;
        // An x as it is read: an angle in polar axes.
        [[nodiscard]] std::string readX(double v) const;
        [[nodiscard]] Rgba series(int offset) const { return theme.series[static_cast<size_t>(slot + offset) % theme.series.size()]; }
        // How much of the data is in a place where something is to be written.
        [[nodiscard]] int crowd(const Rect& place) const;
        // What bars and areas stand on: zero, or the lowest there is room for.
        [[nodiscard]] double base() const { return y.log ? std::min(y.lo, y.hi) : 0.0; }
    };

    struct LegendKey {
        std::string label;
        Rgba color;
        enum class Kind { Line,
                          Box,
                          Dot } kind{Kind::Line};
        Dash dash{Dash::Solid};
        Marker marker{Marker::Circle};
    };

    // What there is at the pointer.
    struct Reading {
        struct Row {
            Rgba color;
            std::string label, value;
            LegendKey::Kind kind{LegendKey::Kind::Line};
        };
        std::string head;
        std::vector<Row> rows;
        std::vector<std::pair<Vector2, Rgba>> dots;
        std::optional<float> line;// a hairline at this x
        std::optional<Rect> box;  // what is pointed at
        float distance{1.0e9f};   // to what is nearest
    };

    struct Pick {
        Vector2 at;
        double x{0}, y{0};
    };

    // Marks of two dimensions have this besides what Figure.hpp says of them; the
    // marks are of classes of their own, which have one of the public bases.
    class Drawn {

    public:
        virtual ~Drawn() = default;

        virtual void extend(Extent& extent, const AxesState& axes) const = 0;
        virtual void draw(const Frame& frame) const = 0;
        // Under the grid, with the fills, lines, points, notes: what is drawn first.
        [[nodiscard]] virtual int layer() const { return 3; }
        // How many of the theme's colours it takes.
        [[nodiscard]] virtual int colors() const { return 1; }
        [[nodiscard]] virtual std::vector<LegendKey> keys(const Frame& frame) const;
        [[nodiscard]] virtual std::optional<ColorScale> scale(const Theme&) const { return std::nullopt; }
        // Adds to the reading what it has at the pointer.
        virtual void read(const Frame&, const Pick&, Reading&) const {}
        // Categories along an axis, if it has any.
        [[nodiscard]] virtual const std::vector<std::string>* names(bool /*ofX*/) const { return nullptr; }
        // Axes without any: a pie.
        [[nodiscard]] virtual bool bare() const { return false; }
        // Whether polar axes have a place for it.
        [[nodiscard]] virtual bool bends() const { return true; }
        // Told where it will be drawn. Returns whether that changes what it has, and the
        // axes have to be laid out again.
        virtual bool settle(const Frame&) const { return false; }
        // Where its name goes with Legend::Ends.
        [[nodiscard]] virtual std::optional<Vector2> end(const Frame&) const { return std::nullopt; }
        [[nodiscard]] virtual const Mark& mark() const = 0;
        [[nodiscard]] virtual bool is3d() const { return false; }
    };

    const Drawn& drawn(const Mark& mark);

    // A number as the axis writes it, with the digits to read it by.
    std::string readNumber(const AxisState& axis, double v);

    // The names along an axis: those of all its marks, each once, in the order they
    // come. One that a mark has twice is there twice.
    struct Names {
        std::vector<std::string> all;
        std::vector<std::vector<size_t>> of;// where each mark's own are

        explicit operator bool() const { return !all.empty(); }
    };

    // ---- The state ----------------------------------------------------------------

    struct View3 {
        double azimuth{-55}, elevation{28}, zoom{1};
        double sx{1}, sy{1}, sz{0.62};
    };

    struct SpaceCache;

    struct AxesState {

        std::vector<MarkPtr> marks;
        std::string title;
        AxisState x, y, z;
        Legend legend{Legend::Top};
        bool grid{true};
        bool bare{false};
        bool equal{false};
        bool polar{false};
        bool compass{false};
        double window{0};
        View3 view;
        std::optional<View3> turned;// by the mouse
        size_t version{1};
        FigureState* figure{nullptr};
        std::shared_ptr<SpaceCache> space;// what was rendered of three dimensions

        int row{0}, col{0}, rows{1}, cols{1};

        // ---- As last laid out ----

        struct Layout {
            Rect cell, area;
            float titleAt{0};
            Scale x, y;
            Ticks xTicks, yTicks;
            bool polar{false};
            Round round;
            [[nodiscard]] const Vector2& center() const { return round.center; }
            std::vector<std::pair<Rect, size_t>> legend;// of each name, and the mark it is of
            std::array<Range, 3> box{};                 // in three dimensions
        } layout;

        [[nodiscard]] bool is3d() const;
        [[nodiscard]] bool isBare() const;
        // The theme's colour each mark starts at.
        [[nodiscard]] std::vector<int> slots() const;
        [[nodiscard]] Names names(bool ofX) const;
        [[nodiscard]] std::vector<size_t> places(const Drawn& mark, bool ofX) const;// of its names
        [[nodiscard]] Frame frame(Pen& pen, const Theme& theme, size_t mark, int slot) const;
        // What a place in the plot stands for.
        [[nodiscard]] Pick pick(const Vector2& at) const;
        // Throws std::invalid_argument if a mark has no place in these axes.
        void admit(const Drawn& mark) const;
    };

    struct FigureState {

        FigureOptions options;
        std::vector<std::shared_ptr<AxesState>> axes;// the first is the figure's own
        std::vector<float> colShares, rowShares;
        bool linkX{false}, linkY{false};
        size_t version{1};

        [[nodiscard]] Theme theme() const { return options.theme.value_or(Theme::standard()); }

        // What the mouse has brought about: the mark that stands out, if any.
        struct Highlight {
            const AxesState* axes{nullptr};
            size_t mark{0};
        };

        void layout(Pen& pen, const Theme& theme, const Rect& box);
        // Without `ground` it has no background: what it is drawn over is of that colour.
        void draw(Pen& pen, const Theme& theme, const Rect& box, const std::optional<Highlight>& highlight = {}, bool ground = true);
        [[nodiscard]] size_t count() const;// of everything that changes
        // This axis and those tied to it.
        template<class F>
        void tied(const AxesState& one, bool ofX, F&& f) {
            for (const auto& a : axes) {
                if (a.get() == &one || (ofX ? linkX : linkY)) f(ofX ? a->x : a->y);
            }
        }
    };

    // Draws axes of three dimensions into their cell (Space.cpp).
    void drawSpace(AxesState& axes, Pen& pen, const Theme& theme, const Rect& area, const FigureState::Highlight* highlight);
    void readSpace(const AxesState& axes, const Theme& theme, const Vector2& at, Reading& reading);

    // The ticks of an axis: those it was given, its names, or as many as `most`.
    Ticks ticksFor(const AxisState& axis, const std::vector<std::string>* names, Range range, double most);

    // ---- Numbers ------------------------------------------------------------------

    double quantile(const std::vector<double>& sorted, double q);
    // A smooth estimate of how the samples are distributed, at `at`.
    std::vector<double> density(const std::vector<double>& samples, const std::vector<double>& at, double bandwidth = 0);
    double bandwidth(const std::vector<double>& samples);
    // Radix 2, in place; the size is a power of two.
    void fft(std::vector<double>& re, std::vector<double>& im);

    // The line a grid's values cross `level` along, in grid units, joined up.
    std::vector<Points> isolines(const Grid& grid, double level);
    // The grid with `factor` times as many points, smoothly between those it has.
    Grid refined(const Grid& grid, int factor);

}// namespace threepp::plot

#endif//THREEPP_PLOT_INTERNAL_HPP
