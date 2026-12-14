// Plots. doc/plot.md is the guide.
//
//   plot::Figure fig({.title = "Step response"});
//   fig.line(t, wanted, {.label = "wanted", .dash = Dash::Dashed});
//   fig.line(t, speed, {.label = "measured", .fill = 0.15f});
//   fig.xLabel("time [s]").yLabel("speed [m/s]");
//   fig.save("step.png");      // or .svg, .pdf: no window, no GPU
//   fig.show();                // a window to zoom, pan and read values in
//
// A figure is a grid of axes, and is itself the first of them. fig(row, col) is
// any other; the grid grows as you ask for them:
//
//   fig(0, 1).histogram(samples);
//   fig(1, 0).heatmap(field);
//   fig(1, 1).surface(field);  // three dimensions, with the mouse to turn it
//
// Everything that draws returns the mark it made, for data that changes. Its set()
// takes what made it:
//
//   auto speed = fig.line({.label = "speed"});
//   fig.window(10);            // the last ten units of x
//   speed->add(time, value);   // whenever there is one
//
//   auto boat = fig.circle(0, 0, 2);
//   boat->set({x, y, 2});
//
// Figures, axes and marks are handles: a copy is the same figure.

#ifndef THREEPP_PLOT_FIGURE_HPP
#define THREEPP_PLOT_FIGURE_HPP

#include "threepp/math/Matrix4.hpp"
#include "threepp/plot/Colormap.hpp"
#include "threepp/plot/Data.hpp"
#include "threepp/plot/Theme.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace threepp {
    class Image;
    class Object3D;
}// namespace threepp

namespace threepp::plot {

    using ui::Marker;

    enum class Dash { Solid,
                      Dashed,
                      Dotted,
                      DashDot };

    // Where a line that is constant between samples jumps: at the next sample, at
    // this one, or halfway.
    enum class Step { None,
                      After,
                      Before,
                      Middle };

    enum class Legend { Top,   // in a row under the title
                        Ends,  // each name where its line ends
                        Right, // in a column beside the plot
                        Inside,// in the corner with the least in it
                        None };

    // ---- What a mark looks like. Every field can be left out. ----

    struct LineStyle {
        Label label{};
        Ink color{};
        float width = 2;
        Dash dash = Dash::Solid;
        float fill = 0;// opacity of the area down to zero
        std::optional<Marker> marker{};
        float size = 7;// of the markers
        Step step = Step::None;
        Values values{};// one for each point: colours the line by them
        Colormap map{};
        std::optional<Range> range{};// of the values, over the map
        std::string colorLabel{};
        std::optional<float> glow{};// 0 to 1; the theme's
        float opacity = 1;
    };

    struct ScatterStyle {
        Label label{};
        Ink color{};
        float size = 7;// across, in units of the figure
        Marker marker = Marker::Circle;
        Values sizes{};// one for each point: its area is in proportion
        Values values{};
        Colormap map{};
        std::optional<Range> range{};
        std::string colorLabel{};
        float opacity = 0.85f;
        bool trend = false;// the least-squares line through them
    };

    struct BarStyle {
        std::string label{};
        Ink color{};
        bool horizontal = false;
        bool stacked = false;// on the bars before it, instead of beside them
        Values from{};       // where each starts, if not at zero
        Values errors{};
        bool numbers = false;// each value at the end of its bar
        std::vector<Ink> colors{};// one for each bar
        float width = 0.72f;// of the room there is
        float opacity = 1;
    };

    struct BandStyle {
        std::string label{};
        Ink color{};
        float opacity = 0.22f;
        float edge = 0;// width of a line along both sides
    };

    struct StackStyle {
        std::vector<std::string> labels{};
        std::vector<Ink> colors{};
        bool share = false;// of the total, 0 to 1
        float opacity = 0.9f;
    };

    struct HistogramStyle {
        std::string label{};
        Ink color{};
        int bins = 0;// 0: as many as the data asks for (Freedman-Diaconis)
        std::optional<Range> range{};
        bool density = false;// the area is 1
        bool curve = false;  // a smooth estimate over the bars
        float opacity = 0.75f;
    };

    // Of boxes and violins.
    struct SpreadStyle {
        std::string label{};
        Ink color{};
        std::vector<Ink> colors{};// one for each group
        bool horizontal = false;
        bool points = false;// the samples as well
        float width = 0.6f;
        float opacity = 1;
    };

    struct ErrorStyle {
        std::string label{};
        Ink color{};
        Values low{};// for another length downwards
        float width = 1.5f;
        float cap = 5;
        std::optional<Marker> marker = Marker::Circle;
        float size = 7;
    };

    struct FieldStyle {
        std::string label{};// of the colour bar
        Colormap map{};
        std::optional<Range> range{};// of the colours; the data's
        bool smooth = false;         // between the cells
        bool bar = true;             // a colour bar
        float opacity = 1;
    };

    struct ContourStyle {
        std::string label{};// of the colour bar, or of lines of one colour
        Colormap map{};
        std::optional<Range> range{};
        int levels = 10;
        Values at{};       // the levels themselves; past them nothing is filled
        bool fill = true;  // between the levels
        bool lines = true;
        bool numbers = false;// on the lines
        Ink color{};         // of the lines
        float width = 1.2f;
        bool bar = true;
        float opacity = 1;
    };

    struct TableStyle {
        std::string label{};
        Colormap map = "blues";
        std::optional<Range> range{};
        bool numbers = true;// in the cells
        int decimals = 2;   // at most
        bool bar = false;
    };

    struct HexbinStyle {
        std::string label = "count";
        Colormap map{};
        int across = 40;// cells
        bool log = false;
        bool bar = true;
    };

    struct ArrowStyle {
        std::string label{};
        Ink color{};
        std::optional<Colormap> map{};// by length
        std::optional<Range> range{};
        double scale = 0;// data units of y per unit of v; 0: so that they do not overlap
        float width = 1.5f;
        double density = 1;// of streamlines
    };

    // Of polygons, circles, ellipses and rectangles.
    struct ShapeStyle {
        std::string label{};
        Ink color{};
        float opacity = 0.22f;// of what is inside
        float edge = 1.5f;    // width of the line around it
        Dash dash = Dash::Solid;
    };

    struct PieStyle {
        std::vector<Ink> colors{};
        float hole = 0.62f;// of the radius; 0 for a pie
        bool shares = true;// in percent, on the pieces
        std::string middle{};// what is said in the hole
    };

    struct RuleStyle {
        std::string label{};// written at its end
        Ink color{};
        float width = 1.5f;
        Dash dash = Dash::Dashed;
        float opacity = 1;// of a span, as a part of 0.15
    };

    struct NoteStyle {
        Ink color{};
        float dx = 28, dy = -28;// from the point to the text
        bool arrow = true;
    };

    // ---- In three dimensions ----

    struct SurfaceStyle {
        std::string label{};// of the colour bar
        Colormap map{};
        std::optional<Range> range{};
        Ink color{};     // one colour instead of the map
        std::optional<Grid> values{};// colours it by another quantity than its height
        int lines = 20;  // of the mesh, along each side; 0: none
        int contours = 0;// lines of equal height on it
        bool floor = false;// the same as a contour plot under it
        bool solid = false;// with sides, down to the floor: a block of land, a body of water
        bool bar = true;
        float opacity = 1;
    };

    struct Scatter3Style {
        std::string label{};
        Ink color{};
        float size = 9;
        Values sizes{};
        Values values{};
        Colormap map{};
        std::optional<Range> range{};
        std::string colorLabel{};
        bool drop = false;// a thin line down to the floor
        float opacity = 1;
    };

    struct Line3Style {
        std::string label{};
        Ink color{};
        float width = 3;
        Values values{};
        Colormap map{};
        std::optional<Range> range{};
        std::string colorLabel{};
        bool shadow = true;// on the floor
        float opacity = 1;
    };

    struct Bars3Style {
        std::string label{};
        Ink color{};
        std::optional<Colormap> map = Colormap{};
        std::optional<Range> range{};
        float width = 0.7f;
        bool bar = false;
        float opacity = 1;
    };

    struct Arrow3Style {
        std::string label{};
        Ink color{};
        std::optional<Colormap> map{};// by length
        std::optional<Range> range{};
        double scale = 0;// units of the axes to a unit of the arrow; 0: so that they do not overlap
        float width = 2.5f;
    };

    struct FramesStyle {
        std::vector<std::string> names{};// written at them
        double size = 0;// how long the axes are, in units of the plot; 0: a tenth of it
        float width = 3;
    };

    struct FigureState;
    struct AxesState;
    struct Extent;
    struct Frame;
    struct Scene3;

    // ---- Something drawn ----

    class Mark {

    public:
        Mark() = default;
        Mark(const Mark&) = delete;
        Mark& operator=(const Mark&) = delete;
        virtual ~Mark();

        [[nodiscard]] const std::string& label() const { return label_; }
        void setLabel(std::string label);
        // Without one, the theme's.
        void setColor(const Ink& color);
        [[nodiscard]] const Ink& color() const { return color_; }
        void setVisible(bool visible);
        [[nodiscard]] bool visible() const { return visible_; }

        // Goes up when it would be drawn differently.
        [[nodiscard]] size_t version() const { return version_; }

    protected:
        std::string label_;
        Ink color_;
        bool visible_{true};
        size_t version_{1};
    };

    // What goes with each sample besides where it is, for the marks that have a use
    // for it. They begin as what the style said.
    struct Beside {
        Values values{};// its colour along the map: of lines and points
        Values sizes{}; // of points
        Values errors{};// of error bars and bars
        Values low{};   // of error bars: for another length downwards
        Values from{};  // of bars: where each starts
    };

    // One that has samples: a line, points, error bars, bars.
    class Series: public Mark {

    public:
        // Appends one. A y that is not finite leaves a gap. In axes with a window an
        // x below the last starts the series over.
        void add(double x, double y) { append(x, y, {}); }
        // With its value, in a line or points that are coloured by them.
        void add(double x, double y, double value) { append(x, y, value); }
        // Several at once.
        void add(const Values& xs, const Values& ys, const Values& values = {});
        // Replaces them. What is left out of `beside` stays as it is. Throws
        // std::invalid_argument unless there are as many of each.
        void set(Values xs, Values ys, Beside beside = {});
        // Against 0, 1, 2, ...
        void set(Values ys);
        void clear();

        [[nodiscard]] size_t size() const { return xs_.size() - first_; }
        [[nodiscard]] std::span<const double> xs() const { return std::span(xs_).subspan(first_); }
        [[nodiscard]] std::span<const double> ys() const { return std::span(ys_).subspan(first_); }
        // Empty if it has none.
        [[nodiscard]] std::span<const double> values() const { return beside(0); }

        // Older samples than this many units of x go; 0: they stay. Axes::window sets it.
        void keep(double window);

    protected:
        std::vector<double> xs_, ys_;
        std::array<std::vector<double>, 5> beside_;// as in Beside: empty, or one for each sample
        size_t first_{0};                          // what is before has been dropped
        double window_{0};
        bool ascending_{true};

        [[nodiscard]] std::span<const double> beside(size_t which) const { return beside_[which].empty() ? std::span<const double>() : std::span(beside_[which]).subspan(first_); }
        void append(double x, double y, std::optional<double> value);
    };

    // The same in three dimensions: a path, points.
    class Series3: public Mark {

    public:
        void add(double x, double y, double z) { append(x, y, z, {}); }
        void add(double x, double y, double z, double value) { append(x, y, z, value); }
        void add(const Values& xs, const Values& ys, const Values& zs, const Values& values = {});
        // Of `beside`, the values and the sizes.
        void set(Values xs, Values ys, Values zs, Beside beside = {});
        void clear();

        [[nodiscard]] size_t size() const { return at_[0].size() - first_; }
        [[nodiscard]] std::span<const double> xs() const { return std::span(at_[0]).subspan(first_); }
        [[nodiscard]] std::span<const double> ys() const { return std::span(at_[1]).subspan(first_); }
        [[nodiscard]] std::span<const double> zs() const { return std::span(at_[2]).subspan(first_); }
        [[nodiscard]] std::span<const double> values() const { return beside(0); }

        // Only the last so many stay, as a trail behind what moves; 0: all of them.
        void keep(size_t samples);

    protected:
        std::array<std::vector<double>, 3> at_;
        std::array<std::vector<double>, 2> beside_;// values and sizes
        size_t first_{0}, most_{0};

        [[nodiscard]] std::span<const double> beside(size_t which) const { return beside_[which].empty() ? std::span<const double>() : std::span(beside_[which]).subspan(first_); }
        void append(double x, double y, double z, std::optional<double> value);
        void drop();
    };

    // One on a grid: a heat map, contours, a table, bars in three dimensions.
    class Field: public Mark {

    public:
        // Throws std::invalid_argument if a surface has x, y or values of its own, and
        // the grid is of another size than they are.
        virtual void set(Grid grid);
        [[nodiscard]] const Grid& grid() const { return grid_; }

    protected:
        Grid grid_;
    };

    class Surface: public Field {

    public:
        // One that is coloured by another quantity keeps it if the new heights are as
        // many, and is given it anew with setValues().
        using Field::set;
        // Of any shape.
        virtual void set(Grid x, Grid y, Grid z) = 0;
        virtual void setValues(Grid values) = 0;
    };

    // One that is made of a few numbers, or lists of them: a band, a histogram, a pie,
    // arrows, a limit, a note, a circle. set() takes them in the order they were given
    // to the method that made it, and throws std::invalid_argument if they are others:
    //
    //   auto band = fig.band(x, low, high);
    //   band->set({x, lower, higher});
    //
    // Of a shape, what is left out at the end stays as it was: circle->set({x, y}).
    class Drawing: public Mark {

    public:
        virtual void set(std::vector<Each> numbers) = 0;
    };

    // Boxes and violins.
    class Groups: public Mark {

    public:
        virtual void set(std::vector<std::string> names, const std::vector<Values>& groups) = 0;
    };

    class Stack: public Mark {

    public:
        virtual void set(Values xs, std::vector<Values> ys) = 0;
    };

    class Picture: public Mark {

    public:
        // Over the same ranges, whatever its size.
        virtual void set(const threepp::Image& image) = 0;
    };

    class Streamlines: public Mark {

    public:
        virtual void set(Grid u, Grid v) = 0;
    };

    class Frames: public Mark {

    public:
        virtual void set(std::vector<Matrix4> poses) = 0;
    };

    using MarkPtr = std::shared_ptr<Mark>;
    using SeriesPtr = std::shared_ptr<Series>;
    using Series3Ptr = std::shared_ptr<Series3>;
    using FieldPtr = std::shared_ptr<Field>;
    using SurfacePtr = std::shared_ptr<Surface>;
    using DrawingPtr = std::shared_ptr<Drawing>;
    using GroupsPtr = std::shared_ptr<Groups>;
    using StackPtr = std::shared_ptr<Stack>;
    using PicturePtr = std::shared_ptr<Picture>;
    using StreamlinesPtr = std::shared_ptr<Streamlines>;
    using FramesPtr = std::shared_ptr<Frames>;

    // ---- Axes ----

    class Axes {

    public:
        // ---- Lines and points ----

        SeriesPtr line(Values xs, Values ys, LineStyle style = {});
        SeriesPtr line(Values ys, LineStyle style = {});
        // With nothing in it yet.
        SeriesPtr line(LineStyle style = {});
        // y = f(x)
        SeriesPtr function(const std::function<double(double)>& f, Range x, LineStyle style = {});
        SeriesPtr scatter(Values xs, Values ys, ScatterStyle style = {});
        SeriesPtr scatter(ScatterStyle style = {});
        // A line from zero to each point.
        SeriesPtr stem(Values xs, Values ys, LineStyle style = {});
        // `errors` is how far each reaches up, and down unless the style says another.
        SeriesPtr errorBars(Values xs, Values ys, Values errors, ErrorStyle style = {});

        // ---- Areas ----

        // Between two lines: a tolerance, a confidence interval.
        DrawingPtr band(Values xs, Values low, Values high, BandStyle style = {});
        // Areas on top of each other; what is below zero goes downwards.
        StackPtr stack(Values xs, std::vector<Values> ys, StackStyle style = {});

        // ---- Shapes, in units of the axes: one, or as many as there are numbers.
        // Angles are in radians, anticlockwise. equal() has them keep their shape. ----

        // A NaN parts one polygon from the next.
        DrawingPtr polygon(Values xs, Values ys, ShapeStyle style = {});
        // Turns equal() on.
        DrawingPtr circle(Each xs, Each ys, Each radii, ShapeStyle style = {});
        // `a` and `b` are its two radii: along x and y before it is turned.
        DrawingPtr ellipse(Each xs, Each ys, Each a, Each b, Each angles = 0, ShapeStyle style = {});
        // Its middle, its length along x and its width along y before it is turned: a
        // vehicle at its heading.
        DrawingPtr rectangle(Each xs, Each ys, Each lengths, Each widths, Each angles = 0, ShapeStyle style = {});
        // How far a position may be off: the ellipse of a covariance, of four numbers
        // to a point (row by row), that many standard deviations out.
        DrawingPtr uncertainty(Each xs, Each ys, Values covariances, double deviations = 2, ShapeStyle style = {});

        // ---- Bars ----

        // Bars, boxes and violins of one name stand at one place, whichever call they are
        // from and whatever order it has them in. In polar axes bars stand around the
        // middle: a wind rose.
        SeriesPtr bars(std::vector<std::string> names, Values heights, BarStyle style = {});
        // At the positions xs.
        SeriesPtr bars(Values xs, Values heights, BarStyle style = {});
        // Throws std::invalid_argument if a part is below zero.
        DrawingPtr pie(std::vector<std::string> names, Values parts, PieStyle style = {});

        // ---- Distributions ----

        DrawingPtr histogram(Values samples, HistogramStyle style = {});
        GroupsPtr box(std::vector<std::string> names, std::vector<Values> groups, SpreadStyle style = {});
        GroupsPtr violin(std::vector<std::string> names, std::vector<Values> groups, SpreadStyle style = {});
        // Where many points are: counts in hexagons.
        DrawingPtr hexbin(Values xs, Values ys, HexbinStyle style = {});

        // ---- Fields ----

        // In polar axes x is the angle and y the distance: what a sonar or a radar sees.
        FieldPtr heatmap(Grid grid, FieldStyle style = {});
        FieldPtr contour(Grid grid, ContourStyle style = {});
        // A table as colours: a confusion matrix, correlations. Its first row is at the top.
        FieldPtr table(std::vector<std::string> rows, std::vector<std::string> cols, const std::vector<std::vector<double>>& cells, TableStyle style = {});
        // A picture, over the given ranges or one unit to a pixel, its first row at the top.
        PicturePtr image(const threepp::Image& image, std::optional<Range> x = {}, std::optional<Range> y = {});
        DrawingPtr arrows(Values xs, Values ys, Values us, Values vs, ArrowStyle style = {});
        // Along the vector field (u, v). Both grids lie over the same ranges.
        StreamlinesPtr streamlines(Grid u, Grid v, ArrowStyle style = {});

        // ---- Signals ----

        // Power against frequency (Welch), in dB. `rate` in samples per second.
        SeriesPtr spectrum(const Values& signal, double rate, LineStyle style = {});
        // The same over time.
        FieldPtr spectrogram(const Values& signal, double rate, FieldStyle style = {.label = "dB", .map = "magma", .smooth = true});

        // ---- Notes ----

        // In polar axes, a ring and a bearing.
        DrawingPtr hline(double y, RuleStyle style = {});
        DrawingPtr vline(double x, RuleStyle style = {});
        DrawingPtr hspan(double low, double high, RuleStyle style = {});
        DrawingPtr vspan(double low, double high, RuleStyle style = {});
        DrawingPtr text(double x, double y, const std::string& text, NoteStyle style = {.dx = 0, .dy = 0, .arrow = false});
        // Text beside a point, with an arrow to it.
        DrawingPtr note(double x, double y, const std::string& text, NoteStyle style = {});

        // ---- Three dimensions. Axes that have one of these have only these: they throw
        // std::invalid_argument when they are given others. ----

        SurfacePtr surface(Grid z, SurfaceStyle style = {});
        // Any shape: the three grids are the x, y and z of its points.
        SurfacePtr surface(const Grid& x, const Grid& y, const Grid& z, SurfaceStyle style = {});
        Series3Ptr scatter3(Values xs, Values ys, Values zs, Scatter3Style style = {});
        Series3Ptr line3(Values xs, Values ys, Values zs, Line3Style style = {});
        // With nothing in it yet.
        Series3Ptr scatter3(Scatter3Style style = {});
        Series3Ptr line3(Line3Style style = {});
        // (u, v, w) from each (x, y, z): velocities, forces, normals.
        DrawingPtr arrows3(Values xs, Values ys, Values zs, Values us, Values vs, Values ws, Arrow3Style style = {});
        // Coordinate frames: where things are and how they are turned, x in red, y in
        // green and z in blue.
        FramesPtr frames(std::vector<Matrix4> poses, FramesStyle style = {});
        DrawingPtr text3(double x, double y, double z, const std::string& text, NoteStyle style = {.dx = 0, .dy = 0, .arrow = false});
        DrawingPtr note3(double x, double y, double z, const std::string& text, NoteStyle style = {});
        FieldPtr bars3(Grid heights, Bars3Style style = {});

        // ---- The axes themselves ----

        // Text may have x^{2} and x_{i} in it.
        Axes& title(std::string text);
        Axes& xLabel(std::string text);
        Axes& yLabel(std::string text);
        Axes& zLabel(std::string text);

        // Fixed; without them they follow the data. High before low turns an axis round.
        // On a logarithmic axis an end at zero or below is that of the data.
        Axes& xLimits(double from, double to);
        Axes& yLimits(double from, double to);
        Axes& zLimits(double from, double to);
        Axes& autoLimits();

        Axes& xLog(bool on = true);
        Axes& yLog(bool on = true);
        // x is in seconds since 1970, and the ticks are times and dates (UTC).
        Axes& xTime(bool on = true);
        Axes& yTime(bool on = true);
        // Shows the last `units` of x, and lets go of what is older.
        Axes& window(double units);
        // One unit of x as long as one of y, and of z in three dimensions.
        Axes& equal(bool on = true);
        // x is an angle in radians, y the distance from the middle. With `compass` zero
        // is up and angles go clockwise, in degrees; without, as in mathematics.
        // xLimits() leaves a sector of it: the fan of a sonar.
        Axes& polar(bool compass = false);

        Axes& xTicks(std::vector<std::pair<double, std::string>> ticks);
        Axes& yTicks(std::vector<std::pair<double, std::string>> ticks);
        // How a number is written: a printf format, "%.1f s", or a function.
        Axes& xFormat(const std::string& format);
        Axes& yFormat(const std::string& format);
        Axes& zFormat(const std::string& format);
        Axes& xFormat(std::function<std::string(double)> format);
        Axes& yFormat(std::function<std::string(double)> format);
        Axes& zFormat(std::function<std::string(double)> format);

        Axes& legend(Legend where);
        Axes& grid(bool on);
        // Without axes, ticks and grid.
        Axes& bare(bool on = true);

        // Where a plot in three dimensions is seen from, in degrees: round it, and up.
        Axes& view(double azimuth, double elevation, double zoom = 1);
        // The sides of its box, where equal() does not say them.
        Axes& proportions(double x, double y, double z);

        void remove(const MarkPtr& mark);
        void clear();
        [[nodiscard]] const std::vector<MarkPtr>& marks() const;

        // As last drawn.
        [[nodiscard]] Range xLimits() const;
        [[nodiscard]] Range yLimits() const;

        // What is in axes of three dimensions as meshes, to stand in a scene: lit, with
        // shadows, reflected, path traced. Its floor is 1 wide in the xz plane, y is up.
        [[nodiscard]] std::shared_ptr<Object3D> object() const;

        // For the library.
        [[nodiscard]] AxesState& state() const { return *state_; }

    protected:
        friend class Figure;
        explicit Axes(std::shared_ptr<AxesState> state): state_(std::move(state)) {}

        std::shared_ptr<AxesState> state_;
    };

    // ---- Figure ----

    struct FigureOptions {
        std::string title{};
        std::string subtitle{};
        std::string caption{};// small, at the bottom: where the data is from
        float width = 800;
        float height = 500;
        std::optional<Theme> theme{};
    };

    class Figure: public Axes {

    public:
        Figure();
        explicit Figure(FigureOptions options);

        // The axes in a cell of the grid, which grows to have it.
        Axes operator()(int row, int col) const;
        // Axes over several cells.
        Axes cell(int row, int col, int rows, int cols) const;
        // Row, column, rows and columns of each there is.
        [[nodiscard]] std::vector<std::array<int, 4>> cells() const;

        Figure& title(std::string text);
        Figure& subtitle(std::string text);
        Figure& caption(std::string text);
        Figure& theme(const Theme& theme);
        // "dark", "light", "paper", "neon"
        Figure& theme(const std::string& name);
        Figure& size(float width, float height);
        // How the columns and rows share the room: {2, 1} is two thirds and one.
        Figure& columns(std::vector<float> shares);
        Figure& rows(std::vector<float> shares);
        // All axes have the x (y) limits of all of them, or those that are set for one,
        // and are zoomed and panned together.
        Figure& linkX(bool on = true);
        Figure& linkY(bool on = true);

        [[nodiscard]] float width() const;
        [[nodiscard]] float height() const;

        // Writes a picture, by its extension: .png with `scale` pixels to a unit, or .svg
        // and .pdf, which are sharp at any size. Throws std::runtime_error if it cannot.
        void save(const std::filesystem::path& file, float scale = 2) const;
        // The PNG file itself, as a notebook wants it.
        [[nodiscard]] std::vector<unsigned char> png(float scale = 2) const;
        [[nodiscard]] std::string svg() const;
        [[nodiscard]] std::string pdf() const;
        // RGBA, the first row at the top; its size goes to `width` and `height`.
        [[nodiscard]] std::vector<unsigned char> pixels(int& width, int& height, float scale = 2) const;

        // Opens a window with it, and returns when that is closed. See Window for one
        // that stays open while your program goes on.
        void show() const;

        // Draws it into `box` of an interface. ui::Figure does this, with the mouse.
        void draw(ui::Painter& painter, const ui::Rect& box) const;

        // Goes up when it would be drawn differently.
        [[nodiscard]] size_t version() const;

        [[nodiscard]] const std::shared_ptr<FigureState>& figure() const { return figure_; }

    private:
        std::shared_ptr<FigureState> figure_;
    };

}// namespace threepp::plot

#endif//THREEPP_PLOT_FIGURE_HPP
