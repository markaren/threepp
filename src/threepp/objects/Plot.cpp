
#include "threepp/objects/Plot.hpp"

#include "threepp/canvas/Monitor.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/TextSprite.hpp"
#include "threepp/renderers/Renderer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace threepp;

namespace {

    using Samples = std::deque<std::pair<double, double>>;
    using Range = std::pair<double, double>;

    // An axis range and the distance between its ticks.
    struct Axis {
        Range range;
        double step;
    };

    // Draw order inside a plot, as renderOrder. Series i takes kLines + 3i and
    // the two above it.
    constexpr int kBackground = 0, kGrid = 1, kAxis = 2, kLines = 10, kDots = 500, kText = 1000;

    using Point = Vector2;

    // Flat colour as given, drawn over whatever is there.
    void overlayState(Material& material) {
        material.transparent = true;// one render list, so renderOrder alone decides
        material.depthTest = false;
        material.depthWrite = false;
        material.toneMapped = false;
        material.forceSinglePass = true;// flat: no far side to draw first
    }

    // Triangles of one colour, rebuilt in place. The vertex buffer grows in
    // powers of two, and the draw range keeps the part in use.
    class Fill {

    public:
        Fill(Object3D& parent, const Color& color, float opacity, int order)
            : material_(MeshBasicMaterial::create()) {

            material_->color = color;
            material_->opacity = opacity;
            material_->side = Side::Double;
            overlayState(*material_);

            mesh_ = Mesh::create(BufferGeometry::create(), material_);
            mesh_->renderOrder = order;
            mesh_->frustumCulled = false;// no bounding sphere is kept up to date
            mesh_->visible = false;
            parent.add(mesh_);
        }

        void setColor(const Color& color) { material_->color = color; }

        void clear() { xyz_.clear(); }

        void triangle(const Point& a, const Point& b, const Point& c) {
            xyz_.insert(xyz_.end(), {a.x, a.y, 0.f, b.x, b.y, 0.f, c.x, c.y, 0.f});
        }

        void quad(const Point& a, const Point& b, const Point& c, const Point& d) {
            triangle(a, b, c);
            triangle(a, c, d);
        }

        void rect(float x0, float y0, float x1, float y1) {
            quad({x0, y0}, {x1, y0}, {x1, y1}, {x0, y1});
        }

        void disc(const Point& center, float radius) {
            constexpr int segments = 24;
            const auto at = [&](int i) {
                const float a = math::TWO_PI * static_cast<float>(i) / segments;
                return Point{center.x + radius * std::cos(a), center.y + radius * std::sin(a)};
            };
            for (int i = 0; i < segments; ++i) triangle(center, at(i), at(i + 1));
        }

        void roundedRect(float width, float height, float radius) {
            radius = std::min({radius, width / 2, height / 2});
            const Point centers[]{{width - radius, height - radius}, {radius, height - radius}, {radius, radius}, {width - radius, radius}};
            std::vector<Point> outline;
            constexpr int segments = 6;
            for (int corner = 0; corner < 4; ++corner) {
                for (int i = 0; i <= segments; ++i) {
                    const float a = math::PI / 2 * (static_cast<float>(corner) + static_cast<float>(i) / segments);
                    outline.push_back({centers[corner].x + radius * std::cos(a), centers[corner].y + radius * std::sin(a)});
                }
            }
            const Point middle{width / 2, height / 2};
            for (size_t i = 0; i < outline.size(); ++i) triangle(middle, outline[i], outline[(i + 1) % outline.size()]);
        }

        // A polyline `width` wide: mitred joins, bevelled where it turns sharply.
        void ribbon(const std::vector<Point>& points, float width) {
            // Points too close to give a direction are dropped, the last one kept.
            kept_.clear();
            for (size_t i = 0; i < points.size(); ++i) {
                if (!kept_.empty() && std::hypot(points[i].x - kept_.back().x, points[i].y - kept_.back().y) < 0.5f) {
                    if (i + 1 == points.size() && kept_.size() > 1) kept_.back() = points[i];
                    continue;
                }
                kept_.push_back(points[i]);
            }
            if (kept_.size() < 2) return;

            const float half = width / 2;
            const auto normal = [&](size_t i) {
                const float dx = kept_[i + 1].x - kept_[i].x, dy = kept_[i + 1].y - kept_[i].y;
                const float length = std::max(std::hypot(dx, dy), 1e-6f);
                return Point{-dy / length, dx / length};
            };

            Point lastLeft{}, lastRight{};
            bool started = false;
            const auto emit = [&](const Point& at, float ox, float oy) {
                const Point left{at.x + ox, at.y + oy}, right{at.x - ox, at.y - oy};
                if (started) quad(lastRight, right, left, lastLeft);
                lastLeft = left;
                lastRight = right;
                started = true;
            };

            Point n = normal(0);
            emit(kept_.front(), n.x * half, n.y * half);
            for (size_t i = 1; i + 1 < kept_.size(); ++i) {
                const Point next = normal(i);
                const float mx = n.x + next.x, my = n.y + next.y;
                const float squared = mx * mx + my * my;
                if (squared > 1.f) {// turns less than 120 degrees: one mitred pair
                    emit(kept_[i], mx * 2 * half / squared, my * 2 * half / squared);
                } else {
                    emit(kept_[i], n.x * half, n.y * half);
                    emit(kept_[i], next.x * half, next.y * half);
                }
                n = next;
            }
            emit(kept_.back(), n.x * half, n.y * half);
        }

        void commit() {
            const size_t vertices = xyz_.size() / 3;
            mesh_->visible = vertices > 0;
            if (vertices == 0) return;

            if (vertices > capacity_) {
                capacity_ = 96;
                while (capacity_ < vertices) capacity_ *= 2;
                if (const auto old = mesh_->geometry()) old->dispose();
                position_ = FloatBufferAttribute::create(std::vector<float>(capacity_ * 3, 0.f), 3);
                auto geometry = BufferGeometry::create();
                geometry->setAttribute("position", position_);
                mesh_->setGeometry(geometry);
            }

            std::copy(xyz_.begin(), xyz_.end(), position_->array().begin());
            position_->needsUpdate();
            mesh_->geometry()->setDrawRange(0, static_cast<int>(vertices));
        }

    private:
        std::shared_ptr<MeshBasicMaterial> material_;
        std::shared_ptr<Mesh> mesh_;
        std::shared_ptr<FloatBufferAttribute> position_;
        std::vector<float> xyz_;
        std::vector<Point> kept_;
        size_t capacity_ = 0;
    };

    // Text sprites reused from build to build, so unchanged text is not rasterized again.
    class Labels {

    public:
        Labels(Object3D& parent, const Font& font): parent_(parent), font_(font) {}

        void begin(float height, int rows) {
            height_ = height;
            rows_ = rows;
            used_ = 0;
        }

        TextSprite& add(const std::string& text, const Color& color) {
            if (used_ == sprites_.size()) {
                auto sprite = TextSprite::create(font_, height_, TextBox::Line);
                overlayState(*sprite->material());
                sprite->renderOrder = kText;
                parent_.add(sprite);
                sprites_.push_back(sprite);
            }
            auto& sprite = *sprites_[used_++];
            sprite.visible = true;
            sprite.setWorldScale(height_);
            sprite.setRasterRows(rows_);
            if (!(sprite.getColor() == color)) sprite.setColor(color);
            sprite.setText(text);
            sprite.materialAs<SpriteMaterial>()->rotation = 0;
            return sprite;
        }

        void end() {
            for (size_t i = used_; i < sprites_.size(); ++i) sprites_[i]->visible = false;
        }

    private:
        Object3D& parent_;
        const Font& font_;
        std::vector<std::shared_ptr<TextSprite>> sprites_;
        size_t used_ = 0;
        float height_ = 1;
        int rows_ = 1;
    };

    // What draws one series in the scene.
    struct Line {
        Line(Object3D& parent, const Color& color, const Color& surface, int order)
            : outer(parent, color, 1.f / 3, order), middle(parent, color, 0.5f, order + 1), core(parent, color, 1, order + 2),
              key(parent, color, 1, order + 2), ring(parent, surface, 1, kDots), halo(parent, color, 0.4f, kDots + 1),
              dot(parent, color, 1, kDots + 2) {}

        // The line is three ribbons, two thirds of a pixel apart in width, whose
        // opacities compose to a third, two thirds and all of the colour from the
        // edge in. That is its anti-aliasing where the target has no samples of
        // its own (the Vulkan overlay).
        Fill outer, middle, core, key, ring, halo, dot;
    };

    // The plot as an object of a scene: flat meshes and text sprites.
    class SceneSurface: public Plot::Surface {

    public:
        SceneSurface(Plot& plot, const Plot::Theme& theme, const Font& font)
            : theme_(theme),
              background_(*root, theme.background, theme.backgroundOpacity, kBackground),
              grid_(*root, theme.grid, 1, kGrid),
              axis_(*root, theme.axis, 1, kAxis),
              labels_(*root, font) {

            plot.add(root);
        }

        const std::shared_ptr<Group> root = Group::create();

        void begin(const std::vector<std::shared_ptr<Plot::Series>>& series, float textHeight, float density) {
            labels_.begin(textHeight, std::max(1, static_cast<int>(std::lround(textHeight * density))));
            placed_.clear();
            while (lines_.size() < series.size()) {
                const auto i = lines_.size();
                lines_.push_back(std::make_unique<Line>(*root, series[i]->color(), theme_.background, kLines + 3 * static_cast<int>(i)));
            }
            for (size_t i = 0; i < lines_.size(); ++i) {
                auto& line = *lines_[i];
                for (Fill* fill : {&line.outer, &line.middle, &line.core, &line.key, &line.halo, &line.dot}) {
                    fill->clear();
                    if (i < series.size()) fill->setColor(series[i]->color());
                }
                line.ring.clear();
            }
            background_.clear();
            grid_.clear();
            axis_.clear();
        }

        void end() {
            labels_.end();
            for (TextSprite* label : placed_) {
                if (label) label->visible = false;// measured, and left out
            }
            background_.commit();
            grid_.commit();
            axis_.commit();
            for (const auto& line : lines_) {
                for (Fill* fill : {&line->outer, &line->middle, &line->core, &line->key, &line->ring, &line->halo, &line->dot}) {
                    fill->commit();
                }
            }
        }

        Label label(const std::string& text, bool muted) override {
            auto& sprite = labels_.add(text, muted ? theme_.muted : theme_.text);
            placed_.push_back(&sprite);
            return {placed_.size() - 1, static_cast<float>(sprite.scale.x), static_cast<float>(sprite.scale.y)};
        }

        void place(const Label& label, float x, float y, bool turned) override {
            auto& sprite = *placed_[label.id];
            placed_[label.id] = nullptr;
            if (turned) {
                sprite.materialAs<SpriteMaterial>()->rotation = math::PI / 2;
                sprite.center.set(0.5f, 0.5f);
                sprite.position.set(x + label.height / 2, y + label.width / 2, 0);
            } else {
                sprite.center.set(0, 0);
                sprite.position.set(x, y, 0);
            }
        }

        void background(float width, float height, float radius) override { background_.roundedRect(width, height, radius); }

        void rule(Rule kind, float x0, float y0, float x1, float y1) override {
            (kind == Rule::Grid ? grid_ : axis_).rect(x0, y0, x1, y1);
        }

        void key(size_t series, float x0, float y0, float x1, float y1) override { lines_[series]->key.rect(x0, y0, x1, y1); }

        void line(size_t series, const std::vector<Vector2>& points, float width) override {
            auto& line = *lines_[series];
            line.outer.ribbon(points, width + 0.67f);
            line.middle.ribbon(points, width);
            line.core.ribbon(points, std::max(0.5f, width - 0.67f));
        }

        void dot(size_t series, const Vector2& at, float radius) override {
            auto& line = *lines_[series];
            line.ring.disc(at, 6 * radius / 4);
            line.halo.disc(at, 4.75f * radius / 4);
            line.dot.disc(at, radius);
        }

    private:
        const Plot::Theme& theme_;
        Fill background_, grid_, axis_;
        Labels labels_;
        std::vector<TextSprite*> placed_;// null once placed
        std::vector<std::unique_ptr<Line>> lines_;
    };

    // 1, 2, 2.5 or 5 times a power of ten, giving at most `intervals` across `span`.
    double niceStep(double span, int intervals) {
        if (!(span > 0) || !std::isfinite(span)) return 1;
        const double raw = span / intervals;
        const double magnitude = std::pow(10.0, std::floor(std::log10(raw)));
        // The tolerance keeps a range of whole steps at that step: 1.2 / 6 may
        // come out a hair above 0.2.
        const double n = raw / magnitude / (1 + 1e-9);
        const double nice = n <= 1 ? 1 : n <= 2 ? 2
                                    : n <= 2.5  ? 2.5
                                    : n <= 5    ? 5
                                                : 10;
        return nice * magnitude;
    }

    int decimalsOf(double step) {
        double scaled = step;
        for (int decimals = 0; decimals < 9; ++decimals, scaled *= 10) {
            if (std::abs(scaled - std::round(scaled)) < 1e-6 * scaled) return decimals;
        }
        return 9;
    }

    // A value as an axis with ticks `step` apart writes it, or with `more` decimals.
    std::string formatValue(double value, double step, int more = 0) {
        char buffer[48];
        const int decimals = decimalsOf(step) + more;
        if (std::abs(value) >= 1e7 || decimals > 6) {
            // As many digits as tell one tick from the next.
            const double digits = value == 0 ? 0 : std::floor(std::log10(std::abs(value))) - std::floor(std::log10(step)) + 2 + more;
            std::snprintf(buffer, sizeof buffer, "%.*g", static_cast<int>(std::clamp(digits, 4., 15.)), value);
        } else {
            if (std::abs(value) < 0.5 * std::pow(10.0, -decimals)) value = 0;// no "-0"
            std::snprintf(buffer, sizeof buffer, "%.*f", decimals, value);
        }
        return buffer;
    }

    std::vector<double> ticksOf(const Range& range, double step) {
        std::vector<double> ticks;
        for (double k = std::ceil(range.first / step - 1e-6);
             k * step <= range.second + step * 1e-6 && ticks.size() < 100; ++k) {
            ticks.push_back(k * step);
        }
        return ticks;
    }

    // Liang-Barsky: cuts the segment to the box, false if none of it is inside.
    bool clipSegment(double& x0, double& y0, double& x1, double& y1,
                     double left, double bottom, double right, double top) {
        const double dx = x1 - x0, dy = y1 - y0;
        double enter = 0, leave = 1;
        const double p[]{-dx, dx, -dy, dy};
        const double q[]{x0 - left, right - x0, y0 - bottom, top - y0};
        for (int i = 0; i < 4; ++i) {
            if (p[i] == 0) {
                if (q[i] < 0) return false;
                continue;
            }
            const double t = q[i] / p[i];
            if (p[i] < 0) {
                enter = std::max(enter, t);
            } else {
                leave = std::min(leave, t);
            }
        }
        if (enter > leave) return false;
        if (leave < 1) {
            x1 = x0 + leave * dx;
            y1 = y0 + leave * dy;
        }
        if (enter > 0) {
            x0 += enter * dx;
            y0 += enter * dy;
        }
        return true;
    }

    // The first, lowest, highest and last sample of every pixel column, in order:
    // what a line through all of them would show. x ascending.
    void decimate(const Samples& points, double origin, double columnsPerUnit, std::vector<std::pair<double, double>>& out) {
        out.clear();
        size_t first = 0, low = 0, high = 0, last = 0;
        double column = 0;
        bool open = false;
        const auto flush = [&] {
            if (!open) return;
            const size_t keep[]{first, std::min(low, high), std::max(low, high), last};
            for (int i = 0; i < 4; ++i) {
                if (i == 0 || keep[i] != keep[i - 1]) out.push_back(points[keep[i]]);
            }
            open = false;
        };
        for (size_t i = 0; i < points.size(); ++i) {
            const auto [x, y] = points[i];
            if (!std::isfinite(y)) {
                flush();
                out.push_back(points[i]);
                continue;
            }
            const double c = std::floor((x - origin) * columnsPerUnit);
            if (!open || c != column) {
                flush();
                open = true;
                column = c;
                first = low = high = last = i;
                continue;
            }
            if (y < points[low].second) low = i;
            if (y > points[high].second) high = i;
            last = i;
        }
        flush();
    }

    void checkLimits(double min, double max) {
        if (!(max > min) || !std::isfinite(max - min)) {
            throw std::invalid_argument("Plot: an axis range needs finite limits with max above min");
        }
    }

}// namespace

Plot::Theme Plot::Theme::dark() {
    return {Color(0x191919), 0.88f, Color(0xefefef), Color(0x9c9c9c), Color(0x303030), Color(0x575757),
            {Color(0x338ced), Color(0xe76624), Color(0x00a888), Color(0xd28e05),
             Color(0xe24d8b), Color(0x0aac23), Color(0x9887ef), Color(0xeb6263)}};
}

Plot::Theme Plot::Theme::light() {
    return {Color(0xffffff), 1.f, Color(0x191919), Color(0x666666), Color(0xe7e7e7), Color(0xb4b4b4),
            {Color(0x257de0), Color(0xf47230), Color(0x00b894), Color(0xf2a600),
             Color(0xee7fac), Color(0x008a17), Color(0x6a4ce2), Color(0xec4647)}};
}

Plot::Series::Series(std::string name, const Color& color, double window)
    : name_(std::move(name)), color_(color), window_(window) {}

void Plot::Series::add(double x, double y) {
    if (!std::isfinite(x)) return;

    if (!points_.empty() && x < points_.back().first) {
        if (window_ > 0) {
            points_.clear();
            ordered_ = true;
        } else {
            ordered_ = false;
        }
    }
    points_.emplace_back(x, y);

    // One sample stays left of the window, so the line reaches its edge.
    if (window_ > 0) {
        while (points_.size() > 2 && points_[1].first <= x - window_) points_.pop_front();
    }
    ++version_;
}

void Plot::Series::clear() {
    points_.clear();
    ordered_ = true;
    ++version_;
}

struct Plot::Impl {

    using Label = Surface::Label;

    // The number in a series' legend entry.
    struct Legend {
        float valueWidth = 0;// only grows, so a changing value does not shift the legend
        std::string value;   // and the x it was read at
        double valueAt = 0;
    };

    Options options;
    Font font;
    SceneSurface scene;

    std::vector<std::shared_ptr<Series>> series;
    std::vector<Legend> legends;

    std::optional<Range> fixedX, fixedY;
    Range xLimits{0, 1}, yLimits{0, 1};
    std::optional<Axis> heldY;
    float labelSpace = 0;// what the y labels need
    float minLabelSpace = 0;
    size_t settings = 0;// goes up with every change of one
    std::optional<size_t> drawn;// version() of the drawing in the scene
    std::array<float, 3> shape{};// width, height and text height last laid out
    std::vector<std::pair<double, double>> reduced;

    Impl(Plot& plot, const Options& opts)
        : options(opts),
          font(opts.font ? *opts.font : FontLoader().defaultFont()),
          scene(plot, options.theme, font) {}

    [[nodiscard]] size_t version() const {
        size_t sum = settings + series.size();
        for (const auto& s : series) sum += s->version_;
        return sum;
    }

    void update() {
        const size_t now = version();
        if (now == drawn) return;
        scene.begin(series, std::max(1.f, std::round(options.textHeight * options.scale)), options.textDensity);
        lay(options, scene);
        scene.end();
        drawn = now;
    }

    // Its ranges, margins and legend suited another size.
    void forgetShape() {
        labelSpace = 0;
        heldY.reset();
        for (auto& legend : legends) legend.valueWidth = 0;
    }

    [[nodiscard]] Range dataX() const {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (const auto& s : series) {
            for (const auto& [x, y] : s->points_) {
                lo = std::min(lo, x);
                hi = std::max(hi, x);
            }
        }
        if (lo > hi) return {0, options.window > 0 ? options.window : 1};
        if (options.window > 0) {
            // Fills from the left until the window is full, then scrolls.
            const double start = std::max(lo, hi - options.window);
            return {start, start + options.window};
        }
        if (hi <= lo) return {lo - 0.5, hi + 0.5};
        return {lo, hi};
    }

    // The extremes of the samples inside the x range.
    [[nodiscard]] std::optional<Range> dataY(const Range& x) const {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (const auto& s : series) {
            for (const auto& [px, py] : s->points_) {
                if (px < x.first || px > x.second || !std::isfinite(py)) continue;
                lo = std::min(lo, py);
                hi = std::max(hi, py);
            }
        }
        if (lo > hi) return std::nullopt;
        return Range{lo, hi};
    }

    // The samples' extremes widened to whole ticks: about `intervals` of them,
    // and never more than `most`.
    Axis autoY(const std::optional<Range>& data, int intervals, int most) {
        if (!data) return {{0, 1}, niceStep(1, intervals)};
        auto [lo, hi] = *data;
        if (hi <= lo) {
            const double half = std::max(std::abs(lo) * 0.1, 0.5);
            lo -= half;
            hi += half;
        } else {
            // Enough that the line does not run along the frame.
            const double room = (hi - lo) * 0.02;
            // Data that does not cross zero gets no padding past it.
            lo = lo >= 0 && lo - room < 0 ? 0 : lo - room;
            hi = hi <= 0 && hi + room > 0 ? 0 : hi + room;
        }
        // Rounding out adds intervals; if their labels no longer fit, the next
        // coarser step is taken.
        Axis result{{}, niceStep(hi - lo, intervals)};
        auto& [range, step] = result;
        for (;;) {
            range = {std::floor(lo / step + 1e-9) * step, std::ceil(hi / step - 1e-9) * step};
            if ((range.second - range.first) / step < most + 0.5) break;
            step = niceStep(step * 1.01, 1);
        }

        // A live plot keeps its range while the samples fit it and fill most of it.
        if (options.window > 0 && heldY && data->first >= heldY->range.first && data->second <= heldY->range.second &&
            range.second - range.first > 0.6 * (heldY->range.second - heldY->range.first)) {
            return *heldY;
        }
        heldY = result;
        return result;
    }

    // Draws the plot, as `options` has it, on `out`.
    void lay(const Options& options, Surface& out) {
        const float s = options.scale;
        const float width = std::round(options.width * s);
        const float height = std::round(options.height * s);
        const float textHeight = std::max(1.f, std::round(options.textHeight * s));
        const float lineWidth = std::max(1.f, options.lineWidth * s);
        const float pad = std::round(10 * s);
        const float gap = std::round(6 * s);
        const float hairline = std::max(1.f, std::floor(s));
        legends.resize(series.size());

        // Puts the point (ax, ay) of the label, (0, 0) its lower-left corner, at
        // (x, y), on whole units so the glyphs land on pixels.
        const auto place = [&](const Label& label, float x, float y, float ax, float ay) {
            out.place(label, std::round(x - ax * label.width), std::round(y - ay * label.height), false);
        };

        out.background(width, height, 8 * s);

        xLimits = fixedX ? *fixedX : dataX();
        const auto data = dataY(xLimits);

        // From the top: the title and the legend.
        float top = height - pad;
        if (!options.title.empty()) {
            place(out.label(options.title, false), pad, top, 0, 1);
            top -= textHeight + gap / 2;
        }

        const auto named = std::count_if(series.begin(), series.end(), [](const auto& se) { return !se->name_.empty(); });
        // A single series is named by the title, unless there is none to do it.
        if (named > 0 && (series.size() > 1 || options.legendValues || options.title.empty())) {
            const Range scale = fixedY ? *fixedY : data.value_or(Range{0, 1});
            const double step = niceStep(scale.second - scale.first, 5);
            const float keyWidth = std::round(14 * s);
            const float keyHeight = std::max(2.f, std::round(3 * s));
            const float between = std::round(14 * s);
            float x = pad;
            for (size_t i = 0; i < series.size(); ++i) {
                const auto& se = *series[i];
                if (se.name_.empty()) continue;
                auto& legend = legends[i];

                if (se.points_.empty()) {
                    legend.value.clear();
                } else if (options.legendValues) {
                    // A live value is read again every hundredth of the window:
                    // digits that change every frame cannot be followed, and
                    // each change is rasterized.
                    const auto [at, y] = se.points_.back();
                    if (options.window <= 0 || legend.value.empty() || at < legend.valueAt || at - legend.valueAt >= options.window / 100) {
                        legend.value = std::isfinite(y) ? formatValue(y, step, 1) : std::string();
                        legend.valueAt = at;
                    }
                }

                const auto name = out.label(se.name_, false);
                std::optional<Label> value;
                if (!legend.value.empty()) value = out.label(legend.value, false);
                if (value) legend.valueWidth = std::max(legend.valueWidth, value->width);

                const float entry = keyWidth + gap + name.width + (legend.valueWidth > 0 ? gap + legend.valueWidth : 0);
                if (x > pad && x + entry > width - pad) {
                    x = pad;
                    top -= textHeight;
                }
                const float keyY = std::round(top - textHeight / 2 - keyHeight / 2);
                out.key(i, x, keyY, x + keyWidth, keyY + keyHeight);
                place(name, x + keyWidth + gap, top, 0, 1);
                if (value) place(*value, x + keyWidth + gap + name.width + gap, top, 0, 1);
                x += entry + between;
            }
            top -= textHeight + gap / 2;
        }

        // From the bottom: the x label and the x tick labels, far enough below
        // the axis to clear the lowest y tick label at the corner.
        const float tickGap = std::round(0.45f * textHeight);
        // Without them, room for half of the lowest y tick label remains.
        const float tickRow = options.xTickLabels ? textHeight + tickGap : std::round(textHeight / 2);
        const float plotBottom = pad + (options.xLabel.empty() ? 0 : textHeight) + tickRow;
        const float plotTop = std::round(top - textHeight / 2);
        const float plotHeight = plotTop - plotBottom;

        const int yIntervals = std::max(2, static_cast<int>(plotHeight / (textHeight * 1.8f)));
        double yStep = 1;
        if (fixedY) {
            yLimits = *fixedY;
            const double span = yLimits.second - yLimits.first;
            yStep = niceStep(span, yIntervals);
            // An axis with fewer than three ticks hardly reads: a finer step is
            // taken if its labels still fit.
            for (int more = yIntervals + 1; more <= 3 * yIntervals && ticksOf(yLimits, yStep).size() < 3; ++more) {
                const double finer = niceStep(span, more);
                if (finer / span * plotHeight < textHeight * 1.2f) break;
                yStep = finer;
            }
        } else {
            const int most = std::max(yIntervals, static_cast<int>(plotHeight / (textHeight * 1.3f)));
            const auto fitted = autoY(data, yIntervals, most);
            yLimits = fitted.range;
            yStep = fitted.step;
        }

        std::vector<std::pair<double, Label>> yTicks;
        float widest = 0;
        for (const double v : ticksOf(yLimits, yStep)) {
            const auto label = out.label(formatValue(v, yStep), true);
            widest = std::max(widest, label.width);
            yTicks.emplace_back(v, label);
        }

        // The margin holds the widest tick label, and shrinks only by a lot so
        // that a live plot does not shift sideways.
        // A label of a letter or two ("V", "m") stays upright: turned, it reads
        // as another sign.
        std::optional<Label> yTitle;
        if (!options.yLabel.empty()) yTitle = out.label(options.yLabel, true);
        const bool turned = yTitle && yTitle->width > 1.6f * textHeight;
        const float titleColumn = !yTitle ? 0 : (turned ? textHeight : yTitle->width) + gap / 2;
        const float needed = std::ceil(pad + titleColumn + widest + gap);
        if (needed > labelSpace || needed < labelSpace - textHeight) labelSpace = needed;
        const float left = std::max(labelSpace, minLabelSpace);
        const float right = width - pad - std::round(textHeight * 0.8f);

        const bool room = plotHeight > textHeight && right - left > textHeight;
        const double xSpan = xLimits.second - xLimits.first;
        const double ySpan = yLimits.second - yLimits.first;
        const auto px = [&](double x) { return left + (x - xLimits.first) / xSpan * (right - left); };
        const auto py = [&](double y) { return plotBottom + (y - yLimits.first) / ySpan * plotHeight; };
        const auto gridY = [&](double v) { return std::round(static_cast<float>(py(v)) - hairline / 2); };

        for (const auto& [v, label] : yTicks) {
            if (!room) break;
            const float y = gridY(v);
            out.rule(Surface::Rule::Grid, left, y, right, y + hairline);
            place(label, left - gap, y + hairline / 2, 1, 0.5f);
        }

        if (room) {
            const int xIntervals = std::max(2, static_cast<int>((right - left) / (textHeight * 5)));
            const double xStep = niceStep(xSpan, xIntervals);
            float lastEnd = 0;
            for (const double v : ticksOf(xLimits, xStep)) {
                const float x = std::round(static_cast<float>(px(v)) - hairline / 2);
                out.rule(Surface::Rule::Grid, x, plotBottom, x + hairline, plotTop);
                if (!options.xTickLabels) continue;
                const auto label = out.label(formatValue(v, xStep), true);
                const float at = std::round(x + hairline / 2 - 0.5f * label.width);
                if (at < lastEnd + gap / 2 || at + label.width > width) continue;
                place(label, x + hairline / 2, plotBottom - tickGap, 0.5f, 1);
                lastEnd = at + label.width;
            }

            out.rule(Surface::Rule::Axis, left, plotBottom, right, plotBottom + hairline);
            if (yLimits.first < 0 && yLimits.second > 0) out.rule(Surface::Rule::Axis, left, gridY(0), right, gridY(0) + hairline);

            if (!options.xLabel.empty()) {
                place(out.label(options.xLabel, true), (left + right) / 2, pad, 0.5f, 0);
            }
        }

        if (yTitle && room) {
            if (turned) {
                // A quarter turn, so the label's width runs up the axis.
                out.place(*yTitle, pad, std::round((plotBottom + plotTop - yTitle->width) / 2), true);
            } else {
                // Beside the middle of the axis, but between two ticks: level
                // with one it would read as part of its number.
                double at = (plotBottom + plotTop) / 2;
                for (const auto& [v, label] : yTicks) {
                    if (std::abs(py(v) - at) < textHeight * 0.75) {
                        at = py(v) + yStep / ySpan * plotHeight / 2;
                        break;
                    }
                }
                place(*yTitle, pad, static_cast<float>(at), 0, 0.5f);
            }
        }

        std::vector<Point> run;
        for (size_t i = 0; room && i < series.size(); ++i) {
            const auto& se = *series[i];

            const auto flush = [&] {
                if (run.size() >= 2) out.line(i, run, lineWidth);
                run.clear();
            };

            bool have = false;
            double ax = 0, ay = 0;
            const auto draw = [&](const auto& samples) {
                for (const auto& [x, y] : samples) {
                    if (!std::isfinite(y)) {
                        flush();
                        have = false;
                        continue;
                    }
                    const double bx = px(x), by = py(y);
                    if (have) {
                        double x0 = ax, y0 = ay, x1 = bx, y1 = by;
                        if (clipSegment(x0, y0, x1, y1, left, plotBottom, right, plotTop)) {
                            const Point from{static_cast<float>(x0), static_cast<float>(y0)};
                            if (run.empty() || run.back().x != from.x || run.back().y != from.y) {
                                flush();
                                run.push_back(from);
                            }
                            run.push_back({static_cast<float>(x1), static_cast<float>(y1)});
                        } else {
                            flush();
                        }
                    }
                    ax = bx;
                    ay = by;
                    have = true;
                }
                flush();
            };

            if (se.ordered_ && static_cast<float>(se.points_.size()) > 4 * (right - left)) {
                decimate(se.points_, xLimits.first, (right - left) / xSpan, reduced);
                draw(reduced);
            } else {
                draw(se.points_);
            }

            // A dot on a live line's newest sample, and on a lone sample.
            if (!se.points_.empty() && (options.window > 0 || se.points_.size() == 1)) {
                const auto [x, y] = se.points_.back();
                const double dx = px(x), dy = py(y);
                if (std::isfinite(y) && dx >= left - 0.5 && dx <= right + 0.5 && dy >= plotBottom - 0.5 && dy <= plotTop + 0.5) {
                    const Point at{static_cast<float>(dx), static_cast<float>(dy)};
                    out.dot(i, at, 4 * s);
                }
            }
        }
    }
};

Plot::Plot(const Options& options)
    : pimpl_(std::make_unique<Impl>(*this, options)) {}

std::shared_ptr<Plot> Plot::create(const Options& options) {
    return std::make_shared<Plot>(options);
}

std::shared_ptr<Plot> Plot::create() {
    return create(Options{});
}

std::shared_ptr<Plot::Series> Plot::addSeries(const std::string& name, const std::optional<Color>& color) {
    const auto& palette = pimpl_->options.theme.series;
    const Color fallback = palette.empty() ? pimpl_->options.theme.text : palette[pimpl_->series.size() % palette.size()];
    auto series = std::shared_ptr<Series>(new Series(name, color.value_or(fallback), pimpl_->options.window));
    pimpl_->series.push_back(series);
    return series;
}

const std::vector<std::shared_ptr<Plot::Series>>& Plot::series() const {
    return pimpl_->series;
}

void Plot::setXLimits(double min, double max) {
    checkLimits(min, max);
    pimpl_->fixedX = Range{min, max};
    ++pimpl_->settings;
}

void Plot::setYLimits(double min, double max) {
    checkLimits(min, max);
    pimpl_->fixedY = Range{min, max};
    ++pimpl_->settings;
}

void Plot::autoXLimits() {
    pimpl_->fixedX.reset();
    ++pimpl_->settings;
}

void Plot::autoYLimits() {
    pimpl_->fixedY.reset();
    pimpl_->heldY.reset();
    ++pimpl_->settings;
}

std::pair<double, double> Plot::xLimits() const {
    return pimpl_->xLimits;
}

std::pair<double, double> Plot::yLimits() const {
    return pimpl_->yLimits;
}

float Plot::yLabelSpace() const {
    return pimpl_->labelSpace;
}

void Plot::setMinYLabelSpace(float units) {
    if (units == pimpl_->minLabelSpace) return;
    pimpl_->minLabelSpace = units;
    ++pimpl_->settings;
}

void Plot::setSize(float width, float height) {
    if (width == pimpl_->options.width && height == pimpl_->options.height) return;
    pimpl_->options.width = width;
    pimpl_->options.height = height;
    pimpl_->forgetShape();
    ++pimpl_->settings;
}

float Plot::width() const {
    return std::round(pimpl_->options.width * pimpl_->options.scale);
}

float Plot::height() const {
    return std::round(pimpl_->options.height * pimpl_->options.scale);
}

void Plot::update() {
    pimpl_->update();
}

const Plot::Options& Plot::options() const {
    return pimpl_->options;
}

std::size_t Plot::version() const {
    return pimpl_->version();
}

void Plot::draw(Surface& surface, const Options& as) {
    const std::array shape{as.width * as.scale, as.height * as.scale, as.textHeight * as.scale};
    if (shape != pimpl_->shape) {
        pimpl_->shape = shape;
        pimpl_->forgetShape();
    }
    pimpl_->lay(as, surface);
}

void Plot::updateMatrixWorld(bool force) {
    pimpl_->update();
    Object3D::updateMatrixWorld(force);
}

const std::string& Plot::type() const {
    static const std::string type = "Plot";
    return type;
}

void Plot::copy(const Object3D& source, bool recursive) {
    Object3D::copy(source, recursive);

    const auto plot = dynamic_cast<const Plot*>(&source);
    if (!plot || plot == this) return;

    pimpl_->series.clear();
    for (const auto& series : plot->pimpl_->series) {
        pimpl_->series.push_back(std::shared_ptr<Series>(new Series(*series)));
    }
    pimpl_->fixedX = plot->pimpl_->fixedX;
    pimpl_->fixedY = plot->pimpl_->fixedY;
    ++pimpl_->settings;
}

bool Plot::isOwnPart(const Object3D& child) const {
    return &child == pimpl_->scene.root.get();
}

std::shared_ptr<Object3D> Plot::createDefault() {
    return create(pimpl_->options);
}

Plot::~Plot() = default;

PlotOverlay::PlotOverlay(const std::optional<float>& scale)
    : scene_(Scene::create()), camera_(0, 1, 1, 0, 0.1f, 10) {

#ifdef __APPLE__
    // Window units are points here, and several pixels each.
    scale_ = scale.value_or(1.f);
    textDensity_ = monitor::contentScale().first;
#else
    scale_ = scale ? *scale : monitor::contentScale().first;
#endif
    camera_.position.z = 1;
}

std::shared_ptr<Plot> PlotOverlay::add(Plot::Options options, Corner corner) {
    options.scale = scale_;
    options.textDensity = textDensity_;
    auto plot = Plot::create(options);
    scene_->add(plot);
    plots_.emplace_back(plot, corner);
    return plot;
}

void PlotOverlay::remove(const Plot& plot) {
    const auto it = std::find_if(plots_.begin(), plots_.end(), [&](const auto& entry) { return entry.first.get() == &plot; });
    if (it == plots_.end()) return;
    scene_->remove(*it->first);
    plots_.erase(it);
}

void PlotOverlay::render(Renderer& renderer) {
    const auto size = renderer.size();
    const auto width = static_cast<float>(size.width());
    const auto height = static_cast<float>(size.height());
    if (width <= 0 || height <= 0) return;

    camera_.left = 0;
    camera_.right = width;
    camera_.top = height;
    camera_.bottom = 0;
    camera_.updateProjectionMatrix();

    // Plot areas in one corner start on the line the widest labels need.
    std::array<float, 4> space{};
    for (const auto& [plot, corner] : plots_) {
        if (!plot->visible) continue;
        plot->update();
        auto& widest = space[static_cast<size_t>(corner)];
        widest = std::max(widest, plot->yLabelSpace());
    }
    for (const auto& [plot, corner] : plots_) plot->setMinYLabelSpace(space[static_cast<size_t>(corner)]);

    const float gap = std::round(margin * scale_);
    std::array<float, 4> taken{};
    for (const auto& [plot, corner] : plots_) {
        if (!plot->visible) continue;
        const bool atRight = corner == Corner::TopRight || corner == Corner::BottomRight;
        const bool atTop = corner == Corner::TopLeft || corner == Corner::TopRight;
        auto& used = taken[static_cast<size_t>(corner)];
        const float x = atRight ? width - gap - plot->width() : gap;
        const float y = atTop ? height - gap - used - plot->height() : gap + used;
        plot->position.set(std::round(x), std::round(y), 0);
        used += plot->height() + gap;
    }

    const bool autoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.render(*scene_, camera_);
    renderer.autoClear = autoClear;
}
