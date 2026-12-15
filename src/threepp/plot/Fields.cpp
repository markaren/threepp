// Marks of two dimensions that cover an area: heat maps, contours, tables,
// pictures, hexagons, vector fields.

#include "Marks.hpp"

#include "threepp/textures/Image.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <cstring>
#include <deque>
#include <numbers>
#include <stdexcept>

using namespace threepp;
using namespace threepp::plot;

namespace {

    void write(Pixels& p, int i, int j, std::uint32_t color) { std::memcpy(&p.rgba[(static_cast<size_t>(j) * p.w + i) * 4], &color, 4); }

    // What a grid of so many parts covers of an axis. A logarithm has no place for zero,
    // and begins at the first part that is above it.
    void cover(Extent::Axis& axis, const Range& range, int parts) {
        axis.add(range.first);
        axis.add(range.second);
        const double span = range.second - range.first;
        for (int k = 1; axis.log && k < parts; ++k) {
            if (const double v = range.first + span * k / parts; v > 1.0e-9 * std::abs(span)) axis.add(v);
        }
    }

    // Four places in a pixel, none above another.
    constexpr std::array<std::pair<float, float>, 4> kPlaces{std::pair{-0.125f, -0.375f}, std::pair{0.375f, -0.125f}, std::pair{-0.375f, 0.125f}, std::pair{0.125f, 0.375f}};

    // What a field shows of polar axes, with smooth edges: `color` says the colour of an
    // angle, from `from` on, and a distance, or nothing.
    template<class F>
    void paintRound(Pixels& out, const Painted::Places& places, double from, float opacity, F&& color) {
        ThreadPool::shared().parallelFor(0, out.h, [&](int j) {
            for (int i = 0; i < out.w; ++i) {
                float r = 0, g = 0, b = 0;
                int n = 0;
                for (const auto& [right, down] : kPlaces) {
                    const auto [x, y] = places.at(i, j, right, down, from);
                    if (!std::isfinite(x)) continue;
                    if (const std::optional<Rgba> c = color(x, y)) {
                        r += c->r;
                        g += c->g;
                        b += c->b;
                        ++n;
                    }
                }
                if (n == 0) continue;
                const float k = 1.f / static_cast<float>(n);
                write(out, i, j, Rgba(r * k, g * k, b * k, opacity * static_cast<float>(n) * 0.25f).packed());
            }
        });
    }

    // ---- Heat maps ----------------------------------------------------------------

    class HeatMark: public Made<Field> {

    public:
        FieldStyle style;

        HeatMark(Grid grid, FieldStyle s): style(std::move(s)) {
            grid_ = std::move(grid);
            label_ = style.label;
        }

        [[nodiscard]] int layer() const override { return 0; }
        [[nodiscard]] int colors() const override { return 0; }

        // Cells reach half a step beyond the first and last points.
        [[nodiscard]] std::pair<Range, Range> reach() const {
            const double dx = grid_.cols > 1 ? 0.5 * (grid_.x.second - grid_.x.first) / (grid_.cols - 1) : 0.5;
            const double dy = grid_.rows > 1 ? 0.5 * (grid_.y.second - grid_.y.first) / (grid_.rows - 1) : 0.5;
            if (style.smooth) return {grid_.x, grid_.y};
            return {{grid_.x.first - dx, grid_.x.second + dx}, {grid_.y.first - dy, grid_.y.second + dy}};
        }

        void extend(Extent& e, const AxesState& axes) const override {
            const auto [x, y] = reach();
            // The points of the grid, and the edges of its cells. Nothing is nearer than the
            // middle of polar axes.
            cover(e.x, x, style.smooth ? grid_.cols - 1 : 2 * grid_.cols);
            cover(e.y, {axes.polar && grid_.y.first >= 0 ? std::max(0.0, y.first) : y.first, y.second}, style.smooth ? grid_.rows - 1 : 2 * grid_.rows);
            e.x.exact = e.y.exact = true;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            return ColorScale{style.map.on(theme), colorRange(style.range, style.map, grid_.range()), style.label, style.bar};
        }

        void draw(const Frame& f) const override {
            const auto [rx, ry] = reach();
            if (f.polar) {
                painted_.draw(f, discOf(f), version_, [&](Pixels& out, const Painted::Places& places) {
                    const auto colors = scale(f.theme);
                    const Grid whole = style.smooth ? closed(grid_) : Grid();
                    std::vector<Rgba> table;
                    for (int i = 0; i < 1024; ++i) table.push_back(colors->map(i / 1023.0));
                    const double x0 = rx.first, y0 = ry.first, dx = (rx.second - rx.first) / grid_.cols, dy = (ry.second - ry.first) / grid_.rows;
                    paintRound(out, places, x0, style.opacity, [&](double x, double y) -> std::optional<Rgba> {
                        double v = kNaN;
                        if (style.smooth) {
                            v = whole.sample(x, y);
                        } else if (const double c = std::floor((x - x0) / dx), r = std::floor((y - y0) / dy); c >= 0 && r >= 0 && c < grid_.cols && r < grid_.rows) {
                            v = grid_.at(static_cast<int>(c), static_cast<int>(r));
                        }
                        if (!std::isfinite(v)) return std::nullopt;
                        return table[static_cast<size_t>(std::clamp(colors->part(v), 0.0, 1.0) * 1023.0 + 0.5)];
                    });
                });
                return;
            }
            const Vector2 a = f.at(rx.first, ry.first), b = f.at(rx.second, ry.second);
            const Rect where{std::min(a.x, b.x), std::min(a.y, b.y), std::abs(b.x - a.x), std::abs(b.y - a.y)};
            painted_.draw(f, where, version_, [&](Pixels& out, const Painted::Places& places) {
                const auto &xs = places.xs, &ys = places.ys;
                const auto colors = scale(f.theme);
                const auto table = palette(*colors, style.opacity);
                const double dx = rx.second - rx.first, dy = ry.second - ry.first;
                ThreadPool::shared().parallelFor(0, out.h, [&](int j) {
                    for (int i = 0; i < out.w; ++i) {
                        double v;
                        if (style.smooth) {
                            v = grid_.sample(xs[i], ys[j]);
                        } else {
                            const int c = static_cast<int>(std::floor((xs[i] - rx.first) / dx * grid_.cols)), r = static_cast<int>(std::floor((ys[j] - ry.first) / dy * grid_.rows));
                            v = c < 0 || r < 0 || c >= grid_.cols || r >= grid_.rows ? kNaN : grid_.at(c, r);
                        }
                        if (std::isfinite(v)) write(out, i, j, table[static_cast<size_t>(std::clamp(colors->part(v), 0.0, 1.0) * 1023.0 + 0.5)]);
                    }
                });
            });
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto [rx, ry] = reach();
            const double px = f.polar ? f.round.x(pick.at - f.round.center, rx.first) : pick.x;
            const double cx = (px - rx.first) / (rx.second - rx.first) * grid_.cols, cy = (pick.y - ry.first) / (ry.second - ry.first) * grid_.rows;
            if (!(cx >= 0 && cy >= 0 && cx < grid_.cols && cy < grid_.rows)) return;
            const int c = static_cast<int>(cx), w = static_cast<int>(cy);
            const double v = style.smooth ? grid_.sample(px, pick.y) : grid_.at(c, w);
            const auto colors = scale(f.theme);
            r.rows.push_back({(*colors)(v), label_.empty() ? "value" : label_, formatValue(v), LegendKey::Kind::Box});
            r.rows.push_back({{}, f.axes.x.label.empty() ? (f.polar ? "angle" : "x") : f.axes.x.label, f.readX(px)});
            r.rows.push_back({{}, f.axes.y.label.empty() ? (f.polar ? "distance" : "y") : f.axes.y.label, readNumber(f.axes.y, pick.y)});
            if (style.smooth || f.polar) return;
            const auto edgeX = [&](int k) { return f.x(rx.first + (rx.second - rx.first) * k / grid_.cols); };
            const auto edgeY = [&](int k) { return f.y(ry.first + (ry.second - ry.first) * k / grid_.rows); };
            const Rect cell{std::min(edgeX(c), edgeX(c + 1)), std::min(edgeY(w), edgeY(w + 1)), std::abs(edgeX(c + 1) - edgeX(c)), std::abs(edgeY(w + 1) - edgeY(w))};
            if (cell.w > 5.f && cell.h > 5.f) r.box = cell;
        }

    private:
        Painted painted_;
    };

    // ---- Contours --------------------------------------------------------------------

    class ContourMark: public Made<Field> {

    public:
        ContourStyle style;

        ContourMark(Grid grid, ContourStyle s): style(std::move(s)) {
            set(std::move(grid));
            label_ = style.label;
            color_ = style.color;
            std::vector<double> at;
            std::copy_if(style.at.begin(), style.at.end(), std::back_inserter(at), [](double v) { return std::isfinite(v); });
            std::sort(at.begin(), at.end());
            at.erase(std::unique(at.begin(), at.end()), at.end());
            style.at = std::move(at);
        }

        // One level has nothing between it and another.
        [[nodiscard]] bool filled() const { return style.fill && style.at.size() != 1; }
        [[nodiscard]] int layer() const override { return filled() ? 0 : 1; }
        [[nodiscard]] int colors() const override { return 0; }

        void extend(Extent& e, const AxesState&) const override {
            cover(e.x, grid_.x, grid_.cols - 1);
            cover(e.y, grid_.y, grid_.rows - 1);
            e.x.exact = e.y.exact = true;
        }

        void set(Grid grid) override {
            need(grid.cols > 1 && grid.rows > 1, "contours take a grid of two columns and rows or more");
            Field::set(std::move(grid));
        }

        [[nodiscard]] std::vector<double> levels() const {
            if (!style.at.empty()) return style.at.data();
            const Range data = colorRange(style.range, style.map, grid_.range());
            // A field that is one value but for rounding lies in one band: a line through
            // it would follow the rounding.
            if (const Range band = widened(data, false); band != data) return {band.first, band.second};
            const double step = niceStep(data.first, data.second, style.levels);
            const double first = std::floor(data.first / step + 1.0e-9);
            std::vector<double> out;
            // Counted in whole numbers: 1 added to a large `first` may be lost to rounding.
            for (int i = 0; out.size() < 2 || (first + i - 1) * step < data.second - 1.0e-9 * step; ++i) {
                if (const double level = (first + i) * step; out.empty() || level > out.back()) out.push_back(level);
            }
            return out;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            const auto at = levels();
            ColorScale s{style.map.on(theme), {at.front(), at.back()}, style.label, style.bar && filled()};
            s.steps = at;
            return s;
        }

        void draw(const Frame& f) const override {

            const auto at = levels();
            const auto colors = scale(f.theme);

            if (const size_t now = 2 * version_ + f.polar; fineOf_ != now) {
                fineOf_ = now;
                fine_ = refined(f.polar ? closed(grid_) : grid_, std::clamp(240 / std::max(1, std::min(grid_.cols, grid_.rows)), 1, 16));
                lines_.clear();
                if (style.lines) {
                    for (const double v : at) lines_.push_back(isolines(fine_, v));
                }
            }

            // What is past levels that were given stays empty. Between its points the
            // finer grid may go a little past the data, which is not meant.
            const Range data = grid_.range();
            const double slack = 1.0e-9 * (at.back() - at.front());
            const auto isPast = [&](double v) {
                const double held = std::clamp(v, data.first, data.second);
                return !style.at.empty() && (held < at.front() - slack || held > at.back() + slack);
            };
            if (filled() && f.polar) {
                painted_.draw(f, discOf(f), version_, [&](Pixels& out, const Painted::Places& places) {
                    std::vector<Rgba> bands;
                    for (size_t i = 0; i + 1 < at.size(); ++i) bands.push_back((*colors)(0.5 * (at[i] + at[i + 1])));
                    paintRound(out, places, fine_.x.first, style.opacity, [&](double x, double y) -> std::optional<Rgba> {
                        const double v = fine_.sample(x, y);
                        if (!std::isfinite(v) || isPast(v)) return std::nullopt;
                        return bands[std::clamp<std::ptrdiff_t>(std::upper_bound(at.begin(), at.end(), v) - at.begin() - 1, 0, static_cast<std::ptrdiff_t>(bands.size()) - 1)];
                    });
                });
            } else if (filled()) {
                const Vector2 a = f.at(grid_.x.first, grid_.y.first), b = f.at(grid_.x.second, grid_.y.second);
                const Rect where{std::min(a.x, b.x), std::min(a.y, b.y), std::abs(b.x - a.x), std::abs(b.y - a.y)};
                painted_.draw(f, where, version_, [&](Pixels& out, const Painted::Places& places) {
                    const auto &xs = places.xs, &ys = places.ys;
                    // The colour of each band is that of its middle.
                    std::vector<Rgba> bands;
                    for (size_t i = 0; i + 1 < at.size(); ++i) bands.push_back((*colors)(0.5 * (at[i] + at[i + 1])));
                    const double dx = out.w > 1 ? (xs[1] - xs[0]) * 0.25 : 0, dy = out.h > 1 ? (ys[1] - ys[0]) * 0.25 : 0;
                    ThreadPool::shared().parallelFor(0, out.h, [&](int j) {
                        for (int i = 0; i < out.w; ++i) {
                            float r = 0, g = 0, b = 0;
                            int n = 0;
                            for (const auto& [ox, oy] : {std::pair{-1, -1}, std::pair{1, -1}, std::pair{-1, 1}, std::pair{1, 1}}) {
                                const double v = fine_.sample(xs[i] + ox * dx, ys[j] + oy * dy);
                                if (!std::isfinite(v) || isPast(v)) continue;
                                const auto k = std::clamp<std::ptrdiff_t>(std::upper_bound(at.begin(), at.end(), v) - at.begin() - 1, 0, static_cast<std::ptrdiff_t>(bands.size()) - 1);
                                r += bands[k].r;
                                g += bands[k].g;
                                b += bands[k].b;
                                ++n;
                            }
                            if (n == 0) continue;
                            const auto k = 1.f / static_cast<float>(n);
                            write(out, i, j, Rgba(r * k, g * k, b * k, style.opacity * static_cast<float>(n) * 0.25f).packed());
                        }
                    });
                });
            }

            if (!style.lines) return;
            const float size = f.theme.fontSize * 0.82f;
            const auto texts = formatValues(at);
            std::vector<Rect> taken;
            for (size_t l = 0; l < lines_.size(); ++l) {
                const Rgba band = (*colors)(at[l]);
                const Rgba color = color_ ? *color_ : filled() ? (luminance(band) > 0.3f ? Rgba(0, 0, 0, 0.4f) : Rgba(1, 1, 1, 0.45f)) : band;
                for (const auto& line : lines_[l]) {
                    Points points;
                    for (const auto& p : line) {
                        const double x = fine_.x.first + (fine_.x.second - fine_.x.first) * p.x / (fine_.cols - 1), y = fine_.y.first + (fine_.y.second - fine_.y.first) * p.y / (fine_.rows - 1);
                        if (f.polar && !f.shows(x, y)) {
                            if (points.size() > 1) f.pen.stroke(points, style.width, color);
                            points.clear();
                            continue;
                        }
                        points.push_back(f.at(x, y));
                    }
                    if (!style.numbers) {
                        f.pen.stroke(points, style.width, color);
                        continue;
                    }
                    number(f, points, texts[l], size, color, filled() ? inkOn(band) : f.theme.text, taken);
                }
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty() || filled() || !color_) return {};
            return {{label_, color_.valueOr(f.theme.text)}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const double px = f.polar ? f.round.x(pick.at - f.round.center, grid_.x.first) : pick.x, v = grid_.sample(px, pick.y);
            if (!std::isfinite(v)) return;
            const auto colors = scale(f.theme);
            r.rows.push_back({colors ? (*colors)(v) : f.theme.text, label_.empty() ? "value" : label_, formatValue(v), LegendKey::Kind::Box});
            r.rows.push_back({{}, f.axes.x.label.empty() ? (f.polar ? "angle" : "x") : f.axes.x.label, f.readX(px)});
            r.rows.push_back({{}, f.axes.y.label.empty() ? (f.polar ? "distance" : "y") : f.axes.y.label, readNumber(f.axes.y, pick.y)});
        }

    private:
        Painted painted_;
        mutable Grid fine_;
        mutable size_t fineOf_{0};
        mutable std::vector<std::vector<Points>> lines_;

        // Draws the line with its number where it is flattest, and nothing under it.
        void number(const Frame& f, const Points& line, const std::string& text, float size, const Rgba& color, const Rgba& ink, std::vector<Rect>& taken) const {

            const float w = f.pen.textWidth(text, size) + 6.f, h = size + 3.f;
            float length = 0.f;
            for (size_t i = 0; i + 1 < line.size(); ++i) length += std::hypot(line[i + 1].x - line[i].x, line[i + 1].y - line[i].y);
            std::optional<Vector2> best;
            if (length > 3.5f * w) {
                float least = 0.45f * h;
                size_t from = 0;
                for (size_t i = 0; i < line.size(); i += 2) {
                    from = i;
                    float lo = line[i].y, hi = line[i].y;
                    size_t k = i;
                    while (k + 1 < line.size() && std::abs(line[k].x - line[from].x) < w) {
                        ++k;
                        lo = std::min(lo, line[k].y);
                        hi = std::max(hi, line[k].y);
                        if (hi - lo > least) break;
                    }
                    if (hi - lo > least || std::abs(line[k].x - line[from].x) < w) continue;
                    const Vector2 c(0.5f * (line[k].x + line[from].x), 0.5f * (lo + hi));
                    const Rect r{c.x - 0.5f * w, c.y - 0.5f * h, w, h};
                    if (r.x < f.area.x + 4.f || r.right() > f.area.right() - 4.f || r.y < f.area.y + 2.f || r.bottom() > f.area.bottom() - 2.f) continue;
                    if (std::any_of(taken.begin(), taken.end(), [&](const Rect& t) { return r.intersect(t).w > 0.f && r.intersect(t).h > 0.f; })) continue;
                    least = std::max(0.05f * h, hi - lo);
                    best = c;
                }
            }
            if (!best) {
                f.pen.stroke(line, style.width, color);
                return;
            }
            const Rect r{best->x - 0.5f * w, best->y - 0.5f * h, w, h};
            taken.push_back({r.x - 12.f, r.y - 12.f, r.w + 24.f, r.h + 24.f});
            Points part;
            for (const auto& p : line) {
                if (r.contains(p)) {
                    if (part.size() > 1) f.pen.stroke(part, style.width, color);
                    part.clear();
                } else {
                    part.push_back(p);
                }
            }
            if (part.size() > 1) f.pen.stroke(part, style.width, color);
            f.pen.text(text, best->x, best->y + size * 0.35f, size, ink, Align::Center);
        }
    };

    // ---- Tables ------------------------------------------------------------------------

    class TableMark: public Made<Field> {

    public:
        std::vector<std::string> down, across;
        TableStyle style;

        TableMark(std::vector<std::string> rows, std::vector<std::string> cols, Grid cells, TableStyle s)
            : down(std::move(rows)), across(std::move(cols)), style(std::move(s)) {
            label_ = style.label;
            set(std::move(cells));
        }

        void set(Grid cells) override {
            need(cells.rows == static_cast<int>(down.size()) && cells.cols == static_cast<int>(across.size()), "a table has a cell for each of its rows and columns");
            Field::set(std::move(cells));
        }
        [[nodiscard]] bool bends() const override { return false; }
        [[nodiscard]] double cellAt(size_t i, size_t j) const { return grid_.at(static_cast<int>(i), static_cast<int>(j)); }

        [[nodiscard]] int layer() const override { return 0; }
        [[nodiscard]] int colors() const override { return 0; }
        [[nodiscard]] const std::vector<std::string>* names(bool ofX) const override { return ofX ? &across : &down; }

        void extend(Extent& e, const AxesState&) const override {
            e.x.add(-0.5);
            e.x.add(static_cast<double>(across.size()) - 0.5);
            e.y.add(-0.5);
            e.y.add(static_cast<double>(down.size()) - 0.5);
            e.x.exact = e.y.exact = true;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            return ColorScale{style.map.on(theme), colorRange(style.range, style.map, grid_.range()), style.label, style.bar};
        }

        // Where column i and row j of the axes are.
        [[nodiscard]] Rect cell(size_t i, size_t j, const Frame& f) const {
            const float x0 = f.x(static_cast<double>(i) - 0.5), x1 = f.x(static_cast<double>(i) + 0.5), y0 = f.y(static_cast<double>(j) - 0.5), y1 = f.y(static_cast<double>(j) + 0.5);
            return Rect{std::min(x0, x1), std::min(y0, y1), std::abs(x1 - x0), std::abs(y1 - y0)}.inset(1.f);
        }

        void draw(const Frame& f) const override {
            const auto colors = scale(f.theme);
            const double step = commonStep(grid_.z, style.decimals);
            const auto cols = f.axes.places(*this, true), rows = f.axes.places(*this, false);
            for (size_t j = 0; j < down.size(); ++j) {
                for (size_t i = 0; i < across.size(); ++i) {
                    const double v = cellAt(i, j);
                    if (!std::isfinite(v)) continue;
                    const Rect r = cell(cols[i], rows[j], f);
                    const Rgba color = (*colors)(v);
                    f.pen.box(r, color, {3, 3, 3, 3});
                    if (!style.numbers) continue;
                    const std::string text = formatNumber(v, step);
                    float size = f.theme.fontSize;
                    const float w = f.pen.textWidth(text, size);
                    if (w > r.w - 6.f) size *= (r.w - 6.f) / w;
                    if (size >= 6.f && size + 2.f < r.h) f.pen.text(text, r.center().x, r.center().y + size * 0.35f, size, inkOn(color), Align::Center);
                }
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto cols = f.axes.places(*this, true), rows = f.axes.places(*this, false);
            const auto nearest = [](const std::vector<size_t>& places, double at) {
                const long k = std::lround(at);
                return k < 0 ? places.size() : static_cast<size_t>(std::find(places.begin(), places.end(), static_cast<size_t>(k)) - places.begin());
            };
            const size_t i = nearest(cols, pick.x), j = nearest(rows, pick.y);
            if (i >= across.size() || j >= down.size()) return;
            r.head = down[j] + " \xC2\xB7 " + across[i];
            r.rows.push_back({(*scale(f.theme))(cellAt(i, j)), label_, formatValue(cellAt(i, j)), LegendKey::Kind::Box});
            r.box = cell(cols[i], rows[j], f);
        }
    };

    // ---- Pictures -------------------------------------------------------------------------

    class ImageMark: public Made<Picture> {

    public:
        int w{0}, h{0}, channels{4};
        std::vector<unsigned char> bytes;// the first row at the top
        Range x, y;

        ImageMark(const threepp::Image& image, std::optional<Range> over, std::optional<Range> up) {
            set(image);
            x = over.value_or(Range{0, w});
            y = up.value_or(Range{0, h});
        }

        void set(const threepp::Image& image) override {
            const auto& data = image.data<unsigned char>();
            const int wide = static_cast<int>(image.width()), high = static_cast<int>(image.height());
            need(wide > 0 && high > 0 && !data.empty(), "the picture is empty");
            const int each = static_cast<int>(data.size() / (static_cast<size_t>(wide) * high));
            need(each >= 1 && each <= 4, "a picture has one to four bytes to a pixel");
            w = wide;
            h = high;
            channels = each;
            bytes = data;
            ++version_;
        }
        [[nodiscard]] bool bends() const override { return false; }

        [[nodiscard]] int layer() const override { return 0; }
        [[nodiscard]] int colors() const override { return 0; }

        void extend(Extent& e, const AxesState&) const override {
            cover(e.x, x, w);
            cover(e.y, y, h);
            e.x.exact = e.y.exact = true;
        }

        void draw(const Frame& f) const override {
            const Vector2 a = f.at(x.first, y.first), b = f.at(x.second, y.second);
            const Rect where{std::min(a.x, b.x), std::min(a.y, b.y), std::abs(b.x - a.x), std::abs(b.y - a.y)};
            painted_.draw(f, where, version_, [&](Pixels& out, const Painted::Places& places) {
                const auto &xs = places.xs, &ys = places.ys;
                // The mean of the pixels that fall on one of the screen; or the one that
                // it falls on, so that what is magnified shows its pixels.
                const double sx = out.w > 1 ? std::abs(xs[1] - xs[0]) / std::abs(x.second - x.first) * w : 1, sy = out.h > 1 ? std::abs(ys[1] - ys[0]) / std::abs(y.second - y.first) * h : 1;
                ThreadPool::shared().parallelFor(0, out.h, [&](int j) {
                    for (int i = 0; i < out.w; ++i) {
                        const double cx = (xs[i] - x.first) / (x.second - x.first) * w, cy = (y.second - ys[j]) / (y.second - y.first) * h;
                        const int x0 = std::clamp(static_cast<int>(std::floor(sx > 1 ? cx - 0.5 * sx + 0.5 : cx)), 0, w - 1), x1 = std::clamp(static_cast<int>(std::floor(sx > 1 ? cx + 0.5 * sx - 0.5 : cx)), x0, w - 1);
                        const int y0 = std::clamp(static_cast<int>(std::floor(sy > 1 ? cy - 0.5 * sy + 0.5 : cy)), 0, h - 1), y1 = std::clamp(static_cast<int>(std::floor(sy > 1 ? cy + 0.5 * sy - 0.5 : cy)), y0, h - 1);
                        unsigned int sum[4]{}, n = 0;
                        for (int v = y0; v <= y1; ++v) {
                            for (int u = x0; u <= x1; ++u, ++n) {
                                const unsigned char* p = &bytes[(static_cast<size_t>(v) * w + u) * channels];
                                for (int c = 0; c < 3; ++c) sum[c] += p[channels < 3 ? 0 : c];
                                sum[3] += channels == 4 ? p[3] : 255;
                            }
                        }
                        unsigned char* p = &out.rgba[(static_cast<size_t>(j) * out.w + i) * 4];
                        for (int c = 0; c < 4; ++c) p[c] = static_cast<unsigned char>((sum[c] + n / 2) / n);
                    }
                });
            });
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }

        void read(const Frame&, const Pick& pick, Reading& r) const override {
            const int i = static_cast<int>(std::floor((pick.x - x.first) / (x.second - x.first) * w)), j = static_cast<int>(std::floor((y.second - pick.y) / (y.second - y.first) * h));
            if (i < 0 || j < 0 || i >= w || j >= h) return;
            const unsigned char* p = &bytes[(static_cast<size_t>(j) * w + i) * channels];
            const auto channel = [&](int c) { return p[channels < 3 ? 0 : c]; };
            r.head = std::to_string(i) + ", " + std::to_string(j);
            r.rows.push_back({Rgba(channel(0) / 255.f, channel(1) / 255.f, channel(2) / 255.f, 1.f), "rgb", std::to_string(channel(0)) + " " + std::to_string(channel(1)) + " " + std::to_string(channel(2)), LegendKey::Kind::Box});
        }

    private:
        Painted painted_;
    };

    // ---- Hexagons ------------------------------------------------------------------------------

    class HexbinMark: public Made<Drawing> {

    public:
        Values xs, ys;
        HexbinStyle style;
        Range rx, ry;

        HexbinMark(Values x, Values y, HexbinStyle s): style(std::move(s)) {
            label_ = style.label;
            set({std::move(x), std::move(y)});
        }

        void set(std::vector<Each> n) override {
            need(n.size() == 2 && n[0].size() == n[1].size() && !n[0].empty(), "hexagons count points: as many x as y");
            xs = std::move(n[0]);
            ys = std::move(n[1]);
            rx = rangeOf(xs);
            ry = rangeOf(ys);
            if (!(rx.second > rx.first)) rx = {rx.first - 0.5, rx.first + 0.5};
            if (!(ry.second > ry.first)) ry = {ry.first - 0.5, ry.first + 0.5};
            count(shape_ > 0 ? shape_ : 0.6);
            ++version_;
        }
        [[nodiscard]] bool bends() const override { return false; }

        [[nodiscard]] int layer() const override { return 0; }
        [[nodiscard]] int colors() const override { return 0; }

        void extend(Extent& e, const AxesState&) const override {
            const double cell = (rx.second - rx.first) / style.across, high = (ry.second - ry.first) / style.across / shape_ * 0.6;
            for (const double v : {rx.first - cell, rx.second + cell}) e.x.add(v);
            for (const double v : {ry.first - high, ry.second + high}) e.y.add(v);
            // A logarithm may have no place for the half cell before them.
            for (size_t i = 0; e.x.log && i < xs.size(); ++i) e.x.add(xs[i]);
            for (size_t i = 0; e.y.log && i < ys.size(); ++i) e.y.add(ys[i]);
            e.x.exact = e.y.exact = true;
        }

        // Hexagons are as wide as they are high on the screen, so they depend on the
        // shape of the plot.
        bool settle(const Frame& f) const override {
            const double shape = std::abs(f.y(ry.second) - f.y(ry.first)) / std::max(1.f, std::abs(f.x(rx.second) - f.x(rx.first)));
            if (std::abs(shape / shape_ - 1) < 0.02) return false;
            count(shape);
            return true;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            ColorScale s{style.map.on(theme), {style.log ? 1.0 : 0.0, std::max(style.log ? 2.0 : 1.0, most_)}, style.label, style.bar};
            s.log = style.log;
            return s;
        }

        void draw(const Frame& f) const override {
            const auto colors = scale(f.theme);
            const double wide = 1.0 / style.across, high = wide / std::sqrt(3.0) / shape_;// half the height, in parts of y
            for (const auto& [key, n] : cells_) {
                const auto [cx, cy] = center(key.first, key.second);
                Points p;
                for (const auto& [ox, oy] : {std::pair{0.0, 1.0}, std::pair{0.5, 0.5}, std::pair{0.5, -0.5}, std::pair{0.0, -1.0}, std::pair{-0.5, -0.5}, std::pair{-0.5, 0.5}}) {
                    p.push_back(f.at(rx.first + (cx + ox * wide) * (rx.second - rx.first), ry.first + (cy + oy * high) * (ry.second - ry.first)));
                }
                f.pen.polygon(p, (*colors)(n));
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto it = cells_.find(cellOf((pick.x - rx.first) / (rx.second - rx.first), (pick.y - ry.first) / (ry.second - ry.first)));
            if (it == cells_.end()) return;
            const auto [cx, cy] = center(it->first.first, it->first.second);
            r.rows.push_back({(*scale(f.theme))(it->second), label_, formatValue(it->second), LegendKey::Kind::Box});
            r.rows.push_back({{}, f.axes.x.label.empty() ? "x" : f.axes.x.label, readNumber(f.axes.x, rx.first + cx * (rx.second - rx.first))});
            r.rows.push_back({{}, f.axes.y.label.empty() ? "y" : f.axes.y.label, readNumber(f.axes.y, ry.first + cy * (ry.second - ry.first))});
        }

    private:
        mutable double shape_{0}, most_{1};
        mutable std::map<std::pair<int, int>, double> cells_;

        [[nodiscard]] std::pair<double, double> center(int i, int j) const {
            const double wide = 1.0 / style.across, rise = 1.5 * wide / std::sqrt(3.0) / shape_;
            return {(i + (j % 2 != 0 ? 0.5 : 0.0)) * wide, j * rise};
        }

        [[nodiscard]] std::pair<int, int> cellOf(double x, double y) const {
            const double wide = 1.0 / style.across, rise = 1.5 * wide / std::sqrt(3.0) / shape_;
            const int row = static_cast<int>(std::floor(y / rise));
            std::pair<int, int> best;
            double closest = kInf;
            for (int j = row - 1; j <= row + 2; ++j) {
                const int i = static_cast<int>(std::lround(x / wide - (j % 2 != 0 ? 0.5 : 0.0)));
                const auto [cx, cy] = center(i, j);
                const double d = (x - cx) * (x - cx) + (y - cy) * (y - cy) * shape_ * shape_;
                if (d < closest) {
                    closest = d;
                    best = {i, j};
                }
            }
            return best;
        }

        void count(double shape) const {
            shape_ = shape;
            cells_.clear();
            most_ = 1;
            for (size_t i = 0; i < xs.size(); ++i) {
                if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) continue;
                const double n = ++cells_[cellOf((xs[i] - rx.first) / (rx.second - rx.first), (ys[i] - ry.first) / (ry.second - ry.first))];
                most_ = std::max(most_, n);
            }
        }
    };

    // ---- Vector fields ------------------------------------------------------------------------------

    class ArrowsMark: public Made<Drawing> {

    public:
        Values xs, ys, us, vs;
        ArrowStyle style;
        Range lengths{0, 1};

        ArrowsMark(Values x, Values y, Values u, Values v, ArrowStyle s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
            set({std::move(x), std::move(y), std::move(u), std::move(v)});
        }

        void set(std::vector<Each> n) override {
            need(n.size() == 4 && n[0].size() == n[1].size() && n[0].size() == n[2].size() && n[0].size() == n[3].size(), "arrows are their x, y, u and v, as many of each");
            xs = std::move(n[0]);
            ys = std::move(n[1]);
            us = std::move(n[2]);
            vs = std::move(n[3]);
            ++version_;
            lengths = {kInf, -kInf};
            for (size_t i = 0; i < us.size(); ++i) {
                const double l = std::hypot(us[i], vs[i]);
                if (std::isfinite(l)) lengths = {std::min(lengths.first, l), std::max(lengths.second, l)};
            }
            if (lengths.first > lengths.second) lengths = {0, 1};
        }

        [[nodiscard]] int colors() const override { return style.map ? 0 : 1; }

        void extend(Extent& e, const AxesState&) const override {
            // Those at the border reach half an arrow beyond it.
            const double part = 0.6 / std::sqrt(static_cast<double>(std::max<size_t>(1, xs.size())));
            for (const bool ofX : {true, false}) {
                auto& axis = ofX ? e.x : e.y;
                Range r{kInf, -kInf};
                for (const double v : ofX ? xs : ys) {
                    if (std::isfinite(v)) r = {std::min(r.first, v), std::max(r.second, v)};
                    axis.add(v);
                }
                axis.add(r.first - part * (r.second - r.first));
                axis.add(r.second + part * (r.second - r.first));
            }
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (!style.map) return std::nullopt;
            return ColorScale{style.map->on(theme), style.range.value_or(lengths), style.label};
        }

        void draw(const Frame& f) const override {
            const auto colors = scale(f.theme);
            float unit;
            if (style.scale > 0) {
                unit = static_cast<float>(style.scale / f.y.perUnit());
            } else {// the longest as long as the arrows are apart, on a grid or in a row
                Range x{kInf, -kInf}, y{kInf, -kInf};
                for (const double v : xs) x = {std::min(x.first, v), std::max(x.second, v)};
                for (const double v : ys) y = {std::min(y.first, v), std::max(y.second, v)};
                const float w = std::abs(f.x(x.second) - f.x(x.first)), h = std::abs(f.y(y.second) - f.y(y.first)), n = static_cast<float>(std::max<size_t>(1, xs.size()));
                // One alone, or all from one point, have nothing to go by.
                const float apart = std::max(w, h) < 1.f ? 40.f : std::max(std::sqrt(w * h / n), std::max(w, h) / n);
                unit = 1.15f * apart / static_cast<float>(std::max(1.0e-300, lengths.second));
            }
            for (size_t i = 0; i < xs.size(); ++i) {
                const double l = std::hypot(us[i], vs[i]);
                if (!std::isfinite(l + xs[i] + ys[i]) || l <= 0) continue;
                const Vector2 p = f.at(xs[i], ys[i]), d(static_cast<float>(us[i]) * unit, -static_cast<float>(vs[i]) * unit);
                const Rgba color = colors ? (*colors)(l) : f.color;
                const float length = static_cast<float>(l) * unit, head = std::min(3.4f * style.width + 2.f, length * 0.6f);
                // Its middle is at the point.
                const Vector2 tip = p + d * 0.5f;
                if (length > head * 1.1f) f.pen.stroke({p - d * 0.5f, tip - d * (head * 0.8f / length)}, style.width, color);
                arrowHead(f.pen, tip, d, head, color);
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty() || style.map) return {};
            return {{label_, f.color}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto i = nearest(f, pick, xs.data(), ys.data(), false);
            if (!i) return;
            const Vector2 d = f.at(xs[*i], ys[*i]) - pick.at;
            if (d.x * d.x + d.y * d.y > 900.f) return;
            const auto colors = scale(f.theme);
            const double l = std::hypot(us[*i], vs[*i]);
            r.rows.push_back({colors ? (*colors)(l) : f.color, label_.empty() ? "length" : label_, formatValue(l)});
            r.rows.push_back({{}, "direction", formatValue(std::atan2(vs[*i], us[*i]) * 180 / std::numbers::pi) + "\xC2\xB0"});
        }
    };

    class StreamMark: public Made<Streamlines> {

    public:
        Grid u, v;
        ArrowStyle style;
        struct Line {
            std::vector<std::pair<double, double>> at;// in parts of the ranges
            std::vector<double> speed;
        };
        std::vector<Line> lines;
        Range speeds{kInf, -kInf};

        StreamMark(Grid gu, Grid gv, ArrowStyle s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
            set(std::move(gu), std::move(gv));
        }

        void set(Grid gu, Grid gv) override {
            need(gu.cols > 1 && gu.rows > 1 && gu.cols == gv.cols && gu.rows == gv.rows, "streamlines take two grids of one size");
            u = std::move(gu);
            v = std::move(gv);
            lines.clear();
            speeds = {kInf, -kInf};
            trace();
            ++version_;
        }

        [[nodiscard]] int colors() const override { return style.map ? 0 : 1; }

        void extend(Extent& e, const AxesState&) const override {
            cover(e.x, u.x, u.cols - 1);
            cover(e.y, u.y, u.rows - 1);
            e.x.exact = e.y.exact = true;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (!style.map) return std::nullopt;
            return ColorScale{style.map->on(theme), style.range.value_or(speeds), style.label};
        }

        void draw(const Frame& f) const override {
            const auto colors = scale(f.theme);
            double turn = 0.5;
            for (const auto& line : lines) {
                turn = std::fmod(turn + 0.6180339887, 1.0);// the heads are not all in one row
                Points p;
                std::vector<Rgba> c;
                for (size_t i = 0; i < line.at.size(); ++i) {
                    p.push_back(f.at(u.x.first + line.at[i].first * (u.x.second - u.x.first), u.y.first + line.at[i].second * (u.y.second - u.y.first)));
                    c.push_back(colors ? (*colors)(line.speed[i]) : f.color);
                }
                if (p.size() < 2) continue;
                f.pen.stroke(p, style.width, c);
                const size_t m = std::clamp<size_t>(static_cast<size_t>((0.3 + 0.4 * turn) * static_cast<double>(p.size())), 1, p.size() - 1);
                const Vector2 d = p[m] - p[m - 1];
                const float length = std::sqrt(d.x * d.x + d.y * d.y);
                if (length > 0.f) arrowHead(f.pen, p[m] + d * (style.width * 1.8f / length), d, 3.2f * style.width + 2.5f, c[m]);
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty() || style.map) return {};
            return {{label_, f.color}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const double a = u.sample(pick.x, pick.y), b = v.sample(pick.x, pick.y), l = std::hypot(a, b);
            if (!std::isfinite(l)) return;
            const auto colors = scale(f.theme);
            r.rows.push_back({colors ? (*colors)(l) : f.color, label_.empty() ? "speed" : label_, formatValue(l)});
            r.rows.push_back({{}, "direction", formatValue(std::atan2(b, a) * 180 / std::numbers::pi) + "\xC2\xB0"});
        }

    private:
        // Evenly spaced lines: each keeps out of the cells of a coarse grid that another
        // has been through, and starts where none has.
        void trace() {

            const int n = std::clamp(static_cast<int>(30 * style.density), 4, 400);
            // They start where no other is for one cell of this many, and go on until
            // one is in the same cell of three times as many.
            const int fine = 3 * n;
            std::vector<int> taken(static_cast<size_t>(fine) * fine, 0);
            const double wx = u.x.second - u.x.first, wy = u.y.second - u.y.first;
            const auto cell = [&](double x, double y) { return static_cast<size_t>(std::clamp(static_cast<int>(y * fine), 0, fine - 1)) * fine + std::clamp(static_cast<int>(x * fine), 0, fine - 1); };
            const auto free = [&](int i, int j) {
                for (int b = std::max(0, 3 * j - 1); b <= std::min(fine - 1, 3 * j + 3); ++b) {
                    for (int a = std::max(0, 3 * i - 1); a <= std::min(fine - 1, 3 * i + 3); ++a) {
                        if (taken[static_cast<size_t>(b) * fine + a] > 0) return false;
                    }
                }
                return true;
            };
            // The way there, of length 1 in parts of the ranges, and the speed.
            const auto flow = [&](double x, double y, double& dx, double& dy) {
                const double a = u.sample(u.x.first + x * wx, u.y.first + y * wy), b = v.sample(u.x.first + x * wx, u.y.first + y * wy);
                const double px = a / wx, py = b / wy, l = std::hypot(px, py);
                if (!(l > 0) || !std::isfinite(l)) return -1.0;
                dx = px / l;
                dy = py / l;
                return std::hypot(a, b);
            };
            const double step = 0.5 / fine;
            int id = 0;

            // From the border inwards, as lines that come from outside are the long ones.
            std::vector<std::pair<int, int>> seeds;
            for (int ring = 0; ring < (n + 1) / 2; ++ring) {
                for (int i = ring; i < n - ring; ++i) {
                    for (const auto& s : {std::pair{i, ring}, std::pair{n - 1 - ring, i}, std::pair{n - 1 - i, n - 1 - ring}, std::pair{ring, n - 1 - i}}) seeds.push_back(s);
                }
            }
            for (const auto& [si, sj] : seeds) {
                if (!free(si, sj)) continue;
                ++id;
                std::deque<std::pair<double, double>> at;
                std::deque<double> speed;
                std::vector<size_t> mine;
                for (const double way : {1.0, -1.0}) {
                    double x = (si + 0.5) / n, y = (sj + 0.5) / n, dx, dy;
                    for (int k = 0; k < 60 * n; ++k) {
                        const double s = flow(x, y, dx, dy);
                        if (s < 0) break;
                        const size_t c = cell(x, y);
                        if (taken[c] && taken[c] != id) break;
                        if (taken[c] == id && !mine.empty() && mine.back() != c && way > 0) break;// round and round
                        if (taken[c] != id) {
                            taken[c] = id;
                            mine.push_back(c);
                        }
                        if (way > 0) {
                            at.emplace_back(x, y);
                            speed.push_back(s);
                        } else if (k > 0) {
                            at.emplace_front(x, y);
                            speed.push_front(s);
                        }
                        double mx, my;
                        if (flow(x + 0.5 * step * way * dx, y + 0.5 * step * way * dy, mx, my) < 0) break;
                        x += step * way * mx;
                        y += step * way * my;
                        if (x < 0 || y < 0 || x > 1 || y > 1) break;
                    }
                }
                if (static_cast<double>(at.size()) * step < 0.12) {// too short to show anything
                    for (const size_t c : mine) taken[c] = 0;
                    continue;
                }
                Line line;
                line.at.assign(at.begin(), at.end());
                line.speed.assign(speed.begin(), speed.end());
                for (const double s : line.speed) speeds = {std::min(speeds.first, s), std::max(speeds.second, s)};
                lines.push_back(std::move(line));
            }
        }
    };

}// namespace

Grid threepp::plot::closed(const Grid& grid) {
    if (grid.cols < 3) return grid;
    const double step = (grid.x.second - grid.x.first) / (grid.cols - 1);
    if (std::abs(grid.x.second + step - grid.x.first - 2 * std::numbers::pi) > 0.02 * step) return grid;
    std::vector<double> z;
    z.reserve(grid.z.size() + grid.rows);
    for (int j = 0; j < grid.rows; ++j) {
        for (int i = 0; i <= grid.cols; ++i) z.push_back(grid.at(i % grid.cols, j));
    }
    return {grid.cols + 1, grid.rows, std::move(z), Range{grid.x.first, grid.x.first + 2 * std::numbers::pi}, grid.y};
}

// ---- Axes: what makes them -----------------------------------------------------------------------------

FieldPtr Axes::heatmap(Grid grid, FieldStyle style) { return put(*state_, std::make_shared<HeatMark>(std::move(grid), std::move(style))); }
FieldPtr Axes::contour(Grid grid, ContourStyle style) { return put(*state_, std::make_shared<ContourMark>(std::move(grid), std::move(style))); }

FieldPtr Axes::table(std::vector<std::string> rows, std::vector<std::string> cols, const std::vector<std::vector<double>>& cells, TableStyle style) {
    need(cells.size() == rows.size() && std::all_of(cells.begin(), cells.end(), [&](const auto& row) { return row.size() == cols.size(); }), "a table has a cell for each of its rows and columns");
    return put(*state_, std::make_shared<TableMark>(std::move(rows), std::move(cols), Grid(cells), std::move(style)));
}

PicturePtr Axes::image(const threepp::Image& image, std::optional<Range> x, std::optional<Range> y) {
    const auto mark = put(*state_, std::make_shared<ImageMark>(image, x, y));
    if (!x && !y) state_->equal = true;
    return mark;
}

DrawingPtr Axes::hexbin(Values xs, Values ys, HexbinStyle style) {
    need(style.across > 0, "hexbin takes a cell across or more");
    return put(*state_, std::make_shared<HexbinMark>(std::move(xs), std::move(ys), std::move(style)));
}

DrawingPtr Axes::arrows(Values xs, Values ys, Values us, Values vs, ArrowStyle style) {
    return put(*state_, std::make_shared<ArrowsMark>(std::move(xs), std::move(ys), std::move(us), std::move(vs), std::move(style)));
}

StreamlinesPtr Axes::streamlines(Grid u, Grid v, ArrowStyle style) {
    return put(*state_, std::make_shared<StreamMark>(std::move(u), std::move(v), std::move(style)));
}

FieldPtr Axes::spectrogram(const Values& signal, double rate, FieldStyle style) {

    need(signal.size() >= 64 && rate > 0, "a spectrogram takes 64 samples or more and a rate above zero");
    // Windows as long as makes about as many of them as there are frequencies.
    size_t n = 64;
    while (n < 4096 && n * n < signal.size()) n *= 2;
    const size_t hop = std::max<size_t>(1, std::max(n / 4, (signal.size() - n) / 1200));
    const int cols = static_cast<int>((signal.size() - n) / hop + 1), rows = static_cast<int>(n / 2 + 1);
    std::vector<double> z(static_cast<size_t>(cols) * rows);
    ThreadPool::shared().parallelFor(0, cols, [&](int c) {
        std::vector<double> re(n), im(n, 0.0);
        for (size_t i = 0; i < n; ++i) re[i] = signal[c * hop + i] * (0.5 - 0.5 * std::cos(2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n)));
        fft(re, im);
        for (int r = 0; r < rows; ++r) z[static_cast<size_t>(r) * cols + c] = 10 * std::log10(std::max(1.0e-30, (re[r] * re[r] + im[r] * im[r]) * 4 / static_cast<double>(n * n)));
    });
    if (!style.range) {// from what is heard all the time, or 80 dB down
        auto sorted = z;
        std::sort(sorted.begin(), sorted.end());
        style.range = Range{std::max(quantile(sorted, 0.35), sorted.back() - 80), sorted.back()};
    }
    if (state_->x.label.empty()) state_->x.label = "time [s]";
    if (state_->y.label.empty()) state_->y.label = "frequency [Hz]";
    const double first = 0.5 * static_cast<double>(n) / rate;
    return heatmap(Grid(cols, rows, Values(std::move(z)), Range{first, first + static_cast<double>((cols - 1) * hop) / rate}, Range{0, rate / 2}), std::move(style));
}
