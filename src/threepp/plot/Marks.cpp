// Lines, points, bars, areas, distributions and notes. Fields are in Fields.cpp,
// three dimensions in Space.cpp.

#include "Marks.hpp"

#include <map>
#include <numbers>
#include <numeric>
#include <stdexcept>

using namespace threepp;
using namespace threepp::plot;

namespace {

    constexpr float kPi = std::numbers::pi_v<float>;

    std::string countText(size_t n) { return std::to_string(n); }

    // 0, 1, 2, ...
    Values counted(size_t n) {
        std::vector<double> out(n);
        std::iota(out.begin(), out.end(), 0.0);
        return out;
    }

}// namespace

// ---- What they share ------------------------------------------------------------

const Drawn& threepp::plot::drawn(const Mark& mark) { return dynamic_cast<const Drawn&>(mark); }

std::vector<LegendKey> Drawn::keys(const Frame& frame) const {
    if (mark().label().empty()) return {};
    return {{mark().label(), frame.color}};
}

std::string threepp::plot::readNumber(const AxisState& axis, double v) {
    if (axis.format) return axis.format(v);
    if (axis.kind == ScaleKind::Time) {
        const auto day = dayText(v);
        const double within = v - std::floor(v / 86400) * 86400;
        if (within < 1) return day;
        const int s = static_cast<int>(within);
        char text[16];
        std::snprintf(text, sizeof(text), "%02d:%02d:%02d", s / 3600, s / 60 % 60, s % 60);
        return day + " " + text;
    }
    // Where four figures are coarser than a tenth of what is between two ticks, that.
    const double fine = 0.1 * axis.step, size = std::abs(v);
    if (fine > 0 && size > 0 && size < 1.0e15 && fine < std::pow(10., std::floor(std::log10(size)) - 3)) return formatNumber(v, fine);
    return formatValue(v);
}

std::vector<std::uint32_t> threepp::plot::palette(const ColorScale& scale, float opacity) {
    std::vector<std::uint32_t> out(1024);
    for (int i = 0; i < 1024; ++i) out[i] = scale.map(i / 1023.0).faded(opacity).packed();
    return out;
}

Vector2 Frame::at(double vx, double vy) const {
    if (!polar) return {x(vx), y(vy)};
    return round.center + round.out(vx) * out(vy);
}

bool Frame::shows(double vx, double vy) const {
    if (y.part(vy) > 1.0001) return false;
    const double once = 2 * std::numbers::pi / round.per;
    return whole() || vx + std::ceil((x.lo - vx) / once - 1.0e-9) * once <= x.hi + 1.0e-9;
}

void Frame::sector(double x0, double x1, double y0, double y1, const Rgba& fill) const {
    if (x0 > x1) std::swap(x0, x1);
    if (!whole()) {
        const double once = 2 * std::numbers::pi / round.per, by = std::ceil((x.lo - x1) / once) * once;
        x0 = std::max(x0 + by, x.lo);
        x1 = std::min(x1 + by, x.hi);
    }
    const float a = std::min(out(y0), round.radius), b = std::min(out(y1), round.radius);
    if (!(x1 > x0) || a == b || !std::isfinite(a + b)) return;
    const float from = round.turn(x0), to = round.turn(x1);
    pen.sector(round.center, std::min(a, b), std::max(a, b), std::min(from, to), std::max(from, to), fill);
}

Points Frame::ring(double y, double x0, double x1) const {
    const int n = std::clamp(static_cast<int>(std::abs(x1 - x0) * round.per * 90 / std::numbers::pi), 2, 360);
    Points p;
    for (int i = 0; i <= n; ++i) p.push_back(at(x0 + (x1 - x0) * i / n, y));
    return p;
}

std::string Frame::readX(double v) const {
    if (!polar || axes.x.format || axes.x.kind != ScaleKind::Linear) return readNumber(axes.x, v);
    return formatValue(std::round(v * round.per * 1800 / std::numbers::pi) / 10) + "\xC2\xB0";
}

int Frame::crowd(const Rect& place) const {
    int n = 0;
    for (const auto& m : axes.marks) {
        const auto* s = dynamic_cast<const Series*>(m.get());
        if (!s || !s->visible()) continue;
        const auto xs = s->xs(), ys = s->ys();
        const size_t step = std::max<size_t>(1, xs.size() / 3000);
        for (size_t i = 0; i < xs.size(); i += step) {
            if (!std::isfinite(xs[i] + ys[i])) continue;
            const Vector2 p = at(xs[i], ys[i]);
            n += place.contains(p);
            // What runs between samples that are far apart is in the way as well.
            if (i + step >= xs.size() || !std::isfinite(xs[i + step] + ys[i + step])) continue;
            const Vector2 q = at(xs[i + step], ys[i + step]);
            const int between = static_cast<int>(std::min(40.f, (std::abs(q.x - p.x) + std::abs(q.y - p.y)) / 6.f));
            for (int k = 1; k < between; ++k) n += place.contains(p + (q - p) * (static_cast<float>(k) / static_cast<float>(between)));
        }
    }
    return n;
}

std::vector<double> threepp::plot::cuts(std::initializer_list<Way> ways) {
    std::vector<double> out;
    for (const auto& [scale, from, to] : ways) {
        const double a = scale.part(from), b = scale.part(to);
        for (const double edge : {-Scale::kFar, Scale::kFar}) {
            if ((a < edge) == (b < edge)) continue;
            if (const double way = (edge - a) / (b - a); way > 0 && way < 1) out.push_back(way);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<Piece> threepp::plot::pieces(const Frame& f, std::span<const double> xs, std::span<const double> ys, bool ascending, Step step) {

    std::vector<Piece> out;
    const size_t n = std::min(xs.size(), ys.size());
    size_t begin = 0, end = n;
    const bool sorted = ascending && !f.polar;
    if (sorted) {
        // One more at each side, for the part of the line that comes in from there.
        const double lo = std::min(f.x.lo, f.x.hi), hi = std::max(f.x.lo, f.x.hi);
        begin = static_cast<size_t>(std::lower_bound(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(n), lo) - xs.begin());
        end = static_cast<size_t>(std::upper_bound(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(n), hi) - xs.begin());
        begin -= begin > 0;
        end += end < n;
    }

    const auto usable = [&](size_t i) { return std::isfinite(xs[i]) && std::isfinite(ys[i]) && !(f.y.log && ys[i] <= 0) && !(f.x.log && xs[i] <= 0) && !(f.polar && !f.shows(xs[i], ys[i])); };

    Piece piece;
    const auto put = [&](size_t i) {
        const Vector2 p = f.at(xs[i], ys[i]);
        if (!piece.points.empty()) {
            const auto before = static_cast<size_t>(piece.from.back());
            if (step != Step::None) {
                const Vector2 last = piece.points.back();
                const float turn = step == Step::After ? p.x : step == Step::Before ? last.x : f.polar ? 0.5f * (last.x + p.x) : f.x.between(xs[before], xs[i], 0.5);
                for (const Vector2& corner : {Vector2(turn, last.y), Vector2(turn, p.y)}) {
                    piece.points.push_back(corner);
                    piece.from.push_back(static_cast<double>(i));
                }
            } else if (!f.polar) {
                for (const double way : cuts({{f.x, xs[before], xs[i]}, {f.y, ys[before], ys[i]}})) {
                    piece.points.emplace_back(f.x.between(xs[before], xs[i], way), f.y.between(ys[before], ys[i], way));
                    piece.from.push_back(static_cast<double>(before) + static_cast<double>(i - before) * way);
                }
            }
        }
        piece.points.push_back(p);
        piece.from.push_back(static_cast<double>(i));
    };
    const auto close = [&] {
        if (!piece.points.empty()) out.push_back(std::move(piece));
        piece = {};
    };

    // Where several samples share a column of pixels, the first, the lowest, the
    // highest and the last draw the same as all of them.
    const float columns = f.area.w * f.pen.density();
    const bool thin = sorted && step == Step::None && static_cast<float>(end - begin) > 4.f * columns;
    if (!thin) {
        for (size_t i = begin; i < end; ++i) {
            if (usable(i)) put(i);
            else close();
        }
        close();
        return out;
    }

    const float d = f.pen.density();
    for (size_t i = begin; i < end;) {
        if (!usable(i)) {
            close();
            ++i;
            continue;
        }
        const float column = std::floor(f.x(xs[i]) * d);
        size_t low = i, high = i, k = i;
        while (k + 1 < end && usable(k + 1) && std::floor(f.x(xs[k + 1]) * d) == column) {
            ++k;
            if (ys[k] < ys[low]) low = k;
            if (ys[k] > ys[high]) high = k;
        }
        std::array<size_t, 4> keep{i, std::min(low, high), std::max(low, high), k};
        for (size_t j = 0; j < 4; ++j) {
            if (j == 0 || keep[j] != keep[j - 1]) put(keep[j]);
        }
        i = k + 1;
    }
    close();
    return out;
}

void threepp::plot::fillTo(const Frame& f, const Points& line, float base, const Rgba& color, float opacity) {

    if (line.size() < 2) return;
    // What is above the base and what is below it, meeting where the line crosses.
    Points above, below, at;
    float top = base, bottom = base;
    const auto put = [&](const Vector2& p) {
        above.emplace_back(p.x, std::min(p.y, base));
        below.emplace_back(p.x, std::max(p.y, base));
        at.emplace_back(p.x, base);
        top = std::min(top, p.y);
        bottom = std::max(bottom, p.y);
    };
    for (size_t i = 0; i < line.size(); ++i) {
        if (i > 0) {
            const Vector2 &a = line[i - 1], &b = line[i];
            if ((a.y - base) * (b.y - base) < 0.f) put({a.x + (b.x - a.x) * (base - a.y) / (b.y - a.y), base});
        }
        put(line[i]);
    }
    const Rgba strong = color.faded(opacity), weak = color.faded(opacity * 0.12f);
    if (top < base) f.pen.band(above, at, {top, base}, strong, weak);
    if (bottom > base) f.pen.band(at, below, {base, bottom}, weak, strong);
}

std::optional<size_t> threepp::plot::nearest(const Frame& f, const Pick& pick, std::span<const double> xs, std::span<const double> ys, bool ascending) {

    const size_t n = std::min(xs.size(), ys.size());
    if (n == 0) return std::nullopt;
    // In polar axes it is the direction that is pointed in, if there is one sample to each.
    const bool once = f.polar && (xs[n - 1] - xs[0]) * f.round.per < 2 * std::numbers::pi + 1.0e-6;
    if (ascending && (!f.polar || once)) {
        const double at = f.polar ? f.round.x(pick.at - f.round.center, xs[0]) : pick.x;
        auto i = static_cast<size_t>(std::lower_bound(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(n), at) - xs.begin());
        if (i == n || (i > 0 && at - xs[i - 1] < xs[i] - at)) --i;
        return i;
    }
    std::optional<size_t> best;
    float closest = 1.0e18f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ys[i])) continue;
        const Vector2 d = f.at(xs[i], ys[i]) - pick.at;
        if (const float at = d.x * d.x + d.y * d.y; at < closest) {
            closest = at;
            best = i;
        }
    }
    return best;
}

void threepp::plot::whisker(Pen& pen, const Vector2& from, const Vector2& to, float cap, float width, const Rgba& color) {
    pen.stroke({from, to}, width, color);
    const Vector2 d = to - from;
    const float length = std::sqrt(d.x * d.x + d.y * d.y);
    if (cap <= 0.f || length <= 0.f) return;
    const Vector2 side(-d.y / length * cap, d.x / length * cap);
    pen.stroke({to - side, to + side}, width, color);
}

void threepp::plot::arrowHead(Pen& pen, const Vector2& tip, const Vector2& direction, float size, const Rgba& color) {
    const float length = std::sqrt(direction.x * direction.x + direction.y * direction.y);
    if (length <= 0.f) return;
    const Vector2 along = direction * (size / length), side(-along.y * 0.42f, along.x * 0.42f);
    const Vector2 back = tip - along;
    pen.triangle(tip, back + side, back - side, color);
}

// ---- Mark, Series, Field ------------------------------------------------------------

Mark::~Mark() = default;

void Mark::setLabel(std::string label) {
    label_ = std::move(label);
    ++version_;
}

void Mark::setColor(const Ink& color) {
    color_ = color;
    ++version_;
}

void Mark::setVisible(bool visible) {
    if (visible_ == visible) return;
    visible_ = visible;
    ++version_;
}

namespace {

    // A column of `count` numbers that goes with samples: what it is given, what it was if
    // that still fits, or nothing.
    void replace(std::vector<double>& column, const Values& by, size_t first, size_t count, const char* what) {
        if (!by.empty()) {
            need(by.size() == count, countText(by.size()) + " " + what + " for " + countText(count) + " samples");
            column = by.data();
            return;
        }
        if (column.empty()) return;
        need(column.size() - first == count, countText(count) + " new samples, and " + countText(column.size() - first) + " " + what + " that go with them: give as many anew");
        column.erase(column.begin(), column.begin() + static_cast<std::ptrdiff_t>(first));
    }

    // Adds one to a column that has or now gets one to a sample; `before` had none.
    void extend(std::vector<double>& column, std::optional<double> by, size_t before) {
        if (by && column.empty()) column.assign(before, kNaN);
        if (by || !column.empty()) column.push_back(by.value_or(kNaN));
    }

    void dropFront(std::vector<double>& column, size_t count) {
        if (!column.empty()) column.erase(column.begin(), column.begin() + static_cast<std::ptrdiff_t>(count));
    }

}// namespace

void Series::append(double x, double y, std::optional<double> value) {

    if (xs_.size() > first_ && x < xs_.back()) {
        if (window_ > 0) clear();
        else ascending_ = false;
    }
    if (!std::isfinite(x)) ascending_ = false;
    for (size_t k = 0; k < beside_.size(); ++k) extend(beside_[k], k == 0 ? value : std::nullopt, xs_.size());
    xs_.push_back(x);
    ys_.push_back(y);
    ++version_;

    if (window_ > 0) {
        // One sample stays from before the window, for the line that comes in from it.
        while (first_ + 1 < xs_.size() && xs_[first_ + 1] < x - window_) ++first_;
        if (first_ > 4096 && first_ > xs_.size() / 2) {
            dropFront(xs_, first_);
            dropFront(ys_, first_);
            for (auto& column : beside_) dropFront(column, first_);
            first_ = 0;
        }
    }
}

void Series::add(const Values& xs, const Values& ys, const Values& values) {
    need(xs.size() == ys.size(), countText(xs.size()) + " x and " + countText(ys.size()) + " y");
    need(values.empty() || values.size() == xs.size(), countText(values.size()) + " values for " + countText(xs.size()) + " samples");
    for (size_t i = 0; i < xs.size(); ++i) append(xs[i], ys[i], values.empty() ? std::nullopt : std::optional(values[i]));
}

void Series::set(Values xs, Values ys, Beside beside) {
    need(xs.size() == ys.size(), countText(xs.size()) + " x and " + countText(ys.size()) + " y");
    const std::array<std::pair<const Values*, const char*>, 5> given{std::pair{&beside.values, "values"}, std::pair{&beside.sizes, "sizes"}, std::pair{&beside.errors, "errors"}, std::pair{&beside.low, "lows"}, std::pair{&beside.from, "starts"}};
    auto columns = beside_;// if one does not fit, nothing has changed
    for (size_t k = 0; k < columns.size(); ++k) replace(columns[k], *given[k].first, first_, xs.size(), given[k].second);
    beside_ = std::move(columns);
    xs_.assign(xs.begin(), xs.end());
    ys_.assign(ys.begin(), ys.end());
    first_ = 0;
    ascending_ = std::is_sorted(xs_.begin(), xs_.end()) && std::all_of(xs_.begin(), xs_.end(), [](double v) { return std::isfinite(v); });
    ++version_;
}

void Series::set(Values ys) {
    auto xs = counted(ys.size());
    set(std::move(xs), std::move(ys));
}

void Series::clear() {
    xs_.clear();
    ys_.clear();
    for (auto& column : beside_) column.clear();
    first_ = 0;
    ascending_ = true;
    ++version_;
}

void Series::keep(double window) { window_ = window; }

void Series3::append(double x, double y, double z, std::optional<double> value) {
    for (size_t k = 0; k < beside_.size(); ++k) extend(beside_[k], k == 0 ? value : std::nullopt, at_[0].size());
    at_[0].push_back(x);
    at_[1].push_back(y);
    at_[2].push_back(z);
    ++version_;
    drop();
}

void Series3::add(const Values& xs, const Values& ys, const Values& zs, const Values& values) {
    need(xs.size() == ys.size() && xs.size() == zs.size(), "as many x, y and z");
    need(values.empty() || values.size() == xs.size(), countText(values.size()) + " values for " + countText(xs.size()) + " samples");
    for (size_t i = 0; i < xs.size(); ++i) append(xs[i], ys[i], zs[i], values.empty() ? std::nullopt : std::optional(values[i]));
}

void Series3::set(Values xs, Values ys, Values zs, Beside beside) {
    need(xs.size() == ys.size() && xs.size() == zs.size(), "as many x, y and z");
    auto columns = beside_;
    replace(columns[0], beside.values, first_, xs.size(), "values");
    replace(columns[1], beside.sizes, first_, xs.size(), "sizes");
    beside_ = std::move(columns);
    at_ = {xs.data(), ys.data(), zs.data()};
    first_ = 0;
    ++version_;
    drop();
}

void Series3::clear() {
    for (auto& column : at_) column.clear();
    for (auto& column : beside_) column.clear();
    first_ = 0;
    ++version_;
}

void Series3::keep(size_t samples) {
    most_ = samples;
    ++version_;
    drop();
}

void Series3::drop() {
    if (most_ == 0) return;
    first_ = std::max(first_, at_[0].size() - std::min(most_, at_[0].size()));
    if (first_ > 4096 && first_ > at_[0].size() / 2) {
        for (auto& column : at_) dropFront(column, first_);
        for (auto& column : beside_) dropFront(column, first_);
        first_ = 0;
    }
}

void Field::set(Grid grid) {
    grid_ = std::move(grid);
    ++version_;
}

// ---- Lines ------------------------------------------------------------------------------

namespace {

    class LineMark: public Made<Series> {

    public:
        LineStyle style;
        bool stems;

        explicit LineMark(LineStyle s, bool stems = false): style(std::move(s)), stems(stems) {
            label_ = style.label;
            color_ = style.color;
        }
        void begin(Values xs, Values ys) { set(std::move(xs), std::move(ys), {.values = std::move(style.values)}); }

        [[nodiscard]] int layer() const override { return 3; }

        void extend(Extent& e, const AxesState&) const override {
            for (const double v : xs()) e.x.add(v);
            for (const double v : ys()) e.y.add(v);
            if (style.fill > 0.f || stems) {
                e.y.zero = true;
                e.y.add(0);
            }
            if (stems) e.x.tight = false;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (values().empty()) return std::nullopt;
            return ColorScale{style.map.on(theme), colorRange(style.range, style.map, rangeOf(values())), style.colorLabel};
        }

        void draw(const Frame& f) const override {

            const auto v = values();
            const Rgba color = f.color.faded(style.opacity);
            const float glow = style.glow.value_or(f.theme.glow);
            const auto parts = pieces(f, xs(), ys(), ascending_, style.step);
            const auto colors = scale(f.theme);
            const auto isSample = [](double from) { return from == std::floor(from); };
            const auto valueAt = [&](double from) {
                const auto k = static_cast<size_t>(from), next = isSample(from) ? k : k + 1;
                if (next >= v.size()) return kNaN;
                return v[k] + (v[next] - v[k]) * (from - static_cast<double>(k));
            };

            if (stems) {
                const float base = f.y(f.base());
                for (const auto& part : parts) {
                    for (size_t i = 0; i < part.points.size(); ++i) {
                        if (isSample(part.from[i])) f.pen.stroke({f.polar ? f.round.center : Vector2(part.points[i].x, base), part.points[i]}, style.width, color);
                    }
                }
            }
            if (glow > 0.f && !stems) {
                std::vector<Points> all;
                for (const auto& part : parts) all.push_back(part.points);
                f.pen.glow(all, style.width * 2.f + 13.f, f.color.faded(style.opacity * glow), glow_);
            }
            for (const auto& part : parts) {
                if (stems) break;
                Points line = part.points;
                if (style.fill > 0.f) {
                    if (f.polar) f.pen.polygon(line, color.faded(style.fill));
                    else fillTo(f, line, f.y(f.base()), color, style.fill);
                }
                // Once round, a line in polar axes closes.
                if (f.polar && parts.size() == 1 && line.size() > 2 && style.fill > 0.f) line.push_back(line.front());
                if (colors) {
                    // Where the line was cut the colour is that of the cut, and not of a
                    // sample that was brought back to the same place.
                    const auto isCut = [&](size_t i, size_t other) { return other < part.from.size() && isSample(part.from[i]) && !isSample(part.from[other]) && line[i] == line[other]; };
                    Points points;
                    std::vector<Rgba> each;
                    for (size_t i = 0; i < line.size(); ++i) {
                        const size_t k = std::min(i, part.from.size() - 1);
                        if (isCut(k, k - 1) || isCut(k, k + 1)) continue;
                        points.push_back(line[i]);
                        each.push_back((*colors)(valueAt(part.from[k]), f.theme.muted).faded(style.opacity));
                    }
                    f.pen.stroke(points, style.width, each);
                } else {
                    f.pen.stroke(line, style.width, color, style.dash);
                }
                // One sample between two gaps is a dot.
                if (line.size() == 1 && size() > 1 && !style.marker) f.pen.marker(Marker::Circle, line.front(), style.width * 0.5f + 1.f, colors ? (*colors)(valueAt(part.from.front()), f.theme.muted).faded(style.opacity) : color);
            }

            const bool alone = size() == 1;
            if (style.marker || alone || stems) {
                const auto shape = style.marker.value_or(Marker::Circle);
                for (const auto& part : pieces(f, xs(), ys(), ascending_)) {
                    for (size_t i = 0; i < part.points.size(); ++i) {
                        if (!isSample(part.from[i])) continue;
                        const Rgba c = colors ? (*colors)(v[static_cast<size_t>(part.from[i])], f.theme.muted) : color;
                        f.pen.marker(shape, part.points[i], style.size * 0.5f, c, 1.5f, f.theme.background);
                    }
                }
            } else if (f.axes.window > 0 && !parts.empty()) {
                f.pen.marker(Marker::Circle, parts.back().points.back(), style.width * 0.5f + 2.5f, color, 1.5f, f.theme.background);
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, values().empty() ? f.color : f.theme.muted, stems ? LegendKey::Kind::Dot : LegendKey::Kind::Line, style.dash}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto i = nearest(f, pick, xs(), ys(), ascending_);
            if (!i || !std::isfinite(ys()[*i])) return;
            const Vector2 p = f.at(xs()[*i], ys()[*i]);
            // Beyond its ends a line has no value.
            if (ascending_ && !f.polar && std::abs(p.x - pick.at.x) > std::max(12.f, f.area.w * 0.05f)) return;
            if (r.head.empty()) r.head = f.readX(xs()[*i]);
            if (!f.polar && !r.line) r.line = p.x;
            r.rows.push_back({f.color, label_, readNumber(f.axes.y, ys()[*i])});
            if (!values().empty()) r.rows.push_back({f.color, style.colorLabel.empty() ? "value" : style.colorLabel, formatValue(values()[*i])});
            r.dots.emplace_back(p, f.color);
            r.distance = std::min(r.distance, 0.f);
        }

        [[nodiscard]] std::optional<Vector2> end(const Frame& f) const override {
            const auto x = xs(), y = ys();
            for (size_t i = x.size(); i-- > 0;) {
                if (std::isfinite(y[i]) && f.x.part(x[i]) <= 1.0001) return f.at(x[i], y[i]);
            }
            return std::nullopt;
        }

    private:
        mutable Pen::Glow glow_;
    };

    // ---- Points ----------------------------------------------------------------------------

    class ScatterMark: public Made<Series> {

    public:
        ScatterStyle style;

        explicit ScatterMark(ScatterStyle s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
        }
        void begin(Values xs, Values ys) { set(std::move(xs), std::move(ys), {.values = std::move(style.values), .sizes = std::move(style.sizes)}); }
        [[nodiscard]] std::span<const double> sizes() const { return beside(1); }

        [[nodiscard]] int layer() const override { return 4; }

        void extend(Extent& e, const AxesState&) const override {
            for (const double v : xs()) e.x.add(v);
            for (const double v : ys()) e.y.add(v);
            e.x.tight = false;
        }

        [[nodiscard]] std::optional<ColorScale> scale(const Theme& theme) const override {
            if (values().empty()) return std::nullopt;
            return ColorScale{style.map.on(theme), colorRange(style.range, style.map, rangeOf(values())), style.colorLabel};
        }

        [[nodiscard]] float radius(size_t i) const {
            const auto all = sizes();
            if (all.empty() || !std::isfinite(all[i])) return style.size * 0.5f;
            if (meanOf_ != version_) {
                meanOf_ = version_;
                double sum = 0, n = 0;
                for (const double v : all) {
                    if (!std::isfinite(v)) continue;
                    sum += std::max(0.0, v);
                    n += 1;
                }
                mean_ = std::max(1.0e-300, sum / n);
            }
            return style.size * 0.5f * static_cast<float>(std::sqrt(std::max(0.0, all[i]) / mean_));
        }

        void draw(const Frame& f) const override {

            const auto x = xs(), y = ys(), v = values();
            const auto colors = scale(f.theme);
            const float ring = x.size() < 800 ? 1.f : 0.f;
            const bool glows = f.theme.glow > 0.f && x.size() < 2000;

            // The large ones first, so that the small ones are seen.
            std::vector<size_t> order(x.size());
            std::iota(order.begin(), order.end(), size_t{0});
            if (!sizes().empty()) std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return radius(a) > radius(b); });

            for (const size_t i : order) {
                if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || (f.polar && !f.shows(x[i], y[i]))) continue;
                const Vector2 p = f.at(x[i], y[i]);
                const float r = radius(i);
                if (!f.polar && (p.x < f.area.x - r || p.x > f.area.right() + r || p.y < f.area.y - r || p.y > f.area.bottom() + r)) continue;
                const Rgba c = (colors ? (*colors)(v[i], f.theme.muted) : f.color).faded(style.opacity);
                if (glows) f.pen.shadow({p.x - r, p.y - r, 2.f * r, 2.f * r}, r, 4.f * r, c.faded(0.8f * f.theme.glow));
                f.pen.marker(style.marker, p, r, c, ring, f.theme.background.faded(0.9f));
            }

            if (style.trend && x.size() > 1) {
                double mx = 0, my = 0, n = 0, sxx = 0, sxy = 0, lo = kInf, hi = -kInf;
                for (size_t i = 0; i < x.size(); ++i) {
                    if (!std::isfinite(x[i]) || !std::isfinite(y[i])) continue;
                    mx += x[i];
                    my += y[i];
                    n += 1;
                    lo = std::min(lo, x[i]);
                    hi = std::max(hi, x[i]);
                }
                mx /= n;
                my /= n;
                for (size_t i = 0; i < x.size(); ++i) {
                    if (!std::isfinite(x[i]) || !std::isfinite(y[i])) continue;
                    sxx += (x[i] - mx) * (x[i] - mx);
                    sxy += (x[i] - mx) * (y[i] - my);
                }
                if (sxx > 0) {
                    const auto height = [&](double v) { return my + (v - mx) * sxy / sxx; };
                    Points line{f.at(lo, height(lo))};
                    if (!f.polar) {
                        for (const double way : cuts({{f.x, lo, hi}, {f.y, height(lo), height(hi)}})) line.emplace_back(f.x.between(lo, hi, way), f.y.between(height(lo), height(hi), way));
                    }
                    line.push_back(f.at(hi, height(hi)));
                    f.pen.stroke(line, 4.5f, f.theme.background.faded(0.7f));
                    f.pen.stroke(line, 2.f, colors ? f.theme.text : f.color);
                }
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, values().empty() ? f.color : f.theme.muted, LegendKey::Kind::Dot, Dash::Solid, style.marker}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto i = nearest(f, pick, xs(), ys(), false);
            if (!i) return;
            const Vector2 p = f.at(xs()[*i], ys()[*i]), d = p - pick.at;
            const float away = std::max(0.f, std::sqrt(d.x * d.x + d.y * d.y) - radius(*i));
            if (away > 16.f || away >= r.distance) return;
            // Of points, only the nearest is read.
            r = {};
            r.distance = away;
            r.head = label_;
            r.rows.push_back({f.color, f.axes.x.label.empty() ? "x" : f.axes.x.label, f.readX(xs()[*i]), LegendKey::Kind::Dot});
            r.rows.push_back({f.color, f.axes.y.label.empty() ? "y" : f.axes.y.label, readNumber(f.axes.y, ys()[*i]), LegendKey::Kind::Dot});
            if (!values().empty()) r.rows.push_back({f.color, style.colorLabel.empty() ? "value" : style.colorLabel, formatValue(values()[*i]), LegendKey::Kind::Dot});
            if (!sizes().empty()) r.rows.push_back({f.color, "size", formatValue(sizes()[*i]), LegendKey::Kind::Dot});
            r.dots.emplace_back(p, f.color);
        }

    private:
        mutable double mean_{1};
        mutable size_t meanOf_{0};
    };

    // ---- Error bars ----------------------------------------------------------------------------

    class ErrorMark: public Made<Series> {

    public:
        ErrorStyle style;

        ErrorMark(Values xs, Values ys, Values errors, ErrorStyle s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
            set(std::move(xs), std::move(ys), {.errors = std::move(errors), .low = std::move(style.low)});
        }

        [[nodiscard]] int layer() const override { return 4; }
        [[nodiscard]] double up(size_t i) const {
            const auto errors = beside(2);
            return errors.empty() || !std::isfinite(errors[i]) ? 0 : errors[i];
        }
        [[nodiscard]] double down(size_t i) const {
            const auto low = beside(3);
            return low.empty() || !std::isfinite(low[i]) ? up(i) : low[i];
        }

        void extend(Extent& e, const AxesState&) const override {
            for (size_t i = 0; i < size(); ++i) {
                e.x.add(xs()[i]);
                for (const double v : {ys()[i], ys()[i] + up(i), ys()[i] - down(i)}) e.y.add(v);
            }
            e.x.tight = false;
        }

        void draw(const Frame& f) const override {
            for (size_t i = 0; i < size(); ++i) {
                const double x = xs()[i], y = ys()[i];
                if (!std::isfinite(x) || !std::isfinite(y)) continue;
                const Vector2 p = f.at(x, y);
                if (std::isfinite(up(i))) whisker(f.pen, p, f.at(x, y + up(i)), style.cap, style.width, f.color);
                if (std::isfinite(down(i))) whisker(f.pen, p, f.at(x, f.y.log ? std::max(y - down(i), f.base()) : y - down(i)), style.cap, style.width, f.color);
                if (style.marker) f.pen.marker(*style.marker, p, style.size * 0.5f, f.color, 1.5f, f.theme.background);
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, f.color, LegendKey::Kind::Dot, Dash::Solid, style.marker.value_or(Marker::Circle)}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto i = nearest(f, pick, xs(), ys(), ascending_);
            if (!i) return;
            const Vector2 p = f.at(xs()[*i], ys()[*i]);
            if (std::abs(p.x - pick.at.x) > 24.f) return;
            if (r.head.empty()) r.head = f.readX(xs()[*i]);
            r.rows.push_back({f.color, label_, readNumber(f.axes.y, ys()[*i]) + (up(*i) == down(*i) ? " \xC2\xB1 " + formatValue(up(*i)) : " +" + formatValue(up(*i)) + " \xE2\x88\x92" + formatValue(down(*i))), LegendKey::Kind::Dot});
            r.dots.emplace_back(p, f.color);
        }
    };

    // ---- Bars -------------------------------------------------------------------------------------

    class BarMark: public Made<Series> {

    public:
        BarStyle style;
        std::vector<std::string> named;

        BarMark(std::vector<std::string> names, BarStyle s): style(std::move(s)), named(std::move(names)) {
            label_ = style.label;
            color_ = style.color;
        }
        void begin(Values xs, Values ys) { set(std::move(xs), std::move(ys), {.errors = std::move(style.errors), .from = std::move(style.from)}); }
        [[nodiscard]] std::span<const double> errors() const { return beside(2); }
        [[nodiscard]] std::span<const double> from() const { return beside(4); }

        // Where the bars of this mark are among those of the others.
        struct Place {
            int slot{0}, slots{1};
            double spacing{1};
            bool last{true};// nothing is stacked on it
            std::vector<double> at;// each bar along the axis
            std::map<double, std::pair<double, double>> below;// sums of what is under it, up and down
        };

        // The x of each bar; of names, where they are among those of the axis.
        [[nodiscard]] std::vector<double> positions(const std::vector<size_t>& places) const {
            std::vector<double> out(xs().begin(), xs().end());
            for (double& x : out) {
                if (x >= 0 && x < static_cast<double>(places.size()) && x == std::floor(x)) x = static_cast<double>(places[static_cast<size_t>(x)]);
            }
            return out;
        }

        [[nodiscard]] double start(size_t i, const Place& place) const {
            if (!from().empty()) return from()[i];
            if (!style.stacked) return 0;
            const auto it = place.below.find(place.at[i]);
            return it == place.below.end() ? 0 : ys()[i] >= 0 ? it->second.first : it->second.second;
        }
        [[nodiscard]] double upTo(size_t i, const Place& place) const { return from().empty() ? start(i, place) + ys()[i] : ys()[i]; }

        [[nodiscard]] Place place(const AxesState& axes) const {
            Place p;
            int slot = -1;
            bool mine = false;
            std::map<double, std::pair<double, double>> sums;
            const Names names = axes.names(!style.horizontal);
            double spacing = names ? 1 : kInf;
            for (size_t k = 0; k < axes.marks.size(); ++k) {
                const auto* bars = dynamic_cast<const BarMark*>(axes.marks[k].get());
                if (!bars || (!bars->visible() && bars != this)) continue;
                if (!bars->style.stacked || slot < 0) {
                    ++slot;
                    sums.clear();
                    mine = false;
                } else if (mine) {
                    p.last = false;
                }
                const auto x = bars->positions(names.of[k]);
                const auto y = bars->ys();
                if (bars == this) {
                    p.slot = slot;
                    p.at = x;
                    p.below = sums;
                    mine = true;
                }
                for (size_t i = 0; i < x.size(); ++i) {
                    auto& [up, down] = sums[x[i]];
                    if (std::isfinite(y[i])) (y[i] >= 0 ? up : down) += y[i];
                    if (i > 0 && x[i] != x[i - 1]) spacing = std::min(spacing, std::abs(x[i] - x[i - 1]));
                }
            }
            p.slots = std::max(1, slot + 1);
            p.spacing = std::isfinite(spacing) ? spacing : 1;
            return p;
        }

        [[nodiscard]] int layer() const override { return 2; }
        [[nodiscard]] bool bends() const override { return !style.horizontal; }

        [[nodiscard]] const std::vector<std::string>* names(bool ofX) const override { return named.empty() || ofX == style.horizontal ? nullptr : &named; }

        void extend(Extent& e, const AxesState& axes) const override {
            auto& along = style.horizontal ? e.y : e.x;
            auto& value = style.horizontal ? e.x : e.y;
            const Place p = place(axes);
            for (size_t i = 0; i < size(); ++i) {
                for (const double half : {-0.5, 0.0, 0.5}) along.add(p.at[i] + half * p.spacing);
                const double to = upTo(i, p);
                value.add(start(i, p));
                value.add(to);
                // For a number beyond its end.
                if (style.numbers && !style.stacked && from().empty()) value.add(ys()[i] * (style.horizontal ? 1.1 : 1.04));
                if (!errors().empty()) {
                    value.add(to + errors()[i]);
                    value.add(to - errors()[i]);
                }
            }
            value.zero = value.zero || from().empty();
            if (style.horizontal) value.tight = false;
        }

        [[nodiscard]] Rgba colorOf(size_t i, const Frame& f) const { return i < style.colors.size() ? style.colors[i].valueOr(f.color) : f.color; }

        // The bar, and where its value is: its corner radii are for that end.
        struct Bar {
            Rect rect;
            Radii radii{};
            Vector2 tip;
            bool up;
        };

        [[nodiscard]] Bar bar(size_t i, const Place& p, const Frame& f) const {

            const Scale &along = style.horizontal ? f.y : f.x, &value = style.horizontal ? f.x : f.y;
            const double from = start(i, p), to = upTo(i, p);
            const auto room = static_cast<float>(p.spacing * style.width / along.perUnit());
            const float width = std::min(room / static_cast<float>(p.slots), 64.f), all = width * static_cast<float>(p.slots);
            const float gap = p.slots > 1 ? std::min(2.f, width * 0.15f) : 0.f;
            const float left = along(p.at[i]) - 0.5f * all + width * static_cast<float>(p.slot) + 0.5f * gap;
            float a = value(value.log ? std::max(from, std::min(value.lo, value.hi)) : from), b = value(to);
            const bool up = style.horizontal ? b >= a : b <= a;
            // A line of the background parts what is stacked.
            if (style.stacked && from != 0 && std::abs(b - a) > 3.f) a += b > a ? 1.5f : -1.5f;

            Bar out;
            out.up = up;
            const float thick = width - gap, r = p.last && std::abs(b - a) > 1.f ? std::min({4.f, thick * 0.3f, std::abs(b - a)}) : 0.f;
            if (style.horizontal) {
                out.rect = {std::min(a, b), left, std::abs(b - a), thick};
                out.radii = up ? Radii{0, r, r, 0} : Radii{r, 0, 0, r};
                out.tip = {b, left + 0.5f * thick};
            } else {
                out.rect = {left, std::min(a, b), thick, std::abs(b - a)};
                out.radii = up ? Radii{r, r, 0, 0} : Radii{0, 0, r, r};
                out.tip = {left + 0.5f * thick, b};
            }
            if (!this->from().empty()) out.radii = {r, r, r, r};
            return out;
        }

        [[nodiscard]] std::string written(size_t i, const Frame& f, double step) const {
            const auto& axis = style.horizontal ? f.axes.x : f.axes.y;
            if (axis.format || axis.kind == ScaleKind::Time) return readNumber(axis, ys()[i]);
            return std::abs(ys()[i]) < 0.01 && ys()[i] != 0 ? formatValue(ys()[i]) : formatNumber(ys()[i], step);
        }

        // Around the middle of polar axes: from one x to another, and one y to another.
        struct Wedge {
            double x0, x1, y0, y1;
        };
        [[nodiscard]] Wedge wedge(size_t i, const Place& p) const {
            const double all = p.spacing * style.width, one = all / p.slots, x = p.at[i] - 0.5 * all + one * p.slot;
            return {x, x + one, start(i, p), upTo(i, p)};
        }

        void drawRound(const Frame& f, const Place& p) const {
            const float size = f.theme.fontSize * 0.92f;
            const double step = style.numbers ? commonStep({ys().begin(), ys().end()}, 2) : 1;
            for (size_t i = 0; i < this->size(); ++i) {
                if (!std::isfinite(ys()[i]) || !std::isfinite(p.at[i])) continue;
                const Wedge w = wedge(i, p);
                const Rgba color = colorOf(i, f).faded(style.opacity);
                f.sector(w.x0, w.x1, w.y0, w.y1, color);
                const double middle = 0.5 * (w.x0 + w.x1);
                if (!p.last) f.pen.stroke(f.ring(w.y1, w.x0, w.x1), 1.f, f.theme.background);// parts it from what is stacked on it
                if (!errors().empty() && std::isfinite(errors()[i])) {
                    whisker(f.pen, f.at(middle, w.y1), f.at(middle, w.y1 + errors()[i]), 4.f, 1.5f, f.theme.text);
                    whisker(f.pen, f.at(middle, w.y1), f.at(middle, w.y1 - errors()[i]), 4.f, 1.5f, f.theme.text);
                }
                if (style.numbers && p.last) f.pen.text(written(i, f, step), f.at(middle, w.y1).x + f.round.out(middle).x * size, f.at(middle, w.y1).y + f.round.out(middle).y * size + size * 0.36f, size, f.theme.text, Align::Center);
            }
        }

        void draw(const Frame& f) const override {

            const Place p = place(f.axes);
            if (f.polar) {
                drawRound(f, p);
                return;
            }
            const float size = f.theme.fontSize * 0.92f;
            const double step = style.numbers ? commonStep({ys().begin(), ys().end()}, 2) : 1;
            for (size_t i = 0; i < this->size(); ++i) {
                if (!std::isfinite(ys()[i]) || !std::isfinite(p.at[i])) continue;
                // From zero down a logarithm has no place for its end.
                if ((style.horizontal ? f.x : f.y).log && upTo(i, p) <= 0) continue;
                const Bar b = bar(i, p, f);
                const Rgba color = colorOf(i, f).faded(style.opacity);
                if (f.theme.glow > 0.f && b.rect.w > 1.f && b.rect.h > 1.f) f.pen.shadow(b.rect, 4.f, 18.f, color.faded(0.55f * f.theme.glow));
                f.pen.box(b.rect, color, b.radii);

                Vector2 tip = b.tip;
                if (!errors().empty() && std::isfinite(errors()[i])) {
                    const double value = upTo(i, p), e = errors()[i];
                    const auto at = [&](double v) { return style.horizontal ? Vector2(f.x(v), tip.y) : Vector2(tip.x, f.y(v)); };
                    const float cap = std::min(5.f, 0.25f * (style.horizontal ? b.rect.h : b.rect.w));
                    whisker(f.pen, at(value), at(value + e), cap, 1.5f, f.theme.text);
                    whisker(f.pen, at(value), at(value - e), cap, 1.5f, f.theme.text);
                    tip = at(value + (b.up ? e : -e));
                }
                if (!style.numbers) continue;

                const std::string text = written(i, f, step);
                const float w = f.pen.textWidth(text, size);
                if (style.stacked || !p.last) {// in the middle, if there is room
                    if (w + 6.f < b.rect.w && size + 4.f < b.rect.h) f.pen.text(text, b.rect.center().x, b.rect.center().y + size * 0.36f, size, inkOn(color), Align::Center);
                } else if (style.horizontal) {
                    f.pen.text(text, tip.x + (b.up ? 6.f : -6.f), tip.y + size * 0.36f, size, f.theme.text, b.up ? Align::Left : Align::Right);
                } else {
                    f.pen.text(text, tip.x, b.up ? tip.y - 5.f : tip.y + size + 3.f, size, f.theme.text, Align::Center);
                }
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, f.color, LegendKey::Kind::Box}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const Place p = place(f.axes);
            const double along = style.horizontal && !f.polar ? pick.y : pick.x;
            for (size_t i = 0; i < size(); ++i) {
                double away = std::abs(along - p.at[i]);
                if (f.polar) away = std::min(std::fmod(away, 2 * std::numbers::pi / f.round.per), std::abs(2 * std::numbers::pi / f.round.per - std::fmod(away, 2 * std::numbers::pi / f.round.per)));
                if (!(away <= 0.5 * p.spacing) || !std::isfinite(ys()[i])) continue;
                if (!f.polar) {
                    const Bar b = bar(i, p, f);
                    const Rect near{b.rect.x - 3.f, b.rect.y - 3.f, b.rect.w + 6.f, b.rect.h + 6.f};
                    if (near.contains(pick.at)) r.box = b.rect;
                }
                if (r.head.empty()) {
                    const auto k = static_cast<size_t>(std::lround(xs()[i]));
                    r.head = k < named.size() && !named.empty() ? named[k] : style.horizontal ? readNumber(f.axes.y, xs()[i]) : f.readX(xs()[i]);
                }
                std::string value = readNumber(style.horizontal ? f.axes.x : f.axes.y, ys()[i]);
                if (!from().empty()) value = readNumber(style.horizontal ? f.axes.x : f.axes.y, from()[i]) + " \xE2\x80\x93 " + value;
                if (!errors().empty()) value += " \xC2\xB1 " + formatValue(errors()[i]);
                r.rows.push_back({colorOf(i, f), label_, value, LegendKey::Kind::Box});
                r.distance = 0.f;
            }
        }
    };

    // ---- Bands and stacks ------------------------------------------------------------------------------

    class BandMark: public Made<Drawing> {

    public:
        Values xs, low, high;
        BandStyle style;

        BandMark(Values x, Values l, Values h, BandStyle s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
            set({std::move(x), std::move(l), std::move(h)});
        }

        void set(std::vector<Each> n) override {
            need(n.size() == 3 && n[0].size() == n[1].size() && n[0].size() == n[2].size(), "a band is its x, its lows and its highs, as many of each");
            xs = std::move(n[0]);
            low = std::move(n[1]);
            high = std::move(n[2]);
            ++version_;
        }

        [[nodiscard]] int layer() const override { return 1; }

        void extend(Extent& e, const AxesState&) const override {
            for (const double v : xs) e.x.add(v);
            for (const auto* side : {&low, &high}) {
                for (const double v : *side) e.y.add(v);
            }
        }

        void draw(const Frame& f) const override {
            Points above, below;
            const auto close = [&] {
                const Rgba fill = f.color.faded(style.opacity);
                if (f.polar) {// out along one side and back along the other
                    Points round = above;
                    round.insert(round.end(), below.rbegin(), below.rend());
                    if (above.size() > 1) f.pen.polygon(round, fill);
                } else {
                    f.pen.band(above, below, {0.f, 1.f}, fill, fill);
                }
                if (style.edge > 0.f) {
                    f.pen.stroke(above, style.edge, f.color);
                    f.pen.stroke(below, style.edge, f.color);
                }
                above.clear();
                below.clear();
            };
            const auto put = [&](float x, float ya, float yb) {
                above.emplace_back(x, std::min(ya, yb));
                below.emplace_back(x, std::max(ya, yb));
            };
            const auto bottom = [&](size_t i) { return f.y.log ? std::max(low[i], f.base()) : low[i]; };
            for (size_t i = 0; i < xs.size(); ++i) {
                if (!std::isfinite(xs[i]) || !std::isfinite(low[i]) || !std::isfinite(high[i])) {
                    close();
                    continue;
                }
                if (f.polar) {
                    const double a = std::min(low[i], high[i]), b = std::max(low[i], high[i]);
                    if (!f.shows(xs[i], a)) {
                        close();
                        continue;
                    }
                    above.push_back(f.at(xs[i], std::min(b, std::max(f.y.lo, f.y.hi))));
                    below.push_back(f.at(xs[i], a));
                    continue;
                }
                if (!above.empty()) {
                    for (const double way : cuts({{f.x, xs[i - 1], xs[i]}, {f.y, bottom(i - 1), bottom(i)}, {f.y, high[i - 1], high[i]}})) {
                        put(f.x.between(xs[i - 1], xs[i], way), f.y.between(bottom(i - 1), bottom(i), way), f.y.between(high[i - 1], high[i], way));
                    }
                }
                put(f.x(xs[i]), f.y(bottom(i)), f.y(high[i]));
            }
            close();
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, f.color.faded(std::max(0.45f, style.opacity)), LegendKey::Kind::Box}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto i = nearest(f, pick, xs.data(), high.data(), true);
            if (!i || (!f.polar && std::abs(f.x(xs[*i]) - pick.at.x) > std::max(12.f, f.area.w * 0.05f))) return;
            if (r.head.empty()) r.head = f.readX(xs[*i]);
            if (!r.line && !f.polar) r.line = f.x(xs[*i]);
            r.rows.push_back({f.color, label_, readNumber(f.axes.y, low[*i]) + " \xE2\x80\x93 " + readNumber(f.axes.y, high[*i]), LegendKey::Kind::Box});
        }
    };

    class StackMark: public Made<Stack> {

    public:
        Values xs;
        std::vector<Values> parts;
        // What is above zero on top of each other, and what is below it downwards. [0] is
        // the ground.
        std::vector<std::vector<double>> over, under;
        StackStyle style;

        StackMark(Values x, std::vector<Values> ys, StackStyle s): style(std::move(s)) { set(std::move(x), std::move(ys)); }

        void set(Values x, std::vector<Values> ys) override {
            need(!ys.empty() && std::all_of(ys.begin(), ys.end(), [&](const Values& v) { return v.size() == x.size(); }), "each area of a stack has as many y as there are x");
            xs = std::move(x);
            parts = std::move(ys);
            ++version_;
            for (auto* sums : {&over, &under}) {
                sums->assign(1, std::vector(xs.size(), 0.0));
                for (const auto& part : parts) {
                    auto next = sums->back();
                    for (size_t i = 0; i < next.size(); ++i) next[i] += !std::isfinite(part[i]) ? 0.0 : sums == &over ? std::max(0.0, part[i]) : std::min(0.0, part[i]);
                    sums->push_back(std::move(next));
                }
            }
            if (style.share) {
                std::vector<double> total(xs.size());
                for (size_t i = 0; i < total.size(); ++i) total[i] = over.back()[i] - under.back()[i];
                for (auto* sums : {&over, &under}) {
                    for (auto& line : *sums) {
                        for (size_t i = 0; i < line.size(); ++i) line[i] = total[i] > 0 ? line[i] / total[i] : 0;
                    }
                }
            }
        }

        [[nodiscard]] int layer() const override { return 1; }
        [[nodiscard]] int colors() const override { return static_cast<int>(parts.size()); }
        [[nodiscard]] bool bends() const override { return false; }
        [[nodiscard]] Rgba colorOf(size_t i, const Frame& f) const { return i < style.colors.size() ? style.colors[i].valueOr(f.series(static_cast<int>(i))) : f.series(static_cast<int>(i)); }

        void extend(Extent& e, const AxesState&) const override {
            for (const double v : xs) e.x.add(v);
            e.y.add(0);
            for (const auto* sums : {&over, &under}) {
                for (const double v : sums->back()) e.y.add(v);
            }
            e.y.zero = true;
        }

        // One area, between its side to the ground and the other.
        void area(const Frame& f, const std::vector<double>& inner, const std::vector<double>& outer, const Rgba& color) const {
            Points above, below, edge;
            const auto put = [&](const Vector2& a, const Vector2& b) {
                const bool up = f.polar || a.y <= b.y;
                above.push_back(up ? a : b);
                below.push_back(up ? b : a);
                edge.push_back(a);
            };
            std::optional<size_t> before;
            for (size_t i = 0; i < xs.size(); ++i) {
                if (!std::isfinite(xs[i])) continue;
                if (before && !f.polar) {
                    const size_t k = *before;
                    for (const double way : cuts({{f.x, xs[k], xs[i]}, {f.y, inner[k], inner[i]}, {f.y, outer[k], outer[i]}})) {
                        const float x = f.x.between(xs[k], xs[i], way);
                        put({x, f.y.between(outer[k], outer[i], way)}, {x, f.y.between(inner[k], inner[i], way)});
                    }
                }
                put(f.at(xs[i], outer[i]), f.at(xs[i], inner[i]));
                before = i;
            }
            f.pen.band(above, below, {0.f, 1.f}, color, color);
            f.pen.stroke(edge, 1.5f, f.theme.background);
        }

        void draw(const Frame& f) const override {
            for (size_t k = 0; k < parts.size(); ++k) {
                const Rgba color = colorOf(k, f).faded(style.opacity);
                const bool falls = under[k] != under[k + 1];
                if (!falls || over[k] != over[k + 1]) area(f, over[k], over[k + 1], color);
                if (falls) area(f, under[k], under[k + 1], color);
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            std::vector<LegendKey> out;
            for (size_t i = 0; i < std::min(style.labels.size(), parts.size()); ++i) out.push_back({style.labels[i], colorOf(i, f), LegendKey::Kind::Box});
            return out;
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const auto i = nearest(f, pick, xs.data(), xs.data(), true);
            if (!i) return;
            if (r.head.empty()) r.head = readNumber(f.axes.x, xs[*i]);
            r.line = f.x(xs[*i]);
            for (size_t k = parts.size(); k-- > 0;) {
                const double v = style.share ? over[k + 1][*i] - over[k][*i] + under[k + 1][*i] - under[k][*i] : parts[k][*i];
                r.rows.push_back({colorOf(k, f), k < style.labels.size() ? style.labels[k] : "", readNumber(f.axes.y, v), LegendKey::Kind::Box});
            }
        }
    };

    // ---- Distributions -----------------------------------------------------------------------------------

    // Where a logarithm begins if what is drawn reaches down to zero: at the first of
    // the sorted samples that it has a place for.
    void addPositive(Extent::Axis& axis, const std::vector<double>& sorted) {
        if (const auto it = std::upper_bound(sorted.begin(), sorted.end(), 0.0); axis.log && it != sorted.end()) axis.add(*it);
    }

    class HistogramMark: public Made<Drawing> {

    public:
        HistogramStyle style;
        std::vector<double> samples;// sorted
        // 0.6 is the third edge of bins of 0.2, and 0.6 / 0.2 a little less than three.
        static constexpr double kEdge = 1.0e-6;
        double lo{0}, width{1};
        std::vector<double> heights;

        HistogramMark(const Values& values, HistogramStyle s): style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
            set({values});
        }

        void set(std::vector<Each> n) override {
            need(n.size() == 1, "a histogram is its samples");
            ++version_;
            samples.clear();
            heights.clear();
            for (const double v : n[0]) {
                if (std::isfinite(v) && (!style.range || (v >= style.range->first && v <= style.range->second))) samples.push_back(v);
            }
            std::sort(samples.begin(), samples.end());
            if (samples.empty()) return;
            lo = style.range ? style.range->first : samples.front();
            double hi = style.range ? style.range->second : samples.back();
            if (!(hi > lo)) {
                lo -= 0.5;
                hi += 0.5;
            }
            int bins = style.bins;
            if (bins <= 0) {
                const double n = static_cast<double>(samples.size());
                const double size = 2 * (quantile(samples, 0.75) - quantile(samples, 0.25)) / std::cbrt(n);
                bins = static_cast<int>(std::clamp(std::ceil(size > 0 ? (hi - lo) / size : std::log2(n) + 1), 1.0, 200.0));
                if (!style.range) {// on round numbers
                    const double step = niceStep(lo, hi, bins);
                    lo = std::floor(lo / step + kEdge) * step;
                    bins = std::max(1, static_cast<int>(std::ceil((hi - lo) / step - 1.0e-9)));
                    hi = lo + bins * step;
                }
            }
            width = (hi - lo) / bins;
            heights.assign(bins, 0);
            for (const double v : samples) ++heights[std::clamp(static_cast<int>((v - lo) / width + kEdge), 0, bins - 1)];
            if (style.density) {
                for (double& h : heights) h /= static_cast<double>(samples.size()) * width;
            }
        }

        [[nodiscard]] int layer() const override { return 2; }

        void extend(Extent& e, const AxesState&) const override {
            if (samples.empty()) return;
            e.x.add(lo);
            e.x.add(lo + width * static_cast<double>(heights.size()));
            addPositive(e.x, samples);
            e.y.add(0);
            for (const double h : heights) e.y.add(h);
            e.y.zero = true;
        }

        [[nodiscard]] Rect box(size_t i, const Frame& f) const {
            const float a = f.x(lo + width * static_cast<double>(i)), b = f.x(lo + width * static_cast<double>(i + 1)), top = f.y(heights[i]);
            const float gap = std::abs(b - a) > 5.f ? 0.75f : 0.f;
            return {std::min(a, b) + gap, top, std::abs(b - a) - 2.f * gap, f.y(f.base()) - top};
        }

        void draw(const Frame& f) const override {
            for (size_t i = 0; i < heights.size(); ++i) {
                if (heights[i] <= 0) continue;
                if (f.polar) {
                    const double x = lo + width * static_cast<double>(i);
                    f.sector(x + 0.04 * width, x + 0.96 * width, f.base(), heights[i], f.color.faded(style.opacity));
                    continue;
                }
                const Rect r = box(i, f);
                const float round = std::min({2.5f, r.w * 0.3f, r.h});
                f.pen.box(r, f.color.faded(style.opacity), {round, round, 0, 0});
            }
            if (style.curve && samples.size() > 1) {
                const double end = lo + width * static_cast<double>(heights.size());
                const auto at = Values::linspace(lo, end, 200);
                const auto d = density(samples, at.data());
                const double k = style.density ? 1 : static_cast<double>(samples.size()) * width;
                Points line;
                for (size_t i = 0; i < d.size(); ++i) line.push_back(f.at(at[i], d[i] * k));
                f.pen.stroke(line, 4.5f, f.theme.background.faded(0.6f));
                f.pen.stroke(line, 2.f, f.color.mix(f.theme.text, 0.25f));
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, f.color, LegendKey::Kind::Box}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            double at = (pick.x - lo) / width;
            if (f.polar && at < 0) at += 2 * std::numbers::pi / f.round.per / width;
            if (!(at >= 0) || at >= static_cast<double>(heights.size())) return;
            const auto i = static_cast<size_t>(at);
            if (r.head.empty() && f.polar) r.head = f.readX(lo + width * static_cast<double>(i)) + " \xE2\x80\x93 " + f.readX(lo + width * static_cast<double>(i + 1));
            if (r.head.empty()) r.head = formatNumber(lo + width * static_cast<double>(i), width) + " \xE2\x80\x93 " + formatNumber(lo + width * static_cast<double>(i + 1), width);
            r.rows.push_back({f.color, label_.empty() ? (style.density ? "density" : "count") : label_, formatValue(heights[i]), LegendKey::Kind::Box});
            if (!r.box && !f.polar) r.box = box(i, f);
        }
    };

    class SpreadMark: public Made<Groups> {

    public:
        SpreadStyle style;
        bool violin;
        std::vector<std::string> named;

        struct Group {
            std::vector<double> sorted;
            double q1, median, q3, low, high;// the ends of the whiskers
            std::vector<double> at, width;   // of a violin
        };
        std::vector<Group> groups;
        double widest{0};

        SpreadMark(std::vector<std::string> names, const std::vector<Values>& data, SpreadStyle s, bool violin): style(std::move(s)), violin(violin) {
            label_ = style.label;
            color_ = style.color;
            set(std::move(names), data);
        }

        void set(std::vector<std::string> names, const std::vector<Values>& data) override {
            need(names.size() == data.size(), countText(names.size()) + " names and " + countText(data.size()) + " groups");
            named = std::move(names);
            groups.clear();
            widest = 0;
            ++version_;
            for (const auto& values : data) {
                Group g;
                for (const double v : values) {
                    if (std::isfinite(v)) g.sorted.push_back(v);
                }
                std::sort(g.sorted.begin(), g.sorted.end());
                g.q1 = quantile(g.sorted, 0.25);
                g.median = quantile(g.sorted, 0.5);
                g.q3 = quantile(g.sorted, 0.75);
                // The last sample within one and a half boxes of the box.
                const double reach = 1.5 * (g.q3 - g.q1);
                g.low = g.q1;
                g.high = g.q3;
                for (const double v : g.sorted) {
                    if (v >= g.q1 - reach) g.low = std::min(g.low, v);
                    if (v <= g.q3 + reach) g.high = std::max(g.high, v);
                }
                if (violin && g.sorted.size() > 1) {
                    const double h = bandwidth(g.sorted);
                    g.at = Values::linspace(g.sorted.front() - 2 * h, g.sorted.back() + 2 * h, 160).data();
                    g.width = density(g.sorted, g.at, h);
                    for (const double w : g.width) widest = std::max(widest, w);
                }
                groups.push_back(std::move(g));
            }
        }

        [[nodiscard]] int layer() const override { return 2; }
        [[nodiscard]] const std::vector<std::string>* names(bool ofX) const override { return ofX == style.horizontal ? nullptr : &named; }
        [[nodiscard]] bool bends() const override { return false; }
        [[nodiscard]] Rgba colorOf(size_t i, const Frame& f) const { return i < style.colors.size() ? style.colors[i].valueOr(f.color) : f.color; }

        void extend(Extent& e, const AxesState&) const override {
            auto& along = style.horizontal ? e.y : e.x;
            auto& value = style.horizontal ? e.x : e.y;
            along.add(-0.5);
            along.add(static_cast<double>(groups.size()) - 0.5);
            for (const auto& g : groups) {
                if (g.sorted.empty()) continue;
                value.add(violin && !g.at.empty() ? g.at.front() : g.sorted.front());
                value.add(violin && !g.at.empty() ? g.at.back() : g.sorted.back());
                addPositive(value, g.sorted);
            }
            if (style.horizontal) value.tight = false;
        }

        void draw(const Frame& f) const override {
            const bool flat = style.horizontal;
            const Scale &along = flat ? f.y : f.x, &value = flat ? f.x : f.y;
            const float room = std::min(static_cast<float>(style.width / along.perUnit()), violin ? 140.f : 72.f);
            const auto point = [&](float side, double v) { return flat ? Vector2(value(v), side) : Vector2(side, value(v)); };
            const auto rect = [&](float a, float b, double from, double to) {
                const Vector2 p = point(a, from), q = point(b, to);
                return Rect{std::min(p.x, q.x), std::min(p.y, q.y), std::abs(p.x - q.x), std::abs(p.y - q.y)};
            };

            const auto places = f.axes.places(*this, !flat);
            for (size_t i = 0; i < groups.size(); ++i) {
                const Group& g = groups[i];
                if (g.sorted.empty()) continue;
                const float c = along(static_cast<double>(places[i]));
                const Rgba color = colorOf(i, f);

                if (violin && !g.at.empty()) {
                    Points one, other;
                    for (size_t k = 0; k < g.at.size(); ++k) {
                        const float half = 0.5f * room * static_cast<float>(g.width[k] / widest);
                        one.push_back(point(c - half, g.at[k]));
                        other.push_back(point(c + half, g.at[k]));
                    }
                    if (!flat) {// from the top down
                        std::reverse(one.begin(), one.end());
                        std::reverse(other.begin(), other.end());
                    }
                    const Rgba fill = color.faded(0.45f * style.opacity);
                    f.pen.band(one, other, {0.f, 1.f}, fill, fill, !flat);
                    f.pen.stroke(one, 1.5f, color);
                    f.pen.stroke(other, 1.5f, color);
                }

                if (style.points) {
                    // Spread sideways by a sequence that does not clump.
                    double turn = 0.5;
                    const float spread = violin ? 0.18f : 0.7f;
                    for (const double v : g.sorted) {
                        turn = std::fmod(turn + 0.6180339887, 1.0);
                        f.pen.marker(Marker::Circle, point(c + room * spread * (static_cast<float>(turn) - 0.5f), v), 2.2f, color.faded(violin ? 0.9f : 0.55f));
                    }
                }

                const float half = violin ? 3.5f : 0.5f * room;
                if (violin) {
                    f.pen.stroke({point(c, g.low), point(c, g.high)}, 1.5f, f.theme.text.faded(0.8f));
                    f.pen.box(rect(c - half, c + half, g.q1, g.q3), f.theme.text.faded(0.9f), {3, 3, 3, 3});
                    f.pen.marker(Marker::Circle, point(c, g.median), 3.f, f.theme.background);
                } else {
                    const float cap = room * 0.18f;
                    whisker(f.pen, point(c, g.q1), point(c, g.low), cap, 1.5f, color);
                    whisker(f.pen, point(c, g.q3), point(c, g.high), cap, 1.5f, color);
                    f.pen.box(rect(c - half, c + half, g.q1, g.q3), color.faded((style.points ? 0.18f : 0.3f) * style.opacity), {3, 3, 3, 3}, color, 1.5f);
                    f.pen.stroke({point(c - half + 2.f, g.median), point(c + half - 2.f, g.median)}, 3.f, color);
                    if (!style.points) {
                        for (const double v : g.sorted) {
                            if (v < g.low || v > g.high) f.pen.marker(Marker::Circle, point(c, v), 2.5f, color.faded(0.7f));
                        }
                    }
                }
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame& f) const override {
            if (label_.empty()) return {};
            return {{label_, f.color, LegendKey::Kind::Box}};
        }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const double at = style.horizontal ? pick.y : pick.x;
            const auto places = f.axes.places(*this, !style.horizontal);
            const auto i = static_cast<size_t>(std::find(places.begin(), places.end(), static_cast<size_t>(std::max(0L, std::lround(at)))) - places.begin());
            if (at < -0.5 || i >= groups.size() || groups[i].sorted.empty()) return;
            const Group& g = groups[i];
            const Rgba c = colorOf(i, f);
            r.head = i < named.size() ? named[i] : "";
            r.rows.push_back({c, "median", formatValue(g.median), LegendKey::Kind::Box});
            r.rows.push_back({c, "quartiles", formatValue(g.q1) + " \xE2\x80\x93 " + formatValue(g.q3), LegendKey::Kind::Box});
            r.rows.push_back({c, "range", formatValue(g.sorted.front()) + " \xE2\x80\x93 " + formatValue(g.sorted.back()), LegendKey::Kind::Box});
            r.rows.push_back({c, "samples", countText(g.sorted.size()), LegendKey::Kind::Box});
        }
    };

    // ---- Pies -----------------------------------------------------------------------------------------------

    class PieMark: public Made<Drawing> {

    public:
        std::vector<std::string> named;
        Values parts;
        PieStyle style;
        double total{0};

        PieMark(std::vector<std::string> names, Values values, PieStyle s): named(std::move(names)), style(std::move(s)) { set({std::move(values)}); }

        void set(std::vector<Each> n) override {
            need(n.size() == 1 && n[0].size() == named.size(), "a pie is " + countText(named.size()) + " parts, one to a name");
            parts = std::move(n[0]);
            total = 0;
            for (const double v : parts) total += std::isfinite(v) ? std::max(0.0, v) : 0.0;
            ++version_;
        }

        void extend(Extent&, const AxesState&) const override {}
        [[nodiscard]] bool bare() const override { return true; }
        [[nodiscard]] bool bends() const override { return false; }
        [[nodiscard]] int colors() const override { return static_cast<int>(parts.size()); }
        [[nodiscard]] Rgba colorOf(size_t i, const Frame& f) const { return i < style.colors.size() ? style.colors[i].valueOr(f.series(static_cast<int>(i))) : f.series(static_cast<int>(i)); }

        [[nodiscard]] float radius(const Frame& f) const {
            float widest = 0.f;
            for (const auto& name : named) widest = std::max(widest, f.pen.textWidth(name, f.theme.fontSize));
            return std::max(20.f, std::min(f.area.h * 0.5f - f.theme.fontSize * 1.4f, f.area.w * 0.5f - widest - 26.f));
        }

        void draw(const Frame& f) const override {
            if (total <= 0) return;
            const Vector2 c = f.area.center();
            const float R = radius(f), hole = R * std::clamp(style.hole, 0.f, 0.95f), size = f.theme.fontSize;
            double at = 0;
            std::vector<float> cuts;
            for (size_t i = 0; i < parts.size(); ++i) {
                const double part = std::max(0.0, parts[i]) / total;
                if (part <= 0) continue;
                const float from = static_cast<float>(at * 2 * std::numbers::pi) - kPi / 2.f, to = from + static_cast<float>(part * 2 * std::numbers::pi), mid = 0.5f * (from + to);
                at += part;
                cuts.push_back(from);
                const Rgba color = colorOf(i, f);
                f.pen.sector(c, hole, R, from, to, color);

                const Vector2 out(std::cos(mid), std::sin(mid));
                const std::string share = formatNumber(part * 100, part < 0.01 ? 0.1 : 1) + " %";
                const float ringWidth = R - hole, w = f.pen.textWidth(share, size * 0.92f, true);
                const bool inside = style.shares && ringWidth > w + 8.f && part * 2 * kPi * (hole + R) * 0.5f > size * 1.8f;
                if (inside) f.pen.text(share, c.x + out.x * (hole + R) * 0.5f, c.y + out.y * (hole + R) * 0.5f + size * 0.34f, size * 0.92f, inkOn(color), Align::Center, true);

                const Vector2 p = c + out * (R + 12.f);
                const Align align = out.x > 0.2f ? Align::Left : out.x < -0.2f ? Align::Right : Align::Center;
                const float lift = out.y > 0.7f ? size * 0.5f : out.y < -0.7f ? -size * 0.2f : 0.f;
                f.pen.text(i < named.size() ? named[i] : "", p.x, p.y + size * 0.34f + lift - (style.shares && !inside ? size * 0.35f : 0.f), size, f.theme.text, align);
                if (style.shares && !inside) f.pen.text(share, p.x, p.y + size * 1.1f + lift, size * 0.88f, f.theme.muted, align);
            }
            if (cuts.size() > 1) {
                for (const float a : cuts) f.pen.stroke({c + Vector2(std::cos(a), std::sin(a)) * std::max(0.f, hole - 1.f), c + Vector2(std::cos(a), std::sin(a)) * (R + 1.f)}, 2.f, f.theme.background);
            }
            if (!style.middle.empty()) {
                float big = std::min(size * 2.4f, hole * 0.6f);
                const float w = f.pen.textWidth(style.middle, big, true);
                if (w > hole * 1.6f) big *= hole * 1.6f / w;
                f.pen.text(style.middle, c.x, c.y + big * 0.36f, big, f.theme.text, Align::Center, true);
            }
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }

        void read(const Frame& f, const Pick& pick, Reading& r) const override {
            const Vector2 d = pick.at - f.area.center();
            const float away = std::sqrt(d.x * d.x + d.y * d.y), R = radius(f);
            if (away > R || away < R * style.hole || total <= 0) return;
            double turn = std::atan2(d.y, d.x) + std::numbers::pi / 2;
            if (turn < 0) turn += 2 * std::numbers::pi;
            double at = 0;
            for (size_t i = 0; i < parts.size(); ++i) {
                at += std::max(0.0, parts[i]) / total;
                if (turn / (2 * std::numbers::pi) > at) continue;
                r.head = i < named.size() ? named[i] : "";
                r.rows.push_back({colorOf(i, f), formatNumber(parts[i] / total * 100, 0.1) + " %", formatValue(parts[i]), LegendKey::Kind::Box});
                return;
            }
        }
    };

    // ---- Notes -------------------------------------------------------------------------------------------------

    class RuleMark: public Made<Drawing> {

    public:
        double from, to;
        bool upright, span;
        RuleStyle style;

        RuleMark(double from, double to, bool upright, bool span, RuleStyle s): from(from), to(to), upright(upright), span(span), style(std::move(s)) {
            label_ = style.label;
            color_ = style.color;
        }

        void set(std::vector<Each> n) override {
            need(n.size() == (span ? 2u : 1u) && n.front().size() == 1 && n.back().size() == 1, span ? "a span is where it begins and where it ends" : "a line across is one number");
            from = n.front()[0];
            to = n.back()[0];
            ++version_;
        }

        [[nodiscard]] int layer() const override { return span ? 0 : 5; }
        [[nodiscard]] int colors() const override { return 0; }

        void extend(Extent& e, const AxesState&) const override {
            auto& along = upright ? e.x : e.y;
            along.add(from);
            along.add(to);
        }

        // In polar axes: a ring or a bearing, or what is between two of them.
        void drawRound(const Frame& f, const Rgba& color, float size) const {
            const double middle = 0.5 * (from + to);
            if (span) {
                if (upright) f.sector(from, to, f.y.lo, f.y.hi, color.faded(0.15f * style.opacity));
                else f.sector(f.x.lo, f.x.hi, from, to, color.faded(0.15f * style.opacity));
            } else if (upright && f.shows(from, f.y.lo)) {
                f.pen.stroke({f.round.center, f.at(from, f.y.hi)}, style.width, color.faded(style.opacity), style.dash);
            } else if (!upright && from <= f.y.hi) {
                f.pen.stroke(f.ring(from, f.x.lo, f.x.hi), style.width, color.faded(style.opacity), style.dash);
            }
            if (label_.empty()) return;
            // On the inside of the ring, a little off the first spoke; or beside the bearing.
            const double x = upright ? middle : f.whole() ? f.x.lo + 0.375 * (f.x.hi - f.x.lo) : 0.5 * (f.x.lo + f.x.hi);
            if (!f.shows(x, f.y.lo)) return;
            const Vector2 p = upright ? f.at(x, f.y.hi) * 0.72f + f.round.center * 0.28f : f.round.center + f.round.out(x) * std::max(0.f, f.out(std::max(from, to)) - size * 0.9f);
            const float w = f.pen.textWidth(label_, size);
            Rgba ground = f.theme.background;
            ground.a = std::min(ground.a, 0.6f);
            f.pen.box({p.x - 0.5f * w - 3.f, p.y - size * 0.65f, w + 6.f, size * 1.3f}, ground, {3, 3, 3, 3});
            f.pen.text(label_, p.x, p.y + size * 0.35f, size, f.theme.text.mix(f.theme.muted, 0.4f), Align::Center);
        }

        void draw(const Frame& f) const override {
            const Rgba color = color_.valueOr(f.theme.muted);
            const float size = f.theme.fontSize * 0.92f;
            const Rgba ink = f.theme.muted;
            if (f.polar) {
                drawRound(f, color, size);
                return;
            }
            const Scale& along = upright ? f.x : f.y;
            const float a = along(from), b = along(to);
            if (span) {
                const float lo = std::min(a, b), length = std::abs(b - a);
                const Rect r = upright ? Rect{lo, f.area.y, length, f.area.h} : Rect{f.area.x, lo, f.area.w, length};
                const Rect shown = r.intersect(f.area);
                f.pen.box(shown, color.faded(0.15f * style.opacity));
                if (!label_.empty() && shown.w > 0.f && shown.h > 0.f) {
                    if (upright) f.pen.text(f.pen.fitted(label_, size, shown.w - 8.f), shown.center().x, shown.y + size + 4.f, size, ink, Align::Center);
                    else beside(f, shown.y, shown.bottom(), size, ink);
                }
                return;
            }
            if (along.part(from) < -1.0e-6 || along.part(from) > 1 + 1.0e-6) return;
            if (upright) f.pen.stroke({{a, f.area.bottom()}, {a, f.area.y}}, style.width, color.faded(style.opacity), style.dash);
            else f.pen.stroke({{f.area.x, a}, {f.area.right(), a}}, style.width, color.faded(style.opacity), style.dash);
            if (label_.empty()) return;
            const float w = f.pen.textWidth(label_, size);
            if (upright) {
                const bool right = a + w + 10.f < f.area.right();
                f.pen.text(label_, right ? a + 6.f : a - 6.f, f.area.y + size + 2.f, size, ink, right ? Align::Left : Align::Right);
            } else {
                beside(f, a, a, size, ink);
            }
        }

        // Over or under what lies at these heights, at the end where there is less data.
        void beside(const Frame& f, float top, float bottom, float size, const Rgba& ink) const {
            const float w = f.pen.textWidth(label_, size);
            int least = std::numeric_limits<int>::max();
            Rect best;
            for (const bool over : {true, false}) {
                for (const bool right : {true, false}) {
                    const Rect r{right ? f.area.right() - w - 6.f : f.area.x + 6.f, over ? top - size - 7.f : bottom + 3.f, w, size + 4.f};
                    if (r.y < f.area.y || r.bottom() > f.area.bottom()) continue;
                    if (const int n = f.crowd(r); n < least) {
                        least = n;
                        best = r;
                    }
                }
            }
            if (best.w > 0.f) f.pen.text(label_, best.x, best.y + size * 0.95f + 2.f, size, ink);
        }

        // It says its name itself.
        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }
    };

    class NoteMark: public Made<Drawing> {

    public:
        double x, y;
        NoteStyle style;

        NoteMark(double x, double y, std::string text, NoteStyle s): x(x), y(y), style(std::move(s)) {
            label_ = std::move(text);
            color_ = style.color;
        }

        void set(std::vector<Each> n) override {
            need(n.size() == 2 && n[0].size() == 1 && n[1].size() == 1, "a note is at one x and one y; setLabel() changes its text");
            x = n[0][0];
            y = n[1][0];
            ++version_;
        }

        [[nodiscard]] int layer() const override { return 6; }
        [[nodiscard]] int colors() const override { return 0; }
        void extend(Extent& e, const AxesState&) const override {
            e.x.add(x);
            e.y.add(y);
        }

        void draw(const Frame& f) const override {
            const Rgba color = color_.valueOr(f.theme.text);
            const float size = f.theme.fontSize, w = f.pen.textWidth(label_, size);
            const Vector2 p = f.at(x, y);
            if (!f.polar && (f.x.part(x) < -0.001 || f.x.part(x) > 1.001 || f.y.part(y) < -0.001 || f.y.part(y) > 1.001)) return;
            Vector2 t = p + Vector2(style.dx, style.dy);
            if (!style.arrow && style.dx == 0.f && style.dy == 0.f) {
                f.pen.text(label_, t.x, t.y + size * 0.35f, size, color, Align::Center);
                return;
            }
            // Where it was asked for, or at the side where it is in the plot and out of the
            // way of what is drawn there.
            int least = std::numeric_limits<int>::max();
            for (const auto& [sx, sy] : {std::pair{1.f, 1.f}, std::pair{-1.f, 1.f}, std::pair{1.f, -1.f}, std::pair{-1.f, -1.f}}) {
                const Vector2 q = p + Vector2(sx * style.dx, sy * style.dy);
                const Rect r{q.x >= p.x ? q.x : q.x - w - 4.f, q.y - size * 0.75f, w + 4.f, size * 1.5f};
                const bool outside = r.x < f.area.x || r.right() > f.area.right() || r.y < f.area.y || r.bottom() > f.area.bottom();
                if (const int n = f.crowd(r) + (outside ? 10000 : 0); n < least) {
                    least = n;
                    t = q;
                }
            }
            const bool right = t.x >= p.x;
            if (style.arrow) {
                const Vector2 foot(t.x + (right ? -3.f : 3.f), t.y);
                const Vector2 d = foot - p;
                const float length = std::sqrt(d.x * d.x + d.y * d.y);
                if (length > 8.f) f.pen.stroke({p + d * (6.f / length), foot}, 1.2f, f.theme.muted);
                f.pen.marker(Marker::Circle, p, 3.5f, f.theme.background, 1.6f, color);
            }
            f.pen.text(label_, t.x + (right ? 2.f : -2.f), t.y + size * 0.35f, size, color, right ? Align::Left : Align::Right);
        }

        [[nodiscard]] std::vector<LegendKey> keys(const Frame&) const override { return {}; }
    };

}// namespace

// ---- Axes: what makes them ------------------------------------------------------------------

SeriesPtr Axes::line(LineStyle style) {
    auto mark = std::make_shared<LineMark>(std::move(style));
    mark->keep(state_->window);
    return put(*state_, mark);
}

SeriesPtr Axes::line(Values xs, Values ys, LineStyle style) {
    auto mark = std::make_shared<LineMark>(std::move(style));
    mark->begin(std::move(xs), std::move(ys));
    mark->keep(state_->window);
    return put(*state_, mark);
}

SeriesPtr Axes::line(Values ys, LineStyle style) {
    auto xs = counted(ys.size());
    return line(std::move(xs), std::move(ys), std::move(style));
}

SeriesPtr Axes::function(const std::function<double(double)>& f, Range x, LineStyle style) {
    const auto xs = Values::linspace(x.first, x.second, 600);
    return line(xs, xs.map(f), std::move(style));
}

SeriesPtr Axes::scatter(ScatterStyle style) {
    auto mark = std::make_shared<ScatterMark>(std::move(style));
    mark->keep(state_->window);
    return put(*state_, mark);
}

SeriesPtr Axes::scatter(Values xs, Values ys, ScatterStyle style) {
    auto mark = std::make_shared<ScatterMark>(std::move(style));
    mark->begin(std::move(xs), std::move(ys));
    mark->keep(state_->window);
    return put(*state_, mark);
}

SeriesPtr Axes::stem(Values xs, Values ys, LineStyle style) {
    auto mark = std::make_shared<LineMark>(std::move(style), true);
    mark->begin(std::move(xs), std::move(ys));
    return put(*state_, mark);
}

SeriesPtr Axes::errorBars(Values xs, Values ys, Values errors, ErrorStyle style) {
    need(errors.size() == xs.size(), "as many errors as points");
    return put(*state_, std::make_shared<ErrorMark>(std::move(xs), std::move(ys), std::move(errors), std::move(style)));
}

DrawingPtr Axes::band(Values xs, Values low, Values high, BandStyle style) {
    return put(*state_, std::make_shared<BandMark>(std::move(xs), std::move(low), std::move(high), std::move(style)));
}

StackPtr Axes::stack(Values xs, std::vector<Values> ys, StackStyle style) {
    return put(*state_, std::make_shared<StackMark>(std::move(xs), std::move(ys), std::move(style)));
}

SeriesPtr Axes::bars(std::vector<std::string> names, Values heights, BarStyle style) {
    need(names.size() == heights.size(), countText(names.size()) + " names and " + countText(heights.size()) + " heights");
    auto mark = std::make_shared<BarMark>(std::move(names), std::move(style));
    auto xs = counted(heights.size());
    mark->begin(std::move(xs), std::move(heights));
    return put(*state_, mark);
}

SeriesPtr Axes::bars(Values xs, Values heights, BarStyle style) {
    auto mark = std::make_shared<BarMark>(std::vector<std::string>{}, std::move(style));
    mark->begin(std::move(xs), std::move(heights));
    return put(*state_, mark);
}

DrawingPtr Axes::pie(std::vector<std::string> names, Values parts, PieStyle style) {
    need(names.size() == parts.size(), countText(names.size()) + " names and " + countText(parts.size()) + " parts");
    need(std::none_of(parts.begin(), parts.end(), [](double v) { return v < 0; }), "a part of a whole is not below zero");
    return put(*state_, std::make_shared<PieMark>(std::move(names), std::move(parts), std::move(style)));
}

DrawingPtr Axes::histogram(Values samples, HistogramStyle style) { return put(*state_, std::make_shared<HistogramMark>(samples, std::move(style))); }

GroupsPtr Axes::box(std::vector<std::string> names, std::vector<Values> groups, SpreadStyle style) {
    return put(*state_, std::make_shared<SpreadMark>(std::move(names), groups, std::move(style), false));
}

GroupsPtr Axes::violin(std::vector<std::string> names, std::vector<Values> groups, SpreadStyle style) {
    return put(*state_, std::make_shared<SpreadMark>(std::move(names), groups, std::move(style), true));
}

SeriesPtr Axes::spectrum(const Values& signal, double rate, LineStyle style) {

    need(signal.size() >= 16 && rate > 0, "a spectrum takes 16 samples or more and a rate above zero");
    size_t n = 4096;
    while (n > signal.size() || (n > 256 && signal.size() / n < 4)) n /= 2;
    std::vector<double> power(n / 2 + 1, 0.0), re(n), im(n);
    double weight = 0;
    int parts = 0;
    for (size_t i = 0; i < n; ++i) weight += std::pow(0.5 - 0.5 * std::cos(2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n)), 2);
    for (size_t at = 0; at + n <= signal.size(); at += n / 2, ++parts) {
        double mean = 0;
        for (size_t i = 0; i < n; ++i) mean += signal[at + i] / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) {
            re[i] = (signal[at + i] - mean) * (0.5 - 0.5 * std::cos(2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n)));
            im[i] = 0;
        }
        fft(re, im);
        for (size_t i = 0; i < power.size(); ++i) power[i] += re[i] * re[i] + im[i] * im[i];
    }
    std::vector<double> xs, ys;
    for (size_t i = 1; i < power.size(); ++i) {// not the mean, which was taken away
        xs.push_back(static_cast<double>(i) * rate / static_cast<double>(n));
        ys.push_back(10 * std::log10(std::max(1.0e-30, (i + 1 < power.size() ? 2 : 1) * power[i] / (parts * weight * rate))));
    }
    if (state_->x.label.empty()) state_->x.label = "frequency [Hz]";
    if (state_->y.label.empty()) state_->y.label = "power [dB/Hz]";
    return line(std::move(xs), std::move(ys), std::move(style));
}

DrawingPtr Axes::hline(double y, RuleStyle style) { return put(*state_, std::make_shared<RuleMark>(y, y, false, false, std::move(style))); }
DrawingPtr Axes::vline(double x, RuleStyle style) { return put(*state_, std::make_shared<RuleMark>(x, x, true, false, std::move(style))); }
DrawingPtr Axes::hspan(double low, double high, RuleStyle style) { return put(*state_, std::make_shared<RuleMark>(low, high, false, true, std::move(style))); }
DrawingPtr Axes::vspan(double low, double high, RuleStyle style) { return put(*state_, std::make_shared<RuleMark>(low, high, true, true, std::move(style))); }
DrawingPtr Axes::text(double x, double y, const std::string& text, NoteStyle style) { return put(*state_, std::make_shared<NoteMark>(x, y, text, std::move(style))); }
DrawingPtr Axes::note(double x, double y, const std::string& text, NoteStyle style) { return put(*state_, std::make_shared<NoteMark>(x, y, text, std::move(style))); }
