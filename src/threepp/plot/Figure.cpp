// Figures and axes: where everything goes, and what is not data.

#include "Internal.hpp"

#include "threepp/utils/PathText.hpp"

#include <fstream>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <system_error>

using namespace threepp;
using namespace threepp::plot;

namespace {

    constexpr float kPi = std::numbers::pi_v<float>;
    constexpr float kBarWidth = 12.f;// of a colour bar

    // ---- What an axis shows --------------------------------------------------------

    Extent extentOf(const AxesState& a) {
        Extent e;
        e.x.log = a.x.kind == ScaleKind::Log;
        e.y.log = a.y.kind == ScaleKind::Log;
        for (const auto& m : a.marks) {
            if (m->visible()) drawn(*m).extend(e, a);
        }
        return e;
    }

    Range widened(Range r, bool log) {
        // What differs by no more than rounding is one value.
        if (std::abs(r.second - r.first) > 5.0e-15 * std::max(std::abs(r.first), std::abs(r.second))) return r;
        if (log) return {r.first / 2, r.first * 2};
        const double by = r.first == 0 ? 0.5 : std::abs(r.first) * 0.1;
        return {r.first - by, r.first + by};
    }

    // The limits of one axis if nobody sets them; `most` ticks fit on it.
    Range automatic(const AxesState& a, const Extent::Axis& e, bool ofX, double most) {

        if (const Names names = a.names(ofX)) {
            const double end = static_cast<double>(names.all.size()) - 0.5;
            return ofX ? Range{-0.5, end} : Range{end, -0.5};
        }
        if (e.empty()) return e.log ? Range{1, 10} : Range{0, 1};
        auto [lo, hi] = widened({e.lo, e.hi}, e.log);
        if (e.exact) return {lo, hi};
        if (e.log) {
            const double room = ofX && e.tight ? 1.0 : std::pow(hi / lo, 0.05);
            return {lo / room, hi * room};
        }
        const double span = hi - lo;
        if (ofX) {
            if (a.window > 0) return {std::max(lo, hi - a.window), hi};
            const double room = e.tight ? 0 : 0.04 * span;
            return {e.zero && lo >= 0 ? lo : lo - room, e.zero && hi <= 0 ? hi : hi + room};
        }
        // Dates have round places of their own.
        if (a.y.kind == ScaleKind::Time) return {lo - 0.04 * span, hi + 0.04 * span};
        return roomy(lo, hi, most, e.zero && lo >= 0, e.zero && hi <= 0);
    }

    // The limits that were set, or those of the data. A logarithm has nothing to show
    // from zero down, so an end there is that of the data.
    Range limitsOf(const AxesState& a, const AxisState& s, const Extent::Axis& e, bool ofX, double most) {
        const Range own = automatic(a, e, ofX, most);
        if (!s.limits) return own;
        Range r = *s.limits;
        double& low = r.first <= r.second ? r.first : r.second;
        const double high = std::max(r.first, r.second);
        if (s.kind == ScaleKind::Log && low <= 0 && high > 0) low = own.first < high ? own.first : high * 1.0e-3;
        return r;
    }

    Ticks ticksOf(const AxesState& a, const AxisState& s, bool ofX, Range r, double most) {
        const Names names = a.names(ofX);
        return ticksFor(s, names ? &names.all : nullptr, r, most);
    }

    float widest(const Pen& pen, const Ticks& ticks, float size) {
        float w = 0.f;
        for (const auto& t : ticks.ticks) w = std::max(w, pen.textWidth(t.text, size));
        return w;
    }

    // A name on two lines, parted at the space that makes them most alike.
    std::pair<std::string, std::string> parted(const Pen& pen, const std::string& text, float size) {
        std::pair<std::string, std::string> best{text, ""};
        float least = pen.textWidth(text, size);
        for (size_t at = text.find(' '); at != std::string::npos; at = text.find(' ', at + 1)) {
            std::pair<std::string, std::string> two{text.substr(0, at), text.substr(at + 1)};
            if (const float w = std::max(pen.textWidth(two.first, size), pen.textWidth(two.second, size)); w < least) {
                least = w;
                best = two;
            }
        }
        return best;
    }

    // ---- Legends and colour bars --------------------------------------------------------

    struct Entry {
        LegendKey key;
        size_t mark;
        bool visible;
    };

    std::vector<Entry> entriesOf(const AxesState& a, Pen& pen, const Theme& theme) {
        std::vector<Entry> out;
        const auto slots = a.slots();
        for (size_t i = 0; i < a.marks.size(); ++i) {
            for (auto& key : drawn(*a.marks[i]).keys(a.frame(pen, theme, i, slots[i]))) out.push_back({std::move(key), i, a.marks[i]->visible()});
        }
        return out;
    }

    void drawKey(Pen& pen, const LegendKey& key, float x, float middle) {
        switch (key.kind) {
            case LegendKey::Kind::Line: {
                // As many dashes as tell it from a line.
                std::vector<std::pair<float, float>> parts{{1.f, 17.f}};
                if (key.dash == Dash::Dashed) parts = {{1.f, 6.5f}, {11.5f, 17.f}};
                if (key.dash == Dash::Dotted) parts = {{1.f, 1.01f}, {6.33f, 6.34f}, {11.66f, 11.67f}, {17.f, 17.01f}};
                if (key.dash == Dash::DashDot) parts = {{1.f, 8.f}, {12.5f, 12.51f}, {17.f, 17.01f}};
                for (const auto& [from, to] : parts) pen.stroke({{x + from, middle}, {x + to, middle}}, 2.5f, key.color);
                break;
            }
            case LegendKey::Kind::Box: pen.box({x + 4.f, middle - 5.f, 10.f, 10.f}, key.color, {2.5f, 2.5f, 2.5f, 2.5f}); break;
            case LegendKey::Kind::Dot: pen.marker(key.marker, {x + 9.f, middle}, 4.5f, key.color); break;
        }
    }

    constexpr float kKeyWidth = 24.f, kKeyGap = 18.f;

    // Rows of names no wider than `width`.
    std::vector<std::vector<Entry>> rowsOf(const std::vector<Entry>& entries, const Pen& pen, float size, float width) {
        std::vector<std::vector<Entry>> rows;
        float x = 0.f;
        for (const auto& e : entries) {
            const float w = kKeyWidth + pen.textWidth(e.key.label, size);
            if (rows.empty() || x + w > width) {
                rows.emplace_back();
                x = 0.f;
            }
            rows.back().push_back(e);
            x += w + kKeyGap;
        }
        return rows;
    }

    std::vector<ColorScale> barsOf(const AxesState& a, const Theme& theme) {
        std::vector<ColorScale> out;
        for (const auto& m : a.marks) {
            if (!m->visible()) continue;
            if (auto s = drawn(*m).scale(theme); s && s->bar) out.push_back(std::move(*s));
        }
        return out;
    }

    Ticks barTicks(const ColorScale& s, float height, float size) {
        const double most = std::max(2.f, height / (size * 4.f));
        if (!s.steps.empty()) {
            Ticks t = linearTicks(s.steps.front(), s.steps.back(), most);
            const size_t every = std::max<size_t>(1, static_cast<size_t>(std::ceil(static_cast<double>(s.steps.size()) / std::max(1.0, most))));
            Ticks out;
            out.exponent = t.exponent;
            const auto texts = formatValues(s.steps);
            for (size_t i = 0; i < s.steps.size(); i += every) out.ticks.push_back({s.steps[i], texts[i]});
            if (out.exponent.empty()) return out;
            return t;
        }
        Ticks t;
        if (s.range.first == s.range.second) {// one value, of one colour
            t.ticks.push_back({s.range.first, formatValue(s.range.first)});
            return t;
        }
        t = s.log ? logTicks(s.range.first, s.range.second, most) : linearTicks(s.range.first, s.range.second, most);
        const double slack = 1.0e-6 * (s.range.second - s.range.first);
        std::erase_if(t.ticks, [&](const Tick& k) { return k.minor || k.at < s.range.first - slack || k.at > s.range.second + slack; });
        return t;
    }

    float barRoom(const ColorScale& s, const Pen& pen, float height, float size) {
        const Ticks ticks = barTicks(s, height, size);
        return 18.f + kBarWidth + 7.f + widest(pen, ticks, size) + (s.label.empty() && ticks.exponent.empty() ? 0.f : size * 1.7f);
    }

    void drawBar(Pen& pen, const Theme& theme, const ColorScale& s, const Rect& room) {
        const float size = theme.fontSize * 0.92f;
        const Rect bar{room.x + 18.f, room.y, kBarWidth, room.h};
        const auto at = [&](double v) { return bar.bottom() - static_cast<float>(s.part(v)) * bar.h; };
        const auto band = [&](float top, float bottom, const Rgba& a, const Rgba& b) {
            pen.band({{bar.x, top}, {bar.right(), top}}, {{bar.x, bottom}, {bar.right(), bottom}}, {top, bottom}, a, b);
        };
        // Each goes a pixel under the next, so that there are no seams.
        if (!s.steps.empty()) {
            for (size_t i = 0; i + 1 < s.steps.size(); ++i) {
                const Rgba c = s(0.5 * (s.steps[i] + s.steps[i + 1]));
                const float top = at(s.steps[i + 1]), bottom = at(s.steps[i]);
                pen.box({bar.x, top, bar.w, bottom - top + (i == 0 ? 0.f : 1.f)}, c);
            }
        } else {
            constexpr int n = 64;
            for (int i = 0; i < n; ++i) {
                const double t0 = static_cast<double>(i) / n, t1 = static_cast<double>(i + 1) / n;
                const float top = bar.bottom() - static_cast<float>(t1) * bar.h, bottom = bar.bottom() - static_cast<float>(t0) * bar.h;
                band(top, i == 0 ? bottom : bottom + 1.f, s.map(t1), s.map(t0));
            }
        }
        const Ticks ticks = barTicks(s, bar.h, size);
        for (const auto& t : ticks.ticks) pen.text(t.text, bar.right() + 7.f, at(t.at) + size * 0.35f, size, theme.muted);
        std::string label = s.label;
        if (!ticks.exponent.empty()) label += (label.empty() ? "" : "  ") + ticks.exponent;
        if (!label.empty()) pen.textUp(label, room.right() - size * 0.2f, bar.center().y, size, theme.muted, Align::Center);
    }

    // ---- One plot ------------------------------------------------------------------------------

    struct Margins {
        float l{0}, t{0}, r{0}, b{0};
    };

    // What is worked out about the axes on the way, besides what they keep.
    struct Plan {
        AxesState* a;
        Margins m;
        Range x, y;
        std::vector<std::vector<Entry>> legend;
        std::vector<Entry> entries;
        std::vector<ColorScale> bars;
        bool turned{false};// the names under it are
        bool wrapped{false};
        bool plain{false}; // nothing around it: a pie, or three dimensions
    };

    float titleSize(const Theme& theme) { return theme.fontSize * 1.1f; }

    void measure(Plan& p, const Pen& pen, const Theme& theme, const Rect& cell) {

        AxesState& a = *p.a;
        auto& l = a.layout;
        const float fs = theme.fontSize, size = fs * 0.92f;
        const Rect area = {cell.x + p.m.l, cell.y + p.m.t, std::max(20.f, cell.w - p.m.l - p.m.r), std::max(20.f, cell.h - p.m.t - p.m.b)};

        Margins m;
        m.t = a.title.empty() ? 0.f : titleSize(theme) * 1.75f;
        p.legend.clear();
        if (!p.entries.empty() && a.legend == Legend::Top) {
            p.legend = rowsOf(p.entries, pen, size, cell.w);
            m.t += fs * 1.65f * static_cast<float>(p.legend.size()) + fs * 0.25f;
        }
        for (const auto& s : p.bars) m.r += barRoom(s, pen, area.h, size);
        if (!p.entries.empty() && (a.legend == Legend::Right || a.legend == Legend::Ends)) {
            float w = 0.f;
            for (const auto& e : p.entries) w = std::max(w, pen.textWidth(e.key.label, size));
            m.r += w + (a.legend == Legend::Right ? kKeyWidth + 16.f : 12.f);
        }
        if (p.plain) {
            p.m = m;
            return;
        }
        if (m.t == 0.f && !a.bare) m.t = fs * 0.5f;

        // ---- Ticks ----
        const double mostY = std::max(2.f, area.h / (fs * (a.polar ? 5.5f : 2.9f)));
        l.yTicks = ticksOf(a, a.y, false, p.y, mostY);
        double mostX = std::max(2.f, area.w / (fs * 5.f));
        l.xTicks = ticksOf(a, a.x, true, p.x, mostX);
        p.turned = p.wrapped = false;
        const bool named = a.names(true) || a.x.fixedSet;
        const auto overlaps = [&](auto&& widthOf) {
            const Scale s{p.x.first, p.x.second, 0.f, area.w, a.x.kind == ScaleKind::Log};
            float end = -1.0e9f;
            auto sorted = l.xTicks.ticks;
            std::sort(sorted.begin(), sorted.end(), [&](const Tick& u, const Tick& v) { return s(u.at) < s(v.at); });
            for (const auto& t : sorted) {
                if (t.text.empty()) continue;
                const float w = widthOf(t.text), x = s(t.at);
                if (x - 0.5f * w < end + fs * 0.6f) return true;
                end = x + 0.5f * w;
            }
            return false;
        };
        const auto whole = [&](const std::string& t) { return pen.textWidth(t, size); };
        if (named) {
            if (overlaps(whole)) {
                p.wrapped = !overlaps([&](const std::string& t) {
                    const auto [one, two] = parted(pen, t, size);
                    return std::max(pen.textWidth(one, size), pen.textWidth(two, size));
                });
                p.turned = !p.wrapped;
            }
        } else {
            while (mostX > 1.5 && overlaps(whole)) {
                mostX *= 0.75;
                l.xTicks = ticksOf(a, a.x, true, p.x, mostX);
            }
        }

        const auto stepOf = [](const AxisState& s, const Ticks& t) { return s.kind == ScaleKind::Linear && !s.fixedSet ? t.step : 0.0; };
        a.x.step = stepOf(a.x, l.xTicks);
        a.y.step = stepOf(a.y, l.yTicks);

        if (a.polar) {
            m.l = fs * 2.f;
            m.r += fs * 2.f;
            m.t += fs * 1.3f;
            m.b = fs * 1.6f;
            if (const Names names = a.names(true)) {
                const float more = std::max(0.f, std::accumulate(names.all.begin(), names.all.end(), 0.f, [&](float w, const std::string& n) { return std::max(w, pen.textWidth(n, size)); }) - fs);
                m.l += more;
                m.r += more;
            }
            if (!a.y.label.empty() || !l.yTicks.exponent.empty()) m.b += fs * 1.45f;
            p.m = m;
            return;
        }
        if (!a.bare) {
            m.l = std::min(widest(pen, l.yTicks, size), cell.w * 0.4f) + 8.f;
            if (!a.y.label.empty() || !l.yTicks.exponent.empty() || !l.yTicks.context.empty()) m.l += size * 1.75f;
            m.b = fs * 1.6f;
            if (p.wrapped) m.b += fs * 1.2f;
            if (p.turned) m.b = std::min(widest(pen, l.xTicks, size) + 10.f, cell.h * 0.4f);
            if (!a.x.label.empty() || !l.xTicks.exponent.empty() || !l.xTicks.context.empty()) m.b += fs * 1.45f;
            // Half of the last label hangs out.
            if (!l.xTicks.ticks.empty() && !p.turned && !named) m.r = std::max(m.r, 0.5f * pen.textWidth(l.xTicks.ticks.back().text, size));
        }
        if (!a.bare) m.r = std::max(m.r, 6.f);
        p.m = m;
    }

    void drawLegendRow(AxesState& a, Pen& pen, const Theme& theme, const std::vector<Entry>& row, float x, float middle, bool column = false) {
        const float size = theme.fontSize * 0.92f;
        for (const auto& e : row) {
            const float w = pen.textWidth(e.key.label, size);
            LegendKey key = e.key;
            if (!e.visible) key.color = theme.muted.faded(0.45f);
            drawKey(pen, key, x, middle);
            pen.text(e.key.label, x + kKeyWidth, middle + size * 0.35f, size, e.visible ? theme.muted : theme.muted.faded(0.45f));
            a.layout.legend.push_back({{x, middle - size, kKeyWidth + w, size * 2.f}, e.mark});
            if (column) middle += theme.fontSize * 1.65f;
            else x += kKeyWidth + w + kKeyGap;
        }
    }

    void drawLegend(Plan& p, Pen& pen, const Theme& theme) {

        AxesState& a = *p.a;
        const auto& l = a.layout;
        const float fs = theme.fontSize, size = fs * 0.92f;
        a.layout.legend.clear();
        if (p.entries.empty()) return;

        if (a.legend == Legend::Top) {
            float middle = l.cell.y + (a.title.empty() ? 0.f : titleSize(theme) * 1.75f) + fs * 0.75f;
            // Over the plot, but not if it is then cut short.
            for (const auto& row : p.legend) {
                float w = 0.f;
                for (const auto& e : row) w += kKeyWidth + pen.textWidth(e.key.label, size) + kKeyGap;
                const float x = p.plain ? l.cell.x : std::max(l.cell.x, std::min(l.area.x - 1.f, l.cell.right() - w + kKeyGap));
                drawLegendRow(a, pen, theme, row, x, middle);
                middle += fs * 1.65f;
            }
        } else if (a.legend == Legend::Right) {
            float w = 0.f;
            for (const auto& e : p.entries) w = std::max(w, pen.textWidth(e.key.label, size));
            drawLegendRow(a, pen, theme, p.entries, l.cell.right() - w - kKeyWidth, l.area.y + fs, true);
        } else if (a.legend == Legend::Inside) {
            float w = 0.f;
            for (const auto& e : p.entries) w = std::max(w, pen.textWidth(e.key.label, size));
            const float bw = w + kKeyWidth + 16.f, bh = fs * 1.65f * static_cast<float>(p.entries.size()) + 8.f;
            const std::array<Rect, 4> corners{Rect{l.area.right() - bw - 8.f, l.area.y + 8.f, bw, bh}, Rect{l.area.x + 8.f, l.area.y + 8.f, bw, bh},
                                              Rect{l.area.right() - bw - 8.f, l.area.bottom() - bh - 8.f, bw, bh}, Rect{l.area.x + 8.f, l.area.bottom() - bh - 8.f, bw, bh}};
            size_t best = 0, least = ~size_t{0};
            for (size_t c = 0; c < corners.size(); ++c) {
                size_t n = 0;
                for (const auto& m : a.marks) {
                    const auto* s = dynamic_cast<const Series*>(m.get());
                    if (!s || !s->visible()) continue;
                    const size_t step = std::max<size_t>(1, s->size() / 2000);
                    for (size_t i = 0; i < s->size(); i += step) n += corners[c].contains({l.x(s->xs()[i]), l.y(s->ys()[i])});
                }
                if (n < least) {
                    least = n;
                    best = c;
                }
            }
            const Rect r = corners[best];
            Rgba ground = theme.background;
            ground.a = 0.88f;
            pen.box(r, ground, {5, 5, 5, 5}, theme.grid, 1.f);
            drawLegendRow(a, pen, theme, p.entries, r.x + 8.f, r.y + 4.f + fs * 0.82f, true);
        } else if (a.legend == Legend::Ends) {
            struct End {
                const Entry* entry;
                Vector2 at;
                float y;
            };
            std::vector<End> ends;
            const auto slots = a.slots();
            for (const auto& e : p.entries) {
                if (!e.visible) continue;
                if (const auto at = drawn(*a.marks[e.mark]).end(a.frame(pen, theme, e.mark, slots[e.mark]))) ends.push_back({&e, *at, std::clamp(at->y, l.area.y, l.area.bottom())});
            }
            std::sort(ends.begin(), ends.end(), [](const End& u, const End& v) { return u.y < v.y; });
            // Names that would overlap move apart, as little as they can.
            const float apart = fs * 1.25f;
            for (int k = 0; k < 60; ++k) {
                for (size_t i = 0; i + 1 < ends.size(); ++i) {
                    const float missing = apart - (ends[i + 1].y - ends[i].y);
                    if (missing <= 0.01f) continue;
                    ends[i].y -= 0.5f * missing;
                    ends[i + 1].y += 0.5f * missing;
                }
            }
            for (const auto& e : ends) {
                const float x = l.area.right() + 12.f;
                if (std::abs(e.y - e.at.y) > 3.f || e.at.x < l.area.right() - 4.f) pen.stroke({{e.at.x + 4.f, e.at.y}, {x - 3.f, e.y}}, 1.f, e.entry->key.color.faded(0.6f));
                pen.text(e.entry->key.label, x, e.y + size * 0.35f, size, theme.text);
                a.layout.legend.push_back({{x, e.y - size * 0.7f, pen.textWidth(e.entry->key.label, size), size * 1.4f}, e.entry->mark});
            }
        }
    }

    // Degrees between the spokes of polar axes, of which there are to be at most a dozen.
    double spokeStep(const Scale& x) {
        for (const double step : {5., 10., 15.}) {
            if ((x.hi - x.lo) * 180 / std::numbers::pi / step <= 10) return step;
        }
        return 30;
    }

    bool whole(const AxesState::Layout& l) { return (l.x.hi - l.x.lo) * l.round.per > 2 * std::numbers::pi - 1.0e-6; }

    // `over` a picture that covers it: only the lines, as faint as they can be seen.
    void drawPolarGrid(AxesState& a, Pen& pen, const Theme& theme, bool over = false) {
        const auto& l = a.layout;
        const Rgba line = over ? theme.text.faded(0.2f) : theme.grid;
        const float R = l.round.radius, size = theme.fontSize * 0.92f;
        const bool all = whole(l);
        if (a.grid) {
            const auto ring = [&](float r, const Rgba& c) {
                const int n = std::max(8, static_cast<int>(std::lround((l.x.hi - l.x.lo) * l.round.per * 90 / std::numbers::pi)));
                Points p;
                for (int i = 0; i <= n; ++i) p.push_back(l.center() + l.round.out(l.x.lo + (l.x.hi - l.x.lo) * i / n) * r);
                pen.stroke(p, 1.f, c);
            };
            for (const auto& t : l.yTicks.ticks) {
                const float r = static_cast<float>(l.y.part(t.at)) * R;
                if (r > 1.f && r < R - 1.f) ring(r, line);
            }
            ring(R, theme.axis);
        }
        const auto spoke = [&](double x, const std::string& text) {
            const Vector2 d = l.round.out(x);
            if (a.grid) pen.stroke({l.center(), l.center() + d * R}, 1.f, line);
            if (over) return;
            const Vector2 p = l.center() + d * (R + 7.f);
            const float w = pen.textWidth(text, size);
            pen.text(text, p.x + (d.x - 1.f) * 0.5f * w, p.y + size * 0.35f + d.y * size * 0.45f, size, theme.muted);
        };
        if (const Names names = a.names(true)) {
            for (size_t i = 0; i < names.all.size(); ++i) spoke(static_cast<double>(i), names.all[i]);
        } else if (a.x.fixedSet) {
            for (const auto& [at, text] : a.x.fixed) spoke(at, text);
        } else {
            const double unit = std::numbers::pi / 180, step = all ? 30 : spokeStep(l.x);
            for (double i = std::ceil(l.x.lo / unit / step - 1.0e-6); i * step * unit <= l.x.hi + 1.0e-6 && !(all && i * step * unit > l.x.hi - 1.0e-6); ++i) {
                // As it would be read: from nought to 360, or from a sector's own limits.
                spoke(i * step * unit, formatNumber(i * step, 1) + "\xC2\xB0");
            }
        }
        if (!all && a.grid) {
            for (const double x : {l.x.lo, l.x.hi}) pen.stroke({l.center(), l.center() + l.round.out(x) * R}, 1.f, theme.axis);
        }
    }

    void drawPolarLabels(const AxesState& a, Pen& pen, const Theme& theme) {
        const auto& l = a.layout;
        const float R = l.round.radius, size = theme.fontSize * 0.85f;
        // Between two of the spokes.
        const double unit = std::numbers::pi / 180;
        const double x = a.names(true) ? 0.5 : whole(l) ? (a.compass ? 15 : 75) * unit : (std::ceil(l.x.lo / unit / spokeStep(l.x) - 1.0e-6) + 0.5) * spokeStep(l.x) * unit;
        const Vector2 way = l.round.out(std::min(x, l.x.hi));
        std::string label = a.y.label;
        if (!l.yTicks.exponent.empty()) label += (label.empty() ? "" : "  ") + l.yTicks.exponent;
        if (!label.empty()) {
            // Under the circle, or right under what there is of it.
            float x = l.center().x, under = l.cell.bottom() - theme.fontSize * 0.25f;
            if (!whole(l)) {
                const Vector2 one = l.center() + l.round.out(l.x.lo) * R, other = l.center() + l.round.out(l.x.hi) * R;
                x = l.area.center().x;
                under = std::min(under, std::max({l.center().y, one.y, other.y}) + theme.fontSize * 2.1f);
            }
            pen.text(label, x, under, theme.fontSize * 0.92f, theme.muted, Align::Center);
        }
        for (const auto& t : l.yTicks.ticks) {
            const float r = static_cast<float>(l.y.part(t.at)) * R;
            if (r < 6.f || t.text.empty()) continue;
            const Vector2 p = l.center() + way * r;
            const float w = pen.textWidth(t.text, size);
            Rgba ground = theme.background;
            ground.a = std::min(ground.a, 0.7f);
            pen.box({p.x - 0.5f * w - 2.f, p.y - size * 0.55f, w + 4.f, size * 1.15f}, ground, {2, 2, 2, 2});
            pen.text(t.text, p.x, p.y + size * 0.36f, size, theme.muted, Align::Center);
        }
    }

    void drawAxes(Plan& p, Pen& pen, const Theme& theme, const FigureState::Highlight* highlight) {

        AxesState& a = *p.a;
        auto& l = a.layout;
        const float fs = theme.fontSize, size = fs * 0.92f;

        if (!a.title.empty()) pen.text(pen.fitted(a.title, titleSize(theme), l.cell.w, true), l.titleAt, l.cell.y + titleSize(theme), titleSize(theme), theme.text, Align::Left, true);
        drawLegend(p, pen, theme);

        float x = l.area.right();
        for (const auto& s : p.bars) {
            const float w = barRoom(s, pen, l.area.h, size);
            drawBar(pen, theme, s, {x, l.area.y, w, l.area.h});
            x += w;
        }

        if (a.is3d()) {
            drawSpace(a, pen, theme, l.area, highlight);
            return;
        }

        const bool framed = !a.bare && !p.plain, namesX = static_cast<bool>(a.names(true)), namesY = static_cast<bool>(a.names(false));
        if (framed && a.polar) {
            drawPolarGrid(a, pen, theme);
        } else if (framed) {
            if (a.grid) {
                for (const auto& t : l.yTicks.ticks) {
                    if (namesY) break;
                    const float y = l.y(t.at);
                    pen.box({l.area.x, std::round(y) - 0.5f, l.area.w, 1.f}, t.minor ? theme.grid.faded(0.35f) : theme.grid);
                }
                for (const auto& t : l.xTicks.ticks) {
                    if (namesX) break;
                    const float at = l.x(t.at);
                    pen.box({std::round(at) - 0.5f, l.area.y, 1.f, l.area.h}, theme.grid.faded(t.minor ? 0.22f : 0.65f));
                }
            }
        }

        // Points on the edge of the plot are whole; what goes on beyond it is cut.
        const auto loose = [](const AxisState& s) { return !s.zoomed && !s.limits; };
        const float over = loose(a.x) && loose(a.y) && a.window <= 0 ? 8.f : 0.f;
        Rect room = l.area;
        if (over > 0.f) room = {room.x - over, room.y - over, room.w + 2.f * over, room.h + 2.f * over};
        else if (a.window > 0) room.w += 8.f;
        if (p.plain || a.polar) room = {l.cell.x - 8.f, l.cell.y - 8.f, l.cell.w + 16.f, l.cell.h + 16.f};

        const auto slots = a.slots();
        const auto draw = [&](int from, int to) {
            pen.clip(room);
            for (int layer = from; layer <= to; ++layer) {
                for (size_t i = 0; i < a.marks.size(); ++i) {
                    const auto& m = drawn(*a.marks[i]);
                    if (!a.marks[i]->visible() || m.layer() != layer) continue;
                    const bool faded = highlight && highlight->axes == &a && highlight->mark != i && m.colors() > 0;
                    if (faded) pen.fade(0.22f);
                    m.draw(a.frame(pen, theme, i, slots[i]));
                    if (faded) pen.unfade();
                }
            }
            pen.unclip();
        };
        draw(0, 0);
        // What a sonar or a radar sees is read by its rings.
        if (framed && a.polar && a.grid && extentOf(a).x.exact) drawPolarGrid(a, pen, theme, true);
        draw(1, 2);

        if (framed && !a.polar) {// the line the data stands on
            // A picture or a map is its own ground.
            const Extent e = extentOf(a);
            const bool covered = e.x.exact && e.y.exact;
            const bool zeroY = !covered && !l.y.log && !namesY && a.y.kind != ScaleKind::Time && l.y.part(0) >= -1.0e-6 && l.y.part(0) <= 1 + 1.0e-6;
            const bool zeroX = !covered && !l.x.log && !namesX && a.x.kind != ScaleKind::Time && l.x.part(0) > 1.0e-6 && l.x.part(0) < 1 - 1.0e-6;
            const float y = zeroY ? l.y(0) : l.area.bottom();
            if (!covered) pen.box({l.area.x, std::round(y) - 0.5f, l.area.w, 1.f}, theme.axis);
            if (zeroX) pen.box({std::round(l.x(0)) - 0.5f, l.area.y, 1.f, l.area.h}, theme.axis);
            if (namesY && !covered) pen.box({std::round(zeroX || l.x.log ? l.area.x : l.x(0)) - 0.5f, l.area.y, 1.f, l.area.h}, theme.axis);
        }
        draw(3, 9);

        if (!framed) return;
        if (a.polar) {
            drawPolarLabels(a, pen, theme);
            return;
        }

        // ---- What is written around it ----
        const float left = l.cell.w * 0.4f;
        for (const auto& t : l.yTicks.ticks) {
            if (!t.text.empty()) pen.text(pen.fitted(t.text, size, left), l.area.x - 8.f, l.y(t.at) + size * 0.35f, size, theme.muted, Align::Right);
        }
        float under = l.area.bottom() + fs * 1.4f;
        for (const auto& t : l.xTicks.ticks) {
            const float at = l.x(t.at);
            if (p.turned) {
                pen.textUp(pen.fitted(t.text, size, l.cell.h * 0.4f - 10.f), at + size * 0.35f, l.area.bottom() + 7.f, size, theme.muted, Align::Right);
            } else if (p.wrapped) {
                const auto [one, two] = parted(pen, t.text, size);
                pen.text(one, at, under, size, theme.muted, Align::Center);
                pen.text(two, at, under + fs * 1.15f, size, theme.muted, Align::Center);
            } else {
                pen.text(t.text, at, under, size, theme.muted, Align::Center);
            }
        }
        const float bottom = p.turned ? l.cell.bottom() - size * 0.25f : under + (p.wrapped ? fs * 1.15f : 0.f) + fs * 1.45f;
        if (!a.x.label.empty()) pen.text(a.x.label, l.area.center().x, bottom, size, theme.muted, Align::Center);
        if (!l.xTicks.exponent.empty()) pen.text(l.xTicks.exponent, l.area.right(), bottom, size, theme.muted, Align::Right);
        else if (!l.xTicks.context.empty()) pen.text(l.xTicks.context, l.area.x, bottom, size, theme.muted);
        std::string label = a.y.label;
        for (const auto& more : {l.yTicks.exponent, l.yTicks.context}) {
            if (!more.empty()) label += (label.empty() ? "" : "  ") + more;
        }
        if (!label.empty()) pen.textUp(label, l.cell.x + size * 0.85f, l.area.center().y, size, theme.muted, Align::Center);
    }

    // Plans are made by layout() and used by draw() right after.
    std::vector<Plan>& plansOf(const FigureState* state) {
        thread_local std::vector<Plan> plans;
        (void) state;
        return plans;
    }

}// namespace

Ticks threepp::plot::ticksFor(const AxisState& s, const std::vector<std::string>* names, Range r, double most) {

    Ticks out;
    if (s.fixedSet) {
        for (const auto& [at, text] : s.fixed) out.ticks.push_back({at, text});
    } else if (names) {
        for (size_t i = 0; i < names->size(); ++i) out.ticks.push_back({static_cast<double>(i), (*names)[i]});
    } else {
        switch (s.kind) {
            case ScaleKind::Log: out = logTicks(r.first, r.second, most); break;
            case ScaleKind::Time: out = timeTicks(r.first, r.second, most); break;
            default: out = linearTicks(r.first, r.second, most);
        }
        if (s.format) {
            for (auto& t : out.ticks) t.text = t.minor ? "" : s.format(t.at);
            out.exponent.clear();
        }
    }
    const double lo = std::min(r.first, r.second), hi = std::max(r.first, r.second), slack = (hi - lo) * 1.0e-6;
    std::erase_if(out.ticks, [&](const Tick& t) { return t.at < lo - slack || t.at > hi + slack; });
    return out;
}

// ---- AxesState --------------------------------------------------------------------------

bool AxesState::is3d() const {
    return std::any_of(marks.begin(), marks.end(), [](const MarkPtr& m) { return drawn(*m).is3d(); });
}

bool AxesState::isBare() const {
    return std::any_of(marks.begin(), marks.end(), [](const MarkPtr& m) { return drawn(*m).bare(); });
}

std::vector<int> AxesState::slots() const {
    std::vector<int> out;
    int next = 0;
    for (const auto& m : marks) {
        out.push_back(next);
        // One with a colour of its own leaves the theme's to the others, and one that is
        // hidden keeps its place.
        if (!m->color()) next += drawn(*m).colors();
    }
    return out;
}

Names AxesState::names(bool ofX) const {
    Names out;
    for (const auto& m : marks) {
        auto& places = out.of.emplace_back();
        const auto* own = drawn(*m).names(ofX);
        if (!own) continue;
        // The first of its name that this mark has not taken yet, or a new one.
        const size_t known = out.all.size();
        std::vector<bool> taken(known, false);
        size_t from = 0;
        for (const auto& name : *own) {
            while (from < known && taken[from]) ++from;
            size_t k = from;
            while (k < known && (taken[k] || out.all[k] != name)) ++k;
            if (k < known) {
                taken[k] = true;
                places.push_back(k);
            } else {
                places.push_back(out.all.size());
                out.all.push_back(name);
            }
        }
    }
    return out;
}

std::vector<size_t> AxesState::places(const Drawn& mark, bool ofX) const {
    auto all = names(ofX);
    for (size_t i = 0; i < marks.size(); ++i) {
        if (&drawn(*marks[i]) == &mark) return std::move(all.of[i]);
    }
    return {};
}

Frame AxesState::frame(Pen& pen, const Theme& theme, size_t mark, int slot) const {
    return {pen, theme, *this, layout.area, layout.x, layout.y, marks[mark]->color().valueOr(theme.series[static_cast<size_t>(slot) % theme.series.size()]), slot, polar, layout.round};
}

Pick AxesState::pick(const Vector2& at) const {
    const auto& l = layout;
    if (!polar) return {at, l.x.invert(at.x), l.y.invert(at.y)};
    const Vector2 way = at - l.round.center;
    return {at, l.round.x(way, l.x.lo), l.y.value(std::sqrt(way.x * way.x + way.y * way.y) / std::max(1.f, l.round.radius))};
}

void AxesState::admit(const Drawn& mark) const {
    const bool three = mark.is3d();
    for (const auto& m : marks) {
        if (drawn(*m).is3d() == three) continue;
        throw std::invalid_argument(three ? "plot: these axes have two dimensions, and this mark has three. Give it axes of its own: fig[0, 1]"
                                          : "plot: these axes have three dimensions, and this mark has two. Give it axes of its own, fig[0, 1], or use text3(), note3(), line3() and arrows3()");
    }
    if (polar && !mark.bends()) throw std::invalid_argument("plot: this has no place in polar axes, which take lines, points, bars, bands, histograms, heat maps, contours, limits and shapes");
}

// ---- FigureState --------------------------------------------------------------------------

size_t FigureState::count() const {
    size_t n = version;
    for (const auto& a : axes) {
        n += a->version;
        for (const auto& m : a->marks) n += m->version();
    }
    return n;
}

void FigureState::layout(Pen& pen, const Theme& theme, const Rect& box) {

    const float fs = theme.fontSize, pad = fs * 1.15f;
    Rect inner = box.inset(pad);
    if (!options.title.empty() || !options.subtitle.empty()) {
        const float head = (options.title.empty() ? 0.f : theme.titleSize * 1.25f) + (options.subtitle.empty() ? 0.f : fs * 1.5f) + fs * 0.7f;
        inner.y += head;
        inner.h -= head;
    }
    if (!options.caption.empty()) inner.h -= fs * 1.5f;

    // ---- The grid ----
    int nr = 1, nc = 1;
    std::vector<AxesState*> used;
    for (const auto& a : axes) {
        // The figure's own axes are there even if only others were asked for.
        if (a == axes.front() && a->marks.empty() && a->title.empty() && axes.size() > 1) continue;
        used.push_back(a.get());
        nr = std::max(nr, a->row + a->rows);
        nc = std::max(nc, a->col + a->cols);
    }
    const auto parts = [](float from, float length, float gap, int n, const std::vector<float>& shares) {
        std::vector<std::pair<float, float>> out;// from and to of each
        float total = 0.f;
        const auto share = [&](int i) { return static_cast<size_t>(i) < shares.size() ? std::max(0.01f, shares[i]) : 1.f; };
        for (int i = 0; i < n; ++i) total += share(i);
        const float room = length - gap * static_cast<float>(n - 1);
        for (int i = 0; i < n; ++i) {
            const float w = room * share(i) / total;
            out.emplace_back(from, from + w);
            from += w + gap;
        }
        return out;
    };
    const auto xs = parts(inner.x, inner.w, fs * 1.7f, nc, colShares), ys = parts(inner.y, inner.h, fs * 1.5f, nr, rowShares);

    // ---- What each shows ----
    auto& plans = plansOf(this);
    plans.clear();
    for (auto* a : used) {
        auto& l = a->layout;
        l.cell = {xs[a->col].first, ys[a->row].first, xs[a->col + a->cols - 1].second - xs[a->col].first, ys[a->row + a->rows - 1].second - ys[a->row].first};
        Plan p;
        p.a = a;
        p.plain = a->is3d() || a->isBare();
        p.bars = barsOf(*a, theme);
        if (a->legend != Legend::None) p.entries = entriesOf(*a, pen, theme);
        p.m = {fs * 3.5f, fs * 2.f, 6.f, fs * 3.f};
        plans.push_back(std::move(p));
    }

    for (int pass = 0; pass < 3; ++pass) {

        for (auto& p : plans) {
            if (p.a->is3d()) continue;
            const Extent e = extentOf(*p.a);
            const float w = p.a->layout.cell.w - p.m.l - p.m.r, h = p.a->layout.cell.h - p.m.t - p.m.b;
            p.x = limitsOf(*p.a, p.a->x, e.x, true, std::max(2.f, w / (fs * 5.f)));
            p.y = limitsOf(*p.a, p.a->y, e.y, false, std::max(2.f, h / (fs * 2.9f)));
            if (p.a->polar) {
                // All the way round, or the sector between two limits.
                const Names names = p.a->names(true);
                const double once = names ? static_cast<double>(names.all.size()) : 2 * std::numbers::pi;
                if (p.x.first > p.x.second) std::swap(p.x.first, p.x.second);
                if (!p.a->x.limits || names || p.x.second - p.x.first > once - 1.0e-6) p.x = {0, once};
                if (!p.a->y.limits && p.a->y.kind == ScaleKind::Linear && p.y.first > 0) p.y.first = 0;
            }
        }
        for (const bool ofX : {true, false}) {
            if (!(ofX ? linkX : linkY)) continue;
            Range all{kInf, -kInf};
            const auto takesPart = [&](const Plan& p) { return !p.plain && !p.a->polar; };
            const auto axis = [&](const Plan& p) -> AxisState& { return ofX ? p.a->x : p.a->y; };
            const auto isSet = [&](const Plan& p) { return takesPart(p) && axis(p).limits; };
            // The mouse zooms all of them, so if one is not the program has taken it back.
            if (std::any_of(plans.begin(), plans.end(), [&](const Plan& p) { return takesPart(p) && !axis(p).zoomed; })) {
                for (auto& p : plans) {
                    if (takesPart(p)) axis(p).zoomed.reset();
                }
            }
            // Limits that were set for one are those of all.
            const auto set = std::find_if(plans.begin(), plans.end(), isSet);
            for (auto& p : plans) {
                if (set != plans.end() ? !isSet(p) : !takesPart(p)) continue;
                const Range& r = ofX ? p.x : p.y;
                all = {std::min(all.first, std::min(r.first, r.second)), std::max(all.second, std::max(r.first, r.second))};
            }
            const auto rises = [&](const Plan& p) { return ofX ? p.x.first <= p.x.second : p.y.first <= p.y.second; };
            const std::optional<bool> up = set != plans.end() ? std::optional(rises(*set)) : std::nullopt;
            for (auto& p : plans) {
                if (takesPart(p)) (ofX ? p.x : p.y) = up.value_or(rises(p)) ? all : Range{all.second, all.first};
            }
        }
        for (auto& p : plans) {
            if (p.a->x.zoomed && !p.a->polar) p.x = *p.a->x.zoomed;
            if (p.a->y.zoomed && !p.a->polar) p.y = *p.a->y.zoomed;
            for (Range* r : {&p.x, &p.y}) {
                if (!(std::isfinite(r->first) && std::isfinite(r->second)) || r->first == r->second) *r = widened({std::isfinite(r->first) ? r->first : 0, std::isfinite(r->first) ? r->first : 0}, false);
            }
            // A logarithm has nothing to show from zero down.
            if (p.a->x.kind == ScaleKind::Log && (p.x.first <= 0 || p.x.second <= 0)) p.x = {std::max(p.x.second, 1.0) * 1.0e-3, std::max(p.x.second, 1.0)};
            if (p.a->y.kind == ScaleKind::Log && (p.y.first <= 0 || p.y.second <= 0)) p.y = {std::max(p.y.second, 1.0) * 1.0e-3, std::max(p.y.second, 1.0)};
        }

        for (auto& p : plans) measure(p, pen, theme, p.a->layout.cell);

        // Plots in a column start and end on one line, and so do those in a row.
        std::vector<Margins> own;
        for (const auto& p : plans) own.push_back(p.m);
        for (size_t i = 0; i < plans.size(); ++i) {
            for (size_t k = 0; k < plans.size(); ++k) {
                const auto &a = *plans[i].a, &b = *plans[k].a;
                if (plans[i].plain || plans[k].plain || a.polar || b.polar) continue;
                if (a.col == b.col) plans[i].m.l = std::max(plans[i].m.l, own[k].l);
                if (a.col + a.cols == b.col + b.cols) plans[i].m.r = std::max(plans[i].m.r, own[k].r);
                if (a.row == b.row) plans[i].m.t = std::max(plans[i].m.t, own[k].t);
                if (a.row + a.rows == b.row + b.rows) plans[i].m.b = std::max(plans[i].m.b, own[k].b);
            }
        }

        bool again = false;
        for (auto& p : plans) {
            auto& a = *p.a;
            auto& l = a.layout;
            l.area = {l.cell.x + p.m.l, l.cell.y + p.m.t, std::max(20.f, l.cell.w - p.m.l - p.m.r), std::max(20.f, l.cell.h - p.m.t - p.m.b)};
            l.polar = a.polar;
            if (p.plain) continue;

            if (a.polar) {
                l.round.compass = a.compass;
                l.round.per = a.names(true) ? 2 * std::numbers::pi / (p.x.second - p.x.first) : 1.0;
                // As large as the part of the circle there is to show fits.
                Rect shown{0.f, 0.f, 0.f, 0.f};
                float right = 0.f, under = 0.f;
                for (int i = 0; i <= 360; ++i) {
                    const Vector2 d = l.round.out(p.x.first + (p.x.second - p.x.first) * i / 360);
                    shown.x = std::min(shown.x, d.x);
                    shown.y = std::min(shown.y, d.y);
                    right = std::max(right, d.x);
                    under = std::max(under, d.y);
                }
                shown.w = std::max(0.05f, right - shown.x);
                shown.h = std::max(0.05f, under - shown.y);
                const float r = std::min(l.area.w / shown.w, l.area.h / shown.h);
                l.round.radius = r;
                l.round.center = l.area.center() - Vector2(shown.x + 0.5f * shown.w, shown.y + 0.5f * shown.h) * r;
                l.x = {p.x.first, p.x.second, l.area.x, l.area.right(), false};
                l.y = {p.y.first, p.y.second, l.round.center.y, l.round.center.y - r, a.y.kind == ScaleKind::Log};
                continue;
            }
            if (a.equal && a.x.kind != ScaleKind::Log && a.y.kind != ScaleKind::Log) {
                const double ux = std::abs(p.x.second - p.x.first) / l.area.w, uy = std::abs(p.y.second - p.y.first) / l.area.h, u = std::max(ux, uy);
                if (extentOf(a).x.exact && !a.x.zoomed) {// a picture keeps its shape
                    const float w = static_cast<float>(std::abs(p.x.second - p.x.first) / u), h = static_cast<float>(std::abs(p.y.second - p.y.first) / u);
                    l.area = {l.area.x + 0.5f * (l.area.w - w), l.area.y + 0.5f * (l.area.h - h), w, h};
                } else {
                    const auto grow = [](Range& r, double length) {
                        const double mid = 0.5 * (r.first + r.second), half = 0.5 * length * (r.second >= r.first ? 1 : -1);
                        r = {mid - half, mid + half};
                    };
                    grow(p.x, u * l.area.w);
                    grow(p.y, u * l.area.h);
                    l.xTicks = ticksOf(a, a.x, true, p.x, std::max(2.f, l.area.w / (fs * 5.f)));
                    l.yTicks = ticksOf(a, a.y, false, p.y, std::max(2.f, l.area.h / (fs * 2.9f)));
                }
            }
            l.x = {p.x.first, p.x.second, l.area.x, l.area.right(), a.x.kind == ScaleKind::Log};
            l.y = {p.y.first, p.y.second, l.area.bottom(), l.area.y, a.y.kind == ScaleKind::Log};

            const auto slots = a.slots();
            for (size_t i = 0; i < a.marks.size(); ++i) {
                if (!a.marks[i]->visible() || !drawn(*a.marks[i]).settle(a.frame(pen, theme, i, slots[i]))) continue;
                p.bars = barsOf(a, theme);
                again = true;
            }
        }
        // Titles of a column begin on one line, that of the plots with axes if there are any.
        for (auto& p : plans) {
            auto& l = p.a->layout;
            const bool framed = !p.plain && !p.a->polar;
            l.titleAt = framed ? std::min(l.area.x, l.cell.x + l.cell.w * 0.2f) : l.cell.x;
            for (const auto& other : plans) {
                if (!framed && !other.plain && !other.a->polar && other.a->col == p.a->col) l.titleAt = std::min(other.a->layout.area.x, l.cell.x + l.cell.w * 0.2f);
            }
        }
        if (pass >= 1 && !again) break;
    }
}

void FigureState::draw(Pen& pen, const Theme& theme, const Rect& box, const std::optional<Highlight>& highlight, bool ground) {

    const float fs = theme.fontSize, pad = fs * 1.15f;
    if (ground && theme.background.a > 0.f) pen.box(box, theme.background);
    layout(pen, theme, box);

    float y = box.y + pad;
    if (!options.title.empty()) {
        pen.text(pen.fitted(options.title, theme.titleSize, box.w - 2.f * pad, true), box.x + pad, y + theme.titleSize * 0.85f, theme.titleSize, theme.text, Align::Left, true);
        y += theme.titleSize * 1.25f;
    }
    if (!options.subtitle.empty()) pen.text(pen.fitted(options.subtitle, fs, box.w - 2.f * pad), box.x + pad, y + fs * 1.05f, fs, theme.muted);
    if (!options.caption.empty()) pen.text(pen.fitted(options.caption, fs * 0.85f, box.w - 2.f * pad), box.x + pad, box.bottom() - pad * 0.75f, fs * 0.85f, theme.muted);

    for (auto& plan : plansOf(this)) drawAxes(plan, pen, theme, highlight ? &*highlight : nullptr);
}

// ---- Axes: settings -----------------------------------------------------------------------

namespace {
    template<class T, class V>
    void change(AxesState& s, T& what, V&& to) {
        what = std::forward<V>(to);
        ++s.version;
    }
}// namespace

Axes& Axes::title(std::string text) {
    change(*state_, state_->title, std::move(text));
    return *this;
}
Axes& Axes::xLabel(std::string text) {
    change(*state_, state_->x.label, std::move(text));
    return *this;
}
Axes& Axes::yLabel(std::string text) {
    change(*state_, state_->y.label, std::move(text));
    return *this;
}
Axes& Axes::zLabel(std::string text) {
    change(*state_, state_->z.label, std::move(text));
    return *this;
}
Axes& Axes::xLimits(double from, double to) {
    state_->x.zoomed.reset();
    change(*state_, state_->x.limits, Range{from, to});
    return *this;
}
Axes& Axes::yLimits(double from, double to) {
    state_->y.zoomed.reset();
    change(*state_, state_->y.limits, Range{from, to});
    return *this;
}
Axes& Axes::zLimits(double from, double to) {
    change(*state_, state_->z.limits, Range{from, to});
    return *this;
}
Axes& Axes::autoLimits() {
    for (auto* axis : {&state_->x, &state_->y, &state_->z}) {
        axis->limits.reset();
        axis->zoomed.reset();
    }
    ++state_->version;
    return *this;
}
Axes& Axes::xLog(bool on) {
    change(*state_, state_->x.kind, on ? ScaleKind::Log : ScaleKind::Linear);
    return *this;
}
Axes& Axes::yLog(bool on) {
    change(*state_, state_->y.kind, on ? ScaleKind::Log : ScaleKind::Linear);
    return *this;
}
Axes& Axes::xTime(bool on) {
    change(*state_, state_->x.kind, on ? ScaleKind::Time : ScaleKind::Linear);
    return *this;
}
Axes& Axes::yTime(bool on) {
    change(*state_, state_->y.kind, on ? ScaleKind::Time : ScaleKind::Linear);
    return *this;
}
Axes& Axes::window(double units) {
    change(*state_, state_->window, std::max(0.0, units));
    for (const auto& m : state_->marks) {
        if (auto* s = dynamic_cast<Series*>(m.get())) s->keep(state_->window);
    }
    return *this;
}
Axes& Axes::equal(bool on) {
    change(*state_, state_->equal, on);
    return *this;
}
Axes& Axes::polar(bool compass) {
    for (const auto& m : state_->marks) {
        if (!drawn(*m).bends()) throw std::invalid_argument("plot: there is something in these axes that has no place in polar ones");
    }
    state_->compass = compass;
    change(*state_, state_->polar, true);
    return *this;
}
Axes& Axes::xTicks(std::vector<std::pair<double, std::string>> ticks) {
    state_->x.fixedSet = true;
    change(*state_, state_->x.fixed, std::move(ticks));
    return *this;
}
Axes& Axes::yTicks(std::vector<std::pair<double, std::string>> ticks) {
    state_->y.fixedSet = true;
    change(*state_, state_->y.fixed, std::move(ticks));
    return *this;
}
Axes& Axes::xFormat(std::function<std::string(double)> format) {
    change(*state_, state_->x.format, std::move(format));
    return *this;
}
Axes& Axes::yFormat(std::function<std::string(double)> format) {
    change(*state_, state_->y.format, std::move(format));
    return *this;
}
namespace {
    std::function<std::string(double)> formatter(const std::string& format) {
        if (format.empty()) return {};
        (void) formatWith(format, 0);// says now what is wrong with it
        return [format](double v) { return formatWith(format, v); };
    }
}// namespace
Axes& Axes::xFormat(const std::string& format) { return xFormat(formatter(format)); }
Axes& Axes::yFormat(const std::string& format) { return yFormat(formatter(format)); }
Axes& Axes::zFormat(const std::string& format) { return zFormat(formatter(format)); }
Axes& Axes::zFormat(std::function<std::string(double)> format) {
    change(*state_, state_->z.format, std::move(format));
    return *this;
}
Axes& Axes::legend(Legend where) {
    change(*state_, state_->legend, where);
    return *this;
}
Axes& Axes::grid(bool on) {
    change(*state_, state_->grid, on);
    return *this;
}
Axes& Axes::bare(bool on) {
    change(*state_, state_->bare, on);
    return *this;
}
Axes& Axes::view(double azimuth, double elevation, double zoom) {
    state_->view.azimuth = azimuth;
    state_->view.elevation = elevation;
    state_->view.zoom = zoom;
    state_->turned.reset();
    ++state_->version;
    return *this;
}
Axes& Axes::proportions(double x, double y, double z) {
    if (!(x > 0 && y > 0 && z > 0)) throw std::invalid_argument("plot: the sides of a box are above zero");
    const double most = std::max(x, y);
    state_->view.sx = x / most;
    state_->view.sy = y / most;
    state_->view.sz = z / most;
    ++state_->version;
    return *this;
}

void Axes::remove(const MarkPtr& mark) {
    // What is counted in version() must not fall when a mark goes.
    for (const auto& m : state_->marks) {
        if (m == mark) state_->version += m->version() + 1;
    }
    std::erase(state_->marks, mark);
    state_->space.reset();
}

void Axes::clear() {
    for (const auto& m : state_->marks) state_->version += m->version();
    state_->marks.clear();
    // It knows marks by where they are, and a new one may come to be where one was.
    state_->space.reset();
    ++state_->version;
}

const std::vector<MarkPtr>& Axes::marks() const { return state_->marks; }
Range Axes::xLimits() const { return state_->is3d() ? state_->layout.box[0] : Range{state_->layout.x.lo, state_->layout.x.hi}; }
Range Axes::yLimits() const { return state_->is3d() ? state_->layout.box[1] : Range{state_->layout.y.lo, state_->layout.y.hi}; }

// ---- Figure --------------------------------------------------------------------------------

Figure::Figure(): Figure(FigureOptions{}) {}

Figure::Figure(FigureOptions options): Axes(std::make_shared<AxesState>()), figure_(std::make_shared<FigureState>()) {
    figure_->options = std::move(options);
    figure_->axes.push_back(state_);
    state_->figure = figure_.get();
}

Axes Figure::operator()(int row, int col) const { return cell(row, col, 1, 1); }

Axes Figure::cell(int row, int col, int rows, int cols) const {
    if (row < 0 || col < 0 || rows < 1 || cols < 1) throw std::invalid_argument("plot: rows and columns count from zero");
    for (const auto& a : figure_->axes) {
        if (a->row == row && a->col == col) {
            if (rows > 1 || cols > 1) {
                a->rows = rows;
                a->cols = cols;
                ++a->version;
            }
            return Axes(a);
        }
    }
    auto a = std::make_shared<AxesState>();
    a->row = row;
    a->col = col;
    a->rows = rows;
    a->cols = cols;
    a->figure = figure_.get();
    figure_->axes.push_back(a);
    ++figure_->version;
    return Axes(a);
}

std::vector<std::array<int, 4>> Figure::cells() const {
    std::vector<std::array<int, 4>> out;
    for (const auto& a : figure_->axes) out.push_back({a->row, a->col, a->rows, a->cols});
    return out;
}

Figure& Figure::title(std::string text) {
    figure_->options.title = std::move(text);
    ++figure_->version;
    return *this;
}
Figure& Figure::subtitle(std::string text) {
    figure_->options.subtitle = std::move(text);
    ++figure_->version;
    return *this;
}
Figure& Figure::caption(std::string text) {
    figure_->options.caption = std::move(text);
    ++figure_->version;
    return *this;
}
Figure& Figure::theme(const Theme& theme) {
    figure_->options.theme = theme;
    ++figure_->version;
    return *this;
}
Figure& Figure::theme(const std::string& name) { return theme(Theme::named(name)); }
Figure& Figure::size(float width, float height) {
    figure_->options.width = width;
    figure_->options.height = height;
    ++figure_->version;
    return *this;
}
Figure& Figure::columns(std::vector<float> shares) {
    figure_->colShares = std::move(shares);
    ++figure_->version;
    return *this;
}
Figure& Figure::rows(std::vector<float> shares) {
    figure_->rowShares = std::move(shares);
    ++figure_->version;
    return *this;
}
Figure& Figure::linkX(bool on) {
    figure_->linkX = on;
    ++figure_->version;
    return *this;
}
Figure& Figure::linkY(bool on) {
    figure_->linkY = on;
    ++figure_->version;
    return *this;
}
float Figure::width() const { return figure_->options.width; }
float Figure::height() const { return figure_->options.height; }
size_t Figure::version() const { return figure_->count(); }

void Figure::draw(Painter& painter, const Rect& box) const {
    const auto pen = makePainterPen(painter);
    figure_->draw(*pen, figure_->theme(), box);
}

std::vector<unsigned char> Figure::pixels(int& width, int& height, float scale) const {

    if (!(scale > 0)) throw std::invalid_argument("plot: the scale of a picture is above zero");
    width = std::max(1, static_cast<int>(std::lround(figure_->options.width * scale)));
    height = std::max(1, static_cast<int>(std::lround(figure_->options.height * scale)));

    ui::DrawList list;
    list.width = static_cast<float>(width);
    list.height = static_cast<float>(height);
    list.atlas = std::make_shared<ui::GlyphAtlas>();
    for (int i = 0; i < 2; ++i) {
        const auto generation = list.atlas->generation();
        list.clear();
        Painter painter(list, scale);
        draw(painter, {0, 0, figure_->options.width, figure_->options.height});
        if (list.atlas->generation() == generation) break;// or it ran full, and started over
    }
    std::vector<unsigned char> rgba(static_cast<size_t>(width) * height * 4, 0);
    list.rasterize(rgba, width, height);
    return rgba;
}

std::vector<unsigned char> Figure::png(float scale) const {
    int w, h;
    const auto rgba = pixels(w, h, scale);
    return encodePng(rgba, w, h);
}

std::string Figure::svg() const {
    const auto pen = makeSvgPen(width(), height());
    figure_->draw(*pen, figure_->theme(), {0, 0, width(), height()});
    return pen->finish();
}

std::string Figure::pdf() const {
    const auto pen = makePdfPen(width(), height());
    figure_->draw(*pen, figure_->theme(), {0, 0, width(), height()});
    return pen->finish();
}

void Figure::save(const std::filesystem::path& file, float scale) const {

    std::string kind = utils::pathToUtf8(file.extension());
    std::transform(kind.begin(), kind.end(), kind.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::string bytes;
    if (kind == ".png") {
        const auto data = png(scale);
        bytes.assign(data.begin(), data.end());
    } else if (kind == ".svg") {
        bytes = svg();
    } else if (kind == ".pdf") {
        bytes = pdf();
    } else {
        throw std::runtime_error("plot: a figure is saved as .png, .svg or .pdf, not '" + kind + "'");
    }
    std::error_code none;// if there is no folder the file says so
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path(), none);
    std::ofstream out(file, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("plot: '" + utils::pathToUtf8(file) + "' cannot be written");
}
