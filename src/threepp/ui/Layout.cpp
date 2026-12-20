
#include "Layout.hpp"

#include "threepp/ui/FontFace.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr float kUnknown = std::numeric_limits<float>::quiet_NaN();

    bool sameOrBothUnknown(float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); }

    bool isRow(const ComputedStyle::Layout& l) {
        return l.display == Display::Flex && (l.direction == Direction::Row || l.direction == Direction::RowReverse);
    }

    bool isReverse(const ComputedStyle::Layout& l) {
        return l.display == Display::Flex && (l.direction == Direction::RowReverse || l.direction == Direction::ColumnReverse);
    }

    unsigned int nextPass() {
        static unsigned int pass = 0;
        return ++pass;
    }

}// namespace

Layout::Room Layout::Room::less(float by) const {
    if (mode == Free) return *this;
    return {std::max(0.f, size - by), mode};
}

Layout::Layout(float width, float height, float rootFontSize)
    : width_(width), height_(height), rootFontSize_(rootFontSize), pass_(nextPass()) {}

void Layout::run(Element& root) {
    preparePadding(root, width_);
    place(root, {0.f, 0.f, width_, height_});
}

std::optional<float> Layout::resolve(const Length& l, const Element& e, float of) const {
    switch (l.unit) {
        case Length::Px: return l.value;
        case Length::Em: return l.value * e.style_.layout.fontSize;
        case Length::Rem: return l.value * rootFontSize_;
        case Length::Vw: return l.value * width_ / 100.f;
        case Length::Vh: return l.value * height_ / 100.f;
        case Length::Percent:
            if (std::isfinite(of)) return l.value * of / 100.f;
            return std::nullopt;
        default: return std::nullopt;
    }
}

float Layout::resolveOr(const Length& l, const Element& e, float of, float otherwise) const {
    return resolve(l, e, of).value_or(otherwise);
}

float Layout::clampWidth(float w, const Element& e, float of) const {
    const auto& l = e.style_.layout;
    w = std::min(w, resolveOr(l.maxWidth, e, of, kInfinity));
    return std::max({w, resolveOr(l.minWidth, e, of, 0.f), e.pad_[1] + e.pad_[3]});
}

float Layout::clampHeight(float h, const Element& e, float of) const {
    const auto& l = e.style_.layout;
    h = std::min(h, resolveOr(l.maxHeight, e, of, kInfinity));
    return std::max({h, resolveOr(l.minHeight, e, of, 0.f), e.pad_[0] + e.pad_[2]});
}

void Layout::preparePadding(Element& e, float pw) {
    const auto& l = e.style_.layout;
    for (int i = 0; i < 4; ++i) e.pad_[i] = resolveOr(l.padding[i], e, pw, 0.f) + l.border[i];
}

Size Layout::measure(Element& e, Room w, Room h, float pw, float ph) {

    const int modes = w.mode * 3 + h.mode;
    for (const auto& m : e.measured_) {
        if (m.pass == pass_ && m.modes == modes && m.w == w.size && m.h == h.size && sameOrBothUnknown(m.pw, pw) && sameOrBothUnknown(m.ph, ph)) return m.size;
    }

    preparePadding(e, pw);
    Size size = content(e, w, h, false, 0.f, 0.f);

    if (w.mode != Room::Exact) {
        // A width its own limits change is one its content has to be fitted to.
        const float clamped = clampWidth(size.w, e, pw);
        if (clamped != size.w) size = {clamped, content(e, Room::exact(clamped), h, false, 0.f, 0.f).h};
    }
    if (h.mode != Room::Exact) size.h = clampHeight(size.h, e, ph);

    e.measured_[e.nextMeasured_] = {w.size, h.size, pw, ph, modes, pass_, size};
    e.nextMeasured_ = (e.nextMeasured_ + 1) % static_cast<int>(e.measured_.size());
    return size;
}

Size Layout::content(Element& e, Room w, Room h, bool commit, float x, float y) {

    if (!e.children_.empty()) {
        return e.style_.layout.display == Display::Grid ? grid(e, w, h, commit, x, y) : flex(e, w, h, commit, x, y);
    }
    const float padW = e.pad_[1] + e.pad_[3], padH = e.pad_[0] + e.pad_[2];
    if (w.mode == Room::Exact && h.mode == Room::Exact) return {w.size, h.size};
    const Size inner = e.measure(w.mode == Room::Free ? kInfinity : std::max(0.f, w.size - padW));
    return {w.mode == Room::Exact ? w.size : std::min(inner.w + padW, w.size),
            h.mode == Room::Exact ? h.size : std::min(inner.h + padH, h.size)};
}

float Layout::minContentWidth(Element& e) {
    const float w = resolve(e.style_.layout.width, e, kUnknown).value_or(contentMinimum(e));
    return clampWidth(w, e, kUnknown);
}

float Layout::contentMinimum(Element& e) {

    if (e.minContentPass_ == pass_) return e.minContent_;
    const auto& l = e.style_.layout;
    preparePadding(e, kUnknown);

    float w = 0.f;
    if (e.children_.empty()) {
        w = (l.overflow != Overflow::Visible || l.ellipsis ? 0.f : e.minContentWidth()) + e.pad_[1] + e.pad_[3];
    } else {
        const bool sum = isRow(l) && !l.wrap;
        int n = 0;
        if (l.overflow == Overflow::Visible) {
            for (const auto& child : e.children_) {
                if (!child->visible_ || child->style_.layout.display == Display::None || child->style_.layout.absolute) continue;
                const auto& m = child->style_.layout.margin;
                const float cw = minContentWidth(*child) + resolveOr(m[1], *child, kUnknown, 0.f) + resolveOr(m[3], *child, kUnknown, 0.f);
                w = sum ? w + cw : std::max(w, cw);
                ++n;
            }
            if (sum && n > 1) w += static_cast<float>(n - 1) * resolveOr(l.columnGap, e, kUnknown, 0.f);
        }
        w += e.pad_[1] + e.pad_[3];
    }
    e.minContent_ = w;
    e.minContentPass_ = pass_;
    return e.minContent_;
}

float Layout::baseline(Element& e, float width) {

    if (e.children_.empty()) {
        const auto& l = e.style_.layout;
        const auto& face = e.font();
        const float ascent = face.ascent(l.fontSize), descent = face.descent(l.fontSize);
        return e.pad_[0] + (l.lineHeight * l.fontSize - ascent - descent) * 0.5f + ascent;
    }
    for (const auto& child : e.children_) {
        if (child->visible_ && child->style_.layout.display != Display::None && !child->style_.layout.absolute) {
            return e.pad_[0] + resolveOr(child->style_.layout.margin[0], *child, width, 0.f) + baseline(*child, width);
        }
    }
    return e.pad_[0];
}

Size Layout::flex(Element& e, Room w, Room h, bool commit, float x, float y) {

    const auto& l = e.style_.layout;
    const bool row = isRow(l);
    const bool wraps = row && l.wrap;
    const float padW = e.pad_[1] + e.pad_[3], padH = e.pad_[0] + e.pad_[2];
    const Room innerW = w.less(padW), innerH = h.less(padH);
    const Room mainRoom = row ? innerW : innerH, crossRoom = row ? innerH : innerW;
    const float pw = innerW.mode == Room::Exact ? innerW.size : kUnknown;
    const float ph = innerH.mode == Room::Exact ? innerH.size : kUnknown;
    const float gapMain = resolveOr(row ? l.columnGap : l.rowGap, e, kUnknown, 0.f);
    const float gapCross = resolveOr(row ? l.rowGap : l.columnGap, e, kUnknown, 0.f);
    const bool scrolls = l.overflow == Overflow::Scroll && !row;

    // Sides of the margin before and after an item, along and across.
    const int mainA = row ? 3 : 0, mainB = row ? 1 : 2, crossA = row ? 0 : 3, crossB = row ? 2 : 1;

    const auto alignOf = [&](const Element& c) {
        const Align own = c.style_.layout.alignSelf;
        return own == Align::Auto ? l.alignItems : own;
    };
    const auto sizeRoom = [&](Element& c, Room main, Room cross) {
        const Size s = row ? measure(c, main, cross, pw, ph) : measure(c, cross, main, pw, ph);
        return row ? Vector2(s.w, s.h) : Vector2(s.h, s.w);
    };
    // Room across the line for an item, before the line's own size is known.
    const auto crossFor = [&](const Item& it) {
        Element& c = *it.element;
        const auto& cl = c.style_.layout;
        const float margins = it.margin[crossA] + it.margin[crossB];
        if (const auto own = resolve(row ? cl.height : cl.width, c, row ? ph : pw)) {
            return Room::exact(row ? clampHeight(*own, c, ph) : clampWidth(*own, c, pw));
        }
        // In a block, what a max-width limits is as wide as that lets it: margin: 0 auto
        // centres it. Anything else between auto margins has the size of its content.
        const bool limited = l.display == Display::Block && !cl.maxWidth.isAuto();
        const bool stretch = alignOf(c) == Align::Stretch && (limited || !(it.autoMargins & (1u << crossA | 1u << crossB)));
        if (stretch && !wraps && crossRoom.mode == Room::Exact) {
            const float s = std::max(0.f, crossRoom.size - margins);
            return Room::exact(row ? clampHeight(s, c, ph) : clampWidth(s, c, pw));
        }
        return Room::atMost(crossRoom.mode == Room::Free ? kInfinity : std::max(0.f, crossRoom.size - margins));
    };

    std::vector<Item> items;
    items.reserve(e.children_.size());
    for (const auto& child : e.children_) {
        const auto& cl = child->style_.layout;
        if (!child->visible_ || cl.display == Display::None || cl.absolute) continue;
        Item it{child.get()};
        for (int i = 0; i < 4; ++i) {
            if (cl.margin[i].isAuto()) it.autoMargins |= 1u << i;
            it.margin[i] = resolveOr(cl.margin[i], *child, pw, 0.f);
        }
        preparePadding(*child, pw);

        const Length& own = row ? cl.width : cl.height;
        const float of = row ? pw : ph;
        std::optional<float> basis = cl.basis.isAuto() ? resolve(own, *child, of) : resolve(cl.basis, *child, of);

        // An item does not shrink below what is in it, unless it says it may
        // (a min-width, or an overflow that hides or scrolls).
        const Length& minimum = row ? cl.minWidth : cl.minHeight;
        const bool automatic = minimum.isAuto() && cl.overflow == Overflow::Visible && !(row && cl.ellipsis);
        std::optional<float> natural;
        const auto contentSize = [&] {
            if (!natural) natural = sizeRoom(*child, row ? Room::atMost(mainRoom.mode == Room::Free ? kInfinity : mainRoom.size - it.margin[1] - it.margin[3]) : Room::free(), crossFor(it)).x;
            return *natural;
        };
        if (row) {
            const float least = automatic ? std::min(contentMinimum(*child), resolve(own, *child, of).value_or(kInfinity)) : 0.f;
            preparePadding(*child, pw);// contentMinimum() left out the percentages
            it.min = clampWidth(least, *child, pw);
            it.max = resolveOr(cl.maxWidth, *child, pw, kInfinity);
        } else {
            it.min = clampHeight(automatic && cl.shrink > 0.f ? std::min(contentSize(), resolve(own, *child, of).value_or(kInfinity)) : 0.f, *child, ph);
            it.max = resolveOr(cl.maxHeight, *child, ph, kInfinity);
        }
        it.max = std::max(it.max, it.min);
        it.base = basis ? *basis : contentSize();
        // "flex: 1" shares out a length there is. While the container is asked how
        // large it would be, there is none yet, and an item takes its content.
        if (!cl.basis.isAuto() && cl.grow > 0.f && mainRoom.mode != Room::Exact) it.base = std::max(it.base, contentSize());
        it.main = std::clamp(it.base, it.min, it.max);
        items.push_back(it);
    }

    // ---- Lines ----

    struct Line {
        size_t begin, end;
        float cross{};
    };
    std::vector<Line> lines;
    {
        size_t begin = 0;
        float used = 0.f;
        for (size_t i = 0; i < items.size(); ++i) {
            const float outer = items[i].main + items[i].margin[mainA] + items[i].margin[mainB];
            if (wraps && i > begin && used + gapMain + outer > mainRoom.size + 0.01f) {
                lines.push_back({begin, i});
                begin = i;
                used = 0.f;
            }
            used += outer + (i > begin ? gapMain : 0.f);
        }
        lines.push_back({begin, items.size()});
    }

    const auto lineLength = [&](const Line& line, bool base) {
        float sum = 0.f;
        for (size_t i = line.begin; i < line.end; ++i) {
            sum += (base ? items[i].base : items[i].main) + items[i].margin[mainA] + items[i].margin[mainB];
        }
        if (line.end > line.begin) sum += static_cast<float>(line.end - line.begin - 1) * gapMain;
        return sum;
    };

    float longest = 0.f, crossSum = 0.f;
    for (auto& line : lines) {

        // ---- Grow or shrink to the line (CSS Flexbox 9.7) ----

        const float wanted = lineLength(line, false);
        const bool grow = mainRoom.mode == Room::Exact && wanted < mainRoom.size;
        const bool shrink = mainRoom.mode != Room::Free && wanted > mainRoom.size;
        // What is in a column that scrolls keeps its height, except for what scrolls by
        // itself: a list in a panel has the room there is, and not that of all its rows.
        const auto firm = [&](const Element& e) {
            const auto& cl = e.style_.layout;
            return scrolls && !(cl.overflow == Overflow::Scroll && cl.height.isAuto() && cl.basis.isAuto());
        };
        if (grow || shrink) {
            for (size_t i = line.begin; i < line.end; ++i) {
                auto& it = items[i];
                const float factor = grow ? it.element->style_.layout.grow : it.element->style_.layout.shrink;
                it.frozen = factor <= 0.f || (grow ? it.base > it.main : it.base < it.main) || (shrink && firm(*it.element));
            }
            while (true) {
                float space = mainRoom.size, factors = 0.f;
                bool open = false;
                for (size_t i = line.begin; i < line.end; ++i) {
                    const auto& it = items[i];
                    space -= (it.frozen ? it.main : it.base) + it.margin[mainA] + it.margin[mainB] + (i > line.begin ? gapMain : 0.f);
                    if (it.frozen) continue;
                    open = true;
                    const auto& cl = it.element->style_.layout;
                    factors += grow ? cl.grow : cl.shrink * it.base;
                }
                if (!open) break;
                if (grow && factors < 1.f) space *= factors;
                float violation = 0.f;
                for (size_t i = line.begin; i < line.end; ++i) {
                    auto& it = items[i];
                    if (it.frozen) continue;
                    const auto& cl = it.element->style_.layout;
                    const float share = factors > 0.f ? (grow ? cl.grow : cl.shrink * it.base) / factors : 0.f;
                    const float target = it.base + space * share;
                    it.main = std::clamp(target, it.min, it.max);
                    it.pos = it.main - target;
                    violation += it.pos;
                }
                for (size_t i = line.begin; i < line.end; ++i) {
                    auto& it = items[i];
                    if (!it.frozen && (std::abs(violation) < 1.0e-3f || (violation > 0.f ? it.pos > 0.f : it.pos < 0.f))) it.frozen = true;
                }
                if (std::abs(violation) < 1.0e-3f) break;
            }
        }
        longest = std::max(longest, lineLength(line, false));

        // ---- Across ----

        float above = 0.f, below = 0.f;// of the baseline
        for (size_t i = line.begin; i < line.end; ++i) {
            auto& it = items[i];
            const Room cross = crossFor(it);
            it.cross = cross.mode == Room::Exact ? cross.size : sizeRoom(*it.element, Room::exact(it.main), cross).y;
            const float outer = it.cross + it.margin[crossA] + it.margin[crossB];
            line.cross = std::max(line.cross, outer);
            if (row && alignOf(*it.element) == Align::Baseline) {
                const float b = it.margin[crossA] + baseline(*it.element, pw);
                above = std::max(above, b);
                below = std::max(below, outer - b);
            }
        }
        line.cross = std::max(line.cross, above + below);
        if (!wraps && crossRoom.mode == Room::Exact) line.cross = crossRoom.size;
        crossSum += line.cross;
    }
    crossSum += static_cast<float>(lines.size() - 1) * gapCross;
    if (wraps && crossRoom.mode == Room::Exact && crossSum < crossRoom.size) {
        for (auto& line : lines) line.cross += (crossRoom.size - crossSum) / static_cast<float>(lines.size());
        crossSum = crossRoom.size;
    }

    const auto outerOf = [](const Room& room, float inner, float pad) {
        return room.mode == Room::Exact ? room.size : std::min(inner + pad, room.size);
    };
    const Size size = row ? Size{outerOf(w, longest, padW), outerOf(h, crossSum, padH)}
                          : Size{outerOf(w, crossSum, padW), outerOf(h, longest, padH)};
    if (!commit) return size;

    // ---- Place ----

    e.content_ = row ? Size{longest, crossSum} : Size{crossSum, longest};
    const float left = x + e.pad_[3] - e.side_, top = y + e.pad_[0] - e.scroll_;
    e.stuck_ = 0.f;
    // In reverse the line begins at the far end: of the room, or of what is scrolled.
    const bool reverse = isReverse(l);
    const float extent = scrolls ? std::max(mainRoom.size, longest) : mainRoom.size;
    const int before = reverse ? mainB : mainA, after = reverse ? mainA : mainB;
    float acrossAt = 0.f;

    for (const auto& line : lines) {

        float leftover = mainRoom.size - lineLength(line, false);
        int autos = 0;
        for (size_t i = line.begin; i < line.end; ++i) {
            autos += (items[i].autoMargins >> mainA & 1u) + (items[i].autoMargins >> mainB & 1u);
        }
        const float autoMargin = autos > 0 && leftover > 0.f ? leftover / static_cast<float>(autos) : 0.f;
        if (autos > 0 && leftover > 0.f) leftover = 0.f;

        const auto n = static_cast<float>(line.end - line.begin);
        float at = 0.f, between = gapMain;
        switch (l.justify) {
            case Justify::Start: break;
            case Justify::Center: at = leftover * 0.5f; break;
            case Justify::End: at = leftover; break;
            case Justify::SpaceBetween:
                if (n > 1.f && leftover > 0.f) between += leftover / (n - 1.f);
                break;
            case Justify::SpaceAround:
                if (leftover > 0.f && n > 0.f) {
                    between += leftover / n;
                    at = leftover / n * 0.5f;
                }
                break;
            case Justify::SpaceEvenly:
                if (leftover > 0.f) {
                    between += leftover / (n + 1.f);
                    at = leftover / (n + 1.f);
                }
                break;
        }

        float above = 0.f;
        if (row) {
            for (size_t i = line.begin; i < line.end; ++i) {
                if (alignOf(*items[i].element) == Align::Baseline) above = std::max(above, items[i].margin[crossA] + baseline(*items[i].element, pw));
            }
        }

        for (size_t k = line.begin; k < line.end; ++k) {
            auto& it = items[k];
            Element& c = *it.element;
            const auto& cl = c.style_.layout;

            at += it.margin[before] + (it.autoMargins >> before & 1u ? autoMargin : 0.f);

            const Align align = alignOf(c);
            const bool autoBefore = it.autoMargins >> crossA & 1u, autoAfter = it.autoMargins >> crossB & 1u;
            const bool fixed = resolve(row ? cl.height : cl.width, c, row ? ph : pw).has_value();
            if (align == Align::Stretch && !fixed && !autoBefore && !autoAfter) {
                const float s = std::max(0.f, line.cross - it.margin[crossA] - it.margin[crossB]);
                it.cross = row ? clampHeight(s, c, ph) : clampWidth(s, c, pw);
            }
            const float spare = line.cross - it.cross - it.margin[crossA] - it.margin[crossB];
            float across = it.margin[crossA];
            if (autoBefore) across += spare * (autoAfter ? 0.5f : 1.f);
            else if (!autoAfter) {
                if (align == Align::Center) across += spare * 0.5f;
                else if (align == Align::End) across += spare;
                else if (align == Align::Baseline && row) across = above - baseline(c, pw);
            }

            const float along = reverse ? extent - at - it.main : at;
            Rect box = row ? Rect{left + along, top + acrossAt + across, it.main, it.cross}
                           : Rect{left + acrossAt + across, top + along, it.cross, it.main};
            // Wider than the room there is for it: that far it can be scrolled.
            if (l.sideways) e.content_.w = std::max(e.content_.w, box.right() + it.margin[1] - left);
            if (cl.sticky && !cl.inset[0].isAuto()) {
                const float down = e.pad_[0] + resolveOr(cl.inset[0], c, ph, 0.f);
                box.y = std::max(box.y, y + down);
                e.stuck_ = std::max(e.stuck_, down + box.h);
            }
            place(c, box);
            at += it.main + it.margin[after] + (it.autoMargins >> after & 1u ? autoMargin : 0.f) + between;
        }
        acrossAt += line.cross + gapCross;
    }
    return size;
}

Size Layout::grid(Element& e, Room w, Room h, bool commit, float x, float y) {

    const auto& l = e.style_.layout;
    const float padW = e.pad_[1] + e.pad_[3], padH = e.pad_[0] + e.pad_[2];
    const Room innerW = w.less(padW);
    const float pw = innerW.mode == Room::Exact ? innerW.size : kUnknown;
    const float gapX = resolveOr(l.columnGap, e, kUnknown, 0.f), gapY = resolveOr(l.rowGap, e, kUnknown, 0.f);

    std::vector<Length> tracks = l.columns;
    if (tracks.empty()) tracks.emplace_back(1.f, Length::Fr);
    const int n = static_cast<int>(tracks.size());

    struct Cell {
        Element* element;
        int column, span, row;
        std::array<float, 4> margin{};
    };
    std::vector<Cell> cells;
    int column = 0, rows = 0;
    for (const auto& child : e.children_) {
        const auto& cl = child->style_.layout;
        if (!child->visible_ || cl.display == Display::None || cl.absolute) continue;
        const int span = std::min(cl.columnSpan, n);
        if (column + span > n) {
            column = 0;
            ++rows;
        }
        Cell cell{child.get(), column, span, rows};
        for (int i = 0; i < 4; ++i) cell.margin[i] = resolveOr(cl.margin[i], *child, pw, 0.f);
        cells.push_back(cell);
        column += span;
    }
    if (!cells.empty()) ++rows;

    // ---- Columns ----

    std::vector<float> widths(n, 0.f);
    float used = static_cast<float>(n - 1) * gapX, shares = 0.f, perShare = 0.f;
    for (int i = 0; i < n; ++i) {
        if (const auto fixed = resolve(tracks[i], e, pw)) {
            widths[i] = *fixed;
            used += widths[i];
            continue;
        }
        const bool fr = tracks[i].unit == Length::Fr;
        // A share of unknown room is the largest content divided by its share.
        if (!fr || innerW.mode != Room::Exact) {
            for (const auto& cell : cells) {
                if (cell.column != i || cell.span != 1) continue;
                const auto own = resolve(cell.element->style_.layout.width, *cell.element, kUnknown);
                const float cw = (own ? clampWidth(*own, *cell.element, kUnknown) : measure(*cell.element, Room::free(), Room::free(), kUnknown, kUnknown).w) + cell.margin[1] + cell.margin[3];
                widths[i] = std::max(widths[i], cw);
            }
        }
        if (fr) {
            const float share = std::max(tracks[i].value, 0.001f);
            shares += share;
            perShare = std::max(perShare, widths[i] / share);
        } else {
            used += widths[i];
        }
    }
    if (shares > 0.f) {
        if (innerW.mode == Room::Exact) perShare = std::max(0.f, innerW.size - used) / shares;
        else if (innerW.mode == Room::AtMost) perShare = std::min(perShare, std::max(0.f, innerW.size - used) / shares);
        for (int i = 0; i < n; ++i) {
            if (tracks[i].unit == Length::Fr) {
                widths[i] = perShare * std::max(tracks[i].value, 0.001f);
                used += widths[i];
            }
        }
    }

    std::vector<float> lefts(n + 1, 0.f);
    for (int i = 0; i < n; ++i) lefts[i + 1] = lefts[i] + widths[i] + gapX;

    // ---- Rows, as tall as what is in them ----

    std::vector<float> heights(rows, 0.f);
    const auto cellWidth = [&](const Cell& c) { return lefts[c.column + c.span] - gapX - lefts[c.column] - c.margin[1] - c.margin[3]; };
    const auto cellSize = [&](const Cell& c, float rowHeight) {
        const auto& cl = c.element->style_.layout;
        preparePadding(*c.element, cellWidth(c));
        const auto own = resolve(cl.width, *c.element, cellWidth(c));
        const Room cw = own ? Room::exact(clampWidth(*own, *c.element, cellWidth(c))) : Room::exact(clampWidth(std::max(0.f, cellWidth(c)), *c.element, cellWidth(c)));
        const auto ownHeight = resolve(cl.height, *c.element, rowHeight);
        const Size s = measure(*c.element, cw, ownHeight ? Room::exact(clampHeight(*ownHeight, *c.element, rowHeight)) : Room::free(), cellWidth(c), rowHeight);
        return s;
    };
    for (const auto& cell : cells) {
        heights[cell.row] = std::max(heights[cell.row], cellSize(cell, kUnknown).h + cell.margin[0] + cell.margin[2]);
    }
    float total = static_cast<float>(std::max(0, rows - 1)) * gapY;
    for (const float rh : heights) total += rh;

    const Size size{w.mode == Room::Exact ? w.size : std::min(used + padW, w.size),
                    h.mode == Room::Exact ? h.size : std::min(total + padH, h.size)};
    if (!commit) return size;

    e.content_ = {used, total};
    float top = y + e.pad_[0] - e.scroll_;
    int at = 0;
    for (const auto& cell : cells) {
        while (at < cell.row) top += heights[at++] + gapY;
        const float room = heights[cell.row] - cell.margin[0] - cell.margin[2];
        Size s = cellSize(cell, heights[cell.row]);
        const Align own = cell.element->style_.layout.alignSelf;
        const Align align = own == Align::Auto ? l.alignItems : own;
        if (align == Align::Stretch && cell.element->style_.layout.height.isAuto()) s.h = clampHeight(room, *cell.element, kUnknown);
        const float down = align == Align::Center ? (room - s.h) * 0.5f : align == Align::End ? room - s.h
                                                                                             : 0.f;
        place(*cell.element, {x + e.pad_[3] - e.side_ + lefts[cell.column] + cell.margin[3], top + cell.margin[0] + down, s.w, s.h});
    }
    return size;
}

void Layout::placeAbsolute(Element& parent, Element& child) {

    const auto& l = child.style_.layout;
    const auto& border = parent.style_.layout.border;
    const Rect in{parent.box_.x + border[3], parent.box_.y + border[0],
                  std::max(0.f, parent.box_.w - border[1] - border[3]), std::max(0.f, parent.box_.h - border[0] - border[2])};

    const auto top = resolve(l.inset[0], child, in.h), right = resolve(l.inset[1], child, in.w);
    const auto bottom = resolve(l.inset[2], child, in.h), left = resolve(l.inset[3], child, in.w);
    std::array<float, 4> m{};
    for (int i = 0; i < 4; ++i) m[i] = resolveOr(l.margin[i], child, in.w, 0.f);
    preparePadding(child, in.w);

    const auto room = [&](const Length& own, std::optional<float> a, std::optional<float> b, float size, float margins, bool horizontal) {
        if (const auto v = resolve(own, child, size)) {
            return Room::exact(horizontal ? clampWidth(*v, child, in.w) : clampHeight(*v, child, in.h));
        }
        const float s = std::max(0.f, size - a.value_or(0.f) - b.value_or(0.f) - margins);
        if (a && b) return Room::exact(horizontal ? clampWidth(s, child, in.w) : clampHeight(s, child, in.h));
        // A height it has not been given is that of what is in it, also where that
        // is more than there is room for: max-height limits it.
        return horizontal ? Room::atMost(s) : Room::free();
    };
    const Room w = room(l.width, left, right, in.w, m[1] + m[3], true);
    const Room h = room(l.height, top, bottom, in.h, m[0] + m[2], false);
    const Size size = measure(child, w, h, in.w, in.h);

    // With both sides given and a size of its own, auto margins centre it.
    const auto position = [](std::optional<float> a, std::optional<float> b, float start, float extent, float s, float before, float after, bool autoA, bool autoB) {
        if (a && b && (autoA || autoB)) {
            const float spare = extent - *a - *b - s;
            return start + *a + (autoA && autoB ? spare * 0.5f : autoA ? spare
                                                                      : before);
        }
        if (a) return start + *a + before;
        if (b) return start + extent - *b - s - after;
        return start + before;
    };
    const float x = position(left, right, in.x, in.w, size.w, m[3], m[1], l.margin[3].isAuto(), l.margin[1].isAuto());
    const float y = position(top, bottom, in.y, in.h, size.h, m[0], m[2], l.margin[0].isAuto(), l.margin[2].isAuto());
    place(child, {x, y, size.w, size.h});
}

void Layout::place(Element& e, const Rect& box) {

    e.box_ = box;
    const bool children = !e.children_.empty();
    const bool text = !children && !e.text_.empty() && e.style_.layout.overflow == Overflow::Scroll;// moves as it is painted
    if (children) content(e, Room::exact(box.w), Room::exact(box.h), true, box.x, box.y);
    else e.content_ = text ? e.measure(std::max(0.f, box.w - e.pad_[1] - e.pad_[3])) : Size{};

    // The content may have become shorter than where it was scrolled to.
    const bool down = e.scroll_ > 0.f && e.scroll_ > e.maxScroll(), across = e.side_ > 0.f && e.side_ > e.maxScrollX();
    if (down || across) {
        if (down) e.scroll_ = e.scrollTarget_ = e.maxScroll();
        if (across) e.side_ = e.sideTarget_ = e.maxScrollX();
        if (children) content(e, Room::exact(box.w), Room::exact(box.h), true, box.x, box.y);
    }
    for (const auto& child : e.children_) {
        if (child->visible_ && child->style_.layout.display != Display::None && child->style_.layout.absolute) placeAbsolute(e, *child);
    }
}
