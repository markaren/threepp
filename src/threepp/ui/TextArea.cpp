
#include "threepp/ui/TextArea.hpp"

#include "threepp/ui/DrawList.hpp"
#include "threepp/ui/FontFace.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr int kTab = 4;

}// namespace

// The text itself, as tall as all of it, which the area scrolls.
class TextArea::Page: public Element {

public:
    explicit Page(TextArea& area): Element("page-of-text"), area_(area) {}

    Size measure(float maxWidth) override {
        const auto& rows = area_.rows(maxWidth);
        return {std::isfinite(maxWidth) ? maxWidth : area_.gutter() + area_.widest_, static_cast<float>(rows.size()) * area_.lineHeight()};
    }

    float minContentWidth() override { return 0.f; }

    void paint(Painter& painter, const Rect& c) override {

        const auto& rows = area_.rows(c.w);
        const auto& l = area_.style().layout;
        const auto& face = area_.font();
        const Rgba& ink = area_.style().looks.color;
        const float line = area_.lineHeight(), gutter = area_.gutter();
        const float ascent = face.ascent(l.fontSize), drop = (line - ascent - face.descent(l.fontSize)) * 0.5f + ascent;

        const Rect seen = painter.clip();
        const auto first = static_cast<size_t>(std::max(0.f, std::floor((seen.y - c.y) / line)));
        const auto last = std::min(rows.size(), static_cast<size_t>(std::max(0.f, std::ceil((seen.bottom() - c.y) / line))));

        if (gutter > 0.f) {
            for (size_t i = first; i < last; ++i) {
                if (i > 0 && rows[i - 1].number == rows[i].number) continue;
                const std::string number = std::to_string(rows[i].number + 1);
                const float w = face.width(number, l.fontSize);
                painter.text(number, c.x + gutter - 12.f - w, c.y + static_cast<float>(i) * line + drop, face, l.fontSize, ink.faded(0.4f));
            }
        }

        painter.pushClip({c.x + gutter, c.y, std::max(0.f, c.w - gutter), std::max(c.h, seen.bottom() - c.y)});
        const float x = c.x + gutter - area_.scrollX_;
        const size_t from = std::min(area_.caret_, area_.mark_), to = std::max(area_.caret_, area_.mark_);
        for (size_t i = first; i < last; ++i) {
            const Row& row = rows[i];
            const float top = c.y + static_cast<float>(i) * line;
            if (static_cast<int>(row.number) == area_.marked_) painter.fill({c.x + gutter, top, c.w, line}, Rgba{0.9f, 0.25f, 0.2f, 0.22f});
            if (from != to && from <= row.end && to >= row.begin) {
                const float a = area_.widthOf(row.begin, std::max(from, row.begin));
                // A selected line break is a little wide.
                const float b = area_.widthOf(row.begin, std::min(to, row.end)) + (to > row.end ? l.fontSize * 0.4f : 0.f);
                if (b > a) painter.fill({x + a, top, b - a, line}, area_.style().looks.borderColor.withAlpha(0.45f));
            }
            // In pieces, between the tabs.
            float at = x;
            for (size_t begin = row.begin; begin < row.end;) {
                const size_t tab = std::min(row.end, area_.text_.find('\t', begin));
                if (tab > begin) at = painter.text(std::string_view(area_.text_).substr(begin, tab - begin), at, top + drop, face, l.fontSize, ink, l.letterSpacing);
                if (tab < row.end) at += area_.advance(U'\t');
                begin = tab + 1;
            }
        }
        if (area_.text_.empty() && !area_.placeholder_.empty()) painter.text(area_.placeholder_, x, c.y + drop, face, l.fontSize, ink.faded(0.45f));
        if (area_.caretShown()) {
            const size_t i = area_.rowOf(area_.caret_);
            painter.fill({std::floor(x + area_.widthOf(rows[i].begin, area_.caret_)), c.y + static_cast<float>(i) * line + 1.f, 1.f, line - 2.f}, ink);
        }
        painter.popClip();
    }

private:
    TextArea& area_;
};

TextArea::TextArea(std::string text, std::string placeholder): TextInput("textarea", std::move(text), std::move(placeholder)) {
    page_ = &add<Page>(*this);
    caret_ = mark_ = 0;// a page is read from its beginning
}

TextArea& TextArea::setCode(bool code) {
    code_ = code;
    setClass("ui-code", code);
    rows_.clear();
    laidOutWidth_ = -1.f;
    markForLayout();
    return *this;
}

Element& TextArea::setText(std::string text) {
    if (text == text_) return *this;
    size_t keep = std::min(caret_, text.size());
    while (keep > 0 && keep < text.size() && (static_cast<unsigned char>(text[keep]) & 0xC0) == 0x80) --keep;
    TextInput::setText(std::move(text));
    select(keep, keep);
    return *this;
}

TextArea& TextArea::bind(Binding<std::string> value) {
    bound_ = std::move(value);
    setText(bound_.read());
    return *this;
}

TextArea& TextArea::onChange(std::function<void(const std::string&)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(text_); });
    return *this;
}

// ---- Lines ------------------------------------------------------------------------------------

float TextArea::lineHeight() const {
    const auto& l = style().layout;
    return std::round(l.lineHeight * l.fontSize);
}

float TextArea::advance(char32_t c) const {
    const auto& l = style().layout;
    if (c == U'\t') return kTab * (font().advance(U' ', l.fontSize) + l.letterSpacing);
    return font().advance(c, l.fontSize) + l.letterSpacing;
}

float TextArea::widthOf(size_t from, size_t to) const {
    float w = 0.f;
    while (from < to) w += advance(nextCodePoint(text_, from));
    return w;
}

float TextArea::gutter() const {
    if (!code_) return 0.f;
    const size_t digits = std::max<size_t>(3, std::to_string(lineCount()).size());
    return static_cast<float>(digits) * font().advance(U'0', style().layout.fontSize) + 18.f;
}

const std::vector<TextArea::Row>& TextArea::rows(float width) const {

    if (width < 0.f) width = laidOutWidth_ >= 0.f ? laidOutWidth_ : std::numeric_limits<float>::infinity();
    const bool sameWidth = code_ || width == laidOutWidth_;
    const float size = style().layout.fontSize;
    if (!rows_.empty() && sameWidth && size == laidOutSize_ && laidOut_ == text_) {
        laidOutWidth_ = width;
        return rows_;
    }
    laidOut_ = text_;
    laidOutWidth_ = width;
    laidOutSize_ = size;
    rows_.clear();
    widest_ = 0.f;

    const float room = code_ ? std::numeric_limits<float>::infinity() : width;
    size_t number = 0;
    for (size_t begin = 0;;) {
        const size_t end = std::min(text_.size(), text_.find('\n', begin));
        size_t from = begin, gap = begin;// after the last space it could be broken at
        float w = 0.f, wGap = 0.f;
        for (size_t i = begin; i < end;) {
            size_t after = i;
            const char32_t c = nextCodePoint(text_, after);
            const float a = advance(c);
            if (w + a > room && c != U' ' && i > from) {
                const size_t at = gap > from ? gap : i;
                rows_.push_back({from, at, number});
                w = gap > from ? w - wGap : 0.f;
                from = gap = at;
                wGap = 0.f;
            }
            w += a;
            i = after;
            if (c == U' ' || c == U'\t') {
                gap = i;
                wGap = w;
            }
            widest_ = std::max(widest_, w);
        }
        rows_.push_back({from, end, number});
        if (end >= text_.size()) break;
        begin = end + 1;
        ++number;
    }
    return rows_;
}

size_t TextArea::rowOf(size_t index) const {
    const auto& all = rows();
    // The last that begins at or before it.
    const auto it = std::ranges::upper_bound(all, index, {}, &Row::begin);
    return it == all.begin() ? 0 : static_cast<size_t>(it - all.begin()) - 1;
}

size_t TextArea::indexIn(const Row& row, float x) const {
    float at = 0.f;
    for (size_t i = row.begin; i < row.end;) {
        size_t after = i;
        const float w = advance(nextCodePoint(text_, after));
        if (x < at + w * 0.5f) return i;
        at += w;
        i = after;
    }
    // The end of a broken line is the beginning of the next; stay on this one.
    const auto& all = rows();
    const bool broken = &row != &all.back() && (&row)[1].begin == row.end && row.end > row.begin;
    return broken ? previous(row.end, false) : row.end;
}

size_t TextArea::indexAt(const Vector2& position) const {
    const auto& all = rows();
    const Rect page = page_->bounds();
    const float row = std::clamp(std::floor((position.y - page.y) / lineHeight()), 0.f, static_cast<float>(all.size() - 1));
    return indexIn(all[static_cast<size_t>(row)], position.x - page.x - gutter() + scrollX_);
}

size_t TextArea::lineBegin(size_t index) const {
    const Row& row = rows()[rowOf(index)];
    if (!code_) return row.begin;
    // In a program, first to where the line's text begins.
    size_t text = row.begin;
    while (text < row.end && (text_[text] == ' ' || text_[text] == '\t')) ++text;
    return index == text ? row.begin : text;
}

size_t TextArea::lineEnd(size_t index) const {
    const auto& all = rows();
    const size_t i = rowOf(index);
    const bool broken = i + 1 < all.size() && all[i + 1].begin == all[i].end && all[i].end > all[i].begin;
    return broken ? previous(all[i].end, false) : all[i].end;
}

size_t TextArea::line() const { return static_cast<size_t>(std::count(text_.begin(), text_.begin() + static_cast<std::ptrdiff_t>(caret_), '\n')); }

size_t TextArea::column() const {
    const size_t begin = caret_ == 0 ? 0 : text_.rfind('\n', caret_ - 1) + 1;// npos + 1 is 0
    size_t n = 0;
    for (size_t i = begin; i < caret_; ++n) nextCodePoint(text_, i);
    return n;
}

size_t TextArea::lineCount() const { return static_cast<size_t>(std::ranges::count(text_, '\n')) + 1; }

void TextArea::goToLine(size_t line) {
    size_t at = 0;
    for (; line > 0; --line) {
        const size_t end = text_.find('\n', at);
        if (end == std::string::npos) break;
        at = end + 1;
    }
    select(at, at);
}

void TextArea::setMarkedLine(int line) {
    if (line == marked_) return;
    marked_ = line;
    markForPaint();
}

// ---- Editing ---------------------------------------------------------------------------------

std::string TextArea::accepted(const std::string& text) const {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '\r') {
            if (i + 1 >= text.size() || text[i + 1] != '\n') out += '\n';
        } else if (c == '\n' || c == '\t' || static_cast<unsigned char>(c) >= 0x20) {
            out += c;
        }
    }
    return out;
}

void TextArea::caretMoved() {
    reveal_ = true;
    goal_ = -1.f;
    // The number of lines may be another one.
    if (laidOut_ != text_) markForLayout();
}

void TextArea::moveRows(int by, bool select) {
    const auto& all = rows();
    const auto here = static_cast<int>(rowOf(caret_));
    const float goal = goal_ >= 0.f ? goal_ : widthOf(all[here].begin, caret_);
    const int to = here + by;
    const size_t index = to < 0 ? 0 : to >= static_cast<int>(all.size()) ? text_.size()
                                                                         : indexIn(all[to], goal);
    moveTo(index, select);
    goal_ = goal;
}

void TextArea::newLine() {
    const size_t from = std::min(caret_, mark_), to = std::max(caret_, mark_);
    std::string what = "\n";
    if (code_) {
        const size_t begin = from == 0 ? 0 : text_.rfind('\n', from - 1) + 1;
        size_t text = begin;
        while (text < from && (text_[text] == ' ' || text_[text] == '\t')) ++text;
        what += text_.substr(begin, text - begin);
        // Into what the line opens.
        size_t last = from;
        while (last > text && text_[last - 1] == ' ') --last;
        if (last > text && (text_[last - 1] == ':' || text_[last - 1] == '{')) what += std::string(kTab, ' ');
    }
    replace(from, to, what);
}

void TextArea::indent(bool out) {

    const size_t from = std::min(caret_, mark_), to = std::max(caret_, mark_);
    if (!out && text_.find('\n', from) >= to) {
        // Within a line: up to the next stop.
        const size_t begin = from == 0 ? 0 : text_.rfind('\n', from - 1) + 1;
        replace(from, to, std::string(static_cast<size_t>(kTab) - (from - begin) % kTab, ' '));
        return;
    }
    const size_t begin = from == 0 ? 0 : text_.rfind('\n', from - 1) + 1;
    // A selection that ends at the start of a line leaves that line alone.
    const size_t last = to > from && text_[to - 1] == '\n' ? to - 1 : to;
    const size_t end = std::min(text_.size(), text_.find('\n', last));
    std::string lines;
    for (size_t at = begin;;) {
        const size_t stop = std::min(end, text_.find('\n', at));
        if (!out) {
            if (stop > at) lines += std::string(kTab, ' ');
        } else {
            for (int n = 0; n < kTab && at < stop && (text_[at] == ' ' || (n == 0 && text_[at] == '\t')); ++n) {
                if (text_[at++] == '\t') break;
            }
        }
        lines += text_.substr(at, stop - at);
        if (stop >= end) break;
        lines += '\n';
        at = stop + 1;
    }
    if (lines == text_.substr(begin, end - begin)) return;
    const size_t before = end - begin;
    replace(begin, end, lines);
    if (from != to) select(begin, begin + lines.size());
    else {
        const size_t at = from + lines.size() >= before + begin ? from + lines.size() - before : begin;
        select(at, at);
    }
}

void TextArea::handle(InputEvent& event) {

    if (event.type == InputEvent::Type::Wheel && code_) {
        const float across = event.delta.x != 0.f ? event.delta.x : 0.f;
        if (across != 0.f) {
            const float room = page_->bounds().w - gutter();
            scrollX_ = std::clamp(scrollX_ - across * 40.f, 0.f, std::max(0.f, widest_ + 8.f - room));
            markForPaint();
        }
        return;
    }
    if (event.type == InputEvent::Type::KeyDown) {
        const bool shift = (event.mods & InputEvent::Shift) != 0;
        event.handled = true;
        switch (event.key) {
            case Key::UP: moveRows(-1, shift); return;
            case Key::DOWN: moveRows(1, shift); return;
            case Key::PAGE_UP:
            case Key::PAGE_DOWN: {
                const int page = std::max(1, static_cast<int>(contentBox().h / lineHeight()) - 1);
                moveRows(event.key == Key::PAGE_UP ? -page : page, shift);
                return;
            }
            case Key::ENTER: newLine(); return;
            case Key::TAB:
                if (code_ && !readOnly_) {
                    indent(shift);
                    return;
                }
                break;
            default: break;
        }
        event.handled = false;
    }
    TextInput::handle(event);
}

void TextArea::update(float dt) {

    TextInput::update(dt);
    if (!reveal_) return;
    reveal_ = false;
    const Rect box = contentBox();
    if (box.h < 1.f) return;
    const auto& all = rows();
    const size_t i = rowOf(caret_);
    const float line = lineHeight(), top = static_cast<float>(i) * line;
    if (top < scrollOffset()) scrollTo(top);
    else if (top + line > scrollOffset() + box.h) scrollTo(top + line - box.h);
    if (code_) {
        const float x = widthOf(all[i].begin, caret_), room = box.w - gutter();
        scrollX_ = std::clamp(scrollX_, std::max(0.f, x - room + 12.f), std::max(0.f, x - 8.f));
        markForPaint();
    } else {
        scrollX_ = 0.f;
    }
}
