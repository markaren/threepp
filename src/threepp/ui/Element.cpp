
#include "threepp/ui/Element.hpp"

#include "threepp/ui/Document.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <utility>

using namespace threepp;
using namespace threepp::ui;

namespace {

    std::vector<std::string_view> words(std::string_view names) {
        std::vector<std::string_view> out;
        size_t i = 0;
        while (i < names.size()) {
            while (i < names.size() && names[i] == ' ') ++i;
            const size_t begin = i;
            while (i < names.size() && names[i] != ' ') ++i;
            if (i > begin) out.push_back(names.substr(begin, i - begin));
        }
        return out;
    }

    // Replaces var(--name) and var(--name, fallback).
    std::string substitute(const std::string& value, const std::map<std::string, std::string, std::less<>>* variables, int depth = 0) {
        const auto at = value.find("var(");
        if (at == std::string::npos || depth > 16) return value;
        int open = 1;
        size_t end = at + 4;
        for (; end < value.size() && open > 0; ++end) {
            if (value[end] == '(') ++open;
            else if (value[end] == ')') --open;
        }
        if (open > 0) return value;
        const std::string inner = value.substr(at + 4, end - at - 5);
        const auto comma = inner.find(',');
        const std::string name = utils::trim(inner.substr(0, comma));
        std::string by;
        if (variables) {
            if (const auto it = variables->find(name); it != variables->end()) by = it->second;
        }
        if (by.empty() && comma != std::string::npos) by = utils::trim(inner.substr(comma + 1));
        return substitute(value.substr(0, at) + by + value.substr(end), variables, depth + 1);
    }

    // Whether two of "border-left", "border-color" and "border-left-color" set one thing.
    bool bordersOverlap(std::string_view a, std::string_view b) {
        if (a.ends_with("radius") || b.ends_with("radius")) return a.ends_with("radius") && b.ends_with("radius");
        const auto split = [](std::string_view border) {
            border.remove_prefix(7);
            for (const std::string_view side : {"top", "right", "bottom", "left"}) {
                if (!border.starts_with(side)) continue;
                border.remove_prefix(std::min(side.size() + 1, border.size()));
                return std::pair(side, border);
            }
            return std::pair(std::string_view(), border);
        };
        const auto meet = [](std::string_view x, std::string_view y) { return x.empty() || y.empty() || x == y; };
        const auto [sideA, whatA] = split(a);
        const auto [sideB, whatB] = split(b);
        return meet(sideA, sideB) && meet(whatA, whatB);
    }

    // Whether two properties can say the same thing: "padding" and "padding-left".
    bool overlap(std::string_view a, std::string_view b) {
        const auto holds = [](std::string_view all, std::string_view one) {
            if (all == "inset") return one == "top" || one == "right" || one == "bottom" || one == "left";
            if (all == "gap") return one == "row-gap" || one == "column-gap";
            return one.size() > all.size() && one[all.size()] == '-' && one.starts_with(all);
        };
        return holds(a, b) || holds(b, a) || (a.starts_with("border-") && b.starts_with("border-") && bordersOverlap(a, b));
    }

    std::string upper(const std::string& text) {
        std::string out = text;
        for (size_t i = 0; i < out.size(); ++i) {
            const auto c = static_cast<unsigned char>(out[i]);
            if (c >= 'a' && c <= 'z') out[i] = static_cast<char>(c - 32);
            // Latin-1's lower case (à to þ, but for the division sign) is the
            // upper one plus 32, in the second byte.
            else if (c == 0xC3 && i + 1 < out.size()) {
                const auto d = static_cast<unsigned char>(out[i + 1]);
                if (d >= 0xA0 && d <= 0xBE && d != 0xB7) out[i + 1] = static_cast<char>(d - 32);
                ++i;
            }
        }
        return out;
    }

}// namespace

Element::Element(std::string type): type_(std::move(type)) {}

Element::~Element() {
    for (const auto& child : children_) {
        child->parent_ = nullptr;
        child->attach(nullptr);
    }
}

// ---- Tree ----------------------------------------------------------------------

Element& Element::append(std::shared_ptr<Element> child) {
    insert(children_.size(), std::move(child));
    return *this;
}

void Element::insert(size_t index, std::shared_ptr<Element> child) {

    for (const Element* e = this; e; e = e->parent_) {
        if (e == child.get()) return;// an element cannot hold itself
    }
    child->remove();
    child->parent_ = this;
    child->attach(document_);
    children_.insert(children_.begin() + static_cast<std::ptrdiff_t>(std::min(index, children_.size())), std::move(child));
    // All of them: which is the first and the last child may have changed.
    for (const auto& c : children_) c->markForStyle();
    markForLayout();
}

void Element::remove() {

    if (document_) document_->endEditIn(*this);// its ancestors still hear of it
    if (!parent_) return;
    Element* from = parent_;
    const auto it = std::ranges::find_if(from->children_, [this](const auto& c) { return c.get() == this; });
    if (it == from->children_.end()) return;
    const auto keep = *it;
    from->children_.erase(it);
    parent_ = nullptr;
    attach(nullptr);
    for (const auto& c : from->children_) c->markForStyle();
    from->markForLayout();
}

void Element::clear() {
    if (document_ && !children_.empty()) document_->endEditIn(*this);
    const auto gone = std::move(children_);
    children_.clear();
    for (const auto& child : gone) {
        child->parent_ = nullptr;
        child->attach(nullptr);
    }
    markForLayout();
}

void Element::attach(Document* document) {
    document_ = document;
    styled_ = false;
    styleDirty_ = true;
    // It keeps the focus while it is moved; Document::update takes it from what is gone.
    if (!document) flags_ &= ~(Hover | Active);
    for (const auto& child : children_) child->attach(document);
}

Element* Element::find(std::string_view id) const {
    for (const auto& child : children_) {
        if (child->id_ == id) return child.get();
        if (auto* found = child->find(id)) return found;
    }
    return nullptr;
}

// ---- What a stylesheet sees ------------------------------------------------------

Element& Element::setId(std::string id) {
    id_ = std::move(id);
    markForStyle();
    return *this;
}

Element& Element::addClass(std::string_view names) {
    for (const auto name : words(names)) setClass(name, true);
    return *this;
}

Element& Element::removeClass(std::string_view names) {
    for (const auto name : words(names)) setClass(name, false);
    return *this;
}

Element& Element::setClass(std::string_view name, bool on) {
    const auto it = std::ranges::find(classes_, name);
    if (on == (it != classes_.end())) return *this;
    if (on) classes_.emplace_back(name);
    else classes_.erase(it);
    markForStyle();
    return *this;
}

bool Element::hasClass(std::string_view name) const {
    return std::ranges::find(classes_, name) != classes_.end();
}

unsigned int Element::states() const {
    unsigned int s = flags_;
    if (disabled()) s |= Disabled;
    if (parent_ && !parent_->children_.empty()) {
        if (parent_->children_.front().get() == this) s |= FirstChild;
        if (parent_->children_.back().get() == this) s |= LastChild;
    }
    return s;
}

void Element::setFlag(unsigned int state, bool on) {
    const unsigned int flags = on ? flags_ | state : flags_ & ~state;
    if (flags == flags_) return;
    flags_ = flags;
    markForStyle();
}

void Element::setChecked(bool checked) { setFlag(Checked, checked); }

Element& Element::setStyle(std::string_view css) {
    for (auto& d : parseDeclarations(css)) setStyle(d.property, d.value);
    return *this;
}

Element& Element::setStyle(const std::string& property, const std::string& value) {
    const auto it = std::ranges::find_if(inline_, [&](const Declaration& d) { return d.property == property; });
    if (it != inline_.end()) {
        // To the end: of two that overlap, the later one counts.
        const bool last = std::none_of(it + 1, inline_.end(), [&](const Declaration& d) { return overlap(d.property, property); });
        if (it->value == value && last) return *this;
        inline_.erase(it);
    } else if (value.empty()) {
        return *this;
    }
    if (!value.empty()) inline_.push_back({property, value});
    markForStyle();
    return *this;
}

std::string Element::ownStyle(std::string_view property) const {
    const auto it = std::ranges::find_if(inline_, [&](const Declaration& d) { return d.property == property; });
    return it == inline_.end() ? std::string() : it->value;
}

// ---- Content and state -------------------------------------------------------------

Element& Element::setText(std::string text) {
    if (text == text_) return *this;
    text_ = std::move(text);
    markForLayout();
    return *this;
}

Element& Element::setVisible(bool visible) {
    if (visible == visible_) return *this;
    visible_ = visible;
    markForLayout();
    return *this;
}

Element& Element::setDisabled(bool disabled) {
    setFlag(Disabled, disabled);
    return *this;
}

bool Element::disabled() const {
    for (const Element* e = this; e; e = e->parent_) {
        if (e->flags_ & Disabled) return true;
    }
    return false;
}

Element& Element::setTooltip(std::string text) {
    tooltip_ = std::move(text);
    return *this;
}

Element& Element::setFocusable(bool focusable) {
    focusable_ = focusable;
    return *this;
}

void Element::focus() {
    if (document_) document_->focus(this, true);
}

void Element::blur() {
    if (document_ && document_->focused() == this) document_->focus(nullptr);
}

// ---- Events ------------------------------------------------------------------------

int Element::on(InputEvent::Type type, Handler handler) {
    listeners_.push_back({nextListener_, type, std::move(handler)});
    return nextListener_++;
}

void Element::off(int id) {
    std::erase_if(listeners_, [id](const Listener& l) { return l.id == id; });
}

Element& Element::onClick(std::function<void()> handler) {
    on(InputEvent::Type::Click, [handler = std::move(handler)](InputEvent&) { handler(); });
    return *this;
}

Element& Element::onChange(std::function<void()> handler) {
    on(InputEvent::Type::Change, [handler = std::move(handler)](InputEvent&) { handler(); });
    return *this;
}

void Element::send(InputEvent& event) {

    event.target = this;
    const bool bubbles = event.type != InputEvent::Type::PointerEnter && event.type != InputEvent::Type::PointerLeave;

    // A handler may take any of these out of the tree, or destroy them.
    std::vector<std::shared_ptr<Element>> path;
    for (Element* e = this; e; e = bubbles ? e->parent_ : nullptr) path.push_back(e->shared_from_this());

    for (const auto& e : path) {
        e->handle(event);
        const auto listeners = e->listeners_;
        for (const auto& l : listeners) {
            if (l.type != event.type) continue;
            if (std::ranges::any_of(e->listeners_, [&](const Listener& live) { return live.id == l.id; })) l.handler(event);
        }
        if (event.stopped) return;
    }
}

void Element::beginEdit() {
    if (document_) document_->beginEdit(*this);
}

void Element::endEdit() {
    if (document_) document_->endEditIn(*this);
}

Element& Element::onEdit(std::function<void()> begin, std::function<void()> end) {
    on(InputEvent::Type::EditBegin, [begin = std::move(begin)](InputEvent&) { if (begin) begin(); });
    on(InputEvent::Type::EditEnd, [end = std::move(end)](InputEvent&) { if (end) end(); });
    return *this;
}

Element& Element::setContextMenu(std::function<void(Menu&)> fill) {
    if (contextMenu_) off(contextMenu_);
    contextMenu_ = on(InputEvent::Type::PointerUp, [this, fill = std::move(fill)](InputEvent& event) {
        if (event.button != 1 || event.handled || !document_ || !bounds().contains(event.position)) return;
        event.handled = true;// the innermost has it
        document_->openMenu(fill, event.position);
    });
    return *this;
}

Element& Element::setDraggable(std::function<std::optional<DragData>()> data) {
    if (!dragging_) dragging_ = std::make_unique<Dragging>();
    dragging_->data = std::move(data);
    return *this;
}

Element& Element::onDrop(std::string kind, std::function<void(const DragData&)> drop, std::function<bool(const DragData&)> accepts) {
    if (!dragging_) dragging_ = std::make_unique<Dragging>();
    dragging_->targets.push_back({std::move(kind), std::move(drop), std::move(accepts)});
    return *this;
}

void Element::changed() {
    InputEvent event{InputEvent::Type::Change};
    send(event);
}

void Element::handle(InputEvent&) {}

void Element::update(float) {}

bool Element::stopsPointer() const {
    switch (style_.pointerEvents) {
        case PointerEvents::None: return false;
        case PointerEvents::All: return true;
        case PointerEvents::Auto: break;
    }
    if (focusable_ || dragging_ || !tooltip_.empty()) return true;
    const auto& looks = style_.looks;
    if (looks.background.a > 0.f || (style_.gradient && looks.background2.a > 0.f)) return true;
    for (int i = 0; i < 4; ++i) {
        if (style_.layout.border[i] > 0.f && looks.border(i).a > 0.f) return true;
    }
    if (style_.layout.overflow == Overflow::Scroll && (maxScroll() > 0.f || maxScrollX() > 0.f)) return true;
    return std::ranges::any_of(listeners_, [](const Listener& l) {
        return l.type <= InputEvent::Type::Wheel;// the pointer's
    });
}

// ---- Geometry ------------------------------------------------------------------------

Vector2 Element::translation() const {

    Vector2 t;
    const auto resolve = [&](const Length& l, float own) {
        switch (l.unit) {
            case Length::Percent: return l.value * own / 100.f;
            case Length::Em: return l.value * style_.layout.fontSize;
            case Length::Rem: return l.value * (document_ ? document_->root().style_.layout.fontSize : 14.f);
            case Length::Vw: return document_ ? l.value * document_->size().w / 100.f : 0.f;
            case Length::Vh: return document_ ? l.value * document_->size().h / 100.f : 0.f;
            case Length::Auto: return 0.f;
            default: return l.value;
        }
    };
    t.x = resolve(shown_.translate[0], box_.w);
    t.y = resolve(shown_.translate[1], box_.h);
    if (anchored_) {
        t.x += anchorAt_.x - box_.x - box_.w * 0.5f;
        t.y += anchorAt_.y - box_.y - box_.h * 0.5f;
    }
    if (document_) {
        // By whole pixels, so that text and the box under it move as one.
        const float s = document_->scale();
        t.x = std::round(t.x * s) / s;
        t.y = std::round(t.y * s) / s;
    }
    return t;
}

Rect Element::bounds() const {
    Rect r = box_;
    for (const Element* e = this; e; e = e->parent_) {
        const Vector2 t = e->translation();
        r.x += t.x;
        r.y += t.y;
    }
    return r;
}

Rect Element::contentBox() const {
    const Rect b = bounds();
    return {b.x + pad_[3], b.y + pad_[0], std::max(0.f, b.w - pad_[1] - pad_[3]), std::max(0.f, b.h - pad_[0] - pad_[2])};
}

float Element::maxScroll() const {
    return std::max(0.f, content_.h + pad_[0] + pad_[2] - box_.h);
}

float Element::maxScrollX() const {
    return style_.layout.sideways ? std::max(0.f, content_.w + pad_[1] + pad_[3] - box_.w) : 0.f;
}

void Element::scrollToX(float offset, bool smooth) {
    sideTarget_ = std::clamp(offset, 0.f, maxScrollX());
    if (smooth || side_ == sideTarget_) return;
    side_ = sideTarget_;
    markForLayout();
}

void Element::scrollTo(float offset, bool smooth) {
    scrollTarget_ = std::clamp(offset, 0.f, maxScroll());
    if (smooth || scroll_ == scrollTarget_) return;
    scroll_ = scrollTarget_;
    markForLayout();
}

void Element::scrollIntoView() {
    // Where to, along one way, for what lies from `low` to `high` in what is scrolled.
    const auto nearest = [](float low, float high, float offset, float room) {
        const bool before = low < offset, after = high > offset + room;
        if (before == after) return offset;// all of it is seen, or all that is seen is of it
        // The shorter way, and of what is too large the nearer end.
        return before == (high - low <= room) ? low : high - room;
    };
    bool down = false, across = false;
    for (Element* up = parent_; up && !(down && across); up = up->parent_) {
        if (up->style_.layout.overflow != Overflow::Scroll) continue;
        if (!down) {
            const float top = box_.y - up->box_.y - up->pad_[0] + up->scroll_;
            if (const float to = nearest(top, top + box_.h, up->scroll_, up->box_.h - up->pad_[0] - up->pad_[2]); to != up->scroll_) up->scrollTo(to);
            down = true;
        }
        if (!across && up->style_.layout.sideways) {
            const float left = box_.x - up->box_.x - up->pad_[3] + up->side_;
            if (const float to = nearest(left, left + box_.w, up->side_, up->box_.w - up->pad_[1] - up->pad_[3]); to != up->side_) up->scrollToX(to);
            across = true;
        }
    }
}

Rect Element::scrollThumb(const Rect& box) const {
    const float range = maxScroll();
    if (style_.layout.overflow != Overflow::Scroll || range <= 0.5f) return {};
    constexpr float kWidth = 5.f, kMargin = 3.f;
    const float track = box.h - stuck_ - 2.f * kMargin;
    const float length = std::min(track, std::max(20.f, track * box.h / (box.h + range)));
    return {box.right() - kWidth - kMargin, box.y + stuck_ + kMargin + (track - length) * scroll_ / range, kWidth, length};
}

Rect Element::scrollThumbX(const Rect& box) const {
    const float range = maxScrollX();
    if (style_.layout.overflow != Overflow::Scroll || range <= 0.5f) return {};
    constexpr float kWidth = 5.f, kMargin = 3.f;
    const float track = box.w - 2.f * kMargin - (maxScroll() > 0.5f ? kWidth + kMargin : 0.f);// the corner is the other one's
    const float length = std::min(track, std::max(20.f, track * box.w / (box.w + range)));
    return {box.x + kMargin + (track - length) * side_ / range, box.bottom() - kWidth - kMargin, length, kWidth};
}

// ---- Invalidation ------------------------------------------------------------------------

void Element::markForPaint() {
    if (document_) document_->paintDirty_ = true;
}

void Element::markForLayout() {
    if (document_) document_->layoutDirty_ = true;
}

void Element::markForStyle() {
    styleDirty_ = true;
    for (Element* e = parent_; e && !e->styleDirtyBelow_; e = e->parent_) e->styleDirtyBelow_ = true;
}

// ---- Style --------------------------------------------------------------------------------

void Element::restyle(const ComputedStyle& parent) {

    ComputedStyle next;
    next.looks.color = parent.looks.color;
    next.layout.fontSize = parent.layout.fontSize;
    next.layout.bold = parent.layout.bold;
    next.layout.fontFamily = parent.layout.fontFamily;
    next.layout.lineHeight = parent.layout.lineHeight;
    next.layout.linePixels = parent.layout.linePixels;
    next.layout.letterSpacing = parent.layout.letterSpacing;
    next.layout.noWrap = parent.layout.noWrap;
    next.layout.uppercase = parent.layout.uppercase;
    next.layout.textAlign = parent.layout.textAlign;
    next.cursor = parent.cursor;
    if (parent.pointerEvents == PointerEvents::None) next.pointerEvents = PointerEvents::None;
    next.variables = parent.variables;

    std::vector<const Declaration*> cascade;
    std::vector<StyleSheet::Match> matches;
    const auto collect = [&](const StyleSheet& sheet) {
        matches.clear();
        sheet.collect(*this, matches);
        std::ranges::sort(matches, [](const auto& a, const auto& b) {
            return a.specificity != b.specificity ? a.specificity < b.specificity : a.order < b.order;
        });
        for (const auto& m : matches) {
            for (const auto& d : *m.declarations) cascade.push_back(&d);
        }
    };
    collect(defaultStyleSheet());
    if (document_) {
        for (const auto& sheet : document_->sheets_) collect(sheet);
    }
    for (const auto& d : inline_) cascade.push_back(&d);

    const auto isVariable = [](const Declaration& d) { return d.property.starts_with("--"); };
    if (std::ranges::any_of(cascade, [&](const Declaration* d) { return isVariable(*d); })) {
        auto variables = next.variables ? std::make_shared<std::map<std::string, std::string, std::less<>>>(*next.variables)
                                        : std::make_shared<std::map<std::string, std::string, std::less<>>>();
        for (const auto* d : cascade) {
            if (isVariable(*d)) (*variables)[d->property] = d->value;
        }
        for (const auto* d : cascade) {
            if (isVariable(*d)) (*variables)[d->property] = substitute((*variables)[d->property], variables.get());
        }
        next.variables = std::move(variables);
    }

    const float rootFontSize = document_ ? document_->root().style_.layout.fontSize : 14.f;
    // What the others refer to, with em and currentColor, comes first.
    const auto isBasic = [](const Declaration& d) { return d.property == "font-size" || d.property == "color"; };
    for (const bool basic : {true, false}) {
        for (const auto* d : cascade) {
            if (isVariable(*d) || isBasic(*d) != basic) continue;
            if (d->value.find("var(") == std::string::npos) applyDeclaration(next, parent, rootFontSize, d->property, d->value);
            else applyDeclaration(next, parent, rootFontSize, d->property, substitute(d->value, next.variables.get()));
        }
        if (basic) next.looks.borderColor = next.looks.color;
    }
    if (next.layout.sideways && next.layout.overflow == Overflow::Visible) next.layout.overflow = Overflow::Scroll;// as in CSS
    if (next.layout.linePixels > 0.f) next.layout.lineHeight = next.layout.linePixels / next.layout.fontSize;

    if (next.layout != style_.layout || !styled_) markForLayout();
    if (!styled_ || next.transition <= 0.f) {
        if (next.looks != shown_) markForPaint();
        shown_ = next.looks;
        transitionTime_ = -1.f;
    } else if (next.looks != style_.looks) {
        from_ = shown_;
        transitionTime_ = 0.f;
        markForPaint();
    }
    if (next.radii != style_.radii || next.gradient != style_.gradient || next.gradientAngle != style_.gradientAngle || next.zIndex != style_.zIndex) markForPaint();
    style_ = std::move(next);
    styled_ = true;
    if (document_) ++document_->counting_.styled;
}

void Element::computeStyle(const ComputedStyle& parent, bool force) {

    const bool all = force || styleDirty_;
    if (!all && !styleDirtyBelow_) return;
    styleDirty_ = styleDirtyBelow_ = false;
    if (all) restyle(parent);
    for (const auto& child : children_) child->computeStyle(style_, all);
}

void Element::advance(float dt) {

    update(dt);

    if (transitionTime_ >= 0.f) {
        transitionTime_ += dt;
        const float t = style_.transition > 0.f ? std::min(1.f, transitionTime_ / style_.transition) : 1.f;
        // Ease out: quick to answer, soft to settle.
        shown_ = t < 1.f ? from_.mix(style_.looks, 1.f - (1.f - t) * (1.f - t)) : style_.looks;
        if (t >= 1.f) transitionTime_ = -1.f;
        markForPaint();
    }

    for (const auto& [at, target] : {std::pair<float&, float&>{scroll_, scrollTarget_}, std::pair<float&, float&>{side_, sideTarget_}}) {
        if (at == target) continue;
        const float step = (target - at) * (1.f - std::exp(-dt * 22.f));
        at = std::abs(target - at - step) < 0.5f ? target : at + step;
        markForLayout();
    }

    // By index: an update may add to the tree.
    for (size_t i = 0; i < children_.size(); ++i) {
        const auto child = children_[i];
        if (child->visible_) child->advance(dt);
    }
}

// ---- Drawing ------------------------------------------------------------------------------

const FontFace& Element::font() const {
    const auto& l = style_.layout;
    if (document_) return document_->face(l.fontFamily, l.bold);
    return l.bold ? *FontFace::defaultBold() : *FontFace::defaultRegular();
}

std::string Element::shownText() const {
    return style_.layout.uppercase ? upper(text_) : text_;
}

Size Element::measure(float maxWidth) {

    if (text_.empty()) return {};
    const auto& l = style_.layout;
    const std::string text = shownText();
    float w = 0.f;
    const auto lines = breakLines(text, font(), l.fontSize, l.letterSpacing, l.noWrap ? std::numeric_limits<float>::infinity() : maxWidth);
    for (const auto& line : lines) w = std::max(w, line.width);
    return {w, static_cast<float>(lines.size()) * l.lineHeight * l.fontSize};
}

float Element::minContentWidth() {
    if (text_.empty()) return 0.f;
    const auto& l = style_.layout;
    if (l.noWrap) return measure(std::numeric_limits<float>::infinity()).w;
    return widestWord(shownText(), font(), l.fontSize, l.letterSpacing);
}

void Element::paintText(Painter& painter, const Rect& box, const Rgba& color) {

    const auto& l = style_.layout;
    const auto& face = font();
    const std::string text = shownText();
    cut_ = false;
    const auto lines = breakLines(text, face, l.fontSize, l.letterSpacing, l.noWrap ? std::numeric_limits<float>::infinity() : box.w);
    const float lineHeight = l.lineHeight * l.fontSize;
    const float height = static_cast<float>(lines.size()) * lineHeight;
    const float ascent = face.ascent(l.fontSize), descent = face.descent(l.fontSize);

    float y = box.y;
    TextAlign align = l.textAlign;
    if (l.display == Display::Flex) {
        // Text in a flex box is an item of its own, placed as one.
        const bool row = l.direction == Direction::Row || l.direction == Direction::RowReverse;
        const bool middle = row ? l.alignItems == Align::Center : l.justify == Justify::Center;
        const bool bottom = row ? l.alignItems == Align::End : l.justify == Justify::End;
        if (middle) y += (box.h - height) * 0.5f;
        else if (bottom) y += box.h - height;
        if (row ? l.justify == Justify::Center : l.alignItems == Align::Center) align = TextAlign::Center;
        else if (row ? l.justify == Justify::End : l.alignItems == Align::End) align = TextAlign::Right;
    }

    for (const auto& line : lines) {
        std::string_view part = std::string_view(text).substr(line.begin, line.end - line.begin);
        float width = line.width;
        std::string shortened;
        if (l.ellipsis && width > box.w + 0.5f) {
            const float dots = face.advance(U'\u2026', l.fontSize) + l.letterSpacing;
            size_t end = 0;
            width = dots;
            for (size_t pos = 0; pos < part.size();) {
                width += face.advance(nextCodePoint(part, pos), l.fontSize) + l.letterSpacing;
                if (width > box.w) break;
                end = pos;
            }
            shortened = std::string(part.substr(0, end)) + "\xE2\x80\xA6";
            part = shortened;
            cut_ = true;
            width = std::min(width, box.w);
        }
        float x = box.x;
        if (align == TextAlign::Center) x += (box.w - width) * 0.5f;
        else if (align == TextAlign::Right) x += box.w - width;
        painter.text(part, x, y + (lineHeight - ascent - descent) * 0.5f + ascent, face, l.fontSize, color, l.letterSpacing);
        y += lineHeight;
    }
}

void Element::paint(Painter& painter, const Rect& content) {
    if (children_.empty() && !text_.empty()) paintText(painter, content, shown_.color);
}

std::vector<Element*> Element::paintOrder() const {
    std::vector<Element*> order;
    order.reserve(children_.size());
    bool layered = false;
    for (const auto& child : children_) {
        if (!child->visible_ || child->anchorHidden_ || child->style_.layout.display == Display::None) continue;
        order.push_back(child.get());
        layered |= child->style_.zIndex != 0 || child->anchored_;
    }
    // What is anchored to the scene is seen past the interface, so at the same
    // z-index it goes behind it, whichever was added first.
    if (layered) std::ranges::stable_sort(order, [](const Element* a, const Element* b) {
        if (a->style_.zIndex != b->style_.zIndex) return a->style_.zIndex < b->style_.zIndex;
        return a->anchored_ && !b->anchored_;
    });
    return order;
}

void Element::paintTree(Painter& painter, const Vector2& outer) {

    if (shown_.opacity <= 0.f) return;
    if (shown_.opacity < 1.f) painter.pushOpacity(shown_.opacity);

    const Vector2 shift = outer + translation();
    const Rect box{box_.x + shift.x, box_.y + shift.y, box_.w, box_.h};
    const auto& border = style_.layout.border;

    painter.shadow(box, style_.radii, shown_.shadow.x, shown_.shadow.y, shown_.shadow.blur, shown_.shadow.spread, shown_.shadow.color);

    BoxPaint paint;
    paint.fill = shown_.background;
    if (style_.gradient) {
        paint.fill2 = shown_.background2;
        paint.angle = style_.gradientAngle;
    }
    paint.radii = style_.radii;
    const std::array<Rgba, 4> ink{shown_.border(0), shown_.border(1), shown_.border(2), shown_.border(3)};
    const bool allRound = std::ranges::all_of(border, [&](float b) { return b == border[0]; }) && std::ranges::all_of(ink, [&](const Rgba& c) { return c == ink[0]; });
    if (allRound) {
        paint.border = ink[0];
        paint.borderWidth = border[0];
    }
    painter.box(box, paint);
    if (!allRound) {
        if (border[0] > 0.f) painter.fill({box.x, box.y, box.w, border[0]}, ink[0]);
        if (border[2] > 0.f) painter.fill({box.x, box.bottom() - border[2], box.w, border[2]}, ink[2]);
        if (border[3] > 0.f) painter.fill({box.x, box.y, border[3], box.h}, ink[3]);
        if (border[1] > 0.f) painter.fill({box.right() - border[1], box.y, border[1], box.h}, ink[1]);
    }

    const bool text = children_.empty() && !text_.empty();// its own, which is cut and scrolled as children are
    const bool clips = style_.layout.overflow != Overflow::Visible && (text || !children_.empty());
    const auto clip = [&] {
        const Rect inside{box.x + border[3], box.y + border[0], box.w - border[1] - border[3], box.h - border[0] - border[2]};
        painter.pushClip(inside, std::max(0.f, *std::ranges::max_element(style_.radii) - border[0]));
    };
    if (clips && text) clip();
    this->paint(painter, {box.x + pad_[3], box.y + pad_[0] - (text ? scroll_ : 0.f), std::max(0.f, box.w - pad_[1] - pad_[3]), std::max(0.f, box.h - pad_[0] - pad_[2])});

    if (clips && !text) clip();
    const bool apart = document_ && document_->popupsApart_;
    for (Element* child : paintOrder()) {
        if (!apart || !child->onTop_) child->paintTree(painter, shift);
    }
    for (const Rect& thumb : {scrollThumb(box), scrollThumbX(box)}) {
        if (thumb.h > 0.f) painter.fill(thumb, shown_.color.faded(flags_ & Hover ? 0.38f : 0.18f), std::min(thumb.w, thumb.h) * 0.5f);
    }
    if (clips) painter.popClip();

    if (shown_.opacity < 1.f) painter.popOpacity();
}
