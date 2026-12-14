
#include "threepp/ui/Dock.hpp"

#include "threepp/utils/NumberText.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr float kLeast = 40.f;  // of an element without a minimum of its own
    constexpr float kStart = 5.f;   // a press that moves less than this is a click
    constexpr float kEdge = 44.f;   // from here to the edge of the dock, a panel is taken in
    constexpr float kFloating = 320.f;

    std::string px(float v) { return utils::writeNumber(v) + "px"; }

    bool shown(const Element& e) { return e.visible() && e.style().layout.display != Display::None; }

    // The size an element had before a divider gave it one. Kept on the element,
    // which may meet another divider before it is asked to go back.
    constexpr const char* kBefore = "--size-before";

    void remember(Element& e) {
        if (e.ownStyle(kBefore).empty()) e.setStyle(kBefore, e.ownStyle("flex") + "|" + e.ownStyle("flex-basis"));
    }

    void goBack(Element& e) {
        const std::string before = e.ownStyle(kBefore);
        if (before.empty()) return;
        const auto bar = before.find('|');
        e.setStyle("flex", "");
        e.setStyle("flex-basis", "");
        e.setStyle("flex", before.substr(0, bar));
        e.setStyle("flex-basis", before.substr(bar + 1));
        e.setStyle(kBefore, "");
    }

    bool isDivider(const Element& e) { return dynamic_cast<const Divider*>(&e) != nullptr; }

}// namespace

// ---- Divider ---------------------------------------------------------------------------

Divider::Divider(): Element("divider") {}

bool Divider::inRow() const {
    if (!parent()) return false;
    const auto& l = parent()->style().layout;
    return l.display == Display::Flex && (l.direction == Direction::Row || l.direction == Direction::RowReverse);
}

Element* Divider::neighbour(int direction) const {
    if (!parent()) return nullptr;
    const auto& all = parent()->children();
    const auto here = std::ranges::find_if(all, [this](const auto& c) { return c.get() == this; }) - all.begin();
    for (auto i = here + direction; i >= 0 && i < static_cast<std::ptrdiff_t>(all.size()); i += direction) {
        if (shown(*all[i]) && !all[i]->style().layout.absolute && !isDivider(*all[i])) return all[i].get();
    }
    return nullptr;
}

void Divider::update(float) { setClass("ui-upright", inRow()); }

void Divider::paint(Painter& painter, const Rect& c) {
    const float w = is(Hover) || is(Active) ? 3.f : 1.f;
    if (inRow()) painter.fill({std::floor(c.x + (c.w - w) * 0.5f), c.y, w, c.h}, style().looks.color);
    else painter.fill({c.x, std::floor(c.y + (c.h - w) * 0.5f), c.w, w}, style().looks.color);
}

void Divider::drag(float by) {

    Element *a = neighbour(-1), *b = neighbour(1);
    if (!a || !b) return;
    const bool row = inRow();

    const auto least = [&](const Element& e) {
        const Length& l = row ? e.style().layout.minWidth : e.style().layout.minHeight;
        return l.unit == Length::Px && l.value > 0.f ? l.value : kLeast;
    };
    const auto sizeOf = [&](const Element& e) { return row ? e.bounds().w : e.bounds().h; };
    const auto grows = [](const Element& e) { return e.style().layout.grow > 0.f; };

    if (grows(*a) && grows(*b)) {
        const float both = before_ + after_;
        const float first = std::clamp(before_ + by, std::min(least(*a), both * 0.5f), std::max(both - least(*b), both * 0.5f));
        // Shares of the line: what they are now, for all that have one.
        for (const auto& c : parent()->children()) {
            if (!shown(*c) || isDivider(*c) || !grows(*c)) continue;
            const float size = c.get() == a ? first : c.get() == b ? both - first
                                                                   : sizeOf(*c);
            remember(*c);
            c->setStyle("flex", utils::writeNumber(std::max(size, 1.f)) + " 1 0");
        }
    } else {
        const bool first = !grows(*a);
        Element& sized = first ? *a : *b;
        const float start = first ? before_ : after_;
        // It can take what those that grow have to spare.
        float spare = 0.f;
        for (const auto& c : parent()->children()) {
            if (c.get() != &sized && shown(*c) && !isDivider(*c) && grows(*c)) spare += std::max(0.f, sizeOf(*c) - least(*c));
        }
        const float most = std::max(sizeOf(sized) + spare, least(sized));
        remember(sized);
        sized.setStyle("flex-basis", px(std::clamp(start + (first ? by : -by), least(sized), most)));
    }
    changed();
}

void Divider::handle(InputEvent& event) {

    if (event.target != this) return;
    const float at = inRow() ? event.position.x : event.position.y;
    switch (event.type) {
        case InputEvent::Type::PointerDown: {
            const Element *a = neighbour(-1), *b = neighbour(1);
            dragging_ = event.button == 0 && a && b;
            if (!dragging_) break;
            from_ = at;
            before_ = inRow() ? a->bounds().w : a->bounds().h;
            after_ = inRow() ? b->bounds().w : b->bounds().h;
            break;
        }
        case InputEvent::Type::PointerMove:
            if (dragging_) drag(at - from_);
            break;
        case InputEvent::Type::PointerUp:
            dragging_ = false;
            break;
        case InputEvent::Type::DoubleClick:
            for (Element* e : {neighbour(-1), neighbour(1)}) {
                if (e) goBack(*e);
            }
            changed();
            break;
        default: break;
    }
}

// ---- Dock ------------------------------------------------------------------------------

Dock::Dock(): Element("dock") {
    auto& middle = add<Element>();
    middle.addClass("ui-middle");
    left_ = &middle.add<Element>("region").addClass("ui-left");
    leftEdge_ = &middle.add<Divider>().addClass("ui-left");
    center_ = &middle.add<Element>().addClass("ui-center");
    rightEdge_ = &middle.add<Divider>().addClass("ui-right");
    right_ = &middle.add<Element>("region").addClass("ui-right");
    bottomEdge_ = &add<Divider>().addClass("ui-bottom");
    bottom_ = &add<Element>("region").addClass("ui-bottom");
    hint_ = &add<Element>("drop");
    hint_->setVisible(false);
    Dock::update(0.f);
}

Element* Dock::region(Side side) const {
    switch (side) {
        case Side::Left: return left_;
        case Side::Right: return right_;
        case Side::Bottom: return bottom_;
        default: return nullptr;
    }
}

Panel* Dock::panelOf(Element* element) const {
    for (; element; element = element->parent()) {
        const Element* in = element->parent();
        if (in == this || in == left_ || in == right_ || in == bottom_) return dynamic_cast<Panel*>(element);
    }
    return nullptr;
}

Dock::Side Dock::sideOf(const Panel& panel) const {
    for (const Side side : {Side::Left, Side::Right, Side::Bottom}) {
        if (panel.parent() == region(side)) return side;
    }
    return Side::None;
}

std::vector<Panel*> Dock::panels(Side side) const {
    const Element* in = region(side);
    std::vector<Panel*> out;
    for (const auto& c : (in ? in : this)->children()) {
        if (auto* panel = dynamic_cast<Panel*>(c.get())) out.push_back(panel);
    }
    return out;
}

void Dock::arrange(Element& region, const std::vector<std::shared_ptr<Element>>& panels) {
    region.clear();
    for (const auto& panel : panels) {
        if (!region.children().empty()) region.add<Divider>();
        region.append(panel);
    }
}

// Takes a panel from where it is, with what held it there.
void Dock::release(Panel& panel) {

    const Side side = sideOf(panel);
    const auto keep = panel.shared_from_this();
    panel.remove();
    if (Element* from = region(side)) {
        std::vector<std::shared_ptr<Element>> rest;
        for (Panel* p : panels(side)) rest.push_back(p->shared_from_this());
        arrange(*from, rest);
    }
    const bool collapsed = panel.collapsed();
    panel.setCollapsed(false);
    panel.setStyle("position:; left:; top:; right:; bottom:; width:; height:; max-width:; max-height:; flex:; flex-basis:; z-index:");
    panel.setStyle(kBefore, "");
    panel.setCollapsed(collapsed);
}

Panel& Dock::addPanel(const std::string& title, Side side) {

    auto panel = std::make_shared<Panel>(title);
    panel->setCollapsible();
    append(panel);
    if (side != Side::None) dock(*panel, side);
    else {
        // One below the other, until they are moved.
        const auto n = static_cast<float>(panels(Side::None).size() - 1);
        undock(*panel, {24.f + 28.f * n, 24.f + 28.f * n});
    }
    return *panel;
}

void Dock::dock(Panel& panel, Side side, int index) {

    Element* to = region(side);
    if (!to) return;
    const auto keep = panel.shared_from_this();
    if (const auto there = panels(side); index > 0 && sideOf(panel) == side) {
        // Its own place closes behind it.
        const auto old = std::ranges::find(there, &panel) - there.begin();
        if (old < index) --index;
    }
    release(panel);

    std::vector<std::shared_ptr<Element>> all;
    for (Panel* p : panels(side)) all.push_back(p->shared_from_this());
    const auto at = index < 0 ? all.size() : std::min<size_t>(static_cast<size_t>(index), all.size());
    all.insert(all.begin() + static_cast<std::ptrdiff_t>(at), keep);
    panel.setResizable(false);
    arrange(*to, all);
    Dock::update(0.f);
}

void Dock::undock(Panel& panel, const Vector2& at) {

    const auto keep = panel.shared_from_this();
    const float width = sideOf(panel) == Side::None ? 0.f : std::min(panel.bounds().w, kFloating);
    release(panel);
    if (width > 0.f) panel.setStyle("width", px(width));
    panel.setStyle("left", px(at.x));
    panel.setStyle("top", px(at.y));
    panel.setStyle("z-index", std::to_string(++front_));
    panel.setResizable(true);
    append(keep);
    Dock::update(0.f);
}

void Dock::setSideSize(Side side, float size) {
    if (Element* r = region(side)) r->setStyle("flex-basis", px(size));
}

void Dock::clear() {
    for (Element* r : {left_, right_, bottom_}) r->clear();
    for (Panel* panel : panels(Side::None)) panel->remove();
    Dock::update(0.f);
}

void Dock::update(float) {

    // Nothing at a side, or only what is hidden: no side, and no border.
    for (const auto& [region, edge] : {std::pair{left_, leftEdge_}, std::pair{right_, rightEdge_}, std::pair{bottom_, bottomEdge_}}) {
        bool before = false;
        Element* between = nullptr;
        for (const auto& c : region->children()) {
            if (isDivider(*c)) {
                between = c.get();
                c->setVisible(false);
            } else if (c->visible()) {
                if (before && between) between->setVisible(true);
                before = true;
            }
        }
        region->setVisible(before);
        edge->setVisible(before);
    }
}

Dock::Place Dock::placeAt(const Vector2& point) const {

    for (const Side side : {Side::Left, Side::Right, Side::Bottom}) {
        const Element& r = *region(side);
        const Rect box = r.bounds();
        if (!r.visible() || !box.contains(point)) continue;
        const bool row = side == Side::Bottom;
        // Before the first panel whose middle lies further on.
        int index = 0;
        float mark = row ? box.x : box.y;
        for (const Panel* p : panels(side)) {
            if (!p->visible()) {
                ++index;
                continue;
            }
            const Rect b = p->bounds();
            if (row ? point.x < b.center().x : point.y < b.center().y) break;
            mark = row ? b.right() : b.bottom();
            ++index;
        }
        constexpr float w = 6.f;
        const float low = std::clamp(mark - w * 0.5f, row ? box.x : box.y, (row ? box.right() : box.bottom()) - w);
        return {side, index, row ? Rect{low, box.y, w, box.h} : Rect{box.x, low, box.w, w}};
    }

    const Rect in = bounds(), view = center_->bounds();
    const auto size = [&](const Element& r, float otherwise) {
        const Length& basis = r.style().layout.basis;
        return basis.unit == Length::Px ? basis.value : otherwise;
    };
    if (!in.contains(point)) return {};
    if (!left_->visible() && point.x < in.x + kEdge) return {Side::Left, -1, {in.x, in.y, size(*left_, 300.f), view.h}};
    if (!right_->visible() && point.x > in.right() - kEdge) {
        const float w = size(*right_, 300.f);
        return {Side::Right, -1, {in.right() - w, in.y, w, view.h}};
    }
    if (!bottom_->visible() && point.y > in.bottom() - kEdge) {
        const float h = size(*bottom_, 200.f);
        return {Side::Bottom, -1, {in.x, in.bottom() - h, in.w, h}};
    }
    return {};
}

void Dock::handle(InputEvent& event) {

    const auto held = std::dynamic_pointer_cast<Panel>(held_.lock());

    if (event.type == InputEvent::Type::PointerDown && event.button == 0) {

        held_.reset();
        dragging_ = false;
        Panel* panel = panelOf(event.target);
        if (!panel) return;
        if (sideOf(*panel) == Side::None) panel->setStyle("z-index", std::to_string(++front_));
        // By its title, and not by an edge or a button that reaches into it.
        if (event.target != panel && event.target != &panel->title()) return;
        if (!panel->title().bounds().contains(event.position)) return;
        held_ = panel->weak_from_this();
        pressed_ = event.position;
        const Rect b = panel->bounds();
        grab_ = {event.position.x - b.x, event.position.y - b.y};

    } else if (event.type == InputEvent::Type::PointerMove && held) {

        const Vector2 p = event.position;
        const Rect in = bounds();
        if (!dragging_) {
            if (std::abs(p.x - pressed_.x) + std::abs(p.y - pressed_.y) < kStart) return;
            dragging_ = true;
            hint_->setStyle("z-index", std::to_string(++front_));// the panel passes over it
            held->setStyle("z-index", std::to_string(++front_));
            held->addClass("ui-moving");
            if (sideOf(*held) != Side::None) {
                grab_.x = std::min(grab_.x, std::min(held->bounds().w, kFloating) * 0.8f);
                undock(*held, {p.x - grab_.x - in.x, p.y - grab_.y - in.y});
            }
        }
        // Some of the title stays in reach.
        const Rect b = held->bounds();
        held->setStyle("right:; bottom:; translate:");
        held->setStyle("left", px(std::clamp(p.x - grab_.x - in.x, kLeast - b.w, std::max(0.f, in.w - kLeast))));
        held->setStyle("top", px(std::clamp(p.y - grab_.y - in.y, 0.f, std::max(0.f, in.h - held->title().bounds().h))));

        const Place place = placeAt(p);
        hint_->setVisible(place.side != Side::None);
        hint_->setStyle("left", px(place.shown.x - in.x));
        hint_->setStyle("top", px(place.shown.y - in.y));
        hint_->setStyle("width", px(place.shown.w));
        hint_->setStyle("height", px(place.shown.h));

    } else if (event.type == InputEvent::Type::PointerUp && held) {

        held->setClass("ui-moving", false);
        if (dragging_) {
            if (const Place place = placeAt(event.position); place.side != Side::None) dock(*held, place.side, place.index);
            changed();
        }
        hint_->setVisible(false);
        held_.reset();
        dragging_ = false;
    }
}
