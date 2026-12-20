
#include "threepp/ui/Dock.hpp"

#include "threepp/utils/Log.hpp"
#include "threepp/utils/NumberText.hpp"
#include "threepp/utils/PathText.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string_view>
#include <utility>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constinit log::Category kLog{"ui"};

    constexpr float kLeast = 40.f;  // of an element without a minimum of its own
    constexpr float kStart = 5.f;   // a press that moves less than this is a click
    constexpr float kEdge = 44.f;   // from here to the edge of the dock, a panel is taken in
    constexpr float kFloating = 320.f;
    constexpr float kBorder = 8.f;  // this near to the border of a panel is next to it, and not on it
    constexpr float kSaveAfter = 0.5f;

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

// ---- Stack -----------------------------------------------------------------------------

// It is a panel itself, so that it is docked, floats, folds and is pulled as one. In its
// title are the tabs, in its body a page for each panel, of which one is shown.
class Dock::Stack: public Panel {

public:
    Stack() {
        addClass("ui-stack");
        setCollapsible();
        title().setVisible(true);
        body().setStyle("padding-top", "");
    }

    [[nodiscard]] int count() const { return static_cast<int>(pages().size()); }

    // Null: the program has taken it out of the tree.
    [[nodiscard]] Panel* at(int i) const {
        const auto& in = pages()[static_cast<size_t>(i)]->children();
        return in.empty() ? nullptr : static_cast<Panel*>(in.front().get());
    }

    [[nodiscard]] std::vector<Panel*> panels() const {
        std::vector<Panel*> out;
        for (int i = 0; i < count(); ++i) {
            if (Panel* p = at(i)) out.push_back(p);
        }
        return out;
    }

    [[nodiscard]] int indexOf(const Panel& panel) const {
        for (int i = 0; i < count(); ++i) {
            if (at(i) == &panel) return i;
        }
        return -1;
    }

    [[nodiscard]] Element& tab(int i) const { return *tabs()[static_cast<size_t>(i)]; }

    [[nodiscard]] Panel* front() const { return front_ < count() ? at(front_) : nullptr; }

    // The panel whose tab that is.
    [[nodiscard]] Panel* byTab(const Element* element) const {
        for (int i = 0; i < count(); ++i) {
            if (&tab(i) == element) return at(i);
        }
        return nullptr;
    }

    // Where a tab let go of at `x` would be; `without` does not count.
    [[nodiscard]] int indexAt(float x, const Panel* without = nullptr) const {
        int index = 0, others = 0;
        for (int i = 0; i < count(); ++i) {
            if (at(i) == without) continue;
            ++others;
            if (tab(i).visible() && tab(i).bounds().center().x < x) index = others;
        }
        return index;
    }

    void insert(int index, const std::shared_ptr<Panel>& panel) {
        panel->setCollapsed(false);
        panel->setResizable(false);
        auto page = std::make_shared<Element>();
        page->addClass("ui-page");
        page->append(panel);
        place(index, std::make_shared<Tab>(), std::move(page));
        sync();
    }

    // Gives back its tab.
    std::shared_ptr<Element> take(Panel& panel) {
        const int i = indexOf(panel);
        if (i < 0) return nullptr;
        const auto page = pages()[static_cast<size_t>(i)], its = tabs()[static_cast<size_t>(i)];
        panel.remove();
        drop(i);
        sync();
        return its;
    }

    void move(const Panel& panel, int index) {
        const int from = indexOf(panel);
        if (index < 0 || index >= count()) index = count() - 1;
        if (from < 0 || index == from) return;
        const auto before = front() ? front()->shared_from_this() : nullptr;
        const auto page = pages()[static_cast<size_t>(from)], its = tabs()[static_cast<size_t>(from)];
        drop(from);
        place(index, its, page);
        if (before) select(static_cast<Panel&>(*before));
    }

    void select(const Panel& panel) {
        if (const int i = indexOf(panel); i >= 0) front_ = i;
        sync();
    }

    // Brings the tabs in line with the panels: their titles, and which of them are hidden.
    void sync() {

        for (int i = count() - 1; i >= 0; --i) {
            if (!at(i)) drop(i);
        }
        const auto usable = [this](int i) { return i >= 0 && i < count() && at(i)->visible(); };
        if (!usable(front_)) {
            // The next one, or else the one before it.
            int to = front_;
            while (to < count() && !usable(to)) ++to;
            if (to >= count()) {
                to = std::min(front_, count() - 1);
                while (to >= 0 && !usable(to)) --to;
            }
            if (to >= 0) front_ = to;
        }
        bool any = false;
        for (int i = 0; i < count(); ++i) {
            Panel& panel = *at(i);
            if (panel.collapsed()) {
                panel.setCollapsed(false);
                setCollapsed(true);
            }
            auto& its = static_cast<Tab&>(tab(i));
            const std::string& name = panel.title().text();
            its.setText(name);
            its.setVisible(panel.visible());
            its.mark(i == front_);
            // What is cut off can be read in full.
            const float room = its.contentBox().w;
            its.setTooltip(room > 0.f && its.measure(std::numeric_limits<float>::infinity()).w > room + 0.5f ? name : "");
            pages()[static_cast<size_t>(i)]->setVisible(i == front_);
            any |= panel.visible();
        }
        setVisible(any);
    }

private:
    class Tab: public Element {
    public:
        Tab(): Element("tab") { setFocusable(true); }
        void mark(bool on) { setChecked(on); }
        void handle(InputEvent& event) override {
            if (event.type != InputEvent::Type::KeyDown || (event.key != Key::ENTER && event.key != Key::SPACE)) return;
            event.handled = true;
            InputEvent click{InputEvent::Type::Click};
            send(click);
        }
    };

    int front_{0};

    [[nodiscard]] const std::vector<std::shared_ptr<Element>>& pages() const { return const_cast<Stack*>(this)->body().children(); }
    [[nodiscard]] const std::vector<std::shared_ptr<Element>>& tabs() const { return const_cast<Stack*>(this)->title().children(); }

    void place(int index, std::shared_ptr<Element> tab, std::shared_ptr<Element> page) {
        if (index < 0 || index > count()) index = count();
        if (index <= front_ && count() > 0) ++front_;
        body().insert(static_cast<size_t>(index), std::move(page));
        title().insert(static_cast<size_t>(index), std::move(tab));
    }

    void drop(int i) {
        pages()[static_cast<size_t>(i)]->remove();
        tabs()[static_cast<size_t>(i)]->remove();
        if (i < front_) --front_;
    }
};

// ---- Dock ------------------------------------------------------------------------------

namespace {

    // What a panel has because of where it is. It goes over to what takes its place.
    constexpr const char* kPlacing[]{"position", "left", "top", "right", "bottom", "width", "height",
                                     "max-width", "max-height", "z-index", "flex", "flex-basis", kBefore};

    std::string nameOf(Panel& panel) { return panel.id().empty() ? panel.title().text() : panel.id(); }

    int layerOf(const Element& e) { return std::atoi(e.ownStyle("z-index").c_str()); }

}// namespace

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

Dock::~Dock() {
    try {
        if (touched_) save();
    } catch (...) {// a layout that is not kept is no reason to end the program
    }
}

Element* Dock::region(Side side) const {
    switch (side) {
        case Side::Left: return left_;
        case Side::Right: return right_;
        case Side::Bottom: return bottom_;
        default: return nullptr;
    }
}

std::vector<Panel*> Dock::places(Side side) const {
    const Element* in = region(side);
    std::vector<Panel*> out;
    for (const auto& c : (in ? in : this)->children()) {
        if (auto* panel = dynamic_cast<Panel*>(c.get())) out.push_back(panel);
    }
    return out;
}

Panel* Dock::placeOf(Element* element) const {
    for (; element; element = element->parent()) {
        const Element* in = element->parent();
        if (in == this || in == left_ || in == right_ || in == bottom_) return dynamic_cast<Panel*>(element);
    }
    return nullptr;
}

Dock::Stack* Dock::stackOf(const Panel& panel) const {
    // Its page, and the body that is in.
    Element* up = panel.parent();
    for (int i = 0; i < 2 && up; ++i) up = up->parent();
    auto* stack = dynamic_cast<Stack*>(up);
    return stack && stack->indexOf(panel) >= 0 ? stack : nullptr;
}

Dock::Side Dock::sideOf(const Panel& panel) const {
    const Panel* place = &panel;
    if (const Stack* stack = stackOf(panel)) place = stack;
    for (const Side side : {Side::Left, Side::Right, Side::Bottom}) {
        if (place->parent() == region(side)) return side;
    }
    return Side::None;
}

std::vector<Panel*> Dock::panels(Side side) const {
    std::vector<Panel*> out;
    for (Panel* place : places(side)) {
        if (const auto* stack = dynamic_cast<Stack*>(place)) std::ranges::copy(stack->panels(), std::back_inserter(out));
        else out.push_back(place);
    }
    return out;
}

std::vector<Panel*> Dock::sharing(const Panel& panel) const {
    if (const Stack* stack = stackOf(panel)) return stack->panels();
    return {const_cast<Panel*>(&panel)};
}

bool Dock::selected(const Panel& panel) const {
    const Stack* stack = stackOf(panel);
    return !stack || stack->front() == &panel;
}

void Dock::arrange(Element& region, const std::vector<std::shared_ptr<Element>>& panels) {
    region.clear();
    for (const auto& panel : panels) {
        if (!region.children().empty()) region.add<Divider>();
        region.append(panel);
    }
}

// Puts `with` where `old` is, as large as that was.
void Dock::replace(Panel& old, const std::shared_ptr<Panel>& with) {

    const auto keep = old.shared_from_this();
    const Side side = sideOf(old);
    const bool collapsed = old.collapsed();
    old.setCollapsed(false);
    for (const char* property : kPlacing) {
        with->setStyle(property, old.ownStyle(property));
        old.setStyle(property, "");
    }
    if (Element* in = region(side)) {
        std::vector<std::shared_ptr<Element>> all;
        for (Panel* p : places(side)) all.push_back(p == &old ? with : p->shared_from_this());
        arrange(*in, all);
    } else {
        old.remove();
        old.setResizable(false);
        with->setResizable(true);
        append(with);
    }
    with->setCollapsed(collapsed);
}

// One panel needs no tabs, and none no place.
void Dock::tidy(Stack& stack) {

    const auto keep = stack.shared_from_this();
    const auto left = stack.panels();
    if (left.size() > 1) return;
    if (left.empty()) {
        release(stack);
        return;
    }
    const auto last = std::static_pointer_cast<Panel>(left.front()->shared_from_this());
    stack.take(*last);
    replace(stack, last);
}

// Where the size of a place is that of its content, it would change from tab to tab.
void Dock::pin(Panel& place) {

    const float height = place.bounds().h;
    if (height < 1.f || place.collapsed()) return;
    const Side side = sideOf(place);
    if (side == Side::None) {
        if (place.ownStyle("height").empty()) place.setStyle("height", px(height));
    } else if (side != Side::Bottom && place.style().layout.grow == 0.f && place.ownStyle("flex-basis").empty()) {
        remember(place);
        place.setStyle("flex-basis", px(height));
    }
}

void Dock::raise(Panel& place) {
    if (sideOf(place) == Side::None && layerOf(place) != front_) place.setStyle("z-index", std::to_string(++front_));
}

// Takes a panel from where it is, with what held it there.
void Dock::release(Panel& panel) {

    const auto keep = panel.shared_from_this();
    if (Stack* stack = stackOf(panel)) {
        auto tab = stack->take(panel);
        if (dragging_ && !grip_ && held_.lock() == keep) {
            // The pointer was pressed on it, so what happens next is told to it.
            grip_ = std::move(tab);
            grip_->setVisible(false);
            append(grip_);
        }
        tidy(*stack);
    } else {
        const Side side = sideOf(panel);
        panel.remove();
        if (Element* from = region(side)) {
            std::vector<std::shared_ptr<Element>> rest;
            for (Panel* p : places(side)) rest.push_back(p->shared_from_this());
            arrange(*from, rest);
        }
    }
    const bool collapsed = panel.collapsed();
    panel.setCollapsed(false);
    for (const char* property : kPlacing) panel.setStyle(property, "");
    panel.setCollapsed(collapsed);
}

Panel& Dock::addPanel(const std::string& title, Side side) {

    auto panel = std::make_shared<Panel>(title);
    panel->setCollapsible();
    append(panel);
    if (side != Side::None) dock(*panel, side);
    else {
        // One below the other, until they are moved.
        const auto n = static_cast<float>(places(Side::None).size() - 1);
        undock(*panel, {24.f + 28.f * n, 24.f + 28.f * n});
    }
    return *panel;
}

Panel& Dock::addPanel(const std::string& title, Panel& with) {

    auto panel = std::make_shared<Panel>(title);
    panel->setCollapsible();
    append(panel);
    const Stack* stack = stackOf(with);
    Panel* front = stack ? stack->front() : &with;
    dock(*panel, with);
    if (front) select(*front);
    return *panel;
}

void Dock::dock(Panel& panel, Side side, int index) {

    Element* to = region(side);
    if (!to) return;
    const auto keep = panel.shared_from_this();
    if (const auto there = places(side); index > 0) {
        // Its own place closes behind it.
        const auto old = std::ranges::find(there, &panel) - there.begin();
        if (old < index && old < static_cast<std::ptrdiff_t>(there.size())) --index;
    }
    release(panel);

    std::vector<std::shared_ptr<Element>> all;
    for (Panel* p : places(side)) all.push_back(p->shared_from_this());
    const auto at = index < 0 ? all.size() : std::min<size_t>(static_cast<size_t>(index), all.size());
    all.insert(all.begin() + static_cast<std::ptrdiff_t>(at), keep);
    panel.setResizable(false);
    arrange(*to, all);
    Dock::update(0.f);
    touch();
}

void Dock::dock(Panel& panel, Panel& onto, int index) {

    if (&panel == &onto) return;
    const auto keep = std::static_pointer_cast<Panel>(panel.shared_from_this());
    const auto target = std::static_pointer_cast<Panel>(onto.shared_from_this());
    const auto stackAt = [&] {
        auto* stack = dynamic_cast<Stack*>(target.get());
        return stack ? stack : stackOf(*target);
    };

    auto* group = dynamic_cast<Stack*>(&panel);
    if (Stack* in = group ? group : stackOf(panel); in && in == stackAt()) {
        if (group) return;
        in->move(panel, index);
        select(panel);
        return;
    }

    // With several come all of them.
    std::vector<std::shared_ptr<Panel>> coming;
    std::shared_ptr<Panel> front = keep;
    if (group) {
        for (Panel* p : group->panels()) coming.push_back(std::static_pointer_cast<Panel>(p->shared_from_this()));
        if (Panel* p = group->front()) front = std::static_pointer_cast<Panel>(p->shared_from_this());
        release(*group);
        for (const auto& p : coming) group->take(*p);
    } else {
        release(panel);
        coming.push_back(keep);
    }

    Stack* stack = stackAt();
    pin(stack ? *stack : *target);
    if (!stack) {
        const auto made = std::make_shared<Stack>();
        replace(*target, made);
        made->insert(0, target);
        stack = made.get();
    }
    for (const auto& p : coming) stack->insert(index < 0 ? -1 : index++, p);
    stack->setCollapsed(false);
    stack->select(*front);
    raise(*stack);
    Dock::update(0.f);
    touch();
}

void Dock::undock(Panel& panel, const Vector2& at) {

    const auto keep = panel.shared_from_this();
    const Panel* stack = stackOf(panel);
    const float width = sideOf(panel) == Side::None && !stack ? 0.f : std::min((stack ? *stack : panel).bounds().w, kFloating);
    release(panel);
    if (width > 0.f) panel.setStyle("width", px(width));
    panel.setStyle("left", px(at.x));
    panel.setStyle("top", px(at.y));
    panel.setStyle("z-index", std::to_string(++front_));
    panel.setResizable(true);
    append(keep);
    Dock::update(0.f);
    touch();
}

void Dock::select(Panel& panel) {

    Stack* stack = stackOf(panel);
    if (stack && stack->front() != &panel) {
        pin(*stack);
        stack->select(panel);
    }
    raise(stack ? *stack : panel);
    touch();
}

void Dock::setSideSize(Side side, float size) {
    if (Element* r = region(side)) r->setStyle("flex-basis", px(size));
}

// Whatever is being dragged stays where it is.
void Dock::letGo() {
    if (const auto held = held_.lock()) held->setClass("ui-moving", false);
    held_.reset();
    dragging_ = false;
    hint_->setVisible(false);
    if (grip_) std::exchange(grip_, nullptr)->remove();
}

void Dock::clear() {
    letGo();
    for (Element* r : {left_, right_, bottom_}) r->clear();
    for (Panel* place : places(Side::None)) place->remove();
    Dock::update(0.f);
}

void Dock::update(float dt) {

    for (const Side side : {Side::Left, Side::Right, Side::Bottom, Side::None}) {
        for (Panel* place : places(side)) {
            auto* stack = dynamic_cast<Stack*>(place);
            if (!stack) continue;
            stack->sync();
            if (stack->count() < 2) tidy(*stack);
        }
    }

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

    // Not at every step of a drag.
    if (touched_ && !dragging_ && (since_ += dt) > kSaveAfter) save();
}

Dock::Place Dock::placeAt(const Vector2& point, const Panel& held) const {

    const auto on = [&](Panel& place) -> Place {
        const auto* stack = dynamic_cast<const Stack*>(&place);
        const Rect bar = place.title().bounds();
        if (!stack || !bar.contains(point)) return {sideOf(place), -1, place.bounds(), &place};
        // Between the tabs.
        const int index = stack->indexAt(point.x);
        float x = bar.x;
        for (int i = 0; i < index; ++i) {
            if (stack->tab(i).visible()) x = stack->tab(i).bounds().right();
        }
        constexpr float w = 4.f;
        return {sideOf(place), index, {std::clamp(x - w * 0.5f, bar.x, std::max(bar.x, bar.right() - w)), bar.y, w, bar.h}, &place};
    };

    // What floats lies over the rest. It is met by its title only, or one panel could
    // not be laid over another.
    auto floating = places(Side::None);
    std::ranges::stable_sort(floating, [](const Panel* a, const Panel* b) { return layerOf(*a) > layerOf(*b); });
    for (Panel* p : floating) {
        if (p == &held || !p->visible() || !p->bounds().contains(point)) continue;
        return p->title().bounds().contains(point) ? on(*p) : Place{};
    }

    for (const Side side : {Side::Left, Side::Right, Side::Bottom}) {
        const Element& r = *region(side);
        const Rect box = r.bounds();
        if (!r.visible() || !box.contains(point)) continue;
        const bool row = side == Side::Bottom;
        const float at = row ? point.x : point.y;
        // Next to a panel near its borders, and on it in the middle and on its title.
        int index = 0;
        float mark = row ? box.x : box.y;
        for (Panel* p : places(side)) {
            if (!p->visible()) {
                ++index;
                continue;
            }
            const Rect b = p->bounds(), title = p->title().bounds();
            const float first = row ? b.x : b.y, last = row ? b.right() : b.bottom();
            if (at < last) {
                const float start = row ? first : std::min(title.bottom(), last);
                const float near = std::min((last - start) * 0.25f, 80.f);
                const bool before = at < first + kBorder || (!title.contains(point) && at < start + near);
                const bool after = at > last - kBorder || (!title.contains(point) && at > last - near);
                if (!before && !after) return on(*p);
                if (before) break;
            }
            mark = last;
            ++index;
            if (at < last) break;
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

    using Type = InputEvent::Type;
    const auto held = std::dynamic_pointer_cast<Panel>(held_.lock());

    // A border, an edge, a fold: whatever it was, the layout may be another one.
    if (event.type == Type::PointerUp || event.type == Type::DoubleClick) touch();

    if (event.type == Type::Click) {

        // With the keys; a press has done it already.
        auto* stack = dynamic_cast<Stack*>(placeOf(event.target));
        Panel* panel = stack ? stack->byTab(event.target) : nullptr;
        if (panel && !selected(*panel)) {
            select(*panel);
            changed();
        }

    } else if (event.type == Type::PointerDown && event.button == 0) {

        letGo();
        Panel* place = placeOf(event.target);
        if (!place) return;
        raise(*place);
        pressed_ = event.position;
        const Rect b = place->bounds();
        grab_ = {event.position.x - b.x, event.position.y - b.y};

        if (auto* stack = dynamic_cast<Stack*>(place)) {
            if (Panel* panel = stack->byTab(event.target)) {
                held_ = panel->weak_from_this();
                if (!selected(*panel)) {
                    select(*panel);
                    changed();
                }
                return;
            }
        }
        // By its title, and not by an edge or a button that reaches into it.
        if (event.target != place && event.target != &place->title()) return;
        if (place->title().bounds().contains(event.position)) held_ = place->weak_from_this();

    } else if (event.type == Type::PointerMove && held) {

        const Vector2 p = event.position;
        const Rect in = bounds();
        if (!dragging_) {
            Stack* stack = stackOf(*held);
            if (stack) {
                // Along the bar it changes places with the others, and leaves by being
                // pulled off it.
                const Rect bar = stack->title().bounds();
                if (p.x > bar.x - 24.f && p.x < bar.right() + 24.f && p.y > bar.y - 14.f && p.y < bar.bottom() + 14.f) {
                    stack->move(*held, stack->indexAt(p.x, held.get()));
                    return;
                }
            }
            if (std::abs(p.x - pressed_.x) + std::abs(p.y - pressed_.y) < kStart) return;
            dragging_ = true;
            if (stack || sideOf(*held) != Side::None) {
                const float width = (stack ? static_cast<Panel&>(*stack) : *held).bounds().w;
                grab_.x = std::min(grab_.x, std::min(width, kFloating) * 0.8f);
                undock(*held, {p.x - grab_.x - in.x, p.y - grab_.y - in.y});
            }
            held->setStyle("z-index", std::to_string(++front_));
            held->addClass("ui-moving");
            hint_->setStyle("z-index", std::to_string(++front_));// the panel would cover the tabs it goes between
        }
        // Some of the title stays in reach.
        const Rect b = held->bounds();
        held->setStyle("right:; bottom:; translate:");
        held->setStyle("left", px(std::clamp(p.x - grab_.x - in.x, kLeast - b.w, std::max(0.f, in.w - kLeast))));
        held->setStyle("top", px(std::clamp(p.y - grab_.y - in.y, 0.f, std::max(0.f, in.h - held->title().bounds().h))));

        const Place place = placeAt(p, *held);
        hint_->setVisible(place.side != Side::None || place.onto);
        hint_->setClass("ui-line", std::min(place.shown.w, place.shown.h) < 10.f);
        hint_->setStyle("left", px(place.shown.x - in.x));
        hint_->setStyle("top", px(place.shown.y - in.y));
        hint_->setStyle("width", px(place.shown.w));
        hint_->setStyle("height", px(place.shown.h));

    } else if (event.type == Type::PointerUp) {

        const bool dragged = dragging_ && held;// the program may have taken it away meanwhile
        letGo();
        if (!dragged) return;
        const Place place = placeAt(event.position, *held);
        if (place.onto) dock(*held, *place.onto, place.index);
        else if (place.side != Side::None) dock(*held, place.side, place.index);
        changed();
    }
}

// ---- The layout as text ----------------------------------------------------------------

namespace {

    using Json = nlohmann::ordered_json;

    constexpr std::pair<Dock::Side, const char*> kSides[]{
            {Dock::Side::Left, "left"}, {Dock::Side::Right, "right"}, {Dock::Side::Bottom, "bottom"}};

    std::optional<float> pixelsOf(const std::string& css) {
        std::string_view rest = css;
        float v = 0.f;
        if (!utils::readNumber(rest, v) || rest != "px") return std::nullopt;
        return v;
    }

    double tenths(float v) { return std::round(static_cast<double>(v) * 10.0) / 10.0; }

    // One place, as it is written.
    struct Written {
        std::vector<std::string> panels;
        std::string front, flex;
        std::optional<float> size, x, y, width, height;
        bool collapsed{false};
    };

    std::optional<float> number(const Json& json, const char* key) {
        const auto it = json.find(key);
        if (it == json.end()) return std::nullopt;
        const auto v = it->get<float>();
        if (!std::isfinite(v)) return std::nullopt;
        return v;
    }

    Written read(const Json& json) {
        Written w;
        w.panels = json.at("panels").get<std::vector<std::string>>();
        w.front = json.value("front", std::string());
        w.flex = json.value("flex", std::string());
        w.size = number(json, "size");
        w.x = number(json, "x");
        w.y = number(json, "y");
        w.width = number(json, "width");
        w.height = number(json, "height");
        w.collapsed = json.value("folded", false);
        return w;
    }

}// namespace

std::string Dock::layout() const {

    const auto write = [](Panel& place) {
        // Folded, a panel has put its sizes away.
        const auto own = [&](const char* property) {
            for (const auto& d : place.folded_) {
                if (d.property == property) return d.value;
            }
            return place.ownStyle(property);
        };
        Json json;
        if (const auto* stack = dynamic_cast<Stack*>(&place)) {
            for (Panel* p : stack->panels()) json["panels"].push_back(nameOf(*p));
            if (Panel* p = stack->front()) json["front"] = nameOf(*p);
        } else {
            json["panels"] = Json::array({nameOf(place)});
        }
        if (const auto flex = own("flex"); !flex.empty()) json["flex"] = flex;
        if (const auto v = pixelsOf(own("flex-basis"))) json["size"] = tenths(*v);
        for (const auto& [key, property] : {std::pair{"x", "left"}, std::pair{"y", "top"}, std::pair{"width", "width"}, std::pair{"height", "height"}}) {
            if (const auto v = pixelsOf(own(property))) json[key] = tenths(*v);
        }
        if (place.collapsed()) json["folded"] = true;
        return json;
    };

    Json json;
    json["version"] = 1;
    for (const auto& [side, name] : kSides) {
        Json at = Json::object();
        if (const auto v = pixelsOf(region(side)->ownStyle("flex-basis"))) at["size"] = tenths(*v);
        at["places"] = Json::array();
        for (Panel* place : places(side)) at["places"].push_back(write(*place));
        json[name] = std::move(at);
    }
    auto floating = places(Side::None);
    std::ranges::stable_sort(floating, [](const Panel* a, const Panel* b) { return layerOf(*a) < layerOf(*b); });
    json["floating"] = Json::array();
    for (Panel* place : floating) json["floating"].push_back(write(*place));
    return json.dump(2, ' ', false, Json::error_handler_t::replace);
}

bool Dock::setLayout(const std::string& text) {

    struct AtSide {
        Side side;
        std::optional<float> size;
        std::vector<Written> places;
    };
    std::vector<AtSide> sides;
    std::vector<Written> floating;
    try {
        const Json json = Json::parse(text);
        static_cast<void>(json.at("version"));// none: something else altogether
        for (const auto& [side, name] : kSides) {
            const auto it = json.find(name);
            if (it == json.end()) continue;
            auto& at = sides.emplace_back(AtSide{side, number(*it, "size"), {}});
            for (const auto& place : it->at("places")) at.places.push_back(read(place));
        }
        if (const auto it = json.find("floating"); it != json.end()) {
            for (const auto& place : *it) floating.push_back(read(place));
        }
    } catch (const nlohmann::json::exception& e) {
        THREEPP_LOG(kLog, Warn) << "a layout of a Dock that cannot be read is left out: " << e.what();
        return false;
    }

    letGo();

    // What is there now, and where, for those the text does not name.
    struct Present {
        std::shared_ptr<Panel> panel;
        std::shared_ptr<Panel> companion;// shares its place
        Side side{Side::None};
        bool front{false};
        Vector2 at;
        std::string flex, basis;// the program's own, from before a border was dragged
        bool placed{false};
    };
    std::vector<Present> all;
    std::multimap<std::string, size_t> byName;
    for (const Side side : {Side::Left, Side::Right, Side::Bottom, Side::None}) {
        for (Panel* p : panels(side)) {
            Panel& place = stackOf(*p) ? *stackOf(*p) : *p;
            Present is{std::static_pointer_cast<Panel>(p->shared_from_this()), nullptr, side, selected(*p), {}, {}, {}};
            for (Panel* other : sharing(*p)) {
                if (other != p && !is.companion) is.companion = std::static_pointer_cast<Panel>(other->shared_from_this());
            }
            is.at = {pixelsOf(place.ownStyle("left")).value_or(24.f), pixelsOf(place.ownStyle("top")).value_or(24.f)};
            if (&place == p) {
                if (const auto before = p->ownStyle(kBefore); !before.empty()) {
                    is.flex = before.substr(0, before.find('|'));
                    is.basis = before.substr(before.find('|') + 1);
                } else {
                    is.flex = p->ownStyle("flex");
                    is.basis = p->ownStyle("flex-basis");
                }
            }
            byName.emplace(nameOf(*p), all.size());
            all.push_back(std::move(is));
        }
    }
    for (const auto& is : all) release(*is.panel);

    const auto put = [&](const Written& place, Side side) {
        std::vector<Present*> found;
        Panel* front = nullptr;
        for (const auto& name : place.panels) {
            const auto [from, to] = byName.equal_range(name);
            const auto it = std::find_if(from, to, [&](const auto& e) { return !all[e.second].placed; });
            if (it == to) continue;
            Present& is = all[it->second];
            is.placed = true;
            if (name == place.front) front = is.panel.get();
            found.push_back(&is);
        }
        if (found.empty()) return;
        Panel& first = *found.front()->panel;
        first.setCollapsed(false);
        if (side == Side::None) undock(first, {place.x.value_or(24.f), place.y.value_or(24.f)});
        else dock(first, side);
        for (size_t i = 1; i < found.size(); ++i) dock(*found[i]->panel, first);
        select(front ? *front : first);

        Panel& box = stackOf(first) ? *stackOf(first) : first;
        if (side == Side::None) {
            box.setStyle("width", place.width ? px(*place.width) : "");
            box.setStyle("height", place.height ? px(*place.height) : "");
        } else {
            // A double click on the border still goes back to what the program gave it.
            const Present own = found.size() == 1 ? *found.front() : Present{};
            const bool sized = !place.flex.empty() || place.size;
            box.setStyle(kBefore, sized ? own.flex + "|" + own.basis : "");
            box.setStyle("flex", sized ? place.flex : own.flex);
            box.setStyle("flex-basis", !sized ? own.basis : place.size ? px(*place.size) : "");
        }
        box.setCollapsed(place.collapsed);
    };
    for (const auto& at : sides) {
        Element& r = *region(at.side);
        goBack(r);
        if (at.size && pixelsOf(r.ownStyle("flex-basis")) != at.size) {
            remember(r);
            r.setStyle("flex-basis", px(std::max(*at.size, 1.f)));
        }
        for (const auto& place : at.places) put(place, at.side);
    }
    for (const auto& place : floating) put(place, Side::None);

    for (auto& is : all) {
        if (is.placed) continue;
        const bool with = is.companion && is.companion->parent();
        if (with) {
            dock(*is.panel, *is.companion);
            if (!is.front) select(*is.companion);
        } else if (is.side == Side::None) {
            undock(*is.panel, is.at);
        } else {
            dock(*is.panel, is.side);
            is.panel->setStyle("flex", is.flex);
            is.panel->setStyle("flex-basis", is.basis);
        }
        is.placed = true;
    }
    Dock::update(0.f);
    touch();
    return true;
}

void Dock::rememberIn(std::filesystem::path file) {

    file_ = std::move(file);
    unwritable_ = false;
    if (std::ifstream in(file_, std::ios::binary); in) {
        setLayout({std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
    }
    saved_ = layout();
    touched_ = false;
}

void Dock::touch() {
    touched_ = !file_.empty();
    since_ = 0.f;
}

void Dock::save() {

    touched_ = false;
    auto text = layout();
    if (file_.empty() || text == saved_) return;
    std::error_code ec;
    if (file_.has_parent_path()) std::filesystem::create_directories(file_.parent_path(), ec);
    std::ofstream out(file_, std::ios::binary | std::ios::trunc);
    out << text << '\n';
    out.close();
    if (!out && !unwritable_) {
        unwritable_ = true;// once is enough
        THREEPP_LOG(kLog, Warn) << "the layout of a Dock cannot be kept in " << utils::pathToUtf8(file_);
    }
    saved_ = std::move(text);
}
