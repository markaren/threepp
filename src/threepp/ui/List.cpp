
#include "threepp/ui/List.hpp"

#include "threepp/ui/Document.hpp"
#include "threepp/ui/Menu.hpp"
#include "threepp/utils/NumberText.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr size_t kMore = 4;       // rows above and below those that are seen
    constexpr float kOpensAfter = 0.6f;// seconds something is held over a closed branch

    std::string px(float v) { return utils::writeNumber(v) + "px"; }

}// namespace

// ---- List ------------------------------------------------------------------------------------

List::List(size_t count, Fill fill): List("list", count, std::move(fill)) {}

List::List(std::string type, size_t count, Fill fill): Element(std::move(type)), count_(count), fill_(std::move(fill)) {
    before_ = &add<Element>("space");
    after_ = &add<Element>("space");
}

void List::setCount(size_t count) {
    if (count == count_) return;
    count_ = count;
    markForLayout();
}

void List::clear() {
    for (Element* r : rows_) r->remove();
    rows_.clear();
    setCount(0);
}

void List::setFill(Fill fill) {
    fill_ = std::move(fill);
    stale_ = true;
}

void List::setRowHeight(float height) {
    rowHeight_ = std::max(1.f, height);
    stale_ = true;
}

void List::refresh() { stale_ = true; }

void List::scrollToRow(size_t index) {
    wanted_ = index;
    tries_ = 3;
}

Element* List::row(size_t index) const {
    return index >= first_ && index < first_ + rows_.size() ? rows_[index - first_] : nullptr;
}

size_t List::rowAt(const Element* element) const {
    while (element && element->parent() != this) element = element->parent();
    const auto it = std::ranges::find(rows_, element);
    return !element || it == rows_.end() ? count_ : first_ + static_cast<size_t>(it - rows_.begin());
}

bool List::isRow(const Element* element) const {
    return std::ranges::find(rows_, element) != rows_.end();
}

void List::sync() {

    if (const float room = rowsHeight(); wanted_ && count_ > 0 && room > 0.f) {
        const float top = static_cast<float>(std::min(*wanted_, count_ - 1)) * rowHeight_;
        const float to = std::clamp(scrollOffset(), std::max(0.f, top + rowHeight_ - room), top);
        if (to != scrollOffset()) scrollTo(to);
        // Rows that are new have not been laid out, so it cannot go that far yet.
        if (std::abs(scrollOffset() - to) < 1.f || --tries_ <= 0) wanted_.reset();
        else markForLayout();
    }

    // Before it has been laid out, its height is a guess.
    const float height = rowsHeight() > 0.f ? rowsHeight() : 600.f;
    const float offset = std::min(scrollOffset(), std::max(0.f, static_cast<float>(count_) * rowHeight_ - height));
    const auto top = static_cast<size_t>(offset / rowHeight_);
    const size_t first = std::min(top > kMore ? top - kMore : 0, count_);
    const size_t last = std::min(count_, top + static_cast<size_t>(std::ceil(height / rowHeight_)) + 1 + kMore);

    if (stale_ || first >= first_ + rows_.size() || last <= first_) {
        stale_ = false;
        for (Element* r : rows_) r->remove();
        rows_.clear();
        first_ = first;
    }
    while (!rows_.empty() && first_ < first) {
        rows_.front()->remove();
        rows_.erase(rows_.begin());
        ++first_;
    }
    while (!rows_.empty() && first_ + rows_.size() > last) {
        rows_.back()->remove();
        rows_.pop_back();
    }
    const auto begin = static_cast<size_t>(std::ranges::find_if(children(), [this](const auto& c) { return c.get() == before_; }) - children().begin()) + 1;
    const auto make = [&](size_t index, size_t at) {
        auto row = std::make_shared<Element>("entry");
        row->setStyle("height", px(rowHeight_));
        Element* r = row.get();
        insert(begin + at, std::move(row));
        rows_.insert(rows_.begin() + static_cast<std::ptrdiff_t>(at), r);
        if (fill_) fill_(index, *r);
    };
    while (first_ > first) {
        --first_;
        make(first_, 0);
    }
    while (first_ + rows_.size() < last) make(first_ + rows_.size(), rows_.size());

    before_->setStyle("height", px(static_cast<float>(first_) * rowHeight_));
    after_->setStyle("height", px(static_cast<float>(count_ - first_ - rows_.size()) * rowHeight_));
}

void List::update(float) {

    const float all = static_cast<float>(count_) * rowHeight_, room = rowsHeight();
    if (following_ && room > 0.f) {
        if (scrollOffset() < lastOffset_ - 0.5f) atEnd_ = false;// the user has gone up
        if (scrollOffset() + room >= all - 1.f) atEnd_ = true;
        // Not if it is there: the user's scrolling may just be beginning.
        if (const float end = std::max(0.f, all - room); atEnd_ && scrollOffset() < end - 0.5f) scrollTo(end);
        lastOffset_ = scrollOffset();
    }
    sync();
}

// ---- Tree ------------------------------------------------------------------------------------

namespace {

    // The arrow in front of what can be opened.
    class Fold: public Element {
    public:
        Fold(bool branch, bool open): Element("fold"), branch_(branch), open_(open) {}
        Size measure(float) override { return {12.f, 12.f}; }
        void paint(Painter& painter, const Rect& c) override {
            if (!branch_) return;
            const Vector2 m = c.center();
            const Rgba ink = style().looks.color.faded(0.75f);
            if (open_) painter.polyline({{m.x - 3.5f, m.y - 2.f}, {m.x, m.y + 2.f}, {m.x + 3.5f, m.y - 2.f}}, 1.5f, ink);
            else painter.polyline({{m.x - 2.f, m.y - 3.5f}, {m.x + 2.f, m.y}, {m.x - 2.f, m.y + 3.5f}}, 1.5f, ink);
        }

    private:
        bool branch_, open_;
    };

    bool within(const Element* element, const Element* ancestor) {
        for (; element; element = element->parent()) {
            if (element == ancestor) return true;
        }
        return false;
    }

}// namespace

Tree::Tree(): List("tree", 0, {}) {
    setFocusable(true);
    // A new row may have the address of one that is gone.
    setFill([this](size_t, Element& row) { shown_.erase(&row); });
}

Tree& Tree::setChildren(std::function<std::vector<Id>(Id)> children) {
    children_ = std::move(children);
    asked_ = false;
    return *this;
}

Tree& Tree::setRow(std::function<void(Id, Row&)> row) {
    describe_ = std::move(row);
    asked_ = false;
    return *this;
}

void Tree::refresh() { asked_ = false; }

void Tree::list(const std::vector<Id>& ids, int depth) {
    for (const Id id : ids) {
        const auto below = children_(id);
        const bool branch = !below.empty();
        const auto known = open_.find(id);
        const bool open = branch && (known != open_.end() ? known->second : depth + 1 < levels_);
        nodes_.push_back({id, depth, branch, open});
        if (open) list(below, depth + 1);
    }
}

void Tree::ask() {
    nodes_.clear();
    if (children_) list(children_(0), 0);
    setCount(nodes_.size());
    asked_ = true;
}

size_t Tree::indexOf(Id id) const {
    const auto it = std::ranges::find(nodes_, id, &Node::id);
    return static_cast<size_t>(it - nodes_.begin());
}

Tree::Id Tree::idAt(const Element* element) const {
    const size_t index = rowAt(element);
    return index < nodes_.size() ? nodes_[index].id : 0;
}

Tree::Id Tree::idAtPointer() const { return document() ? idAt(document()->elementAt(document()->pointer())) : 0; }

bool Tree::holds(Id outer, Id inner) const {
    if (outer == inner) return true;
    for (const Id id : children_(outer)) {
        if (holds(id, inner)) return true;
    }
    return false;
}

void Tree::fill(Element& row, const Shown& what) {

    row.clear();
    row.setStyle("padding-left", px(6.f + indent_ * static_cast<float>(what.node.depth)));
    auto& fold = row.add<Fold>(what.node.branch, what.node.open);
    if (what.node.branch) {
        fold.on(InputEvent::Type::PointerDown, [this, id = what.node.id, open = what.node.open](InputEvent& event) {
            if (event.button != 0) return;
            event.stopPropagation();
            setOpen(id, !open);
        });
        // Nor is it a click on the row.
        fold.on(InputEvent::Type::Click, [](InputEvent& event) { event.stopPropagation(); });
        fold.on(InputEvent::Type::DoubleClick, [](InputEvent& event) { event.stopPropagation(); });
    }
    if (what.row.icon) row.add<ImageView>(what.row.icon).setStyle("width: 14px; height: 14px");
    if (what.node.id == renaming_) {
        const bool begun = name_.has_value();
        if (!begun) name_ = what.row.text;
        auto& field = row.add<TextField>(*name_);
        field.addClass("ui-rename");
        field.onChange([this, id = what.node.id](const std::string& text) {
            if (renaming_ == id) name_ = text;
        });
        field.on(InputEvent::Type::KeyDown, [this, id = what.node.id](InputEvent& event) {
            if (event.key != Key::ENTER && event.key != Key::ESCAPE) return;
            event.stopPropagation();
            event.handled = true;
            if (renaming_ == id) endRename(event.key == Key::ENTER, true);
        });
        field.on(InputEvent::Type::Blur, [this, id = what.node.id](InputEvent&) {
            if (renaming_ == id) endRename(true);
        });
        field.on(InputEvent::Type::Click, [](InputEvent& event) { event.stopPropagation(); });
        field.on(InputEvent::Type::DoubleClick, [](InputEvent& event) { event.stopPropagation(); });
        field.focus();
        if (!begun) field.selectAll();
    } else {
        row.add<Label>(what.row.text).addClass("ui-label");
    }
    if (!what.row.note.empty()) row.add<Label>(what.row.note).addClass("ui-note");
    row.setTooltip(what.row.tooltip);
}

void Tree::update(float dt) {

    if (live_ || !asked_) ask();
    if (renaming_ && indexOf(renaming_) >= nodes_.size()) endRename(false);// it is gone
    sync();
    // Scrolled out of sight, its field has been left.
    if (name_ && !row(indexOf(renaming_))) endRename(true);

    // Rows that are gone (sync() has deleted them), and those that should look otherwise.
    std::erase_if(shown_, [&](const auto& entry) { return !isRow(entry.first); });
    for (size_t i = firstShown(); i < firstShown() + shownCount() && i < nodes_.size(); ++i) {
        Element& element = *row(i);
        Shown now{nodes_[i], {}};
        if (describe_) describe_(now.node.id, now.row);
        const bool selected = chosen_.contains(now.node.id) || now.row.selected;
        element.setClass("ui-selected", selected);
        element.setClass("ui-current", now.node.id == selected_);
        const auto it = shown_.find(&element);
        const bool typing = now.node.id == renaming_;
        const bool typed = it != shown_.end() && element.hasClass("ui-renaming");
        if (it != shown_.end() && it->second == now && typing == typed) continue;
        if (typing && typed && it->second.node == now.node) continue;// not under the caret
        if (it != shown_.end() && !it->second.row.className.empty()) element.removeClass(it->second.row.className);
        if (!now.row.className.empty()) element.addClass(now.row.className);
        element.setClass("ui-renaming", typing);
        fill(element, now);
        shown_[&element] = std::move(now);
    }

    // Something held over a closed branch opens it.
    const Id over = document() && document()->dragged() ? idAtPointer() : 0;
    overFor_ = over && over == over_ ? overFor_ + dt : 0.f;
    over_ = over;
    if (overFor_ > kOpensAfter) {
        const size_t i = indexOf(over);
        if (i < nodes_.size() && nodes_[i].branch && !nodes_[i].open) setOpen(over, true);
        overFor_ = 0.f;
    }
}

void Tree::setSelected(Id id) { setSelection(id ? std::vector{id} : std::vector<Id>{}); }

void Tree::setSelection(const std::vector<Id>& ids) {
    if (ids == selection_) return;
    selection_ = ids;
    chosen_ = {ids.begin(), ids.end()};
    selected_ = ids.empty() ? 0 : ids.back();
    if (!chosen_.contains(anchor_)) anchor_ = selected_;
}

Tree& Tree::onSelect(std::function<void(Id)> handler) {
    select_ = std::move(handler);
    return *this;
}

Tree& Tree::onSelection(std::function<void(const std::vector<Id>&)> handler) {
    selectAll_ = std::move(handler);
    return *this;
}

Tree& Tree::onActivate(std::function<void(Id)> handler) {
    activate_ = std::move(handler);
    return *this;
}

bool Tree::isOpen(Id id) const {
    const size_t i = indexOf(id);
    return i < nodes_.size() && nodes_[i].open;
}

void Tree::setOpen(Id id, bool open) {
    open_[id] = open;
    asked_ = false;
}

bool Tree::reveal(Id id) {

    if (!children_) return false;
    // The way down to it.
    std::vector<Id> path;
    const std::function<bool(Id)> look = [&](Id parent) {
        for (const Id child : children_(parent)) {
            if (child == id) return true;
            path.push_back(child);
            if (look(child)) return true;
            path.pop_back();
        }
        return false;
    };
    if (!look(0)) return false;
    for (const Id up : path) open_[up] = true;
    ask();
    sync();
    scrollToRow(indexOf(id));
    return true;
}

Tree& Tree::onRename(std::function<void(Id, const std::string&)> handler) {
    renamed_ = std::move(handler);
    return *this;
}

void Tree::rename(Id id) {
    if (id == renaming_) return;
    endRename(true);
    if (renamed_ && reveal(id)) renaming_ = id;
}

void Tree::endRename(bool keep, bool byKey) {
    const Id id = std::exchange(renaming_, 0);
    const auto name = std::exchange(name_, std::nullopt);
    if (byKey && document()) document()->focus(this);
    if (keep && name && !name->empty() && renamed_) renamed_(id, *name);
}

Tree& Tree::setMenu(std::function<void(Id, Menu&)> fill) {
    menu_ = std::move(fill);
    setContextMenu([this](Menu& menu) {
        if (menu_) menu_(idAtPointer(), menu);
    });
    return *this;
}

Tree& Tree::setMovable(std::function<void(Id, Id)> move, std::function<bool(Id, Id)> accepts, std::string kind) {

    setDraggable([this, kind]() -> std::optional<DragData> {
        if (!pressed_ || renaming_) return std::nullopt;
        Row row;
        if (describe_) describe_(pressed_, row);
        if (const size_t others = with(pressed_).size() - 1) row.text += " +" + std::to_string(others);
        return DragData{kind, pressed_, row.text};
    });
    onDrop(
            kind, [this, move](const DragData& data) { move(std::any_cast<Id>(data.value), idAtPointer()); },
            [this, accepts](const DragData& data) {
                const auto* what = std::any_cast<Id>(&data.value);
                const Id onto = idAtPointer();
                if (!what) return false;
                const auto all = with(*what);
                if (onto && std::any_of(all.begin(), all.end(), [&](Id id) { return holds(id, onto); })) return false;
                return !accepts || accepts(*what, onto);
            });
    return *this;
}

Element* Tree::dropMark() {
    const size_t index = document() ? rowAt(document()->elementAt(document()->pointer())) : count();
    Element* at = index < nodes_.size() ? row(index) : nullptr;
    return at ? at : this;
}

void Tree::choose(size_t index) {
    if (index >= nodes_.size()) return;
    scrollToRow(index);
    anchor_ = nodes_[index].id;
    select({anchor_});
}

void Tree::chooseRange(size_t index) {
    if (index >= nodes_.size()) return;
    size_t from = indexOf(anchor_);
    // It may be in a branch that has been closed since.
    if (from >= nodes_.size()) from = std::min(indexOf(selected_), nodes_.size());
    if (from >= nodes_.size()) return choose(index);
    anchor_ = nodes_[from].id;
    scrollToRow(index);
    std::vector<Id> ids;
    for (size_t i = from;; i < index ? ++i : --i) {
        ids.push_back(nodes_[i].id);
        if (i == index) break;
    }
    select(std::move(ids));
}

void Tree::select(std::vector<Id> ids) {
    if (ids == selection_) return;
    const Id before = selected_;
    setSelection(ids);
    if (selectAll_) selectAll_(ids);
    if (select_ && !ids.empty() && ids.back() != before) select_(ids.back());
}

std::vector<Tree::Id> Tree::with(Id id) const {
    return chosen_.contains(id) ? selection_ : std::vector{id};
}

void Tree::handle(InputEvent& event) {

    switch (event.type) {
        case InputEvent::Type::PointerDown:
            // On the press, so that what is dragged or has its menu opened is selected.
            pressed_ = idAt(event.target);
            single_ = 0;
            if (!pressed_) break;
            if (multiple_ && event.button == 0 && event.mods & InputEvent::Shift) chooseRange(indexOf(pressed_));
            else if (multiple_ && event.button == 0 && event.mods & (InputEvent::Control | InputEvent::Super)) {
                auto ids = selection_;
                if (!std::erase(ids, pressed_)) ids.push_back(pressed_);
                anchor_ = pressed_;
                select(std::move(ids));
            } else if (selection_.size() > 1 && chosen_.contains(pressed_)) {
                // It is about all of them still, and this is the one in front.
                auto ids = selection_;
                std::erase(ids, pressed_);
                ids.push_back(pressed_);
                anchor_ = pressed_;
                if (event.button == 0) single_ = pressed_;
                select(std::move(ids));
            } else choose(indexOf(pressed_));
            break;
        case InputEvent::Type::Click:
            if (const Id id = std::exchange(single_, 0); id && id == idAt(event.target)) choose(indexOf(id));
            break;
        case InputEvent::Type::DoubleClick:
            if (const Id id = idAt(event.target)) {
                if (activate_) activate_(id);
                else setOpen(id, !isOpen(id));
            }
            break;
        case InputEvent::Type::KeyDown: {
            if (event.target != this || nodes_.empty()) break;
            const size_t at = indexOf(selected_);
            const bool any = at < nodes_.size();
            event.handled = true;
            const auto go = [&](size_t to) { multiple_ && event.mods & InputEvent::Shift ? chooseRange(to) : choose(to); };
            if (event.key == Key::DOWN) go(any ? std::min(at + 1, nodes_.size() - 1) : 0);
            else if (event.key == Key::UP) go(any && at > 0 ? at - 1 : 0);
            else if (event.key == Key::HOME) go(0);
            else if (event.key == Key::END) go(nodes_.size() - 1);
            else if (event.key == Key::RIGHT && any) {
                if (nodes_[at].branch && !nodes_[at].open) setOpen(selected_, true);
                else if (nodes_[at].open) choose(at + 1);
            } else if (event.key == Key::LEFT && any) {
                if (nodes_[at].open) setOpen(selected_, false);
                else {
                    size_t up = at;
                    while (up > 0 && nodes_[up].depth >= nodes_[at].depth) --up;
                    if (nodes_[up].depth < nodes_[at].depth) choose(up);
                }
            } else if (event.key == Key::ENTER && any && activate_) activate_(selected_);
            else if (event.key == Key::F2 && any && renamed_) rename(selected_);
            else event.handled = false;
            break;
        }
        default: break;
    }
}
