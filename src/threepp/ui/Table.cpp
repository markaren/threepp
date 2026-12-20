#include "threepp/ui/Table.hpp"

#include "threepp/ui/Document.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/ui/Menu.hpp"
#include "threepp/utils/NumberText.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>
#include <utility>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr float kPad = 20.f;      // of a cell, both sides together
    constexpr float kMark = 14.f;     // the arrow of the column that is sorted by
    constexpr float kLeast = 36.f, kMost = 320.f;
    constexpr size_t kSample = 100;   // rows that say how wide a column is

    std::string px(float v) { return utils::writeNumber(v, 2) + "px"; }

    bool digit(char c) { return c >= '0' && c <= '9'; }

    char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; }

    // "Axis 2" before "Axis 10", and "b" between "A" and "C".
    int compare(std::string_view a, std::string_view b) {
        size_t i = 0, k = 0;
        while (i < a.size() && k < b.size()) {
            if (digit(a[i]) && digit(b[k])) {
                while (i < a.size() && a[i] == '0') ++i;
                while (k < b.size() && b[k] == '0') ++k;
                const size_t from = i, start = k;
                while (i < a.size() && digit(a[i])) ++i;
                while (k < b.size() && digit(b[k])) ++k;
                if (i - from != k - start) return i - from < k - start ? -1 : 1;
                if (const int c = a.substr(from, i - from).compare(b.substr(start, k - start)); c != 0) return c;
                continue;
            }
            const auto x = static_cast<unsigned char>(lower(a[i++])), y = static_cast<unsigned char>(lower(b[k++]));
            if (x != y) return x < y ? -1 : 1;
        }
        return i < a.size() ? 1 : k < b.size() ? -1
                                               : 0;
    }

    bool within(const Element* element, const Element* ancestor) {
        for (; element; element = element->parent()) {
            if (element == ancestor) return true;
        }
        return false;
    }

}// namespace

// ---- Column ----------------------------------------------------------------------------------

Table::Column& Table::Column::setWidth(float width) {
    natural_ = width_ = std::max(width, kLeast);
    measured_ = true;
    sized_ = false;
    table_->columnsChanged_ = true;
    return *this;
}

Table::Column& Table::Column::setGrow(float share) {
    grow_ = std::max(0.f, share);
    table_->columnsChanged_ = true;
    return *this;
}

Table::Column& Table::Column::setAlign(TextAlign align) {
    align_ = align;
    table_->List::refresh();
    table_->headingsChanged_ = true;
    return *this;
}

Table::Column& Table::Column::setSortable(bool sortable) {
    sortable_ = sortable;
    table_->headingsChanged_ = true;
    return *this;
}

Table::Column& Table::Column::setClass(std::function<std::string(size_t)> classes) {
    classes_ = std::move(classes);
    table_->filled_ = false;
    return *this;
}

Table::Column& Table::Column::setContent(std::function<void(size_t, Element&)> fill) {
    content_ = std::move(fill);
    table_->List::refresh();
    return *this;
}

Table::Column& Table::Column::setTooltip(std::string text) {
    tooltip_ = std::move(text);
    table_->headingsChanged_ = true;
    return *this;
}

std::string Table::Column::textOf(size_t row) const {
    if (text_) return text_(row);
    double v = 0.0;
    if (value_) {
        Value value = value_(row);
        if (!value.isNumber) return std::move(value.text);
        v = value.number;
    } else {
        v = number_(row);
    }
    return std::isfinite(v) ? format(v, decimals_) : std::isnan(v) ? "" : v > 0 ? "\xE2\x88\x9E" : "-\xE2\x88\x9E";
}

// ---- What it is made of ------------------------------------------------------------------------

// Its box is given by the column and the row, so another text in it is no new layout.
class Table::Cell: public Element {

public:
    Cell(): Element("cell") {}

    Element& setText(std::string text) override {
        if (text == text_) return *this;
        text_ = std::move(text);
        markForPaint();
        return *this;
    }

    void handle(InputEvent& event) override {
        // What is cut off can be read in full.
        if (event.type != InputEvent::Type::PointerEnter || !children().empty()) return;
        const auto& l = style().layout;
        setTooltip(font().width(text_, l.fontSize, l.letterSpacing) > contentBox().w + 0.5f ? text_ : "");
    }
};

class Table::Heading: public Element {

public:
    Heading(Table& table, size_t column): Element("heading"), table_(table), column_(column) {
        const Column& c = *table.columns_[column];
        const TextAlign align = c.align_.value_or(c.numeric_ ? TextAlign::Right : TextAlign::Left);
        // The arrow is on the side that the names do not begin at.
        if (align == TextAlign::Right) add<Arrow>(*this);
        add<Label>(c.name_).addClass("ui-label");
        if (align != TextAlign::Right) add<Arrow>(*this);
        add<Edge>(*this);
        setStyle("justify-content", align == TextAlign::Right ? "flex-end" : align == TextAlign::Center ? "center" : "flex-start");
        setTooltip(c.tooltip_);
        setClass("ui-sortable", c.sortable_);
    }

    void handle(InputEvent& event) override {
        if (event.type == InputEvent::Type::PointerDown) pulled_ = false;
        // Where the border has been dragged, the release is no press on the name.
        if (event.type == InputEvent::Type::Click && event.target != edge() && !std::exchange(pulled_, false)) table_.press(column_);
    }

private:
    class Arrow: public Element {
    public:
        explicit Arrow(Heading& of): Element("arrow"), of_(of) {}
        Size measure(float) override { return {shown() ? 8.f : 0.f, 8.f}; }
        void update(float) override {
            const int now = shown() ? of_.table_.descending_ ? 2 : 1 : 0;
            if (now != was_) markForLayout();
            was_ = now;
        }
        void paint(Painter& painter, const Rect& c) override {
            if (!shown()) return;
            const Vector2 m = c.center();
            const float up = of_.table_.descending_ ? -1.f : 1.f;
            const Rgba& ink = style().looks.color;
            painter.polyline({{m.x - 3.5f, m.y + 2.f * up}, {m.x, m.y - 2.f * up}, {m.x + 3.5f, m.y + 2.f * up}}, 1.5f, ink);
        }

    private:
        Heading& of_;
        int was_{0};
        [[nodiscard]] bool shown() const { return of_.table_.sortedBy_ == of_.column_; }
    };

    // The border behind the column, which is dragged.
    class Edge: public Element {
    public:
        explicit Edge(Heading& of): Element("edge"), of_(of) {}
        void paint(Painter& painter, const Rect& c) override {
            const bool held = is(Hover) || is(Active);
            const float w = held ? 2.f : 1.f;
            painter.fill({c.right() - w, c.y, w, c.h}, style().looks.color);
        }
        void handle(InputEvent& event) override {
            switch (event.type) {
                case InputEvent::Type::PointerDown:
                    dragging_ = event.button == 0;
                    from_ = event.position.x + of_.table_.scrollOffsetX();
                    width_ = of_.bounds().w;
                    break;
                case InputEvent::Type::PointerMove:
                    if (!dragging_) break;
                    of_.pulled_ = true;
                    of_.table_.drag(of_.column_, width_ + event.position.x + of_.table_.scrollOffsetX() - from_);
                    break;
                case InputEvent::Type::PointerUp: dragging_ = false; break;
                case InputEvent::Type::DoubleClick: of_.table_.fit(of_.column_); break;
                default: break;
            }
        }

    private:
        Heading& of_;
        bool dragging_{false};
        float from_{0.f}, width_{0.f};
    };

    Table& table_;
    size_t column_;
    bool pulled_{false};

    [[nodiscard]] const Element* edge() const { return children().back().get(); }
};

// ---- Table -----------------------------------------------------------------------------------

int Table::compareText(std::string_view a, std::string_view b) { return compare(a, b); }

Table::Table(): List("table", 0, {}) {
    setFocusable(true);
    auto head = std::make_shared<Element>("head");
    head_ = head.get();
    insert(0, std::move(head));
    setFill([this](size_t, Element& row) {
        // It may have the address of one that is gone.
        made_[&row] = {};
        row.setStyle("width", px(total_));
        for (const auto& column : columns_) {
            auto& cell = row.add<Cell>();
            const TextAlign align = column->align_.value_or(column->numeric_ ? TextAlign::Right : TextAlign::Left);
            if (align != TextAlign::Left) cell.setStyle(align == TextAlign::Right ? "text-align: right; justify-content: flex-end" : "text-align: center; justify-content: center");
            cell.setStyle("width", px(column->width_));
        }
    });
}

float Table::headHeight() const { return head_->bounds().h; }

Table::Column& Table::add(std::string name) {
    columns_.push_back(std::make_unique<Column>());
    Column& column = *columns_.back();
    column.table_ = this;
    column.name_ = std::move(name);
    columnsChanged_ = headingsChanged_ = true;
    List::refresh();
    return column;
}

Table::Column& Table::addColumn(std::string name, std::function<std::string(size_t)> text) {
    Column& column = add(std::move(name));
    column.text_ = std::move(text);
    return column;
}

Table::Column& Table::addColumn(std::string name, std::function<double(size_t)> number, int decimals) {
    Column& column = add(std::move(name));
    column.number_ = std::move(number);
    column.numeric_ = true;
    column.decimals_ = decimals;
    return column;
}

Table::Column& Table::addValues(std::string name, std::function<Value(size_t)> value, int decimals) {
    Column& column = add(std::move(name));
    column.value_ = std::move(value);
    column.known_ = false;
    column.decimals_ = decimals;
    return column;
}

void Table::clearColumns() {
    columns_.clear();
    headings_.clear();
    head_->clear();
    unsort();
    columnsChanged_ = headingsChanged_ = true;
    List::refresh();
}

void Table::setCount(size_t count) {
    if (count == all_) return;
    all_ = count;
    arranged_ = false;
    if (std::ranges::any_of(selection_, [count](size_t row) { return row >= count; })) {
        auto left = selection_;
        std::erase_if(left, [count](size_t row) { return row >= count; });
        setSelection(left);
    }
    if (anchor_ && *anchor_ >= count) anchor_.reset();
    // Nobody is to ask for a row that is gone before the next frame.
    arrange();
}

void Table::setFilter(std::function<bool(size_t)> filter) {
    filter_ = std::move(filter);
    arranged_ = false;
}

void Table::refresh() {
    arranged_ = filled_ = false;
    List::refresh();
}

void Table::sortBy(size_t column, bool descending) {
    if (column >= columns_.size() || (sortedBy_ == column && descending_ == descending)) return;
    sortedBy_ = column;
    descending_ = descending;
    arranged_ = false;
}

void Table::unsort() {
    if (!sortedBy_) return;
    sortedBy_.reset();
    descending_ = false;
    arranged_ = false;
}

// One way, the other way, and back to the order of the program.
void Table::press(size_t column) {
    if (!columns_[column]->sortable_) return;
    if (sortedBy_ != column) sortBy(column);
    else if (!descending_) sortBy(column, true);
    else unsort();
    changed();
}

void Table::arrange() {

    if (arranged_) return;
    arranged_ = true;
    filled_ = false;

    plain_ = !filter_ && !sortedBy_;
    order_.clear();
    placeOf_.clear();
    if (!plain_) {
        order_.reserve(all_);
        for (size_t i = 0; i < all_; ++i) {
            if (!filter_ || filter_(i)) order_.push_back(i);
        }
        if (sortedBy_) {
            const Column& by = *columns_[*sortedBy_];
            // Asked once for each, and what has nothing to be sorted by goes to the end.
            const auto sort = [&](const auto& keys, const auto& empty, const auto& less) {
                const auto end = std::stable_partition(order_.begin(), order_.end(), [&](size_t i) { return !empty(keys[i]); });
                std::stable_sort(order_.begin(), end, [&](size_t a, size_t b) { return descending_ ? less(keys[b], keys[a]) : less(keys[a], keys[b]); });
            };
            if (by.number_) {
                std::vector<double> keys(all_);
                for (const size_t i : order_) keys[i] = by.number_(i);
                sort(keys, [](double v) { return std::isnan(v); }, [](double a, double b) { return a < b; });
            } else if (by.value_) {
                std::vector<Value> keys(all_);
                for (const size_t i : order_) keys[i] = by.value_(i);
                // Numbers before texts, where there are both.
                sort(keys, [](const Value& v) { return v.empty(); }, [](const Value& a, const Value& b) {
                    return a.isNumber != b.isNumber ? a.isNumber : a.isNumber ? a.number < b.number : compare(a.text, b.text) < 0;
                });
            } else {
                std::vector<std::string> keys(all_);
                for (const size_t i : order_) keys[i] = by.textOf(i);
                sort(keys, [](const std::string& s) { return s.empty(); }, [](const std::string& a, const std::string& b) { return compare(a, b) < 0; });
            }
        }
        placeOf_.assign(all_, all_);
        for (size_t i = 0; i < order_.size(); ++i) placeOf_[order_[i]] = i;
    }
    List::setCount(plain_ ? all_ : order_.size());
}

std::optional<size_t> Table::placeOf(size_t row) const {
    if (row >= all_) return std::nullopt;
    if (plain_) return row;
    return placeOf_[row] < order_.size() ? std::optional(placeOf_[row]) : std::nullopt;
}

std::optional<size_t> Table::rowOf(const Element* element) const {
    const size_t place = rowAt(element);
    return place < List::count() ? std::optional(rowAtPlace(place)) : std::nullopt;
}

std::optional<size_t> Table::rowAtPointer() const {
    return document() ? rowOf(document()->elementAt(document()->pointer())) : std::nullopt;
}

Element* Table::row(size_t row) const {
    const auto place = placeOf(row);
    return place ? List::row(*place) : nullptr;
}

void Table::scrollToRow(size_t row) {
    arrange();
    if (const auto place = placeOf(row)) List::scrollToRow(*place);
}

// ---- Columns ---------------------------------------------------------------------------------

float Table::textWidth(const std::string& text) const {
    const auto& l = style().layout;
    return font().width(text, l.fontSize, l.letterSpacing);
}

// Those without a width of their own get one when there are rows to see it by.
void Table::measureColumns() {
    const size_t n = std::min(List::count(), kSample);
    for (const auto& column : columns_) {
        for (size_t i = 0; i < n && !column->known_; ++i) {
            const Value value = column->value_(rowAtPlace(i));
            if (value.empty() && !value.isNumber) continue;
            column->known_ = true;
            if (!value.isNumber) continue;
            column->numeric_ = headingsChanged_ = true;
            List::refresh();
        }
        if (column->measured_) continue;
        float w = textWidth(column->name_) + kMark;
        for (size_t i = 0; i < n; ++i) w = std::max(w, textWidth(column->textOf(rowAtPlace(i))));
        w = std::clamp(std::ceil(w) + kPad, kLeast, kMost);
        column->measured_ = n > 0;
        columnsChanged_ |= w != column->natural_;
        column->natural_ = w;
    }
}

void Table::placeColumns() {

    if (headingsChanged_) {
        headingsChanged_ = false;
        columnsChanged_ = true;
        head_->clear();
        headings_.clear();
        for (size_t i = 0; i < columns_.size(); ++i) headings_.push_back(&head_->add<Heading>(*this, i));
    }

    const float room = contentBox().w;
    if (!columnsChanged_ && room == laidOutFor_) return;
    columnsChanged_ = false;
    laidOutFor_ = room;

    // What is left goes to those that grow.
    float sum = 0.f, shares = 0.f;
    for (const auto& column : columns_) {
        column->width_ = column->natural_;
        sum += column->width_;
        if (!column->sized_) shares += column->grow_;
    }
    const bool asked = std::ranges::any_of(columns_, [](const auto& c) { return c->grow_ > 0.f; });
    if (const float left = room - sum; left > 0.f) {
        if (shares > 0.f) {
            for (const auto& column : columns_) {
                if (!column->sized_) column->width_ += left * column->grow_ / shares;
            }
            sum = room;
        } else if (!asked) {
            const auto first = std::ranges::find_if(columns_, [](const auto& c) { return !c->numeric_; });
            if (first != columns_.end() && !(*first)->sized_) {
                (*first)->width_ += left;
                sum = room;
            }
        }
    }

    total_ = std::max(sum, room);
    head_->setStyle("width", px(total_));
    for (size_t i = 0; i < columns_.size(); ++i) headings_[i]->setStyle("width", px(columns_[i]->width_));
    for (size_t place = firstShown(); place < firstShown() + List::shownCount(); ++place) {
        Element& row = *List::row(place);
        row.setStyle("width", px(total_));
        const auto& cells = row.children();
        if (cells.size() != columns_.size()) continue;
        for (size_t i = 0; i < cells.size(); ++i) cells[i]->setStyle("width", px(columns_[i]->width_));
    }
}

void Table::drag(size_t column, float width) {
    Column& c = *columns_[column];
    c.natural_ = std::max(width, kLeast);
    c.measured_ = c.sized_ = true;
    columnsChanged_ = true;
}

// As wide as what is seen of it.
void Table::fit(size_t column) {
    Column& c = *columns_[column];
    float w = textWidth(c.name_) + kMark;
    for (size_t place = firstShown(); place < std::min(firstShown() + List::shownCount(), List::count()); ++place) {
        w = std::max(w, textWidth(c.textOf(rowAtPlace(place))));
    }
    drag(column, std::ceil(w) + kPad);
    changed();
}

// ---- Rows ------------------------------------------------------------------------------------

void Table::fillRows() {

    std::erase_if(made_, [this](const auto& entry) { return !isRow(entry.first); });
    for (size_t place = firstShown(); place < firstShown() + List::shownCount() && place < List::count(); ++place) {

        Element& element = *List::row(place);
        const size_t row = rowAtPlace(place);
        Made& made = made_[&element];
        const bool other = made.row != row;
        element.setClass("ui-selected", chosen_.contains(row));
        element.setClass("ui-current", !selection_.empty() && selection_.back() == row);
        element.setClass("ui-odd", place % 2 == 1);
        if (!other && !live_ && filled_) continue;

        const auto classes = [](Element& of, std::string& before, std::string now) {
            if (before == now) return;
            if (!before.empty()) of.removeClass(before);
            if (!now.empty()) of.addClass(now);
            before = std::move(now);
        };
        if (rowClass_ || !made.rowClass.empty()) classes(element, made.rowClass, rowClass_ ? rowClass_(row) : "");
        made.classes.resize(columns_.size());
        const auto cells = element.children();// a row may be filled anew by what a column calls
        for (size_t i = 0; i < columns_.size() && i < cells.size(); ++i) {
            const Column& column = *columns_[i];
            if (column.content_) {
                if (other) {
                    cells[i]->clear();
                    column.content_(row, *cells[i]);
                }
            } else {
                cells[i]->setText(column.textOf(row));
            }
            if (column.classes_ || !made.classes[i].empty()) classes(*cells[i], made.classes[i], column.classes_ ? column.classes_(row) : "");
        }
        made.row = row;
    }
    filled_ = true;
}

Table& Table::setRowClass(std::function<std::string(size_t)> classes) {
    rowClass_ = std::move(classes);
    filled_ = false;
    return *this;
}

void Table::update(float dt) {

    arrange();
    measureColumns();
    placeColumns();
    List::update(dt);
    fillRows();
}

// ---- Selection -------------------------------------------------------------------------------

std::optional<size_t> Table::selected() const { return selection_.empty() ? std::nullopt : std::optional(selection_.back()); }

void Table::setSelected(std::optional<size_t> row) { setSelection(row ? std::vector{*row} : std::vector<size_t>{}); }

void Table::setSelection(const std::vector<size_t>& rows) {
    selection_ = rows;
    std::erase_if(selection_, [this](size_t row) { return row >= all_; });
    chosen_ = {selection_.begin(), selection_.end()};
    if (!anchor_ || !chosen_.contains(*anchor_)) anchor_ = selected();
}

Table& Table::onSelect(std::function<void(size_t)> handler) {
    select_ = std::move(handler);
    return *this;
}

Table& Table::onSelection(std::function<void(const std::vector<size_t>&)> handler) {
    selectAll_ = std::move(handler);
    return *this;
}

Table& Table::onActivate(std::function<void(size_t)> handler) {
    activate_ = std::move(handler);
    return *this;
}

Table& Table::setMenu(std::function<void(std::optional<size_t>, Menu&)> fill) {
    menu_ = std::move(fill);
    setContextMenu([this](Menu& menu) {
        if (menu_) menu_(rowAtPointer(), menu);
    });
    return *this;
}

void Table::choose(size_t place) {
    if (place >= List::count()) return;
    List::scrollToRow(place);
    anchor_ = rowAtPlace(place);
    select({*anchor_});
}

void Table::chooseRange(size_t place) {
    if (place >= List::count()) return;
    const auto from = anchor_ ? placeOf(*anchor_) : std::nullopt;
    if (!from) return choose(place);// the filter has taken it away
    List::scrollToRow(place);
    std::vector<size_t> rows;
    for (size_t i = *from;; i < place ? ++i : --i) {
        rows.push_back(rowAtPlace(i));
        if (i == place) break;
    }
    select(std::move(rows));
}

// As the user did it.
void Table::select(std::vector<size_t> rows) {
    if (rows == selection_) return;
    const auto before = selected(), anchor = anchor_;
    setSelection(rows);
    anchor_ = anchor;
    if (selectAll_) selectAll_(rows);
    if (select_ && !rows.empty() && before != rows.back()) select_(rows.back());
}

std::string Table::selectedText() const {

    std::vector<size_t> places;
    for (const size_t row : selection_) {
        if (const auto place = placeOf(row)) places.push_back(*place);
    }
    std::ranges::sort(places);
    std::string out;
    for (const size_t place : places) {
        for (size_t i = 0; i < columns_.size(); ++i) {
            if (i > 0) out += '\t';
            // A tab or a new line of its own would begin another cell.
            for (const char c : columns_[i]->textOf(rowAtPlace(place))) out += c == '\t' || c == '\n' || c == '\r' ? ' ' : c;
        }
        out += '\n';
    }
    return out;
}

void Table::handle(InputEvent& event) {

    using Type = InputEvent::Type;
    const bool control = event.mods & (InputEvent::Control | InputEvent::Super), shift = event.mods & InputEvent::Shift;

    if (event.type == Type::PointerDown) {

        single_.reset();
        if (within(event.target, head_)) return;
        const auto row = rowOf(event.target);
        if (!row) return;
        if (multiple_ && event.button == 0 && shift) chooseRange(*placeOf(*row));
        else if (multiple_ && event.button == 0 && control) {
            auto rows = selection_;
            if (!std::erase(rows, *row)) rows.push_back(*row);
            anchor_ = *row;
            select(std::move(rows));
        } else if (selection_.size() > 1 && chosen_.contains(*row)) {
            // Of several, all of them still, until it turns out to have been a click.
            if (event.button == 0) single_ = *row;
        } else choose(*placeOf(*row));

    } else if (event.type == Type::Click) {

        if (const auto row = std::exchange(single_, std::nullopt); row && row == rowOf(event.target)) choose(*placeOf(*row));

    } else if (event.type == Type::DoubleClick) {

        if (const auto row = rowOf(event.target); row && activate_) activate_(*row);

    } else if (event.type == Type::KeyDown && event.target == this) {

        event.handled = true;
        const size_t n = List::count();
        const auto at = selection_.empty() ? std::nullopt : placeOf(selection_.back());
        const auto page = static_cast<size_t>(std::max(1.f, std::floor(rowsHeight() / rowHeight()) - 1.f));
        const auto go = [&](size_t to) {
            if (n == 0) return;
            multiple_ && shift ? chooseRange(std::min(to, n - 1)) : choose(std::min(to, n - 1));
        };
        if (control && event.key == Key::C) {
            if (!selection_.empty() && document()) document()->setClipboard(selectedText());
        } else if (control && event.key == Key::A && multiple_) {
            std::vector<size_t> rows(n);
            for (size_t i = 0; i < n; ++i) rows[i] = rowAtPlace(i);
            select(std::move(rows));
        } else if (control) event.handled = false;
        else if (event.key == Key::DOWN) go(at ? *at + 1 : 0);
        else if (event.key == Key::UP) go(at && *at > 0 ? *at - 1 : 0);
        else if (event.key == Key::PAGE_DOWN) go(at ? *at + page : page);
        else if (event.key == Key::PAGE_UP) go(at && *at > page ? *at - page : 0);
        else if (event.key == Key::HOME) go(0);
        else if (event.key == Key::END) go(n);
        else if (event.key == Key::RIGHT) scrollToX(scrollOffsetX() + 60.f, true);
        else if (event.key == Key::LEFT) scrollToX(scrollOffsetX() - 60.f, true);
        else if (event.key == Key::ENTER && at && activate_) activate_(selection_.back());
        else event.handled = false;
    }
}
