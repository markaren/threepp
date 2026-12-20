// Things in rows, with a column for each of what there is to say about them.
//
//   auto& table = panel.body().add<ui::Table>();
//   table.addColumn("Sensor", [&](size_t i) { return sensors[i].name; });
//   table.addColumn("Rate [Hz]", [&](size_t i) { return sensors[i].rate; }, 1);
//   table.setCount(sensors.size());
//   table.onSelect([&](size_t i) { show(sensors[i]); });
//
// A press on the name of a column sorts by it. The border behind the name is dragged
// to make the column wider, and a double click there fits it to what is in it. Where the
// columns are wider than the table it is scrolled sideways.

#ifndef THREEPP_UI_TABLE_HPP
#define THREEPP_UI_TABLE_HPP

#include "threepp/ui/List.hpp"

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace threepp::ui {

    // Type "table"; its rows are of type "entry" and what is in them of type "cell", under
    // a "head" of "heading"s. Only the rows that are seen exist.
    //
    // A row goes by its number in the program's data, 0 to count() - 1, wherever it is
    // shown. The columns are asked for the rows that are seen, every frame, so those are
    // never behind. The order is made when there are other rows or another column to sort
    // by, and at refresh().
    class Table: public List {

    protected:
        // What a cell says where only the answer tells whether that is a number.
        struct Value {
            std::string text;
            double number{std::numeric_limits<double>::quiet_NaN()};
            bool isNumber{false};
            [[nodiscard]] bool empty() const { return isNumber ? number != number : text.empty(); }
        };

    public:
        class Column {

        public:
            // In UI units. Without it the column is as wide as the first rows need.
            Column& setWidth(float width);
            // A share of the room that the columns leave. Without one for any column it goes
            // to the first one of text. A column that the user has dragged keeps its size.
            Column& setGrow(float share);
            // Numbers are at the right, and all else at the left.
            Column& setAlign(TextAlign align);
            Column& setSortable(bool sortable);
            // Classes of the cell, for a stylesheet: `cell.late { color: var(--danger) }`.
            Column& setClass(std::function<std::string(size_t row)> classes);
            // Something of your own in the cell and not the text, which it is still sorted by:
            // a button, a progress. Called when the row comes into sight, and at refresh().
            Column& setContent(std::function<void(size_t row, Element& cell)> fill);
            Column& setTooltip(std::string text);

            [[nodiscard]] const std::string& name() const { return name_; }
            [[nodiscard]] float width() const { return width_; }

        private:
            friend class Table;

            Table* table_{nullptr};
            std::string name_, tooltip_;
            std::function<std::string(size_t)> text_;
            std::function<double(size_t)> number_;
            std::function<Value(size_t)> value_;
            bool numeric_{false}, known_{true};// known: which of the two value_ gives
            int decimals_{-1};
            std::function<std::string(size_t)> classes_;
            std::function<void(size_t, Element&)> content_;
            std::optional<TextAlign> align_;
            float natural_{0.f}, width_{0.f}, grow_{0.f};// without and with a share of the room that is left
            bool measured_{false}, sized_{false};        // by what is in it or the program; by the user
            bool sortable_{true};

            [[nodiscard]] std::string textOf(size_t row) const;
        };

        Table();

        // The order text is sorted in: "Axis 2" before "Axis 10", and "b" between "A" and "C".
        // Below 0 when `a` comes first.
        [[nodiscard]] static int compareText(std::string_view a, std::string_view b);

        // A column of text, and one of numbers with that many decimals (below 0, as many as
        // it needs). An empty text and a NaN are sorted to the end.
        Column& addColumn(std::string name, std::function<std::string(size_t row)> text);
        Column& addColumn(std::string name, std::function<double(size_t row)> number, int decimals = -1);
        [[nodiscard]] size_t columnCount() const { return columns_.size(); }
        [[nodiscard]] Column& column(size_t index) { return *columns_.at(index); }
        void clearColumns();

        // All rows, and those that the filter lets through.
        [[nodiscard]] size_t count() const { return all_; }
        [[nodiscard]] size_t shownCount() const { return List::count(); }
        void setCount(size_t count) override;
        void clear() override { setCount(0); }
        // Only the rows for which it is true; none: all. Asked again at refresh().
        void setFilter(std::function<bool(size_t row)> filter);
        // Sorts, filters and fills anew: what the order hangs on has changed.
        void refresh();
        // Asks every frame (as it does from the start), or only after refresh().
        void setLive(bool live) { live_ = live; }

        void sortBy(size_t column, bool descending = false);
        // In the order of the program again.
        void unsort();
        [[nodiscard]] std::optional<size_t> sortedBy() const { return sortedBy_; }
        [[nodiscard]] bool descending() const { return descending_; }

        // Classes of a row: `table > entry.offline { opacity: 0.5 }`.
        Table& setRowClass(std::function<std::string(size_t row)> classes);

        // The one chosen last.
        [[nodiscard]] std::optional<size_t> selected() const;
        // From the program: no handler is called.
        void setSelected(std::optional<size_t> row);
        // By a press or the arrows.
        Table& onSelect(std::function<void(size_t row)> handler);
        // More than one at a time, with Control, Shift and Control+A as in a Tree.
        void setMultiple(bool multiple) { multiple_ = multiple; }
        // In the order they were chosen, selected() last.
        [[nodiscard]] const std::vector<size_t>& selection() const { return selection_; }
        void setSelection(const std::vector<size_t>& rows);
        Table& onSelection(std::function<void(const std::vector<size_t>& rows)> handler);
        // A double click or Enter.
        Table& onActivate(std::function<void(size_t row)> handler);
        // The menu of the right mouse button; nothing: the space under the rows.
        Table& setMenu(std::function<void(std::optional<size_t> row, Menu&)> fill);

        // The rows that are selected in the order they are shown, with a tab between the
        // columns, as a spreadsheet takes them. Control+C copies this.
        [[nodiscard]] std::string selectedText() const;

        // The row, if it is one of those that exist now.
        [[nodiscard]] Element* row(size_t row) const;
        void scrollToRow(size_t row);

        void handle(InputEvent& event) override;
        void update(float dt) override;
        [[nodiscard]] bool usesKeys() const override { return true; }

    protected:
        [[nodiscard]] float headHeight() const override;
        // It is a column of numbers if the first cell that says something has one.
        Column& addValues(std::string name, std::function<Value(size_t row)> value, int decimals = -1);

    private:
        class Cell;
        class Heading;

        // What an element of a row was made for.
        struct Made {
            size_t row{std::numeric_limits<size_t>::max()};
            std::string rowClass;
            std::vector<std::string> classes;
        };

        Element* head_;
        std::vector<std::unique_ptr<Column>> columns_;
        std::vector<Heading*> headings_;
        size_t all_{0};
        std::function<bool(size_t)> filter_;
        std::function<std::string(size_t)> rowClass_;

        bool arranged_{true}, filled_{false}, live_{true};
        bool plain_{true};            // as the program has them: there is no list of them
        std::vector<size_t> order_;   // the row at each place
        std::vector<size_t> placeOf_; // and the other way round; count() of a row that is not shown
        std::optional<size_t> sortedBy_;
        bool descending_{false};
        std::unordered_map<const Element*, Made> made_;
        float laidOutFor_{-1.f};      // the room the columns have been given
        float total_{0.f};            // the width of a row
        bool columnsChanged_{true}, headingsChanged_{true};

        bool multiple_{false};
        std::vector<size_t> selection_;
        std::unordered_set<size_t> chosen_;
        std::optional<size_t> anchor_, single_;
        std::function<void(size_t)> select_, activate_;
        std::function<void(const std::vector<size_t>&)> selectAll_;
        std::function<void(std::optional<size_t>, Menu&)> menu_;

        Column& add(std::string name);
        void arrange();
        void measureColumns();
        void placeColumns();
        void fillRows();
        void fit(size_t column);
        void drag(size_t column, float width);
        void press(size_t column);
        [[nodiscard]] float textWidth(const std::string& text) const;
        [[nodiscard]] size_t rowAtPlace(size_t place) const { return plain_ ? place : order_[place]; }
        [[nodiscard]] std::optional<size_t> placeOf(size_t row) const;
        [[nodiscard]] std::optional<size_t> rowOf(const Element* element) const;
        [[nodiscard]] std::optional<size_t> rowAtPointer() const;
        void choose(size_t place);
        void chooseRange(size_t place);
        void select(std::vector<size_t> rows);
    };

}// namespace threepp::ui

#endif//THREEPP_UI_TABLE_HPP
