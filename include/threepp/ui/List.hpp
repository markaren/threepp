// Rows by the thousand, of which only those that are seen exist: a List of lines, and
// a Tree of things in things.
//
//   auto& log = panel.body().add<ui::List>(lines.size(), [&](size_t i, ui::Element& row) {
//       row.add<ui::Label>(lines[i]);
//   });
//
//   auto& tree = panel.body().add<ui::Tree>();
//   tree.setChildren([&](ui::Tree::Id parent) { return childrenOf(parent); });
//   tree.setRow([&](ui::Tree::Id id, ui::Tree::Row& row) { row.text = nameOf(id); });
//   tree.onSelect([&](ui::Tree::Id id) { select(id); });

#ifndef THREEPP_UI_LIST_HPP
#define THREEPP_UI_LIST_HPP

#include "threepp/ui/Widgets.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace threepp::ui {

    // Type "list"; its rows are of type "entry", all of one height.
    class List: public Element {

    public:
        using Fill = std::function<void(size_t index, Element& row)>;

        explicit List(size_t count = 0, Fill fill = {});

        [[nodiscard]] size_t count() const { return count_; }
        virtual void setCount(size_t count);
        // Takes all rows away.
        void clear() override;
        void setFill(Fill fill);
        void setRowHeight(float height);
        [[nodiscard]] float rowHeight() const { return rowHeight_; }

        // Fills the rows that are seen anew.
        void refresh();
        void scrollToRow(size_t index);
        // Stays at the end while rows are added, as a log does, until the user scrolls
        // away from it.
        void setFollowing(bool following) { following_ = following; }

        // The row with that number, if it is one of those that exist now.
        [[nodiscard]] Element* row(size_t index) const;

        void update(float dt) override;

    protected:
        List(std::string type, size_t count, Fill fill);

        [[nodiscard]] size_t firstShown() const { return first_; }
        [[nodiscard]] size_t shownCount() const { return rows_.size(); }
        // The number of the row that `element` is or stands in; count() for none.
        [[nodiscard]] size_t rowAt(const Element* element) const;
        // Whether `element` is one of the rows that exist now. It is only compared, so it may
        // be a row that has been deleted, which rowAt() would read.
        [[nodiscard]] bool isRow(const Element* element) const;
        // Scrolls where it was asked to, and makes and takes away rows for that place.
        void sync();
        // Of what lies over the first rows and stays when they are scrolled.
        [[nodiscard]] virtual float headHeight() const { return 0.f; }
        // The height there is for rows; 0 before it has been laid out.
        [[nodiscard]] float rowsHeight() const { return std::max(0.f, contentBox().h - headHeight()); }

    private:
        size_t count_;
        Fill fill_;
        float rowHeight_{24.f};
        Element *before_, *after_;// as tall as the rows that do not exist
        std::vector<Element*> rows_;
        size_t first_{0};
        bool stale_{true}, following_{false}, atEnd_{true};
        float lastOffset_{0.f};
        std::optional<size_t> wanted_;// to scroll to, once it has been laid out
        int tries_{0};
    };

    // Type "tree". It keeps no copy of what it shows: it asks for the children of what
    // is open, every frame, so it is never behind.
    class Tree: public List {

    public:
        // Whatever tells one thing from another, an address say. 0 is what holds the
        // outermost ones.
        using Id = std::uint64_t;
        static Id idOf(const void* thing) { return static_cast<Id>(reinterpret_cast<std::uintptr_t>(thing)); }

        struct Row {
            std::string text;
            std::shared_ptr<Svg> icon;
            std::string note;     // at the right, small
            std::string className;// for a stylesheet: `entry.hidden { opacity: 0.5 }`
            std::string tooltip;
            bool selected{false}; // besides the one that is selected()
            bool operator==(const Row&) const = default;
        };

        Tree();

        Tree& setChildren(std::function<std::vector<Id>(Id)> children);
        Tree& setRow(std::function<void(Id, Row&)> row);
        // Asks every frame (as it does from the start), or only after refresh().
        void setLive(bool live) { live_ = live; }
        void refresh();

        // What the pointer is over: what an onDrop() of your own is about. Or 0.
        [[nodiscard]] Id underPointer() const { return idAtPointer(); }

        [[nodiscard]] Id selected() const { return selected_; }
        // From the program: no handler is called.
        void setSelected(Id id);
        // By a click or the arrows.
        Tree& onSelect(std::function<void(Id)> handler);

        // More than one at a time. Control and a press adds a row or takes it away.
        // Shift and a press takes the rows from the last one chosen without it to this
        // one, and so do Shift and the arrows, Home and End. The one chosen last is
        // selected(), with the class "ui-current". A press on one of several leaves them,
        // so that they can be dragged, until it turns out to have been a click.
        void setMultiple(bool multiple) { multiple_ = multiple; }
        // In the order they were chosen, selected() last.
        [[nodiscard]] const std::vector<Id>& selection() const { return selection_; }
        // From the program: no handler is called.
        void setSelection(const std::vector<Id>& ids);
        // As onSelect(), with all of them.
        Tree& onSelection(std::function<void(const std::vector<Id>&)> handler);
        // A double click or Enter.
        Tree& onActivate(std::function<void(Id)> handler);

        [[nodiscard]] bool isOpen(Id id) const;
        void setOpen(Id id, bool open);
        // How far each level stands to the right of the one above.
        void setIndent(float indent) { indent_ = indent; }
        // Opened from the start: that many levels.
        void setOpenLevels(int levels) { levels_ = levels; }
        // Opens what it is in and scrolls to it. Returns whether it is there.
        bool reveal(Id id);

        // F2, or rename(): the name becomes a field. `handler` gets what was typed, at Enter
        // and when the field is left.
        Tree& onRename(std::function<void(Id, const std::string&)> handler);
        void rename(Id id);

        // The menu of the right mouse button; 0 for the space under the rows.
        Tree& setMenu(std::function<void(Id, Menu&)> fill);

        // Things can be dragged, onto each other and onto the space under them (0), as
        // DragData of that kind with the Id as its value. `accepts` may refuse; a thing
        // is never offered to itself or to what is in it. Of several that are selected the
        // Id is the one that was pressed, and the others are in selection().
        Tree& setMovable(std::function<void(Id what, Id onto)> move, std::function<bool(Id what, Id onto)> accepts = {},
                         std::string kind = "node");

        void handle(InputEvent& event) override;
        void update(float dt) override;
        Element* dropMark() override;
        [[nodiscard]] bool usesKeys() const override { return true; }

    protected:
        // Whether it was told something of `id` that holds while that is not shown.
        [[nodiscard]] bool remembers(Id id) const { return chosen_.contains(id) || id == anchor_ || open_.contains(id); }

    private:
        struct Node {
            Id id;
            int depth;
            bool branch, open;
            bool operator==(const Node&) const = default;
        };
        struct Shown {
            Node node;
            Row row;
            bool operator==(const Shown&) const = default;
        };

        std::function<std::vector<Id>(Id)> children_;
        std::function<void(Id, Row&)> describe_;
        std::function<void(Id)> select_, activate_;
        std::function<void(const std::vector<Id>&)> selectAll_;
        std::function<void(Id, const std::string&)> renamed_;
        std::function<void(Id, Menu&)> menu_;

        std::vector<Node> nodes_;
        std::unordered_map<const Element*, Shown> shown_;// what each row was made for
        std::unordered_map<Id, bool> open_;
        int levels_{1};
        float indent_{14.f};
        Id selected_{0}, renaming_{0}, pressed_{0};
        bool multiple_{false};
        std::vector<Id> selection_;    // selected_ is the last of them
        std::unordered_set<Id> chosen_;// the same
        Id anchor_{0};                 // what a range is from
        Id single_{0};                 // of several, pressed: alone once it is clicked
        std::optional<std::string> name_;// typed so far for what is being renamed
        bool live_{true}, asked_{false};
        Id over_{0};// held over it while something is dragged
        float overFor_{0.f};

        void ask();
        void list(const std::vector<Id>& ids, int depth);
        void fill(Element& row, const Shown& what);
        void choose(size_t index);
        void chooseRange(size_t index);
        // As the user did it.
        void select(std::vector<Id> ids);
        // What is dragged by pressing on that one.
        [[nodiscard]] std::vector<Id> with(Id id) const;
        void endRename(bool keep, bool byKey = false);
        [[nodiscard]] size_t indexOf(Id id) const;
        [[nodiscard]] Id idAt(const Element* element) const;
        [[nodiscard]] Id idAtPointer() const;
        [[nodiscard]] bool holds(Id outer, Id inner) const;
    };

}// namespace threepp::ui

#endif//THREEPP_UI_LIST_HPP
