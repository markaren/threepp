// The frame of an application: panels at the sides of a view, resized by the
// borders between them and moved by their titles.
//
//   auto& dock = ui.add<ui::Dock>();                       // fills what it is in
//   auto& joints = dock.addPanel("Joints", ui::Dock::Side::Left);
//   joints.slider("Axis 1", angle, -170, 170);
//   ...
//   const auto view = dock.center().bounds();              // what is left for the scene
//
// The user drags a panel by its title to another side, to another place there, or
// into the open, where it floats and has edges to pull. Dropped on another panel it
// shares the place of that one, and both have a tab.

#ifndef THREEPP_UI_DOCK_HPP
#define THREEPP_UI_DOCK_HPP

#include "threepp/ui/Widgets.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace threepp::ui {

    // The border between the element before it and the one after it, in a row or a
    // column: dragged, it makes one larger and the other smaller. Of the two it
    // resizes the one that does not grow (flex-grow: 0), and shares the room anew
    // if both do. It stops at their min-width or min-height. A double click goes
    // back to the sizes they had at first. Handlers hear a Change.
    class Divider: public Element {

    public:
        Divider();

        void paint(Painter& painter, const Rect& content) override;
        void handle(InputEvent& event) override;
        void update(float dt) override;

    private:
        bool dragging_{false};
        float from_{0.f};// the pointer, and the sizes then
        float before_{0.f}, after_{0.f};

        [[nodiscard]] bool inRow() const;
        [[nodiscard]] Element* neighbour(int direction) const;
        void drag(float by);
    };

    class Dock: public Element {

    public:
        enum class Side { Left,
                          Right,
                          Bottom,
                          None };// floating

        Dock();
        ~Dock() override;

        // What the panels leave: it lets the pointer through to the scene.
        [[nodiscard]] Element& center() const { return *center_; }

        // A new panel, after those already at that side; None floats it.
        Panel& addPanel(const std::string& title, Side side = Side::Left);
        // A new panel in the place of another, as the last tab there and not in front.
        Panel& addPanel(const std::string& title, Panel& with);

        // Puts a panel at a side, as number `index` there (below 0: last). Panels that
        // share a place count as one.
        void dock(Panel& panel, Side side, int index = -1);
        // Puts a panel in the place of another, docked or floating, as tab number
        // `index` (below 0: last), and in front.
        void dock(Panel& panel, Panel& onto, int index = -1);
        // Lets a panel float, its upper left corner at `at` from that of the dock.
        void undock(Panel& panel, const Vector2& at);

        // Brings a panel to the front, of those that share its place and of what floats.
        void select(Panel& panel);
        // Whether it is in front of those that share its place. Alone it is.
        [[nodiscard]] bool selected(const Panel& panel) const;
        // The panels that share its place, itself among them, in the order of the tabs.
        [[nodiscard]] std::vector<Panel*> sharing(const Panel& panel) const;

        [[nodiscard]] Side sideOf(const Panel& panel) const;
        // The panels at a side, in order; None: the floating ones.
        [[nodiscard]] std::vector<Panel*> panels(Side side) const;

        // The width of the left or right side, the height of the bottom one.
        void setSideSize(Side side, float size);

        // Where every panel is and how large, as text to keep: which side, the order,
        // the tabs, the sizes, what floats where, what is folded. A panel goes by its
        // id, or by its title if it has none.
        [[nodiscard]] std::string layout() const;
        // Arranges the panels as that text says. What it names and is not there is
        // skipped, and a panel it does not name stays where it is. False, and nothing
        // changed, if it cannot be read.
        bool setLayout(const std::string& text);
        // Arranges the panels as they were when the program last ran, and keeps the
        // file up to date from now on. Call it when the panels are there.
        void rememberIn(std::filesystem::path file);

        // Takes all panels away.
        void clear() override;

        void handle(InputEvent& event) override;
        void update(float dt) override;

    private:
        // Several panels in one place, with a tab each.
        class Stack;

        Element *center_, *left_, *right_, *bottom_;
        Element *leftEdge_, *rightEdge_, *bottomEdge_;
        Element* hint_;// where a panel let go of now would be

        std::weak_ptr<Element> held_;
        std::shared_ptr<Element> grip_;// the tab a panel was pulled out by: it still hears the pointer
        Vector2 pressed_, grab_;
        bool dragging_{false};
        int front_{0};

        std::filesystem::path file_;
        std::string saved_;// what is in it
        bool touched_{false}, unwritable_{false};
        float since_{0.f};

        struct Place {
            Side side{Side::None};
            int index{-1};
            Rect shown;
            Panel* onto{nullptr};// to share its place, as tab number `index`
        };

        [[nodiscard]] Element* region(Side side) const;
        // What is at a side or floats: a panel, or a Stack of them.
        [[nodiscard]] std::vector<Panel*> places(Side side) const;
        [[nodiscard]] Panel* placeOf(Element* element) const;
        [[nodiscard]] Stack* stackOf(const Panel& panel) const;
        void arrange(Element& region, const std::vector<std::shared_ptr<Element>>& panels);
        void replace(Panel& old, const std::shared_ptr<Panel>& with);
        void tidy(Stack& stack);
        void pin(Panel& place);
        void raise(Panel& place);
        [[nodiscard]] Place placeAt(const Vector2& point, const Panel& held) const;
        void release(Panel& panel);
        void letGo();
        void touch();
        void save();
    };

}// namespace threepp::ui

#endif//THREEPP_UI_DOCK_HPP
