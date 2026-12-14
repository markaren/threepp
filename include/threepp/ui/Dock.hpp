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
// into the open, where it floats and has edges to pull.

#ifndef THREEPP_UI_DOCK_HPP
#define THREEPP_UI_DOCK_HPP

#include "threepp/ui/Widgets.hpp"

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

        // What the panels leave: it lets the pointer through to the scene.
        [[nodiscard]] Element& center() const { return *center_; }

        // A new panel, after those already at that side; None floats it.
        Panel& addPanel(const std::string& title, Side side = Side::Left);

        // Puts a panel at a side, as number `index` there (below 0: last).
        void dock(Panel& panel, Side side, int index = -1);
        // Lets a panel float, its upper left corner at `at` from that of the dock.
        void undock(Panel& panel, const Vector2& at);

        [[nodiscard]] Side sideOf(const Panel& panel) const;
        // The panels at a side, in order; None: the floating ones.
        [[nodiscard]] std::vector<Panel*> panels(Side side) const;

        // The width of the left or right side, the height of the bottom one.
        void setSideSize(Side side, float size);

        // Takes all panels away.
        void clear() override;

        void handle(InputEvent& event) override;
        void update(float dt) override;

    private:
        Element *center_, *left_, *right_, *bottom_;
        Element *leftEdge_, *rightEdge_, *bottomEdge_;
        Element* hint_;// where a panel let go of now would be

        std::weak_ptr<Element> held_;
        Vector2 pressed_, grab_;
        bool dragging_{false};
        int front_{0};

        struct Place {
            Side side{Side::None};
            int index{-1};
            Rect shown;
        };

        [[nodiscard]] Element* region(Side side) const;
        [[nodiscard]] Panel* panelOf(Element* element) const;
        void arrange(Element& region, const std::vector<std::shared_ptr<Element>>& panels);
        [[nodiscard]] Place placeAt(const Vector2& point) const;
        void release(Panel& panel);
    };

}// namespace threepp::ui

#endif//THREEPP_UI_DOCK_HPP
