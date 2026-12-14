// A figure that is used: as a part of an interface, and in a window of its own.
//
//   ui::Document ui(canvas);
//   ui.add<plot::View>(fig).setStyle("position: absolute; right: 12px; top: 12px; width: 420px; height: 260px");
//
// The wheel zooms about the pointer (over an axis, along that axis alone), a drag
// moves the view or turns it if it has three dimensions, a drag with Shift zooms to
// a box, a double click goes back. A click on a name in the legend hides what it
// names. The right mouse button has a menu, to save the figure and to copy its data.
//
// A figure that was given no theme takes the colours of the interface.

#ifndef THREEPP_PLOT_VIEW_HPP
#define THREEPP_PLOT_VIEW_HPP

#include "threepp/plot/Figure.hpp"
#include "threepp/ui/Document.hpp"

#include <memory>
#include <string>

namespace threepp {
    class Canvas;
    class Renderer;
}// namespace threepp

namespace threepp::plot {

    class View: public ui::Element {

    public:
        explicit View(Figure figure = Figure());
        ~View() override;

        [[nodiscard]] const Figure& figure() const { return figure_; }

        ui::Size measure(float maxWidth) override;
        void paint(ui::Painter& painter, const ui::Rect& content) override;
        void update(float dt) override;
        void handle(ui::InputEvent& event) override;

    private:
        friend class Window;
        struct Impl;
        Figure figure_;
        std::unique_ptr<Impl> impl_;
    };

    // A window with a figure in it, for a program that goes on meanwhile:
    //
    //   plot::Window window(fig);
    //   while (window.update()) {
    //       line->add(t, measure());
    //   }
    class Window {

    public:
        explicit Window(const Figure& figure, const std::string& title = {});
        ~Window();

        Window(const Window&) = delete;
        Window& operator=(const Window&) = delete;

        // Draws a frame. Returns false once the window is closed.
        bool update();

        // To add more to it: buttons, sliders.
        [[nodiscard]] ui::Document& ui();
        [[nodiscard]] Canvas& canvas();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}// namespace threepp::plot

#endif//THREEPP_PLOT_VIEW_HPP
