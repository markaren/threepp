// A figure in a window of its own.

#include "ViewImpl.hpp"

#include "threepp/canvas/Canvas.hpp"
#include "threepp/renderers/GLRenderer.hpp"

using namespace threepp;
using namespace threepp::plot;

struct Window::Impl {

    Canvas canvas;
    GLRenderer renderer;
    ui::Document ui;

    Impl(const Figure& figure, const std::string& title)
        : canvas(Canvas::Parameters().title(title).size(static_cast<int>(figure.width()), static_cast<int>(figure.height())).antialiasing(0)),
          renderer(canvas), ui(canvas) {
        canvas.onWindowResize([this](WindowSize size) { renderer.setSize(size); });
    }
};

Window::Window(const Figure& figure, const std::string& title) {

    const auto& options = figure.figure()->options;
    impl_ = std::make_unique<Impl>(figure, !title.empty() ? title : !options.title.empty() ? options.title : "plot");
    auto& view = impl_->ui.add<View>(figure);
    view.impl_->standalone = true;
    view.setStyle("flex: 1; min-height: 0");
}

Window::~Window() = default;

bool Window::update() {
    return impl_->canvas.animateOnce([this] {
        impl_->renderer.clear();
        impl_->ui.render(impl_->renderer);
    });
}

ui::Document& Window::ui() { return impl_->ui; }

Canvas& Window::canvas() { return impl_->canvas; }

void Figure::show() const {
    Window window(*this);
    while (window.update()) {}
}
