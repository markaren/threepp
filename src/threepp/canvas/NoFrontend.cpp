
#include "threepp/canvas/Canvas.hpp"
#include "threepp/canvas/Monitor.hpp"

// Built only with THREEPP_WITH_GLFW=OFF, in place of Canvas.cpp. It defines what
// the rest of the library takes from that file, so that a program without a
// window frontend still links.
namespace threepp {

    // For PlotOverlay, and GLRenderer on macOS. With no window there is no
    // monitor to ask, and one unit is one pixel.
    std::pair<float, float> monitor::contentScale(int) {

        return {1.f, 1.f};
    }

    // For GLRenderer(Canvas&), which shares an object file with the constructor
    // that takes a size. No Canvas can be constructed here, so it never runs.
    void Canvas::initWindow(GraphicsAPI) {}

}// namespace threepp
