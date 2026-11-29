
// Canvas::animateOnce and isInsideAnimateLoop(). A renderer asks the latter to
// choose between recording a frame into the loop that owns it and driving one
// itself, so it has to be true exactly while a frame function runs. The canvas is
// headless: its window is created hidden.

#include <catch2/catch_test_macros.hpp>

#include "threepp/canvas/Canvas.hpp"

#include <stdexcept>

using namespace threepp;

TEST_CASE("animateOnce leaves the loop when the frame function throws") {

    Canvas canvas(Canvas::Parameters().size(64, 64).headless(true));
    REQUIRE_FALSE(canvas.isInsideAnimateLoop());

    bool inside = false;
    const auto failing = [&] {
        inside = canvas.isInsideAnimateLoop();
        throw std::runtime_error("frame failed");
    };

    CHECK_THROWS_AS(canvas.animateOnce(failing), std::runtime_error);

    CHECK(inside);
    CHECK_FALSE(canvas.isInsideAnimateLoop());

    // and the next frame is an ordinary one
    bool ran = false;
    CHECK(canvas.animateOnce([&] { ran = canvas.isInsideAnimateLoop(); }));
    CHECK(ran);
    CHECK_FALSE(canvas.isInsideAnimateLoop());
}

TEST_CASE("an animateOnce inside a frame function leaves the outer frame inside the loop") {

    Canvas canvas(Canvas::Parameters().size(64, 64).headless(true));

    bool insideNested = false;
    bool insideAfterNested = false;

    canvas.animateOnce([&] {
        canvas.animateOnce([&] { insideNested = canvas.isInsideAnimateLoop(); });
        insideAfterNested = canvas.isInsideAnimateLoop();
    });

    CHECK(insideNested);
    CHECK(insideAfterNested);
    CHECK_FALSE(canvas.isInsideAnimateLoop());
}
