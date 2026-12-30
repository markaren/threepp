// How many pictures a window with vsync may have ahead of the screen (vulkan::PresentDepth). One too many is a
// refresh of delay in everything the user does, one too few is a program that drops from 60 to 30 pictures a second.
// Nothing here needs a device.

#include <catch2/catch_test_macros.hpp>

#include "threepp/renderers/vulkan/PresentDepth.hpp"

using threepp::vulkan::PresentDepth;

namespace {

    constexpr float k60Hz = 1000.f / 60.f;
    // How long the work may take with one picture ahead. Half of a refresh here, unless a test says otherwise.
    constexpr float kOneAhead = 0.5f * k60Hz;

    // The same work for a number of frames, each of them on time. Returns how often the answer changed.
    int run(PresentDepth& depth, int frames, float cpuMs, float gpuMs, float refreshMs = k60Hz, float oneAhead = 0.5f) {
        int changes = 0;
        for (int i = 0; i < frames; ++i) {
            const auto before = depth.ahead();
            if (depth.update({cpuMs, gpuMs, refreshMs}, refreshMs, oneAhead * refreshMs) != before) ++changes;
        }
        return changes;
    }

    // A desktop that shows no picture in time with fewer than `least` ahead. Returns how many came late.
    int runWhereTooFewAre(PresentDepth& depth, std::uint32_t least, int frames, float cpuMs, float gpuMs) {
        int late = 0;
        for (int i = 0; i < frames; ++i) {
            const bool missed = depth.ahead() < least;
            depth.update({cpuMs, gpuMs, missed ? 2.f * k60Hz : k60Hz}, k60Hz, kOneAhead);
            late += missed;
        }
        return late;
    }

}// namespace

TEST_CASE("work that is done when the desktop wants the picture has one ahead") {

    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    CHECK(depth.ahead() == 1);

    // A window that goes straight to the screen has longer.
    PresentDepth straight;
    run(straight, 300, 4.f, 7.f, k60Hz, 0.8f);
    CHECK(straight.ahead() == 1);
    // Then something covers a part of it, and the desktop shows it, at another monitor's pace.
    run(straight, 4, 4.f, 7.f, k60Hz, 0.4f);
    CHECK(straight.ahead() == 2);
}

TEST_CASE("the processor and the graphics card overlap when only each by itself fits") {

    PresentDepth depth;
    run(depth, 300, 9.f, 10.f);
    CHECK(depth.ahead() == 2);
}

TEST_CASE("a program that cannot follow the screen has three pictures ahead") {

    PresentDepth processor, both;
    run(processor, 300, 25.f, 3.f);
    CHECK(processor.ahead() == 3);
    run(both, 300, 14.f, 20.f);
    CHECK(both.ahead() == 3);
}

TEST_CASE("two are enough when only the graphics card is too slow") {

    // It is never without a picture to draw, so a third would be a refresh of delay for nothing.
    PresentDepth slow, slower;
    run(slow, 300, 3.f, 25.f);
    CHECK(slow.ahead() == 2);
    run(slower, 300, 12.f, 45.f);
    CHECK(slower.ahead() == 2);
}

TEST_CASE("nearly a refresh of graphics work has two pictures ahead") {

    // One frame in ten goes over, and the time to spare in the other half of the two refreshes takes it in.
    PresentDepth depth;
    for (int i = 0; i < 300; ++i) run(depth, 1, 3.f, i % 10 ? 15.f : 18.f);
    CHECK(depth.ahead() == 2);
}

TEST_CASE("it goes by the monitor's refresh") {

    PresentDepth slow, fast;
    run(slow, 300, 3.f, 4.f, 1000.f / 60.f);
    run(fast, 300, 3.f, 4.f, 1000.f / 144.f);
    CHECK(slow.ahead() == 1);
    CHECK(fast.ahead() == 2);

    PresentDepth faster;
    run(faster, 300, 0.4f, 0.8f, 1000.f / 240.f);
    CHECK(faster.ahead() == 1);
}

TEST_CASE("more work is answered within a few frames, less after two seconds") {

    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    REQUIRE(depth.ahead() == 1);

    run(depth, 4, 8.f, 12.f);
    CHECK(depth.ahead() == 2);

    run(depth, 100, 3.f, 4.f);
    CHECK(depth.ahead() == 2);
    run(depth, 200, 3.f, 4.f);
    CHECK(depth.ahead() == 1);
}

TEST_CASE("a stop now and then changes nothing") {

    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    REQUIRE(depth.ahead() == 1);

    for (int i = 0; i < 40; ++i) {
        depth.update({60.f, 4.f, 4.f * k60Hz}, k60Hz, kOneAhead);
        run(depth, 29, 3.f, 4.f);
        REQUIRE(depth.ahead() == 1);
    }
}

TEST_CASE("a pause is no work") {

    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    REQUIRE(depth.ahead() == 1);

    // Draws when something has changed, once a second.
    for (int i = 0; i < 30; ++i) depth.update({1000.f, 4.f, 1016.f}, k60Hz, kOneAhead);
    CHECK(depth.ahead() == 1);
}

TEST_CASE("work at the limit does not go back and forth") {

    // Up to 10 % more and less than what still fits, over some half a minute: each change is an uneven step.
    PresentDepth depth;
    int changes = 0;
    for (int i = 0; i < 2000; ++i) {
        changes += run(depth, 1, 4.f, 4.3f + (i / 200 % 2 ? 0.8f : -0.8f));
    }
    CHECK(changes <= 1);
}

TEST_CASE("pictures that come late though the work was short get one more ahead") {

    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    REQUIRE(depth.ahead() == 1);

    CHECK(runWhereTooFewAre(depth, 2, 60, 3.f, 4.f) <= 8);
    CHECK(depth.ahead() == 2);

    // It is tried again, but ever more seldom: ten minutes with hardly a late picture.
    const int late = runWhereTooFewAre(depth, 2, 36000, 3.f, 4.f);
    CHECK(late > 0);
    CHECK(late < 50);

    // Two are not enough either, on a desktop that is slower still.
    PresentDepth slower;
    runWhereTooFewAre(slower, 3, 300, 3.f, 4.f);
    CHECK(slower.ahead() == 3);
}

TEST_CASE("one late picture in twenty seconds is not for want of pictures") {

    // Two monitors whose rates differ a little: the desktop goes by one of them, and the other one skips.
    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    REQUIRE(depth.ahead() == 1);
    for (int i = 0; i < 20; ++i) {
        depth.update({3.f, 4.f, 2.f * k60Hz}, k60Hz, kOneAhead);
        run(depth, 1200, 3.f, 4.f);
        REQUIRE(depth.ahead() == 1);
    }
}

TEST_CASE("what another program has disturbed is made up for") {

    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    runWhereTooFewAre(depth, 2, 60, 3.f, 4.f);
    REQUIRE(depth.ahead() == 2);
    run(depth, 900, 3.f, 4.f);
    CHECK(depth.ahead() == 1);
}

TEST_CASE("a lesson is about the work it was learnt with") {

    PresentDepth depth;
    run(depth, 300, 3.f, 4.f);
    runWhereTooFewAre(depth, 2, 60, 3.f, 4.f);
    REQUIRE(depth.ahead() == 2);
    // Half of it: worth another try at once, not when the lesson is forgotten.
    run(depth, 250, 1.5f, 2.f);
    CHECK(depth.ahead() == 1);
}

TEST_CASE("a monitor slower than it says has no more pictures ahead for it") {

    // 120 Hz by the settings, 60 in fact, as a laptop saving power does. Every picture seems late, and more of them
    // ahead do not help.
    constexpr float k120Hz = 1000.f / 120.f;
    PresentDepth depth;
    int atOne = 0;
    for (int i = 0; i < 36000; ++i) atOne += depth.update({1.5f, 1.5f, k60Hz}, k120Hz, 0.5f * k120Hz) == 1;
    CHECK(atOne > 32000);
}

TEST_CASE("a program that is slow itself is not taught by it") {

    // Every frame takes two refreshes, for its own work does: the pictures are late, but none too few.
    PresentDepth depth;
    int changes = 0;
    for (int i = 0; i < 3000; ++i) {
        const auto before = depth.ahead();
        changes += depth.update({3.f, 25.f, 2.f * k60Hz}, k60Hz, kOneAhead) != before;
    }
    CHECK(depth.ahead() == 2);
    CHECK(changes == 0);
}
