// ClusterErrorBoost: the raise of the cluster cut's error while the cull's lists run out, driven by a made-up demand
// with the renderer's read-back lag (a frame's usage is read two frames later, when its slot comes round again). A cliff
// in the demand, a crowd of small instances that change level at one error, made the way back down run into the same
// overflow every few frames for as long as the view stood, each time with frames drawn with holes. CPU only.

#include <catch2/catch_test_macros.hpp>

#include "threepp/renderers/vulkan/ClusterErrorBoost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <vector>

using threepp::vulkan::ClusterErrorBoost;

namespace {

    constexpr uint32_t kSlots = 2;// kFramesInFlight
    constexpr double kLists = 33554432.0;// 2^25 triangles: the lists at their largest
    constexpr int kMinute = 60 * 60;

    struct Run {
        std::vector<int> overflowFrames;// the frames that ran out
        std::vector<float> boosts;      // what each frame was cut with
    };

    double nextPow2(double v) { return std::exp2(std::ceil(std::log2(std::max(v, 1.0)))); }

    // Draws `frames` frames from frame `first` on: each reads what the last frame in its slot asked for (the demand at
    // the boost that frame was cut with), then is cut. The lists grow the way ClusterPass's do, after they are read:
    // when a frame ran out or came within a quarter of them, to half again what it asked for, at least double, up to
    // `listsMax`.
    Run drive(ClusterErrorBoost& c, int first, int frames, const std::function<double(float)>& demand,
              double& lists, double listsMax = kLists) {
        Run run;
        std::array<double, kSlots> asked{};
        std::array<double, kSlots> heldBy{};// the lists' size when the frame was drawn
        std::array<int, kSlots> drawnAt{-1, -1};
        for (int f = first; f < first + frames; ++f) {
            const uint32_t slot = static_cast<uint32_t>(f) % kSlots;
            if (drawnAt[slot] >= 0) {
                const bool over = asked[slot] > heldBy[slot];
                if (over) run.overflowFrames.push_back(drawnAt[slot]);
                c.measure(slot, true, asked[slot] / lists, over, static_cast<uint64_t>(lists));
                if (over || asked[slot] > 0.75 * lists)
                    lists = std::min(std::max(nextPow2(1.5 * asked[slot]), 2.0 * lists), listsMax);
            } else {
                c.measure(slot, false, 0.0, false, 0);
            }
            const float b = c.cut(slot);
            c.cutDone(slot, true, b);
            asked[slot] = demand(b);
            heldBy[slot] = lists;
            drawnAt[slot] = f;
            run.boosts.push_back(b);
        }
        return run;
    }

    // 37 M triangles below a boost of 1.1, 4 M above: tiles of thin grass blades far off, all at the small objects'
    // tolerance, change level together.
    double cliff(float b) { return b < 1.1f ? 37.0e6 : 4.0e6; }

}// namespace

TEST_CASE("a cliff in the demand runs the lists out a few times, then the cut holds just above it") {
    ClusterErrorBoost c;
    double lists = kLists;
    const Run run = drive(c, 0, 10 * kMinute, cliff, lists);
    INFO("frames that ran out: " << run.overflowFrames.size());
    // The first raise (the frame that ran out and the one cut before the raise answered it), then single frames: the
    // look that finds the cliff again on the way down, and the looks below the floor after 4, 8, 16 and 32 s. Before
    // the floor this view ran out in two frames of every sixteen, for as long as it stood.
    CHECK(run.overflowFrames.size() <= 8);
    REQUIRE(run.overflowFrames.size() >= 2);
    CHECK(run.overflowFrames[1] - run.overflowFrames[0] == 1);
    // after the first raise, no two frames in a row run out
    for (size_t i = 2; i < run.overflowFrames.size(); ++i) CHECK(run.overflowFrames[i] - run.overflowFrames[i - 1] > 1);
    // after the last look nothing runs out
    CHECK(run.overflowFrames.back() < 3 * kMinute);
    // it holds above the cliff, and close to it: the small objects keep nearly all the detail that fits
    CHECK(c.boost() >= 1.1f);
    CHECK(c.boost() < 1.15f);
}

TEST_CASE("the floor goes when the view moves off what ran out, and the error comes back to tau") {
    ClusterErrorBoost c;
    double lists = kLists;
    drive(c, 0, kMinute, cliff, lists);
    REQUIRE(c.floor() > 0.f);
    // the view turns to something light: 1 M triangles at any error
    const Run after = drive(c, kMinute, 600, [](float) { return 1.0e6; }, lists);
    CHECK(after.overflowFrames.empty());
    CHECK(c.floor() == 0.f);
    CHECK(c.boost() == 1.0f);
}

TEST_CASE("a cliff that moves down is found by a look below the floor") {
    ClusterErrorBoost c;
    double lists = kLists;
    drive(c, 0, kMinute, cliff, lists);
    const float first = c.boost();
    REQUIRE(first >= 1.1f);
    // the crowd comes closer to fitting (the camera moved a little): the cliff is now at 1.02, what is asked above it the same
    const Run after = drive(c, kMinute, kMinute, [](float b) { return b < 1.02f ? 37.0e6 : 4.0e6; }, lists);
    CHECK(c.boost() < first);
    CHECK(c.boost() >= 1.02f);
    CHECK(after.overflowFrames.size() <= 2);
}

TEST_CASE("lists that grow lift the floor: a scene that fits once they have grown draws at tau") {
    ClusterErrorBoost c;
    double lists = 1048576.0;// 2^20, where the lists start
    // 5 M triangles at tau, less as the error grows (a cut's demand goes as the -3/2 power of its error)
    const auto smooth = [](float b) { return 5.0e6 / std::pow(double(b), 1.5); };
    const Run run = drive(c, 0, kMinute, smooth, lists);
    CHECK(lists >= 5.0e6);
    CHECK(c.floor() == 0.f);
    CHECK(c.boost() == 1.0f);
    // back at tau well before a look below the floor would have been due
    CHECK(run.boosts[60] == 1.0f);
    CHECK(run.overflowFrames.size() <= 2);
}

TEST_CASE("a demand that comes down smoothly with the error settles after one raise") {
    ClusterErrorBoost c;
    double lists = kLists;
    // 40 M at tau: one raise of 1.25 brings it to 28.6 M, which fits with little to spare, so the error holds there
    const Run run = drive(c, 0, 10 * kMinute, [](float b) { return 40.0e6 / std::pow(double(b), 1.5); }, lists);
    CHECK(run.overflowFrames.size() <= 2);
    CHECK(c.boost() >= 1.2f);
    CHECK(c.boost() <= 1.3f);
}
