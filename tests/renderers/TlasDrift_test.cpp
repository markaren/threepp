// TlasDrift: when instances have moved so far from where the TLAS was built that a new one costs less than the rays
// lose in the old. CPU only.

#include <catch2/catch_test_macros.hpp>

#include "threepp/renderers/vulkan/TlasDrift.hpp"

#include <array>
#include <cmath>
#include <random>
#include <vector>

using threepp::vulkan::TlasDrift;

namespace {

    using Mat = std::array<float, 16>;

    Mat at(float x, float y, float z, float scale = 1.f) {
        return {scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, x, y, z, 1};
    }

    // The renderer's use of it: rows that changed are placed, then the frame is settled.
    struct Tree {
        std::vector<Mat> rows;
        TlasDrift drift;
        float reach2 = 1.f;
        int builds = 0;
        bool mayBeQuick = false;// else every tree is built the slow way
        bool quick = false;

        explicit Tree(std::vector<Mat> r, bool quickly = false) : rows(std::move(r)), mayBeQuick(quickly) { build(); }
        void build() {
            quick = mayBeQuick && drift.quick();
            drift.built(rows.size(), [&](size_t i) { return std::array<float, 3>{rows[i][12], rows[i][13], rows[i][14]}; }, quick);
        }
        void set(size_t i, const Mat& m) {
            rows[i] = m;
            drift.add(drift.place(i, m.data(), reach2));
            drift.placed(i, 1);
        }
        bool frame() {
            const bool due = drift.due(rows.size());
            if (due) {
                build();
                ++builds;
            }
            drift.frame();
            return due;
        }
    };

    std::vector<Mat> grid(size_t n, float step = 2.f) {
        std::vector<Mat> m;
        for (size_t i = 0; i < n; ++i) m.push_back(at(step * float(i % 100), 0.f, step * float(i / 100)));
        return m;
    }

}// namespace

TEST_CASE("nothing moves: never a build") {
    Tree t(grid(5000));
    for (int f = 0; f < 10000; ++f) REQUIRE_FALSE(t.frame());
    for (size_t i = 0; i < t.rows.size(); ++i) t.set(i, t.rows[i]);// written again where they stand
    for (int f = 0; f < 10000; ++f) REQUIRE_FALSE(t.frame());
}

TEST_CASE("a pool handed to other places is built for in that frame, once") {
    Tree t(grid(30000));
    for (size_t i = 0; i < 5000; ++i) t.set(i, at(400.f + float((i * 7919) % 5000) * 0.01f, 0.f, 300.f));
    REQUIRE(t.frame());
    for (int f = 0; f < 10000; ++f) REQUIRE_FALSE(t.frame());
}

TEST_CASE("one thing thrown far is built for after a while, though nothing moves any more") {
    Tree t(grid(1000));
    t.set(17, at(500.f, 0.f, 0.f));
    int f = 0;
    while (f < 10000 && !t.frame()) ++f;
    REQUIRE(f > 10);
    REQUIRE(f < 200);
    for (f = 0; f < 10000; ++f) REQUIRE_FALSE(t.frame());
}

TEST_CASE("small motion is refitted, long walks are built for now and then") {
    Tree sway(grid(5000)), walk(grid(5000));
    for (int f = 1; f <= 600; ++f) {
        for (size_t i = 0; i < 5000; ++i) {
            const float phase = 0.1f * float(f) + float(i);
            sway.set(i, at(2.f * float(i % 100) + 0.05f * std::sin(phase), 0.f, 2.f * float(i / 100)));
            auto m = walk.rows[i];
            m[12] += (i & 1u) ? 0.07f : -0.07f;// 4 m/s at 60 frames a second
            walk.set(i, m);
        }
        sway.frame();
        walk.frame();
    }
    // 5 cm about its place, for a thing of 1 m: a build in some ten seconds at the most.
    REQUIRE(sway.builds <= 1);
    REQUIRE(walk.builds >= 600 / 60);
    REQUIRE(walk.builds <= 600 / 10);
}

TEST_CASE("a tree that does not last is followed by a quick one, and by a slow one once things rest") {
    Tree t(grid(30000), true);
    REQUIRE_FALSE(t.quick);// the first is to last
    for (int f = 0; f < 100; ++f) REQUIRE_FALSE(t.frame());

    // Rows handed to other places on every frame.
    const auto handOn = [&](int f) {
        for (size_t i = 0; i < 5000; ++i) t.set(i, at(float((f * 37) % 400), 0.f, 300.f + 0.01f * float(i)));
    };
    handOn(1);
    REQUIRE(t.frame());
    REQUIRE_FALSE(t.quick);// the one before it had stood a while
    for (int f = 2; f < 60; ++f) {
        handOn(f);
        REQUIRE(t.frame());
        REQUIRE(t.quick);
    }

    // They stay where they are: one more build, the slow way.
    int f = 0;
    while (f < 10000 && !t.frame()) ++f;
    REQUIRE(f > 8);
    REQUIRE(f < 100);
    REQUIRE_FALSE(t.quick);
    for (f = 0; f < 10000; ++f) REQUIRE_FALSE(t.frame());
    handOn(3);
    REQUIRE(t.frame());
    REQUIRE_FALSE(t.quick);
}

TEST_CASE("the size of a thing is the measure of how far it went") {
    const float centre[3] = {3.f, 4.f, 0.f};
    REQUIRE(TlasDrift::reach2(centre, 1.f) == 36.f);
    REQUIRE(TlasDrift::reach2(centre, 0.f) == 1.f);// unknown

    Tree small({at(0, 0, 0)}), large({at(0, 0, 0)});
    small.set(0, at(4.f, 0.f, 0.f, 1.f));
    large.set(0, at(4.f, 0.f, 0.f, 4.f));
    REQUIRE(small.drift.strain() == 16u);
    REQUIRE(large.drift.strain() == 1u);
    small.set(0, at(1e9f, 0.f, 0.f));
    REQUIRE(small.drift.strain() == 256u);// the most one row is charged
    small.set(0, at(5.f, 0.f, 0.f, 0.f));
    REQUIRE(small.drift.strain() == 256u);// parked at scale 0: no size to measure by
    small.set(0, at(0.f, 0.f, 0.f));
    REQUIRE(small.drift.strain() == 0u);// back home
}

TEST_CASE("the sum over the rows is the one a fresh count gives, through builds and new counts") {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> far(-30.f, 30.f);
    Tree t(grid(3000));
    auto home = t.rows;
    for (int round = 0; round < 60; ++round) {
        for (int k = 0; k < 200; ++k) {
            const size_t i = rng() % t.rows.size();
            t.set(i, at(home[i][12] + far(rng), far(rng), home[i][14]));
        }
        double want = 0;
        for (size_t i = 0; i < t.rows.size(); ++i) {
            const float dx = t.rows[i][12] - home[i][12], dy = t.rows[i][13] - home[i][13], dz = t.rows[i][14] - home[i][14];
            want += std::min(dx * dx + dy * dy + dz * dz, 256.f);
        }
        REQUIRE(std::abs(double(t.drift.strain()) - want) < 20.0);// each row to 1/256
        if (round % 7 == 6) {
            // Rows come and go: that is a build, and they all start from there.
            t.rows.resize(round % 2 ? 2500 : 3300, at(1.f, 2.f, 3.f));
            t.build();
            home = t.rows;
            REQUIRE(t.drift.strain() == 0u);
        }
    }
}
