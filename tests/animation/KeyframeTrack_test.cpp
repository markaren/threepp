
#include <catch2/catch_test_macros.hpp>

#include "threepp/animation/tracks/NumberKeyframeTrack.hpp"
#include "threepp/animation/tracks/VectorKeyframeTrack.hpp"

#include <stdexcept>

using namespace threepp;

TEST_CASE("KeyframeTrack rejects empty times") {

    // getValueSize() divides by the time count and interpolation copies a
    // sample at size()-1; an empty track was UB deferred to first playback.
    CHECK_THROWS_AS(NumberKeyframeTrack("t", {}, {}), std::invalid_argument);
    CHECK_THROWS_AS(NumberKeyframeTrack("t", {}, {1.f}), std::invalid_argument);
}

TEST_CASE("KeyframeTrack rejects mismatched value counts") {

    CHECK_THROWS_AS(NumberKeyframeTrack("t", {0.f, 1.f}, {}), std::invalid_argument);
    // 2 times cannot carry 3 values in any integral stride
    CHECK_THROWS_AS(VectorKeyframeTrack("t", {0.f, 1.f}, {1.f, 2.f, 3.f}), std::invalid_argument);
}

TEST_CASE("the interpolation an application sets as the KeyframeTrack default is the one a new track takes") {

    // The track is built inside threepp: with a shared build the application's setting only counts if the
    // application and the library read one and the same variable (and the application can name it at all).
    struct Restore {

        const Interpolation interpolation = KeyframeTrack::defaultInterpolation;

        ~Restore() { KeyframeTrack::defaultInterpolation = interpolation; }
    } restore;

    KeyframeTrack::defaultInterpolation = Interpolation::Discrete;

    CHECK(NumberKeyframeTrack("t", {0.f, 1.f}, {0.f, 1.f}).getInterpolation() == Interpolation::Discrete);
}
