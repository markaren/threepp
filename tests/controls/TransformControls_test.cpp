
#include "threepp/controls/TransformControls.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/input/PeripheralsEventSource.hpp"

#include <catch2/catch_test_macros.hpp>

using namespace threepp;

// The program's own, in the global namespace. The linker keeps one function
// where two types of a name each have a destructor, and reports nothing.
struct State {

    static inline int destroyed = 0;

    ~State() { ++destroyed; }
};

namespace {

    class FakeEventSource: public PeripheralsEventSource {

    public:
        [[nodiscard]] WindowSize size() const override {

            return {800, 600};
        }
    };

}// namespace

TEST_CASE("A program may have a type of its own called State") {

    {
        State mine;
    }
    REQUIRE(State::destroyed == 1);

    PerspectiveCamera camera(60, 800.f / 600.f, 0.1f, 100.f);
    camera.position.set(3, 4, 5);
    FakeEventSource events;
    {
        TransformControls controls(camera, events);
        controls.updateMatrixWorld(true);
    }
    CHECK(State::destroyed == 1);
}
