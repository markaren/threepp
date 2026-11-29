// QuadSim answers SITL's frames: one substep for each new frame, and for a frame
// it has already answered, the answer it gave.
//
// ArduPilot's SITL re-sends the frame it has had no reply to (every 10 s). A
// second substep for it would move the vehicle, and the clock of the reply, with
// nothing on SITL's side to account for it.
//
// No socket and no autopilot: QuadSim takes the decoded frame.
//
// Needs the PhysX SDK, so this target only exists where the SDK was found.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/uav/QuadSim.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"

#include <cstdint>
#include <memory>

using namespace threepp;
using namespace threepp::uav;

namespace {

    constexpr std::uint16_t kRate = 400;

    ServoInput servoFrame(std::uint32_t count, std::uint16_t pwm) {
        ServoInput in{};
        in.frameRate = kRate;
        in.frameCount = count;
        in.channels = 16;
        for (int i = 0; i < 4; ++i) in.pwm[i] = pwm;
        return in;
    }

    // A flat box on the plane ground of QuadSim's own world.
    std::shared_ptr<Mesh> drone() {
        auto mesh = Mesh::create(BoxGeometry::create(0.4f, 0.1f, 0.4f), MeshBasicMaterial::create());
        mesh->position.y = 0.05f;
        return mesh;
    }

}// namespace

TEST_CASE("A repeated frame gets the last state and no substep") {

    auto mesh = drone();
    QuadSim quad(kRate, *mesh, nullptr);

    FdmState first{};
    quad.step(servoFrame(1, 1900), first);
    REQUIRE(quad.world().substepCount() == 1);
    REQUIRE(first.timestampSec == 1.0 / kRate);

    // The same frame again: the same answer, the world where it was.
    FdmState again{};
    quad.step(servoFrame(1, 1900), again);
    CHECK(quad.world().substepCount() == 1);
    CHECK(again.timestampSec == first.timestampSec);
    for (int i = 0; i < 3; ++i) {
        CHECK(again.positionNed[i] == first.positionNed[i]);
        CHECK(again.velocityNed[i] == first.velocityNed[i]);
        CHECK(again.gyro[i] == first.gyro[i]);
        CHECK(again.accelBody[i] == first.accelBody[i]);
    }

    // And as often as SITL asks.
    quad.step(servoFrame(1, 1900), again);
    CHECK(quad.world().substepCount() == 1);

    // The next frame is a new one.
    FdmState next{};
    quad.step(servoFrame(2, 1900), next);
    CHECK(quad.world().substepCount() == 2);
    CHECK(next.timestampSec == 2.0 / kRate);
}

TEST_CASE("The frame a restarted SITL begins with is a new one, whatever its count") {

    auto mesh = drone();
    QuadSim quad(kRate, *mesh, nullptr);

    FdmState state{};
    quad.step(servoFrame(1, 1500), state);
    quad.step(servoFrame(2, 1500), state);
    REQUIRE(quad.world().substepCount() == 2);

    // SITL restarted and counts from 1 again; frame 2 is what it sends first.
    quad.reset();
    quad.step(servoFrame(2, 1500), state);
    CHECK(quad.world().substepCount() == 3);
    CHECK(state.timestampSec == 1.0 / kRate);
}
