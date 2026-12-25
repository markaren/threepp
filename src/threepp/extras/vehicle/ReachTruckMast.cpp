// The reach truck's mast, its forks and its wheels.

#include "ReachTruckParts.hpp"

#include <array>
#include <cmath>

using namespace threepp;
using namespace threepp::vehicle;
using namespace threepp::vehicle::build;
using namespace threepp::vehicle::truck;

namespace {

    constexpr float kLiftX = 0.385f, kLiftZ = -0.846f;  // the cylinders that raise the inner two stages
    constexpr float kFreeX = 0.165f, kFreeZ = -0.715f;  // and those that raise the carriage in the innermost
    constexpr float kSheave = 0.045f, kStageSheave = 0.032f;
    constexpr float kStageChainX = 0.318f;
    constexpr float kCarriageAnchor = 0.34f;// where the carriage hangs on its chains

    // An outline seen from above, (x, z), from y0 to y1.
    Solid upright(const Outline& outline, float y0, float y1) {

        Path a, b;
        for (const auto& p : outline) {
            a.emplace_back(p.x, y0, p.y);
            b.emplace_back(p.x, y1, p.y);
        }
        return loft({a, b});
    }

    Solid cuboid(float x0, float x1, float y0, float y1, float z0, float z1) {
        return box({0.5f * (x0 + x1), 0.5f * (y0 + y1), 0.5f * (z0 + z1)}, {x1 - x0, y1 - y0, z1 - z0});
    }

    // About the x axis, its middle at `centre`.
    Matrix4 axle(const Vector3& centre) {

        Matrix4 m;
        m.makeBasis({0.f, 1.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 0.f, -1.f});
        m.setPosition(centre);
        return m;
    }

    // A rolled section that opens to the middle of the truck.
    Outline channel(float outside, float inside, float web, float flange) {

        const float b = kMastBack, f = kMastFront;
        return {{outside, b}, {outside, f}, {inside, f}, {inside, f - flange}, {outside - web, f - flange}, {outside - web, b + flange}, {inside, b + flange}, {inside, b}};
    }

    // One that opens to both sides.
    Outline beam(float middle, float web, float wide, float flange) {

        const float b = kMastBack, f = kMastFront, w = 0.5f * wide, t = 0.5f * web;
        return {{middle + w, b}, {middle + w, b + flange}, {middle + t, b + flange}, {middle + t, f - flange}, {middle + w, f - flange}, {middle + w, f},
                {middle - w, f}, {middle - w, f - flange}, {middle - t, f - flange}, {middle - t, b + flange}, {middle - w, b + flange}, {middle - w, b}};
    }

    Solid roller(float radius, const Vector3& centre, float wide) {

        const float h = 0.5f * wide, e = 0.0025f;
        return revolved({{0.f, -h}, {radius - e, -h}, {radius, -h + e}, {radius, h - e}, {radius - e, h}, {0.f, h}}, 28).moved(axle(centre));
    }

    // A wheel for a chain, with the pin it turns on.
    void sheave(Part& out, float radius, const Vector3& centre) {

        const float r = radius - 0.006f;
        out.add(revolved({{0.f, -0.016f}, {radius + 0.004f, -0.016f}, {radius + 0.004f, -0.012f}, {r, -0.011f}, {r, 0.011f}, {radius + 0.004f, 0.012f}, {radius + 0.004f, 0.016f}, {0.f, 0.016f}}, 28), Slot::Steel, axle(centre), 0.f, 30.f);
        out.add(cylinder(0.011f, -0.026f, 0.026f, 14), Slot::Steel, axle(centre), 0.0015f);
    }

    // A tyre on a hub with a dished face to +x, its middle at the origin.
    Part wheel(float radius, float wide, float rim, int bolts, float boltsAt) {

        Part out;
        const float h = 0.5f * wide, e = 0.010f;
        const Outline tyre{{rim, -h + 0.004f}, {radius - 0.022f, -h}, {radius - e, -h + 0.0015f}, {radius - 0.003f, -h + 0.006f}, {radius, -h + 0.015f},
                           {radius, h - 0.015f}, {radius - 0.003f, h - 0.006f}, {radius - e, h - 0.0015f}, {radius - 0.022f, h}, {rim, h - 0.004f}};
        out.add(revolved(tyre, 56, true), Slot::Tyre, axle({}), 0.f, 50.f);
        const Outline hub{{0.f, -h + 0.012f}, {rim + 0.001f, -h + 0.012f}, {rim + 0.001f, h - 0.006f}, {rim - 0.008f, h - 0.006f}, {rim - 0.013f, h - 0.018f},
                          {0.55f * rim, h - 0.022f}, {0.44f * rim, h - 0.014f}, {0.44f * rim, h - 0.004f}, {0.40f * rim, h}, {0.f, h}};
        out.add(revolved(hub, 48), Slot::Cast, axle({}), 0.0012f, 30.f);
        for (int i = 0; i < bolts; ++i) {
            const float a = math::TWO_PI * (static_cast<float>(i) + 0.5f) / static_cast<float>(bolts);
            out.bolt({h - 0.0205f, boltsAt * std::cos(a), boltsAt * std::sin(a)}, {1.f, 0.f, 0.f}, 0.0085f);
        }
        return out;
    }

}// namespace

namespace threepp::vehicle::truck {

    // ---------------------------------------------------------------------- wheels

    Part loadWheel() { return wheel(T::loadWheelRadius, 0.100f, 0.098f, 5, 0.066f); }

    Part driveWheel() { return wheel(T::driveWheelRadius, 0.115f, 0.122f, 7, 0.086f); }

    Part driveUnit() {

        Part out;
        // The gearbox stands beside the wheel and reaches over it to the motor.
        const float r = T::driveWheelRadius;
        const auto leg = roundedRect(0.150f, 0.310f, 0.060f, 6);
        Path a, b;
        for (const auto& p : leg) {
            a.emplace_back(-0.074f, r + 0.045f + p.y, p.x);
            b.emplace_back(-0.118f, r + 0.045f + p.y, p.x * 0.88f);
        }
        out.add(loft({a, b}), Slot::Cast, 0.006f);
        out.add(cylinder(0.105f, 2.f * r + 0.010f, 2.f * r + 0.055f, 36), Slot::Cast, 0.006f);
        out.add(cylinder(0.090f, 2.f * r + 0.055f, 2.f * r + 0.240f, 32), Slot::Frame, 0.005f);
        for (int i = 0; i < 6; ++i) {
            const float t = math::TWO_PI * static_cast<float>(i) / 6.f;
            out.bolt({-0.116f, r + 0.036f * std::cos(t), 0.036f * std::sin(t)}, {-1.f, 0.f, 0.f}, 0.006f);
        }
        return out;
    }

    Part caster() {

        Part out;
        const float r = kCasterRadius;
        for (const float x : {-0.026f, 0.026f}) {
            const Vector3 hub(x, r, 0.f);
            out.add(revolved({{0.045f, -0.018f}, {r - 0.004f, -0.018f}, {r, -0.013f}, {r, 0.013f}, {r - 0.004f, 0.018f}, {0.045f, 0.018f}}, 32, true), Slot::Tyre, axle(hub), 0.f, 50.f);
            out.add(cylinder(0.0455f, -0.016f, 0.016f, 28), Slot::Cast, axle(hub), 0.002f);
        }
        for (const float x : {-0.055f, 0.055f}) out.add(cuboid(x - 0.004f, x + 0.004f, r - 0.025f, 0.175f, -0.030f, 0.030f), Slot::Frame, 0.002f);
        out.add(cuboid(-0.059f, 0.059f, 0.165f, 0.175f, -0.045f, 0.045f), Slot::Frame, 0.003f);
        out.bolt({0.059f, r, 0.f}, {1.f, 0.f, 0.f}, 0.010f);
        return out;
    }

    // ---------------------------------------------------------------------- the mast

    Part outerStage(const Mast& mast) {

        Part out;
        const float y0 = kMastFoot, y1 = mast.top();
        out.both(upright(channel(0.434f, 0.383f, 0.013f, 0.019f), y0, y1), Slot::Mast, 0.0022f);
        // the bright tracks of the rollers
        out.both(cuboid(0.4205f, 0.4215f, y0 + 0.02f, y1 - 0.02f, kMastBack + 0.022f, kMastFront - 0.022f), Slot::Steel);
        // what holds the two together behind them
        const auto tie = [&](float low, float high) {
            out.add(cuboid(-0.434f, 0.434f, low, high, kMastBack - 0.034f, kMastBack - 0.001f), Slot::Mast, 0.004f);
        };
        tie(y0, y0 + 0.16f);
        tie(y1 - 0.30f, y1 - 0.18f);
        out.add(cuboid(-0.434f, 0.434f, y0 + 0.01f, y0 + 0.05f, kMastBack, kMastFront - 0.02f), Slot::Mast, 0.004f);

        // the carriage that rolls between the legs
        for (const float z : {kMastFront - 0.030f, kMastBack + 0.010f}) {
            out.both(roller(0.052f, {0.452f, 0.202f, z}, 0.026f), Slot::Steel);
        }
        out.both(cuboid(0.434f, 0.440f, 0.12f, 0.285f, kMastBack - 0.034f, kMastFront + 0.020f), Slot::Mast, 0.003f);

        // the lift cylinders, clamped to the ties, and their pipe
        for (const float side : {-1.f, 1.f}) {
            const Matrix4 at_ = at({side * kLiftX, 0.f, kLiftZ});
            out.add(revolved({{0.f, y0 + 0.02f}, {0.031f, y0 + 0.02f}, {0.031f, y1 - 0.085f}, {0.036f, y1 - 0.083f}, {0.036f, y1 - 0.045f}, {0.024f, y1 - 0.040f}, {0.f, y1 - 0.040f}}, 26), Slot::Mast, at_, 0.001f, 30.f);
            for (const float y : {y0 + 0.09f, y1 - 0.24f}) {
                out.add(cuboid(side * kLiftX - 0.044f, side * kLiftX + 0.044f, y - 0.018f, y + 0.018f, kLiftZ - 0.041f, kMastBack - 0.020f), Slot::Mast, 0.004f);
                for (const float x : {-0.036f, 0.036f}) out.bolt({side * kLiftX + x, y, kLiftZ - 0.041f}, {0.f, 0.f, -1.f}, 0.007f);
            }
            out.add(tube(bent({{side * 0.349f, y1 - 0.075f, kLiftZ}, {side * 0.338f, y1 - 0.075f, kLiftZ}, {side * 0.338f, y0 + 0.10f, kLiftZ}, {side * 0.10f, y0 + 0.10f, kLiftZ}}, 0.022f), 0.007f, 10), Slot::Steel, 0.f, 60.f);
        }
        // the rod that pushes it out, which goes into the body
        out.add(tube({0.f, 0.205f, kMastBack - 0.02f}, {0.f, 0.205f, kMastBack - 0.02f - T::reach - 0.06f}, 0.017f, 20), Slot::Chrome);
        out.add(cuboid(-0.045f, 0.045f, 0.165f, 0.245f, kMastBack - 0.052f, kMastBack - 0.030f), Slot::Mast, 0.004f);
        return out;
    }

    Part middleStage(const Mast& mast) {

        Part out;
        const float y0 = kMastFoot + 0.010f, y1 = mast.top() - 0.004f;
        out.both(upright(beam(kMiddleX, 0.012f, 0.056f, 0.017f), y0, y1), Slot::Mast, 0.0022f);
        out.both(cuboid(kMiddleX - 0.0072f, kMiddleX - 0.0062f, y0 + 0.02f, y1 - 0.02f, kMastBack + 0.020f, kMastFront - 0.020f), Slot::Steel);
        // Between the ties of the stage outside it and the stage inside it.
        const auto tie = [&](float low, float high, float reach_) {
            out.add(cuboid(-reach_, reach_, low, high, kMastBack - 0.0005f - 0.022f, kMastBack - 0.0005f), Slot::Mast, 0.003f);
        };
        // the rods of the cylinders hold it by its head
        out.add(cuboid(-0.420f, 0.420f, y1 - 0.004f, y1 + 0.030f, kLiftZ - 0.030f, kMastBack + 0.004f), Slot::Mast, 0.004f);
        tie(y1 - 0.10f, y1 - 0.004f, 0.371f);
        tie(y0 + 0.40f, y0 + 0.50f, 0.371f);
        out.both(roller(0.056f, {0.394f, y0 + 0.075f, 0.5f * (kMastBack + kMastFront)}, 0.024f), Slot::Steel);
        for (const float side : {-1.f, 1.f}) {
            out.add(cylinder(0.021f, y1 - mast.length + 0.12f, y1 - 0.004f, 24), Slot::Chrome, at({side * kLiftX, 0.f, kLiftZ}));
            sheave(out, kStageSheave, {side * kStageChainX, y1 + 0.052f, kLiftZ});
            for (const float x : {-0.022f, 0.022f}) {
                out.add(cuboid(side * kStageChainX + x - 0.004f, side * kStageChainX + x + 0.004f, y1 + 0.028f, y1 + 0.070f, kLiftZ - 0.016f, kLiftZ + 0.016f), Slot::Mast, 0.0015f);
            }
        }
        return out;
    }

    Part innerStage(const Mast& mast) {

        Part out;
        const float y0 = kMastFoot + 0.020f, y1 = mast.top() - 0.008f;
        out.both(upright(beam(kInnerX, 0.012f, 0.056f, 0.017f), y0, y1), Slot::Mast, 0.0022f);
        out.both(cuboid(kInnerX - 0.0072f, kInnerX - 0.0062f, y0 + 0.02f, y1 - 0.02f, kMastBack + 0.020f, kMastFront - 0.020f), Slot::Steel);
        for (const float y : {y0 + 0.05f, 0.5f * (y0 + y1) + 0.35f, y1 - 0.06f}) {
            out.add(cuboid(-0.262f, 0.262f, y - 0.045f, y + 0.045f, kMastBack + 0.0005f, kMastBack + 0.0225f), Slot::Mast, 0.003f);
        }
        out.both(roller(0.056f, {0.327f, y0 + 0.075f, 0.5f * (kMastBack + kMastFront)}, 0.020f), Slot::Steel);
        // the cylinders of the free lift stand on it
        out.add(cuboid(-0.262f, 0.262f, y0, y0 + 0.022f, kMastBack + 0.02f, kFreeZ + 0.045f), Slot::Mast, 0.003f);
        const float head = kCarriageAnchor + 0.10f + 0.5f * mast.free - 0.060f;
        for (const float side : {-1.f, 1.f}) {
            const Matrix4 m = at({side * kFreeX, 0.f, kFreeZ});
            out.add(revolved({{0.f, y0 + 0.01f}, {0.0265f, y0 + 0.01f}, {0.0265f, head - 0.045f}, {0.031f, head - 0.043f}, {0.031f, head - 0.006f}, {0.020f, head}, {0.f, head}}, 24), Slot::Mast, m, 0.001f, 30.f);
            // where the chain's still end is made fast
            out.add(cuboid(side * kFreeX - 0.024f, side * kFreeX + 0.024f, head - 0.30f, head - 0.24f, kFreeZ - kSheave - 0.014f, kFreeZ), Slot::Mast, 0.003f);
        }
        for (const float side : {-1.f, 1.f}) {// and the chains that raise it, at its foot
            out.add(cuboid(side * kStageChainX - 0.016f, side * kStageChainX + 0.016f, y0 + 0.02f, y0 + 0.07f, kLiftZ + kStageSheave - 0.010f, kMastBack + 0.004f), Slot::Mast, 0.003f);
        }
        return out;
    }

    Part freeLiftRod(const Mast& mast) {

        Part out;
        const float axleY = kCarriageAnchor + 0.10f + 0.5f * mast.free;
        for (const float side : {-1.f, 1.f}) {
            out.add(cylinder(0.017f, axleY - 0.5f * mast.free - 0.12f, axleY - 0.040f, 20), Slot::Chrome, at({side * kFreeX, 0.f, kFreeZ}));
            sheave(out, kSheave, {side * kFreeX, axleY, kFreeZ});
            for (const float x : {-0.022f, 0.022f}) {
                out.add(cuboid(side * kFreeX + x - 0.004f, side * kFreeX + x + 0.004f, axleY - 0.050f, axleY + 0.020f, kFreeZ - 0.018f, kFreeZ + 0.018f), Slot::Mast, 0.0015f);
            }
        }
        out.add(cuboid(-kFreeX - 0.026f, kFreeX + 0.026f, axleY - 0.066f, axleY - 0.046f, kFreeZ - 0.020f, kFreeZ + 0.020f), Slot::Mast, 0.003f);
        return out;
    }

    // ---------------------------------------------------------------------- what goes up and down

    Part carriage() {

        Part out;
        const float y0 = 0.095f, y1 = y0 + kCarriageHeight;
        // Two plates between the inner channels, with their rollers, and the bars before the mast.
        out.both(cuboid(0.226f, 0.242f, y0, y1, kMastBack + 0.045f, -0.575f), Slot::Mast, 0.003f);
        for (const float y : {y0 + 0.070f, y1 - 0.070f}) out.both(roller(0.054f, {0.254f, y, 0.5f * (kMastBack + kMastFront)}, 0.022f), Slot::Steel);
        for (const float y : {y0 + 0.050f, y1 - 0.045f}) out.add(cuboid(-0.375f, 0.375f, y - 0.045f, y + 0.045f, -0.600f, -0.566f), Slot::Mast, 0.004f);
        for (const float side : {-1.f, 1.f}) {
            const float x = side * kFreeX, z = kFreeZ + kSheave;
            out.add(cuboid(x - 0.020f, x + 0.020f, kCarriageAnchor - 0.075f, kCarriageAnchor, z - 0.012f, -0.590f), Slot::Mast, 0.003f);
            out.add(cylinder(0.006f, kCarriageAnchor - 0.095f, kCarriageAnchor + 0.018f, 12), Slot::Steel, at({x, 0.f, z}));
        }
        return out;
    }

    Part shifter() {

        Part out;
        const float y0 = 0.085f, y1 = 0.555f, z0 = -0.562f, z1 = -0.534f;
        out.add(cuboid(-0.355f, 0.355f, y0, y0 + 0.085f, z0, z1), Slot::Frame, 0.004f);
        out.add(cuboid(-0.355f, 0.355f, y1 - 0.075f, y1, z0, z1), Slot::Frame, 0.004f);
        for (const float x : {-0.330f, -0.075f, 0.075f, 0.330f}) out.add(cuboid(x - 0.025f, x + 0.025f, y0 + 0.08f, y1 - 0.07f, z0, z1), Slot::Frame, 0.004f);
        // the little cylinder that moves it, and those that tilt the forks
        out.add(tube({-0.20f, y1 + 0.022f, -0.580f}, {0.06f, y1 + 0.022f, -0.580f}, 0.017f, 18), Slot::Mast, 0.002f);
        out.add(tube({0.06f, y1 + 0.022f, -0.580f}, {0.22f, y1 + 0.022f, -0.580f}, 0.009f, 14), Slot::Chrome);
        out.both(cuboid(0.215f, 0.235f, y1 - 0.01f, y1 + 0.040f, -0.596f, -0.545f), Slot::Frame, 0.003f);
        out.both(cylinder(0.022f, -0.016f, 0.026f, 18).moved(along({0.205f, y1 - 0.135f, -0.552f}, {0.f, 0.f, 1.f})), Slot::Chrome, 0.002f);
        out.both(cuboid(0.292f, 0.316f, kTiltY - 0.030f, kTiltY + 0.030f, -0.545f, kTiltZ + 0.022f), Slot::Frame, 0.004f);
        return out;
    }

    Part forks() {

        Part out;
        // the frame that they hang on
        const float back = T::forkFace - 0.045f;
        for (const float y : {0.135f, 0.500f}) {
            out.add(cuboid(-0.350f, 0.350f, y - 0.034f, y + 0.034f, back - 0.026f, back - 0.0005f), Slot::Frame, 0.004f);
        }
        out.both(cuboid(0.325f, 0.349f, 0.12f, 0.51f, back - 0.024f, back - 0.002f), Slot::Frame, 0.003f);
        out.both(cylinder(0.015f, -0.022f, 0.030f, 18).moved(axle({0.302f, kTiltY, kTiltZ})), Slot::Steel, 0.002f);

        // One fork: along its outside, which is behind and under it, and along the side that carries.
        struct Station {
            float z, y, zi, yi, half;
        };
        const float under = T::forkLow - T::forkThickness, top = T::forkLow, w = 0.5f * T::forkWidth, tip = T::forkFace + T::forkLength;
        std::vector<Station> line{{back, 0.560f, T::forkFace, 0.560f, w}, {back, 0.360f, T::forkFace, 0.360f, w}, {back, under + 0.055f, T::forkFace, top + 0.015f, w}};
        for (int i = 1; i <= 6; ++i) {
            const float a = 0.5f * math::PI * static_cast<float>(i) / 6.f;
            line.push_back({back + 0.055f * (1.f - std::cos(a)), under + 0.055f * (1.f - std::sin(a)), T::forkFace + 0.015f * (1.f - std::cos(a)), top + 0.015f * (1.f - std::sin(a)), w});
        }
        line.push_back({tip - 0.62f, under, tip - 0.62f, top, w});
        line.push_back({tip - 0.30f, under + 0.013f, tip - 0.30f, top, w});
        line.push_back({tip - 0.095f, under + 0.0235f, tip - 0.095f, top - 0.0005f, w});
        line.push_back({tip - 0.030f, under + 0.0265f, tip - 0.030f, top - 0.002f, 0.76f * w});
        line.push_back({tip, under + 0.0285f, tip - 0.004f, top - 0.0045f, 0.46f * w});
        for (const float side : {-1.f, 1.f}) {
            const float x = side * 0.5f * T::forkApart;
            std::vector<Path> sections;
            for (const auto& s : line) sections.push_back({{x - s.half, s.y, s.z}, {x + s.half, s.y, s.z}, {x + s.half, s.yi, s.zi}, {x - s.half, s.yi, s.zi}});
            out.add(loft(sections), Slot::Fork, 0.003f, 24.f);
            // the hooks over the frame
            for (const float y : {0.112f, 0.536f}) out.add(cuboid(x - 0.045f, x + 0.045f, y - 0.018f, y + 0.018f, back - 0.034f, back + 0.004f), Slot::Fork, 0.003f);
            out.add(cylinder(0.009f, -0.004f, 0.026f, 14), Slot::Steel, at({x, 0.545f, back - 0.012f}), 0.0015f);
        }
        return out;
    }

    // ---------------------------------------------------------------------- the chains

    Part chain(float length) {

        // Plates on pins: as thick as they are at a pin, and slimmer between two.
        constexpr float pitch = 0.019f;
        Part out;
        const int n = std::max(1, static_cast<int>(std::lround(length / pitch)));
        const float step = length / static_cast<float>(n);
        std::vector<Path> sections;
        for (int i = 0; i <= 2 * n; ++i) {
            const float y = -0.5f * step * static_cast<float>(i), z = i % 2 ? 0.0082f : 0.0050f, x = i % 2 ? 0.0105f : 0.0085f;
            sections.push_back({{-x, y, -z}, {x, y, -z}, {x, y, z}, {-x, y, z}});
        }
        out.add(loft(sections), Slot::Steel, 0.f, 12.f);
        return out;
    }

    std::vector<Run> chains(const Mast& mast, float lift) {

        const auto s = mast.at(lift);
        std::vector<Run> out;
        // from the carriage over the free lift's wheels to the innermost stage
        const float over = kCarriageAnchor + 0.10f + 0.5f * mast.free + 0.5f * s.carriage + s.inner;
        const float still = kCarriageAnchor + 0.10f + 0.5f * mast.free - 0.31f + s.inner;
        // from the innermost stage over the wheels on the middle one's head to the outer one
        const float head = mast.top() + 0.048f + s.middle;
        for (const float side : {-1.f, 1.f}) {
            const auto hang = [&](float x, float z, float from, float to) { out.push_back({{side * x, from, z}, from - to}); };
            hang(kFreeX, kFreeZ + kSheave, over, kCarriageAnchor + s.carriage + s.inner);
            hang(kFreeX, kFreeZ - kSheave, over, still);
            hang(kStageChainX, kLiftZ + kStageSheave, head, kMastFoot + 0.085f + s.inner);
            hang(kStageChainX, kLiftZ - kStageSheave, head, mast.top() - 0.20f);
        }
        return out;
    }

}// namespace threepp::vehicle::truck
