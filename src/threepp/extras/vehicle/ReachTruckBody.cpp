// The reach truck's chassis, the driver's place and the roof over it.

#include "ReachTruckParts.hpp"

#include <algorithm>
#include <array>
#include <cmath>

using namespace threepp;
using namespace threepp::vehicle;
using namespace threepp::vehicle::build;
using namespace threepp::vehicle::truck;

namespace {

    constexpr float kPi = math::PI;
    constexpr float kSkirt = 0.13f, kDeck = 0.335f, kSeam = 0.545f;// the chassis' lower edge and its top; between the body's two colours
    constexpr float kCorner = 0.235f;                              // the radius of its back corners
    constexpr float kEntryBack = -1.555f;                          // where the body ends beside the way in

    Solid cuboid(float x0, float x1, float y0, float y1, float z0, float z1) {
        return box({0.5f * (x0 + x1), 0.5f * (y0 + y1), 0.5f * (z0 + z1)}, {x1 - x0, y1 - y0, z1 - z0});
    }

    // An outline seen from the left, (z, y), from x0 to x1.
    Solid slab(const Outline& outline, float x0, float x1) {

        Path a, b;
        for (const auto& p : outline) {
            a.emplace_back(x0, p.y, p.x);
            b.emplace_back(x1, p.y, p.x);
        }
        return loft({a, b});
    }

    // An outline seen from above, (x, z), from y0 to y1.
    Solid upright(const Outline& outline, float y0, float y1) {

        Path a, b;
        for (const auto& p : outline) {
            a.emplace_back(p.x, y0, p.y);
            b.emplace_back(p.x, y1, p.y);
        }
        return loft({a, b});
    }

    // Something soft: a rounded block about the origin whose edges are drawn in, y up.
    Solid pillow(float wide, float high, float deep, float corner, float edge, float crown = 0.f) {

        std::vector<Path> rows;
        const auto row = [&](float y, float in) {
            Path r;
            for (const auto& p : roundedRect(wide - 2.f * in, deep - 2.f * in, std::max(corner - in, 0.004f), 6)) r.emplace_back(p.x, y, p.y);
            rows.push_back(std::move(r));
        };
        constexpr int steps = 5;
        for (int i = 0; i <= steps; ++i) {
            const float a = 0.5f * kPi * static_cast<float>(i) / steps;
            row(-0.5f * high + edge * (1.f - std::sin(a)), edge * (1.f - std::cos(a)));
        }
        for (int i = steps; i >= 0; --i) {
            const float a = 0.5f * kPi * static_cast<float>(i) / steps;
            row(0.5f * high - edge * (1.f - std::sin(a)), edge * (1.f - std::cos(a)));
        }
        if (crown > 0.f) {
            row(0.5f * high + 0.6f * crown, edge + 0.22f * std::min(wide, deep));
            row(0.5f * high + crown, edge + 0.36f * std::min(wide, deep));
        }
        return loft(rows);
    }

    Matrix4 placed(const Vector3& position, const Vector3& up, const Vector3& front) { return along(position, up, front); }

    // Round the back of the body, from the way in on the left to the battery on the right: points in (x, z) and the
    // direction out of it there.
    struct Round {
        std::vector<Vector2> points, out;
        std::vector<float> share;// of the way round

        explicit Round(float inset = 0.f) {

            const float x = kHalf - inset, z = -T::rear + inset, r = kCorner - inset;
            const auto put = [&](float px, float pz, float nx, float nz) {
                if (!points.empty() && points.back().distanceTo({px, pz}) < 1e-4f) return;// where a bend meets a straight
                points.emplace_back(px, pz);
                out.emplace_back(nx, nz);
            };
            const auto line = [&](const Vector2& a, const Vector2& b, const Vector2& n, int steps) {
                for (int i = 0; i < steps; ++i) {
                    const Vector2 p = a + (b - a) * (static_cast<float>(i) / static_cast<float>(steps));
                    put(p.x, p.y, n.x, n.y);
                }
            };
            constexpr int bend = 10;
            const float from = std::asin((z + r - kEntryBack) / r);// the way in ends within the bend
            for (int i = 0; i <= bend; ++i) {
                const float a = from + (0.5f * kPi - from) * static_cast<float>(i) / bend;
                put(x - r + r * std::cos(a), z + r - r * std::sin(a), std::cos(a), -std::sin(a));
            }
            line({x - r, z}, {-x + r, z}, {0.f, -1.f}, 8);
            for (int i = 0; i <= bend; ++i) {
                const float a = 0.5f * kPi * static_cast<float>(i) / bend;
                put(-x + r - r * std::sin(a), z + r - r * std::cos(a), -std::sin(a), -std::cos(a));
            }
            line({-x, z + r}, {-x, kCabFront - 0.004f}, {-1.f, 0.f}, 4);
            put(-x, kCabFront - 0.004f, -1.f, 0.f);

            float s = 0.f;
            share.push_back(0.f);
            for (std::size_t i = 1; i < points.size(); ++i) share.push_back(s += points[i].distanceTo(points[i - 1]));
            for (auto& v : share) v /= s;
        }
    };

    // How high the body is there: low beside the way in, and up in a curve to the back.
    float edgeAt(float share) {

        const float t = std::clamp(share / 0.20f, 0.f, 1.f);
        return 0.80f + (kWall - 0.80f) * t * t * (3.f - 2.f * t);
    }

    // A skin round the back from y0 to the curve of `top`, drawn in a little towards its upper edge and rolled over there.
    Solid skin(const Round& round, float y0, const std::function<float(float)>& top, float crown, float roll, float thick) {

        std::vector<Path> rows;
        const auto row = [&](const std::function<std::pair<float, float>(float)>& at_) {// height and inset, by the height of the edge
            Path r;
            for (std::size_t i = 0; i < round.points.size(); ++i) {
                const auto [y, in] = at_(top(round.share[i]));
                r.emplace_back(round.points[i].x - round.out[i].x * in, y, round.points[i].y - round.out[i].y * in);
            }
            rows.push_back(std::move(r));
        };
        row([&](float) { return std::pair(y0, 0.006f); });
        row([&](float) { return std::pair(y0 + 0.007f, 0.f); });
        constexpr int steps = 7;
        for (int i = 1; i <= steps; ++i) {
            const float t = static_cast<float>(i) / steps;
            row([&, t](float high) { return std::pair(y0 + 0.007f + (high - roll - y0 - 0.007f) * t, crown * t * t); });
        }
        for (int i = 1; roll > 0.f && i <= 4; ++i) {
            const float a = 0.5f * kPi * static_cast<float>(i) / 4.f;
            row([&, a](float high) { return std::pair(high - roll * (1.f - std::sin(a)), crown + roll * (1.f - std::cos(a))); });
        }
        if (roll > 0.f) row([&](float high) { return std::pair(high - 0.004f, crown + roll + 0.022f); });
        return sheet(rows, thick, [](const Vector3& p) { return Vector3(p.x, 0.15f, std::min(p.z + 1.25f, 0.f) * 1.4f); });
    }

    Part::Choice skinned(Slot slot) {
        return [slot](int tag) { return tag == kInside ? Slot::Plastic : slot; };
    }

    // ---------------------------------------------------------------------- the legs

    void legs(Part& out) {

        const float in = T::legInside, on = kHalf, top = T::legHeight, low = 0.075f;
        // the beam, and a rib along its outside
        out.both(cuboid(in + 0.006f, on - 0.004f, low, top, -1.16f, -0.185f), Slot::Frame, 0.007f);
        // the track that the mast's rollers run in
        out.both(cuboid(in, in + 0.010f, top - 0.064f, top - 0.044f, -0.93f, 0.035f), Slot::Steel, 0.0015f);
        out.both(cuboid(in, in + 0.010f, 0.128f, 0.148f, -0.93f, -0.19f), Slot::Steel, 0.0015f);

        // Round the wheel: a cheek on both sides, cut out over the wheel, and a cover from the one to the other.
        const float r = T::loadWheelRadius + 0.012f, end = T::front;
        Outline rim{{-0.190f, top}, {0.060f, top}};
        for (int i = 1; i <= 5; ++i) {// down over the end in a curve
            const float a = 0.5f * kPi * static_cast<float>(i) / 5.f;
            rim.emplace_back(0.060f + (end - 0.060f) * std::sin(a), top - 0.150f * (1.f - std::cos(a)));
        }
        rim.emplace_back(end, 0.105f);
        rim.emplace_back(end - 0.022f, low);
        const auto cheek = [&](float opening) {
            Outline o = rim;
            const float dy = low - T::loadWheelRadius, from = std::asin(dy / opening);
            constexpr int steps = 16;
            for (int i = 0; i <= steps; ++i) {
                const float a = from + (kPi - 2.f * from) * static_cast<float>(i) / steps;
                o.emplace_back(opening * std::cos(a), T::loadWheelRadius + opening * std::sin(a));
            }
            o.emplace_back(-0.190f, low);
            return o;
        };
        out.both(slab(cheek(0.118f), on - 0.022f, on - 0.004f), Slot::Frame, 0.0035f);
        out.both(slab(cheek(r), in + 0.004f, in + 0.020f), Slot::Frame, 0.003f);
        Outline cover;
        for (std::size_t i = 0; i + 1 < rim.size(); ++i) cover.push_back(rim[i]);
        for (std::size_t i = cover.size(); i-- > 0;) {
            const auto& p = rim[i];
            const float x = p.x < 0.05f ? p.x : p.x - 0.016f * (p.x - 0.05f) / (end - 0.05f);
            cover.emplace_back(x, p.y - (p.x < 0.05f ? 0.014f : 0.014f * (end - p.x) / (end - 0.05f)));
        }
        out.both(slab(cover, in + 0.010f, on - 0.012f), Slot::Frame, 0.002f, 30.f);
        // the axle, with the plate that keeps it from turning
        const float hub = T::loadWheelRadius;
        out.both(tube({in - 0.001f, hub, 0.f}, {on - 0.012f, hub, 0.f}, 0.021f, 20), Slot::Steel);
        // a strip of paint along the outside, that shows where the leg is
        out.both(cuboid(on - 0.005f, on - 0.0025f, 0.222f, 0.262f, -0.86f, -0.20f), Slot::Paint, 0.001f);
    }

    // ---------------------------------------------------------------------- the chassis and the body on it

    void chassis(Part& out) {

        // The lower part, round at the back. Under the driver's step it is lower.
        const float x = kHalf - 0.006f, z = -T::rear + 0.006f, r = kCorner - 0.006f;
        Outline plan{{x, kBodyFront - 0.02f}};
        for (int i = 0; i <= 10; ++i) {
            const float a = 0.5f * kPi * static_cast<float>(i) / 10.f;
            plan.emplace_back(x - r + r * std::cos(a), z + r - r * std::sin(a));
        }
        for (int i = 0; i <= 10; ++i) {
            const float a = 0.5f * kPi * static_cast<float>(i) / 10.f;
            plan.emplace_back(-x + r - r * std::sin(a), z + r - r * std::cos(a));
        }
        plan.emplace_back(-x, kBodyFront - 0.02f);
        out.add(upright(plan, kSkirt + 0.055f, kDeck), Slot::Frame, 0.008f, 24.f);
        // its lower edge drawn in, dark
        Outline inner = plan;
        for (auto& p : inner) p.set(p.x * 0.955f, p.y + (p.y < -1.3f ? 0.026f : 0.f));
        out.add(upright(inner, kSkirt, kSkirt + 0.056f), Slot::Grille, 0.004f, 24.f);

        // --- the driver's floor, and the step up to it
        Outline floor;
        for (const auto& p : Round(0.014f).points) floor.emplace_back(std::min(p.x, 0.452f), p.y);
        floor.erase(floor.begin(), std::find_if(floor.begin(), floor.end(), [](const Vector2& p) { return p.x < 0.452f; }) - 1);
        floor.insert(floor.begin(), {0.452f, kCabFront - 0.004f});
        out.add(upright(floor, kDeck - 0.01f, kFloor - 0.008f), Slot::Frame, 0.004f, 24.f);
        out.add(cuboid(-0.06f, 0.455f, kFloor - 0.008f, kFloor, -1.555f, kCabFront - 0.008f), Slot::Rubber, 0.003f);
        for (int i = 0; i < 9; ++i) {
            const float z0 = -1.525f + 0.037f * static_cast<float>(i);
            out.add(cuboid(-0.03f, 0.43f, kFloor - 0.001f, kFloor + 0.0025f, z0, z0 + 0.012f), Slot::Rubber, 0.001f);
        }
        out.add(cuboid(0.462f, kHalf - 0.016f, kDeck - 0.004f, kDeck + 0.006f, kEntryBack + 0.012f, kCabFront - 0.012f), Slot::Rubber, 0.003f);
        for (int i = 0; i < 4; ++i) {
            const float x0 = 0.478f + 0.036f * static_cast<float>(i);
            out.add(cuboid(x0, x0 + 0.014f, kDeck + 0.005f, kDeck + 0.009f, kEntryBack + 0.03f, kCabFront - 0.03f), Slot::Rubber, 0.001f);
        }
        out.add(cuboid(kHalf - 0.014f, kHalf - 0.0055f, kDeck - 0.030f, kDeck + 0.004f, -T::rear + kCorner, kCabFront - 0.012f), Slot::Signal, 0.002f);

        // --- what the seat stands on, over the drive wheel's motor
        std::vector<Path> box_;
        for (const auto& [y, in] : {std::pair(kFloor - 0.01f, 0.f), std::pair(0.72f, 0.012f), std::pair(0.835f, 0.040f), std::pair(0.850f, 0.060f)}) {
            Path row;
            for (const auto& p : roundedRect(0.46f - 2.f * in, 0.43f - 2.f * in, 0.055f, 5)) row.emplace_back(-0.300f + p.x, y, -1.405f + p.y);
            box_.push_back(std::move(row));
        }
        out.add(loft(box_), Slot::Plastic, 0.004f, 35.f);
    }

    void shell(Part& out) {

        const Round round;
        out.add(skin(round, kDeck + 0.006f, [](float) { return kSeam - 0.005f; }, 0.f, 0.f, 0.022f), skinned(Slot::Frame), 0.004f, 30.f);
        out.add(skin(round, kSeam + 0.005f, edgeAt, 0.020f, 0.026f, 0.030f), skinned(Slot::Paint), 0.003f, 30.f);
        out.add(skin(Round(0.016f), kSeam - 0.030f, [](float) { return kSeam + 0.030f; }, 0.f, 0.f, 0.010f), Slot::Grille, 0.f, 30.f);// behind the joint

        // --- the battery between the cab and the mast: its box, a door on both sides, and the cover the driver looks over
        const float z0 = kCabFront + 0.003f, z1 = kBodyFront, high = 0.905f;
        out.add(cuboid(-kHalf + 0.018f, kHalf - 0.018f, kDeck, high, z0, z1), Slot::Frame, 0.006f);
        for (const float side : {-1.f, 1.f}) {
            // the door: a panel with its corners rounded, and a hollow to take hold of
            Path a, b, c;
            const float cz = 0.5f * (z0 + z1), cy = 0.5f * (kDeck + high) + 0.002f;
            for (const auto& p : roundedRect(z1 - z0 - 0.014f, high - kDeck - 0.012f, 0.022f, 5)) {
                a.emplace_back(side * (kHalf - 0.022f), cy + p.y, cz + p.x);
                b.emplace_back(side * (kHalf - 0.006f), cy + p.y, cz + p.x);
                c.emplace_back(side * (kHalf - 0.001f), cy + 0.988f * p.y, cz + 0.965f * p.x);
            }
            out.add(loft({a, b, c}), Slot::Paint, 0.0025f, 24.f);
            out.add(pillow(0.150f, 0.016f, 0.036f, 0.016f, 0.005f).moved(placed({side * (kHalf - 0.0065f), high - 0.085f, cz}, {side, 0.f, 0.f}, {0.f, 1.f, 0.f})), Slot::Grille, 0.f, 60.f);
            for (int i = 0; i < 5; ++i) {// where its air goes in
                const float y = kDeck + 0.075f + 0.026f * static_cast<float>(i);
                out.add(pillow(0.170f, 0.010f, 0.011f, 0.005f, 0.003f).moved(placed({side * (kHalf - 0.0035f), y, cz}, {side, 0.f, 0.f}, {0.f, 1.f, 0.f})), Slot::Grille, 0.f, 60.f);
            }
        }
        std::vector<Path> cover;
        const Path over = eased({{0.f, high - 0.004f, z0 - 0.006f}, {0.f, 0.945f, z0 - 0.008f}, {0.f, 0.974f, z0 + 0.030f}, {0.f, 0.984f, z0 + 0.110f}, {0.f, 0.970f, z1 - 0.060f}, {0.f, 0.940f, z1 - 0.012f}, {0.f, high - 0.004f, z1 - 0.004f}}, 5);
        const float zc = 0.5f * (z0 + z1);
        for (int i = -5; i <= 5; ++i) {// its ends rounded over
            const float a = 0.5f * kPi * static_cast<float>(std::max(std::abs(i) - 1, 0)) / 4.f, in = 0.026f * (1.f - std::cos(a));
            const float x = i == 0 ? 0.f : (i < 0 ? -1.f : 1.f) * (0.588f + 0.026f * std::sin(a));
            Path row;
            for (const auto& p : over) row.emplace_back(x, p.y - in * (p.y - high + 0.004f) / (0.984f - high + 0.004f), p.z - in * (p.z - zc) / (0.5f * (z1 - z0)));
            cover.push_back(std::move(row));
        }
        out.add(loft(cover), Slot::Plastic, 0.f, 50.f);

        // --- the back: a panel for the motor's air, lamps in the corners
        const float zBack = -T::rear;
        for (int i = 0; i < 6; ++i) {
            const float y = 0.605f + 0.030f * static_cast<float>(i);
            out.add(pillow(0.44f, 0.012f, 0.014f, 0.007f, 0.004f).moved(placed({0.f, y, zBack + 0.003f}, {0.f, 0.f, -1.f}, {0.f, 1.f, 0.f})), Slot::Grille, 0.f, 60.f);
        }
        for (const float side : {-1.f, 1.f}) {
            const float a = 0.25f * kPi, x = side * (kHalf - kCorner + (kCorner - 0.010f) * std::cos(a)), z = -T::rear + kCorner - (kCorner - 0.010f) * std::sin(a);
            const Vector3 way(side * std::cos(a), 0.f, -std::sin(a));
            out.add(pillow(0.050f, 0.026f, 0.190f, 0.018f, 0.007f).moved(placed({x, 0.900f, z}, way, {0.f, 1.f, 0.f})), Slot::Grille, 0.f, 60.f);
            out.add(pillow(0.030f, 0.012f, 0.150f, 0.012f, 0.004f).moved(placed(Vector3(x, 0.900f, z) + way * 0.0135f, way, {0.f, 1.f, 0.f})), Slot::TailLed, 0.f, 60.f);
        }
        // the eye to tow it by
        out.add(torus(0.026f, 0.008f, 24, 8).moved(placed({0.f, 0.265f, zBack - 0.012f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f})), Slot::Steel, 0.f, 60.f);
    }

    // ---------------------------------------------------------------------- over the driver

    void roof(Part& out) {

        // On each side one bar from the battery's cover up, back over the driver and down behind them.
        const auto section = roundedRect(0.052f, 0.040f, 0.013f, 4);
        const float zf = kBodyFront - 0.045f, y = kRoof - 0.022f;
        const Path side = bent({{0.560f, 0.90f, zf - 0.004f}, {0.545f, 1.55f, zf - 0.010f}, {0.525f, y, zf - 0.050f}, {0.500f, y, -1.500f}, {0.470f, 0.86f, -1.612f}}, 0.13f, 8);
        out.both(swept(side, section, false, {0.f, 0.f, 1.f}), Slot::Frame, 0.f, 50.f);
        // across the front and the back
        out.add(swept({{0.528f, y, zf - 0.085f}, {-0.528f, y, zf - 0.085f}}, section, false, {0.f, 0.f, 1.f}), Slot::Frame, 0.f, 50.f);
        out.add(swept({{0.500f, y, -1.475f}, {-0.500f, y, -1.475f}}, section, false, {0.f, 0.f, 1.f}), Slot::Frame, 0.f, 50.f);
        // Slats, leaning so that the driver sees up between them to the forks.
        for (int i = 0; i < 5; ++i) {
            const float z = zf - 0.155f - 0.072f * static_cast<float>(i);
            out.add(box({}, {1.020f, 0.0065f, 0.052f}).moved(placed({0.f, y + 0.002f, z}, unit(Vector3(0.f, 0.42f, 0.90f)), {0.f, 1.f, 0.f})), Slot::Frame, 0.002f);
        }
        // to hold on to when climbing in
        out.add(tube(bent({{0.548f, 1.02f, zf - 0.030f}, {0.575f, 1.02f, zf - 0.080f}, {0.560f, 1.50f, zf - 0.082f}, {0.540f, 1.50f, zf - 0.034f}}, 0.028f), 0.0115f, 14), Slot::Signal, 0.f, 60.f);

        // the lamps, before and behind
        for (const float x : {-0.36f, 0.36f}) {
            for (const float way : {1.f, -1.f}) {
                const float z = way > 0.f ? zf - 0.052f : -1.502f;
                const Vector3 aim = unit(Vector3(0.f, -0.22f, way));
                const Vector3 at_(x, kRoof - 0.062f, z + way * 0.018f);
                out.add(pillow(0.120f, 0.040f, 0.052f, 0.012f, 0.005f).moved(placed(at_, aim, {0.f, 1.f, 0.f})), Slot::Plastic, 0.f, 60.f);
                for (const float dx : {-0.027f, 0.027f}) {
                    out.add(pillow(0.042f, 0.008f, 0.032f, 0.007f, 0.003f).moved(placed(at_ + Vector3(dx, 0.f, 0.f) + aim * 0.0185f, aim, {0.f, 1.f, 0.f})), Slot::Led, 0.f, 60.f);
                }
            }
        }
    }

    // ---------------------------------------------------------------------- the driver's place

    void seat(Part& out) {

        // Facing the way in, +x, with the forks on the driver's right.
        constexpr float z = -1.405f;
        const Vector3 up(0.f, 1.f, 0.f), ahead(1.f, 0.f, 0.f);
        out.add(pillow(0.40f, 0.040f, 0.42f, 0.05f, 0.012f).moved(placed({-0.300f, 0.868f, z}, up, ahead)), Slot::Plastic, 0.f, 60.f);
        // the cushion, a little up in front, and its bolsters
        const Vector3 lean = unit(Vector3(-0.09f, 1.f, 0.f));
        out.add(pillow(0.400f, 0.100f, 0.470f, 0.075f, 0.040f, 0.008f).moved(placed({-0.245f, 0.935f, z}, lean, ahead)), Slot::Seat, 0.f, 60.f);
        for (const float side : {-1.f, 1.f}) {
            out.add(pillow(0.085f, 0.075f, 0.400f, 0.036f, 0.030f).moved(placed({-0.235f, 0.976f, z + side * 0.182f}, unit(Vector3(-0.09f, 1.f, side * 0.30f)), ahead)), Slot::Seat, 0.f, 60.f);
        }
        out.add(pillow(0.250f, 0.030f, 0.360f, 0.045f, 0.012f).moved(placed({-0.235f, 0.978f, z}, lean, ahead)), Slot::Insert, 0.f, 60.f);
        // the back
        const Vector3 front = unit(Vector3(1.f, 0.17f, 0.f)), high(-0.17f, 1.f, 0.f);
        out.add(pillow(0.420f, 0.095f, 0.560f, 0.105f, 0.040f).moved(placed({-0.468f, 1.245f, z}, front, high)), Slot::Seat, 0.f, 60.f);
        for (const float side : {-1.f, 1.f}) {
            out.add(pillow(0.080f, 0.070f, 0.440f, 0.034f, 0.028f).moved(placed({-0.432f, 1.205f, z + side * 0.172f}, unit(Vector3(1.f, 0.17f, -side * 0.35f)), high)), Slot::Seat, 0.f, 60.f);
        }
        out.add(pillow(0.255f, 0.028f, 0.400f, 0.050f, 0.012f).moved(placed({-0.424f, 1.225f, z}, front, high)), Slot::Insert, 0.f, 60.f);
        out.add(pillow(0.36f, 0.045f, 0.46f, 0.08f, 0.018f).moved(placed({-0.512f, 1.235f, z}, front, high)), Slot::Plastic, 0.f, 60.f);
        // the belt's lock
        out.add(tube({-0.360f, 0.905f, z + 0.235f}, {-0.330f, 1.015f, z + 0.238f}, 0.008f, 12), Slot::Belt, 0.f, 60.f);
        out.add(pillow(0.030f, 0.055f, 0.022f, 0.008f, 0.004f).moved(at({-0.325f, 1.030f, z + 0.238f})), Slot::Hook, 0.f, 60.f);
    }

    void controls(Part& out) {

        // --- the wheel's stalk, out of the wall behind the driver's left shoulder
        const Vector3 hub = kSteeringHub, axle = unit(kSteeringAxle);
        out.add(swept(eased({{0.115f, 0.92f, -1.655f}, {0.110f, 1.045f, -1.610f}, hub - axle * 0.105f, hub - axle * 0.030f}, 5), roundedRect(0.082f, 0.060f, 0.022f, 5), false, {1.f, 0.f, 0.f}, std::vector<float>{1.35f, 1.32f, 1.28f, 1.22f, 1.18f, 1.14f, 1.1f, 1.05f, 1.f, 0.97f, 0.95f, 0.92f, 0.88f, 0.84f, 0.80f, 0.78f}), Slot::Plastic, 0.f, 60.f);
        out.add(cuboid(-0.42f, 0.42f, 0.76f, 0.94f, -1.678f, -1.632f), Slot::Plastic, 0.012f);

        // --- by the right hand: a rest for the arm, and the levers for the mast before it
        out.add(pillow(0.300f, 0.150f, 0.120f, 0.030f, 0.012f).moved(at({-0.080f, 1.010f, -1.125f})), Slot::Plastic, 0.f, 60.f);
        out.add(pillow(0.270f, 0.045f, 0.085f, 0.035f, 0.018f).moved(at({-0.120f, 1.110f, -1.125f})), Slot::Seat, 0.f, 60.f);
        const Vector3 lift = unit(Vector3(0.35f, 1.f, 0.f));
        out.add(pillow(0.150f, 0.040f, 0.135f, 0.022f, 0.010f).moved(placed({0.085f, 1.080f, -1.125f}, lift, {0.f, 0.f, 1.f})), Slot::Plastic, 0.f, 60.f);
        for (int i = 0; i < 4; ++i) {
            const Vector3 foot(0.085f, 1.096f, -1.173f + 0.032f * static_cast<float>(i));
            out.add(tube(foot, foot + lift * 0.048f, 0.004f, 10), Slot::Steel);
            out.add(pillow(0.024f, 0.030f, 0.021f, 0.007f, 0.006f).moved(placed(foot + lift * 0.056f, lift, {0.f, 0.f, 1.f})), i == 3 ? Slot::Hook : Slot::Rubber, 0.f, 60.f);
        }

        // --- the screen, on an arm from the battery's cover
        const Vector3 face = kScreenFace, middle = kScreen - face * 0.0175f;
        out.add(tube(bent({{0.350f, 0.965f, -1.020f}, {0.352f, 1.180f, -1.012f}, middle - face * 0.030f}, 0.05f), 0.013f, 14), Slot::Frame, 0.f, 60.f);
        out.add(pillow(0.235f, 0.034f, 0.160f, 0.016f, 0.007f).moved(placed(middle, face, {0.f, 1.f, 0.f})), Slot::Plastic, 0.f, 60.f);

        // --- the pedals: going, braking, and the one the left foot rests on
        for (const auto& [z, wide] : {std::pair(-1.285f, 0.070f), std::pair(-1.385f, 0.085f), std::pair(-1.490f, 0.080f)}) {
            const Vector3 up = unit(Vector3(-0.52f, 1.f, 0.f));
            out.add(pillow(wide, 0.018f, 0.125f, 0.014f, 0.005f).moved(placed({0.345f, kFloor + 0.055f, z}, up, {1.f, 0.f, 0.f})), Slot::Rubber, 0.f, 60.f);
            out.add(cuboid(0.345f, 0.385f, kFloor, kFloor + 0.055f, z - 0.018f, z + 0.018f), Slot::Frame, 0.004f);
        }
    }

    // ---------------------------------------------------------------------- what it needs to drive itself

    void driverless(Part& out) {

        // Scanners that stop it for whoever is in its way: at the back, and over both legs. Yellow, with a dark window.
        const auto scanner = [&](const Vector3& foot, float turn) {
            Matrix4 m;
            m.makeRotationY(turn);
            m.setPosition(foot);
            out.add(pillow(0.108f, 0.060f, 0.108f, 0.022f, 0.006f).moved(at({0.f, 0.030f, 0.f})).moved(m), Slot::Signal, 0.f, 60.f);
            out.add(revolved({{0.044f, 0.058f}, {0.047f, 0.062f}, {0.047f, 0.094f}, {0.044f, 0.098f}}, 36), Slot::Lens, m, 0.f, 60.f);
            out.add(revolved({{0.050f, 0.097f}, {0.053f, 0.101f}, {0.053f, 0.118f}, {0.044f, 0.126f}, {0.f, 0.127f}}, 36), Slot::Signal, m, 0.f, 40.f);
        };
        scanner({0.f, kDeck + 0.012f, -T::rear + 0.006f}, 0.f);
        for (const float side : {-1.f, 1.f}) scanner({side * (kHalf - 0.062f), T::legHeight, kBodyFront + 0.066f}, 0.f);

        // What tells it where it is: a scanner that turns over the roof and looks for the hall's reflectors.
        const Vector3 post(-0.33f, kRoof - 0.02f, -1.475f);
        out.add(cylinder(0.022f, 0.f, 0.245f, 20), Slot::Frame, at(post), 0.002f);
        out.add(revolved({{0.045f, 0.240f}, {0.058f, 0.246f}, {0.058f, 0.262f}, {0.052f, 0.266f}}, 40), Slot::Signal, at(post), 0.f, 40.f);
        out.add(revolved({{0.050f, 0.264f}, {0.050f, 0.318f}}, 40), Slot::Lens, at(post), 0.f, 60.f);
        out.add(revolved({{0.052f, 0.316f}, {0.058f, 0.320f}, {0.058f, 0.352f}, {0.050f, 0.362f}, {0.f, 0.364f}}, 40), Slot::Signal, at(post), 0.f, 40.f);

        // Blue lamps that say that it is on its way.
        for (const float side : {-1.f, 1.f}) {
            out.add(pillow(0.300f, 0.012f, 0.018f, 0.008f, 0.004f).moved(placed({side * 0.535f, kRoof - 0.022f, -1.225f}, {side, 0.f, 0.f}, {0.f, 1.f, 0.f})), Slot::Beacon, 0.f, 60.f);
        }
        // To stop it by hand, on both sides at the back.
        for (const float side : {-1.f, 1.f}) {
            const float a = 0.235f * kPi;
            const Vector3 way = unit(Vector3(side * std::cos(a), 0.f, -std::sin(a)));
            const Vector3 at_(side * (kHalf - kCorner + (kCorner - 0.004f) * std::cos(a)), 0.665f, -T::rear + kCorner - (kCorner - 0.004f) * std::sin(a));
            out.add(cylinder(0.034f, -0.010f, 0.007f, 30), Slot::Signal, placed(at_, way, {0.f, 1.f, 0.f}), 0.002f);
            out.add(revolved({{0.012f, 0.005f}, {0.012f, 0.014f}, {0.022f, 0.016f}, {0.024f, 0.021f}, {0.021f, 0.027f}, {0.f, 0.030f}}, 28), Slot::Hook, placed(at_, way, {0.f, 1.f, 0.f}), 0.f, 50.f);
        }
    }

}// namespace

namespace threepp::vehicle::truck {

    Part body(const Look& look) {

        Part out;
        legs(out);
        chassis(out);
        shell(out);
        roof(out);
        seat(out);
        controls(out);
        if (look.driverless) driverless(out);
        return out;
    }

    Part steeringWheel() {

        Part out;
        out.add(torus(0.095f, 0.0125f, 44, 12), Slot::Rubber, 0.f, 60.f);
        out.add(revolved({{0.f, -0.030f}, {0.026f, -0.030f}, {0.030f, -0.022f}, {0.030f, 0.002f}, {0.024f, 0.008f}, {0.f, 0.010f}}, 28), Slot::Plastic, 0.f, 40.f);
        for (int i = 0; i < 3; ++i) {
            const float a = math::TWO_PI * (static_cast<float>(i) + 0.25f) / 3.f;
            const Vector3 way(std::cos(a), 0.f, std::sin(a));
            out.add(swept({way * 0.020f + Vector3(0.f, -0.012f, 0.f), way * 0.060f + Vector3(0.f, -0.006f, 0.f), way * 0.092f}, roundedRect(0.008f, 0.024f, 0.0035f, 3)), Slot::Plastic, 0.f, 60.f);
        }
        // the knob to turn it by with one hand
        const Vector3 knob(0.f, 0.f, 0.095f);
        out.add(cylinder(0.006f, 0.008f, 0.026f, 12), Slot::Steel, at(knob));
        out.add(revolved({{0.010f, 0.022f}, {0.018f, 0.028f}, {0.020f, 0.040f}, {0.016f, 0.050f}, {0.f, 0.054f}}, 24), Slot::Plastic, at(knob), 0.f, 60.f);
        return out;
    }

    std::vector<Sign> numberSigns() {

        std::vector<Sign> out;
        // on the back, and on the wall behind the seat
        out.push_back({{0.f, 0.905f, -T::rear + 0.0062f}, {-1.f, 0.f, 0.f}, unit(Vector3(0.f, 1.f, 0.048f)), 0.150f});
        out.push_back({{-kHalf + 0.0054f, 0.880f, -1.345f}, {0.f, 0.f, 1.f}, unit(Vector3(0.045f, 1.f, 0.f)), 0.150f});
        return out;
    }

    std::vector<Sign> capacitySigns() {

        return {{{kHalf - 0.0022f, 0.242f, -0.520f}, {0.f, 0.f, -1.f}, {0.f, 1.f, 0.f}, 0.034f},
                {{-kHalf + 0.0022f, 0.242f, -0.520f}, {0.f, 0.f, 1.f}, {0.f, 1.f, 0.f}, 0.034f}};
    }

}// namespace threepp::vehicle::truck
