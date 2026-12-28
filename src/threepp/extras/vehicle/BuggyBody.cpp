// The buggy's cage, cabin and engine. With the shell they are everything that is fixed to the frame.

#include "BuggyLayout.hpp"
#include "BuggyParts.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::vehicle;
using namespace threepp::vehicle::build;

namespace {

    constexpr float kTube = 0.022f, kThin = 0.0165f;
    const Vector3 kX{1.f, 0.f, 0.f}, kY{0.f, 1.f, 0.f}, kZ{0.f, 0.f, 1.f};

    const auto kSide = [](const Vector3&) { return Vector3(1.f, 0.f, 0.f); };

    // ------------------------------------------------------------------ the frame

    // The tubes that slope down behind the seats, on the left.
    const Vector3 slopeTop{0.585f, 1.765f, -0.600f}, slopeFoot{0.478f, 1.170f, -1.420f};

    void frame(Part& out) {

        const auto pair = [&](const Path& p, float r = kTube, float bend = 0.09f) { out.both(tube(bent(p, bend), r), Slot::Frame); };
        const auto beam = [&](const Vector3& left, float r = kThin) { out.add(tube(other(left), left, r), Slot::Frame); };

        // --- the floor's rails and their ties
        pair({{0.200f, 0.415f, 1.56f}, {0.200f, 0.405f, 0.98f}, {0.615f, 0.420f, 0.72f}, {0.660f, 0.420f, 0.58f}, {0.660f, 0.420f, -0.58f}, {0.420f, 0.440f, -0.86f}, {0.220f, 0.460f, -1.46f}});
        for (const auto& p : {Vector3(0.200f, 0.415f, 1.54f), Vector3(0.200f, 0.405f, 1.00f), Vector3(0.660f, 0.390f, 0.52f), Vector3(0.660f, 0.390f, 0.05f), Vector3(0.660f, 0.420f, -0.50f),
                              Vector3(0.420f, 0.440f, -0.86f), Vector3(0.220f, 0.460f, -1.44f)}) beam(p, 0.019f);

        // --- the cage
        const auto c = Buggy::cockpit();
        out.add(tube(bent(across({{0.660f, 0.420f, -0.500f}, {0.680f, 1.100f, -0.540f}, {0.600f, 1.780f, -0.600f}}), 0.12f, 7), kTube), Slot::Frame);
        const Vector3 foot = c.post - c.postAxis * ((c.post.y - 1.02f) / c.postAxis.y), brow = c.post + c.postAxis * ((1.742f - c.post.y) / c.postAxis.y);
        pair({{0.660f, 0.430f, 0.700f}, foot, brow, {0.600f, 1.785f, -0.590f}}, kTube, 0.10f);
        beam(brow - c.postAxis * 0.03f, kTube);
        beam({0.655f, 1.035f, 0.725f}, kTube);// before the dash
        beam({0.655f, 1.225f, -0.550f}, kThin);// for the harness
        pair({{0.590f, 1.755f, 0.060f}, {0.f, 1.775f, -0.240f}}, kThin);
        pair({{0.600f, 1.780f, -0.540f}, {0.f, 1.775f, -0.240f}}, kThin);
        out.add(tube({0.590f, 1.700f, -0.595f}, {-0.655f, 0.980f, -0.535f}, kThin), Slot::Frame);
        // to the rear, between the wings
        pair({slopeTop, slopeFoot, {0.385f, 0.730f, -1.620f}}, kTube, 0.12f);
        pair({{0.668f, 1.080f, -0.540f}, {0.460f, 1.100f, -0.780f}, {0.452f, 1.108f, -1.330f}, {0.474f, 1.150f, -1.430f}}, kThin, 0.08f);
        pair({{0.457f, 1.102f, -0.925f}, {0.407f, 0.441f, -0.900f}}, kThin);
        pair({{0.452f, 1.108f, -1.220f}, {0.200f, 0.460f, -1.420f}}, kThin);
        pair({{0.220f, 0.460f, -1.440f}, {0.300f, 0.520f, -1.600f}, {0.385f, 0.740f, -1.625f}}, kThin, 0.05f);
        beam({0.385f, 0.735f, -1.622f}, kThin);
        beam({0.478f, 1.168f, -1.418f}, kThin);
        beam({0.455f, 1.100f, -0.830f}, kThin);
        // gussets where tubes meet
        const auto gusset = [&](const Vector3& at_, const Vector3& a, const Vector3& b) { out.both(plate({at_, at_ + a, at_ + b}, 0.004f), Slot::Frame, 0.0008f); };
        gusset({0.602f, 1.765f, -0.590f}, {0.f, -0.10f, 0.004f}, {-0.004f, -0.006f, 0.11f});
        gusset({0.578f, 1.735f, 0.215f}, {0.030f, -0.075f, 0.055f}, {0.004f, 0.006f, -0.11f});

        // --- in front, round the suspension
        pair({{0.655f, 1.020f, 0.725f}, {0.345f, 1.020f, 1.000f}, {0.335f, 1.012f, 1.120f}, {0.300f, 0.870f, 1.520f}, {0.250f, 0.620f, 1.640f}, {0.200f, 0.420f, 1.560f}}, kThin, 0.07f);
        pair({{0.420f, 0.640f, 0.772f}, {0.255f, 0.640f, 0.930f}, {0.255f, 0.640f, 1.630f}}, kThin, 0.06f);
        pair({{0.345f, 1.018f, 0.990f}, {0.200f, 0.408f, 0.985f}}, kThin);
        beam({0.337f, 1.012f, 1.075f}, kThin);
        beam({0.300f, 0.872f, 1.515f}, kThin);
        beam({0.255f, 0.640f, 1.600f}, kThin);
        beam({0.200f, 0.4135f, 1.425f}, kThin);// under the rack
        for (const float x : {-0.075f, 0.075f}) out.add(box({x, 0.450f, 1.425f}, {0.034f, 0.060f, 0.022f}), Slot::Frame, 0.002f);
        // ears for the arms' bushings
        using layout::front;
        using layout::rear;
        const auto ears = [&](const Vector3& hinge, const Vector3& axis, float half, float deep, const Vector3& way) {
            for (const float side : {-1.f, 1.f}) {
                const Vector3 a = unit(axis), s = unit(crossed(a, way)), p = hinge + a * (side * half);
                out.both(plate({p - way * 0.030f + s * 0.018f, p - way * 0.030f - s * 0.018f, p + way * deep - s * 0.034f, p + way * deep + s * 0.034f}, 0.005f), Slot::Frame, 0.001f);
            }
        };
        for (const auto& h : front.lowerHinge) ears(h, kZ, 0.040f, 0.050f, unit(Vector3(-0.040f, 0.034f, 0.f)));
        for (const auto& h : front.upperHinge) ears(h, kZ, 0.036f, 0.045f, {-1.f, 0.f, 0.f});
        ears(front.shockTop, kZ, 0.020f, 0.040f, {0.f, 1.f, 0.f});
        ears(rear.shockTop, kZ, 0.020f, 0.045f, {0.f, 1.f, 0.f});
        out.add(box({0.f, 0.366f, rear.lowerRod[0].z}, {0.244f, 0.050f, 0.074f}), Slot::Frame, 0.004f);
        out.add(box({0.f, rear.upperRod[0].y, rear.upperRod[0].z}, {0.274f, 0.046f, 0.050f}), Slot::Frame, 0.004f);
        out.both(tube({0.080f, 0.378f, rear.lowerRod[0].z}, {0.262f, 0.456f, -1.330f}, 0.0135f), Slot::Frame);
        out.both(tube({0.125f, 0.660f, -1.225f}, {0.278f, 0.660f, -1.358f}, 0.0135f), Slot::Frame);
        ears(rear.pivot, kX, 0.046f, 0.075f, unit(Vector3(0.f, -0.35f, 0.94f)));
        for (const auto* rod : {&rear.upperRod, &rear.lowerRod}) ears((*rod)[0], kZ, 0.0185f, 0.055f, {-1.f, 0.f, 0.f});

        // --- a step to get in by
        pair({{0.665f, 0.420f, 0.520f}, {0.755f, 0.385f, 0.420f}, {0.755f, 0.385f, -0.330f}, {0.665f, 0.420f, -0.430f}}, 0.019f, 0.07f);
        out.both(tube({0.665f, 0.420f, 0.05f}, {0.755f, 0.385f, 0.05f}, 0.015f), Slot::Frame);

        // --- bars in front and behind
        out.add(tube(bent(across({{0.212f, 0.480f, 1.600f}, {0.245f, 0.520f, 1.795f}, {0.215f, 0.860f, 1.890f}}), 0.075f, 6), kTube), Slot::Frame);
        out.add(tube(bent(across({{0.208f, 0.455f, 1.575f}, {0.440f, 0.468f, 1.630f}, {0.400f, 0.480f, 1.805f}}), 0.07f, 6), 0.019f), Slot::Frame);
        pair({{0.232f, 0.665f, 1.832f}, {0.200f, 0.642f, 1.600f}}, 0.013f);
        // rings where they go through the chin and the grille
        const auto grommet = [&](const Vector3& at_, const Vector3& way, float r) {
            out.both(revolved({{r - 0.001f, -0.007f}, {r + 0.009f, -0.006f}, {r + 0.010f, 0.f}, {r + 0.009f, 0.006f}, {r - 0.001f, 0.007f}}, 24, true).moved(along(at_, way)), Slot::Rubber, 0.f, 60.f);
        };
        grommet({0.2395f, 0.5130f, 1.757f}, {0.033f, 0.040f, 0.195f}, kTube);
        grommet({0.2200f, 0.6555f, 1.739f}, {0.032f, 0.023f, 0.232f}, 0.013f);
        out.add(tube(bent(across({{0.335f, 0.600f, -1.608f}, {0.360f, 0.560f, -1.790f}}), 0.08f, 6), kTube), Slot::Frame);
        out.add(tube(bent(across({{0.385f, 0.740f, -1.625f}, {0.350f, 0.700f, -1.800f}}), 0.08f, 6), 0.019f), Slot::Frame);
        pair({{0.180f, 0.560f, -1.790f}, {0.180f, 0.700f, -1.800f}}, 0.015f);

        // --- hooks
        for (const float z : {1.f, -1.f}) {
            const Vector3 p(0.150f, z > 0.f ? 0.455f : 0.520f, z > 0.f ? 1.800f : -1.800f);
            Path hook{p + Vector3(0.f, 0.030f, -0.03f * z), p + Vector3(0.f, 0.030f, 0.012f * z)};
            for (int i = 0; i <= 9; ++i) {
                const float a = math::PI * (0.5f - 1.30f * static_cast<float>(i) / 9.f);
                hook.push_back(p + Vector3(0.f, 0.030f * std::sin(a), z * (0.018f + 0.030f * std::cos(a))));
            }
            out.both(tube(hook, 0.0088f, 10), Slot::Hook);
        }
    }

    // ------------------------------------------------------------------ the cabin

    void seat(Part& out, float x) {

        const auto c = Buggy::cockpit();
        const float lean = c.recline;
        const Vector3 up(0.f, std::cos(lean), -std::sin(lean)), fore(0.f, std::sin(lean), std::cos(lean));
        const Vector3 foot(x, 0.600f, -0.262f);// where the back's middle begins

        // --- the back: a shell with bolsters, wide at the shoulders
        struct Cut {
            float along, half, deep, bolster;
        };
        const Cut cuts[] = {{0.f, 0.200f, 0.075f, 0.080f}, {0.14f, 0.222f, 0.080f, 0.095f}, {0.30f, 0.242f, 0.082f, 0.080f}, {0.46f, 0.262f, 0.078f, 0.062f},
                            {0.57f, 0.246f, 0.072f, 0.036f}, {0.625f, 0.170f, 0.066f, 0.018f}, {0.68f, 0.142f, 0.064f, 0.022f}, {0.80f, 0.138f, 0.062f, 0.026f}, {0.835f, 0.112f, 0.050f, 0.012f}, {0.846f, 0.070f, 0.030f, 0.f}};
        std::vector<Path> back;
        for (const auto& s : cuts) {
            const Vector3 m = foot + up * s.along;
            const auto p = [&](float u, float d) { return m + kX * (u * s.half) + fore * d; };
            back.push_back({p(-0.86f, -s.deep), p(0.86f, -s.deep), p(1.f, -0.6f * s.deep), p(1.f, 0.55f * s.bolster), p(0.94f, s.bolster), p(0.86f, 0.90f * s.bolster), p(0.70f, 0.006f), p(0.30f, 0.f),
                            p(-0.30f, 0.f), p(-0.70f, 0.006f), p(-0.86f, 0.90f * s.bolster), p(-0.94f, s.bolster), p(-1.f, 0.55f * s.bolster), p(-1.f, -0.6f * s.deep)});
        }
        out.add(loft(eased(back, 3, 2)), Slot::Seat, 0.f, 60.f);
        // its padding, in ribs
        for (int i = 0; i < 9; ++i) {
            const float s = 0.085f + 0.054f * static_cast<float>(i);
            const Matrix4 m = along(foot + up * s + fore * 0.002f, up, fore);
            out.add(box({0.f, 0.f, 0.f}, {0.236f, 0.0505f, 0.022f}), Slot::Insert, m, 0.0085f, 25.f);
        }
        out.add(box({0.f, 0.f, 0.f}, {0.180f, 0.110f, 0.026f}), Slot::Insert, along(foot + up * 0.735f + fore * 0.004f, up, fore), 0.010f, 25.f);
        // slots for the harness
        for (const float side : {-1.f, 1.f}) out.add(box({side * 0.066f, 0.f, 0.f}, {0.066f, 0.026f, 0.010f}), Slot::Plastic, along(foot + up * 0.598f + fore * 0.004f, up, fore), 0.003f);

        // --- the cushion, up at the knees
        std::vector<Path> base;
        const float zs[] = {-0.300f, -0.180f, -0.020f, 0.110f, 0.185f, 0.214f, 0.222f};
        const float top[] = {0.640f, 0.646f, 0.668f, 0.722f, 0.738f, 0.714f, 0.690f}, low[] = {0.500f, 0.495f, 0.495f, 0.505f, 0.530f, 0.580f, 0.606f}, half[] = {0.196f, 0.216f, 0.226f, 0.222f, 0.212f, 0.196f, 0.176f};
        const float side_[] = {0.070f, 0.066f, 0.056f, 0.036f, 0.018f, 0.004f, 0.f};
        for (int i = 0; i < 7; ++i) {
            const auto p = [&](float u, float y) { return Vector3(x + u * half[i], y, zs[i]); };
            base.push_back({p(-0.9f, low[i]), p(0.9f, low[i]), p(1.f, low[i] + 0.02f), p(1.f, top[i] + 0.6f * side_[i]), p(0.93f, top[i] + side_[i]), p(0.78f, top[i] + 0.9f * side_[i]), p(0.62f, top[i] + 0.004f), p(-0.62f, top[i] + 0.004f),
                            p(-0.78f, top[i] + 0.9f * side_[i]), p(-0.93f, top[i] + side_[i]), p(-1.f, top[i] + 0.6f * side_[i]), p(-1.f, low[i] + 0.02f)});
        }
        out.add(loft(eased(base, 3, 2)), Slot::Seat, 0.f, 60.f);
        for (int i = 0; i < 6; ++i) {
            const float z = -0.155f + 0.057f * static_cast<float>(i);
            int k = 1;
            while (k < 4 && z > zs[k + 1]) ++k;
            const float slope = (top[k + 1] - top[k]) / (zs[k + 1] - zs[k]);
            out.add(box({0.f, 0.f, 0.f}, {0.246f, 0.020f, 0.0535f}), Slot::Insert, along({x, top[k] + slope * (z - zs[k]) + 0.002f, z}, unit(Vector3(0.f, 1.f, -slope))), 0.008f, 25.f);
        }
        // rails
        for (const float s : {-1.f, 1.f}) {
            out.add(box({x + s * 0.150f, 0.432f, -0.050f}, {0.030f, 0.022f, 0.400f}), Slot::Steel, 0.002f);
            out.add(box({x + s * 0.150f, 0.468f, -0.050f}, {0.022f, 0.060f, 0.300f}), Slot::Frame, 0.002f);
        }

        // --- the harness, laid over the back
        for (const float s : {-1.f, 1.f}) {
            const float bx = x + s * 0.066f;
            const auto on = [&](float along_, float d) { return Vector3(bx, 0.f, 0.f) + Vector3(0.f, foot.y, foot.z) + up * along_ + fore * d; };
            Path belt{{bx, 1.205f, -0.528f}, {bx, 1.242f, -0.548f}, {bx, 1.246f, -0.500f}, on(0.602f, -0.075f), on(0.600f, 0.010f), on(0.560f, 0.0185f)};
            for (int i = 0; i <= 8; ++i) belt.push_back(on(0.520f - 0.052f * static_cast<float>(i), 0.0175f));
            out.add(swept(bent(belt, 0.012f, 3), roundedRect(0.050f, 0.0028f, 0.0012f, 1), false, kX), Slot::Belt, 0.f, 30.f);
            out.add(box({0.f, 0.f, 0.f}, {0.060f, 0.034f, 0.009f}), Slot::Steel, along(on(0.330f, 0.020f), up, fore), 0.003f);
            out.add(box({0.f, 0.f, 0.f}, {0.058f, 0.100f, 0.010f}), Slot::Insert, along(on(0.500f, 0.0205f), up, fore), 0.004f);
            const Path lap = eased({{x + s * 0.216f, 0.500f, -0.190f}, {x + s * 0.226f, 0.640f, -0.184f}, {x + s * 0.2215f, 0.703f, -0.178f}, {x + s * 0.198f, 0.7195f, -0.172f}, {x + s * 0.172f, 0.708f, -0.162f},
                                    {x + s * 0.138f, 0.669f, -0.145f}, {x + s * 0.090f, 0.6690f, -0.120f}, {x + s * 0.022f, 0.674f, -0.095f}},
                                   3);
            out.add(swept(lap, roundedRect(0.0028f, 0.046f, 0.0012f, 1), false, {s, 0.f, 0.f}), Slot::Belt, 0.f, 30.f);
        }
        out.add(cylinder(0.030f, 0.f, 0.016f, 24), Slot::Steel, along({x, 0.671f, -0.090f}, unit(Vector3(0.f, 1.f, -0.05f))), 0.003f);
        out.add(cylinder(0.017f, 0.014f, 0.020f, 20), Slot::Hook, along({x, 0.671f, -0.090f}, unit(Vector3(0.f, 1.f, -0.05f))), 0.002f);
    }

    // The dash with the scuttle before it, which goes on under the bonnet: sections across the car, each from
    // under the bonnet's edge back over the pad and round its edge to a groove, down the face, round its foot and
    // forwards to the bulkhead.
    constexpr int kFace = 16;// the point of a section where the face begins

    const std::vector<Path>& dash() {

        static const std::vector<Path> sections = [] {
            struct Cut {
                float x, top, back, lip;
            };
            // a deep one, higher before the driver, and drawn back round the screen
            const Cut cuts[] = {{0.672f, 1.0765f, 0.560f, 0.900f}, {0.575f, 1.080f, 0.520f, 0.888f}, {0.500f, 1.087f, 0.500f, 0.884f}, {0.360f, 1.092f, 0.485f, 0.884f}, {0.220f, 1.084f, 0.507f, 0.884f}, {0.150f, 1.068f, 0.520f, 0.840f},
                                {0.f, 1.062f, 0.530f, 0.800f}, {-0.150f, 1.066f, 0.532f, 0.840f}, {-0.220f, 1.062f, 0.535f, 0.884f}, {-0.420f, 1.062f, 0.545f, 0.888f}, {-0.575f, 1.066f, 0.555f, 0.895f}, {-0.672f, 1.0765f, 0.575f, 0.905f}};
            const auto section = [](float x, float top, float back, float lip) {
                const Vector3 lid = parts::bonnetEdge(x);
                const float edge = lid.y - 0.008f, outside = std::clamp((std::abs(x) - 0.54f) / 0.10f, 0.f, 1.f);
                const auto down = [&](float share, float drop) { return (edge + (top - edge) * share) * (1.f - outside) + (edge - drop) * outside; };
                Path s{{x, edge - 0.012f, lid.z + 0.065f}, {x, edge, lid.z + 0.006f}, {x, down(0.30f, 0.017f), 0.745f}, {x, down(0.65f, 0.031f), 0.690f}, {x, top, back + 0.10f}};
                const auto round = [&](float y, float z, float r, float from, int steps) {
                    for (int i = 0; i <= steps; ++i) {
                        const float a = math::PI * (from + (1.5f - from) * static_cast<float>(i) / static_cast<float>(steps));
                        s.emplace_back(x, y + r * std::sin(a), z + r * std::cos(a));
                    }
                };
                round(top - 0.0185f, back + 0.008f, 0.0175f, 0.5f, 8);
                s.insert(s.end(), {{x, top - 0.036f, back + 0.016f}, {x, top - 0.040f, back + 0.016f}, {x, top - 0.040f, back + 0.005f}});
                round(lip + 0.012f, back + 0.040f, 0.012f, 1.04f, 3);
                s.emplace_back(x, lip - 0.020f, 0.750f);
                return s;
            };
            // rounded off at the ends, and forwards to where the car's side comes in to the post
            const auto end = [&](const Cut& c, float share) {
                const float a = 0.41f * math::PI * share, in = 1.f - std::cos(a);
                const Vector3 middle(0.f, 0.5f * (c.top + c.lip), 0.660f);
                Path out = section(c.x, c.top, c.back, c.lip);
                for (auto& p : out) {
                    p = middle + Vector3(c.x + std::copysign(0.050f * std::sin(a), c.x), (p.y - middle.y) * (1.f - 0.57f * in), (p.z - middle.z) * (1.f - in));
                }
                return out;
            };
            std::vector<Path> lines, out;
            for (const auto& c : cuts) lines.push_back({{c.x, c.top, c.back}, {c.x, c.lip, 0.f}});
            for (int i = 5; i > 0; --i) out.push_back(end(cuts[0], static_cast<float>(i) / 5.f));
            for (const auto& l : eased(lines, 4)) out.push_back(section(l[0].x, l[0].y, l[0].z, l[1].y));
            for (int i = 1; i <= 5; ++i) out.push_back(end(cuts[11], static_cast<float>(i) / 5.f));
            return out;
        }();
        return sections;
    }

    // On its face to the seats, at a height: y away from it, z up along it.
    Matrix4 onDash(float x, float y) {

        const auto line = [&](float x_) {
            const auto& s = dash();
            std::size_t i = 1;
            while (i + 1 < s.size() && s[i][0].x > x_) ++i;
            const float t = (x_ - s[i - 1][0].x) / (s[i][0].x - s[i - 1][0].x);
            return std::pair{between(s[i - 1][kFace], s[i][kFace], t), between(s[i - 1][kFace + 1], s[i][kFace + 1], t)};
        };
        const auto on = [&](float x_) {
            const auto [a, b] = line(x_);
            return between(a, b, (y - a.y) / (b.y - a.y));
        };
        const auto [a, b] = line(x);
        return along(on(x), crossed(on(x + 0.03f) - on(x - 0.03f), b - a), kY);
    }

    void cabin(Part& out) {

        const auto c = Buggy::cockpit();

        // --- floor, bulkheads
        out.add(box({0.f, c.floor - 0.004f, 0.110f}, {1.300f, 0.008f, 1.230f}), Slot::Plastic, 0.001f);
        for (int i = 0; i < 7; ++i) {// ribs where the feet are
            for (const float x : {-0.36f, 0.36f}) out.add(box({x, c.floor + 0.002f, 0.280f + 0.045f * static_cast<float>(i)}, {0.380f, 0.006f, 0.014f}), Slot::Rubber, 0.002f);
        }
        out.add(plate({{-0.650f, 0.415f, 0.755f}, {0.650f, 0.415f, 0.755f}, {0.650f, 1.060f, 0.750f}, {-0.650f, 1.060f, 0.750f}}, 0.008f), Slot::Plastic);
        // the toe board, sloped behind the pedals
        out.add(sheet({{{-0.648f, 0.418f, 0.640f}, {0.648f, 0.418f, 0.640f}}, {{-0.660f, 0.630f, 0.7505f}, {0.660f, 0.630f, 0.7505f}}}, 0.006f, [](const Vector3&) { return Vector3(0.f, 1.f, -1.f); }), Slot::Plastic);
        // the wall behind the seats
        out.add(plate({{-0.640f, 0.415f, -0.512f}, {0.640f, 0.415f, -0.512f}, {0.650f, 1.040f, -0.548f}, {-0.650f, 1.040f, -0.548f}}, 0.008f), Slot::Plastic);
        for (int i = 0; i < 5; ++i) out.add(tube({-0.560f, 0.560f + 0.09f * static_cast<float>(i), -0.5125f - 0.0052f * static_cast<float>(i)}, {0.560f, 0.560f + 0.09f * static_cast<float>(i), -0.5125f - 0.0052f * static_cast<float>(i)}, 0.007f, 8), Slot::Plastic);
        out.both(plate({{0.648f, 0.420f, 0.750f}, {0.648f, 0.420f, 0.520f}, {0.664f, 0.700f, 0.545f}, {0.690f, 1.030f, 0.640f}, {0.690f, 1.030f, 0.750f}}, 0.006f), Slot::Plastic);
        out.both(plate({{0.648f, 0.420f, -0.300f}, {0.648f, 0.420f, -0.510f}, {0.676f, 1.050f, -0.545f}, {0.676f, 0.920f, -0.440f}, {0.662f, 0.700f, -0.340f}}, 0.006f), Slot::Plastic);

        out.add(loft(dash()), Slot::Plastic, 0.0012f, 30.f);
        // a flat outline, `deep` before the plane that m stands in and drawn in by `less`
        const auto loop = [](const Outline& shape, const std::function<float(float)>& deep, float less) {
            float w = 0.f, h = 0.f;
            for (const auto& p : shape) {
                w = std::max(w, p.x);
                h = std::max(h, p.y);
            }
            Path out;
            for (const auto& p : shape) out.emplace_back(p.x * (1.f - less / w), deep(p.y), p.y * (1.f - less / h));
            return out;
        };
        // two dials before the driver, in a housing that comes out over them as a hood
        const Matrix4 dials = layout::instruments(), map = layout::mapScreen();
        {
            Outline shape = roundedRect(0.236f, 0.130f, 0.024f, 6);
            for (auto& p : shape) p.y += p.y > 0.f ? 0.006f * (1.f - p.x * p.x / (0.118f * 0.118f)) : 0.f;
            const auto front = [](float in) { return [in](float z) { const float t = std::clamp(0.5f + z / 0.130f, 0.f, 1.f); return 0.009f + 0.037f * t * t - in; }; };
            const auto flat = [](float y) { return [y](float) { return y; }; };
            out.add(loft({loop(shape, flat(-0.100f), 0.012f), loop(shape, front(0.004f), 0.f), loop(shape, front(0.001f), 0.0012f), loop(shape, front(0.f), 0.0040f), loop(shape, front(0.001f), 0.0068f), loop(shape, front(0.004f), 0.0080f), loop(shape, flat(0.0005f), 0.0088f)})
                            .moved(Vector3(0.f, 0.f, 0.002f)),
                    Slot::Plastic, dials, 0.f, 40.f);
        }
        for (const float x : {-layout::dialApart, layout::dialApart}) {
            const Vector3 c0(x, 0.f, 0.f);
            const float r = layout::dialRadius;
            out.add(revolved({{r, 0.f}, {r + 0.005f, 0.f}, {r + 0.0055f, 0.006f}, {r + 0.001f, 0.0065f}}, 44, true).moved(c0), Slot::Ring, dials, 0.0008f, 25.f);
            out.add(cylinder(r + 0.001f, 0.f, 0.0025f, 40).moved(c0), Slot::Grille, dials);
            for (int i = 0; i <= 20; ++i) {
                const float a = layout::dialFrom + layout::dialSweep * static_cast<float>(i) / 20.f, l = i % 2 ? 0.0045f : 0.0085f;
                const Vector3 d(std::sin(a), 0.f, std::cos(a)), t(d.z, 0.f, -d.x);
                const Vector3 q = c0 + d * (r - 0.004f - 0.5f * l) + Vector3(0.f, 0.0030f, 0.f);
                const float w = i % 2 ? 0.0005f : 0.0009f;
                const auto k = [&](float u, float v) { return q + d * (u * 0.5f * l) + t * (v * w); };
                out.add(plate({k(-1.f, -1.f), k(1.f, -1.f), k(1.f, 1.f), k(-1.f, 1.f)}, 0.0006f), i > 16 && x > 0.f ? Slot::Hook : Slot::Screen, dials);
            }
            out.add(cylinder(0.0055f, 0.002f, 0.0085f, 18).moved(c0), Slot::Plastic, dials, 0.001f);
        }
        // a screen in the middle, behind a frame
        {
            const Outline shape = roundedRect(0.210f, 0.140f, 0.013f, 4);
            const auto at_ = [&](float y, float less) { return loop(shape, [y](float) { return y; }, less); };
            out.add(loft({at_(-0.100f, 0.006f), at_(0.0065f, 0.f), at_(0.0095f, 0.0014f), at_(0.0105f, 0.0040f), at_(0.0100f, 0.0068f), at_(0.0012f, 0.0100f)}), Slot::Plastic, map, 0.f, 40.f);
            out.add(box({0.f, 0.0012f, 0.f}, {0.188f, 0.0012f, 0.118f}), Slot::Grille, map);
        }
        // switches under covers, and knobs
        for (int i = 0; i < 6; ++i) {
            const Matrix4 m = onDash(-0.075f + 0.030f * static_cast<float>(i), 0.894f);
            out.add(box({0.f, 0.f, 0.f}, {0.022f, 0.008f, 0.034f}), Slot::Rubber, m, 0.002f);
            out.add(box({0.f, 0.005f, 0.004f}, {0.013f, 0.008f, 0.017f}).moved(turned(kX, -0.35f)), i == 0 ? Slot::Hook : Slot::Steel, m, 0.002f);
        }
        for (const float x : {0.592f, 0.170f, -0.205f, -0.592f}) {// round vents
            const Matrix4 m = onDash(x, 0.978f);
            out.add(revolved({{0.026f, -0.008f}, {0.037f, -0.008f}, {0.037f, 0.006f}, {0.034f, 0.0105f}, {0.030f, 0.0115f}, {0.027f, 0.0095f}, {0.026f, 0.006f}}, 32, true), Slot::Ring, m, 0.f, 40.f);
            out.add(cylinder(0.0268f, -0.008f, 0.0025f, 24), Slot::Grille, m);
            for (const float y : {-0.012f, 0.f, 0.012f}) out.add(box({0.f, 0.f, 0.f}, {0.052f - 0.4f * std::abs(y), 0.0075f, 0.0018f}).moved(turned(kX, 0.45f)).moved(Vector3(0.f, 0.0055f, y)), Slot::Plastic, m);
        }
        // a bar to hold on to, for the other seat
        out.add(tube(bent({{-0.285f, 0.972f, 0.600f}, {-0.285f, 0.985f, 0.465f}, {-0.505f, 0.985f, 0.465f}, {-0.505f, 0.972f, 0.600f}}, 0.035f, 5), 0.0125f, 14), Slot::Frame);
        for (const float x : {-0.285f, -0.505f}) out.add(revolved({{0.0115f, -0.006f}, {0.0240f, -0.006f}, {0.0240f, 0.004f}, {0.0215f, 0.0065f}, {0.0115f, 0.0065f}}, 24, true), Slot::Frame, onDash(x, 0.9775f), 0.001f, 25.f);
        out.add(tube({-0.325f, 0.985f, 0.465f}, {-0.465f, 0.985f, 0.465f}, 0.0165f, 16), Slot::Rubber, 0.003f);

        // --- the column, from the wheel's boss into the dash
        const Vector3 boss = c.steeringWheel - c.column * 0.070f;
        out.add(tube(boss, c.steeringWheel - c.column * 0.352f, 0.019f, 18), Slot::Steel);
        out.add(revolved({{0.030f, 0.f}, {0.040f, 0.012f}, {0.044f, 0.120f}, {0.050f, 0.202f}}, 24), Slot::Plastic, along(c.steeringWheel - c.column * 0.110f, c.column * -1.f), 0.003f, 25.f);
        for (const float side : {-1.f, 1.f}) {// stalks
            const Vector3 p = c.steeringWheel - c.column * 0.130f;
            out.add(tube(p + kX * (side * 0.030f), p + Vector3(side * 0.125f, 0.018f, -0.018f), 0.0055f, 10), Slot::Plastic, 0.001f);
        }

        // --- the tunnel between the seats, with the shifter
        std::vector<Path> tunnel;
        const std::array<std::array<float, 3>, 6> tops{{{0.740f, 0.560f, 0.080f}, {0.560f, 0.590f, 0.085f}, {0.330f, 0.640f, 0.090f}, {0.100f, 0.650f, 0.092f}, {-0.080f, 0.610f, 0.090f}, {-0.500f, 0.600f, 0.086f}}};
        for (const auto& t : tops) {
            tunnel.push_back({{-t[2] - 0.02f, 0.414f, t[0]}, {t[2] + 0.02f, 0.414f, t[0]}, {t[2], t[1] - 0.030f, t[0]}, {t[2] - 0.022f, t[1], t[0]}, {-t[2] + 0.022f, t[1], t[0]}, {-t[2], t[1] - 0.030f, t[0]}});
        }
        out.add(loft(tunnel), Slot::Plastic, 0.005f, 20.f);
        out.add(box({0.f, 0.651f, 0.190f}, {0.080f, 0.006f, 0.170f}), Slot::Ring, turned(kX, 0.02f, {0.f, 0.651f, 0.19f}), 0.002f);
        Outline gaiter{{0.036f, 0.f}};
        for (int i = 0; i < 4; ++i) {
            const float r = 0.034f - 0.006f * static_cast<float>(i), y = 0.006f + 0.012f * static_cast<float>(i);
            gaiter.emplace_back(r, y);
            gaiter.emplace_back(r - 0.007f, y + 0.007f);
        }
        const Vector3 lever = unit(Vector3(0.05f, 1.f, -0.22f));
        out.add(revolved(gaiter, 22), Slot::Rubber, along({0.f, 0.652f, 0.200f}, lever), 0.f, 60.f);
        out.add(cylinder(0.0075f, 0.040f, 0.170f, 14), Slot::Chrome, along({0.f, 0.652f, 0.200f}, lever));
        out.add(revolved({{0.010f, 0.160f}, {0.0215f, 0.172f}, {0.0250f, 0.192f}, {0.0205f, 0.212f}, {0.010f, 0.2205f}, {0.f, 0.222f}}, 24), Slot::Ring, along({0.f, 0.652f, 0.200f}, lever), 0.f, 60.f);
        // the hand brake
        const Vector3 pull = unit(Vector3(0.f, 0.62f, -0.78f));
        out.add(box({0.f, 0.02f, 0.f}, {0.018f, 0.160f, 0.026f}), Slot::Frame, along({0.052f, 0.640f, 0.085f}, pull), 0.003f);
        out.add(cylinder(0.0150f, 0.090f, 0.205f, 18), Slot::Rubber, along({0.052f, 0.640f, 0.085f}, pull), 0.003f);
        // cup holders
        for (const float z : {-0.110f, -0.210f}) {
            const float y = 0.6085f;
            out.add(revolved({{0.034f, -0.012f}, {0.043f, -0.012f}, {0.042f, 0.012f}, {0.039f, 0.014f}, {0.034f, 0.013f}}, 28, true), Slot::Ring, at({0.f, y, z}), 0.001f, 25.f);
            out.add(cylinder(0.0345f, -0.012f, 0.0040f, 28), Slot::Grille, at({0.f, y, z}));
        }
        // the rest for the left foot
        {
            const Matrix4 m = along(c.footrest, unit(Vector3(0.f, std::cos(c.pedalPitch), -std::sin(c.pedalPitch))), kY);
            out.add(box({0.f, -0.008f, 0.010f}, {0.090f, 0.010f, 0.190f}), Slot::Aluminium, m, 0.003f);
            for (int i = 0; i < 6; ++i) out.add(box({0.f, -0.002f, -0.062f + 0.028f * static_cast<float>(i)}, {0.074f, 0.007f, 0.010f}), Slot::Rubber, m, 0.0012f);
            for (const float x : {-0.032f, 0.032f}) {
                const float at_ = c.footrest.x + x;
                out.add(plate({{at_, 0.413f, 0.540f}, {at_, 0.448f, 0.5555f}, {at_, 0.580f, 0.6560f}, {at_, 0.580f, 0.728f}, {at_, 0.413f, 0.642f}}, 0.006f), Slot::Frame, 0.001f);
            }
        }
        // the pedals' axle and what holds it
        {
            const Vector3 axle(0.5f * (c.throttle.x + c.brake.x), 0.5f * (c.throttle.y + c.brake.y) + c.pedalAxle.y, c.throttle.z + c.pedalAxle.z);
            out.add(cylinder(0.0075f, -0.105f, 0.105f, 14), Slot::Steel, along(axle, kX));
            for (const float x : {-0.100f, 0.f, 0.100f}) {
                const Vector3 p = axle + kX * x;
                out.add(plate({p + Vector3(0.f, 0.018f, -0.018f), p + Vector3(0.f, -0.018f, -0.018f), p + Vector3(0.f, -0.045f, 0.030f), p + Vector3(0.f, 0.045f, 0.030f)}, 0.007f), Slot::Frame, 0.0015f);
            }
        }
        // rubber round the posts, where they come up through the scuttle
        out.both(revolved({{0.0225f, -0.080f}, {0.0360f, -0.080f}, {0.0360f, 0.004f}, {0.0330f, 0.012f}, {0.0265f, 0.034f}, {0.0225f, 0.036f}}, 28, true).moved(along(c.post - c.postAxis * 0.163f, c.postAxis)), Slot::Rubber, 0.0015f, 30.f);
        seat(out, c.hips.x);
        seat(out, -c.hips.x);

        // --- the mirror under the roof, and an extinguisher on the hoop
        out.add(tube({0.f, 1.728f, 0.232f}, {0.f, 1.690f, 0.200f}, 0.007f, 10), Slot::Frame);
        const Matrix4 rearward = along({0.f, 1.670f, 0.190f}, unit(Vector3(0.12f, -0.05f, -1.f)), kY);
        out.add(box({0.f, 0.f, 0.f}, {0.290f, 0.020f, 0.066f}), Slot::Plastic, rearward, 0.007f);
        out.add(box({0.f, 0.0095f, 0.f}, {0.270f, 0.002f, 0.050f}), Slot::Chrome, rearward);
        const Vector3 bottle(-0.590f, 0.790f, -0.470f);
        out.add(revolved({{0.034f, -0.130f}, {0.045f, -0.118f}, {0.046f, 0.095f}, {0.036f, 0.125f}, {0.016f, 0.138f}, {0.014f, 0.150f}}, 28), Slot::Hook, at(bottle), 0.f, 50.f);
        out.add(cylinder(0.013f, 0.148f, 0.176f, 14), Slot::Chrome, at(bottle));
        out.add(box(bottle + Vector3(0.f, 0.184f, 0.020f), {0.018f, 0.012f, 0.075f}), Slot::Plastic, 0.003f);
        for (const float y : {-0.070f, 0.050f}) out.add(revolved({{0.0440f, y}, {0.0480f, y}, {0.0480f, y + 0.018f}, {0.0440f, y + 0.018f}}, 28, true), Slot::Steel, at(bottle));
        out.add(box(bottle + Vector3(0.f, -0.010f, -0.055f), {0.034f, 0.170f, 0.026f}), Slot::Frame, 0.003f);
    }

    // ------------------------------------------------------------------ behind the seats

    void engine(Part& out) {

        // --- the block, a twin laid back, with its covers
        out.add(box({0.f, 0.560f, -0.840f}, {0.360f, 0.190f, 0.380f}), Slot::Cast, 0.014f);
        for (int i = 0; i < 6; ++i) out.both(box({0.182f, 0.560f, -0.990f + 0.060f * static_cast<float>(i)}, {0.014f, 0.150f, 0.012f}), Slot::Cast, 0.003f);
        const Matrix4 bank = along({0.f, 0.640f, -0.820f}, unit(Vector3(0.f, 1.f, 0.16f)));
        out.add(box({0.f, 0.070f, 0.f}, {0.340f, 0.150f, 0.230f}), Slot::Cast, bank, 0.010f);
        for (int i = 0; i < 5; ++i) out.add(box({0.f, 0.030f + 0.021f * static_cast<float>(i), 0.f}, {0.356f, 0.007f, 0.246f}), Slot::Cast, bank, 0.0015f);
        out.add(box({0.f, 0.176f, 0.f}, {0.330f, 0.066f, 0.196f}), Slot::Ring, bank, 0.014f);
        for (const float x : {-0.090f, 0.f, 0.090f}) out.add(box({x, 0.212f, 0.f}, {0.030f, 0.010f, 0.150f}), Slot::Accent, bank, 0.004f);
        for (const float x : {-0.142f, 0.142f}) {
            for (const float z : {-0.076f, 0.076f}) {
                Vector3 p(x, 0.210f, z);
                p.applyMatrix4(bank);
                out.bolt(p, unit(Vector3(0.f, 1.f, 0.16f)), 0.0095f);
            }
        }
        // --- the intake: a plenum with its runners, and the filter
        for (const float x : {-0.105f, 0.f, 0.105f}) {
            out.add(tube(bent({{x, 0.760f, -0.905f}, {x, 0.880f, -1.000f}, {x, 0.955f, -0.960f}}, 0.07f, 5), 0.024f, 16), Slot::Aluminium);
        }
        out.add(revolved({{0.034f, -0.190f}, {0.052f, -0.176f}, {0.052f, 0.176f}, {0.034f, 0.190f}}, 28), Slot::Cast, along({0.f, 0.965f, -0.945f}, kX), 0.f, 50.f);
        out.add(tube(bent({{-0.185f, 0.965f, -0.945f}, {-0.290f, 0.965f, -0.945f}, {-0.330f, 0.930f, -1.080f}}, 0.06f, 5), 0.032f, 18), Slot::Rubber);
        out.add(revolved({{0.034f, 0.f}, {0.060f, 0.012f}, {0.062f, 0.024f}, {0.062f, 0.150f}, {0.058f, 0.160f}, {0.f, 0.160f}}, 30), Slot::Hook, along({-0.332f, 0.925f, -1.085f}, unit(Vector3(-0.02f, -0.06f, -1.f))), 0.002f, 25.f);
        for (int i = 0; i < 30; ++i) {// its pleats
            const float a = math::TWO_PI * static_cast<float>(i) / 30.f;
            out.add(box({0.0625f * std::cos(a), 0.088f, 0.0625f * std::sin(a)}, {0.004f, 0.110f, 0.004f}), Slot::Hook, along({-0.332f, 0.925f, -1.085f}, unit(Vector3(-0.02f, -0.06f, -1.f))));
        }

        // --- the drive's cover on the right, with its duct
        const Matrix4 cvt = along({-0.184f, 0.610f, -0.930f}, {-1.f, 0.f, 0.f}, kZ);
        std::vector<Path> cover;
        for (const auto& [y, s] : {std::pair{0.f, 1.f}, std::pair{0.052f, 1.f}, std::pair{0.066f, 0.90f}}) {
            Path p;
            for (int i = 0; i < 28; ++i) {
                const float a = math::TWO_PI * static_cast<float>(i) / 28.f, z = std::sin(a);
                p.emplace_back(0.105f * s * std::cos(a), y, 0.105f * s * z + (z > 0.f ? 0.110f : -0.110f));
            }
            cover.push_back(p);
        }
        out.add(loft(cover), Slot::Plastic, cvt, 0.004f, 30.f);
        for (const float z : {-0.110f, 0.110f}) out.add(torus(0.062f, 0.005f, 30, 8), Slot::Ring, along({-0.2505f, 0.610f, -0.930f + z}, {-1.f, 0.f, 0.f}));

        // --- gearbox and final drive, and the shaft to the front
        out.add(box({0.f, 0.500f, -1.080f}, {0.250f, 0.170f, 0.200f}), Slot::Cast, 0.020f);
        const Vector3 drive = layout::rear.shaft[0];
        out.add(revolved({{0.055f, -0.160f}, {0.066f, -0.150f}, {0.074f, -0.080f}, {0.104f, -0.060f}, {0.110f, 0.f}, {0.104f, 0.060f}, {0.074f, 0.080f}, {0.066f, 0.150f}, {0.055f, 0.160f}}, 32), Slot::Cast, along({0.f, drive.y, drive.z}, kX), 0.003f, 30.f);
        const Vector3 ahead = layout::front.shaft[0];
        out.add(tube({0.f, 0.470f, -0.980f}, {0.f, ahead.y, 1.150f}, 0.016f, 14), Slot::Steel);
        out.add(revolved({{0.050f, -0.120f}, {0.060f, -0.112f}, {0.066f, -0.060f}, {0.092f, -0.045f}, {0.096f, 0.f}, {0.092f, 0.045f}, {0.066f, 0.060f}, {0.060f, 0.112f}, {0.050f, 0.120f}}, 32), Slot::Cast, along({0.f, ahead.y, ahead.z}, kX), 0.003f, 30.f);
        out.add(tube({0.f, ahead.y, 1.150f}, {0.f, ahead.y, 1.120f}, 0.034f, 20), Slot::Cast, 0.003f);
        for (const float z : {-0.060f, 0.060f}) out.add(box({0.f, ahead.y - 0.110f, ahead.z + z}, {0.120f, 0.060f, 0.024f}), Slot::Frame, 0.003f);
        out.add(box({0.f, 0.389f, ahead.z}, {0.404f, 0.026f, 0.160f}), Slot::Frame, 0.003f);
        for (int i = 0; i < 8; ++i) {
            const float a = math::TWO_PI * static_cast<float>(i) / 8.f;
            for (const float side : {-1.f, 1.f}) out.bolt({side * 0.061f, drive.y + 0.090f * std::cos(a), drive.z + 0.090f * std::sin(a)}, {side, 0.f, 0.f}, 0.0085f);
        }
        // the rack for the steering; its bellows move with the wheels
        out.add(cylinder(0.0205f, -layout::rackEnd.x, layout::rackEnd.x, 20), Slot::Cast, along({0.f, layout::rackEnd.y, layout::rackEnd.z}, kX), 0.002f);
        out.add(box({0.060f, 0.500f, 1.412f}, {0.050f, 0.050f, 0.050f}), Slot::Cast, 0.008f);
        out.add(tube({0.060f, 0.505f, 1.400f}, {0.300f, 0.760f, 0.760f}, 0.010f, 12), Slot::Steel);
        // the radiator behind the grille
        out.add(box({0.f, 0.745f, 1.655f}, {0.430f, 0.240f, 0.030f}), Slot::Aluminium, 0.004f);
        for (int i = 0; i < 40; ++i) out.add(box({-0.195f + 0.010f * static_cast<float>(i), 0.745f, 1.6395f}, {0.002f, 0.200f, 0.006f}), Slot::Aluminium);
        for (const float x : {-0.150f, 0.150f}) out.add(box({x, 0.638f, 1.628f}, {0.030f, 0.034f, 0.050f}), Slot::Frame, 0.002f);

        // --- the exhaust
        const Vector3 can(0.f, 0.815f, -1.600f);
        for (const float x : {-0.080f, 0.080f}) {
            out.add(tube(bent({{x, 0.700f, -0.945f}, {x * 1.6f, 0.690f, -1.080f}, {x * 1.9f, 0.660f, -1.320f}, {x * 0.9f, 0.730f, -1.480f}, {x * 0.7f, 0.800f, -1.560f}}, 0.09f, 6), 0.0205f, 16), Slot::Hot);
        }
        out.add(revolved({{0.040f, -0.285f}, {0.070f, -0.268f}, {0.078f, -0.245f}, {0.078f, 0.245f}, {0.070f, 0.268f}, {0.040f, 0.285f}}, 40), Slot::Aluminium, along(can, kX), 0.f, 45.f);
        for (const float x : {-0.150f, 0.150f}) out.add(revolved({{0.0785f, x - 0.011f}, {0.0815f, x - 0.011f}, {0.0815f, x + 0.011f}, {0.0785f, x + 0.011f}}, 40, true), Slot::Steel, along(can, kX));
        for (int i = 0; i < 9; ++i) {// a guard with slots
            const float x = -0.100f + 0.025f * static_cast<float>(i);
            Path strap;// on its feet at both ends
            for (int k = 0; k <= 10; ++k) {
                const float a = -2.5f + 1.9f * static_cast<float>(k) / 10.f, r = k == 0 || k == 10 ? 0.0775f : 0.0865f;
                strap.push_back(can + Vector3(x, r * std::cos(a), r * std::sin(a)));
            }
            out.add(swept(strap, roundedRect(0.013f, 0.0025f, 0.001f, 1), false, kX), Slot::Steel);
        }
        for (const float x : {0.f, 0.052f}) {
            const Vector3 p = can + Vector3(0.195f + x, 0.f, -0.060f), d = unit(Vector3(0.f, 0.10f, -1.f));
            out.add(revolved({{0.0200f, 0.f}, {0.0215f, 0.f}, {0.0215f, 0.085f}, {0.0185f, 0.086f}, {0.0180f, 0.010f}}, 24, true), Slot::Chrome, along(p, d), 0.f, 40.f);
            out.add(cylinder(0.0182f, 0.008f, 0.020f, 20), Slot::Grille, along(p, d));
        }
    }

    void spare(Part& out) {

        // on the outside of the sloping tubes, where it can be lifted off
        const Vector3 hub = layout::spareHub, n = layout::spareAxis, down = unit(crossed(n, kX));
        Matrix4 m;
        m.makeBasis(n, down * -1.f, kX);
        m.setPosition(hub);
        out.merge(parts::wheel().moved(m));
        // it lies on two tubes across; a stub goes through its hub
        const Vector3 foot = hub - n * 0.163f;
        for (const float d : {-0.130f, 0.130f}) {
            const Vector3 p = foot + down * d;
            const Vector3 end = between(slopeTop, slopeFoot, (p.z - slopeTop.z) / (slopeFoot.z - slopeTop.z));
            out.add(tube({-end.x, p.y, p.z}, {end.x, p.y, p.z}, kThin), Slot::Frame);
        }
        out.add(box({}, {0.130f, 0.012f, 0.310f}), Slot::Frame, along(foot + n * 0.0215f, n, down), 0.003f);
        out.add(tube(foot + n * 0.024f, hub + n * 0.005f, 0.028f, 20), Slot::Frame);
        out.add(cylinder(0.045f, 0.074f, 0.082f, 24), Slot::Hook, along(hub, n), 0.003f);
        // and two straps go over it, from tube to tube
        for (const float x : {-0.155f, 0.155f}) {
            const float half = std::sqrt(0.422f * 0.422f - x * x);
            Path strap;
            for (const auto& [f, a] : {std::pair{-0.115f, -0.183f}, std::pair{-0.150f, -0.182f}, std::pair{-half + 0.065f, -0.158f}, std::pair{-half - 0.003f, -0.105f}, std::pair{-half - 0.003f, 0.105f}, std::pair{-half + 0.062f, 0.156f}, std::pair{0.f, 0.157f},
                                       std::pair{half - 0.062f, 0.156f}, std::pair{half + 0.003f, 0.105f}, std::pair{half + 0.003f, -0.105f}, std::pair{half - 0.065f, -0.158f}, std::pair{0.150f, -0.182f}, std::pair{0.115f, -0.183f}}) {
                strap.push_back(hub + kX * x + down * f + n * a);
            }
            out.add(swept(bent(strap, 0.03f, 4), roundedRect(0.036f, 0.0032f, 0.0012f, 1), false, kX), Slot::Belt, 0.f, 30.f);
            out.add(box({0.f, 0.f, 0.f}, {0.050f, 0.012f, 0.058f}), Slot::Steel, along(hub + kX * x + down * -0.285f + n * 0.159f, n, down), 0.004f);
        }
    }

    void whip(Part& out) {

        const Vector3 foot(-0.560f, 1.100f, -1.560f);
        out.add(cylinder(0.014f, 0.f, 0.055f, 16), Slot::Steel, at(foot), 0.002f);
        out.add(spring(0.0085f, 0.0018f, 0.055f, 8.f, 12, 6), Slot::Steel, at(foot + Vector3(0.f, 0.055f, 0.f)), 0.f, 60.f);
        out.add(cylinder(0.024f, 0.022f, 0.031f, 20), Slot::Rubber, at(foot), 0.002f);// on the wing
        out.add(revolved({{0.0110f, 0.104f}, {0.0110f, 0.112f}, {0.0045f, 0.126f}}, 16), Slot::Steel, at(foot), 0.001f, 25.f);
        Path rod;
        for (int i = 0; i <= 10; ++i) {
            const float t = static_cast<float>(i) / 10.f;
            rod.push_back(foot + Vector3(0.f, 0.10f + 1.45f * t, -0.16f * t * t));
        }
        out.add(tube(rod, 0.0030f, 8), Slot::Plastic);
        // the flag, in two waves
        std::vector<Path> cloth;
        for (int i = 0; i <= 10; ++i) {
            const float t = static_cast<float>(i) / 10.f, s = 0.009f * std::sin(7.f * t) * t;
            const Vector3 top = rod.back() + Vector3(s, -0.004f - 0.055f * t, -0.300f * t), low = rod.back() + Vector3(s, -0.170f + 0.090f * t, 0.018f - 0.315f * t);
            cloth.push_back({top, between(top, low, 0.5f) + Vector3(0.004f * std::sin(9.f * t), 0.f, 0.f), low});
        }
        out.add(sheet(cloth, 0.0012f, kSide), Slot::Paint, 0.f, 60.f);
    }

}// namespace

build::Part parts::body(const Buggy::Params& params) {

    Part out = shell(params);
    frame(out);
    cabin(out);
    engine(out);
    if (params.spareWheel) spare(out);
    if (params.flag) whip(out);
    return out;
}
