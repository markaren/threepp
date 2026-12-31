#include "threepp/extras/fauna/Eagle.hpp"

#include "eagle/Turn.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <optional>
#include <stdexcept>

using namespace threepp;
using namespace threepp::fauna;
using namespace threepp::fauna::eagle;

namespace {

    using Rig = EagleRig;
    using Region = EagleBody::Region;
    constexpr auto kBones = static_cast<std::size_t>(Rig::count);
    constexpr auto kRegions = static_cast<std::size_t>(Region::count);

    // How the bones are turned and moved from their rest, each in the frame of the one it hangs from, and how much of the perched
    // shape each region has.
    struct Posture {
        std::array<Turn, kBones> turn;
        std::array<Vector3, kBones> move;
        std::array<float, kRegions> perched{};

        float& of(Region r) { return perched[static_cast<std::size_t>(r)]; }
    };

    // ---------------------------------------------------------------- the wingbeat

    constexpr float kPeriod = 0.62f;// (s)

    struct Joint {
        float twist = 0.f, sweep = 0.f, raise = 0.f;// (degrees): about the span, back, and up
    };
    struct Stroke {
        std::array<Joint, 4> wing;// shoulder, elbow, wrist, fingers
        float lift = 0.f, pitch = 0.f, tail = 0.f;
    };

    Stroke mix(const Stroke& a, const Stroke& b, float t) {
        Stroke out;
        for (std::size_t i = 0; i < 4; ++i)
            out.wing[i] = {eagle::mix(a.wing[i].twist, b.wing[i].twist, t), eagle::mix(a.wing[i].sweep, b.wing[i].sweep, t), eagle::mix(a.wing[i].raise, b.wing[i].raise, t)};
        out.lift = eagle::mix(a.lift, b.lift, t), out.pitch = eagle::mix(a.pitch, b.pitch, t), out.tail = eagle::mix(a.tail, b.tail, t);
        return out;
    }

    // The upper half of a swing, 0..1, rounded where it begins: a wing turns over, it does not bounce.
    float half(float s) {
        const auto soft = [](float v) { return 0.5f * (v + std::sqrt(v * v + 0.06f)); };
        return (soft(s) - soft(-1.f)) / (soft(1.f) - soft(-1.f));
    }

    // The wings are up at 0, and down after 0.56 of it.
    Stroke beat(float phase) {
        const float p = 2.f * PI * (phase - std::floor(phase)), a = p - 0.195f * (1.f - std::cos(p)), c = std::cos(a), down = half(std::sin(a)), rise = half(-std::sin(a));
        return {{{{8.f * down - 7.f * rise, 3.f + 11.f * rise, 6.f + 33.f * c},
                  {2.f * down, -9.f * rise, 5.f * std::cos(a - 0.5f)},
                  {5.f * down - 6.f * rise, 27.f * rise, 2.f + 11.f * down - 24.f * rise},
                  {0.f, 8.f * rise, 3.f + 10.f * down - 10.f * rise}}},
                -0.024f * std::cos(a - 0.6f), 1.8f * std::sin(a), -3.f * std::sin(a - 0.6f)};
    }
    // Pedalling back, the trunk upright: down for the bird is then forward.
    Stroke brake(float phase) {
        const float a = 2.f * PI * (phase - std::floor(phase)), c = std::cos(a), down = half(std::sin(a)), rise = half(-std::sin(a));
        return {{{{-19.f + 8.f * down, 3.f - 12.f * down + 6.f * rise, 16.f + 33.f * c},
                  {0.f, -6.f * rise, 5.f * std::cos(a - 0.5f)},
                  {0.f, 13.f * rise - 5.f, 5.f + 7.f * down - 14.f * rise},
                  {0.f, 4.f * rise, 8.f + 8.f * down - 7.f * rise}}}};
    }
    constexpr Stroke kGlide{{{{0.f, 4.f, 5.f}, {0.f, -1.f, 1.f}, {0.f, 2.f, 4.f}, {0.f, 0.f, 9.f}}}};
    // Half open and raised above the back, on the way from folded to the top of a stroke.
    constexpr Stroke kHalfOpen{{{{0.f, 24.f, 55.f}, {0.f, -34.f, 0.f}, {0.f, 66.f, -6.f}, {0.f, 10.f, 0.f}}}};

    constexpr float kGlideTime = 3.f, kFlyTime = 6.f * kPeriod;
    Stroke glide(float t) {
        Stroke s = kGlide;
        const float w = std::sin(2.f * PI * t / kGlideTime);
        s.wing[0].twist += 0.8f * w, s.wing[0].raise += 1.6f * w, s.wing[3].raise += 2.5f * std::sin(4.f * PI * t / kGlideTime);
        s.lift = 0.006f * w;
        return s;
    }
    // Three or so wingbeats, a glide, and beating again.
    Stroke flying(float t) {
        t -= kFlyTime * std::floor(t / kFlyTime);
        return mix(beat(t / kPeriod), kGlide, ramp(1.55f, 2.05f, t) * ramp(kFlyTime - 0.62f, kFlyTime - 1.10f, t));
    }

    Posture postureOf(const Stroke& s) {
        Posture p;
        p.move[Rig::Root] = {0.f, s.lift, 0.f}, p.turn[Rig::Root] = aboutX(s.pitch);
        p.move[Rig::Head] = {0.f, -0.8f * s.lift, 0.f}, p.turn[Rig::Head] = aboutX(-s.pitch);// it holds still while the body works
        p.turn[Rig::Tail] = aboutX(s.tail);
        for (const float side : {1.f, -1.f}) {
            const auto first = static_cast<std::size_t>(side > 0.f ? Rig::ShoulderLeft : Rig::ShoulderRight);
            for (std::size_t k = 0; k < 4; ++k) p.turn[first + k] = aboutY(side * s.wing[k].sweep) * aboutZ(side * s.wing[k].raise) * aboutX(s.wing[k].twist);
        }
        return p;
    }

    // ---------------------------------------------------------------- from the perch and back

    // A line through a few moments with its corners taken off.
    class Line {
    public:
        Line(const std::vector<std::pair<float, float>>& keys, float soft) {
            std::vector<float> at;
            std::vector<std::array<float, 1>> rows;
            for (const auto& [t, v] : keys) at.push_back(t), rows.push_back({v});
            const Smooth<1> f(std::move(at), std::move(rows));
            from_ = f.first() - kPast;
            const int n = static_cast<int>((f.last() - f.first() + 2.f * kPast) * kRate) + 1;
            for (int i = 0; i < n; ++i) {
                const float t = from_ + static_cast<float>(i) / kRate, in = std::clamp(t, f.first(), f.last());
                values_.push_back(f(in)[0] + std::min(t - f.first(), 0.f) * f.slopeAtFirst()[0] + std::max(t - f.last(), 0.f) * f.slopeAtLast()[0]);
            }
            values_ = blurred(values_, soft * kRate);
        }
        [[nodiscard]] float operator()(float t) const {
            const float a = std::clamp((t - from_) * kRate, 1.f, static_cast<float>(values_.size()) - 2.001f);
            const auto i = static_cast<std::size_t>(a);
            const float u = a - static_cast<float>(i), p = values_[i - 1], q = values_[i], r = values_[i + 1], s = values_[i + 2];
            return q + 0.5f * u * (r - p + u * (2.f * p - 5.f * q + 4.f * r - s + u * (3.f * (q - r) + s - p)));
        }

    private:
        static constexpr float kRate = 240.f, kPast = 0.6f;
        float from_ = 0.f;
        std::vector<float> values_;
    };

    constexpr float kTakeOffTime = 5.2f, kUnfold = 1.70f, kLeap = 1.80f;// the first downstroke begins; the feet leave
    constexpr float kLandTime = 6.f, kBrake = 2.15f, kTouch = 3.10f;    // the first braking stroke, wings up; the talons are on it
    constexpr float kLook = 17.f;                                       // how far it turns its head (degrees)

    struct Moment {
        float t;
        std::optional<float> up;// the nose, in degrees; nothing: as it perches
        float rise, run;        // from the perch (m)
    };

    class Choreography {
    public:
        explicit Choreography(const Rig& rig)
            : rig_(rig), noseUp_(noseUpOf(rig)),
              leave_(lines({{0.f, {}, 0.f, 0.f}, {0.85f, {}, 0.f, 0.f}, {1.28f, 27.f, -0.055f, 0.03f}, {1.52f, 30.f, -0.062f, 0.045f}, {1.80f, 36.f, 0.080f, 0.19f}, {2.10f, 29.f, 0.150f, 0.46f}, {2.50f, 17.f, 0.130f, 0.90f}, {3.00f, 8.f, 0.200f, 1.65f}, {3.70f, 2.f, 0.430f, 2.90f}, {4.50f, 0.f, 0.740f, 4.50f}, {5.20f, 0.f, 1.050f, 6.00f}}, 0.075f)),
              // A landing is allowed some thump.
              arrive_(lines({{0.f, 0.f, 0.55f, -6.20f}, {0.70f, 0.f, 0.30f, -4.40f}, {1.40f, 2.f, 0.f, -2.70f}, {2.00f, 10.f, -0.07f, -1.55f}, {2.50f, 38.f, 0.12f, -0.72f}, {2.85f, 62.f, 0.17f, -0.22f}, {3.10f, 56.f, 0.008f, -0.005f}, {3.35f, 36.f, -0.065f, 0.025f}, {3.75f, 46.f, -0.005f, 0.005f}, {4.30f, {}, 0.f, 0.f}, {6.f, {}, 0.f, 0.f}}, 0.045f)) {
            for (std::size_t j = 0; j < kBones; ++j) {
                const int p = Rig::parents[j];
                const Turn t(rig.perchedTurn[j]);
                if (p < 0) {
                    folded_.turn[j] = t, folded_.move[j] = rig.perchedAt[j] - rig.rest[j];
                } else {
                    const auto q = static_cast<std::size_t>(p);
                    const Turn from = back(Turn(rig.perchedTurn[q]));
                    folded_.turn[j] = from * t, folded_.move[j] = from * (rig.perchedAt[j] - rig.perchedAt[q]) - (rig.rest[j] - rig.rest[q]);
                }
            }
            // Slower and deeper strokes while it climbs out, and no metronome; out of the raised wing the first gathers speed.
            phases_.push_back(0.f);
            for (int i = 1; i < kPhases; ++i) {
                const float t = kUnfold + (kTakeOffTime + 0.5f - kUnfold) * static_cast<float>(i - 1) / (kPhases - 1), dt = (kTakeOffTime + 0.5f - kUnfold) / (kPhases - 1);
                const float period = 0.70f - 0.08f * ramp(2.6f, 3.8f, t) + 0.025f * std::sin(2.9f * t + 0.4f);
                phases_.push_back(phases_.back() + dt * ramp(kUnfold - 0.02f, kUnfold + 0.20f, t) / period);
            }
            // Held like this from the trunk, the feet come down exactly on the grip.
            const Root touch = arriving(kTouch);
            for (std::size_t s = 0; s < 2; ++s) reach_[s] = planted(kFeet[s], touch);
        }

        // `look`: how far its head is turned to its left, -1..1.
        [[nodiscard]] Posture perching(float look) const { return takeOff(0.f, look); }

        [[nodiscard]] Posture takeOff(float t, std::optional<float> look = {}) const {
            const float flap = ramp(kUnfold, kUnfold + 0.25f, t);
            const Stroke beating = leaving(std::max(t, kUnfold));
            Root root = rootLeaving(t);
            root.turn = root.turn * aboutX(beating.pitch * flap);
            root.at.y += beating.lift * flap * depth(t);
            Posture p;
            p.turn[Rig::Root] = root.turn, p.move[Rig::Root] = root.at - rig_.rest[Rig::Root];

            // The head: a look round, then level and ahead while the body works under it.
            const float turned = look.value_or(ramp(0.08f, 0.35f, t) * (1.f - ramp(0.62f, 0.92f, t))), level = ramp(0.95f, 1.95f, t);
            p.turn[Rig::Head] = back(root.turn) * eagle::mix(aboutY(kLook * turned) * Turn(rig_.perchedTurn[Rig::Head]), Turn(), level);
            p.move[Rig::Head] = folded_.move[Rig::Head] * (1.f - level);
            // The tail fans as the wings open, and presses down in the leap.
            const float fan = ramp(1.15f, 1.70f, t), press = ramp(1.45f, 1.80f, t) * (1.f - ramp(2.15f, 2.70f, t));
            p.turn[Rig::Tail] = eagle::mix(folded_.turn[Rig::Tail], aboutX(beating.tail * flap - 16.f * press), fan);
            p.move[Rig::Tail] = folded_.move[Rig::Tail] * (1.f - fan);

            // The wings: folded, raised half open, the top of the first stroke, beating. The arm lifts first, the hand flicks out after it.
            const Posture now = postureOf(beating);
            const std::array<float, 4> opening{ramp(0.95f, 1.32f, t), ramp(1.00f, 1.36f, t), ramp(1.10f, 1.45f, t), ramp(1.10f, 1.45f, t)};
            const float up = ramp(1.30f, kUnfold, t);
            for (const std::size_t first : kWings) {
                if (t < kUnfold) {
                    const auto a = fromTrunk(folded_, first), b = fromTrunk(postureOf(kHalfOpen), first), c = fromTrunk(postureOf(leaving(kUnfold)), first);
                    std::array<Turn, 4> q;
                    for (std::size_t k = 0; k < 4; ++k) q[k] = eagle::mix(eagle::mix(a[k], b[k], opening[k]), c[k], up);
                    chain(p, first, q);
                } else {
                    for (std::size_t k = 0; k < 4; ++k) p.turn[first + k] = now.turn[first + k];
                }
                for (std::size_t k = 0; k < 4; ++k) p.move[first + k] = folded_.move[first + k] * (1.f - opening[0]);
            }

            // The legs grip until the leap, trail, and are folded under the tail.
            const float tuck = ramp(2.10f, 2.85f, t), off = ramp(kLeap - 0.05f, kLeap + 0.11f, t);// peeled off, not switched off
            const Root lift = rootLeaving(kLeap);
            for (std::size_t s = 0; s < 2; ++s) {
                Held held = planted(kFeet[s], lift);
                if (off < 1.f) {
                    const Held on = planted(kFeet[s], root);
                    held = {eagle::mix(on.turn, held.turn, off), eagle::mix(on.move, held.move, off)};
                }
                p.turn[kFeet[s]] = eagle::mix(held.turn, Turn(), tuck), p.move[kFeet[s]] = held.move * (1.f - tuck);
                hang(p, root, kFeet[s], tuck);
            }
            p.of(Region::Wing) = 1.f - ramp(0.98f, 1.24f, t), p.of(Region::Hand) = 1.f - ramp(1.14f, 1.40f, t), p.of(Region::Body) = 1.f - ramp(1.05f, 1.90f, t);
            p.of(Region::Tail) = 1.f - ramp(1.20f, 1.80f, t), p.of(Region::Legs) = 1.f - ramp(2.10f, 2.80f, t);
            return p;
        }

        [[nodiscard]] Posture landing(float t) const {
            const Stroke beating = arrivingStroke(t);
            const float air = 1.f - ramp(1.8f, 2.3f, t);
            Root root = arriving(t);
            root.turn = root.turn * aboutX(beating.pitch * air);
            root.at.y += beating.lift * air;
            Posture p;
            p.turn[Rig::Root] = root.turn, p.move[Rig::Root] = root.at - rig_.rest[Rig::Root];

            // The head: level and on the spot, then as it perches, with a look round at the end.
            const Turn watching = aboutX(14.f * ramp(1.9f, 2.5f, t) * (1.f - ramp(3.05f, 3.5f, t)));
            const Turn perched = aboutY(kLook * ramp(4.65f, 4.95f, t) * (1.f - ramp(5.40f, 5.80f, t))) * Turn(rig_.perchedTurn[Rig::Head]);
            const float settle = ramp(3.35f, 4.30f, t);
            p.turn[Rig::Head] = back(root.turn) * eagle::mix(watching, perched, settle), p.move[Rig::Head] = folded_.move[Rig::Head] * settle;
            // The tail: spread and pressed down to brake, then closed.
            const float press = ramp(1.75f, 2.40f, t) * (1.f - ramp(3.30f, 3.85f, t)), shut = ramp(3.75f, 4.35f, t);
            p.turn[Rig::Tail] = eagle::mix(aboutX(beating.tail * air - 36.f * press), folded_.turn[Rig::Tail], shut), p.move[Rig::Tail] = folded_.move[Rig::Tail] * shut;

            // The wings: beating and braking, then, the hand first, down through half open to folded, with a shuffle to settle them.
            const Posture now = postureOf(beating);
            const std::array<float, 4> halfway{ramp(3.74f, 4.18f, t), ramp(3.72f, 4.14f, t), ramp(3.66f, 4.04f, t), ramp(3.66f, 4.04f, t)}, closed{ramp(4.00f, 4.58f, t), ramp(3.94f, 4.50f, t), ramp(3.86f, 4.38f, t), ramp(3.86f, 4.38f, t)};
            const float shuffle = ramp(4.80f, 5.02f, t) * (1.f - ramp(5.10f, 5.34f, t));
            for (const std::size_t first : kWings) {
                if (t < kStill) {
                    for (std::size_t k = 0; k < 4; ++k) p.turn[first + k] = now.turn[first + k];
                    continue;
                }
                const auto a = fromTrunk(postureOf(brake(0.f)), first), b = fromTrunk(postureOf(kHalfOpen), first), c = fromTrunk(folded_, first);
                std::array<Turn, 4> q;
                for (std::size_t k = 0; k < 4; ++k) {
                    q[k] = eagle::mix(eagle::mix(eagle::mix(a[k], b[k], halfway[k]), c[k], closed[k]), b[k], 0.07f * shuffle);
                    p.move[first + k] = folded_.move[first + k] * closed[k];
                }
                chain(p, first, q);
            }

            // The legs: swung down and forward, and then they take the weight.
            const float out = ramp(2.05f, 2.75f, t);
            for (std::size_t s = 0; s < 2; ++s) {
                Held on = planted(kFeet[s], root);
                if (t < kTouch) {// the talons are there a moment ahead of the body's weight
                    const float grab = ramp(kTouch - 0.16f, kTouch, t);
                    on = {eagle::mix(eagle::mix(Turn(), reach_[s].turn, out), on.turn, grab), eagle::mix(reach_[s].move * out, on.move, grab)};
                }
                p.turn[kFeet[s]] = on.turn, p.move[kFeet[s]] = on.move;
                hang(p, root, kFeet[s], 1.f - out);
            }
            p.of(Region::Wing) = ramp(4.02f, 4.48f, t), p.of(Region::Hand) = ramp(3.92f, 4.38f, t), p.of(Region::Body) = ramp(3.85f, 4.50f, t);
            p.of(Region::Tail) = ramp(3.80f, 4.40f, t), p.of(Region::Legs) = ramp(1.95f, 2.45f, t);
            return p;
        }

    private:
        struct Root {
            Turn turn;
            Vector3 at;
        };
        struct Held {// a foot, from the trunk
            Turn turn;
            Vector3 move;
        };
        struct Lines {
            Line up, rise, run;
        };
        static constexpr int kPhases = 600;
        static constexpr float kStill = 3.66f;// the wings are up and at rest
        static constexpr std::array<std::size_t, 2> kWings{Rig::ShoulderLeft, Rig::ShoulderRight}, kFeet{Rig::FootLeft, Rig::FootRight};

        const Rig& rig_;
        float noseUp_;// as it perches (degrees)
        Lines leave_, arrive_;
        Posture folded_;
        std::vector<float> phases_;
        std::array<Held, 2> reach_;

        static float noseUpOf(const Rig& rig) {
            const Vector3 ahead = Turn(rig.perchedTurn[Rig::Root]) * Vector3(0.f, 0.f, 1.f);
            return std::atan2(ahead.y, ahead.z) * (180.f / PI);
        }
        [[nodiscard]] Lines lines(const std::vector<Moment>& moments, float soft) const {
            std::vector<std::pair<float, float>> up, rise, run;
            for (const auto& m : moments) up.emplace_back(m.t, m.up.value_or(noseUp_)), rise.emplace_back(m.t, m.rise), run.emplace_back(m.t, m.run);
            return {Line(up, 0.075f), Line(rise, soft), Line(run, soft)};
        }

        [[nodiscard]] Root rootLeaving(float t) const {
            return {eagle::mix(Turn(rig_.perchedTurn[Rig::Root]), aboutX(-leave_.up(t)), ramp(0.85f, 1.22f, t)), rig_.perchedAt[Rig::Root] + Vector3(0.f, leave_.rise(t), leave_.run(t))};
        }
        [[nodiscard]] Root arriving(float t) const {
            return {eagle::mix(aboutX(-arrive_.up(t)), Turn(rig_.perchedTurn[Rig::Root]), ramp(3.9f, 4.5f, t)), rig_.perchedAt[Rig::Root] + Vector3(0.f, arrive_.rise(t), arrive_.run(t))};
        }

        static float depth(float t) { return 1.f + 0.26f * (1.f - ramp(2.7f, 3.9f, t)) + 0.05f * std::sin(3.7f * t + 1.f) * ramp(1.9f, 2.6f, t); }
        [[nodiscard]] Stroke leaving(float t) const {
            const float a = std::clamp((t - kUnfold) / (kTakeOffTime + 0.5f - kUnfold), 0.f, 1.f) * (kPhases - 1);
            const auto i = std::min(static_cast<std::size_t>(a), static_cast<std::size_t>(kPhases - 2));
            Stroke s = beat(eagle::mix(phases_[i], phases_[i + 1], a - static_cast<float>(i)));
            s.wing[0].raise = 6.f + (s.wing[0].raise - 6.f) * depth(t);
            return s;
        }
        static Stroke arrivingStroke(float t) {
            const Stroke cruise = mix(beat((t - kBrake) / kPeriod), kGlide, ramp(0.70f, 1.00f, t) * (1.f - ramp(1.35f, 1.65f, t)));
            float phase = 0.f;
            if (t < 3.15f) phase = (t - kBrake) / 0.50f;
            else if (t < kStill) {// one more to catch its balance, coming to rest with the wings up
                const float u = (t - 3.15f) / (kStill - 3.15f);
                phase = 1.02f * (u * u * u - 2.f * u * u + u) + 3.f * u * u - 2.f * u * u * u;
            }
            return mix(cruise, brake(phase), ramp(1.98f, 2.28f, t));
        }

        // A foot from a trunk that is there, while its toes stay where they grip.
        [[nodiscard]] Held planted(std::size_t foot, const Root& root) const {
            return {back(root.turn) * Turn(rig_.perchedTurn[foot]), back(root.turn) * (rig_.perchedAt[foot] - root.at) - (rig_.rest[foot] - rig_.rest[Rig::Root])};
        }
        // The feathered leg hangs over the ankle, wherever that is, and leans part of the way toward the hip.
        void hang(Posture& p, const Root& root, std::size_t foot, float tuck) const {
            const std::size_t thigh = foot - 1;
            const Vector3 hip(foot == Rig::FootLeft ? 0.040f : -0.040f, 0.260f, 0.f);
            const Vector3 now = root.at + root.turn * (back(Turn(rig_.perchedTurn[Rig::Root])) * (hip - rig_.perchedAt[Rig::Root]));
            const Vector3 ankle = root.at + root.turn * (rig_.rest[foot] - rig_.rest[Rig::Root] + p.move[foot]);
            const Vector3 a = unit(hip - rig_.perchedAt[foot]), b = unit(now - ankle), axis = cross(a, b);
            const float s = axis.length();
            const Turn swing = s < 1e-6f ? Turn() : about(axis * (1.f / s), 0.45f * std::atan2(s, a.dot(b)) * (180.f / PI));
            const Vector3 at = ankle + swing * (rig_.perchedAt[thigh] - rig_.perchedAt[foot]);
            p.turn[thigh] = eagle::mix(back(root.turn) * swing * Turn(rig_.perchedTurn[thigh]), Turn(), tuck);
            p.move[thigh] = (back(root.turn) * (at - root.at) - (rig_.rest[thigh] - rig_.rest[Rig::Root])) * (1.f - tuck);
        }

        // The joints of a wing turned from the trunk instead of from the bone before, and back.
        static std::array<Turn, 4> fromTrunk(const Posture& p, std::size_t first) {
            std::array<Turn, 4> q;
            for (std::size_t k = 0; k < 4; ++k) q[k] = k == 0 ? p.turn[first] : q[k - 1] * p.turn[first + k];
            return q;
        }
        static void chain(Posture& p, std::size_t first, const std::array<Turn, 4>& q) {
            for (std::size_t k = 0; k < 4; ++k) p.turn[first + k] = k == 0 ? q[0] : back(q[k - 1]) * q[k];
        }
    };

    bool inTheAir(Eagle::Act a) { return a == Eagle::Act::Flap || a == Eagle::Act::Glide || a == Eagle::Act::Fly; }

    constexpr float kLookTime = 4.f, kFade = 0.3f;

}// namespace

struct Eagle::Impl {

    std::shared_ptr<const EagleBody> body;
    Choreography moves;
    std::vector<std::shared_ptr<Bone>> bones;
    std::vector<std::pair<std::shared_ptr<SkinnedMesh>, Region>> meshes;

    Act doing = Act::Perch;
    float time = 0.f, fade = 1.f;
    Posture now, before;
    Vector3 off;// where the last take-off has brought it

    explicit Impl(std::shared_ptr<const EagleBody> b): body(std::move(b)), moves(body->rig) {}

    [[nodiscard]] Posture at(Act what, float t) const {
        switch (what) {
            case Act::Perch: return moves.perching(std::sin(2.f * PI * t / kLookTime));
            case Act::TakeOff: return moves.takeOff(std::clamp(t, 0.f, kTakeOffTime));
            case Act::Land: return moves.landing(std::clamp(t, 0.f, kLandTime));
            case Act::Flap: return postureOf(beat(t / kPeriod));
            case Act::Glide: return postureOf(glide(t));
            default: return postureOf(flying(t));
        }
    }

    void show(const Posture& p) {
        now = p;
        const auto& rest = body->rig.rest;
        for (std::size_t j = 0; j < kBones; ++j) {
            const int parent = Rig::parents[j];
            bones[j]->position.copy(p.move[j] + rest[j] - (parent < 0 ? Vector3() : rest[static_cast<std::size_t>(parent)]));
            bones[j]->quaternion.set(p.turn[j].x, p.turn[j].y, p.turn[j].z, p.turn[j].w);
        }
        for (const auto& [mesh, region] : meshes) mesh->morphTargetInfluences()[0] = p.perched[static_cast<std::size_t>(region)];
    }

    void begin(Act what) {
        if (inTheAir(what) && doing == Act::TakeOff) off = now.move[Rig::Root];
        else if (!inTheAir(what)) off = {};
        before = now, fade = 0.f;
        doing = what, time = 0.f;
    }

    void refresh() {
        Posture p = at(doing, time);
        if (inTheAir(doing)) p.move[Rig::Root] += off;
        if (fade < 1.f) {
            const float t = ramp(0.f, 1.f, fade);
            // It does not slide to a perch that is elsewhere.
            const bool near = (p.move[Rig::Root] - before.move[Rig::Root]).length() < 0.5f;
            for (std::size_t j = 0; j < kBones; ++j) {
                p.turn[j] = eagle::mix(before.turn[j], p.turn[j], t);
                if (j != Rig::Root || near) p.move[j] = eagle::mix(before.move[j], p.move[j], t);
            }
            for (std::size_t r = 0; r < kRegions; ++r) p.perched[r] = eagle::mix(before.perched[r], p.perched[r], t);
        }
        show(p);
    }
};

Eagle::Eagle(const EagleParams& params): Eagle(std::make_shared<const EagleBody>(makeEagle(params))) {}

Eagle::Eagle(std::shared_ptr<const EagleBody> body) {

    if (!body) throw std::invalid_argument("Eagle: there is no body");
    pimpl_ = std::make_unique<Impl>(std::move(body));
    auto& d = *pimpl_;
    const auto& rig = d.body->rig;
    constexpr std::array<const char*, kBones> names{"root", "head", "tail", "l_shoulder", "l_elbow", "l_wrist", "l_fingers", "r_shoulder", "r_elbow", "r_wrist", "r_fingers", "l_thigh", "l_foot", "r_thigh", "r_foot"};
    std::vector<Matrix4> inverses;
    for (std::size_t j = 0; j < kBones; ++j) {
        auto bone = Bone::create();
        bone->name = names[j];
        inverses.push_back(Matrix4().makeTranslation(-rig.rest[j].x, -rig.rest[j].y, -rig.rest[j].z));
        if (Rig::parents[j] < 0) add(bone);
        else d.bones[static_cast<std::size_t>(Rig::parents[j])]->add(bone);
        d.bones.push_back(std::move(bone));
    }
    const auto skeleton = Skeleton::create(d.bones, inverses);
    for (const auto& part : d.body->parts) {
        auto mesh = SkinnedMesh::create(part.geometry, part.material);
        // Its bones say where it is, whatever it hangs under.
        mesh->bind(skeleton, Matrix4());
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->frustumCulled = false;
        mesh->morphTargetInfluences() = {1.f};
        add(mesh);
        d.meshes.emplace_back(mesh, part.region);
    }
    d.refresh();
}

Eagle::~Eagle() = default;

void Eagle::act(Act what) { pimpl_->begin(what); }

Eagle::Act Eagle::doing() const { return pimpl_->doing; }

void Eagle::update(float dt) {

    auto& d = *pimpl_;
    if (dt <= 0.f) return;
    d.time += dt;
    d.fade = std::min(d.fade + dt / kFade, 1.f);
    if ((d.doing == Act::TakeOff || d.doing == Act::Land) && d.time >= length(d.doing)) {
        const float over = d.time - length(d.doing);
        d.show(d.at(d.doing, length(d.doing)));
        d.begin(d.doing == Act::TakeOff ? Act::Fly : Act::Perch);
        d.time = over;
    }
    d.refresh();
}

void Eagle::pose(Act what, float seconds) {

    auto& d = *pimpl_;
    d.doing = what, d.time = seconds, d.fade = 1.f, d.off = {};
    d.refresh();
}

float Eagle::length(Act what) {

    switch (what) {
        case Act::Perch: return kLookTime;
        case Act::TakeOff: return kTakeOffTime;
        case Act::Land: return kLandTime;
        case Act::Flap: return kPeriod;
        case Act::Glide: return kGlideTime;
        default: return kFlyTime;
    }
}

void Eagle::fly(float seconds, float stroke, float beating) {

    auto& d = *pimpl_;
    d.doing = Act::Glide, d.time = seconds, d.fade = 1.f, d.off = {};
    d.show(postureOf(mix(glide(seconds), beat(stroke), saturate(beating))));
}

const std::shared_ptr<Bone>& Eagle::bone(EagleRig::Joint which) const { return pimpl_->bones.at(static_cast<std::size_t>(which)); }

Vector3 Eagle::joint(EagleRig::Joint which) const {

    const auto& d = *pimpl_;
    Vector3 at;
    for (int j = which; j >= 0; j = Rig::parents[static_cast<std::size_t>(j)]) {
        const auto& bone = *d.bones[static_cast<std::size_t>(j)];
        at = Vector3().copy(bone.position) + Turn(bone.quaternion) * at;
    }
    return at;
}

const EagleBody& Eagle::body() const { return *pimpl_->body; }
