#include "threepp/extras/fauna/Dipper.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <deque>

using namespace threepp;
using namespace threepp::fauna;

// Postures are in millimetres of a bird 180 long and in radians, in the frame of the place it stands on: the middle between
// its feet, z the way it faces, y up, x to its left.

namespace {

    using Rig = DipperRig;

    constexpr float PI = math::PI;

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float ramp(float from, float to, float x) {
        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }
    inline Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
    inline Vector3 cross(const Vector3& a, const Vector3& b) {
        Vector3 c;
        c.crossVectors(a, b);
        return c;
    }
    inline Vector3 unit(const Vector3& v, const Vector3& otherwise = {0.f, 1.f, 0.f}) {
        const float l = v.length();
        return l > 1e-9f ? v * (1.f / l) : otherwise;
    }
    inline Quaternion turned(const Vector3& axis, float angle) {
        Quaternion q;
        q.setFromAxisAngle(axis, angle);
        return q;
    }
    inline Quaternion operator*(const Quaternion& a, const Quaternion& b) {
        Quaternion q;
        q.multiplyQuaternions(a, b);
        return q;
    }
    inline Vector3 operator*(const Quaternion& q, const Vector3& v) {
        Vector3 r = v;
        r.applyQuaternion(q);
        return r;
    }
    inline Quaternion inverse(const Quaternion& q) { return Quaternion(-q.x, -q.y, -q.z, q.w); }
    // z along `way`, y as near `up` as that allows.
    Quaternion facing(const Vector3& way, const Vector3& up) {
        const Vector3 z = unit(way, {0.f, 0.f, 1.f});
        const Vector3 x = unit(cross(up, z), std::abs(z.x) < 0.9f ? unit(cross({1.f, 0.f, 0.f}, z)) : Vector3(0.f, 0.f, 1.f)), y = cross(z, x);
        Matrix4 m;
        m.makeBasis(x, y, z);
        Quaternion q;
        q.setFromRotationMatrix(m);
        return q;
    }
    inline Quaternion between(const Quaternion& a, const Quaternion& b, float t) {
        Quaternion q;
        q.slerpQuaternions(a, b, t);
        return q;
    }
    // Up by `a`, about the axis from its right to its left.
    inline Quaternion pitched(float a) { return turned({1.f, 0.f, 0.f}, -a); }
    inline float angleTo(float from, float to) { return std::remainder(to - from, 2.f * PI); }

    enum Measure {
        Crouch,// how much lower than it stands (mm)
        Pitch, // of the trunk, chest up
        HeadYaw,
        HeadPitch,// over the horizon, not over the neck
        HeadRoll,
        HeadOut,// ahead of where it rests (mm)
        TailUp,
        Open,// the wings: 0 folded, 1 out
        Sway,// to its left (mm), and how it rolls with that
        Roll,
        measures
    };
    using Posture = std::array<float, measures>;
    constexpr std::array<float, measures> kQuick{34.f, 24.f, 30.f, 26.f, 26.f, 30.f, 34.f, 26.f, 14.f, 14.f};// how fast each follows (1/s)

    constexpr float kBlink = 0.20f;// (s)
    constexpr Vector3 kCentre{0.f, 56.f, 0.f};// of the body, which is what swims along a way (mm)

}// namespace

struct Dipper::Impl {

    struct Task {
        enum Kind { Do,
                    Walk,
                    Swim } kind = Do;
        Act act = Act::Stand;
        float seconds = 0.f, pace = 0.f;
        std::vector<Vector3> way;
        bool lands = false;
    };
    struct Foot {
        Vector3 at, from, to, up{0.f, 1.f, 0.f}, upFrom{0.f, 1.f, 0.f}, upTo{0.f, 1.f, 0.f};// (m, in the object's frame)
        Quaternion turn, turnFrom, turnTo;
        float t = 1.f, time = 0.1f, lift = 0.f;
        bool down = true;
    };
    struct Frame {
        Vector3 at;
        Quaternion turn;
    };

    DipperBody body;
    Solid solid;
    math::Rng dice;
    float mm;
    std::array<Vector3, Rig::count> rest;// (mm)
    std::vector<std::shared_ptr<Bone>> bones;
    std::array<Vector3, Rig::count> place;// of the joints (mm, in the station's frame) and how they are turned
    std::array<Quaternion, Rig::count> turn;
    std::optional<float> level;

    std::deque<Task> tasks;
    Act doing = Act::Stand;
    float left = 0.f;
    float time = 0.f;

    Posture now{}, speed{}, aim{};
    Vector3 at;// the station (m), and how it is turned
    Quaternion turn0;
    float face = 0.f, fall = 0.f;// its heading; how fast its height changes (m/s)
    Vector3 lean{0.f, 1.f, 0.f};
    std::array<Foot, 2> feet;

    // on foot
    std::vector<Vector3> way;
    float pace = 0.f, going = 0.f, gait = 0.f;
    int swung = 1;// the foot that swung last

    // swimming
    bool afloat = false, lands = false;
    float crouched = -1.f;// into the leap (s)
    std::vector<Vector3> path;// close points along it, of the centre
    std::vector<float> until;
    float gone = 0.f, stroke = 0.f, tuck = 0.f, bank = 0.f;
    float beat = 0.f;// how hard the wings work

    // small things
    float glance = 0.4f, yaw = 0.f, nod = 0.f, tilt = 0.f;
    float blink = 1.4f;                       // to the next one; below zero, into it (s)
    float dip = -1.f, rests = 0.8f, dips = 3.f;// into a bob (s); to the next; how many are left of this bout
    float peck = 0.f;
    float search = 0.f, probe = 0.f, grip = 0.6f, toss = 0.f;// under water: to its next look up, below zero in it (s); into its probing; to its next hold (s)
    float tug = 0.f;                                          // of the stream, which never holds still
    std::array<Vector3, 2> hold;                              // how far from its place each foot has taken hold (m)
    float silver = 0.f;                                       // of the air in its plumage

    Impl(const DipperParams& p, Solid s)
        : body(makeDipper(p)), solid(s ? std::move(s) : Solid([](const Vector3& q) { return q.y; })), dice(p.seed * 37u + 11u), mm(p.length / 180.f) {
        for (size_t i = 0; i < rest.size(); ++i) rest[i] = body.rig.rest[i] * (1.f / mm);
    }

    // ---------------------------------------------------------------- the ground

    [[nodiscard]] Vector3 normal(const Vector3& p, float e) const {
        return unit({solid(p + Vector3(e, 0.f, 0.f)) - solid(p - Vector3(e, 0.f, 0.f)), solid(p + Vector3(0.f, e, 0.f)) - solid(p - Vector3(0.f, e, 0.f)), solid(p + Vector3(0.f, 0.f, e)) - solid(p - Vector3(0.f, 0.f, e))});
    }
    // Straight down (or up) on to it from about `p`.
    [[nodiscard]] Vector3 ground(const Vector3& p, float over = 40.f) const {
        Vector3 q = p + Vector3(0.f, over * mm, 0.f);
        for (int i = 0; i < 40; ++i) {
            const float d = solid(q);
            if (std::abs(d) < 0.15f * mm) break;
            q.y -= d;
        }
        return q;
    }
    [[nodiscard]] float depth(float y) const { return level ? (*level - y) / mm : -1000.f; }

    [[nodiscard]] Vector3 out(const Vector3& p) const { return at + turn0 * (p * mm); }
    [[nodiscard]] Vector3 in(const Vector3& p) const { return inverse(turn0) * (p - at) * (1.f / mm); }
    [[nodiscard]] Vector3 ahead() const { return {std::sin(face), 0.f, std::cos(face)}; }

    // ---------------------------------------------------------------- feet

    static float sideOf(int f) { return f == 0 ? 1.f : -1.f; }
    [[nodiscard]] Vector3 belongs(int f, const Vector3& on) const {
        const Vector3 z = ahead(), x{z.z, 0.f, -z.x};
        return ground(on + x * (sideOf(f) * 12.5f * mm));
    }
    [[nodiscard]] Quaternion flat(int f, const Vector3& up) const { return facing(ahead() + Vector3(std::cos(face), 0.f, -std::sin(face)) * (0.10f * sideOf(f)), up); }
    void step(int f, const Vector3& where, float seconds, float lift) {
        Foot& s = feet[static_cast<size_t>(f)];
        s.from = s.at, s.to = where, s.turnFrom = s.turn, s.upTo = normal(where, 5.f * mm), s.turnTo = flat(f, s.upTo);
        s.t = 0.f, s.time = std::max(seconds, 0.03f), s.lift = lift, s.down = false;
    }
    void carry(float dt) {
        for (Foot& s : feet) {
            if (s.down) continue;
            s.t = std::min(1.f, s.t + dt / s.time);
            const float e = s.t * s.t * (3.f - 2.f * s.t);
            s.at = mix(s.from, s.to, e) + Vector3(0.f, s.lift * mm * std::sin(PI * std::pow(s.t, 0.8f)), 0.f);
            s.turn = between(s.turnFrom, s.turnTo, e);
            if (s.t >= 1.f) s.down = true, s.at = s.to, s.turn = s.turnTo;
        }
    }

    // ---------------------------------------------------------------- what it does

    void begin(const Task& t) {
        if (t.kind == Task::Do) {
            doing = t.act, left = t.seconds, peck = 0.f;
        } else if (t.kind == Task::Walk) {
            doing = Act::Stand;
            way = t.way, pace = t.pace;
        } else {
            doing = Act::Stand;
            pace = t.pace, lands = t.lands;
            path = t.way;// made into a way when it leaps
            crouched = 0.f;
        }
    }
    // A smooth way from where its centre is now.
    void leap() {
        std::vector<Vector3> by{out(kCentre)};
        for (const auto& p : path) by.push_back(p);
        if (lands) by.back() = ground(by.back()) + Vector3(0.f, kCentre.y * mm, 0.f);
        path.clear(), until.clear();
        const auto point = [&](int i) {
            const int n = static_cast<int>(by.size());
            if (i < 0) return by[0] - ahead() * (60.f * mm);
            if (i >= n) return by.back() + (by.back() - by[static_cast<size_t>(n - 2)]) * 0.5f;
            return by[static_cast<size_t>(i)];
        };
        for (int i = 0; i + 1 < static_cast<int>(by.size()); ++i) {
            const Vector3 a = point(i - 1), b = point(i), c = point(i + 1), d = point(i + 2);
            // Each turn as sharp as the places are near.
            const float ab = std::sqrt(std::max((b - a).length(), 1e-4f)), bc = std::sqrt(std::max((c - b).length(), 1e-4f)), cd = std::sqrt(std::max((d - c).length(), 1e-4f));
            const Vector3 m0 = ((b - a) * (1.f / ab) - (c - a) * (1.f / (ab + bc)) + (c - b) * (1.f / bc)) * bc, m1 = ((c - b) * (1.f / bc) - (d - b) * (1.f / (bc + cd)) + (d - c) * (1.f / cd)) * bc;
            for (int k = 0; k < 24; ++k) {
                const float t = static_cast<float>(k) / 24.f, t2 = t * t, t3 = t2 * t;
                path.push_back(b * (2.f * t3 - 3.f * t2 + 1.f) + m0 * (t3 - 2.f * t2 + t) + c * (3.f * t2 - 2.f * t3) + m1 * (t3 - t2));
            }
        }
        path.push_back(by.back());
        until.push_back(0.f);
        for (size_t i = 1; i < path.size(); ++i) until.push_back(until.back() + (path[i] - path[i - 1]).length());
        gone = 0.f, going = std::max(going, 0.25f), crouched = -1.f, afloat = true, tuck = 0.f, dip = -1.f;
        way.clear();
        for (Foot& f : feet) f.down = false, f.t = 1.f;
    }
    [[nodiscard]] Vector3 along(float s) const {
        const size_t i = std::clamp<size_t>(static_cast<size_t>(std::upper_bound(until.begin(), until.end(), s) - until.begin()), 1, until.size() - 1);
        return mix(path[i - 1], path[i], saturate((s - until[i - 1]) / std::max(until[i] - until[i - 1], 1e-6f)));
    }

    void decide(float dt) {
        if (left > 0.f) left -= dt;
        while (left <= 0.f && way.empty() && !afloat && crouched < 0.f && !tasks.empty()) {
            const Task t = tasks.front();
            tasks.pop_front();
            begin(t);
        }
        if (left <= 0.f && tasks.empty()) doing = Act::Stand;
        if (crouched >= 0.f && (crouched += dt) > 0.20f) leap();
        // From one swim straight into the next.
        if (afloat && !lands && gone >= until.back() - 1e-4f && !tasks.empty() && tasks.front().kind == Task::Swim) {
            const Task t = tasks.front();
            tasks.pop_front();
            const float was = tuck;
            begin(t);
            leap();
            tuck = was;
        }
    }

    void walk(float dt) {
        const Vector3 z = ahead();
        const float under = ramp(40.f, 85.f, depth(at.y));// 0 dry, 1 when the water closes over it
        float wanted = 0.f;
        if (!way.empty()) {
            Vector3 to = way.front() - at;
            to.y = 0.f;
            const float far = to.length();
            const bool last = way.size() == 1;
            if (far < (last ? 3.f : 16.f) * mm) {
                way.erase(way.begin());
            } else {
                const float off = angleTo(face, std::atan2(to.x, to.z));
                face += std::clamp(off * 9.f, -6.5f, 6.5f) * dt;
                wanted = pace * mix(1.f, 0.55f, under) * ramp(1.3f, 0.25f, std::abs(off));
                if (last) wanted = std::min(wanted, 0.03f + 4.f * far);
            }
        }
        going += (wanted - going) * std::min(1.f, 11.f * dt);
        if (under < 0.5f || going > 0.02f) hold = {};
        if (way.empty() && going < 0.004f) going = 0.f;
        at += z * (going * dt);

        // Each foot stands for as long as the body takes to pass over it.
        const float stride = mix(40.f, 70.f, ramp(0.05f, 0.25f, going / (mm * 1000.f))) * mm;
        if (going > 0.012f) {
            const float before = gait, period = stride / going, swing = std::clamp(0.34f * period, 0.07f, 0.16f);
            gait += dt / period;
            for (int f = 0; f < 2; ++f) {
                const float turnOf = 0.5f * static_cast<float>(f);
                // In its turn, or sooner when the body has turned away from it.
                Vector3 behind = feet[static_cast<size_t>(f)].at - belongs(f, at);
                behind.y = 0.f;
                const bool strained = feet[0].down && feet[1].down && behind.length() > 0.5f * stride + 5.f * mm;
                if (strained) gait = std::floor(gait) + turnOf;
                if (strained || std::floor(gait - turnOf) > std::floor(before - turnOf)) {
                    const Vector3 lands0 = at + z * (going * (swing + 0.5f * std::max(period - swing, 0.f)) - 7.f * mm);// under its weight
                    step(f, belongs(f, lands0), swing, 9.f);
                    swung = f;
                }
            }
        } else {
            // It gathers its feet under it.
            const int f = 1 - swung;
            const bool both = feet[0].down && feet[1].down;
            if (both && under > 0.5f && (grip -= dt) < 0.f) {
                // It is all but torn off the ground, and takes hold anew.
                grip = dice.nextFloat(0.30f, 1.1f);
                hold[static_cast<size_t>(f)] = Vector3(dice.nextFloat(-1.f, 1.f), 0.f, dice.nextFloat(-1.f, 1.f)) * (6.f * mm);
                step(f, belongs(f, at + hold[static_cast<size_t>(f)]), 0.11f, 7.f);
                swung = f;
            } else if (both) {
                const Vector3 home = belongs(f, at + hold[static_cast<size_t>(f)]);
                if ((home - feet[static_cast<size_t>(f)].at).length() > 5.f * mm) step(f, home, 0.12f, 6.f);
                swung = f;
            }
        }
        // As high as the ground under its feet, and a little with its slope.
        const Vector3 below = ground(at);
        const float high = 0.5f * below.y + 0.25f * (belongs(0, at).y + belongs(1, at).y);
        fall += (22.f * 22.f * (high - at.y) - 2.f * 0.95f * 22.f * fall) * dt;
        at.y += fall * dt;
        lean += (unit(mix({0.f, 1.f, 0.f}, normal(below, 22.f * mm), 0.45f)) - lean) * std::min(1.f, 9.f * dt);
        const Vector3 up = unit(lean);
        turn0 = facing(z - up * z.dot(up), up);

        aim = {};
        aim[HeadYaw] = yaw * (going > 0.02f ? 0.35f : 1.f), aim[HeadPitch] = nod, aim[HeadRoll] = tilt * (1.f - under);
        if (going > 0.02f) {
            // Its head waits while the body comes up under it, then is ahead again.
            const float t = 2.f * gait - std::floor(2.f * gait), hold = 0.62f, reach = 0.5f * hold * 0.5f * stride / mm;
            aim[HeadOut] = t < hold ? mix(reach, -reach, t / hold) : mix(-reach, reach, ramp(hold, 1.f, t));
            aim[Crouch] = 2.f + 1.6f * std::cos(4.f * PI * gait);
            aim[Pitch] = -0.10f;
        }
        // Under water it floats like a cork. It bends low into the stream, turns over what lies there with its bill, and looks
        // up between.
        const bool peers = doing == Act::Peer;
        float down = 0.f, jab = 0.f;
        if (under > 0.f && going < 0.02f) {
            if ((search -= dt) < -0.55f) search = dice.nextFloat(1.1f, 2.4f), probe = 0.f, toss = dice.nextFloat() < 0.5f ? -1.f : 1.f;
            down = search > 0.f ? 1.f : 0.f;
            probe += dt * down;
            jab = down * std::pow(std::max(0.f, std::sin(2.f * PI * 1.5f * probe)), 6.f);
        } else {
            search = 0.35f, probe = 0.f;
        }
        aim[Pitch] = mix(aim[Pitch], -0.60f - 0.10f * down, under), aim[Crouch] += (9.f + 3.f * down + 3.f * jab) * under, aim[TailUp] = -0.10f * under;
        aim[HeadPitch] = mix(aim[HeadPitch], mix(aim[HeadPitch] - 0.32f, -0.80f - 0.22f * jab, down), under), aim[HeadOut] += (3.f + 7.f * jab) * down * under;
        aim[HeadYaw] = mix(aim[HeadYaw], 0.35f * yaw + 0.55f * toss * jab, down * under);
        if (peers && under < 1.f) {
            peck += dt;
            const float dab = std::pow(std::max(0.f, std::sin(2.f * PI * 0.55f * peck)), 12.f);
            const auto to = [&](Measure m, float v) { aim[m] = mix(v, aim[m], under); };
            to(Pitch, -0.78f), to(Crouch, 9.f + 3.f * dab), to(HeadPitch, -0.95f - 0.25f * dab), to(HeadOut, 4.f + 7.f * dab), to(HeadYaw, 0.7f * yaw), to(HeadRoll, 0.f), to(TailUp, -0.42f);
        }
        // The upstroke is what presses it down; after it, it rises. The stream pulls now more, now less, and the more it does
        // the harder the wings work.
        tug += dt;
        const float pull = 0.5f + 0.30f * std::sin(2.9f * tug) + 0.20f * std::sin(7.3f * tug + 1.f), side = 0.6f * std::sin(3.7f * tug + 0.5f) + 0.4f * std::sin(8.9f * tug);
        stroke += mix(2.1f, 3.3f, pull) * dt * under;
        beat = mix(0.55f, 0.85f, pull) * under;
        const float rises = std::sin(2.f * PI * stroke);
        aim[Open] = mix(0.42f, 0.62f, pull) * under;
        aim[Crouch] -= (2.6f * rises + 5.f * pull - 2.5f) * under, aim[Pitch] += (0.050f * rises + 0.07f * (pull - 0.5f)) * under;
        aim[Sway] = 4.f * side * under, aim[Roll] = -0.10f * side * under;
        if (crouched >= 0.f) aim[Crouch] = 20.f, aim[Pitch] = -0.40f, aim[HeadPitch] = -0.45f, aim[HeadYaw] = 0.f, aim[HeadRoll] = 0.f, aim[Open] = 0.10f;
        tuck = 0.f, bank *= std::max(0.f, 1.f - 8.f * dt);
        // the bob: down fast, up a little slower, the tail with it
        if (dip >= 0.f) {
            const float t = dip / 0.34f, d = std::pow(std::sin(PI * std::pow(saturate(t), 0.75f)), 1.6f);
            aim[Crouch] += 17.f * d, aim[Pitch] += 0.05f * d, aim[TailUp] += 0.30f * d;
        }
    }

    void swim(float dt) {
        const float whole = until.back(), remains = whole - gone;
        // The stroke drives it on; between strokes it slows.
        const float drive = 0.5f + 0.5f * std::sin(2.f * PI * stroke);
        float wanted = pace * mix(0.80f, 1.16f, drive);
        if (lands) wanted = std::min(wanted, 0.10f + 2.6f * remains);
        else if (tasks.empty()) wanted = std::min(wanted, 0.02f + 3.f * remains);
        going += (wanted - going) * std::min(1.f, 6.f * dt);
        gone = std::min(whole, gone + going * dt);
        const float e = 24.f * mm;
        const Vector3 c = along(gone), way0 = along(std::min(whole, gone + e)) - along(std::max(0.f, gone - e));
        const bool wet = depth(c.y) > 0.f;
        // Level for the landing.
        const float land = lands ? ramp(160.f, 35.f, remains / mm) : 0.f;
        Vector3 d = unit(way0, ahead());
        d.y = mix(d.y - (wet ? 0.12f : 0.f), 0.f, land);
        d = unit(d);
        const float to = std::hypot(d.x, d.z) > 0.12f ? std::atan2(d.x, d.z) : face, off = angleTo(face, to), rate = std::clamp(off * 12.f, -7.f, 7.f);
        face += rate * dt;
        bank += (std::clamp(-0.16f * rate, -0.65f, 0.65f) * (1.f - land) - bank) * std::min(1.f, 7.f * dt);
        const float climb = std::asin(std::clamp(d.y, -0.95f, 0.95f));
        const Quaternion wantedTurn = turned({0.f, 1.f, 0.f}, face) * pitched(climb) * turned({0.f, 0.f, 1.f}, bank);
        turn0 = between(turn0, wantedTurn, std::min(1.f, 13.f * dt));
        at = c - turn0 * (kCentre * mm);
        fall = 0.f, lean = turn0 * Vector3(0.f, 1.f, 0.f);

        aim = {};
        aim[Pitch] = -0.42f * (1.f - land);// flat along its way
        aim[HeadPitch] = 0.10f * (1.f - land), aim[HeadYaw] = std::clamp(0.30f * rate, -0.5f, 0.5f), aim[HeadOut] = 11.f * (1.f - land);
        aim[TailUp] = -0.42f * (1.f - land);
        aim[Open] = wet ? mix(0.92f, 0.35f, land) : 0.30f;
        beat = wet ? mix(1.f, 0.35f, land) : 0.5f;
        stroke += dt * mix(2.7f, 2.0f, land);
        tuck += ((1.f - land) - tuck) * std::min(1.f, (land > 0.f ? 14.f : 9.f) * dt);
        // The feet trail, and before it lands they reach for the ground.
        for (int f = 0; f < 2; ++f) {
            Foot& s = feet[static_cast<size_t>(f)];
            const float kick = 5.f * std::sin(2.f * PI * (0.5f * stroke + 0.5f * static_cast<float>(f)));
            const Vector3 trails = out({sideOf(f) * 8.f, 31.f + kick, -43.f});
            const Vector3 stands = belongs(f, at + turn0 * Vector3(0.f, 0.f, 0.f));
            const float gather = lands ? land : 0.f, ease = std::min(1.f, 15.f * dt);
            const Vector3 aimAt = mix(trails, mix(out({sideOf(f) * 12.5f, 8.f, 10.f}), stands, ramp(0.6f, 1.f, gather)), gather);
            s.at += turn0 * Vector3(0.f, 0.f, 1.f) * (going * dt);// with the body, and then to where it should be
            s.at += (aimAt - s.at) * ease;
            s.at.y = std::max(s.at.y, ground(s.at).y);
            s.up = turn0 * Vector3(0.f, 1.f, 0.f);
            s.turn = between(s.turn, gather > 0.25f ? flat(f, normal(stands, 5.f * mm)) : turn0 * turned({1.f, 0.f, 0.f}, 2.25f), ease);
            s.down = false, s.t = 1.f;
        }
        if (lands && remains < 0.6f * mm) {
            afloat = false;
            at = out({0.f, 0.f, 0.f});
            for (int f = 0; f < 2; ++f) step(f, belongs(f, at), 0.07f, 0.f);
            going *= 0.3f, gait = 0.f;
            rests = 0.35f, dips = 2.f;
        }
    }

    void fidget(float dt) {
        time += dt;
        if ((glance -= dt) < 0.f) {
            glance = dice.nextFloat(0.5f, 2.1f);
            const bool far = dice.nextFloat() < 0.35f;
            yaw = dice.nextFloat(-1.f, 1.f) * (far ? 1.15f : 0.55f), nod = dice.nextFloat(-0.22f, 0.12f), tilt = dice.nextFloat(-0.16f, 0.16f);
        }
        if ((blink -= dt) < -kBlink) blink = dice.nextFloat() < 0.2f ? 0.12f : dice.nextFloat(1.1f, 3.6f);
        const bool may = !afloat && crouched < 0.f && going < 0.02f && doing == Act::Stand && depth(at.y) < 40.f;
        if (dip >= 0.f) {
            if ((dip += dt) > 0.34f) dip = -1.f;
        } else if (may && (rests -= dt) < 0.f) {
            dip = 0.f;
            if (blink > 0.1f && dice.nextFloat() < 0.5f) blink = 0.08f;// it often blinks with it
            dips -= 1.f;
            rests = dice.nextFloat(0.50f, 0.85f);
            if (dips < 0.5f) dips = std::floor(dice.nextFloat(2.f, 5.99f)), rests = dice.nextFloat(1.4f, 3.2f);
        }
    }

    void spring(float dt) {
        for (size_t i = 0; i < now.size(); ++i) {
            const float quick = (i == Crouch || i == TailUp) && dip >= 0.f ? 55.f : kQuick[i];
            speed[i] += (quick * quick * (aim[i] - now[i]) - 2.f * 0.9f * quick * speed[i]) * dt;
            now[i] += speed[i] * dt;
        }
    }

    // ---------------------------------------------------------------- the pose

    void set(int joint, const Vector3& p, const Quaternion& q) { place[static_cast<size_t>(joint)] = p, turn[static_cast<size_t>(joint)] = q; }
    [[nodiscard]] const Vector3& still(int joint) const { return rest[static_cast<size_t>(joint)]; }

    // Two bones from `root` that end at `end`, bent toward `pole`. Returns where they end.
    Vector3 limb(int upper, int lower, int last, const Vector3& root, Vector3 end, const Vector3& pole) {
        const Vector3 a = still(upper), b = still(lower), c = still(last);
        const float la = (b - a).length(), lb = (c - b).length();
        Vector3 to = end - root;
        const float d = std::clamp(to.length(), std::abs(la - lb) + 2.f, 0.995f * (la + lb));
        to = unit(to);
        end = root + to * d;
        const float x = (d * d + la * la - lb * lb) / (2.f * d), y = std::sqrt(std::max(la * la - x * x, 0.f));
        const Vector3 side = unit(pole - to * pole.dot(to)), joint = root + to * x + side * y;
        const Vector3 straight = unit(c - a), sideRest = unit(b - (a + straight * straight.dot(b - a)));
        set(upper, root, facing(joint - root, side) * inverse(facing(b - a, sideRest)));
        set(lower, joint, facing(end - joint, side) * inverse(facing(c - b, sideRest)));
        return end;
    }

    // The left wing's bones in the trunk's rest frame: `open` 0 folded, 1 out; `spread` 0 with the hand swept back, 1 straight
    // out; `raise` its angle over the horizontal, `twist` its leading edge up.
    [[nodiscard]] std::array<Frame, Rig::arms + Rig::quills> wing(float open, float spread, float raise, float twist) const {
        const Vector3 shoulder{12.f, 75.2f, 6.2f};
        const Vector3 span{std::cos(raise), std::sin(raise), 0.f}, over{-std::sin(raise), std::cos(raise), 0.f};
        const Vector3 fore = Vector3(0.f, 0.f, std::cos(twist)) + over * std::sin(twist), up = cross(fore, span);
        const auto in = [&](float s, float b) { return shoulder + span * s - fore * b; };
        const auto way = [&](float a) { return span * std::sin(a) - fore * std::cos(a); };
        const Vector3 elbow = in(mix(13.f, 17.f, spread), mix(11.f, 7.f, spread)), wrist = in(mix(27.f, 40.f, spread), mix(-7.f, -3.f, spread)), hand = in(mix(43.f, 60.f, spread), mix(4.f, 2.f, spread));
        std::array<Frame, Rig::arms + Rig::quills> it;
        const auto lie = [&](size_t i, const Vector3& base, const Vector3& along0) {
            const Rig::Lie& l = body.rig.wing[i];
            const float t = ramp(0.f, 1.f, open);
            it[i].at = mix(still(Rig::WingLeft + static_cast<int>(i)), base, t);
            it[i].turn = between(Quaternion(), facing(along0, up) * inverse(facing(l.along, l.up)), t);
        };
        lie(0, shoulder, elbow - shoulder), lie(1, elbow, wrist - elbow), lie(2, wrist, hand - wrist);
        size_t i = Rig::arms;
        for (int k = 0; k < Rig::primaries; ++k, ++i) {
            const float t = static_cast<float>(k) / (Rig::primaries - 1);
            lie(i, mix(hand, wrist, t) + up * (0.12f * static_cast<float>(k) - 0.6f), way(mix(mix(0.95f, 1.30f, spread), mix(0.20f, 0.42f, spread), t)));
        }
        for (int k = 0; k < Rig::secondaries; ++k, ++i) {
            const float t = (static_cast<float>(k) + 0.6f) / Rig::secondaries;
            lie(i, mix(wrist, elbow, t) + up * (0.6f + 0.10f * static_cast<float>(k)), way(mix(mix(0.15f, 0.34f, spread), mix(-0.04f, 0.04f, spread), t)));
        }
        for (int k = 0; k < Rig::tertials; ++k, ++i) lie(i, mix(elbow, shoulder, 0.22f + 0.26f * static_cast<float>(k)) + up * (1.3f + 0.1f * static_cast<float>(k)), way(-0.04f - 0.05f * static_cast<float>(k)));
        for (int k = 0; k < Rig::coverts; ++k, ++i) {
            const float t = static_cast<float>(k) / (Rig::coverts - 1), a = mix(mix(0.55f, 0.85f, spread), 0.f, std::pow(t, 0.6f));
            const Vector3 base = t < 0.4f ? mix(mix(wrist, hand, 0.55f), wrist, t / 0.4f) : mix(wrist, elbow, (t - 0.4f) / 0.6f);
            lie(i, base + up * (1.7f + 0.05f * static_cast<float>(k)) + way(a) * 4.f, way(a));
        }
        return it;
    }

    void solve() {
        const Vector3 hip = still(Rig::Trunk);
        const Quaternion trunk = turned({0.f, 0.f, 1.f}, now[Roll]) * pitched(now[Pitch]);
        const Vector3 seat = hip + Vector3(now[Sway], -now[Crouch], 0.f);
        const auto on = [&](const Vector3& p) { return seat + trunk * (p - hip); };
        set(Rig::Trunk, seat, trunk);

        // The neck gives the head's turn to the body little by little, all about its root.
        const Quaternion gaze = turned({0.f, 1.f, 0.f}, now[HeadYaw]) * pitched(now[HeadPitch]) * turned({0.f, 0.f, 1.f}, now[HeadRoll]);
        const Vector3 root = on(still(Rig::Neck)), reach = Vector3(0.f, 0.f, now[HeadOut]);
        for (int i = 1; i <= 4; ++i) {
            const float t = 0.25f * static_cast<float>(i);
            set(Rig::Neck + i - 1, root + reach * t, between(trunk, gaze, t));
        }
        // Shut fast, a moment so, and open again more slowly.
        const float shut = blink < 0.f ? ramp(0.f, 0.055f, -blink) * ramp(kBlink, 0.085f, -blink) : 0.f;
        for (const int lid : {Rig::UpperLidLeft, Rig::LowerLidLeft, Rig::UpperLidRight, Rig::LowerLidRight}) {
            const float side = lid < Rig::UpperLidRight ? 1.f : -1.f, way = (lid - Rig::UpperLidLeft) % 2 == 0 ? Rig::upperShuts : -Rig::lowerShuts;
            const Vector3 axis{body.rig.lid.x, side * body.rig.lid.y, side * body.rig.lid.z};
            set(lid, place[Rig::Head] + gaze * (still(lid) - still(Rig::Head)), gaze * turned(axis, way * shut));
        }
        set(Rig::Tail, on(still(Rig::Tail)), trunk * pitched(-now[TailUp]));

        for (int f = 0; f < 2; ++f) {
            const float side = sideOf(f);
            const int leg = f == 0 ? Rig::TibiaLeft : Rig::TibiaRight;
            const Foot& s = feet[static_cast<size_t>(f)];
            const Vector3 sole{side * 14.f, 0.f, 1.f}, knee = on(still(leg)), foot = in(s.at);
            const Quaternion level0 = inverse(turn0) * s.turn;
            Vector3 ankle;
            Quaternion q;
            // The heel comes up when the leg would not reach, and while it swings.
            const float swing = s.down || afloat ? 0.f : 0.55f * std::min(1.f, s.lift / 9.f) * std::sin(PI * s.t);
            float lift = swing;
            const Vector3 ball = still(leg + 3) - Vector3(0.f, 1.f, 0.f);
            for (;; lift += 0.07f) {
                q = level0 * pitched(-lift);
                ankle = foot + level0 * (ball - sole) + q * (still(leg + 2) - ball);
                if ((ankle - knee).length() < 47.f || lift > 1.2f || afloat) break;
            }
            set(leg + 2, limb(leg, leg + 1, leg + 2, knee, ankle, trunk * Vector3(side * 0.15f, -0.15f, -1.f)), q);
            const float curl = swing + 0.9f * tuck;
            const Quaternion toes = curl > 0.01f ? q * turned({1.f, 0.f, 0.f}, curl) : level0;
            set(leg + 3, place[static_cast<size_t>(leg + 2)] + q * (still(leg + 3) - still(leg + 2)), s.down ? level0 : toes);
        }

        // Down with the wing wide and its leading edge low, up with the hand folded back.
        const float a = 2.f * PI * stroke, open = saturate(now[Open]), down = 0.5f + 0.5f * std::sin(a);
        const float raise = mix(0.12f, 0.08f + 0.62f * std::cos(a), beat), twist = -0.42f * std::sin(a) * beat, spread = mix(0.10f, mix(0.f, 0.46f, down), beat);// half folded, as they swim
        const auto bones0 = wing(open, spread, raise, twist);
        for (size_t i = 0; i < bones0.size(); ++i) {
            const Frame& w = bones0[i];
            set(Rig::WingLeft + static_cast<int>(i), on(w.at), trunk * w.turn);
            set(Rig::WingRight + static_cast<int>(i), on({-w.at.x, w.at.y, w.at.z}), trunk * Quaternion(w.turn.x, -w.turn.y, -w.turn.z, w.turn.w));
        }
    }

    void write() {
        for (size_t i = 0; i < bones.size(); ++i) {
            bones[i]->position.copy(out(place[i]));
            bones[i]->quaternion.copy(turn0 * turn[i]);
        }
    }

    void update(float dt) {
        // In short steps, so that it moves alike at any rate of frames.
        const int steps = std::clamp(static_cast<int>(std::ceil(dt / 0.004f)), 1, 80);
        const float h = std::min(dt, 0.3f) / static_cast<float>(steps);
        for (int i = 0; i < steps; ++i) {
            decide(h);
            fidget(h);
            if (afloat) swim(h);
            else walk(h), carry(h);
            spring(h);
        }
        // The air it takes down with it lies as a skin about its feathers, and under water that is a mirror.
        const float wet = depth(out(place[Rig::Trunk]).y) > 0.f ? 1.f : 0.f;
        silver += (wet - silver) * (1.f - std::exp(-9.f * dt));
        solve();
        write();
        shine();
    }

    void shine() {
        MeshPhysicalMaterial& m = *body.feather;
        m.roughness = mix(DipperBody::dry, 0.42f, silver);
        m.specularIntensity = mix(0.999f, 4.5f, silver);// never just 1, for which OpenGL would leave it out of the program
        m.envMapIntensity = mix(1.f, 0.20f, silver);// a mirror of the wood and the bed, not of an open sky
        m.color.setScalar(mix(1.f, 0.82f, silver));// what the mirror sends back never gets to the feathers
    }

    void put(const Vector3& p, const Vector3& heading) {
        at = ground(p);
        face = std::atan2(heading.x, heading.z);
        lean = unit(mix({0.f, 1.f, 0.f}, normal(at, 22.f * mm), 0.45f));
        const Vector3 z = ahead();
        turn0 = facing(z - lean * z.dot(lean), lean);
        at.y = 0.5f * at.y + 0.25f * (belongs(0, at).y + belongs(1, at).y);
        for (int f = 0; f < 2; ++f) {
            Foot s;
            s.at = s.from = s.to = belongs(f, at);
            s.up = s.upFrom = s.upTo = normal(s.at, 5.f * mm);
            s.turn = s.turnFrom = s.turnTo = flat(f, s.up);
            feet[static_cast<size_t>(f)] = s;
        }
        now = speed = aim = {}, hold = {}, silver = 0.f;
        shine();
        going = gait = fall = bank = tuck = beat = 0.f, afloat = false, crouched = -1.f, dip = -1.f;
        solve();
        write();
    }
};

Dipper::Dipper(const DipperParams& params, Solid solid): pimpl_(std::make_unique<Impl>(params, std::move(solid))) {

    auto& d = *pimpl_;
    std::vector<Matrix4> inverses;
    for (const auto& r : d.body.rig.rest) {
        auto bone = Bone::create();
        inverses.push_back(Matrix4().makeTranslation(-r.x, -r.y, -r.z));
        d.bones.push_back(bone);
        add(bone);
    }
    const auto skeleton = Skeleton::create(d.bones, inverses);
    for (const auto& [geometry, material] : {std::pair{d.body.skin, d.body.feather}, std::pair{d.body.plumage, d.body.feather}, std::pair{d.body.bare, d.body.horn}, std::pair{d.body.eyes, d.body.eye}}) {
        auto mesh = SkinnedMesh::create(geometry, material);
        // Its bones say where it is, whatever it hangs under.
        mesh->bind(skeleton, Matrix4());
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->frustumCulled = false;
        add(mesh);
    }
    place({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f});
}

Dipper::~Dipper() = default;

void Dipper::water(const std::optional<float>& level) { pimpl_->level = level; }

void Dipper::place(const Vector3& at, const Vector3& heading) {

    clear();
    pimpl_->put(at, heading);
}

Dipper& Dipper::act(Act what, float seconds) {

    Impl::Task t;
    t.act = what, t.seconds = seconds;
    pimpl_->tasks.push_back(t);
    return *this;
}

Dipper& Dipper::walk(const std::vector<Vector3>& way, float pace) {

    if (way.empty()) return *this;
    Impl::Task t;
    t.kind = Impl::Task::Walk, t.way = way, t.pace = pace;
    pimpl_->tasks.push_back(t);
    return *this;
}

Dipper& Dipper::swim(const std::vector<Vector3>& way, bool lands, float pace) {

    if (way.empty()) return *this;
    Impl::Task t;
    t.kind = Impl::Task::Swim, t.way = way, t.lands = lands, t.pace = pace;
    pimpl_->tasks.push_back(t);
    return *this;
}

void Dipper::clear() {

    auto& d = *pimpl_;
    d.tasks.clear();
    d.way.clear();
    d.left = 0.f;
}

bool Dipper::busy() const {

    const auto& d = *pimpl_;
    return !d.tasks.empty() || d.left > 0.f || !d.way.empty() || d.crouched >= 0.f || (d.afloat && (d.lands || d.gone < d.until.back()));
}

void Dipper::bob() {

    if (!pimpl_->afloat && pimpl_->dip < 0.f) pimpl_->dip = 0.f;
}

void Dipper::update(float dt) {

    if (dt > 0.f) pimpl_->update(dt);
}

Vector3 Dipper::joint(int bone) const { return pimpl_->bones.at(static_cast<size_t>(bone))->position; }

Vector3 Dipper::sole(int foot) const { return pimpl_->feet.at(static_cast<size_t>(foot)).at; }

bool Dipper::planted(int foot) const { return pimpl_->feet.at(static_cast<size_t>(foot)).down; }

bool Dipper::swimming() const { return pimpl_->afloat; }

const DipperBody& Dipper::body() const { return pimpl_->body; }
