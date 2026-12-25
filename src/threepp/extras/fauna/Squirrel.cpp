#include "threepp/extras/fauna/Squirrel.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <deque>

using namespace threepp;
using namespace threepp::fauna;

// Postures are in millimetres of a squirrel 200 long and in degrees, in the frame of the place it stands on: the middle
// between the balls of its hind feet, z the way it faces, y off the surface, x to its left.

namespace {

    using Rig = SquirrelRig;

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

    enum Measure {
        PelvisY,
        PelvisZ,
        PelvisPitch,// the way to the chest over the surface; so are the bends, each on top of the one behind it
        LoinPitch,
        BackPitch,
        ChestPitch,
        HeadPitch,// over the surface, not over the neck: it holds its head still while the body moves
        HeadYaw,
        HeadRoll,
        Hold, // 0 hands on the ground, 1 off it
        Raise,// 0 folded before the breast, 1 at the mouth
        HandX,
        HandZ,
        FootX,
        Ears,// 1 pricked, 0 laid back
        TailYaw,
        Tail0,// which way each of its bones points: 0 straight back, 90 up, more forward over the back
        measures = Tail0 + Rig::tail
    };
    using Posture = std::array<float, measures>;

    // clang-format off
    //                         py    pz    pp    loin  back  chst  hp    hy hr  hold raise hx   hz    fx   ear  ty  tail
    constexpr Posture kStand {{55.f,-28.f,  4.f,  4.f, -2.f,  8.f,  4.f, 0, 0,  0.f, 0.f, 18.f,68.f, 22.f, 1.f, 0,   4.f,  2.f,  6.f, 16.f, 30.f, 42.f, 46.f, 40.f, 26.f, 10.f}};
    constexpr Posture kSit   {{33.f,-23.f, 66.f,  4.f, -6.f,-18.f, -2.f, 0, 0,  1.f, 0.1f,18.f,60.f, 24.f, 1.f, 0,  14.f, 58.f, 92.f,108.f,112.f,104.f, 82.f, 50.f, 20.f, -2.f}};
    constexpr Posture kEat   {{33.f,-23.f, 66.f,  2.f,-12.f,-26.f,-10.f, 0, 0,  1.f, 1.f, 18.f,60.f, 24.f, 1.f, 0,  14.f, 58.f, 94.f,112.f,116.f,106.f, 82.f, 48.f, 16.f, -6.f}};
    constexpr Posture kRise  {{42.f,-19.f, 76.f,  8.f,  0.f, -8.f,  4.f, 0, 0,  1.f, 0.f, 18.f,60.f, 23.f, 1.f, 0, -14.f, -6.f,  0.f,  6.f, 14.f, 22.f, 26.f, 22.f, 10.f, -2.f}};
    constexpr Posture kForage{{56.f,-28.f, -4.f, -6.f,-14.f, -6.f,-42.f, 0, 0,  0.f, 0.f, 19.f,60.f, 22.f,.8f, 0,  14.f, 20.f, 32.f, 50.f, 62.f, 60.f, 46.f, 24.f,  4.f, -8.f}};
    constexpr Posture kDig   {{54.f,-26.f,  2.f, -6.f,-10.f, -4.f,-52.f, 0, 0,  0.f, 0.f, 18.f,62.f, 22.f,.8f, 0,  14.f, 22.f, 38.f, 58.f, 70.f, 66.f, 48.f, 24.f,  4.f, -8.f}};
    constexpr Posture kCling {{38.f,-32.f,  0.f,  2.f, -2.f,  6.f, 14.f, 0, 0,  0.f, 0.f, 31.f,82.f, 32.f, 1.f, 0,   0.f, -2.f,  0.f,  2.f,  4.f,  4.f,  4.f,  4.f,  2.f,  0.f}};

    // One hop, from where the hind feet land to where they land again. The hands come down at kReach and leave at kLeave,
    // the feet leave at kPush.
    constexpr float kPush = 0.32f, kReach = 0.53f, kLeave = 0.84f;
    struct Key { float at, y, z, pitch, loin, back, chest; };
    constexpr std::array<Key, 7> kHop{{
        {0.00f, 50.f,-24.f, 34.f,-20.f,-30.f,-12.f},
        {0.16f, 48.f,-26.f, 34.f, -4.f,-14.f,  2.f},
        {0.32f, 62.f,-22.f, 20.f,  4.f, -2.f,  6.f},
        {0.44f, 76.f,-22.f,  4.f,  2.f,  0.f,  2.f},
        {0.56f, 80.f,-24.f,-12.f, -4.f, -4.f,  4.f},
        {0.72f, 80.f,-22.f,-10.f,-18.f,-18.f,  0.f},
        {0.88f, 64.f,-20.f, 18.f,-26.f,-32.f,-10.f}}};
    // clang-format on

    Key hopping(float u) {
        const size_t n = kHop.size();
        size_t i = 0;
        while (i + 1 < n && kHop[i + 1].at <= u) ++i;
        const Key &a = kHop[(i + n - 1) % n], &b = kHop[i], &c = kHop[(i + 1) % n], &d = kHop[(i + 2) % n];
        const float next = i + 1 < n ? c.at : 1.f, t = (u - b.at) / (next - b.at);
        const auto curve = [&](float p, float q, float r, float s) {
            return q + 0.5f * t * (r - p + t * (2.f * p - 5.f * q + 4.f * r - s + t * (3.f * (q - r) + s - p)));
        };
        return {u, curve(a.y, b.y, c.y, d.y), curve(a.z, b.z, c.z, d.z), curve(a.pitch, b.pitch, c.pitch, d.pitch), curve(a.loin, b.loin, c.loin, d.loin), curve(a.back, b.back, c.back, d.back), curve(a.chest, b.chest, c.chest, d.chest)};
    }

    // Where it stands: the middle between its hind feet, and which way is ahead and up.
    struct Station {
        Vector3 at;
        Quaternion turn;
        [[nodiscard]] Vector3 up() const { return turn * Vector3(0.f, 1.f, 0.f); }
        [[nodiscard]] Vector3 ahead() const { return turn * Vector3(0.f, 0.f, 1.f); }
    };

    struct Sole {
        Vector3 at, from, to;// of the palm, or the ball of the foot, on the surface
        Vector3 up{0.f, 1.f, 0.f}, upTo{0.f, 1.f, 0.f};
        float t = 1.f, time = 0.1f, lift = 0.f;
        bool down = true;
    };

    struct Task {
        std::optional<Squirrel::Act> act;
        float seconds = 0.f;
        Vector3 to;
        float stride = 0.f;
        bool last = false;
    };

    // A hazelnut with its pale foot, 17 mm long, its axis up y.
    std::shared_ptr<BufferGeometry> hazelnut(float scale) {
        constexpr int rings = 20, sides = 28;
        std::vector<float> p, c;
        std::vector<unsigned int> index;
        for (int r = 0; r <= rings; ++r) {
            const float t = PI * static_cast<float>(r) / rings, point = std::pow(saturate(1.f - t / 0.5f), 2.f);
            for (int s = 0; s <= sides; ++s) {
                const float a = 2.f * PI * static_cast<float>(s) / sides;
                const float round = 7.4f * std::sin(t) * (1.f + 0.03f * std::cos(2.f * a)), y = 8.f * std::cos(t) + 1.6f * point;
                p.insert(p.end(), {round * std::cos(a) * scale, y * scale, round * std::sin(a) * scale});
                const float line = 0.82f + 0.18f * std::sin(17.f * a + 2.f * std::sin(5.f * a)), foot = ramp(2.15f, 2.3f, t);
                const Vector3 shell = mix(Vector3(0.24f, 0.085f, 0.026f) * line, Vector3(0.52f, 0.36f, 0.20f), foot);
                c.insert(c.end(), {shell.x, shell.y, shell.z});
                if (r < rings && s < sides) {
                    const auto i = static_cast<unsigned int>(r * (sides + 1) + s), j = i + sides + 1;
                    index.insert(index.end(), {i, i + 1, j, i + 1, j + 1, j});
                }
            }
        }
        auto g = BufferGeometry::create();
        g->setIndex(index);
        g->setAttribute("position", FloatBufferAttribute::create(p, 3));
        g->setAttribute("color", FloatBufferAttribute::create(c, 3));
        g->computeVertexNormals();
        return g;
    }

}// namespace

struct Squirrel::Impl {

    SquirrelBody body;
    Solid solid;
    math::Rng dice;
    float mm;// a millimetre of the usual squirrel
    std::array<Vector3, Rig::count> rest;// (mm)

    std::vector<std::shared_ptr<Bone>> bones;
    std::shared_ptr<LOD> lod;
    std::shared_ptr<Mesh> nut;

    std::array<Vector3, Rig::count> place;// of the joints (mm, in the station's frame) and how they are turned
    std::array<Quaternion, Rig::count> turn;

    Posture now = kStand, speed{}, aim = kStand;
    Station here, from, to;
    std::array<Sole, 4> soles;
    std::deque<Task> tasks;
    Act doing = Act::Stand;
    float left = 0.f;    // of what it does (s)
    float u = -1.f;      // of the hop, below zero between hops
    float period = 0.3f, rise = 0.f;
    float gather = 0.f, still = 0.f;// before the first hop of a run; between two runs
    int run = 0;                    // hops left of this run
    bool first = true;
    float time = 0.f, gait = 0.f;

    // small things
    float glance = 0.f, yaw = 0.f, nod = 0.f, tilt = 0.f;
    float blink = 2.f, twitch = 1.f, flick = 3.f, flicking = -1.f;
    float chew = 0.f, chewing = 1.2f, jaw = 0.f, roll = 0.f, rollTo = 0.f;
    std::array<float, 2> ears{};
    std::optional<Vector3> target;

    // digging
    bool raking = false;
    float stroke = 0.f, bout = 0.f, pause = 0.f;// strokes made; how many more; the wait before the next bout (s)
    float aside = 0.f, farther = 0.f;           // where this bout is, to the side and ahead (mm)
    std::array<Vector3, 2> lifted;              // where the hands were when it began

    std::array<Vector3, Rig::tail + 1> tail, tailSpeed;// the ends of its bones (m, in the object's frame)
    bool tailKnown = false;

    Impl(const SquirrelParams& p, Solid s)
        : body(makeSquirrel(p)), solid(s ? std::move(s) : Solid([](const Vector3& at) { return at.y; })), dice(p.seed * 31u + 5u), mm(p.length / 200.f) {
        for (size_t i = 0; i < rest.size(); ++i) rest[i] = body.rig.rest[i] * (1.f / mm);
    }

    // ---------------------------------------------------------------- the surface

    [[nodiscard]] Vector3 normal(const Vector3& p, float e) const {
        const float d = solid(p);
        return unit({solid(p + Vector3(e, 0.f, 0.f)) - d, solid(p + Vector3(0.f, e, 0.f)) - d, solid(p + Vector3(0.f, 0.f, e)) - d});
    }
    // Onto the surface from over it.
    [[nodiscard]] Vector3 onto(const Vector3& p, const Vector3& up) const {
        const float reach = 45.f * mm;
        Vector3 q = p + up * reach;
        float gone = 0.f;
        for (int i = 0; i < 14; ++i) {
            const float d = solid(q);
            if (std::abs(d) < 0.3f * mm) return q;
            gone += d;
            if (gone > 2.4f * reach) return p;// nothing there: over an edge
            q -= up * d;
        }
        return q;
    }
    // The nearest place to stand and the way it faces there.
    [[nodiscard]] Station settle(const Vector3& p, const Vector3& ahead) const {
        Station s;
        Vector3 q = p;
        for (int i = 0; i < 6; ++i) {
            const float d = solid(q);
            if (std::abs(d) < 0.3f * mm) break;
            q -= normal(q, 2.f * mm) * d;
        }
        // Smoothed over about the length of its feet, and even to both sides: one leaf on edge does not tip it over.
        const Vector3 over = q + normal(q, 4.f * mm) * (16.f * mm);
        const float e = 30.f * mm;
        const auto rises = [&](const Vector3& d) { return solid(over + d) - solid(over - d); };
        const Vector3 up = unit({rises({e, 0.f, 0.f}), rises({0.f, e, 0.f}), rises({0.f, 0.f, e})});
        s.at = q;
        s.turn = facing(ahead - up * ahead.dot(up), up);
        return s;
    }

    [[nodiscard]] Vector3 out(const Station& s, const Vector3& p) const { return s.at + s.turn * (p * mm); }
    [[nodiscard]] Vector3 in(const Station& s, const Vector3& p) const { return inverse(s.turn) * (p - s.at) * (1.f / mm); }

    // ---------------------------------------------------------------- feet

    static bool isHand(int f) { return f < 2; }
    static float sideOf(int f) { return f % 2 == 0 ? 1.f : -1.f; }

    // Where a foot belongs for a station and a posture.
    [[nodiscard]] Vector3 belongs(int f, const Station& s, const Posture& p) const {
        const Vector3 at = isHand(f) ? Vector3(sideOf(f) * p[HandX], 0.f, p[HandZ]) : Vector3(sideOf(f) * p[FootX], 0.f, 0.f);
        return onto(out(s, at), s.up());
    }
    void step(int f, const Vector3& where, const Vector3& up, float seconds, float lift) {
        Sole& s = soles[static_cast<size_t>(f)];
        s.from = s.at, s.to = where, s.upTo = up;
        s.t = 0.f, s.time = std::max(seconds, 0.02f), s.lift = lift, s.down = false;
    }
    // The hands rake back what lies before it by turns, in short bouts; between them it puts its nose into the hole.
    void rake(float dt) {
        constexpr float rate = 5.2f, far = 82.f, near = 34.f;// strokes of each hand in a second; how far ahead they begin and end (mm)
        const bool digs = doing == Act::Dig && left > 0.f && u < 0.f && still <= 0.f && !steep() && now[Hold] < 0.1f;
        if (digs && !raking) {
            pause -= dt;
            if (pause <= 0.f && soles[0].down && soles[1].down) {
                raking = true, stroke = 0.f, bout = static_cast<float>(dice.nextInt(4, 7));
                // Never where the last one was.
                aside = (aside > 0.f ? -1.f : 1.f) * dice.nextFloat(6.f, 17.f), farther = dice.nextFloat(0.f, 13.f);
                for (size_t f = 0; f < 2; ++f) lifted[f] = soles[f].at;
            }
        }
        if (!raking) return;
        stroke += rate * dt;
        const Vector3 up = here.up();
        for (int f = 0; f < 2; ++f) {
            Sole& s = soles[static_cast<size_t>(f)];
            const float ph = stroke + 0.5f * static_cast<float>(f), t = ph - std::floor(ph);
            // Forward through the air, then back through the leaves, and up at the end of it.
            const bool back = t > 0.5f;
            const float along = ramp(0.f, 1.f, back ? 2.f * t - 1.f : 2.f * t), z = back ? mix(far, near, along) : mix(near, far, along);
            const float y = back ? mix(3.f, -7.f, std::sin(PI * std::min(1.f, 1.4f * (2.f * t - 1.f)))) + 9.f * ramp(0.75f, 1.f, 2.f * t - 1.f) : 12.f - 9.f * along + 15.f * std::sin(2.f * PI * t);
            const Vector3 there = onto(out(here, {sideOf(f) * (back ? 14.f : 17.f) + aside, 0.f, z + farther}), up) + up * (y * mm);
            s.at = mix(lifted[static_cast<size_t>(f)], there, ramp(0.f, 0.4f, stroke));
            s.up = s.upTo = up;
            s.down = false;
            s.t = back ? 0.25f : 0.6f;// how far it is bent at the wrist
        }
        if (digs && stroke < bout) return;
        raking = false;
        pause = dice.nextFloat(0.5f, 1.1f);
        for (int f = 0; f < 2; ++f) step(f, belongs(f, here, now), up, 0.10f, 5.f * mm);
    }
    void carry(float dt) {
        for (size_t f = 0; f < soles.size(); ++f) {
            Sole& s = soles[f];
            if (s.t >= 1.f || (raking && f < 2)) continue;
            const float before = s.t;
            s.t = std::min(1.f, s.t + dt / s.time);
            const float t = ramp(0.f, 1.f, s.t), arc = 4.f * s.t * (1.f - s.t);
            s.up = unit(mix(s.up, s.upTo, (s.t - before) / std::max(1.f - before, 1e-4f)));
            s.at = mix(s.from, s.to, t) + s.up * (arc * s.lift);
            if (s.t >= 1.f) s.at = s.to, s.up = s.upTo, s.down = true;
        }
    }

    // ---------------------------------------------------------------- what it does

    static const Posture& posture(Act a) {
        switch (a) {
            case Act::Sit: return kSit;
            case Act::Eat: return kEat;
            case Act::Rise: return kRise;
            case Act::Forage: return kForage;
            case Act::Dig: return kDig;
            case Act::Cling: return kCling;
            default: return kStand;
        }
    }
    [[nodiscard]] bool steep() const { return here.up().y < 0.62f; }

    // How much room is left round its body at a station, held so high over it (mm, below zero for none).
    [[nodiscard]] float room(const Station& s, float high) const {
        float free = 1e9f;
        for (const float z : {-34.f, 26.f, 74.f, 112.f}) free = std::min(free, solid(out(s, {0.f, high, z})) / mm - 16.f);
        return free;
    }
    // Where it is on the way from one station to the next, `t` of the hop's time, that high. In a leap it turns along its way.
    [[nodiscard]] Station flight(float t, float high) const {
        const auto at = [&](float x) {
            const float air = saturate((x - 0.12f) / 0.86f);
            return mix(from.at, to.at, x) + unit(mix(from.up(), to.up(), x)) * (4.f * air * (1.f - air) * std::max(high - 26.f, 0.f) * mm);
        };
        Station s;
        s.at = at(t);
        s.turn = between(from.turn, to.turn, ramp(0.05f, 0.95f, t));
        const Vector3 way = at(std::min(t + 0.06f, 1.f)) - at(std::max(t - 0.06f, 0.f));
        const float slope = std::atan2(way.dot(s.up()), std::max(way.dot(s.ahead()), 1e-6f));
        const float much = 0.8f * ramp(0.f, 0.14f, t) * (1.f - ramp(0.84f, 1.f, t)) * ramp(0.5f, 0.95f, from.up().dot(to.up())) * ramp(0.f, 0.12f, (to.at - from.at).length() / (mm * 1000.f));
        const Vector3 hips{0.f, 50.f, -26.f}, held = out(s, hips);
        s.turn = s.turn * turned({1.f, 0.f, 0.f}, -std::clamp(slope, -1.1f, 1.1f) * much);
        s.at += held - out(s, hips);
        return s;
    }

    // The next hop toward the place asked for; false when it is there.
    bool hop() {
        while (!tasks.empty() && !tasks.front().act) {
            const Task& t = tasks.front();
            const Vector3 way = t.to - here.at;
            const float far = way.length();
            if (far < 0.045f * (mm * 1000.f)) {
                tasks.pop_front();
                continue;
            }
            const Vector3 up = here.up(), ahead = here.ahead();
            Vector3 flat = unit(way - up * way.dot(up), ahead);
            // A place on another surface, a trunk or a log, is hopped to straight.
            const bool change = std::abs(way.dot(up)) > 0.8f * far;
            float length = far / std::max(1.f, std::ceil(far / t.stride - 0.25f));
            const float bend = std::acos(std::clamp(flat.dot(ahead), -1.f, 1.f));
            const bool about = bend > 0.9f && !change;
            if (about) {// it throws itself round on the spot
                const float side = cross(ahead, flat).dot(up) >= 0.f ? 1.f : -1.f;
                flat = turned(up, side * std::min(bend, 1.8f)) * ahead;
                length = 0.02f * (mm * 1000.f);
            }
            from = here;
            // Where all of it has room to land, not with its rump in the notch between a log and the ground, and can get to:
            // high enough to clear what lies between. Where nothing is free, what is most so.
            // Where it stands now may be tight itself: that does not count against a way out.
            const float tight = std::min(room(from, 40.f), 0.f);
            float best = -1e9f;
            Station goal = from;
            for (const float k : {1.f, 0.8f, 1.25f, 0.6f, 1.5f, 1.75f}) {
                const bool there = !about && far < 1.35f * length * k;
                to = settle(there ? t.to : here.at + (change ? unit(way) : unit(mix(flat, unit(way), 0.5f))) * (length * k), change ? up : flat);
                const float lands = room(to, 40.f), low = std::max(0.087f * (to.at - from.at).length() / mm, about ? 24.f : 0.f);
                for (const float more : {0.f, 30.f, 70.f, 120.f, 180.f, 240.f}) {
                    float free = there && k == 1.f ? std::max(lands, 0.f) : lands;// it was sent there
                    for (int i = 1; i < 8 && free > best; ++i) {
                        const float s = static_cast<float>(i) / 8.f;
                        free = std::min(free, room(flight(s, low + more), 58.f) - 1.3f * (1.f - s) * tight);
                    }
                    if (free > best + 2.f) best = free, goal = to, rise = low + more;
                    if (free >= 0.f) break;
                }
                if (best >= 0.f || about) break;
            }
            to = goal;
            if (!about && (to.at - from.at).length() < 0.012f * (mm * 1000.f)) {// it cannot get on
                tasks.pop_front();
                continue;
            }
            const float travel = (to.at - from.at).length() / (mm * 1000.f);
            period = 0.235f + 0.30f * travel;
            period += 0.0007f * std::max(rise - 30.f, 0.f);
            u = 0.f;
            const Posture& p = to.up().y < 0.62f ? kCling : kStand;
            for (int f = 0; f < 2; ++f) {
                Vector3 land = out(to, {sideOf(f) * (p[HandX] - 5.f + (f == lead ? 3.f : 0.f)), 0.f, -14.f + (f == lead ? 13.f : 0.f)});
                step(f, onto(land, to.up()), to.up(), kReach * period * (f == lead ? 1.04f : 0.96f), ((first ? 16.f : 22.f) + std::max(rise - 26.f, 0.f)) * mm);
            }
            return true;
        }
        return false;
    }
    int lead = 0;// the hand that lands farther ahead

    void begin() {
        run = dice.nextInt(2, 6);
        gather = 0.10f;
        first = true;
        lead = dice.nextInt(0, 1);
    }

    void stationary(const Posture& p, float quick) {
        for (int f = 0; f < 4; ++f) {
            if (isHand(f) && p[Hold] > 0.5f) continue;
            const Vector3 there = belongs(f, here, p);
            const Sole& s = soles[static_cast<size_t>(f)];
            if (s.t >= 1.f && (s.at - there).length() > 9.f * mm && soles[static_cast<size_t>(f ^ 1)].t >= 0.5f) step(f, there, here.up(), quick, 9.f * mm);
        }
    }

    void decide(float dt) {
        if (u >= 0.f) {
            const float before = u;
            u += dt / period;
            const auto passed = [&](float at) { return before < at && u >= at; };
            const Posture& p = to.up().y < 0.62f ? kCling : kStand;
            if (passed(kPush)) {
                for (int f = 2; f < 4; ++f) step(f, belongs(f, to, p), to.up(), (1.f - kPush) * period, (27.f + std::max(rise - 26.f, 0.f)) * mm);
            }
            if (u >= 1.f) {
                here = to;
                u = -1.f;
                first = false;
                --run;
                const bool more = run > 0 || (tasks.size() > 1 && !tasks.front().act && steep());
                if (!more) {
                    still = steep() ? dice.nextFloat(0.15f, 0.5f) : dice.nextFloat(0.35f, 1.3f);
                    begin();
                    glance = 0.f;
                } else if (!hop()) {
                    still = 0.12f;
                }
            }
            return;
        }
        if (still > 0.f) {
            still -= dt;
            aim = steep() ? kCling : kStand;
            stationary(aim, 0.09f);
            return;
        }
        if (left <= 0.f && !tasks.empty() && !tasks.front().act) {
            doing = Act::Stand;
            // Down on its hands and coiled before it goes.
            if (gather > 0.f) {
                gather -= dt;
                aim = steep() ? kCling : kStand;
                aim[PelvisY] -= 14.f;
                aim[PelvisZ] -= 6.f;
                if (now[Hold] > 0.35f) gather = std::max(gather, 0.02f);
                stationary(aim, 0.09f);
                return;
            }
            if (hop()) return;
        }
        if (left > 0.f) {
            left -= dt;
        } else if (!tasks.empty() && tasks.front().act) {
            doing = *tasks.front().act;
            left = tasks.front().seconds;
            tasks.pop_front();
            begin();
            glance = 0.2f;
        }
        aim = posture(steep() ? Act::Cling : doing);
        stationary(aim, 0.13f);
    }

    [[nodiscard]] bool eating() const { return u < 0.f && still <= 0.f && doing == Act::Eat && left > 0.f && now[Hold] > 0.8f; }

    // The head turns in quick darts with rests between, the ears, the lids and the jaw as they please.
    void fidget(float dt) {
        time += dt;
        const bool going = u >= 0.f || gather < 0.09f;
        glance -= dt;
        if (glance <= 0.f) {
            const bool busyMouth = doing == Act::Eat || doing == Act::Forage || doing == Act::Dig;
            const float wide = busyMouth ? 14.f : (doing == Act::Rise ? 62.f : 44.f);
            yaw = dice.nextFloat(-wide, wide);
            nod = dice.nextFloat(-7.f, 9.f) * (busyMouth ? 0.5f : 1.f);
            tilt = dice.nextFloat(-9.f, 9.f);
            glance = dice.nextFloat() < 0.35f ? dice.nextFloat(0.18f, 0.4f) : dice.nextFloat(0.7f, 2.3f);
        }
        if (going) {
            aim[HeadYaw] = 0.f, aim[HeadRoll] = 0.f;
        } else if (target) {
            const Vector3 way = unit(in(here, *target) - place[Rig::Head]);
            aim[HeadYaw] = std::clamp(math::radToDeg(std::atan2(way.x, way.z)), -85.f, 85.f);
            aim[HeadPitch] += std::clamp(math::radToDeg(std::asin(std::clamp(way.y, -1.f, 1.f))), -25.f, 35.f);
        } else {
            aim[HeadYaw] += yaw, aim[HeadPitch] += nod, aim[HeadRoll] += tilt;
        }

        blink -= dt;
        if (blink < -0.13f) blink = dice.nextFloat() < 0.2f ? 0.12f : dice.nextFloat(1.8f, 6.f);
        twitch -= dt;
        if (twitch <= 0.f) {
            ears[static_cast<size_t>(dice.nextInt(0, 1))] = dice.nextFloat(-26.f, 26.f);
            twitch = dice.nextFloat(0.3f, 2.2f);
        }
        for (float& e : ears) e *= std::exp(-5.f * dt);
        flick -= dt;
        if (flick <= 0.f && flicking < 0.f) flicking = 0.f, flick = dice.nextFloat(3.f, 9.f);
        if (flicking >= 0.f) {
            flicking += dt;
            if (flicking > 0.75f) flicking = -1.f;
        }

        // Bites in quick runs; in the rests between it turns the nut or stops to listen.
        float bite = 0.f;
        if (eating()) {
            chewing -= dt;
            if (chewing <= 0.f) {
                chew = chew > 0.f ? 0.f : 1.f;
                chewing = chew > 0.f ? dice.nextFloat(0.8f, 2.f) : dice.nextFloat(0.25f, 0.9f);
                if (chew <= 0.f) rollTo += dice.nextFloat(0.5f, 1.6f);
            }
            if (chew > 0.f) bite = 0.5f - 0.5f * std::cos(2.f * PI * 7.2f * time);
            else aim[Raise] -= 0.16f;
            aim[HeadPitch] += chew * 2.2f * std::sin(2.f * PI * 7.2f * time);
        } else if (raking) {
            // Its shoulders go with the hands, and it keeps its nose out of their way.
            aim[HeadPitch] += 8.f;
            aim[ChestPitch] += 3.f * std::sin(4.f * PI * stroke);
            aim[HeadRoll] += 3.f * std::sin(2.f * PI * stroke);
            aim[HeadYaw] += 0.9f * aside;
        } else if ((doing == Act::Forage || doing == Act::Dig) && u < 0.f && still <= 0.f) {
            aim[HeadPitch] += 5.f * std::sin(2.f * PI * 1.3f * time);
            aim[ChestPitch] += 2.5f * std::sin(2.f * PI * 1.3f * time + 0.8f);
            aim[HeadYaw] += 9.f * std::sin(2.f * PI * 0.7f * time);
        }
        jaw += (bite - jaw) * std::min(1.f, 60.f * dt);
        roll += (rollTo - roll) * std::min(1.f, 9.f * dt);
    }

    // ---------------------------------------------------------------- the pose

    void spring(float dt) {
        if (u >= 0.f) {
            const Key k = hopping(u);
            const Posture& base = to.up().y < 0.62f || from.up().y < 0.62f ? kCling : kStand;
            const bool flat = &base == &kStand;
            // A run begins with its hands already down and its back long.
            const float into = first ? ramp(0.f, 0.32f, u) : 1.f, much = mix(0.72f, 1.f, saturate(rise / 26.f));
            aim = base;
            aim[PelvisY] = mix(base[PelvisY] - 12.f, flat ? k.y : 20.f + 0.42f * k.y, into);
            aim[PelvisZ] = mix(base[PelvisZ], k.z, into);
            aim[PelvisPitch] = mix(base[PelvisPitch], k.pitch * much, into), aim[LoinPitch] = mix(base[LoinPitch], k.loin * much, into);
            aim[BackPitch] = mix(base[BackPitch], k.back * much, into), aim[ChestPitch] = mix(base[ChestPitch], k.chest * much, into);
            aim[HeadPitch] = flat ? -4.f : 12.f;
            aim[Ears] = 0.35f;
            // The tail streams behind and swings against the back.
            for (int i = 0; i < Rig::tail; ++i) aim[static_cast<size_t>(Tail0 + i)] = 6.f + 12.f * std::sin(2.f * PI * (u - 0.09f * static_cast<float>(i)) - 0.6f) * ramp(-1.f, 5.f, static_cast<float>(i));
        }
        gait += ((u >= 0.f ? 1.f : 0.f) - gait) * std::min(1.f, 16.f * dt);
        aim[TailYaw] += 7.f * std::sin(1.1f * time) + 4.f * std::sin(2.7f * time);
        for (size_t i = 0; i < now.size(); ++i) {
            const bool head = i == HeadPitch || i == HeadYaw || i == HeadRoll;
            const float quick = head ? 27.f : (i == Hold || i == Raise ? 16.f : (i >= Tail0 ? 9.f : mix(11.f, 42.f, gait)));
            speed[i] += (quick * quick * (aim[i] - now[i]) - 2.f * 0.92f * quick * speed[i]) * dt;
            now[i] += speed[i] * dt;
        }
    }

    // The place it is at, on its way through the air or not.
    [[nodiscard]] Station station() const {
        return u < 0.f ? here : flight(saturate(u), rise);
    }

    void set(int joint, const Vector3& at, const Quaternion& q) { place[static_cast<size_t>(joint)] = at, turn[static_cast<size_t>(joint)] = q; }
    [[nodiscard]] Vector3 hung(int child, int parent) const { return place[static_cast<size_t>(parent)] + turn[static_cast<size_t>(parent)] * (rest[static_cast<size_t>(child)] - rest[static_cast<size_t>(parent)]); }

    // Two bones from `root` that end at `end`, bent toward `pole`. Returns where they end.
    Vector3 limb(int upper, int lower, int last, const Vector3& root, Vector3 end, const Vector3& pole) {
        const Vector3 a = rest[static_cast<size_t>(upper)], b = rest[static_cast<size_t>(lower)], c = rest[static_cast<size_t>(last)];
        const float la = (b - a).length(), lb = (c - b).length();
        Vector3 way = end - root;
        const float d = std::clamp(way.length(), std::abs(la - lb) + 2.f, 0.995f * (la + lb));
        way = unit(way);
        end = root + way * d;
        const float x = (d * d + la * la - lb * lb) / (2.f * d), y = std::sqrt(std::max(la * la - x * x, 0.f));
        const Vector3 side = unit(pole - way * pole.dot(way));
        const Vector3 joint = root + way * x + side * y;
        const Vector3 sideRest = unit(b - (a + unit(c - a) * unit(c - a).dot(b - a)));
        set(upper, root, facing(joint - root, side) * inverse(facing(b - a, sideRest)));
        set(lower, joint, facing(end - joint, side) * inverse(facing(c - b, sideRest)));
        return end;
    }

    void solve(const Station& s) {
        const auto deg = [&](Measure m) { return math::degToRad(now[m]); };
        const Vector3 X{1.f, 0.f, 0.f}, Y{0.f, 1.f, 0.f};
        const auto pitched = [&](float a) { return turned(X, -a); };
        const float yawTurn = deg(HeadYaw);

        // The trunk, from the pelvis forward. It turns with the head when that turns far.
        set(Rig::Pelvis, {0.f, now[PelvisY], now[PelvisZ]}, pitched(deg(PelvisPitch)));
        const auto follow = [&](int child, int parent, float pitch, float turnShare) { set(child, hung(child, parent), turn[static_cast<size_t>(parent)] * turned(Y, turnShare * yawTurn) * pitched(pitch)); };
        follow(Rig::Loin, Rig::Pelvis, deg(LoinPitch), 0.03f);
        follow(Rig::Back, Rig::Loin, deg(BackPitch), 0.07f);
        follow(Rig::Chest, Rig::Back, deg(ChestPitch), 0.10f);
        const Quaternion gaze = turned(Y, yawTurn) * pitched(deg(HeadPitch)) * turned({0.f, 0.f, 1.f}, deg(HeadRoll));
        set(Rig::Neck, hung(Rig::Neck, Rig::Chest), between(turn[Rig::Chest], gaze, 0.45f));
        set(Rig::Head, hung(Rig::Head, Rig::Neck), gaze);
        const Quaternion &head = turn[Rig::Head], &chest = turn[Rig::Chest];

        set(Rig::Jaw, hung(Rig::Jaw, Rig::Head), head * pitched(-math::degToRad(8.f * jaw)));
        const float shut = blink < 0.f ? std::sin(PI * saturate(-blink / 0.13f)) : 0.f;
        for (int k = 0; k < 2; ++k) {
            const float side = sideOf(k);
            const float back = math::degToRad((1.f - now[Ears]) * 46.f), own = math::degToRad(ears[static_cast<size_t>(k)]);
            set(Rig::EarLeft + k, hung(Rig::EarLeft + k, Rig::Head), head * pitched(back) * turned(Y, side * own) * turned({0.f, 0.f, 1.f}, -side * 0.35f * back));
            // The lid comes down over the ball from behind and above, about the line across it.
            set(Rig::LidLeft + k, hung(Rig::LidLeft + k, Rig::Head), head * turned(unit({side * -0.30f, -0.12f, 0.95f}), side * -1.32f * shut));
        }

        // The hands: on the ground, folded before the breast, or up at the mouth with the nut between them.
        const float hold = saturate(now[Hold]), raise = saturate(now[Raise]);
        for (int k = 0; k < 2; ++k) {
            const float side = sideOf(k);
            const int arm = Rig::ArmLeft + 4 * k;
            const Sole& sole = soles[static_cast<size_t>(k)];
            const Vector3 palm = rest[static_cast<size_t>(arm + 2)] + Vector3(0.f, -5.f, 6.f);// what is set on the ground
            Vector3 shoulder = hung(arm, Rig::Chest);

            const Vector3 foot = in(s, sole.at), up = unit(inverse(s.turn) * sole.up);
            const bool swings = !sole.down;
            Quaternion flat = facing(Vector3(side * 0.12f, 0.f, 1.f), up);
            // The wrist comes up as the body goes on over it.
            Vector3 wrist;
            for (float lift = swings ? 0.5f * std::sin(PI * sole.t) : 0.f;; lift += 0.12f) {
                const Quaternion q = flat * pitched(-lift);
                wrist = foot + up * 1.2f - q * (palm - rest[static_cast<size_t>(arm + 2)]);
                if ((wrist - shoulder).length() < 66.f || lift > 1.3f) {
                    flat = q;
                    break;
                }
            }
            const Vector3 folded = place[Rig::Chest] + chest * Vector3(side * 8.5f, -26.f, 41.f);
            const Vector3 mouth = place[Rig::Head] + head * Vector3(side * 9.2f, -17.5f, 40.f);
            const Quaternion inward = head * turned({0.f, 0.f, 1.f}, side * -1.35f) * turned(X, -0.35f), limp = chest * turned({0.f, 0.f, 1.f}, side * -0.9f) * turned(X, 0.75f);
            wrist = mix(wrist, mix(folded, mouth, raise), hold);
            const Quaternion q = between(flat, between(limp, inward, raise), hold);
            // The shoulder blade slides toward where the hand has to be.
            const Vector3 toward = wrist - shoulder;
            shoulder += unit(toward) * std::clamp(toward.length() - 52.f, 0.f, 9.f);
            const Vector3 pole = mix(chest * Vector3(side * 0.30f, 0.10f, -1.f), chest * Vector3(side * 0.75f, -0.75f, -0.35f), hold);
            set(arm + 2, limb(arm, arm + 1, arm + 2, shoulder, wrist, pole), q);
            const float curl = mix(swings ? 0.7f * std::sin(PI * sole.t) : 0.f, mix(0.85f, 0.55f, raise), hold);
            set(arm + 3, hung(arm + 3, arm + 2), q * turned(X, curl));
        }

        // The hind legs. The heel lifts when the leg would not reach, and in the push.
        for (int k = 0; k < 2; ++k) {
            const float side = sideOf(k);
            const int thigh = Rig::ThighLeft + 4 * k;
            const Sole& sole = soles[static_cast<size_t>(k + 2)];
            const Vector3 ball = rest[static_cast<size_t>(thigh + 3)] + Vector3(0.f, -4.2f, 0.f);
            const Vector3 hip = hung(thigh, Rig::Pelvis);
            const Vector3 foot = in(s, sole.at), up = unit(inverse(s.turn) * sole.up);
            const Quaternion flat = facing(Vector3(side * 0.16f, 0.f, 1.f), up);
            const float swing = sole.down ? 0.f : std::sin(PI * std::min(1.f, 1.15f * sole.t));
            Vector3 ankle;
            Quaternion q;
            for (float lift = 0.75f * swing;; lift += 0.08f) {
                q = flat * pitched(-lift);
                ankle = foot + up * 1.f - q * (ball - rest[static_cast<size_t>(thigh + 2)]);
                if ((ankle - hip).length() < 86.f || lift > 1.45f) {
                    set(thigh + 3, {}, lift > 0.05f ? flat * pitched(sole.down ? 0.f : -0.6f * lift) : flat);
                    break;
                }
            }
            const Vector3 pole{side * 0.42f, 0.30f, 1.f};// the knees point ahead, whichever way the pelvis does
            set(thigh + 2, limb(thigh, thigh + 1, thigh + 2, hip, ankle, pole), q);
            place[static_cast<size_t>(thigh + 3)] = hung(thigh + 3, thigh + 2);
        }
    }

    // The tail hangs on springs after its posture, stiff at the root and loose at the tip, and lies on what is under it.
    void swing(const Station& s, float dt) {
        const Vector3 root = out(s, hung(Rig::Tail, Rig::Pelvis));
        const float piece = (rest[Rig::Tail] - rest[Rig::Tail + 1]).length() * mm;
        std::array<Vector3, Rig::tail> way;
        const float side = math::degToRad(now[TailYaw]);
        for (int i = 0; i < Rig::tail; ++i) {
            float a = now[static_cast<size_t>(Tail0 + i)];
            const float along = static_cast<float>(i) / (Rig::tail - 1);
            if (flicking >= 0.f) a += 30.f * along * std::sin(2.f * PI * 3.6f * flicking - 2.2f * along) * std::sin(PI * std::min(flicking / 0.75f, 1.f));
            const float angle = math::degToRad(a), y = side * mix(0.4f, 1.8f, along);
            way[static_cast<size_t>(i)] = s.turn * Vector3(-std::sin(y) * std::max(std::abs(std::cos(angle)), 0.35f), std::sin(angle), -std::cos(angle) * std::cos(y));
        }
        if (!tailKnown) {
            tail[0] = root;
            for (size_t i = 0; i < way.size(); ++i) tail[i + 1] = tail[i] + unit(way[i]) * piece;
            tailSpeed = {};
            tailKnown = true;
        }
        const Vector3 went = (root - tail[0]) * (1.f / std::max(dt, 1e-5f));
        tail[0] = root;
        for (size_t i = 0; i < way.size(); ++i) {
            const float along = static_cast<float>(i) / (Rig::tail - 1), quick = mix(34.f, 13.f, along);
            Vector3 &p = tail[i + 1], &v = tailSpeed[i + 1];
            const Vector3 before = p, wanted = tail[i] + unit(way[i]) * piece;
            // Part of what slows it is the air, which stands still.
            v += ((wanted - p) * (quick * quick) - (v - went * mix(1.f, 0.55f, along)) * (2.f * 0.62f * quick)) * dt;
            p += v * dt;
            p = tail[i] + unit(p - tail[i], way[i]) * piece;
            const float room = mix(9.f, 17.f, ramp(0.f, 0.5f, along)) * mm, d = solid(p);
            if (d < room) {
                p += normal(p, 6.f * mm) * std::min(room - d, 12.f * mm);
                p = tail[i] + unit(p - tail[i], way[i]) * piece;
            }
            v = (p - before) * (1.f / std::max(dt, 1e-5f));
        }
        // Each bone along its piece. Its upper side is what is square to it in the plane it bends in, so it never spins.
        const Quaternion back = inverse(s.turn);
        for (int i = 0; i < Rig::tail; ++i) {
            const Vector3 d = back * unit(tail[static_cast<size_t>(i + 1)] - tail[static_cast<size_t>(i)]);
            const float a = std::atan2(d.y, -d.z);
            const Vector3 up{0.f, std::cos(a), std::sin(a)};
            // at rest it points along -z with its upper side up y
            set(Rig::Tail + i, in(s, tail[static_cast<size_t>(i)]), facing(d * -1.f, up));
        }
    }

    void write(const Station& s) {
        const float breath = 1.f + 0.016f * std::sin(2.f * PI * 1.9f * time);
        for (size_t i = 0; i < bones.size(); ++i) {
            const bool chest = i == Rig::Chest || i == Rig::Back;
            bones[i]->position.copy(out(s, place[i]));
            bones[i]->quaternion.copy(s.turn * turn[i]);
            bones[i]->scale.set(chest ? breath : 1.f, chest ? breath : 1.f, 1.f);
        }
        lod->position.copy(out(s, place[Rig::Back]));
        const bool holds = doing == Act::Eat && u < 0.f && now[Hold] > 0.55f && now[Raise] > 0.3f;
        nut->visible = holds;
        if (holds) {
            // between the hands
            const Vector3 l = place[Rig::HandLeft] + turn[Rig::HandLeft] * Vector3(0.f, -2.f, 11.f), r = place[Rig::HandRight] + turn[Rig::HandRight] * Vector3(0.f, -2.f, 11.f);
            nut->position.copy(out(s, mix(l, r, 0.5f)));
            nut->quaternion.copy(s.turn * turn[Rig::Head] * turned({1.f, 0.f, 0.f}, 1.15f) * turned({0.f, 1.f, 0.f}, roll));
        }
    }

    void update(float dt) {
        // In short steps, so that it moves alike at any rate of frames.
        const int steps = std::clamp(static_cast<int>(std::ceil(dt / 0.0045f)), 1, 60);
        const float h = std::min(dt, 0.25f) / static_cast<float>(steps);
        for (int i = 0; i < steps; ++i) {
            decide(h);
            fidget(h);
            spring(h);
            rake(h);
            carry(h);
            const Station s = station();
            solve(s);
            swing(s, h);
        }
        write(station());
    }

    void settleNow() {
        now = aim = posture(steep() ? Act::Cling : doing);
        speed = {};
        for (int f = 0; f < 4; ++f) {
            Sole& s = soles[static_cast<size_t>(f)];
            s = Sole{};
            s.at = s.from = s.to = belongs(f, here, now);
            s.up = s.upTo = here.up();
        }
        u = -1.f, still = 0.f, gait = 0.f;
        raking = false, pause = 0.f;
        tailKnown = false;
        const Station s = station();
        solve(s);
        swing(s, 1e-3f);
        write(s);
    }
};

Squirrel::Squirrel(const SquirrelParams& params, Solid solid): pimpl_(std::make_unique<Impl>(params, std::move(solid))) {

    auto& d = *pimpl_;
    std::vector<Matrix4> inverses;
    for (const auto& r : d.body.rig.rest) {
        auto bone = Bone::create();
        inverses.push_back(Matrix4().makeTranslation(-r.x, -r.y, -r.z));
        d.bones.push_back(bone);
        add(bone);
    }
    const auto skeleton = Skeleton::create(d.bones, inverses);
    d.lod = LOD::create();
    constexpr std::array<float, 4> from{0.f, 4.4f, 9.f, 20.f};
    for (size_t l = 0; l < d.body.levels.size(); ++l) {
        auto level = Group::create();
        const auto& parts = d.body.levels[l];
        for (const auto& [geometry, material] : {std::pair{parts.skin, d.body.skin}, std::pair{parts.fur, d.body.fur}, std::pair{parts.eyes, d.body.eyes}}) {
            auto mesh = SkinnedMesh::create(geometry, material);
            // Its bones say where it is, whatever it hangs under.
            mesh->bind(skeleton, Matrix4());
            mesh->castShadow = mesh->receiveShadow = true;
            level->add(mesh);
        }
        d.lod->addLevel(level, from[l] * params.length / 0.22f, 0.12f);
    }
    add(d.lod);
    auto shell = MeshPhysicalMaterial::create();
    shell->vertexColors = true;
    shell->roughness = 0.42f;
    d.nut = Mesh::create(hazelnut(d.mm), shell);
    d.nut->castShadow = d.nut->receiveShadow = true;
    add(d.nut);
    d.begin();
    place({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f});
}

Squirrel::~Squirrel() = default;

void Squirrel::place(const Vector3& at, const Vector3& heading) {

    auto& d = *pimpl_;
    clear();
    d.here = d.settle(at, heading);
    d.settleNow();
}

Squirrel& Squirrel::act(Act what, float seconds) {

    Task t;
    t.act = what;
    t.seconds = seconds;
    pimpl_->tasks.push_back(t);
    return *this;
}

Squirrel& Squirrel::go(const std::vector<Vector3>& way, float stride) {

    for (const auto& p : way) {
        Task t;
        t.to = pimpl_->settle(p, {0.f, 0.f, 1.f}).at;
        t.stride = std::max(stride, 0.02f);
        pimpl_->tasks.push_back(t);
    }
    return *this;
}

void Squirrel::clear() {

    pimpl_->tasks.clear();
    pimpl_->left = 0.f;
}

bool Squirrel::busy() const { return !pimpl_->tasks.empty() || pimpl_->left > 0.f || pimpl_->u >= 0.f; }

void Squirrel::watch(const std::optional<Vector3>& what) { pimpl_->target = what; }

void Squirrel::update(float dt) {

    if (dt > 0.f) pimpl_->update(dt);
}

Vector3 Squirrel::joint(SquirrelRig::Joint which) const { return pimpl_->bones[static_cast<size_t>(which)]->position; }

Vector3 Squirrel::sole(int foot) const { return pimpl_->soles.at(static_cast<size_t>(foot)).at; }

bool Squirrel::planted(int foot) const {

    const auto& d = *pimpl_;
    return d.soles.at(static_cast<size_t>(foot)).down && !(foot < 2 && d.now[Hold] > 0.05f);
}

const SquirrelBody& Squirrel::body() const { return pimpl_->body; }

LOD& Squirrel::levels() { return *pimpl_->lod; }
