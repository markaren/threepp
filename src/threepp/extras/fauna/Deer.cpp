#include "threepp/extras/fauna/Deer.hpp"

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
#include <stdexcept>

using namespace threepp;
using namespace threepp::fauna;

// Postures are in centimetres of a stag 122 high and in degrees, in the frame of the place it stands on: the middle between
// its four hooves, z the way it faces, y up, x to its left. Where it is and how fast it goes is in metres.

namespace {

    using Rig = DeerRig;

    constexpr float PI = math::PI;
    const Vector3 X{1.f, 0.f, 0.f}, Y{0.f, 1.f, 0.f}, Z{0.f, 0.f, 1.f};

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
    // z along `way`, x as near `across` as that allows.
    Quaternion along(const Vector3& way, const Vector3& across) {
        const Vector3 z = unit(way, Z), x = unit(across - z * across.dot(z), X), y = cross(z, x);
        Matrix4 m;
        m.makeBasis(x, y, z);
        Quaternion q;
        q.setFromRotationMatrix(m);
        return q;
    }
    // Nose up by so many radians.
    inline Quaternion pitched(float a) { return turned(X, -a); }
    inline float wrapped(float a) { return a - 2.f * PI * std::round(a / (2.f * PI)); }

    enum Measure {
        Drop,// of the trunk (cm)
        TrunkPitch,
        ChestPitch,
        LowPitch,// the three of the neck, each on top of the one before
        MidPitch,
        TopPitch,
        HeadPitch,// over the level, whatever the neck does
        HeadYaw,
        HeadRoll,
        Mouth,// how far it is open
        Ears, // 1 pricked, 0 laid back
        TailUp,
        Down,// 1 its muzzle is at the ground
        measures
    };
    using Posture = std::array<float, measures>;

    // clang-format off
    //                        drop  trunk chest low    mid    top   head   yaw roll mouth ears tail down
    constexpr Posture kStand{{ 0.f,  0.f,  0.f,  5.f,   4.f,   2.f, -30.f, 0,  0,  0.f, .8f,  0.f, 0.f}};
    constexpr Posture kGraze{{ 5.f, -6.f, -7.f,-52.f, -26.f, -10.f, -66.f, 0,  0,  0.f, .6f,  0.f, 1.f}};
    constexpr Posture kWatch{{-1.f,  1.f,  1.f, 15.f,   8.f,   3.f, -25.f, 0,  0,  0.f, 1.f, 12.f, 0.f}};
    constexpr Posture kRoar {{ 1.f,  0.f, -1.f,-14.f,  -5.f,   6.f,  24.f, 0,  0, 18.f, .2f, 10.f, 0.f}};
    // on its way: strolling with its head low, walking on, at a trot with neck up and nose out, at a canter, and away
    constexpr Posture kAmble{{ 0.f,  0.f,  0.f,-20.f,  -9.f,  -2.f, -38.f, 0,  0,  0.f, .7f,  0.f, 0.f}};
    constexpr Posture kWalk {{ 0.f,  0.f,  0.f, -7.f,  -3.f,   0.f, -31.f, 0,  0,  0.f, .7f,  0.f, 0.f}};
    constexpr Posture kTrot {{ 1.f,  1.f,  0.f,  8.f,   3.f,   0.f, -17.f, 0,  0,  0.f, .7f, 32.f, 0.f}};
    constexpr Posture kLope {{ 3.f,  0.f,  0.f,  7.f,   4.f,   0.f, -15.f, 0,  0,  0.f, .5f, 36.f, 0.f}};
    constexpr Posture kFlee {{ 5.f,  0.f,  0.f, -7.f,  -3.f,   0.f, -15.f, 0,  0,  0.f, .1f, 55.f, 0.f}};
    // clang-format on

    // When in a stride each hoof comes down, for how much of it that carries, and how high it is lifted (cm). As counted on
    // films of red deer and wapiti (A. I. Dagg, Gaits and the Development of Gaits in the Infraorder Pecora, 1967): in a walk
    // three hooves are down for 70 % of the time, two of one side for 10 and two crosswise for 20; a trot goes from one pair to
    // the other with next to no flight; and in a gallop, hind left, hind right, front right, front left, it is off the ground
    // with its legs gathered under it, not stretched out.
    struct Gait {
        std::array<float, 4> lands;// left front, right front, left hind, right hind
        std::array<float, 2> carries, lift;// in front and behind
    };
    constexpr Gait kWalking{{0.275f, 0.775f, 0.f, 0.5f}, {0.665f, 0.685f}, {12.f, 9.f}};
    constexpr Gait kTrotting{{0.5f, 1.0f, 0.f, 0.5f}, {0.46f, 0.50f}, {22.f, 16.f}};
    // Up to some 7 m/s its hind feet land all but together and carry for long, and it comes down on one front leg after the other.
    constexpr Gait kCantering{{0.52f, 1.36f, 0.f, 0.07f}, {0.35f, 0.42f}, {30.f, 24.f}};
    constexpr Gait kGalloping{{0.55f, 1.42f, 0.f, 0.11f}, {0.28f, 0.30f}, {34.f, 32.f}};

    // How long a stride is (m) at a speed, for one 1.22 high.
    float strideOf(float speed) {
        const float walk = 0.75f + 0.62f * speed, trot = 0.75f + 0.33f * speed, gallop = 0.85f + 0.34f * speed;
        return mix(mix(walk, trot, ramp(1.7f, 2.4f, speed)), gallop, ramp(4.6f, 6.f, speed));
    }

    struct Hoof {
        Vector3 at, from, to;// of the middle of its sole, on the ground
        Vector3 up{0.f, 1.f, 0.f}, upFrom{0.f, 1.f, 0.f}, upTo{0.f, 1.f, 0.f};
        float yaw = 0.f, yawFrom = 0.f, yawTo = 0.f;
        float t = 1.f, time = 0.3f, lift = 0.f;
        bool down = true;
        float phase = 0.f;// of its own stride, for the last look at it
    };

    struct Task {
        std::optional<Deer::Act> act;
        float seconds = 0.f;
        Vector3 to;
        float speed = 0.f;
        bool last = false;// it stops there
    };

    std::shared_ptr<const DeerBody> made(const DeerParams& params) { return std::make_shared<const DeerBody>(makeDeer(params)); }

}// namespace

struct Deer::Impl {

    std::shared_ptr<const DeerBody> body;
    Solid solid;
    math::Rng dice;
    float cm;    // a centimetre of the usual stag
    float size;  // of it, against that one
    std::array<Vector3, Rig::count> rest;// (cm)
    std::array<Vector3, 4> soles;
    Vector3 muzzle;// (cm)

    std::vector<std::shared_ptr<Bone>> bones;
    std::shared_ptr<LOD> lod;

    std::array<Vector3, Rig::count> place;// of the joints (cm, in the frame it stands in) and how they are turned
    std::array<Quaternion, Rig::count> turn;

    // where it is
    Vector3 at;
    float yaw = 0.f, speed = 0.f, turning = 0.f;
    float front = 0.f, back = 0.f;// how high the ground is under its shoulders and its hips
    std::array<Hoof, 4> hooves;
    float stride = 0.f;           // how far it is in one, 0..1
    float trot = 0.f, gallop = 0.f;// how much of each its gait is
    bool going = false;

    // what it does
    std::deque<Task> tasks;
    Act doing = Act::Stand;
    float left = 0.f;
    Posture now = kStand, rate{}, aim = kStand;
    float time = 0.f, reach = 0.f;
    std::optional<Vector3> target;

    // small things
    float glance = 0.f, yawTo = 0.f, nod = 0.f, tilt = 0.f;
    float blink = 2.f, flick = 3.f, flicking = -1.f, chew = 0.f, chewing = 3.f, jaw = 0.f;
    float amble = 4.f, creep = 0.f;
    std::array<float, 2> ears{}, earTo{}, earNext{};
    float sway = 0.f;

    Impl(std::shared_ptr<const DeerBody> b, Solid s, std::uint64_t seed)
        : body(std::move(b)), solid(s ? std::move(s) : Solid([](const Vector3& p) { return p.y; })), dice(seed * 6151u + 5u) {
        cm = body->height / 122.f, size = body->height / 1.22f;
        for (size_t i = 0; i < rest.size(); ++i) rest[i] = body->rig.rest[i] * (1.f / cm);
        for (size_t f = 0; f < 4; ++f) soles[f] = body->rig.soles[f] * (1.f / cm);
        muzzle = body->rig.muzzle * (1.f / cm);
        chewing = dice.nextFloat(1.f, 5.f), amble = dice.nextFloat(2.f, 6.f), blink = dice.nextFloat(0.5f, 5.f), time = dice.nextFloat(0.f, 40.f);
    }

    // ---------------------------------------------------------------- the ground

    // Straight down onto it, or up.
    [[nodiscard]] Vector3 onto(Vector3 p) const {
        p.y += 0.6f * size;
        for (int i = 0; i < 24; ++i) {
            const float d = solid(p);
            p.y -= d;
            if (std::abs(d) < 0.0005f) break;
        }
        return p;
    }
    [[nodiscard]] Vector3 normal(const Vector3& p) const {
        const float e = 0.05f * size, d = solid(p);
        const Vector3 n = unit({solid(p + Vector3(e, 0.f, 0.f)) - d, solid(p + Vector3(0.f, e, 0.f)) - d, solid(p + Vector3(0.f, 0.f, e)) - d});
        return unit(mix(Y, n, 0.8f));
    }

    static bool isHind(size_t f) { return f >= 2; }
    static float sideOf(size_t f) { return f % 2 == 0 ? 1.f : -1.f; }
    static Vector3 ahead(float angle) { return {std::sin(angle), 0.f, std::cos(angle)}; }

    // Where a hoof belongs when it stands at `there`, so far ahead of its place (m).
    [[nodiscard]] Vector3 belongs(size_t f, const Vector3& there, float heading, float before = 0.f) const {
        Vector3 s = soles[f];
        // One hand before the other to reach the grass, and both a little apart.
        if (!isHind(f)) s.z += now[Down] * (f == 0 ? 15.f : -9.f), s.x *= 1.f + 0.35f * now[Down];
        s.x *= mix(1.f, 0.62f, ramp(0.6f, 5.f, speed / std::sqrt(size)));// the faster, the nearer to one line
        return onto(there + turned(Y, heading) * (s * cm) + ahead(heading) * before);
    }

    // ---------------------------------------------------------------- where it goes

    [[nodiscard]] Gait gait() const {
        Gait g;
        const float quick = fast();
        const auto of = [&](float a, float b, float c, float d) { return mix(mix(a, b, trot), mix(c, d, quick), gallop); };
        for (size_t f = 0; f < 4; ++f) g.lands[f] = of(kWalking.lands[f], kTrotting.lands[f], kCantering.lands[f], kGalloping.lands[f]);
        for (size_t k = 0; k < 2; ++k) {
            g.carries[k] = of(kWalking.carries[k], kTrotting.carries[k], kCantering.carries[k], kGalloping.carries[k]);
            g.lift[k] = of(kWalking.lift[k], kTrotting.lift[k], kCantering.lift[k], kGalloping.lift[k]);
            // No leg reaches farther than this while it carries (m).
            g.carries[k] = std::min(g.carries[k], (k == 0 ? 1.08f : 1.15f) / strideOf(speed / std::sqrt(size)));
        }
        return g;
    }
    // From a canter, 0, to a full gallop, 1.
    [[nodiscard]] float fast() const { return ramp(6.f, 12.f, speed / std::sqrt(size)); }

    void begin() {
        amble = dice.nextFloat(2.f, 6.f);
        creep = 0.f;
        glance = std::min(glance, 0.3f);
    }

    // How fast it wants to go and which way.
    void steer(float dt) {
        const float root = std::sqrt(size);
        float want = 0.f, bend = 0.f;
        while (!tasks.empty() && !tasks.front().act && left <= 0.f) {
            const Task& t = tasks.front();
            Vector3 way = t.to - at;
            way.y = 0.f;
            const float far = way.length();
            const bool last = t.last;
            const float off = wrapped(std::atan2(way.x, way.z) - yaw);
            // There, or past it.
            if (far < (last ? 0.06f : 0.3f + 0.25f * speed) || (far < 0.5f * size + 0.3f * speed && std::abs(off) > 1.4f)) {
                tasks.pop_front();
                begin();
                if (last) break;
                continue;
            }
            // It pulls up at 3.6 m/s2, more gently at the end.
            want = std::min(t.speed, last ? 3.6f * (std::sqrt(0.032f + far / 1.8f) - 0.179f) + 0.06f : t.speed);
            // Slower into a sharp turn; one behind it is turned to nearly on the spot.
            want *= mix(1.f, 0.16f, ramp(0.35f, 1.6f, std::abs(off)));
            want = std::max(want, 0.22f * root);
            const float most = std::min(1.5f / root, mix(1.5f, 7.f, ramp(1.f, 6.f, speed)) / std::max(speed, 0.4f));
            bend = std::clamp(2.6f * off, -most, most);
            break;
        }
        going = want > 0.f;
        if (!going && creep > 0.f) want = 0.16f * root, creep -= dt;
        const float quick = want > speed ? mix(1.3f, 5.f, ramp(1.2f, 5.f, want)) : mix(3.f, 5.5f, ramp(1.5f, 7.f, speed));
        speed += std::clamp(want - speed, -quick * dt, quick * dt);
        turning += (bend - turning) * std::min(1.f, 5.f * dt);
        if (!going) turning *= std::exp(-6.f * dt);
        yaw = wrapped(yaw + turning * dt);
        at += ahead(yaw) * (speed * dt);
        const float v = speed / root;
        trot += (ramp(1.8f, 2.4f, v) - trot) * std::min(1.f, 3.5f * dt);
        gallop += (ramp(4.7f, 5.8f, v) - gallop) * std::min(1.f, 3.5f * dt);

        const float half = 0.5f * (soles[0].z - soles[2].z) * cm;
        const float f = onto(at + ahead(yaw) * half).y, b = onto(at - ahead(yaw) * half).y;
        const float follow = std::min(1.f, mix(7.f, 11.f, saturate(v / 4.f)) * dt);
        front += (f - front) * follow, back += (b - back) * follow;
        at.y = 0.5f * (front + back);
    }

    void raise(size_t f, float seconds, float lift) {
        Hoof& h = hooves[f];
        h.from = h.at, h.upFrom = h.up, h.yawFrom = h.yaw;
        h.t = 0.f, h.time = std::max(seconds, 0.05f), h.lift = lift * cm, h.down = false;
    }

    void step(float dt) {
        const Gait g = gait();
        const float v = speed / std::sqrt(size), length = strideOf(v) * size, often = speed / length;
        const bool strides = going || speed > 0.25f * std::sqrt(size);
        if (strides) {
            stride += std::max(often, 0.35f) * dt;
            stride -= std::floor(stride);
        }
        int up = 0;
        for (const auto& h : hooves) up += h.down ? 0 : 1;
        for (size_t f = 0; f < 4; ++f) {
            Hoof& h = hooves[f];
            const float before = h.phase, carries = g.carries[f / 2];
            h.phase = stride - g.lands[f];
            h.phase -= std::floor(h.phase);
            if (h.down) {
                const Vector3 home = belongs(f, at, yaw);
                Vector3 off = h.at - home;
                off.y = 0.f;
                if (strides) {
                    const float carried = speed * carries / std::max(often, 0.35f);
                    const bool due = before < carries && h.phase >= carries;
                    // It is left behind too far to wait for its turn.
                    const bool late = off.length() > 0.5f * carried + 0.17f * size;
                    if (due || late) raise(f, (1.f - carries) / std::max(often, 0.35f), g.lift[f / 2] * mix(0.6f, 1.f, ramp(0.2f, 1.f, v)));
                } else if (up == 0 && (off.length() > 0.085f * size || std::abs(wrapped(h.yaw - yaw)) > 0.30f)) {
                    raise(f, 0.55f * std::sqrt(size), 5.f);
                    ++up;
                }
            }
            if (h.down) continue;
            h.t = std::min(1.f, h.t + dt / h.time);
            if (h.t < 0.8f || h.t >= 1.f) {
                // Where it will belong half way through the time it is to carry.
                const float rest = (1.f - h.t) * h.time, then = yaw + turning * rest;
                const Vector3 there = at + ahead(yaw + 0.5f * turning * rest) * (speed * rest);
                const float before2 = strides ? 0.5f * speed * carries / std::max(often, 0.35f) : 0.f;
                if (h.t < 0.8f) h.to = belongs(f, there, then + 0.5f * turning * carries / std::max(often, 0.35f), before2), h.upTo = normal(h.to), h.yawTo = then;
            }
            const float t = ramp(0.f, 1.f, h.t), arc = std::sin(PI * std::pow(h.t, isHind(f) ? mix(0.85f, 0.62f, gallop) : 0.8f));// up early, and long on its way down
            h.at = mix(h.from, h.to, isHind(f) ? t : mix(t, h.t, 0.3f * gallop));// no farther ahead in a gallop than a shoulder lets it
            h.at.y += arc * h.lift;
            h.up = unit(mix(h.upFrom, h.upTo, t));
            h.yaw = h.yawFrom + wrapped(h.yawTo - h.yawFrom) * t;
            if (h.t >= 1.f) h.at = h.to, h.up = h.upTo, h.yaw = h.yawTo, h.down = true;
        }
    }

    // ---------------------------------------------------------------- what it does

    static const Posture& posture(Act a) {
        switch (a) {
            case Act::Graze: return kGraze;
            case Act::Watch: return kWatch;
            case Act::Roar: return kRoar;
            default: return kStand;
        }
    }

    void decide(float dt) {
        if (left > 0.f) left -= dt;
        if (left <= 0.f && !tasks.empty() && tasks.front().act && speed < 0.15f) {
            doing = *tasks.front().act;
            left = tasks.front().seconds;
            tasks.pop_front();
            begin();
        }
        const float v = speed / std::sqrt(size);
        const bool walks = !tasks.empty() && !tasks.front().act && left <= 0.f;
        if (walks) doing = Act::Stand;
        const float moves = walks || going ? 1.f : ramp(0.25f, 0.6f, v);
        aim = posture(doing);
        const float on = ramp(0.7f, 1.4f, v);
        for (size_t i = 0; i < aim.size(); ++i) aim[i] = mix(aim[i], mix(mix(mix(kAmble[i], kWalk[i], on), kTrot[i], trot), mix(kLope[i], kFlee[i], fast()), gallop), moves);
        // Antlers are carried back.
        if (body->params.kind == DeerKind::Stag) aim[LowPitch] += 9.f * gallop * fast() * moves, aim[HeadPitch] += 4.f * std::max(trot, gallop) * moves;
        if (doing == Act::Graze && moves < 0.5f) {
            // On to the next tuft.
            amble -= dt;
            if (amble <= 0.f) amble = dice.nextFloat(3.f, 8.f), creep = dice.nextFloat(0.6f, 1.5f);
        }
    }

    void fidget(float dt) {
        time += dt;
        const float v = speed / std::sqrt(size);
        const bool grazes = doing == Act::Graze && now[Down] > 0.5f, roars = doing == Act::Roar && left > 0.f && v < 0.3f;
        glance -= dt;
        if (glance <= 0.f) {
            const bool still = doing == Act::Watch || roars;
            const float wide = grazes ? 24.f : (still ? 9.f : (v > 0.3f ? 14.f : 62.f));
            yawTo = dice.nextFloat(-wide, wide), nod = dice.nextFloat(-4.f, 5.f), tilt = dice.nextFloat(-4.f, 4.f);
            glance = grazes ? dice.nextFloat(1.0f, 2.6f) : dice.nextFloat(1.4f, 5.f);
        }
        if (target && !grazes) {
            const Vector3 way = turned(Y, -yaw) * (*target - at) * (1.f / cm) - place[Rig::Head];
            const float far = std::hypot(way.x, way.z);
            aim[HeadYaw] = std::clamp(math::radToDeg(std::atan2(way.x, way.z)), -105.f, 105.f) * mix(1.f, 0.4f, saturate(v / 4.f));
            aim[HeadPitch] += std::clamp(math::radToDeg(std::atan2(way.y, far)), -22.f, 22.f);
        } else {
            aim[HeadYaw] += yawTo, aim[HeadPitch] += nod, aim[HeadRoll] += tilt;
        }
        aim[HeadYaw] += 14.f * turning;

        blink -= dt;
        if (blink < -0.20f) blink = dice.nextFloat() < 0.15f ? 0.2f : dice.nextFloat(2.f, 7.f);

        // Each ear has a mind of its own, but both go where it watches.
        for (size_t k = 0; k < 2; ++k) {
            earNext[k] -= dt;
            if (earNext[k] <= 0.f) {
                const bool still = doing == Act::Watch && !grazes;
                earTo[k] = still ? dice.nextFloat(-8.f, 6.f) : (dice.nextFloat() < 0.4f ? 0.f : dice.nextFloat(-70.f, 12.f));
                earNext[k] = dice.nextFloat(0.5f, 4.f);
            }
            ears[k] += (earTo[k] - ears[k]) * std::min(1.f, 14.f * dt);
        }
        flick -= dt;
        if (flick <= 0.f && flicking < 0.f) flicking = 0.f, flick = dice.nextFloat(2.f, 9.f);
        if (flicking >= 0.f && (flicking += dt) > 0.7f) flicking = -1.f;

        // It tears the grass off with a jerk, and chews on what it has.
        float open = 0.f;
        if (grazes) {
            const float bite = std::sin(2.f * PI * 1.15f * time);
            open = 5.f * std::max(bite, 0.f);
            aim[HeadPitch] += 5.f * bite, aim[HeadYaw] += 4.f * std::sin(2.f * PI * 0.31f * time);
        } else if (!roars && v < 0.3f) {
            chewing -= dt;
            if (chewing <= 0.f) chew = chew > 0.f ? 0.f : 1.f, chewing = chew > 0.f ? dice.nextFloat(3.f, 8.f) : dice.nextFloat(2.f, 9.f);
            if (doing == Act::Watch) chew = 0.f;
            open = chew * (2.4f + 2.4f * std::sin(2.f * PI * 1.5f * time));
        }
        if (roars) {
            // In long breaths, out and in again.
            const float breath = std::fmod(time, 3.4f), call = ramp(0.2f, 0.7f, breath) * ramp(3.0f, 2.4f, breath);
            aim[Mouth] *= call, aim[HeadPitch] += 9.f * call - 4.f, aim[LowPitch] += 5.f * (1.f - call);
        }
        jaw += (open - jaw) * std::min(1.f, 22.f * dt);
    }

    void spring(float dt) {
        for (size_t i = 0; i < now.size(); ++i) {
            const bool head = i == HeadPitch || i == HeadYaw || i == HeadRoll;
            const float quick = head ? 6.5f : (i == Mouth ? 11.f : (doing == Act::Watch && i != Drop ? 7.f : mix(3.6f, 7.f, saturate(speed / 4.f))));
            rate[i] += (quick * quick * (aim[i] - now[i]) - 2.f * 0.95f * quick * rate[i]) * dt;
            now[i] += rate[i] * dt;
        }
    }

    // ---------------------------------------------------------------- the pose

    void set(int joint, const Vector3& where, const Quaternion& q) { place[static_cast<size_t>(joint)] = where, turn[static_cast<size_t>(joint)] = q; }
    [[nodiscard]] Vector3 hung(int child, int parent) const { return place[static_cast<size_t>(parent)] + turn[static_cast<size_t>(parent)] * (rest[static_cast<size_t>(child)] - rest[static_cast<size_t>(parent)]); }
    // A bone from one joint to another, that lies along `way` now.
    void lay(int joint, int next, const Vector3& where, const Vector3& way, const Vector3& across) {
        set(joint, where, along(way, across) * inverse(along(rest[static_cast<size_t>(next)] - rest[static_cast<size_t>(joint)], X)));
    }

    // Into the frame it stands in (cm).
    [[nodiscard]] Vector3 in(const Vector3& p) const { return turned(Y, -yaw) * (p - at) * (1.f / cm); }
    [[nodiscard]] Vector3 out(const Vector3& p) const { return at + turned(Y, yaw) * (p * cm); }

    void trunk(float extra) {
        const auto deg = [&](Measure m) { return math::degToRad(now[m]); };
        const float v = speed / std::sqrt(size), moves = ramp(0.15f, 0.8f, v), walk = moves * (1.f - trot), trots = trot * (1.f - gallop), round = 2.f * PI * stride;
        const float slope = 0.9f * std::atan2(front - back, (soles[0].z - soles[2].z) * cm);
        // Up and down twice in a stride, once in a gallop, in which its back opens and shuts too.
        // In a walk the withers are highest over each front leg as it stands upright, and the hips over each hind one: it rocks.
        const float rise = walk * 0.4f * std::cos(2.f * round - 2.8f) + trots * 2.6f * std::cos(2.f * round - 6.0f) + gallop * mix(3.5f, 5.f, fast()) * std::cos(round + 0.35f);
        // In a gallop its croup is up while its front legs carry.
        const float rock = walk * 1.3f * std::cos(2.f * round - 1.4f) + gallop * (mix(4.5f, 7.f, fast()) * std::cos(round - 0.8f) - 2.f * fast()), shut = gallop * mix(0.7f, 1.f, fast()) * std::cos(round);
        const float bend = std::clamp(0.30f * turning / std::max(v, 0.8f), -0.35f, 0.35f), roll = -std::clamp(0.055f * turning * speed, -0.28f, 0.28f);
        const float swings = 0.035f * (walk + 0.5f * trots) * std::sin(round);

        const float pitch = deg(TrunkPitch) + slope + math::degToRad(rock);
        const Quaternion lean = turned(Z, roll);
        set(Rig::Pelvis, rest[Rig::Pelvis], pitched(pitch + 0.15f * shut));
        const auto follow = [&](int child, int parent, float up) { set(child, hung(child, parent), turn[static_cast<size_t>(parent)] * pitched(up)); };
        follow(Rig::Loin, Rig::Pelvis, -0.13f * shut);
        follow(Rig::Back, Rig::Loin, -0.07f * shut);
        follow(Rig::Chest, Rig::Back, 0.05f * shut + deg(ChestPitch));
        follow(Rig::NeckLow, Rig::Chest, deg(LowPitch) + extra - 0.5f * slope - 0.75f * math::degToRad(rock));
        follow(Rig::NeckMid, Rig::NeckLow, deg(MidPitch) + 0.35f * extra);
        follow(Rig::NeckTop, Rig::NeckMid, deg(TopPitch));
        // Its nod goes with its steps: the head is lowest when one front leg alone carries, which spares the animal work (Loscher
        // et al., Timing of head movements is consistent with energy minimization in walking ungulates, 2016).
        const float nods = math::degToRad(walk * (body->params.kind == DeerKind::Stag ? -3.4f : -4.4f) * std::cos(2.f * round - 1.4f));
        for (const int b : {Rig::NeckLow, Rig::NeckMid, Rig::NeckTop}) turn[static_cast<size_t>(b)] = turn[static_cast<size_t>(b)] * pitched(0.5f * nods);

        // All of that lies in the plane it goes in. Now it turns out of it, each bone farther than the one before.
        const float look = deg(HeadYaw);
        constexpr std::array<int, 8> spine{Rig::Pelvis, Rig::Loin, Rig::Back, Rig::Chest, Rig::NeckLow, Rig::NeckMid, Rig::NeckTop, Rig::Head};
        constexpr std::array<float, 8> bends{-1.f, -0.5f, 0.f, 0.7f, 1.2f, 1.5f, 1.7f, 0.f}, looks{0.f, 0.f, 0.02f, 0.07f, 0.30f, 0.55f, 0.80f, 1.f};
        const std::array<float, 8> sways{swings, 0.4f * swings, 0.f, -0.5f * swings, 0.f, 0.f, 0.f, 0.f};
        std::array<Vector3, 8> piece;// from each to the next, in the frame of the first
        for (size_t i = 0; i + 1 < spine.size(); ++i) piece[i] = rest[static_cast<size_t>(spine[i + 1])] - rest[static_cast<size_t>(spine[i])];
        Vector3 joint = place[Rig::Pelvis];
        for (size_t i = 0; i < spine.size(); ++i) {
            const Quaternion flat = i + 1 < spine.size() ? turn[static_cast<size_t>(spine[i])] : pitched(deg(HeadPitch) + math::degToRad(20.f) + 0.5f * slope * (now[Down] > 0.5f ? 1.6f : 0.6f));
            Quaternion q = turned(Y, bends[i] * bend + looks[i] * look + sways[i]) * flat;
            if (i < 4) q = lean * q;
            if (i + 1 == spine.size()) q = q * turned(Z, deg(HeadRoll));
            set(spine[i], joint, q);
            joint = joint + q * piece[i];
        }
        // Held by the middle of its back.
        const Vector3 held = rest[Rig::Back] + Vector3(sway + 1.2f * walk * std::sin(round), rise - now[Drop] - 2.2f * trots - 3.f * gallop, 0.f) - place[Rig::Back];
        for (const int b : spine) place[static_cast<size_t>(b)] += held;
    }

    void head() {
        const Quaternion& q = turn[Rig::Head];
        const float open = math::degToRad(now[Mouth] + jaw);
        set(Rig::Jaw, hung(Rig::Jaw, Rig::Head), q * pitched(-open));
        const float shut = blink < 0.f ? std::sin(PI * saturate(-blink / 0.20f)) : 0.f;
        const Vector3 &ear = body->rig.ear, axis = body->rig.lids * -1.f;
        for (int k = 0; k < 2; ++k) {
            const float side = k == 0 ? 1.f : -1.f;
            // An ear turns about its own length, and lies back.
            const Vector3 length{side * ear.x, ear.y, ear.z};
            const float own = math::degToRad(ears[static_cast<size_t>(k)] * saturate(now[Ears] + 0.2f)), lies = (1.f - now[Ears]) * 0.95f;
            set(Rig::EarLeft + k, hung(Rig::EarLeft + k, Rig::Head), q * turned(unit(Vector3(0.f, 1.f, -0.15f)), side * lies) * turned(length, -side * own));
            // The lid comes down over the ball from above, about the line along the eye.
            set(Rig::LidLeft + k, hung(Rig::LidLeft + k, Rig::Head), q * turned({axis.x, side * axis.y, side * axis.z}, 1.5f * shut));
        }
    }

    // How it holds a hoof: the way the sole is tipped, heel up, and how far the pastern is bent back over it.
    struct Hold {
        Vector3 joint;// the fetlock
        Quaternion hoof, pastern;
    };
    [[nodiscard]] Hold holds(size_t f, float heel, float bent) const {
        const Hoof& h = hooves[f];
        const int hoof = isHind(f) ? Rig::HindHoofLeft + 5 * static_cast<int>(f % 2) : Rig::HoofLeft + 6 * static_cast<int>(f % 2), pastern = hoof - 1;
        const Vector3 sole = in(h.at), up = turned(Y, -yaw) * h.up;
        const float heading = wrapped(h.yaw - yaw);
        const Vector3 way = turned(Y, heading) * Z;
        const Quaternion flat = along(way - up * way.dot(up), cross(up, way));
        const Quaternion tipped = flat * pitched(-heel);
        // It tips over its toe.
        const Vector3 toe{0.f, 0.f, 4.5f}, middle = sole + flat * toe - tipped * toe;
        Hold r;
        r.hoof = tipped;
        const Vector3 coronet = middle + tipped * (rest[static_cast<size_t>(hoof)] - soles[f]);
        r.pastern = flat * pitched(-0.45f * heel + bent);
        r.joint = coronet + r.pastern * (rest[static_cast<size_t>(pastern)] - rest[static_cast<size_t>(hoof)]);
        return r;
    }

    // How far a hoof is through the time it carries, and how much weight is on it.
    [[nodiscard]] std::pair<float, float> bears(size_t f) const {
        const Hoof& h = hooves[f];
        const float v = speed / std::sqrt(size);
        if (!h.down || v < 0.15f) return {0.f, 0.f};
        const float u = saturate(h.phase / gait().carries[f / 2]);
        return {u, std::sin(PI * u) * ramp(1.2f, 6.f, v)};
    }

    void legs() {
        const Quaternion& chest = turn[Rig::Chest];
        const float v = speed / std::sqrt(size);
        for (size_t f = 0; f < 4; ++f) {
            const Hoof& h = hooves[f];
            const int side = static_cast<int>(f % 2);
            const auto [through, weight] = bears(f);
            const float swing = h.down ? 0.f : std::sin(PI * std::pow(h.t, 0.72f)), early = h.down ? 0.f : std::sin(PI * std::pow(h.t, 0.55f)), strong = ramp(0.f, 14.f, h.lift / cm);
            const float leaves = h.down ? ramp(0.72f, 1.f, through) * ramp(0.2f, 0.9f, v) : 0.f, lately = h.down ? 0.f : ramp(0.35f, 0.f, h.t) * ramp(0.2f, 0.9f, v);
            // The hoof is folded back under as it leaves, and is flat again well before it lands.
            float heel = 0.55f * std::max(leaves, lately) + early * (isHind(f) ? 0.95f : 1.2f) * strong;
            const float bent = -0.85f * early * strong + 0.30f * weight;
            const Vector3 across = turned(Y, 0.6f * wrapped(h.yaw - yaw)) * X;

            if (!isHind(f)) {
                const int blade = Rig::BladeLeft + 6 * side, arm = blade + 1, fore = blade + 2, shin = blade + 3, pastern = blade + 4, hoof = blade + 5;
                const auto length = [&](int a, int b) { return (rest[static_cast<size_t>(b)] - rest[static_cast<size_t>(a)]).length(); };
                const float upper = length(arm, fore), a = length(fore, shin), b = length(shin, pastern);
                // Elbow and wrist bend together as the hoof comes forward: a horse's elbow shuts to some 58 degrees and its
                // wrist to 31 by hand, 53 and 61 as it swims (Kinematic Analysis During Straight Line Free Swimming in Horses:
                // Part 1, doi 10.3389/fvets.2021.752375, 2021). While it carries the wrist is straight.
                constexpr float kLeast = 0.35f, kMost = 2.06f;// how far the elbow is bent
                const float folds = h.down ? 0.f : ramp(0.f, 0.2f, h.t) * ramp(1.f, 0.72f, h.t) * strong;
                struct Chain {
                    float fold, lower, before, far;// the wrist's bend, from elbow to fetlock, how far the forearm is ahead of that, and from shoulder to fetlock
                };
                const auto bend = [&](float elbow) {
                    Chain r{};
                    r.fold = folds * 1.47f * std::max(elbow - 0.6f, 0.f);
                    r.lower = std::sqrt(a * a + b * b + 2.f * a * b * std::cos(r.fold));
                    r.before = std::atan2(b * std::sin(r.fold), a + b * std::cos(r.fold));
                    r.far = std::sqrt(upper * upper + r.lower * r.lower + 2.f * upper * r.lower * std::cos(elbow - r.before));
                    return r;
                };
                Hold hold = holds(f, heel, bent);
                // The blade swings with the leg, about its upper end, and gives way up and down.
                const Vector3 top = hung(blade, Rig::Chest);
                const float reachOut = hold.joint.z - (top.z + (rest[static_cast<size_t>(pastern)].z - rest[static_cast<size_t>(blade)].z));
                const Quaternion swung = chest * pitched(std::clamp(0.0085f * reachOut, -0.33f, 0.33f));
                const Vector3 toArm = rest[static_cast<size_t>(arm)] - rest[static_cast<size_t>(blade)];
                Vector3 joint = top + swung * toArm;
                const float most = bend(kLeast).far;
                for (int i = 0; i < 8 && (hold.joint - joint).length() > most; ++i) heel += 0.11f, hold = holds(f, heel, bent);
                Vector3 way = hold.joint - joint;
                const float over = std::max(way.length() - most, 0.f);
                // It gives way down to a leg that is too far off, and up between the shoulders over one that carries.
                const float under = h.down ? std::max(bend(1.2f).far - way.length(), 0.f) : 0.f;
                const Vector3 give = unit(way) * (std::min(over, 9.f) - 7.f * (1.f - std::exp(-under / 9.f)));
                joint += give, way = hold.joint - joint;
                set(blade, top + give, swung);
                const float d = std::clamp(way.length(), bend(kMost).far, most);
                float low = kLeast, high = kMost;// straighter is longer
                for (int i = 0; i < 18; ++i) {
                    const float k = 0.5f * (low + high);
                    (bend(k).far > d ? low : high) = k;
                }
                const auto [fold, lower, before, far] = bend(0.5f * (low + high));
                way = unit(way);
                const float x = (d * d + upper * upper - lower * lower) / (2.f * d), y = std::sqrt(std::max(upper * upper - x * x, 0.f));
                const Vector3 backward = unit(cross(way, across));// square to the leg in the plane it bends in, the elbow's way
                const Vector3 pole = backward.z < 0.f ? backward : backward * -1.f;
                const Vector3 elbow = joint + way * x + pole * y, foot = joint + way * d;
                lay(arm, fore, joint, elbow - joint, across);
                const Vector3 down = unit(foot - elbow);
                const Vector3 forward = unit(pole * -1.f + down * down.dot(pole));
                const Vector3 wrist = elbow + (down * std::cos(before) + forward * std::sin(before)) * a;
                lay(fore, shin, elbow, wrist - elbow, across);
                lay(shin, pastern, wrist, foot - wrist, across);
                set(pastern, foot, hold.pastern);
                set(hoof, hung(hoof, pastern), hold.hoof);
            } else {
                const int thigh = Rig::ThighLeft + 5 * side, gaskin = thigh + 1, hock = thigh + 2, pastern = thigh + 3, hoof = thigh + 4;
                const Vector3 hip = hung(thigh, Rig::Pelvis);
                const auto flatOf = [&](int from, int to) { const Vector3 d = rest[static_cast<size_t>(to)] - rest[static_cast<size_t>(from)]; return Vector3(0.f, d.y, d.z); };
                const float a = (rest[static_cast<size_t>(gaskin)] - rest[static_cast<size_t>(thigh)]).length(), b = (rest[static_cast<size_t>(hock)] - rest[static_cast<size_t>(gaskin)]).length(), c = (rest[static_cast<size_t>(pastern)] - rest[static_cast<size_t>(hock)]).length();
                const auto between = [&](const Vector3& p, const Vector3& q) { return std::acos(std::clamp(unit(p).dot(unit(q)), -1.f, 1.f)); };
                // How far stifle and hock are bent at rest. They bend together: tendons tie the one to the other. As the leg is
                // drawn up the hock shuts most. A horse's stifle comes to some 60 degrees and its hock to 44 (Santosuosso et al.,
                // Kinematic Analysis During Straight Line Free Swimming in Horses: Part 2, 2022).
                const float stifle = between(flatOf(thigh, gaskin), flatOf(gaskin, hock)), heelBend = between(flatOf(gaskin, hock), flatOf(hock, pastern));
                struct Chain {
                    float y0, z0, y1, z1, y2, z2;// down the leg and forward: the ends of its three bones
                };
                const auto bend = [&](float k) {
                    // The thigh points forward by nothing here, the shank turns back from it and the hock forward again.
                    const float more = std::max(k - 1.f, 0.f), s = stifle * (std::min(k, 1.f) + 0.45f * more), h2 = heelBend * (std::min(k, 1.f) + 2.f * more);
                    Chain r{};
                    r.y0 = a, r.z0 = 0.f;
                    r.y1 = r.y0 + b * std::cos(s), r.z1 = r.z0 - b * std::sin(s);
                    r.y2 = r.y1 + c * std::cos(s - h2), r.z2 = r.z1 - c * std::sin(s - h2);
                    return r;
                };
                const auto far = [&](const Chain& r) { return std::hypot(r.y2, r.z2); };
                Hold hold = holds(f, heel, bent);
                const float most = far(bend(0.22f));
                for (int i = 0; i < 9 && (hold.joint - hip).length() > most; ++i) heel += 0.11f, hold = holds(f, heel, bent);
                const float d = std::min((hold.joint - hip).length(), most);
                float low = 0.2f, high = 2.1f;// straighter is longer
                for (int i = 0; i < 18; ++i) {
                    const float k = 0.5f * (low + high);
                    (far(bend(k)) > d ? low : high) = k;
                }
                const Chain r = bend(0.5f * (low + high));
                const Vector3 way = unit(hold.joint - hip);
                Vector3 forward = unit(cross(across, way));
                if (forward.z < 0.f) forward = forward * -1.f;
                const float tip = std::atan2(r.z2, r.y2);
                const auto spot = [&](float y, float z) {
                    const float cy = y * std::cos(tip) + z * std::sin(tip), cz = z * std::cos(tip) - y * std::sin(tip);
                    return hip + way * cy + forward * cz;
                };
                const Vector3 knee = spot(r.y0, r.z0), ankle = spot(r.y1, r.z1), foot = spot(r.y2, r.z2);
                lay(thigh, gaskin, hip, knee - hip, across);
                lay(gaskin, hock, knee, ankle - knee, across);
                lay(hock, pastern, ankle, foot - ankle, across);
                set(pastern, foot, hold.pastern);
                set(hoof, hung(hoof, pastern), hold.hoof);
            }
        }
    }

    void tail() {
        const float wag = flicking >= 0.f ? std::sin(2.f * PI * 3.2f * flicking) * std::sin(PI * std::min(flicking / 0.7f, 1.f)) : 0.f;
        const float up = math::degToRad(now[TailUp]) + 0.25f * std::abs(wag);
        const Quaternion q = turn[Rig::Pelvis] * pitched(body->rig.tail - up) * turned(Y, 0.55f * wag);
        set(Rig::Tail, hung(Rig::Tail, Rig::Pelvis), q);
        set(Rig::TailTip, hung(Rig::TailTip, Rig::Tail), q * pitched(-0.5f * up) * turned(Y, 0.5f * wag));
    }

    // The loose skin before the knees: it goes some of the way with them, and next to nothing for a small step.
    void flanks() {
        for (const int side : {0, 1}) {
            const int flank = Rig::FlankLeft + side, knee = Rig::GaskinLeft + 5 * side;
            const Quaternion& q = turn[Rig::Loin];
            const Vector3 there = hung(flank, Rig::Loin);
            Vector3 off = q.clone().invert() * (place[static_cast<size_t>(knee)] - there);
            off *= 0.45f * ramp(3.f, 20.f, off.length());
            off.y *= 0.4f;
            off.x += (side == 0 ? 0.3f : -0.3f) * std::max(off.z, 0.f);// pushed together it swells
            set(flank, there + q * off, q);
        }
    }

    void solve() {
        trunk(math::degToRad(reach));
        head();
        legs();
        flanks();
        tail();
    }

    // To the grass: the neck goes down as far as it takes.
    void graze(float dt) {
        if (now[Down] < 0.05f) {
            reach *= std::exp(-6.f * dt);
            return;
        }
        const Vector3 nose = place[Rig::Head] + turn[Rig::Head] * (muzzle - rest[Rig::Head]), there = out(nose);
        const float off = solid(there) / cm - 4.f;
        reach = std::clamp(reach - now[Down] * std::clamp(off, -20.f, 20.f) * 6.f * dt, -34.f, 34.f);
    }

    void write() {
        const float breath = 1.f + 0.010f * std::sin(2.f * PI * mix(0.35f, 1.6f, gallop) * time);
        const Quaternion facing = turned(Y, yaw);
        for (size_t i = 0; i < bones.size(); ++i) {
            const bool ribs = i == Rig::Back;
            bones[i]->position.copy(out(place[i]));
            bones[i]->quaternion.copy(facing * turn[i]);
            bones[i]->scale.set(ribs ? breath : 1.f, ribs ? breath : 1.f, 1.f);
        }
        lod->position.copy(out(place[Rig::Back]));
    }

    void update(float dt) {
        // In short steps, so that it moves alike at any rate of frames.
        const int steps = std::clamp(static_cast<int>(std::ceil(dt / 0.0085f)), 1, 30);
        const float h = std::min(dt, 0.25f) / static_cast<float>(steps);
        for (int i = 0; i < steps; ++i) {
            decide(h);
            steer(h);
            fidget(h);
            spring(h);
            step(h);
            sway += (1.3f * std::sin(0.43f * time) * ramp(0.6f, 0.f, speed) - sway) * std::min(1.f, 2.f * h);
            solve();
            graze(h);
        }
        write();
    }

    void settle() {
        now = aim = posture(doing);
        rate = {};
        speed = turning = trot = gallop = stride = reach = creep = 0.f;
        going = false;
        const float half = 0.5f * (soles[0].z - soles[2].z) * cm;
        front = onto(at + ahead(yaw) * half).y, back = onto(at - ahead(yaw) * half).y;
        at.y = 0.5f * (front + back);
        for (size_t f = 0; f < 4; ++f) {
            Hoof& h = hooves[f];
            h = Hoof{};
            h.at = h.from = h.to = belongs(f, at, yaw);
            h.up = h.upFrom = h.upTo = normal(h.at);
            h.yaw = h.yawFrom = h.yawTo = yaw;
        }
        for (int i = 0; i < 60; ++i) solve(), graze(0.03f);
        solve();
        write();
    }
};

Deer::Deer(const DeerParams& params, Solid solid): Deer(made(params), std::move(solid), params.seed) {}

Deer::Deer(std::shared_ptr<const DeerBody> body, Solid solid, std::uint64_t seed) {

    if (!body) throw std::invalid_argument("Deer: there is no body");
    pimpl_ = std::make_unique<Impl>(std::move(body), std::move(solid), seed);
    auto& d = *pimpl_;
    // As in DeerRig::Joint.
    constexpr std::array<const char*, DeerRig::count> names{
            "pelvis", "loin", "back", "chest", "neck_low", "neck_mid", "neck_top", "head", "jaw", "l_ear", "r_ear", "l_lid", "r_lid",
            "l_blade", "l_arm", "l_forearm", "l_shin", "l_pastern", "l_hoof", "r_blade", "r_arm", "r_forearm", "r_shin", "r_pastern", "r_hoof",
            "l_thigh", "l_gaskin", "l_hock", "l_hind_pastern", "l_hind_hoof", "r_thigh", "r_gaskin", "r_hock", "r_hind_pastern", "r_hind_hoof",
            "tail", "tail_tip", "l_flank", "r_flank"};
    std::vector<Matrix4> inverses;
    for (size_t j = 0; j < names.size(); ++j) {
        const Vector3& r = d.body->rig.rest[j];
        auto bone = Bone::create();
        bone->name = names[j];
        inverses.push_back(Matrix4().makeTranslation(-r.x, -r.y, -r.z));
        d.bones.push_back(bone);
        add(bone);
    }
    const auto skeleton = Skeleton::create(d.bones, inverses);
    d.lod = LOD::create();
    constexpr std::array<float, 4> from{0.f, 7.f, 16.f, 45.f};
    for (size_t l = 0; l < d.body->levels.size(); ++l) {
        auto level = Group::create();
        const auto& parts = d.body->levels[l];
        for (const auto& [geometry, material] : {std::pair{parts.skin, d.body->skin}, std::pair{parts.fur, d.body->fur}, std::pair{parts.eyes, d.body->eyes}}) {
            if (!geometry) continue;
            auto mesh = SkinnedMesh::create(geometry, material);
            // Its bones say where it is, whatever it hangs under.
            mesh->bind(skeleton, Matrix4());
            mesh->receiveShadow = true;
            // The body casts the shadow of both: a hair's own lies right beside it on the skin, black and as broad as the hair.
            mesh->castShadow = geometry != parts.fur;
            if (geometry == parts.fur) mesh->setRayCastShadow(false);
            level->add(mesh);
        }
        d.lod->addLevel(level, from[l] * d.size, 0.12f);
    }
    add(d.lod);
    place({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f});
}

Deer::~Deer() = default;

void Deer::place(const Vector3& at, const Vector3& heading) {

    auto& d = *pimpl_;
    clear();
    d.left = 0.f;
    d.doing = Act::Stand;
    d.at = at;
    if (std::hypot(heading.x, heading.z) > 1e-6f) d.yaw = std::atan2(heading.x, heading.z);
    d.settle();
}

Deer& Deer::act(Act what, float seconds) {

    Task t;
    t.act = what;
    t.seconds = seconds;
    pimpl_->tasks.push_back(t);
    return *this;
}

Deer& Deer::go(const std::vector<Vector3>& way, float speed) {

    for (size_t i = 0; i < way.size(); ++i) {
        Task t;
        t.to = way[i];
        t.speed = std::clamp(speed, 0.2f, 18.f);
        t.last = i + 1 == way.size();
        pimpl_->tasks.push_back(t);
    }
    return *this;
}

void Deer::clear() {

    pimpl_->tasks.clear();
    pimpl_->left = 0.f;
}

bool Deer::busy() const { return !pimpl_->tasks.empty() || pimpl_->left > 0.f || pimpl_->speed > 0.02f; }

void Deer::watch(const std::optional<Vector3>& what) { pimpl_->target = what; }

void Deer::update(float dt) {

    if (dt > 0.f) pimpl_->update(dt);
}

Vector3 Deer::joint(DeerRig::Joint which) const { return pimpl_->bones[static_cast<size_t>(which)]->position; }

Vector3 Deer::sole(int foot) const { return pimpl_->hooves.at(static_cast<size_t>(foot)).at; }

bool Deer::planted(int foot) const { return pimpl_->hooves.at(static_cast<size_t>(foot)).down; }

float Deer::speed() const { return pimpl_->speed; }

const DeerBody& Deer::body() const { return *pimpl_->body; }

LOD& Deer::levels() { return *pimpl_->lod; }
