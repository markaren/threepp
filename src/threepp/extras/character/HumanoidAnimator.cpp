#include "threepp/extras/character/HumanoidAnimator.hpp"

#include "CrawlGait.hpp"
#include "HumanoidRigData.hpp"
#include "LadderRoute.hpp"
#include "Lying.hpp"
#include "ObstacleRoute.hpp"
#include "SeatRoute.hpp"

#include <utility>

using namespace threepp;
using namespace threepp::character;

namespace {

    using Rig = HumanoidRig;

    constexpr int kRight = Rig::ClavicleR - Rig::ClavicleL;

    // ------------------------------------------------------------------ the gait, by speed
    // Speeds are those of a person with 0.85 m legs; other sizes are scaled before they get here.

    // How far from walking to running, 0 to 1.
    float runShare(float v) { return smooth(1.85f, 2.55f, v); }

    // Strides (two steps) per second. `brisk`, 0 to 1: the shorter, quicker steps of a stair, a bend or
    // a sidestep, against those of somebody walking straight ahead.
    float cadence(float v, float run, float brisk = 0.f) {
        const float walk = mix(0.37f + 0.394f * v, 0.55f + 0.375f * v, std::max(brisk, smooth(1.85f, 2.2f, v)));// and shortly before it runs
        const float jog = 1.15f + 0.04f * v + 0.008f * v * v;
        return mix(walk, jog, run);
    }

    // The share of a stride a foot is on the ground.
    float duty(float v, float run) {
        return mix(std::clamp(0.700f - 0.066f * v, 0.56f, 0.68f), std::clamp(0.485f - 0.044f * v, 0.23f, 0.42f), run);
    }

    // Walking forwards, all of it is fitted to the hip, knee and foot angles of people at 0.9 to 1.45 m/s
    // with the hips at the height that walkHips() gives.
    // How far the foot pitches, in degrees: toes up as it lands, heel up as it leaves.
    float walkLanding(float v) { return (11.5f + 9.6f * v) * smooth(0.f, 0.6f, v); }
    float walkPush(float v) { return (34.9f + 29.1f * v) * smooth(0.05f, 0.7f, v); }
    // The share of the landing's pitch that is left over the time it is on the ground; then the heel comes up as far as the leg takes it ...
    const Curve<6> kWalkDown{{0.f, 0.045f, 0.09f, 0.14f, 0.2f, 0.28f}, {1.f, 0.504f, 0.217f, 0.063f, 0.f, 0.f}};
    // ... and the pitch through the air as a share of the push, toes up. pitchFeet() leads its end over into the pitch it lands with.
    const Curve<10> kWalkSwing{{0.f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.72f, 0.86f, 1.f}, {-1.f, -1.171f, -0.984f, -0.790f, -0.485f, -0.185f, 0.022f, 0.155f, 0.253f, 0.372f}};
    // How far the back leg still reaches, as a share of its length: its knee bends to 35 degrees while the
    // toes push, and the heel comes up as far as that takes.
    const Curve<6> kWalkGives{{0.4f, 0.58f, 0.7f, 0.8f, 0.9f, 1.f}, {0.9943f, 0.9985f, 0.9985f, 0.9962f, 0.9845f, 0.9569f}};
    // Up a stair or a slope a foot lands flat and rolls up to its toes early, and the body comes over a bent knee:
    // the pitch over the time it is on the ground, and through the air.
    const Curve<4> kClimbStance{{0.55f, 0.73f, 0.88f, 1.f}, {0.f, -11.f, -34.f, -58.f}};
    const Curve<6> kClimbSwing{{0.f, 0.12f, 0.38f, 0.60f, 0.84f, 1.f}, {-58.f, -60.f, -27.f, -2.f, 13.f, 17.f}};
    // How far a foot in the air has come and how high it is, as a share of the most.
    const Curve<11> kWalkAlong{{0.f, 0.05f, 0.12f, 0.22f, 0.34f, 0.46f, 0.58f, 0.7f, 0.82f, 0.92f, 1.f}, {0.f, 0.01f, 0.041f, 0.121f, 0.263f, 0.465f, 0.678f, 0.836f, 0.935f, 0.98f, 1.f}};
    const Curve<11> kWalkRaise{{0.f, 0.05f, 0.12f, 0.22f, 0.34f, 0.46f, 0.58f, 0.7f, 0.82f, 0.92f, 1.f}, {0.f, 0.14f, 0.554f, 0.999f, 0.875f, 0.375f, 0.200f, 0.190f, 0.205f, 0.135f, 0.f}};
    // A foot lands this share of its time on the ground ahead of the body, times the speed.
    constexpr float kWalkLands = 0.4f;
    float walkClearance(float v) { return std::max(0.03f, 0.024f + 0.040f * v); }

    // Where the hips are, in metres over standing. The body rides over the leg it stands on like a pendulum
    // turned over: highest in the middle, lowest while both feet are down. `far`: how far ahead of the body
    // a foot lands. `p`: the stride since the middle of a leg's time on the ground.
    float walkHips(float far, float p) {
        const float w = 2.f * math::TWO_PI * p;
        return far * far * (-0.155f + 0.144f * std::cos(w + 0.467f) - 0.002f * std::cos(2.f * w) + 0.012f * std::sin(2.f * w));
    }

    // Pitch of the foot in degrees, toes up, over the time it is on the ground ...
    const Curve<5> kRunStance{{0.f, 0.12f, 0.42f, 0.72f, 1.f}, {4.f, 0.f, 0.f, -27.f, -64.f}};
    // ... and through the air.
    const Curve<9> kRunSwing{{0.f, 0.10f, 0.22f, 0.38f, 0.50f, 0.62f, 0.74f, 0.86f, 1.f}, {-64.f, -88.f, -87.f, -88.f, -72.f, -38.f, -9.f, 15.f, 4.f}};

    // Running forwards, how far a foot in the air has come and how high it is, as a share of the most.
    // It stays behind while the heel comes up and passes the other leg in the second half: fitted to the
    // hip and knee angles of runners. From 2.8 to 5.5 m/s the knee bends 100 to 120 degrees and the thigh
    // comes 47 to 61 degrees ahead.
    const Curve<8> kRunAlong{{0.f, 0.13f, 0.30f, 0.50f, 0.68f, 0.82f, 0.92f, 1.f}, {0.f, 0.054f, 0.206f, 0.438f, 0.708f, 0.915f, 0.985f, 1.f}};
    const Curve<9> kRunRaise{{0.f, 0.10f, 0.20f, 0.34f, 0.50f, 0.64f, 0.78f, 0.90f, 1.f}, {0.f, 0.365f, 0.723f, 1.f, 0.766f, 0.46f, 0.39f, 0.28f, 0.f}};

    // Backwards the toes touch first and the heel leaves last.
    const Curve<4> kBackStance{{0.f, 0.18f, 0.80f, 1.f}, {-16.f, 0.f, 0.f, 9.f}};
    const Curve<4> kBackSwing{{0.f, 0.30f, 0.70f, 1.f}, {9.f, 2.f, -10.f, -16.f}};

    struct FootState {

        Vector3 base;// on the sole, under the ankle
        Vector3 normal{0.f, 1.f, 0.f};
        float yaw = 0.f;
        float pitch = 0.f;// radians, toes up
        float toes = 0.f; // how far the toes are bent up from the foot
        bool planted = true;

        // the step under way
        Vector3 from, to, fromNormal, toNormal;
        float fromYaw = 0.f, toYaw = 0.f;
        float turns = 0.f;    // how far off the hips it is as it lands
        float start = 0.f;// its phase when it left the ground
        float progress = 0.f;
        float lift = 0.f;
        float wait = 0.f;     // share of the step spent going up before going forward
        float early = 0.f;    // ... and going down after it
        float remaining = 0.f;// seconds to the landing
        float off = 0.f;      // how far the plan has moved from where it is going
        float waits = 0.f;    // how much it slows down to get there, 0 to 1
        float side = 0.f;     // how far left of the body it was when it left the ground
        float across = 0.f;   // ... and how far it is on its way
        Vector3 round;        // how far it goes round the other foot, where one of them is turned
        float leftPitch = 0.f, landPitch = 0.f;
        float bent = 0.f;     // how far the shin leaned over it in the last pose
        float tips = 0.f;     // ... and how far its heel is up for that, in the air
        float stands = 1.f;            // seconds since it landed
        float shown = 0.f, rolls = 0.f;// the pitch it stands with, and how fast that changes
        Vector3 moves;                 // how fast the place where it lands is being moved
        float pushed = 0.f;            // whether it rolled up to its toes before it left, 0 to 1
        float knee = 0.f;              // how far the knee is bent at least, trailing in the air
        float high = 0.f;              // how far it still has to come down after it should have landed
        float hurries = 0.f;           // 1: it may take two tall treads at once
        bool aimed = false;// has a target
    };

    // The pose that is solved: each joint's rotation in the root's frame, away from the rest pose.
    struct Pose {
        Vector3 pelvis;
        std::array<Quat, Rig::JointCount> joint;
    };

    struct ArmPose {
        float swing = 0.f, spread = 0.f, elbow = 0.f, twist = 0.f;// radians
        float wrist = 0.f, turn = 0.f;
        float shrug = 0.f, reach = 0.f;// of the collarbone: up, forward
    };

    // An arm from its shoulder: the directions of its halves, and which way each of them folds.
    struct Arm {

        Vector3 arm, fore, fold, foreFold, wrist;

        // With the wrist at `a`, or as near as it reaches, and the elbow pointing to `elbow`.
        static Arm to(Vector3 a, const Vector3& elbow, float l1, float l2) {
            const float dist = std::clamp(a.length(), std::abs(l1 - l2) + 0.12f * (l1 + l2), 0.992f * (l1 + l2));
            a = normalized(a, {0.f, -1.f, 0.f});
            const Vector3 bend = orthogonal(elbow, a, {0.f, 0.f, -1.f});
            const float c = std::clamp((l1 * l1 + dist * dist - l2 * l2) / (2.f * l1 * dist), -1.f, 1.f);
            Arm out;
            out.arm = normalized(a * c + bend * std::sqrt(std::max(0.f, 1.f - c * c)));
            out.fore = normalized(a * dist - out.arm * l1, out.arm);
            out.fold = orthogonal(bend * -1.f, out.arm);
            out.finish(l1, l2);
            return out;
        }

        // As its two bones are turned.
        static Arm of(const Quat& upper, const Quat& lower, float l1, float l2) {
            Arm out;
            out.arm = upper * Vector3(0.f, 1.f, 0.f);
            out.fore = lower * Vector3(0.f, 1.f, 0.f);
            out.fold = upper * Vector3(0.f, 0.f, 1.f);
            out.finish(l1, l2);
            return out;
        }

        void finish(float l1, float l2) {
            foreFold = orthogonal(fold * arm.dot(fore) - arm * fold.dot(fore), fore, fold);
            wrist = arm * l1 + fore * l2;
        }

        [[nodiscard]] Quat frame() const { return Quat::aim(fore, foreFold); }
    };

    constexpr float kElbowLag = 0.05f, kHandLag = 0.10f;

    // A gesture under way. On the way in the hand comes `lag` seconds after the upper arm; on the way
    // out it goes first, so that it does not drag over the body.
    struct Playing {

        HumanoidGesture gesture;
        HumanoidGesture::Pose pose;
        float time = 0.f;
        std::optional<float> over;// when it was let go
        float out = 0.f;

        [[nodiscard]] float weight(float lag = 0.f) const {
            const float up = ease((time - lag) / std::max(gesture.in, 1e-3f));
            return over ? up * (1.f - ease((time - *over - (kHandLag - lag)) / std::max(out, 1e-3f))) : up;
        }

        void release(float seconds) {
            if (over) return;
            over = time;
            out = seconds;
        }

        static float ease(float t) {
            t = clamp01(t);
            return t * t * t * (t * (6.f * t - 15.f) + 10.f);
        }
    };

}// namespace

struct HumanoidAnimator::Impl {

    std::unique_ptr<HumanoidRig> rig;
    GroundProbe probe;
    std::function<void(bool, const Vector3&, float)> footstep;

    // --- state
    Motion motion;
    bool started = false;
    float time = 0.f;
    float phase = 0.f;
    bool standing = true;
    float still = 1.f;// seconds since the body last moved
    bool goes = false;// it moves, or is about to
    FootState feet[2];
    float scale = 1.f;// model units to metres

    Follower<float> crouch;
    Follower<float> speed, run, moving;
    Follower<float> eager;// 0 to 1: it runs or is about to
    Follower<Vector3> accel;
    Vector3 lastVelocity;
    Follower<float> hipTurn;
    Follower<float> hips;// heading of the hips, world
    Follower<float> spin;// 0 to 1: how sharply it is about to turn
    Follower<float> sink;// the knee bend of braking, starting hard and spinning round
    Follower<float> inward;// how far the legs lean into a bend, degrees
    float yawRate = 0.f;
    float wayRate = 0.f;// how fast the way it goes turns
    float hurry = 0.f;// 0 to 1: how far the feet are behind in a turn on the spot
    Follower<float> support;// height of the ground the body rests on
    Follower<float> path;   // the motion's own height, without its jumps from tread to tread
    Follower<float> climb;  // rise over run along the way
    Follower<float> drop;   // the pelvis gives way so that both legs reach
    Follower<float> stepping;// 0 to 1: it steps, be it on the spot
    Follower<float> tall;    // how far up (+) or down (-) the step under way goes
    Follower<float> air;
    Follower<Vector3> travel;// direction of travel, body frame, scaled by how much it moves
    float slope = 0.f;       // how steep the ground goes up, rise over run, around where it is about to be
    float quick = 0.f;       // brisk(), as it comes on
    float shorter = 0.f;     // how much too short the ground makes the steps, 0 to 1, as it comes on ...
    float shortens = 0.f;    // ... and for the step under way
    float trails = 0.f;      // how far behind the body a foot comes down
    float turning = 0.f;     // how sharply it is about to turn, 0 to 1, as it comes on
    float loose[2] = {0.f, 0.f};// how much more the fingers of a swinging hand are closed
    float dip = 0.f, dipRate = 0.f;
    float fall = 0.f;// downward speed while in the air
    float clears[2] = {0.f, 0.f};// how far a foot in the air is lifted off what is under it
    bool eases[2] = {false, false};// and whether it is on its way there
    Follower<float> lag;// how far the body is off the motion's height while in the air
    std::optional<float> raised[2];// the pitch a short trailing leg forced on its foot
    bool overdue[2] = {false, false};// left behind so far that it has to step now
    Follower<float> give;            // the landing's knee bend as the upper body feels it
    struct Asked {
        Vector3 body, foot;
        float yaw = 0.f, time = -1e9f;
        bool helps = false;
    } asked[2];// see helps()
    float hipSide = 0.f;             // how far the hips are to the left of the body's place
    // The upper body's own momentum: it swings on when the feet stop, start or turn, and settles.
    float carryPitch = 0.f, carryPitchRate = 0.f, carryRoll = 0.f, carryRollRate = 0.f;// degrees
    // The upper body follows `phase` through this offset, which runs out: the phase jumps where a
    // step begins or the body comes to rest, and the body must not.
    float phaseOffset = 0.f;

    void jumpPhase(float to) {
        phaseOffset = std::remainder(phase + phaseOffset - to, 1.f);
        phase = to;
    }
    bool leftLeads = true;
    std::optional<Vector3> look;
    Follower<float> lookYaw, lookPitch;

    std::vector<Playing> playing;// the last one is the one asked for
    HumanoidGesture::Pose extra; // what they add to the trunk, the head and the hips
    float curled[2] = {0.f, 0.f};
    std::array<float, 5> curl[2]{};

    // --- where a ladder or a car says how the body is held
    struct Given {
        Quat heading;// of what the angles below, and the directions of the hands, are measured from
        Vector3 hips;
        Quat pelvis, chest, head;
        struct {
            Vector3 ankle;
            Quat turn;
            float bend = 0.f;// of the toes
            Vector3 rate;    // of the ankle
        } foot[2];
    };
    std::optional<Given> given;
    struct Grip {
        HumanoidGesture::Hand hand;
        float come = 0.f, turned = 0.f;
        bool close = true;// it gets there close to the body, not round the shoulder
    } grip[2];
    Vector3 knee[2];       // which way the knees are to point, from the heading
    Follower<float> kneesTo;// ... and how much of that counts

    // --- on a ladder
    std::shared_ptr<const LadderRoute> way;
    float climbed = 0.f;
    LadderRoute::Pose holds;
    std::array<LadderRoute::Stand, 2> stands;// where the feet stood when it took hold
    bool stoodLow = true;                    // ... at the foot of the ladder, not on its landing
    Follower<float> ascent;                  // rungs per second
    Follower<float> splay[2];                // how far the knees point outwards

    // --- in a car
    std::shared_ptr<const SeatRoute> seat;
    SeatRoute::Pose sits;
    std::array<SeatRoute::Stand, 2> beside;// where the feet stood or will stand, in the scene
    bool besideKnown = false;
    Follower<float> overBrake;             // see SeatRoute::Controls::over
    bool onBrake = false;
    float seated = 0.f;                    // how far along the way
    Follower<Vector3> sway;                // the trunk follows what it feels
    float backing = 0.f;                   // seconds it goes backwards

    // --- on hands and knees, over a fence or up a wall
    CrawlGait crawler;
    Lying lying;
    bool crawls = false;
    std::optional<ObstacleMoves> moves;

    // Where one of these takes over from walking, or walking from it, the body goes on from the pose it had:
    // what the new one is off by runs out.
    struct Turned {
        Quat now, step;// how it is, and what the last frame added
    };
    struct Solved {
        Follower<Vector3> hips, ankle[2];
        Turned trunk[3], arm[2][4], foot[2], toe[2];
    } last, apart;
    bool switched = false;
    float settling = 0.f;// 1 to 0
    float remains = 0.f; // of what it was off by

    [[nodiscard]] const Rig::Data& data() const { return rig->data(); }
    [[nodiscard]] float leg() const { return (data().thigh + data().calf) * scale; }
    // Sizes below are written for 0.85 m legs.
    [[nodiscard]] float size() const { return leg() / 0.855f; }

    // ------------------------------------------------------------------ the ground

    // The highest step a leg takes, and how much further up it looks for the ground ahead.
    static constexpr float kHighest = 0.55f, kLooks = 0.40f;

    // `none`: there is none, or it is out of reach; then it is taken to be level with the body.
    [[nodiscard]] Ground groundAt(const Vector3& p, float around, bool* none = nullptr) const {

        if (none) *none = false;
        if (probe) {
            const float s = size();
            // Ground further down than a leg can step is an edge, not a foothold.
            const float top = around + 0.62f * s, deepest = motion.position.y - 0.66f * s;
            if (auto hit = probe({p.x, top, p.z}, std::max(top - deepest, 0.1f * s)); hit && hit->point.y >= deepest) {
                if (hit->normal.y < 0.f) hit->normal = hit->normal * -1.f;
                if (hit->normal.y < 0.35f) hit->normal.set(0.f, 1.f, 0.f);
                return *hit;
            }
            if (none) *none = true;
        }
        return {{p.x, motion.position.y, p.z}, {0.f, 1.f, 0.f}};
    }

    // A step under way: the place of the foot it is taken from, which way it goes, and how far down and up it may.
    struct Onward {
        Vector3 from, way;
        float lowest = 0.f, highest = 0.f;
    };

    // A place near `target` where the foot has ground under both the ball and the heel: on a stair the
    // step is lengthened or shortened so that it lands on a tread. Given the `chosen` place of a step
    // under way, it stays with that one unless another is clearly better.
    [[nodiscard]] Ground foothold(const Vector3& target, float yaw, float around, const Vector3* chosen = nullptr, const Onward* onward = nullptr) const {

        if (!probe) return groundAt(target, around);
        const float s = scale, from = around + kLooks * size();// from inside a tall step no ground is seen
        const Vector3 fwd(std::sin(yaw), 0.f, std::cos(yaw));
        const auto gets = [&](const Vector3& p) { return onward ? (p - onward->from).dot(onward->way) / size() : 1.f; };
        const float on = std::min(gets(target), 0.20f);
        Ground best;
        float bestCost = 1e9f;
        float kept = chosen ? std::clamp((*chosen - target).dot(fwd) / size(), -0.30f, 0.30f) : 0.f;
        for (const float tried : {0.f, 0.03f, -0.03f, 0.06f, -0.06f, 0.09f, -0.09f, 0.12f, -0.12f, 0.15f, -0.15f, 0.18f, -0.18f, 1.f}) {
            const float offset = tried == 1.f ? kept : tried;// last the place it has
            if (tried == 1.f && kept == 0.f) break;
            const float off = offset * size();
            bool nothing = false;
            const Ground mid = groundAt(target + fwd * off, from, &nothing);
            // How far the ground at a point of the foot is above (+) or below (-) the sole.
            const auto off1 = [&](float along) {
                const Vector3 at = mid.point + fwd * along;
                const float plane = mid.point.y - (mid.normal.x * fwd.x + mid.normal.z * fwd.z) / mid.normal.y * along;
                bool none = false;
                const float g = (groundAt(at, from, &none).point.y - plane) / size();
                return none && !nothing ? -1.f : g;
            };
            const auto price = [](float g, float into, float over) {
                return g > 0.f ? into * std::clamp(g - 0.012f, 0.f, 0.1f) : over * std::clamp(-g - 0.012f, 0.f, 0.1f);
            };
            const float fit = price(off1((data().ball + data().toe) * s), 9.f, 0.5f) + price(off1(data().ball * s), 9.f, 5.f) +
                              price(off1(-data().heel * s), 9.f, 2.f);
            const float cost = fit + (nothing || (onward && (mid.point.y < onward->lowest || mid.point.y > onward->highest)) ? 2.f : 0.f) + 0.55f * std::abs(offset) + 5.f * std::max((mid.point.y - around) / size() - kHighest, 0.f) + 6.f * std::max(on - gets(mid.point), 0.f) +
                               (around - mid.point.y > 0.12f * size() ? price(off1(-data().heel * s - 0.05f * size()), 6.f, 0.f) : 0.f) +
                               (chosen ? 0.9f * std::min(std::hypot(mid.point.x - chosen->x, mid.point.z - chosen->z) / size(), 0.5f) : 0.f);
            if (cost < bestCost) {
                bestCost = cost;
                best = mid;
            }
            if (offset == 0.f && cost < (chosen ? 0.02f : 1e-4f)) break;
            if (offset == 0.f && fit < 0.02f) kept = 0.f;// there is room where it should be
        }
        return best;
    }

    // ------------------------------------------------------------------ the path ahead

    struct Place {
        Vector3 position;
        float yaw = 0.f;
        Vector3 wall{};// out from what stops it there
    };

    // Where the body will be in `t` seconds.
    [[nodiscard]] Place placeIn(float t) const {

        if (motion.ahead.empty()) {// a bend goes on for a while, and the way with it
            constexpr float most = 1.1f;
            const Vector3 v(motion.velocity.x, 0.f, motion.velocity.z);
            const float turns = std::clamp(wayRate * t, -most, most), rounds = std::abs(wayRate) > 0.01f ? turns / wayRate : t;
            const Vector3 then = Quat::aboutY(turns) * v;
            // on the arc, and straight on from its end
            const Vector3 arc = std::abs(turns) > 1e-3f ? (v * std::sin(turns) + Vector3(v.z, 0.f, -v.x) * (1.f - std::cos(turns))) * (1.f / wayRate) : v * rounds;
            return {motion.position + arc + then * (t - rounds), motion.yaw + std::clamp(yawRate * t, -most, most)};
        }
        Motion::Ahead a{0.f, motion.position, motion.yaw};
        for (const auto& b : motion.ahead) {
            if (t <= b.time || &b == &motion.ahead.back()) {
                const float u = (t - a.time) / std::max(b.time - a.time, 1e-4f);
                return {a.position + (b.position - a.position) * u, a.yaw + wrapPi(b.yaw - a.yaw) * std::min(u, 1.f), b.wall};
            }
            a = b;
        }
        return {a.position, a.yaw};
    }

    // How fast it will go a little later, for legs of the usual size.
    [[nodiscard]] float speedIn(float t) const {

        const Vector3 d = placeIn(t + 0.1f).position - placeIn(t).position;
        return std::hypot(d.x, d.z) * 10.f / std::sqrt(size());
    }

    // ------------------------------------------------------------------ stepping

    [[nodiscard]] float stanceHalfWidth() const {
        const float side = std::abs(travel.value.x);
        float w = mix(0.098f, mix(mix(0.066f, 0.050f, walksOn(run.value)), 0.034f, run.value), moving.value);
        w += 0.030f * crouch.value + 0.035f * side * moving.value + 0.060f * spin.value;
        return w * size();
    }

    [[nodiscard]] float toeOut(bool left) const {
        const float a = mix(11.f, mix(6.f, 2.f, run.value), moving.value) * kDeg;
        return left ? a : -a;
    }

    // Where a foot rests when the body stands at `position`, `yaw`.
    [[nodiscard]] Vector3 neutral(bool left, const Vector3& position, float yaw) const {
        const float x = (left ? 1.f : -1.f) * stanceHalfWidth();
        const float z = (left ? 0.020f : -0.030f) * size() * (1.f - moving.value);
        return position + Vector3(x * std::cos(yaw) + z * std::sin(yaw), 0.f, -x * std::sin(yaw) + z * std::cos(yaw));
    }

    // How far `p` is to the left and in front of a body at `position` whose hips face `yaw`.
    static Vector3 fromBody(const Vector3& p, const Vector3& position, float yaw) {
        const Vector3 d = p - position;
        const float c = std::cos(yaw), s = std::sin(yaw);
        return {d.x * c - d.z * s, d.y, d.x * s + d.z * c};
    }

    void liftOff(int i, float startPhase) {
        auto& f = feet[i];
        f.planted = false;
        f.from = f.base;
        f.fromYaw = f.yaw;
        f.fromNormal = f.normal;
        f.pitch = std::min(f.pitch, raised[i].value_or(f.pitch));
        f.leftPitch = f.pitch;
        f.pushed = smooth(20.f * kDeg, 60.f * kDeg, -f.pitch);
        f.start = startPhase;
        f.progress = 0.f;
        f.off = 0.f;
        f.side = fromBody(f.base, motion.position, motion.yaw + 0.7f * hipTurn.value).x;
        f.across = f.side;
        f.round = {};
        f.aimed = false;
    }

    // Hip, knee and ankle, seen from the body, of a leg whose foot is at `sole`.
    [[nodiscard]] std::array<Vector3, 3> legAt(int i, const Vector3& sole, float yaw) const {

        const auto& d = data();
        const float out = i == 0 ? 1.f : -1.f, down = -feet[i].pitch;
        const float turned = wrapPi(hips.value - yaw), foot = wrapPi(feet[i].yaw - yaw);
        const Vector3 fwd(std::sin(turned), 0.f, std::cos(turned));
        const float half = d.bones[i == 0 ? Rig::ThighL : Rig::ThighR].position.x * scale;
        const Vector3 hip(hipSide + half * fwd.z, support.value - motion.position.y + 0.96f * d.hipHeight * scale, -half * fwd.x);
        Vector3 ankle = fromBody(sole, motion.position, yaw);
        // toes down, the ankle goes up over the ball
        const float ahead = down > 0.f ? (d.ball * (1.f - std::cos(down)) + d.ankleHeight * std::sin(down)) * scale : 0.f;
        ankle.x += ahead * std::sin(foot);
        ankle.z += ahead * std::cos(foot);
        ankle.y += (d.ankleHeight * std::cos(down) + d.ball * std::max(0.f, std::sin(down))) * scale;
        const float l1 = d.thigh * scale, l2 = d.calf * scale;
        Vector3 a = ankle - hip;
        const float dist = std::clamp(a.length(), 0.4f * (l1 + l2), 0.995f * (l1 + l2));
        a = normalized(a, {0.f, -1.f, 0.f});
        const float c = (l1 * l1 + dist * dist - l2 * l2) / (2.f * l1 * dist);
        const Vector3 bend = orthogonal(fwd + Vector3(0.05f * out, 0.f, 0.f), a);
        return {hip, hip + (a * c + bend * std::sqrt(std::max(0.f, 1.f - c * c))) * l1, ankle};// the foot is where it is, within reach or not
    }

    // How far to the left a foot in the air at `sole` has to go for its leg to pass the other one on
    // its own side: no point of the shin comes closer to the other leg at the same height.
    // `gone`: how far the body has moved on by then.
    [[nodiscard]] float around(int i, const Vector3& sole, float yaw, const Vector3& gone = {}) const {

        const float out = i == 0 ? 1.f : -1.f;
        const auto own = legAt(i, sole - gone, yaw);
        auto other = legAt(1 - i, feet[1 - i].base - gone, yaw);
        if (feet[1 - i].planted && feet[1 - i].stands > 0.03f) {// at the end of its reach the foot tips and the ankle is not where the sole says
            const Vector3 off = fromBody(last.ankle[1 - i].value - gone, motion.position, yaw) - other[2];
            other[2] = other[2] + off;
            other[1] = other[1] + off * 0.5f;
        }
        const float room = mix(0.125f, 0.108f, walksOn(run.value) * (1.f - quick));
        float most = 0.f;
        for (const float up : {0.f, 0.25f, 0.5f, 0.75f, 1.f}) {
            const Vector3 p = mix(own[2], own[1], up);
            const bool thigh = p.y > other[1].y;
            const Vector3 &a = thigh ? other[1] : other[2], &b = thigh ? other[0] : other[1];
            const Vector3 q = mix(a, b, clamp01((p.y - a.y) / std::max(b.y - a.y, 0.02f * size())));
            const float passing = 1.f - smooth(0.10f, 0.28f, std::abs(p.z - q.z) / size());
            // moving the ankle moves the knee half as far
            most = std::max(most, (room * size() - out * (p.x - q.x)) * passing / (1.f - 0.5f * up));
        }
        return out * std::min(most, 0.30f * size());
    }

    // How far a foot at `sole` has to move, on the level, for its sole to be beside the other one's and not on it.
    // They are as good as parallel on a straight way, which leaves room enough; one that is turned takes more.
    [[nodiscard]] Vector3 clearOf(int i, const Vector3& sole, float yaw) const {

        const auto& other = feet[1 - i];
        const float turned = smooth(12.f * kDeg, 30.f * kDeg, std::abs(wrapPi(yaw - (other.planted ? other.yaw : other.toYaw))));
        if (turned <= 0.f) return {};
        // both soles as lines down their middle
        const auto line = [&](const Vector3& at, float a) {
            const Vector3 fwd(std::sin(a), 0.f, std::cos(a));
            return std::pair{Vector3(at.x, 0.f, at.z) - fwd * (0.35f * data().heel * scale), Vector3(at.x, 0.f, at.z) + fwd * ((data().ball + 0.55f * data().toe) * scale)};
        };
        const auto [a0, a1] = line(sole, yaw);
        const auto [b0, b1] = line(other.planted ? other.base : other.to, other.planted ? other.yaw : other.toYaw);
        const auto towards = [](const Vector3& p, const Vector3& q0, const Vector3& q1) {// from the line to the point
            const Vector3 d = q1 - q0;
            return p - (q0 + d * clamp01((p - q0).dot(d) / std::max(d.dot(d), 1e-8f)));
        };
        Vector3 away = towards(a0, b0, b1);
        for (const Vector3& v : {towards(a1, b0, b1), towards(b0, a0, a1) * -1.f, towards(b1, a0, a1) * -1.f}) {
            if (v.length() < away.length()) away = v;
        }
        const float side = i == 0 ? 1.f : -1.f, room = 0.105f * size(), gap = away.length();
        const Vector3 outwards(std::cos(yaw) * side, 0.f, -std::sin(yaw) * side);
        const Vector3 u = a1 - a0, w = b1 - b0, d = a0 - b0;
        if (const float n = u.x * w.z - u.z * w.x; std::abs(n) > 1e-8f) {
            const float s = (w.x * d.z - w.z * d.x) / n, t = (u.x * d.z - u.z * d.x) / n;
            if (s >= 0.f && s <= 1.f && t >= 0.f && t <= 1.f) return outwards * ((room + std::min(gap, room)) * turned);// one across the other
        }
        return gap < room ? normalized(away, outwards) * ((room - gap) * turned) : Vector3();
    }

    // The fastest a leg puts its foot down, m/s.
    [[nodiscard]] float legSpeed(float v) const { return (3.0f + 1.9f * v) * size(); }

    void touchDown(int i, float strength, float dt) {
        auto& f = feet[i];
        const float falls = legSpeed(speed.value) * dt;
        f.planted = true;
        if (const Ground under = groundAt(f.to, f.to.y); std::abs(under.point.y - f.to.y) < 0.06f * size()) f.to.y = under.point.y;
        // Where the plan changed at the last moment it is still up: down it comes, as fast as a leg moves.
        f.high = f.aimed ? std::max(f.base.y - f.to.y - std::max(0.02f * size(), falls), 0.f) : 0.f;
        f.base = f.to;
        f.base.y += f.high;
        f.toYaw = f.yaw;
        f.normal = f.toNormal;
        f.progress = 1.f;
        if (feet[1 - i].planted) dipRate -= 2.2f * std::clamp((feet[1 - i].base.y - f.base.y) / size() - 0.14f, 0.f, 0.4f);
        f.stands = 0.f;
        if (footstep) footstep(i == 0, f.base, strength);
    }

    // How far a step has come: it leaves the ground with some speed, the push, and lands with none.
    // `walks`, `strides`: how much of it is a walk or a run forwards.
    static float advance(float t, float r, float walks, float strides) {
        const float m = mix(0.22f, 0.75f, r);
        const float plain = t * (m + t * (3.f - 2.f * m + t * (m - 2.f)));
        return mix(mix(plain, kWalkAlong(t), walks), kRunAlong(t), strides);
    }

    // How much it climbs, 0 to 1, from a moment before the first tread until the last.
    [[nodiscard]] float climbs() const { return smooth(0.10f, 0.40f, slope); }

    // How much of the way it goes is a walk straight ahead, 0 to 1 ...
    [[nodiscard]] float walksAhead(float r) const {
        return (1.f - r) * smooth(0.72f, 0.97f, travel.value.z) * (1.f - crouch.value);
    }
    // ... and one that does not climb.
    [[nodiscard]] float walksOn(float r) const { return walksAhead(r) * (1.f - climbs()); }

    // How much it takes short, quick steps instead: up and down, round a bend, sideways, crouched.
    [[nodiscard]] float brisk() const {
        const float bends = smooth(1.2f, 5.f, std::abs(wrapPi(placeIn(0.3f).yaw - motion.yaw)) / 0.3f);
        return clamp01(std::max({bends, std::abs(travel.value.x), -travel.value.z, crouch.value, climbs(), smooth(0.10f, 0.40f, -climb.value)}));
    }

    // How badly a planted foot wants to move when the body stands still.
    [[nodiscard]] float discomfort(int i) const {
        const bool left = i == 0;
        const auto& f = feet[i];
        const Vector3 d = neutral(left, motion.position, motion.yaw) - f.base;
        const float away = std::sqrt(d.x * d.x + d.z * d.z) / size();
        // A turn that is coming counts already: the first step goes with it, not after it.
        const float now = std::abs(wrapPi(motion.yaw + toeOut(left) - f.yaw));
        const float soon = std::abs(wrapPi(placeIn(0.35f).yaw + toeOut(left) - f.yaw));
        // One foot far ahead of the other is no way to stand either.
        const float split = std::abs(std::abs(toBodyZ(feet[0].base - feet[1].base)) / size() - 0.05f);
        return std::max({away / 0.13f, std::min(split / 0.095f, away / 0.06f), std::max(now, soon) / (38.f * kDeg)});
    }

    // Whether a step would bring a foot of a body that stands anywhere else: on a stair it may be as good as it gets.
    [[nodiscard]] bool helps(int i) {
        const auto& f = feet[i];
        const float yaw = motion.yaw + toeOut(i == 0);
        if (!probe || std::abs(wrapPi(yaw - f.yaw)) > 20.f * kDeg) return true;
        // It stands there for long: the ground is looked at again when something has moved, or a while later.
        auto& a = asked[i];
        if (time - a.time > 0.5f || time < a.time || a.body.distanceTo(motion.position) > 0.005f * size() || a.foot.distanceTo(f.base) > 0.005f * size() ||
            std::abs(wrapPi(a.yaw - yaw)) > 1.f * kDeg) {
            const Vector3 at = foothold(neutral(i == 0, motion.position, motion.yaw), yaw, motion.position.y).point;
            a = {motion.position, f.base, yaw, time, std::hypot(at.x - f.base.x, at.z - f.base.z) > 0.04f * size()};
        }
        return a.helps;
    }

    // Whether a planted foot is on the wrong side of the body, or soon will be: the legs cross.
    [[nodiscard]] bool astray(int i) const {
        const float side = i == 0 ? 1.f : -1.f;
        const auto out = [&](const Place& p, float yaw) {
            const Vector3 d = feet[i].base - p.position;
            return (d.x * std::cos(yaw) - d.z * std::sin(yaw)) * side;
        };
        const Place soon = placeIn(0.12f);
        return out({motion.position, motion.yaw}, hips.value) < -0.035f * size() && out(soon, soon.yaw) < -0.06f * size();
    }

    void step(float dt, float v, float r) {

        const float beta = standing || still > 0.f ? std::max(duty(v, r), 0.60f) : duty(v, r);
        const float side = std::abs(travel.value.x), back = std::max(0.f, -travel.value.z);
        // Slow for a moment on the way to another direction is no reason to step slowly.
        const float pace = std::max(v, std::min(speedIn(0.25f), v + 0.9f));
        const float bends = smooth(1.2f, 5.f, std::abs(wrapPi(placeIn(0.3f).yaw - motion.yaw)) / 0.3f);
        turning += (bends - turning) * approach(20.f, dt);
        float rate = cadence(pace, r, quick) * (1.f + 0.50f * bends * (1.f - 0.6f * r)) * (1.f + 0.55f * side * (1.f - 0.6f * r) + 0.12f * back + 0.08f * crouch.value +
                                          0.48f * smooth(0.15f, 0.5f, std::max(slope, -climb.value)) * (1.f - 0.75f * r)) / std::sqrt(size());
        if (still > 0.f) {// closing steps and turns, the quicker the further the feet are behind
            const float to = placeIn(0.35f).yaw;
            const float behind = 0.5f * (std::abs(wrapPi(to + toeOut(true) - feet[0].yaw)) + std::abs(wrapPi(to + toeOut(false) - feet[1].yaw)));
            hurry += (smooth(20.f * kDeg, 80.f * kDeg, behind) - hurry) * approach(behind > 0.5f ? 14.f : 5.f, dt);
            rate = std::max(rate, 1.05f * (1.f + 0.55f * hurry) / std::sqrt(size()));
        } else {
            hurry = 0.f;
        }
        // A foot that has to go somewhere else at the last moment takes the time to get there.
        // Running it is too late for that: the foot comes down, and the next step goes the new way.
        for (const auto& f : feet) {
            if (!f.planted) rate *= 1.f - mix(0.60f, 0.15f, r) * f.waits;
        }
        for (int i = 0; i < 2; ++i) {// walking, a foot in the air hurries down when the body leaves the other one behind
            if (standing || !feet[i].planted || feet[1 - i].planted) continue;
            rate *= 1.f + 1.5f * walksAhead(r) * (1.f - smooth(0.f, 0.5f, r)) * smooth(0.43f, 0.62f, -toBodyZ(feet[i].base - motion.position) / size());
        }
        rate *= 1.f + 0.35f * smooth(0.98f, 1.2f, speedIn(0.3f)) * smooth(0.45f, 0.7f, std::abs(climb.value)) * (1.f - r);// steep and in a hurry
        for (int i = 0; i < 2; ++i) {// a tall step down takes longer, but not in a flight of them: the body would run ahead
            const auto& f = feet[i];
            if (f.planted || !f.aimed) continue;
            const float ground = feet[1 - i].base.y;
            rate *= 1.f - 0.30f * (1.f - 0.6f * r) * smooth(0.20f, 0.38f, (ground - f.to.y) / size()) *
                                  (1.f - smooth(0.08f, 0.20f, (f.from.y - ground) / size()));
        }
        // On a stair the steps keep time with the treads: a foot lands 0.2 m ahead of the body, or the next comes later or sooner.
        rate *= 1.f + climbs() * smooth(0.10f, 0.40f, climb.value) * (1.f - r) * std::clamp(2.f * (trails + 0.20f), -0.25f, 0.25f);
        // No two strides of a walk are quite alike.
        const float whim = walksOn(r) * moving.value;
        rate *= 1.f + 0.016f * whim * (std::sin(1.21f * time) + 0.7f * std::sin(2.83f * time + 1.1f));
        // Where the ground allows only short steps, more of them.
        shorter += (shortens - shorter) * approach(14.f, dt);
        shortens = 0.f;
        rate *= 1.f + 0.8f * shorter;
        const float period = 1.f / rate;

        for (auto& f : feet) {// down the rest of the way
            if (!f.planted || f.high <= 0.f) continue;
            f.high = std::max(f.high - legSpeed(v) * dt, 0.f);
            f.base.y = f.to.y + f.high;
        }

        const bool wants = goes;
        if (standing) {
            int first = -1;
            if (wants) {
                // The foot that is further behind goes first; sideways, the one on that side.
                const Vector3 later = placeIn(0.35f).position - motion.position;
                const Vector3 dir = normalized(Vector3(later.x, 0.f, later.z), {std::sin(motion.yaw), 0.f, std::cos(motion.yaw)});
                const float l = (feet[0].base - motion.position).dot(dir), rr = (feet[1].base - motion.position).dot(dir);
                const float lateral = std::cos(motion.yaw) * dir.x - std::sin(motion.yaw) * dir.z;
                if (std::abs(lateral) > 0.6f) {
                    first = lateral > 0.f ? 0 : 1;
                } else {
                    first = l <= rr ? 0 : 1;
                }
            } else {
                const float a = discomfort(0), b = discomfort(1);
                if (std::max(a, b) > 1.f) first = a >= b ? 0 : 1;
                if (first >= 0 && !helps(first)) first = (first == 0 ? b : a) > 1.f && helps(1 - first) ? 1 - first : -1;
            }
            if (first < 0) return;
            standing = false;
            jumpPhase(first == 0 ? beta : fract(beta + 0.5f));
            liftOff(first, beta);
        }

        if (!standing && !wants && feet[0].planted && feet[1].planted) {// it has come to rest in the middle of a stride
            const int far = discomfort(0) >= discomfort(1) ? 0 : 1;
            if (discomfort(far) > 0.52f && helps(far)) {
                jumpPhase(far == 0 ? beta : fract(beta + 0.5f));
                liftOff(far, beta);
            } else {
                standing = true;
                return;
            }
        }

        phase = fract(phase + dt * rate);

        for (int i = 0; i < 2; ++i) {
            auto& f = feet[i];
            const bool left = i == 0;
            const float own = fract(phase + (left ? 0.f : 0.5f));

            if (f.planted) {
                if (own >= beta && (wants || still <= 0.f)) {
                    liftOff(i, beta);
                } else if (overdue[i] && wants && own > 0.4f * beta && (feet[1 - i].planted || r > 0.5f)) {
                    liftOff(i, own);
                } else if (wants && feet[1 - i].planted && own > 0.22f * beta && astray(i)) {
                    // the body has turned or gone off to the other side of it: it steps at once
                    jumpPhase(i == 0 ? beta : fract(beta + 0.5f));
                    liftOff(i, beta);
                    break;
                }
                if (f.planted) continue;
            }

            if (own < f.start - 0.02f) {// wrapped past the end: it is down
                touchDown(i, clamp01(0.25f + 0.15f * v), dt);
                if (!wants) {// stopping: the other foot closes up, or the body stands
                    const int other = 1 - i;
                    if (feet[other].planted) {
                        if (discomfort(other) > 0.52f && helps(other)) {
                            jumpPhase(other == 0 ? beta : fract(beta + 0.5f));
                            liftOff(other, beta);
                        } else {
                            standing = true;
                        }
                    }
                }
                continue;
            }

            f.progress = clamp01((own - f.start) / (1.f - f.start));
            const float t = f.progress;
            const float left_ = (1.f - t) * (1.f - f.start) * period;
            f.remaining = left_;

            // --- where it will land: beside the place the body passes a little before the middle
            // of the time this foot carries it. Uphill that is earlier, downhill later.
            const float share = mix(mix(0.385f, kWalkLands, walksOn(r)), 0.325f, r) + 0.26f * std::clamp(climb.value, -0.45f, 0.6f);
            const Place landing = placeIn(left_), over = placeIn(left_ + share * beta * period);
            float yawThen = landing.yaw + std::clamp(wrapPi(over.yaw - landing.yaw), -42.f * kDeg, 42.f * kDeg);
            if (feet[1 - i].planted) {// one step turns only so far from the foot it is taken on, less so inwards
                const float out = left ? 1.f : -1.f;
                const float stands = feet[1 - i].yaw - toeOut(!left);
                yawThen = stands + out * std::clamp(out * wrapPi(yawThen - stands), -48.f * kDeg, 96.f * kDeg);
            }
            Vector3 ahead = over.position - landing.position;
            ahead.y = 0.f;
            const float limit = mix(mix(0.36f, 0.41f, walksOn(r)), 0.42f, r) * size();
            if (ahead.length() > limit) ahead = ahead * (limit / ahead.length());
            // A foot changes the body's speed by standing to one side of it: in front to brake, on the
            // outside of a bend, behind to start. The distance goes with the change this step makes.
            const float carries = std::max(beta * period, 0.15f);
            const Vector3 before = placeIn(left_ + 0.05f).position - placeIn(std::max(left_ - 0.05f, 0.f)).position;
            const Vector3 after = placeIn(left_ + carries + 0.05f).position - placeIn(left_ + carries - 0.05f).position;
            Vector3 push = (before * (1.f / (left_ > 0.05f ? 0.10f : left_ + 0.05f)) - after * 10.f) * 0.085f;
            push.y = 0.f;
            const float furthest = mix(0.14f, 0.20f, r) * size();
            if (push.length() > furthest) push = push * (furthest / push.length());
            Vector3 target = neutral(left, landing.position, yawThen + 0.7f * hipTurn.value) + ahead + push;
            {// a wall stops it: there is no room for a foot out in front to brake with
                const float towards = -(target - landing.position).dot(over.wall), room = 0.03f * size();
                if (towards > room) target = target + over.wall * (towards - room);
            }
            const float aside = 0.006f * size() * whim * (std::sin(1.73f * time + (left ? 0.f : 2.4f)) + 0.6f * std::sin(3.1f * time + (left ? 1.9f : 0.3f)));
            target.x += aside * std::cos(yawThen);
            target.z -= aside * std::sin(yawThen);

            // The legs do not cross: not as the body stands when this foot lands, nor as the hips
            // do, which are still half turned to the foot on the ground.
            const auto& other = feet[1 - i];
            const float turnsBy = other.planted ? wrapPi(yawThen + toeOut(!left) - other.yaw) : 0.f;
            for (const float back : {0.5f, 0.f}) {
                const Vector3 ref = other.planted ? other.base : other.to;
                const float facing = yawThen - back * turnsBy;
                const float c = std::cos(facing), s = std::sin(facing);
                const Vector3 d = target - ref;
                const float x = (d.x * c - d.z * s) * (left ? 1.f : -1.f);
                const float z = d.x * s + d.z * c;
                const float need = mix(0.095f, 0.045f, r) * size() * (1.f - smooth(0.16f, 0.42f, std::abs(z) / size()));
                if (x < need) {
                    const float push = std::min(need - x, 0.16f * size()) * (left ? 1.f : -1.f);
                    target.x += push * c;
                    target.z -= push * s;
                }
            }
            target = target + clearOf(i, target, yawThen + toeOut(left));
            // No further from the body than a leg reaches with the knees a little bent.
            {
                Vector3 d = target - landing.position;
                d.y = 0.f;
                const float comfortable = (mix(0.40f, 0.43f, walksOn(r)) - 0.08f * walksOn(r) * smooth(1.5f, 4.f, accel.value.z)) * size();// a start is no lunge
                if (d.length() > comfortable) {
                    const Vector3 in = d * (comfortable / d.length());
                    target.x = landing.position.x + in.x;
                    target.z = landing.position.z + in.z;
                }
            }
            const Vector3 way = normalized(Vector3(over.position.x - motion.position.x, 0.f, over.position.z - motion.position.z), {});
            const float would = (target - other.base).dot(way) / size();
            float highest = 1e9f;
            // Two treads at once, on a stair where one is a good step, only for somebody the feet do not keep up with.
            const float hastens = smooth(0.98f, 1.12f, speedIn(left_ + 0.3f)), late = smooth(0.05f, 0.30f, trails);
            if (probe && other.planted) {// up a steep stair no higher than a leg can step
                // settled early: a foot that is nearly down does not get up another tread
                f.hurries += (std::max({late, hastens, side}) - f.hurries) * (f.aimed ? approach(20.f * (1.f - smooth(0.30f, 0.50f, t)), dt) : 1.f);
                highest = std::min(std::max(other.base.y, motion.position.y) + kHighest * size(), other.base.y + mix(0.55f, 0.85f, f.hurries) * size());
                for (int k = 0; k <= 14; ++k) {
                    const Vector3 at = mix(target, other.base, static_cast<float>(k) / 14.f);
                    if (groundAt(at, motion.position.y + kLooks * size()).point.y > highest) continue;
                    target.x = at.x;
                    target.z = at.z;
                    break;
                }
            }
            float deepest = -1e9f;
            if (probe && other.planted) {// down a stair it takes the steps there are, not three at once
                // but where they are so narrow that his feet do not keep up, or one of them only joins the other;
                // and at his ease one at a time
                const float most = other.base.y - std::max(mix(0.36f, 0.75f, std::max({r, late, 0.7f * side})), mix(0.36f, 0.56f, hastens)) * size();
                const bool calm = r < 0.5f && std::max({late, hastens, side}) < 0.3f;
                bool found = false;
                for (const float limit : {calm ? other.base.y - 0.30f * size() : most, most}) {
                    deepest = limit;
                    bool none = false;
                    found = groundAt(target, motion.position.y, &none).point.y >= deepest && !none;
                    if (found) break;
                    const Vector3 ball = normalized(Vector3(target.x - other.base.x, 0.f, target.z - other.base.z), {std::sin(yawThen), 0.f, std::cos(yawThen)}) * (data().ball * scale);
                    for (int k = 1; k <= 24; ++k) {
                        const Vector3 at = mix(target, other.base, static_cast<float>(k) / 24.f);
                        const Ground there = groundAt(at, motion.position.y, &none);
                        if (none) continue;
                        if (there.point.y > other.base.y - 0.05f * size()) break;
                        // with room for the ball of the foot; the toes may be over the edge
                        const float level = there.point.y - there.normal.dot(ball) / there.normal.y;
                        if (there.point.y >= deepest && groundAt(at + ball, motion.position.y).point.y >= level - 0.03f * size()) {
                            target.x = at.x;
                            target.z = at.z;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                if (!found) deepest = -1e9f;
            }
            // Round a bend the foot is put down for the middle of its time on the ground, not for the beginning.
            const float round = wrapPi(placeIn(left_ + 0.45f * carries).yaw - landing.yaw);
            const float toYaw = yawThen + 0.75f * hipTurn.value + toeOut(left) + 12.f * kDeg * std::tanh(round / (12.f * kDeg)) * walksAhead(r);
            const Onward onward{other.base, way, deepest - 0.01f * size(), highest + 0.01f * size()};
            const Ground hold = foothold(target, toYaw, std::max(f.from.y, motion.position.y), f.aimed ? &f.to : nullptr, other.planted && wants ? &onward : nullptr);
            if (other.planted && wants) {
                const float does = (hold.point - other.base).dot(way) / size();
                shortens = std::clamp(would / std::max(does, 0.12f) - 1.f, 0.f, 1.f) * smooth(0.10f, 0.25f, would);
                trails += ((landing.position - hold.point).dot(way) / size() - trails) * approach(14.f, dt);
            }

            // The target follows the plan closely at first and is fixed shortly before the landing.
            // Only a plan that has changed a lot, a new direction, still moves it after that.
            const float off = std::hypot(hold.point.x - f.to.x, hold.point.z - f.to.z) / size();
            // So does one that would leave its toes in a step, or cross the foot on the ground.
            bool misplaced = false;
            if (f.aimed && other.planted) {
                const Vector3 d = f.to - other.base;
                const float c = std::cos(yawThen), s = std::sin(yawThen);
                const float x = (d.x * c - d.z * s) * (left ? 1.f : -1.f), z = d.x * s + d.z * c;
                misplaced = x < mix(0.065f, 0.02f, r) * size() * (1.f - smooth(0.16f, 0.42f, std::abs(z) / size())) ||
                            clearOf(i, f.to, f.toYaw).length() > 0.012f * size();
            }
            if (f.aimed && probe && !misplaced) {
                const Vector3 toes = Vector3(std::sin(f.toYaw), 0.f, std::cos(f.toYaw)) * ((data().ball + data().toe) * scale);
                misplaced = groundAt(f.to + toes, std::max(f.from.y, motion.position.y)).point.y > f.to.y + 0.03f * size();
            }
            const float open = misplaced ? 1.f : std::max(1.f - smooth(0.30f, 0.80f, t), smooth(0.08f, 0.22f, off) * (1.f - 0.7f * smooth(0.86f, 1.f, t)));
            const float follow = f.aimed ? approach(mix(34.f, 17.f, smooth(0.5f, 0.8f, t)) * open, dt) : 1.f;
            f.off = f.aimed ? off * (1.f - follow) : 0.f;
            f.waits = f.aimed ? f.waits + (smooth(0.10f, 0.24f, f.off) * smooth(0.35f, 0.60f, t) - f.waits) * approach(30.f, dt) : 0.f;
            if (f.aimed) {// no faster than a leg can be thrown about
                Vector3 shift = (hold.point - f.to) * follow;
                const float far = std::hypot(shift.x, shift.z), most = mix(9.f, 5.f, r) * size() * dt;
                shift = shift * std::min(1.f, most / std::max(far, 1e-6f));
                f.moves = dt > 0.f ? mix(f.moves, shift * (1.f / dt), approach(mix(90.f, 38.f, walksAhead(r)), dt)) : f.moves;// it gathers speed
                f.to = f.to + f.moves * dt;
            } else {
                f.to = hold.point;
                f.moves = {};
            }
            f.toNormal = normalized(mix(f.toNormal, hold.normal, follow));
            f.toYaw = f.aimed ? f.toYaw + wrapPi(toYaw - f.toYaw) * approach(15.f * open, dt) : toYaw;
            if (f.aimed && probe) {// where it ends up standing is where the ground is
                const Ground under = groundAt(f.to, std::max(f.from.y, motion.position.y));
                f.to.y += (under.point.y - f.to.y) * approach(30.f, dt);
            }

            // --- how it gets there
            const float rise = (f.to.y - f.from.y) / size();
            const float wait = 0.10f * smooth(0.04f, 0.14f, rise) * (1.f - 0.6f * r);// up a step: lift first, then forward
            f.wait += (wait - f.wait) * (f.aimed ? approach(5.f, dt) : 1.f);
            const float strides = r * clamp01(travel.value.z), walks = walksOn(r) * f.pushed * smooth(0.15f, 0.7f, v);
            // down a tall one: out over the edge first, then down; a run has no time for that
            const float early = 0.30f * smooth(0.12f, 0.32f, (feet[1 - i].base.y - f.to.y) / size()) * (feet[1 - i].planted ? 1.f - strides : 0.f);
            f.early += (early - f.early) * (f.aimed ? approach(9.f, dt) : 1.f);
            const auto along = [&](float u) { return advance(clamp01((u - f.wait) / (1.f - f.wait - f.early)), r, walks, strides); };
            const auto shape = [&](float u) { return std::pow(std::max(std::sin(math::PI * std::pow(clamp01(u), mix(0.90f, 0.80f, r))), 0.f), 1.3f); };
            // going down, the ground falls away from under the foot by itself
            const float falls = size() * (1.f - 0.65f * smooth(0.08f, 0.45f, -rise));
            const auto lift = [&](float u) {
                const float usual = mix(mix(0.030f + 0.012f * v, 0.085f + 0.036f * v, r) * shape(u), walkClearance(v) * kWalkRaise(u), walks);
                return falls * (mix(usual, (0.005f + 0.069f * v) * kRunRaise(u), strides) + 0.02f * crouch.value * shape(u));
            };
            const auto plain = [&](float u) {
                return mix(f.from.y, f.to.y, rise > 0.f ? smooth(0.f, mix(0.62f, 0.86f, smooth(0.14f, 0.34f, rise)), u) : smooth(mix(mix(0.38f, 0.05f, r), 0.20f, strides), 1.f, u)) + lift(u);
            };
            const float e = along(t);
            const float was = f.base.y;
            f.base = mix(f.from, f.to, e);
            f.base.y = plain(t);
            {
                // It goes from its side of the body to its side of the body, which follows a bend
                // meanwhile: on the straight line it would cut through the other leg.
                const float yaw = motion.yaw + 0.7f * hipTurn.value;
                const float lands = fromBody(f.to, landing.position, landing.yaw + 0.7f * hipTurn.value).x;
                const float line = fromBody(f.base, motion.position, yaw).x;
                const Vector3 leftwards(std::cos(yaw), 0.f, -std::sin(yaw));
                // What smooths this is 1/45 s behind, so it is given where the foot will be by then. The leg is
                // quick: how it passes the other one is looked at from now until a little after that.
                const float lag = 1.f / 45.f, whole = std::max(left_ / std::max(1.f - t, 0.02f), 0.1f);
                float want = 0.f, aside = 0.f;
                for (const int k : {0, 1, 2}) {
                    const float soon = static_cast<float>(k) * lag, u = std::min(t + soon / whole, 1.f);
                    const Vector3 gone = placeIn(soon).position - motion.position;
                    const float there = mix(f.side, lands, along(u));
                    Vector3 sole = mix(f.from, f.to, along(u));
                    sole.y = plain(u);
                    sole = sole + leftwards * (there - fromBody(sole, motion.position + gone, yaw).x);
                    const float room = around(i, sole, yaw, gone);
                    if (std::abs(room) > std::abs(aside)) aside = room;
                    if (k == 1) want = there;
                }
                f.across += (want + aside * (1.f - smooth(0.80f, 1.f, t)) - f.across) * approach(45.f, dt);
                const float ends = smooth(0.f, 0.15f, t) * smooth(0.f, 0.16f, 1.f - t);
                f.base = f.base + leftwards * ((f.across - line) * ends);
                const float low = 1.f - smooth(0.05f, 0.11f, (f.base.y - feet[1 - i].base.y) / size());
                f.round = f.round + (clearOf(i, f.base, f.yaw) * low - f.round) * approach(40.f, dt);
                f.base = f.base + f.round * ends;
            }
            if (probe) {
                // Heights the sole has to pass, at places along the way; each reaches out to its
                // neighbours as a parabola, so that the foot rises to it and sinks from it in time.
                constexpr int kPlaces = 9;
                const Vector3 fwd(std::sin(f.toYaw), 0.f, std::cos(f.toYaw));
                const float tip = (data().ball + data().toe) * scale, back = -data().heel * scale;
                float over = -1e9f;
                for (int k = 0; k < kPlaces; ++k) {
                    const float u = 0.10f + 0.80f * static_cast<float>(k) / (kPlaces - 1);
                    const Vector3 at = mix(f.from, f.to, along(u));
                    float h = -1e9f;
                    const float left = std::hypot(f.to.x - at.x, f.to.z - at.z);
                    for (const float q : {back, 0.f, data().ball * scale, tip}) {
                        float g = groundAt(at + fwd * q, std::max(f.from.y, f.to.y)).point.y;
                        // what the toes stand in front of in the end, the next tread, is not in the way
                        if (q > 0.f && left < tip - back) g = std::min(g, std::max(f.to.y, f.from.y));
                        h = std::max(h, g);
                    }
                    // the toes hang down while the heel comes up
                    const float down = std::max(strides * std::sin(std::clamp(-kRunSwing(u), 0.f, 90.f) * kDeg),
                                                walks * smooth(0.04f, 0.12f, rise) * std::sin(std::clamp(-walkPush(v) * kWalkSwing(u), 0.f, 90.f) * kDeg));
                    const float hang = data().toe * scale * down * smooth(0.f, 0.32f, u);
                    const float room = mix(0.030f, 0.018f, walks) * size() * std::min(1.f, 4.f * std::min(u, 1.f - u)) + hang;
                    const float d = u - t;
                    over = std::max(over, h + room - 4.2f * size() * d * d);
                }
                // a step up begins and ends on its own ground
                const float ends = smooth(0.f, 0.10f, t) * (1.f - smooth(0.93f, 1.f, t));
                const float need = std::clamp(over - f.base.y, 0.f, 0.6f * size()) * ends;
                f.lift += (need - f.lift) * (f.aimed ? approach(42.f, dt) : 1.f);
                f.base.y += f.lift;
            }
            // no faster than a leg moves, even when the plan changes under way
            const float most = legSpeed(v) * dt;
            f.base.y = std::clamp(f.base.y, was - most, was + most);
            {// It turns with the hips and never far from them: spinning fast it is half a turn and more from where it left.
                constexpr float most = 60.f * kDeg;
                if (const float behind = wrapPi(f.fromYaw - hips.value); std::abs(behind) > most) f.fromYaw -= (behind - std::copysign(most, behind)) * approach(24.f, dt);
                const float lands = std::clamp(wrapPi(f.toYaw - hips.value), -most, most);
                f.turns = f.aimed ? f.turns + (lands - f.turns) * approach(60.f, dt) : lands;
                f.yaw = hips.value + mix(wrapPi(f.fromYaw - hips.value), f.turns, e);
            }
            f.normal = normalized(mix(f.fromNormal, f.toNormal, e));

            // Up a stair the whole sole comes down, down a stair the toes first.
            const float flatLanding = mix(walkLanding(v), 4.f * smooth(0.f, 0.6f, v), r);
            const float forwards = clamp01(travel.value.z), backwards = clamp01(-travel.value.z);
            const float level = flatLanding * forwards - 16.f * smooth(0.f, 0.6f, v) * backwards;
            f.landPitch = (rise > 0.f ? mix(level, 1.f, smooth(0.03f, 0.12f, rise))
                                      : mix(level, -15.f - 17.f * smooth(0.16f, 0.36f, -rise), smooth(0.03f, 0.12f, -rise))) * kDeg;
            f.aimed = true;
        }
    }

    void pitchFeet(float dt, float v, float r) {

        const float beta = duty(v, r);
        const float amount = smooth(0.05f, 1.1f, v);
        const float forwards = clamp01(travel.value.z), backwards = clamp01(-travel.value.z);
        const float roll = std::max(forwards, 0.25f * (1.f - backwards));// sideways the foot hardly rolls
        const float strides = r * forwards;
        const float up = climbs() * (1.f - r) * forwards;
        const float push = walkPush(v) * (1.f - 0.25f * quick);// how far up the heel is as it leaves: less crouched, on stairs and round bends
        for (int i = 0; i < 2; ++i) {
            auto& f = feet[i];
            if (f.planted) {
                f.stands += dt;
                float target = 0.f;
                if (!standing && still <= 0.f) {
                    const float share = clamp01(fract(phase + (i == 0 ? 0.f : 0.5f)) / beta);
                    const float ahead = std::min(kRunStance(share), 0.f) * amount * smooth(0.f, 0.35f, r);
                    const float astern = std::max(kBackStance(share), 0.f) * amount;
                    // it comes down from whatever pitch it landed with
                    target = f.landPitch * mix(kWalkDown(share), 1.f - smooth(0.f, 0.17f, share), std::max(r, backwards)) +
                             (share < 0.3f ? 0.f : (ahead * roll + astern * backwards) * kDeg);
                    target = mix(target, f.landPitch * (1.f - smooth(0.f, 0.17f, share)) + kClimbStance(share) * amount * kDeg, up);
                }
                const float was = f.pitch, next = was + (target - was) * approach(110.f, dt);
                f.pitch = was > 0.f ? std::max(next, std::min(was, std::max(was - mix(7.5f, 40.f, r) * dt, std::min(target, 0.f)))) : next;
                // the heel comes up when the shin leans more than 36 degrees over the foot, as far as an ankle bends: crouched, down a stair
                if (f.bent > 20.f * kDeg) f.pitch = std::min(f.pitch, std::max(was - approach(42.f, dt) * (f.bent - 36.f * kDeg), -60.f * kDeg));
                f.tips = 0.f;
            } else {
                const float t = f.progress;
                // walking, the heel goes on coming up as the toes let go
                f.leftPitch = std::max(f.leftPitch + f.rolls * dt, std::min(f.leftPitch, -86.f * kDeg));
                f.rolls -= f.rolls * approach(30.f, dt);
                const float curve = (mix(mix(push * kWalkSwing(t), kClimbSwing(t) * amount, up), kRunSwing(t) * amount, r) * roll + kBackSwing(t) * amount * backwards) * kDeg;
                f.pitch = mix(mix(f.leftPitch, curve, smooth(0.f, 0.30f, t)), f.landPitch, smooth(mix(0.62f, 0.80f, strides), mix(0.96f, 1.f, strides), t));
                // crouched, the shin leans so far over the foot that the heel stays up: the ankle rises over the ball, the toes do not sink
                f.tips = std::clamp(f.tips + (f.bent - 28.f * kDeg) * approach(16.f, dt), 0.f, 55.f * kDeg);
                f.pitch = std::min(f.pitch, std::max(f.pitch - f.tips * (1.f - r), -60.f * kDeg));
            }
        }
    }

    // ------------------------------------------------------------------ one frame

    void begin(const Motion& m) {

        motion = m;
        started = true;
        standing = true;
        phase = 0.f;
        still = 1.f;
        {// how large it is now: the feet go down for that
            Vector3 s;
            rig->root().updateWorldMatrix(true, false);
            s.setFromMatrixScale(*rig->root().matrixWorld);
            scale = std::max(s.y, 1e-6f);
        }
        crouch.reset(std::clamp(m.crouch, 0.f, 1.f));
        speed.reset(0.f);
        run.reset(0.f);
        eager.reset(0.f);
        moving.reset(0.f);
        accel.reset({});
        travel.reset({});
        slope = quick = turning = shorter = shortens = trails = 0.f;
        lastVelocity.set(0.f, 0.f, 0.f);
        hipTurn.reset(0.f);
        hips.reset(m.yaw);
        spin.reset(0.f);
        sink.reset(0.f);
        inward.reset(0.f);
        climb.reset(0.f);
        drop.reset(0.f);
        stepping.reset(0.f);
        tall.reset(0.f);
        air.reset(m.grounded ? 0.f : 1.f);
        dip = dipRate = 0.f;
        give.reset(0.f);
        carryPitch = carryPitchRate = carryRoll = carryRollRate = 0.f;
        phaseOffset = 0.f;
        hipSide = 0.f;
        asked[0] = asked[1] = {};
        overdue[0] = overdue[1] = false;
        yawRate = wayRate = 0.f;
        hurry = 0.f;
        lookYaw.reset(0.f);
        lookPitch.reset(0.f);
        float low = 0.f;
        for (int i = 0; i < 2; ++i) {
            const bool left = i == 0;
            auto& f = feet[i];
            f = {};
            f.yaw = m.yaw + toeOut(left);
            const Ground g = foothold(neutral(left, m.position, m.yaw), f.yaw, m.position.y);
            f.base = f.from = f.to = g.point;
            f.normal = f.fromNormal = f.toNormal = g.normal;
            f.fromYaw = f.toYaw = f.yaw;
            low += 0.5f * f.base.y;
        }
        support.reset(low);
        path.reset(m.position.y);
    }

    void update(float dt, const Motion& m) {

        auto& root = rig->root();
        root.updateWorldMatrix(true, false);
        {
            Vector3 s;
            s.setFromMatrixScale(*root.matrixWorld);
            scale = std::max(s.y, 1e-6f);
        }
        // Put somewhere else. On a ladder nothing takes it far in one step, but for getting clear of the landing.
        const bool elsewhere = (m.position - motion.position).length() > (way ? 0.6f : 1.2f) * size() + m.velocity.length() * dt * 2.f;
        if (m.ladder && started) {
            if (dt > 0.f) climbLadder(std::min(dt, 0.1f), m, elsewhere);
            return;
        }
        if (m.ride) {
            const bool fresh = !started;
            if (fresh) begin(m);
            sit(std::clamp(dt, 0.f, 0.1f), m, fresh || elsewhere);
            return;
        }
        if (m.over) {
            if (!started) begin(m);
            pass(std::clamp(dt, 0.f, 0.1f), m);
            return;
        }
        if (m.crawl > 0.f) {
            const bool fresh = !started;
            if (fresh) begin(m);
            crawl(std::clamp(dt, 0.f, 0.1f), m, fresh || elsewhere);
            return;
        }
        if (given) stepOff(m);
        if (!started || elsewhere) {
            begin(m);
            letGo();
        }
        dt = std::clamp(dt, 0.f, 0.1f);
        if (dt <= 0.f) {
            solve(dt);
            return;
        }
        time += dt;

        const bool wasGrounded = motion.grounded;
        const float turned = wrapPi(m.yaw - motion.yaw) / dt;
        yawRate += (std::clamp(turned, -9.f, 9.f) - yawRate) * approach(14.f, dt);
        motion = m;

        // --- what the body is doing, smoothed
        const Vector3 flat(m.velocity.x, 0.f, m.velocity.z);
        float bend = std::min(flat.length(), std::hypot(lastVelocity.x, lastVelocity.z)) > 0.3f
                             ? std::atan2(lastVelocity.z * flat.x - lastVelocity.x * flat.z, lastVelocity.x * flat.x + lastVelocity.z * flat.z)
                             : 0.f;
        if (std::abs(bend) > 9.f * dt) bend = 0.f;// that is another direction, not a bend
        wayRate += (bend / dt - wayRate) * approach(14.f, dt);
        const float v = flat.length() / std::sqrt(size());
        {
            const Vector3 later = placeIn(0.35f).position - m.position;
            goes = v > 0.12f || std::hypot(later.x, later.z) > 0.05f * size();
        }
        spin.step(smooth(0.35f, 1.5f, std::abs(wrapPi(placeIn(0.40f).yaw - m.yaw))), 14.f, dt);
        still = goes ? std::min(0.f, still) : std::max(0.f, still) + dt;
        speed.step(v, 16.f, dt);
        run.step(runShare(speed.value), 14.f, dt);
        eager.step(std::max(run.value, runShare(speedIn(0.5f))), 12.f, dt);
        moving.step(smooth(0.05f, 0.5f, v), 9.f, dt);
        crouch.step(std::clamp(m.crouch, 0.f, 1.f), 11.f, dt);

        const float cy = std::cos(m.yaw), sy = std::sin(m.yaw);
        const auto toBody = [&](const Vector3& w) { return Vector3(w.x * cy - w.z * sy, w.y, w.x * sy + w.z * cy); };
        const Vector3 dir = v > 0.12f ? toBody(normalized(flat)) : Vector3();
        travel.step(dir, 11.f, dt);
        {// A stair is climbed with other steps than the level is walked with, and they have to be right from the first tread to the last.
            float up = 0.f;
            if (probe && m.grounded && v > 0.12f) {
                const Vector3 there = placeIn(0.6f).position, reach = normalized(flat) * (0.35f * size());
                bool none = false, gone = false;
                const float ahead = groundAt(there + reach, m.position.y + kLooks * size(), &none).point.y;
                const float behind = groundAt(there - reach, m.position.y, &gone).point.y;
                if (!none && !gone) up = std::clamp((ahead - behind) / (0.7f * size()), 0.f, 1.f);
            }
            // but a step under way ends as it was begun, or its foot would be meant for another place at the last moment
            float open = 1.f;
            for (const auto& f : feet) {
                if (!f.planted) open = std::min(open, 1.f - smooth(0.25f, 0.40f, f.progress));
            }
            slope += (up - slope) * approach(20.f * std::max(open, run.value), dt);
        }
        quick += (brisk() - quick) * approach(9.f, dt);
        Vector3 push = (flat - lastVelocity) * (1.f / dt);
        if (!motion.ahead.empty()) {
            // A runner leans into a start or a bend before it comes. Not into a stop: along a wall
            // the path ahead ends at every moment, and the body goes on.
            const Vector3 later = (placeIn(0.25f).position - placeIn(0.15f).position) * 10.f;
            Vector3 soon = Vector3(later.x - flat.x, 0.f, later.z - flat.z) * 5.f;
            const Vector3 way = normalized(flat, {0.f, 0.f, 0.f});
            soon = soon + way * (std::max(soon.dot(way), std::min(push.dot(way), 0.f)) - soon.dot(way));
            push = mix(push, soon, 0.6f);
            if (push.length() > 14.f * size()) push = push * (14.f * size() / push.length());
        }
        {// The push keeps its direction on the ground while the body turns over the feet, and goes round with the way in a bend.
            const Quat on = Quat::aboutY(bend - turned * dt);
            accel.value = on * accel.value;
            accel.velocity = on * accel.velocity;
        }
        accel.step(toBody(push), 8.f, dt);
        lastVelocity = flat;
        sink.step(0.025f * spin.value + 0.014f * mix(0.35f, 1.f, eager.value) * smooth(2.5f, 8.f, std::hypot(accel.value.x, accel.value.z)), 9.f, dt);
        inward.step(10.f * std::tanh(0.4f * accel.value.x * std::abs(travel.value.z)), 5.f, dt);

        // The hips turn part of the way into a sideways walk, further into a sideways run, where the
        // legs would cross at every step; backwards they turn the other way round.
        float turn = 0.f;
        if (v > 0.12f) {
            float a = std::atan2(dir.x, dir.z);
            if (std::abs(a) > 100.f * kDeg) a = wrapPi(a + math::PI);
            const float most = mix(28.f, 58.f, run.value) * kDeg;
            turn = std::clamp(mix(0.32f, 0.64f, run.value) * a, -most, most);
        }
        // Slowly: stepping from side to side the hips stay square, a longer way sideways opens them.
        hipTurn.step(turn, 4.5f, dt);
        turnHips(dt);

        // --- on the ground or off it
        if (!m.grounded) {
            fall = -m.velocity.y / std::sqrt(size());
            if (wasGrounded) leftLeads = !feet[0].planted || (feet[1].planted && toBody(feet[0].base - m.position).z > toBody(feet[1].base - m.position).z);
        } else if (!wasGrounded) {
            land(std::max(fall, 0.f));
        }
        air.step(m.grounded ? 0.f : 1.f, m.grounded ? 26.f : 18.f, dt);

        if (m.grounded) {
            step(dt, v, run.value);
            pitchFeet(dt, v, run.value);
        }
        raised[0] = raised[1] = std::nullopt;

        // A foot on the ground lets the body turn over it only so far, then it pivots on its ball.
        for (int i = 0; i < 2 && m.grounded; ++i) {
            auto& f = feet[i];
            if (!f.planted) continue;
            const float behind = wrapPi(hips.value + toeOut(i == 0) - f.yaw);
            const float free = (behind * (i == 0 ? 1.f : -1.f) > 0.f ? 34.f : 46.f) * kDeg;// a foot turns out easier than in
            if (std::abs(behind) <= free) continue;
            const float by = (behind - std::copysign(free, behind)) * approach(13.f, dt);
            const float ball = data().ball * scale;
            const Vector3 pivot = f.base + Vector3(std::sin(f.yaw), 0.f, std::cos(f.yaw)) * ball;
            f.yaw += by;
            const float y = f.base.y;
            f.base = pivot - Vector3(std::sin(f.yaw), 0.f, std::cos(f.yaw)) * ball;
            f.base.y = y;
        }

        // a knee bend that swings back: landings
        const float k = 17.f;
        for (int n = 0; n < 4; ++n) {
            dipRate += (-k * k * dip - 2.f * 0.82f * k * dipRate) * dt * 0.25f;
            dip += dipRate * dt * 0.25f;
        }
        give.step(dip, 20.f, dt);
        {
            const float w = 8.5f;
            const Vector3 push = accel.value * (m.grounded ? 1.f : 0.2f);
            for (int n = 0; n < 4; ++n) {
                const float part = 0.25f * dt;
                const auto swing = [&](float& x, float& rate, float force) {
                    rate += (-w * w * x - 2.f * 0.42f * w * rate + w * w * force) * part;
                    x += rate * part;
                };
                swing(carryPitch, carryPitchRate, std::clamp(-0.95f * push.z, -7.f * (1.f - 0.8f * eager.value), 11.f));
                swing(carryRoll, carryRollRate, std::clamp(0.55f * push.x, -6.f, 6.f) * (1.f - 0.6f * eager.value));
            }
        }
        phaseOffset *= 1.f - approach(7.f, dt);

        // --- the ground under the body: each foot counts as much as it carries
        {
            float l = 0.5f;
            if (!standing) {
                const float beta = duty(v, run.value);
                l = 0.5f + 0.5f * std::cos(math::TWO_PI * (phase - 0.5f * beta));
            }
            const auto height = [&](const FootState& f) {
                return f.planted ? f.base.y : mix(f.from.y, f.to.y, smooth(0.1f, 0.95f, f.progress));
            };
            const float a = height(feet[0]), b = height(feet[1]);
            float ref = mix(b, a, l);
            ref = mix(mix(std::min(a, b), 0.5f * (a + b), 0.35f), ref, moving.value);
            // Running, the body is in the air half the time and goes its own way over the steps: along
            // the line of the ground just behind and just ahead.
            float line = m.position.y;
            if (probe && m.grounded && run.value > 0.01f) {
                line = 0.f;
                for (int k = -3; k <= 3; ++k) {
                    const float t = 0.065f * static_cast<float>(k);
                    const Vector3 at = t > 0.f ? placeIn(t).position : m.position + flat * t;
                    line += groundAt(at, m.position.y).point.y / 7.f;
                }
            }
            path.step(line, 24.f, dt);
            ref = mix(ref, path.value + path.velocity * (1.8f / 24.f), 0.9f * run.value);
            const float was = support.value;
            if (m.grounded) {
                support.step(ref, 30.f, dt);
            } else {// off the ground the body goes exactly where the motion says
                path.reset(m.position.y);
                // ... but for the push: the launch takes the hips a tenth of a second to follow.
                if (wasGrounded) {
                    lag.value = support.value - (m.position.y - m.velocity.y * dt);
                    lag.velocity = -std::clamp(m.velocity.y, 0.f, 6.f);
                }
                lag.step(0.f, 17.f, dt);
                support.reset(m.position.y + lag.value);
            }
            // What the hips have given way already does not count twice when the ground follows. It runs
            // out gradually, or the hips would fall the moment it is used up.
            if (const float sunk = was - support.value; m.grounded && sunk > 0.f) {
                drop.value = std::max(0.f, drop.value - sunk * smooth(0.f, 0.10f * size(), drop.value));
            }
            const float up = v > 0.3f && m.grounded ? std::clamp((support.value - was) / dt / std::max(flat.length(), 0.3f), -1.f, 1.f) : 0.f;
            climb.step(up, 4.f, dt);
        }
        stepping.step(standing ? 0.f : 1.f, 11.f, dt);
        {
            float most = 0.f;
            for (const auto& f : feet) {
                const float by = (f.to.y - f.from.y) / size();
                const float now = f.planted ? 0.f : by * smooth(0.f, 0.3f, f.progress);
                if (std::abs(now) > std::abs(most)) most = now;
            }
            tall.step(m.grounded ? std::clamp(most, -0.5f, 0.5f) : 0.f, 7.f, dt);
        }
        lookStep(dt);
        gesticulate(dt);
        solve(dt);
    }

    // ------------------------------------------------------------------ on a ladder

    [[nodiscard]] LadderRoute::Body climber() const {
        const auto& d = data();
        return {size(), leg(), d.ankleHeight * scale, d.hipHeight * scale, d.ball * scale - 0.027f * size()};
    }

    // Forgets whatever held it.
    void letGo() {
        way = nullptr;
        seat = nullptr;
        moves = std::nullopt;
        crawls = false;
        given = std::nullopt;
        switched = false;
        settling = 0.f;
        kneesTo.reset(0.f);
        apart = {};
        for (auto& g : grip) g.come = g.turned = 0.f;
    }

    // What is left of the walk runs out.
    void leaveWalk(float dt, const Motion& m) {

        for (auto* f : {&speed, &run, &eager, &moving, &crouch, &spin, &sink, &inward, &hipTurn, &climb, &drop, &stepping, &tall, &give, &air}) f->step(0.f, 14.f, dt);
        accel.step({}, 10.f, dt);
        travel.step({}, 10.f, dt);
        hips.reset(m.yaw);
        lastVelocity.set(0.f, 0.f, 0.f);
        for (float* x : {&carryPitch, &carryPitchRate, &carryRoll, &carryRollRate, &dip, &dipRate, &phaseOffset}) *x *= 1.f - approach(9.f, dt);
        fall = hurry = 0.f;
        clears[0] = clears[1] = 0.f;
        standing = true;
        support.reset(m.position.y);
        path.reset(m.position.y);
    }

    // The foot is where it is given, and says so when it comes down.
    void putFoot(int i, const Vector3& base, float yaw, float pitch, bool holds_, float strength = 0.35f) {

        auto& f = feet[i];
        const bool lands = holds_ && !f.planted;
        f.planted = holds_;
        f.yaw = f.fromYaw = f.toYaw = yaw;
        f.base = f.from = f.to = base;
        f.normal = f.fromNormal = f.toNormal = Vector3(0.f, 1.f, 0.f);
        f.pitch = f.landPitch = f.leftPitch = f.shown = pitch;
        f.progress = 1.f;
        f.lift = f.rolls = f.knee = f.tips = f.high = 0.f;
        raised[i] = std::nullopt;
        overdue[i] = false;
        if (lands && footstep) footstep(i == 0, f.base, strength);
    }

    // `elsewhere`: it was put there, and does not go on from where it was.
    void climbLadder(float dt, const Motion& m, bool elsewhere) {

        time += dt;
        if (way != m.ladder) {
            seat = nullptr;
            moves = std::nullopt;
            crawls = false;
            for (auto& w : splay) w.reset(10.f * kDeg);
            kneesTo.reset(0.f);
            stoodLow = m.climbed < 0.5f * m.ladder->length();
            for (int i = 0; i < 2; ++i) {
                const bool left = i == 0;
                const auto& f = feet[i];
                if (f.planted && m.grounded) stands[i] = {f.base, f.yaw};
                else stands[i] = {groundAt(neutral(left, m.position, m.yaw), m.position.y).point, m.yaw + toeOut(left)};
            }
            way = m.ladder;
            climbed = m.climbed;
            ascent.reset(0.f);
            switched = !elsewhere;
            if (elsewhere) settling = 0.f, apart = {};
        }
        motion = m;
        ascent.step((m.climbed - climbed) / dt, 9.f, dt);
        climbed = m.climbed;
        holds = way->at(climbed, climber(), stoodLow ? &stands : nullptr, stoodLow ? nullptr : &stands);
        holds.hips = holds.hips + (m.position - way->place(climbed));

        leaveWalk(dt, m);
        yawRate *= 1.f - approach(9.f, dt);
        goes = false;
        still = std::max(0.f, still) + dt;
        for (int i = 0; i < 2; ++i) {
            const auto& h = holds.foot[i];
            putFoot(i, h.contact - Vector3(std::sin(h.yaw), 0.f, std::cos(h.yaw)) * climber().contact, h.yaw, h.pitch, h.holds);
        }
        for (auto& g : playing) g.release(std::min(g.gesture.out, 0.25f));// it needs its hands
        lookStep(dt);
        gesticulate(dt);

        // --- as the ladder has it
        const Vector3 &a = holds.pelvis, &b = holds.chest;
        const float breath = std::sin(1.55f * time);
        Given g;
        g.heading = Quat::aboutY(m.yaw);
        g.hips = holds.hips;
        g.pelvis = Quat::aboutY(a.y) * Quat::aboutZ(a.z) * Quat::aboutX(a.x);
        g.chest = Quat::aboutY(b.y + 0.2f * lookYaw.value) * Quat::aboutZ(b.z) * Quat::aboutX(b.x + 0.12f * lookPitch.value + 0.5f * breath * kDeg);
        g.head = Quat::aboutY(lookYaw.value + 0.3f * b.y) * Quat::aboutZ(0.3f * b.z) * Quat::aboutX(lookPitch.value + 0.2f * b.x);
        for (int i = 0; i < 2; ++i) {
            const auto& f = holds.foot[i];
            auto& to = g.foot[i];
            to.turn = Quat::aboutY(f.yaw) * Quat::aboutX(-f.pitch);
            to.ankle = f.contact + to.turn * Vector3(0.f, data().ankleHeight * scale, -climber().contact);
            to.bend = f.flat ? std::clamp(-f.pitch, 0.f, 62.f * kDeg) : 0.f;
        }
        given = g;
        solve(dt);
    }

    // Back to walking, or falling.
    void stepOff(const Motion& m) {

        const FootState was[2] = {feet[0], feet[1]};
        const auto yaw = lookYaw, pitch = lookPitch;
        const Quat turned = Quat::aboutY(m.yaw).inverse() * given->heading;
        for (auto& k : knee) k = turned * k;
        // out of a car only where its feet are on the ground
        const bool stood = way || moves || crawls || (seat && besideKnown && feet[0].planted && feet[1].planted && seated < 0.18f);
        const bool runs = moves && moves->route().obstacle().kind != ObstacleRoute::Kind::Climb && m.grounded;
        const int leads = moves ? moves->leads() : 0;
        begin(m);
        lookYaw = yaw;
        lookPitch = pitch;
        lag.reset(0.f);
        if (m.grounded && stood) {
            for (int i = 0; i < 2; ++i) {
                feet[i] = was[i];
                feet[i].pitch = 0.f;
            }
            support.reset(0.5f * (feet[0].base.y + feet[1].base.y));
        }
        if (runs) runOn(m, leads);
        way = nullptr;
        seat = nullptr;
        moves = std::nullopt;
        crawls = false;
        given = std::nullopt;
        switched = true;
    }

    // On from a vault without a stop: the foot that came down first carries, and the other one is on its way.
    void runOn(const Motion& m, int leads) {

        const Vector3 flat(m.velocity.x, 0.f, m.velocity.z);
        support.reset(feet[leads].base.y);
        lastVelocity = flat;
        if (flat.length() < 0.12f * std::sqrt(size())) return;
        stride(m, leads, 0.f, 1.f);
        standing = false;
        still = 0.f;
        feet[1 - leads].planted = true;// until its step begins, in this very frame
    }

    // The stride it goes on with, `before` it does and as much of it as it has then.
    void stride(const Motion& m, int leads, float before, float much) {

        const Vector3 flat(m.velocity.x, 0.f, m.velocity.z);
        const float v = flat.length() / std::sqrt(size()), r = runShare(v);
        speed.reset(v * much);
        run.reset(r * much);
        eager.reset(r * much);
        moving.reset(smooth(0.05f, 0.5f, v) * much);
        travel.reset(Quat::aboutY(-m.yaw) * normalized(flat) * much);
        const float other = std::max(0.54f, duty(v, r) + 0.01f);
        phase = fract(other + (leads == 0 ? 0.5f : 0.f) - before * cadence(v, r) / std::sqrt(size()));
    }

    // ------------------------------------------------------------------ on hands and knees, over a fence or up a wall

    [[nodiscard]] HeldBody held() const {
        const auto& d = data();
        const auto &shoulder = d.bones[Rig::UpperArmL].position, &elbow = d.bones[Rig::LowerArmL].position, &wrist = d.bones[Rig::HandL].position;
        const auto& hip = d.bones[Rig::ThighL].position;
        return {size(), d.hipHeight * scale, d.thigh * scale, d.calf * scale, d.ankleHeight * scale, d.ball * scale, std::abs(hip.x) * scale,
                (shoulder.distanceTo(elbow) + elbow.distanceTo(wrist)) * scale, std::abs(shoulder.x) * scale, (shoulder.y - hip.y) * scale};
    }

    [[nodiscard]] std::array<HeldStand, 2> standing_(const Motion& m, bool elsewhere) const {
        std::array<HeldStand, 2> out;
        for (int i = 0; i < 2; ++i) {
            const auto& f = feet[i];
            if (m.grounded && !elsewhere) out[i] = {f.base, f.yaw, f.planted, f.planted ? raised[i].value_or(f.pitch) : 0.f};
            else out[i] = {groundAt(neutral(i == 0, m.position, m.yaw), m.position.y).point, m.yaw + toeOut(i == 0), true};
        }
        return out;
    }

    // The body as a plan has it.
    void hold(float dt, const Motion& m, const HeldPose& p, const HeldPose* soon, float later, float strength) {

        leaveWalk(dt, m);
        if (moves && moves->route().obstacle().kind != ObstacleRoute::Kind::Climb && std::hypot(m.velocity.x, m.velocity.z) > 0.12f) {// its arms swing on into the run
            if (const float left = std::max(moves->route().length() - m.passed, 0.f); left < 0.30f) stride(m, moves->leads(), left, smooth(0.30f, 0.02f, left));
        }
        for (auto& g : playing) g.release(std::min(g.gesture.out, 0.25f));// it needs its hands
        for (int i = 0; i < 2; ++i) putFoot(i, p.foot[i].base, p.foot[i].yaw, p.foot[i].pitch, p.foot[i].holds, strength);
        lookStep(dt);
        gesticulate(dt);

        const auto turn = [](const Vector3& a) { return Quat::aboutY(a.y) * Quat::aboutZ(a.z) * Quat::aboutX(a.x); };
        Given g;
        g.heading = Quat::aboutY(m.yaw);
        g.hips = p.hips;
        g.pelvis = p.tilt * turn(p.pelvis);
        g.chest = p.tilt * turn(p.chest);
        g.head = Quat::aboutY(0.6f * p.look * lookYaw.value) * p.tilt * turn(p.head + Vector3(0.6f * p.look * lookPitch.value, 0.f, 0.f));
        for (int i = 0; i < 2; ++i) {
            const auto& f = p.foot[i];
            g.foot[i] = {f.ankle, f.turn, f.bend, soon ? (soon->foot[i].ankle - f.ankle) * (1.f / later) : Vector3()};
            knee[i] = f.knee;
            const auto& h = p.hand[i];
            auto& to = grip[i];
            to.come = h.come;
            to.turned = h.turned;
            to.close = false;
            to.hand.to = HumanoidGesture::Hand::To::World;
            to.hand.at = h.wrist;
            to.hand.fingers = h.fingers;
            to.hand.palm = h.palm;
            to.hand.elbow = h.elbow;
            to.hand.raise = h.raise;
            to.hand.reach = h.reach;
            to.hand.curl = {0.6f * h.curl, h.curl, h.curl, h.curl, h.curl};
        }
        given = g;
        solve(dt);
    }

    void pass(float dt, const Motion& m) {

        time += dt;
        if (!moves || &moves->route() != m.over.get()) {
            moves.emplace(m.over, held(), standing_(m, false));
            way = nullptr;
            seat = nullptr;
            crawls = false;
            kneesTo.reset(0.f);
            switched = true;
        }
        motion = m;
        goes = true;
        still = 0.f;
        yawRate *= 1.f - approach(9.f, dt);
        constexpr float later = 0.005f;
        const auto soon = moves->at(m.passed + later);
        hold(dt, m, moves->at(m.passed), &soon, later, 0.7f);
    }

    void crawl(float dt, const Motion& m, bool elsewhere) {

        time += dt;
        if (dt > 0.f) yawRate += (std::clamp(wrapPi(m.yaw - motion.yaw) / dt, -4.f, 4.f) - yawRate) * approach(9.f, dt);
        const bool fresh = !crawls || elsewhere;
        const auto stands_ = standing_(m, elsewhere);
        motion = m;
        const CrawlGait::Place place{m.position, m.yaw};
        const CrawlGait::World world{[this](const Vector3& at) { return groundAt(at, motion.position.y).point; },
                                     [this](float t) {
                                         const auto p = placeIn(t);
                                         return CrawlGait::Place{p.position, p.yaw};
                                     },
                                     nullptr};
        if (fresh) {
            crawler.begin(place, stands_, held(), world);
            lying.begin(held());
            way = nullptr;
            seat = nullptr;
            moves = std::nullopt;
            crawls = true;
            kneesTo.reset(elsewhere ? 1.f : 0.f);
            switched = !elsewhere;
            if (elsewhere) settling = 0.f, apart = {};
        }
        const Place later = placeIn(0.35f);
        const float v = std::hypot(m.velocity.x, m.velocity.z);
        goes = m.crawl >= 1.f && m.lie <= 0.f && (v > 0.06f || std::hypot(later.position.x - m.position.x, later.position.z - m.position.z) > 0.03f * size() ||
                                  std::abs(wrapPi(later.yaw - m.yaw)) > 0.05f);
        still = goes ? 0.f : std::max(0.f, still) + dt;
        if (m.lie >= 1.f) crawler.rest(place, world);// where it has rolled to
        auto pose = crawler.update(dt, m.crawl, place, v + 0.35f * std::abs(yawRate) * size(), goes, world);
        if (m.lie > 0.f) pose = lying.update(dt, m.lie, m.rolled, place, pose, world);
        hold(dt, m, pose, nullptr, 1.f, 0.12f);
    }

    // ------------------------------------------------------------------ in a car

    [[nodiscard]] SeatRoute::Body driver() const {
        const auto& d = data();
        return {size(), leg(), d.ankleHeight * scale, d.hipHeight * scale, d.ball * scale, d.heel * scale, std::abs(d.bones[Rig::ThighL].position.x) * scale};
    }

    void sit(float dt, const Motion& m, bool elsewhere) {

        time += dt;
        const auto& r = *m.ride;
        const Quat car = Quat::from(r.rotation).normalized(), back = car.inverse();
        if (!seat) {
            way = nullptr;
            moves = std::nullopt;
            crawls = false;
            besideKnown = r.along < 0.5f * r.way->length() && m.grounded && !elsewhere;
            for (int i = 0; i < 2 && besideKnown; ++i) {
                const auto& f = feet[i];
                if (f.planted) beside[i] = {f.base, f.normal, f.yaw};
                else beside[i] = standAt(i, m.position, m.yaw);
            }
            kneesTo.reset(elsewhere ? 1.f : 0.f);
            overBrake.reset(0.f);
            sway.reset({});
            switched = true;
        }
        if (elsewhere) {
            switched = false;
            settling = 0.f;
            apart = {};
        }
        seat = r.way;
        seated = r.along;
        if (dt > 0.f) yawRate += (std::clamp(wrapPi(m.yaw - motion.yaw) / dt, -4.f, 4.f) - yawRate) * approach(9.f, dt);
        motion = m;

        // --- the ground beside the car: looked for again on the way out
        if (seated >= seat->length()) {
            besideKnown = false;
        } else if (!besideKnown) {
            besideKnown = true;
            const Vector3 ahead = car * Vector3(std::sin(r.besideYaw), 0.f, std::cos(r.besideYaw));
            for (int i = 0; i < 2; ++i) beside[i] = standAt(i, r.position + car * r.beside, std::atan2(ahead.x, ahead.z));
        }
        std::array<SeatRoute::Stand, 2> feetAt;
        for (int i = 0; i < 2; ++i) {
            const Vector3 ahead = back * Vector3(std::sin(beside[i].yaw), 0.f, std::cos(beside[i].yaw));
            feetAt[i] = {back * (beside[i].base - r.position), back * beside[i].normal, std::atan2(ahead.x, ahead.z)};
        }

        // --- the right foot is over the brake from the moment it is needed there until it is off the throttle
        if (r.brake > 0.02f) onBrake = true;
        else if (r.throttle > 0.02f) onBrake = false;
        overBrake.step(onBrake ? 1.f : 0.f, 30.f, dt);
        sits = seat->at(seated, driver(), {r.beside, r.besideYaw, back * Vector3(0.f, 1.f, 0.f)}, feetAt, {r.steeringWheel, r.throttle, r.brake, overBrake.value});

        leaveWalk(dt, m);
        goes = true;
        still = 0.f;
        const float there = smooth(1.9f, seat->length(), seated);
        backing = r.reverse ? backing + dt : 0.f;
        for (int i = 0; i < 2; ++i) {
            const auto& f = sits.foot[i];
            const bool out = seated < 0.05f;
            const Vector3 sole = r.position + car * (f.ankle - f.turn * Vector3(0.f, driver().ankle, 0.f)), ahead = car * (f.turn * Vector3(0.f, 0.f, 1.f));
            putFoot(i, out ? beside[i].base : sole, out ? beside[i].yaw : std::atan2(ahead.x, ahead.z), std::asin(std::clamp(ahead.y, -1.f, 1.f)), f.holds);
            if (out) feet[i].normal = feet[i].fromNormal = feet[i].toNormal = beside[i].normal;
        }
        if (there < 1.f) {
            for (auto& g : playing) g.release(std::min(g.gesture.out, 0.25f));
        }
        lookStep(dt);
        gesticulate(dt);

        // --- The trunk gives a little to what it feels, and the head keeps itself level and looks into the bend.
        const Vector3 felt(std::clamp(r.acceleration.x, -11.f, 11.f), 0.f, std::clamp(r.acceleration.z, -11.f, 11.f));
        sway.step(felt, 8.f, dt);
        const float roll = 0.32f * sway.value.x * there * kDeg, pitch = (sway.value.z < 0.f ? -0.42f : -0.10f) * sway.value.z * there * kDeg;
        const Vector3 up = back * Vector3(0.f, 1.f, 0.f);
        const float level = 0.45f * there * clamp01(2.f * up.y);
        const float breath = std::sin(1.55f * time);
        const Quat lean = Quat::aboutZ(roll + 0.5f * extra.chest.z * -kDeg) * Quat::aboutX(pitch + (0.5f * extra.chest.x - 0.4f * breath) * kDeg);
        Given g;
        g.heading = car;
        g.hips = r.position + car * sits.hips + (m.position - (r.position + car * seat->place(seated, {r.beside, r.besideYaw, up})));
        g.pelvis = sits.pelvis;
        g.chest = lean * Quat::aboutY(0.16f * lookYaw.value + 0.5f * extra.chest.y * kDeg) * sits.chest;
        g.head = Quat::aboutZ(std::clamp(-level * up.x, -0.30f, 0.30f)) * Quat::aboutX(std::clamp(level * up.z, -0.30f, 0.30f)) * sits.head *
                 Quat::aboutY(lookYaw.value + extra.head.y * kDeg) * Quat::aboutZ(-extra.head.z * kDeg) * Quat::aboutX(lookPitch.value + extra.head.x * kDeg);
        for (int i = 0; i < 2; ++i) {
            const auto& f = sits.foot[i];
            g.foot[i] = {r.position + car * f.ankle, car * f.turn, f.bend};
            knee[i] = normalized(f.knee);
        }
        given = g;
        solve(dt);
    }

    [[nodiscard]] SeatRoute::Stand standAt(int i, const Vector3& place, float yaw) const {

        const Ground g = groundAt(neutral(i == 0, place, yaw), place.y);
        return {g.point, g.normal, yaw + toeOut(i == 0)};
    }

    // The hands on the post and the steering wheel, for hands().
    void takeWheel() {

        const float s = size();
        const auto& r = *motion.ride;
        const Quat car = Quat::from(r.rotation).normalized();
        for (int i = 0; i < 2; ++i) {
            const auto& h = sits.hand[i];
            auto& g = grip[i];
            g.close = true;
            g.come = h.come;
            g.turned = h.turned;
            if (h.come <= 0.f) continue;
            const float side = i == 0 ? 1.f : -1.f;
            const auto mirrored = [&](const Vector3& v) { return Vector3(v.x * side, v.y, v.z); };
            const float thick = h.radius / s;
            const Vector3 wrist = h.fingers * (-0.083f * s) - h.palm * ((0.020f + thick + 0.014f * (1.f - h.close)) * s);
            g.hand.to = HumanoidGesture::Hand::To::World;
            g.hand.at = r.position + car * (h.bar + wrist);
            g.hand.fingers = mirrored(h.fingers);
            g.hand.palm = mirrored(h.palm);
            g.hand.elbow = mirrored(h.elbow);
            // the shoulder goes after a hand that is far off
            const Vector3 shoulder = sits.hips + sits.chest * Vector3(side * 0.181f * s, 0.475f * s, 0.f);
            const float far = smooth(0.46f, 0.56f, shoulder.distanceTo(h.bar + wrist) / s);
            g.hand.raise = 3.f + 7.f * far;
            g.hand.reach = 5.f + 18.f * far;
            const float over = thick - 0.0125f, full = std::clamp(0.78f - 19.f * over, 0.3f, 1.f), c = mix(0.22f, 1.f, h.close);
            // the thumb goes over it, the further round the thicker it is
            g.hand.curl = {mix(-0.30f, 0.70f + 32.f * over, h.close), (full - 0.05f) * c, full * c, (full - 0.04f) * c, (full - 0.20f) * c};
        }
    }

    // The hands on what the way up the ladder has for them, for hands().
    void takeHold(const Vector3& hipsAt) {

        const float s = size();
        for (int i = 0; i < 2; ++i) {
            const auto& h = holds.hand[i];
            auto& g = grip[i];
            g.come = h.come;
            g.turned = h.turned;
            g.close = true;
            if (h.come <= 0.f) continue;
            const float side = i == 0 ? 1.f : -1.f;
            // from the shoulder, seen by the climber, the left one's way round
            Vector3 d = Quat::aboutY(-motion.yaw) * (h.bar - hipsAt);
            d = Vector3(d.x * side - 0.18f * s, d.y - 0.46f * s, d.z - 0.10f * s);
            // The fingers go over a rung from below, the steeper the higher it is; round a post they go
            // from the inside, further out as the body passes it.
            const float steep = mix(50.f * kDeg, std::clamp(std::atan2(d.y + 0.24f * s, std::max(d.z, 0.05f * s)), 10.f * kDeg, 85.f * kDeg), 0.75f);
            const float out = std::clamp(std::atan2(d.x + 0.08f * s, d.z), 15.f * kDeg, 115.f * kDeg);
            const Vector3 fingers = normalized(mix(Vector3(0.f, std::sin(steep), std::cos(steep)), Vector3(std::sin(out), 0.f, std::cos(out)), h.upright));
            const Vector3 palm = orthogonal(mix(Vector3(0.f, -std::cos(steep), std::sin(steep)), Vector3(-std::cos(out), 0.f, std::sin(out)), h.upright), fingers);
            const float thick = h.radius / s;
            const Vector3 wrist = fingers * (-0.083f * s) - palm * ((0.020f + thick + 0.014f * (1.f - h.close)) * s);
            g.hand.to = HumanoidGesture::Hand::To::World;
            g.hand.at = h.bar + Quat::aboutY(motion.yaw) * Vector3(wrist.x * side, wrist.y, wrist.z);
            g.hand.fingers = fingers;
            g.hand.palm = palm;
            g.hand.elbow = mix(Vector3(0.22f, -1.f, -0.25f), Vector3(0.30f, -1.f, -0.35f), h.upright);
            g.hand.raise = 14.f * smooth(-0.05f, 0.45f, d.y / s);
            g.hand.reach = 7.f * smooth(0.10f, 0.45f, d.z / s);
            // closed as far as a bar of this size lets the fingers
            const float full = std::clamp(0.82f - 19.f * (thick - 0.0125f), 0.3f, 1.f), c = mix(0.22f, 1.f, h.close);
            g.hand.curl = {0.85f * full * c, (full - 0.03f) * c, full * c, full * c, (full - 0.13f) * c};
        }
    }

    // How far out a knee points, for it to stay on the climber's side of the rungs: further the more the
    // leg is bent.
    [[nodiscard]] float kneeOut(int i, const Vector3& hip, const Vector3& ankle) const {

        const auto& d = data();
        const float s = size(), l1 = d.thigh * scale, l2 = d.calf * scale;
        const Vector3 ahead(std::sin(motion.yaw), 0.f, std::cos(motion.yaw));
        const Vector3 aside = Vector3(ahead.z, 0.f, -ahead.x) * (i == 0 ? 1.f : -1.f);
        const float dist = std::clamp(ankle.distanceTo(hip), 0.1f * (l1 + l2), 0.9995f * (l1 + l2));
        const Vector3 a = normalized(ankle - hip, {0.f, -1.f, 0.f});
        const float c = std::clamp((l1 * l1 + dist * dist - l2 * l2) / (2.f * l1 * dist), -1.f, 1.f);
        const auto pole = [&](float w) { return ahead * std::cos(w) + aside * std::sin(w); };
        const auto past = [&](float w) {
            const Vector3 knee = way->fromScene(hip + (a * c + orthogonal(pole(w), a) * std::sqrt(std::max(0.f, 1.f - c * c))) * l1);
            // over the landing there are no rungs
            const float free = way->leadsUp() ? smooth(-0.10f, 0.35f, (knee.y - way->height()) / s) : 0.f;
            return knee.z - way->plane(knee.y) + 0.085f * s - 0.6f * s * free;
        };
        float lo = 10.f * kDeg, hi = 80.f * kDeg;
        if (past(lo) <= 0.f) return lo;
        for (int n = 0; n < 12; ++n) {
            const float w = 0.5f * (lo + hi);
            if (past(w) > 0.f) lo = w;
            else hi = w;
        }
        return hi;
    }

    // The hips face where the body does, as far as the feet let them: while the legs are still turned
    // the other way the hips wait for the next step, and the chest and the head go first.
    void turnHips(float dt) {

        const auto turned = [&](int i) {
            const float by = wrapPi(feet[i].yaw - toeOut(i == 0) - motion.yaw - 0.7f * hipTurn.value);
            // One that is half a turn behind might as well be half a turn ahead: it holds the hips no longer.
            return std::clamp(by, -2.2f, 2.2f) * (1.f - smooth(1.9f, 2.9f, std::abs(by)));
        };
        const float beta = duty(speed.value, run.value);
        const float l = standing ? 0.5f : 0.5f + 0.28f * std::cos(math::TWO_PI * (phase - 0.5f * beta));
        const float legs = turned(0) * l + turned(1) * (1.f - l);
        constexpr float free = 24.f * kDeg;
        const float held = legs - std::clamp(legs, -free, free);
        const float still_ = 0.62f * std::clamp(0.5f * (turned(0) + turned(1)), -1.1f, 1.1f);
        const float target = motion.yaw + hipTurn.value + mix(still_, held, moving.value) * (1.f - air.value);
        hips.step(hips.value + wrapPi(target - hips.value), 24.f, dt);
        hips.value = wrapPi(hips.value);
    }

    void land(float impact) {

        // Both feet come down where they are over the ground now; the gait goes on from there.
        dipRate -= std::min(impact, 9.f);
        const float v = speed.value;
        for (int i = 0; i < 2; ++i) {
            auto& f = feet[i];
            const bool left = i == 0;
            const bool leads = left == leftLeads;
            const float stride = std::min(v * 0.09f, 0.26f) * (leads ? 1.f : -1.f);
            const Vector3 fwd = normalized(Vector3(motion.velocity.x, 0.f, motion.velocity.z), {std::sin(motion.yaw), 0.f, std::cos(motion.yaw)});
            f.yaw = motion.yaw + toeOut(left);
            const Ground g = foothold(neutral(left, motion.position, motion.yaw) + fwd * (stride * size()), f.yaw, motion.position.y);
            f.base = f.from = f.to = g.point;
            f.normal = f.toNormal = f.fromNormal = g.normal;
            f.toYaw = f.fromYaw = f.yaw;
            f.planted = true;
            f.progress = 1.f;
            f.landPitch = 0.f;
            f.stands = f.rolls = f.knee = f.tips = 0.f;
            f.shown = f.pitch;
            if (footstep) footstep(left, f.base, clamp01(0.4f + 0.1f * impact));
        }
        standing = v < 0.12f;
        jumpPhase(leftLeads ? 0.04f : 0.54f);
    }

    void lookStep(float dt) {

        float yaw = 0.f, pitch = 0.f;
        if (look) {
            const Vector3 eye = motion.position + Vector3(0.f, data().bones[Rig::Head].position.y * scale, 0.f);
            const Vector3 d = *look - eye;
            const float flat = std::sqrt(d.x * d.x + d.z * d.z);
            if (flat > 1e-3f) yaw = wrapPi(std::atan2(d.x, d.z) - motion.yaw);
            pitch = std::atan2(-d.y, std::max(flat, 1e-3f));
            // out of reach behind the back: look ahead again
            if (std::abs(yaw) > 125.f * kDeg) yaw = pitch = 0.f;
            yaw = std::clamp(yaw, -78.f * kDeg, 78.f * kDeg);
            pitch = std::clamp(pitch, -45.f * kDeg, 45.f * kDeg);
            if (seat) {
                yaw *= smooth(1.9f, seat->length(), seated);
                pitch *= smooth(1.9f, seat->length(), seated);
            }
        } else if (seat) {
            // into the bend, and over the shoulder on the way back
            const float bend = std::clamp(0.75f * motion.ride->steer + 0.38f * yawRate, -0.75f, 0.75f);
            yaw = smooth(1.9f, seat->length(), seated) * (backing > 0.3f ? -76.f * kDeg : bend);
        } else if (way) {
            // up to the hands, or down past the foot that goes first
            const float up = std::clamp(ascent.value, -1.f, 1.f);
            pitch = (up > 0.f ? -21.f * up : -30.f * up) * kDeg;
            yaw = up < 0.f ? up * 16.f * kDeg * std::sin(math::PI * climbed) : 0.f;
        } else {
            // glance into a turn, and around a little when there is nothing to do
            yaw = std::clamp(0.22f * yawRate, -32.f * kDeg, 32.f * kDeg);
            const float idle = (1.f - moving.value) * smooth(1.5f, 4.f, still);
            yaw += idle * 11.f * kDeg * std::sin(0.43f * time) * std::sin(0.171f * time + 1.f);
            pitch += idle * 3.f * kDeg * std::sin(0.31f * time + 2.f);
        }
        lookYaw.step(yaw, seat ? 6.f : 8.f, dt);
        lookPitch.step(pitch, 8.f, dt);
    }

    // ------------------------------------------------------------------ gestures

    void gesticulate(float dt) {

        for (auto& g : playing) {
            g.time += dt;
            if (g.gesture.length > 0.f && g.time >= g.gesture.length - g.gesture.out) g.release(g.gesture.out);
            if (g.gesture.standing && (goes || !motion.grounded)) g.release(std::min(g.gesture.out, 0.55f));
        }
        std::erase_if(playing, [](const Playing& g) { return g.over && g.time > *g.over + g.out + kHandLag; });

        extra = {};
        const float still_ = 1.f - moving.value;
        for (auto& g : playing) {
            const float w = g.weight();
            HumanoidGesture::Moment now{g.time, w, motion.position, motion.yaw, size(), {}};
            now.ground = [&](const Vector3& seen) -> std::optional<float> {
                if (!probe) return std::nullopt;
                const float top = 0.9f * size();
                const auto hit = probe(now.scene({seen.x, 0.f, seen.z}) + Vector3(0.f, top, 0.f), 2.f * top);
                if (!hit) return std::nullopt;
                return (hit->point.y - motion.position.y) / size();
            };
            g.pose = g.gesture.pose ? g.gesture.pose(now) : HumanoidGesture::Pose{};
            extra.chest += g.pose.chest * w;
            extra.head += g.pose.head * w;
            extra.pelvis += g.pose.pelvis * w;
            extra.hips += g.pose.hips * (w * (g.gesture.standing ? 1.f : still_));
        }
    }

    // Puts the arms where the gestures want the hands, or a ladder or a car.
    void hands(Pose& pose, const std::function<Vector3(const Vector3&)>& toRoot, const Quat& body) {

        curled[0] = curled[1] = 0.f;
        if (playing.empty() && grip[0].come <= 0.f && grip[1].come <= 0.f) return;
        using Hand = HumanoidGesture::Hand;
        const auto& d = data();
        auto& q = pose.joint;
        const int top = d.bones[Rig::Spine3].node ? Rig::Spine3 : (d.bones[Rig::Spine2].node ? Rig::Spine2 : Rig::Spine1);
        const Quat chest = q[top], unchest = chest.inverse();

        // Where the joints above the arms are, in the root's frame.
        std::array<Vector3, Rig::JointCount> at;
        const auto below = [&](int j, const Quat& above) {
            const auto& b = d.bones[j];
            return at[b.parent] + (above * d.bones[b.parent].rotation) * b.offset;
        };
        at[Rig::Pelvis] = pose.pelvis;
        for (int j = Rig::Spine1; j < Rig::JointCount; ++j) {
            if (d.bones[j].node) at[j] = below(j, q[d.bones[j].parent]);
        }
        const float body_ = (d.thigh + d.calf) / 0.855f;

        // `weight` of the shoulder, the arm and the hand: 0 as it is, 1 where it is wanted. It gets there
        // round the shoulder, or `straight`, close to the body.
        const auto put = [&](int i, const Hand* hand, const Vector3& weight, bool straight = false) {
            const float side = i == 0 ? 1.f : -1.f;
            const int o = i * kRight;
            const int clavicle = Rig::ClavicleL + o, upper = Rig::UpperArmL + o, lower = Rig::LowerArmL + o, wrist = Rig::HandL + o;
            const float l1 = d.bones[upper].position.distanceTo(d.bones[lower].position);
            const float l2 = d.bones[lower].position.distanceTo(d.bones[wrist].position);
            const auto mirrored = [&](const Vector3& v) { return Vector3(v.x * side, v.y, v.z); };

            // --- the shoulder
            const Quat collar = chest * Quat::aboutY(-side * hand->reach * kDeg) * Quat::aboutZ(side * hand->raise * kDeg);
            const bool hung = d.bones[upper].parent == clavicle;
            const Vector3 shoulder = hung ? below(upper, collar) : at[upper];

            // --- the wrist
            Quat frame = chest;
            Vector3 target;
            switch (hand->to) {
                case Hand::To::Shoulder:
                    target = shoulder + chest * (mirrored(hand->at) * ((l1 + l2) / 0.534f));
                    break;
                case Hand::To::Chest:
                    target = (at[Rig::UpperArmL] + at[Rig::UpperArmR]) * 0.5f + chest * (mirrored(hand->at) * body_);
                    break;
                case Hand::To::Head:
                    frame = q[Rig::Head];
                    target = at[Rig::Head] + frame * (mirrored(hand->at) * body_);
                    break;
                case Hand::To::Hips:
                    frame = q[Rig::Pelvis];
                    target = (at[Rig::ThighL] + at[Rig::ThighR]) * 0.5f + frame * (mirrored(hand->at) * body_);
                    break;
                case Hand::To::Thigh:
                    frame = q[Rig::ThighL + o];
                    target = at[Rig::ThighL + o] + frame * (mirrored(hand->at) * body_);
                    break;
                case Hand::To::World:
                    frame = body;
                    target = toRoot(hand->at);
                    break;
            }

            // --- how far the gesture has come, and the shoulder with it
            const float come = weight.y, handed = weight.z;
            const Vector3 full = unchest * (target - shoulder);
            q[clavicle] = chest * slerp(unchest * q[clavicle], unchest * collar, weight.x);
            if (hung) at[upper] = below(upper, q[clavicle]);

            // --- The wrist goes round the shoulder from where it is to where it is wanted, by the front
            // when that is the other way, and the elbow follows: turning each joint on its own
            // would lift the upper arm first, with the forearm hanging from it.
            const Arm was = Arm::of(unchest * q[upper] * d.bones[upper].aimed, unchest * q[lower] * d.bones[lower].aimed, l1, l2);
            const Arm wanted = Arm::to(full, mirrored(hand->elbow), l1, l2);
            const Vector3 from = normalized(was.wrist), to = normalized(wanted.wrist);
            const float apart = 0.5f * (1.f - from.dot(to));
            const Vector3 by = normalized(from + to + Vector3(0.7f * side, 0.f, 2.f) * apart + Vector3(0.16f * side, 0.f, 0.20f));
            const float u = 1.f - come;
            const Vector3 way = normalized(from * (u * u) + by * (2.f * u * come) + to * (come * come));
            const Vector3 elbow = mix(was.fold * -1.f, wanted.fold * -1.f, come) + Vector3(0.5f * side, -0.5f, -0.2f) * (u * come);
            const Arm now = Arm::to(straight ? mix(was.wrist, wanted.wrist, come) : way * mix(was.wrist.length(), wanted.wrist.length(), come), elbow, l1, l2);

            // --- the hand turns against the forearm, and the forearm half of the way with it
            const Vector3 fingers = normalized(hand->fingers);
            const Vector3 thumb = mirrored(cross(orthogonal(hand->palm, fingers, {1.f, 0.f, 0.f}), fingers));
            const Quat held = was.frame().inverse() * unchest * q[wrist] * d.bones[wrist].aimed;
            const Quat hold = wanted.frame().inverse() * unchest * frame * Quat::aim(mirrored(fingers), thumb);
            const Quat turned = now.frame() * slerp(held, hold, handed);
            const Vector3 flat = orthogonal(turned * Vector3(0.f, 0.f, 1.f), now.fore, now.foreFold);
            const float twist = std::atan2(cross(now.foreFold, flat).dot(now.fore), now.foreFold.dot(flat));
            q[upper] = chest * Quat::aim(now.arm, now.fold) * d.bones[upper].aimed.inverse();
            q[lower] = chest * Quat::aim(now.fore, Quat::about(now.fore, 0.5f * twist) * now.foreFold) * d.bones[lower].aimed.inverse();
            q[wrist] = chest * turned * d.bones[wrist].aimed.inverse();
            for (int f = 0; f < 5; ++f) curl[i][f] = curled[i] > 0.f ? mix(curl[i][f], hand->curl[f], handed) : hand->curl[f];
            curled[i] = curled[i] + (1.f - curled[i]) * handed;
        };
        const auto gestures = [&] {
            for (const auto& g : playing) {
                const Vector3 weight(g.weight(), g.weight(kElbowLag), g.weight(kHandLag));
                if (g.pose.left) put(0, &*g.pose.left, weight);
                if (g.pose.right) put(1, &*g.pose.right, weight);
            }
        };
        if (!seat) gestures();
        for (int i = 0; i < 2; ++i) {
            if (grip[i].come > 0.f) put(i, &grip[i].hand, {grip[i].come, grip[i].come, grip[i].turned}, grip[i].close);
        }
        if (seat) gestures();// it takes a hand off the steering wheel for them
    }

    // ------------------------------------------------------------------ the body around the feet

    void solve(float dt) {

        const auto& d = data();
        auto& root = rig->root();

        const float v = speed.value, r = run.value, mv = moving.value, cr = crouch.value, inAir = air.value;
        const float ground = 1.f - inAir;
        const float amount = std::clamp(v / 1.3f, 0.f, 1.35f) * mv;
        const float along = travel.value.z;// forward 1, backward -1
        const float strength = std::min(1.f, std::abs(along) + 0.45f * std::abs(travel.value.x));
        const float p = fract(phase + phaseOffset);
        const float beta = duty(v, r);
        const float lead = std::cos(math::TWO_PI * p);// 1 when the left foot lands in front
        const float carry = std::cos(math::TWO_PI * (p - 0.5f * beta));// 1 when the left leg carries

        // --- heading frame, metres: x left, y up from the support, z forward
        const float breath = std::sin(1.55f * time);
        const float shift = (0.75f * std::sin(0.47f * time) + 0.25f * std::sin(1.13f * time + 0.7f)) * (1.f - mv) * (1.f - inAir);

        // pelvis
        const float hipLine = d.hipHeight * scale;
        const float walks = walksOn(r) * mv;
        const float far = std::min(kWalkLands * beta * v / std::max(cadence(v, 0.f, quick), 0.1f), 0.41f);
        float vault = walkHips(far, p - 0.5f * beta);
        {// climbing they only sink while both feet are down, as far as the leg reaching ahead asks for
            constexpr float straight = 0.985f * 0.855f;
            const float reach = std::min(0.385f * beta * v / std::max(cadence(v, 0.f, 1.f), 0.1f), 0.36f);
            const float sinks = std::max(0.f, straight - std::sqrt(straight * straight - reach * reach) - 0.027f * amount);
            vault = mix(vault, -0.5f * sinks * (1.f - std::cos(2.f * math::TWO_PI * (p - 0.5f * beta))) - 0.002f * amount, climbs());
        }
        float down = mix(0.003f, 0.024f + 0.0050f * v, r);
        down += 0.315f * cr;
        // weight over bent knees to brake, to start hard and to spin round
        down += sink.value * mv * ground * (1.f - cr);
        const float bobWalk = vault * mv;
        const float bobRun = -(0.046f - 0.0025f * v) * std::cos(2.f * math::TWO_PI * (p - 0.5f * beta));
        float height = -down + mix(bobWalk * (1.f - 0.5f * cr), bobRun, r) * ground + dip * 1.f;
        height += 0.0016f * breath * (1.f - mv);
        // Downhill the hips stay lower, or the next foothold is out of reach.
        height -= (climb.value < 0.f ? -0.12f * climb.value * mix(0.35f, 1.f, r) : 0.05f * climb.value) * ground;
        const float swaying = std::clamp(0.0435f - 0.0135f * v, 0.017f, 0.033f);// the slower, the more
        float sway = mix(mix(0.036f * stepping.value, swaying, mv), 0.009f, r) * carry * ground + 0.024f * shift;
        float surge = 0.006f * amount * std::sin(2.f * math::TWO_PI * p) * (1.f - r);

        const float uphill = std::clamp(climb.value, -0.7f, 0.7f);
        const float e = eager.value;
        const float lean = std::clamp(accel.value.z * mix(1.25f, 1.9f, e), -13.f, mix(13.f, 17.f, e)) * ground;// degrees
        const float steepest = mix(17.f, 21.f, e);
        // A run is a fall kept going: from the hips up the body is ahead of the feet, the more the
        // faster it goes. Downhill it holds back, and backwards it hardly leans at all.
        const float into = std::min(7.f + 2.6f * v, 24.f) * (1.f - 0.3f * inAir) * (1.f + 0.9f * std::min(uphill, 0.f));
        const float ahead = into * (along > 0.f ? along : 0.3f * along);
        // Round a bend he leans into it, or he would fall outwards: the hips come in over the inner foot and the back follows.
        const float leans = mix(9.f * std::tanh(4.f * accel.value.x / 9.f), 2.3f * accel.value.x, e);
        const float over = std::sin(inward.value * kDeg) * 0.85f * mv * ground * (1.f - 0.5f * cr);
        const float bank = std::clamp(-leans, -steepest, steepest) * ground - 0.4f * into * e * travel.value.x;

        // Walking, each part of the body turns, tilts and leans by as much as people's do from 0.9 to 1.45 m/s,
        // and at the time in the stride theirs does. `wave`: once a stride, 1 at `peak` after the left heel lands;
        // `beat`: twice a stride, after either heel.
        const auto wave = [&](float peak) { return std::cos(math::TWO_PI * (p - peak)); };
        const auto beat = [&](float peak) { return std::cos(2.f * math::TWO_PI * (p - peak)); };
        const float pace = std::min(v, 1.9f) * mv;
        const float dropsHip = 0.82f * (std::sin(math::TWO_PI * p) + 0.4f * std::sin(2.f * math::TWO_PI * p));// the free side falls fast and comes up slowly
        const float turnsLate = std::clamp(0.12f - 0.19f * (v - 0.9f), 0.01f, 0.12f);
        const float pelvisYaw = -mix(4.0f * pace * wave(turnsLate), 8.0f * lead, r) * along * ground * kDeg;
        const float pelvisRoll = (mix(3.2f * pace * dropsHip, 4.2f * std::sin(math::TWO_PI * (p + 0.04f)), r) * ground + 2.2f * shift + mix(0.45f, 0.75f, e) * bank - extra.pelvis.z) * kDeg;
        // As the free side drops the hip over the standing leg goes up. The body comes down by as much, so that its knee gives.
        // The knee gives the more the faster he walks.
        const float gives = pace / 1.45f;
        height -= 0.094f * std::sin(3.2f * pace * kDeg) * gives * gives * dropsHip * dropsHip * walks * ground;
        const float pelvisPitch = (mix(1.5f * amount * along + 1.0f * amount * beat(0.99f) * (1.f - r) * ground, 0.62f * ahead, e) + 14.f * cr + 0.45f * lean + 7.f * uphill + 16.f * std::max(tall.value, 0.f) - 18.f * give.value + extra.pelvis.x) * kDeg;

        const float behind = wrapPi(this->hips.value - motion.yaw - hipTurn.value);// the hips, see turnHips
        const float hipYaw = hipTurn.value + behind + pelvisYaw + extra.pelvis.y * kDeg;
        Quat P = Quat::aboutY(hipYaw) * Quat::aboutZ(pelvisRoll) * Quat::aboutX(pelvisPitch);

        // --- chest and head
        const float chestYaw = (mix(4.0f * amount * wave(-0.09f), 12.f * wave(0.03f), r) * along * ground) * kDeg + 0.34f * behind +
                               0.22f * hipTurn.value + 0.25f * lookYaw.value + extra.chest.y * kDeg;
        const float nod = mix(0.8f * amount * beat(0.09f), 1.7f * beat(0.06f), r) * ground;
        const float chestPitch = (mix(2.8f * amount * along, ahead, e) + nod + 31.f * cr + lean + 15.f * std::max(uphill, 0.f) + 4.f * std::min(uphill, 0.f) + 34.f * std::max(tall.value, 0.f) - 14.f * std::min(tall.value, 0.f) -
                                  62.f * give.value - 0.7f * breath * (1.f - mv) + 5.f * inAir + carryPitch + extra.chest.x) * kDeg + 0.15f * lookPitch.value;
        const float chestRoll = (-mix(1.6f * pace * wave(0.14f), 2.0f * std::sin(math::TWO_PI * (p + 0.04f)), r) * ground - 1.2f * shift + bank + carryRoll - extra.chest.z) * kDeg;
        Quat C = Quat::aboutY(chestYaw) * Quat::aboutZ(chestRoll) * Quat::aboutX(chestPitch);

        // the head keeps to one place ahead while the body goes up and down and from side to side
        const float steady = amount * (1.f - r) * ground;
        // nor is it held quite still
        const float idly = (1.f - r) * mv, glance = idly * (1.3f * std::sin(0.43f * time + 0.6f) + 0.9f * std::sin(0.97f * time)), bow = idly * 0.7f * std::sin(0.61f * time + 1.7f);
        const float headPitch = lookPitch.value + 0.12f * chestPitch + (r + 0.9f * steady * beat(0.31f) + extra.head.x + bow) * kDeg;
        const float headYaw = lookYaw.value + 0.06f * chestYaw + (extra.head.y - 1.4f * steady * along * wave(0.33f) + glance) * kDeg;
        Quat H = Quat::aboutY(headYaw) * Quat::aboutZ(0.30f * chestRoll - extra.head.z * kDeg) *
                 Quat::aboutX(headPitch);
        const Quat heading = given ? given->heading : Quat::aboutY(motion.yaw);
        if (given) {
            P = given->pelvis;
            C = given->chest;
            H = given->head;
        }
        if (switched) {
            apart = last;
            settling = 1.f;
        } else {
            settling = std::max(0.f, settling - dt / 0.34f);
        }
        remains = Playing::ease(settling);
        {
            Quat* const trunk[3] = {&P, &C, &H};
            for (int k = 0; k < 3; ++k) *trunk[k] = heading.inverse() * turnOn(apart.trunk[k], last.trunk[k], heading * *trunk[k], dt);
        }

        Pose pose;
        auto& q = pose.joint;
        q[Rig::Pelvis] = P;
        const bool three = d.bones[Rig::Spine3].node != nullptr, two = d.bones[Rig::Spine2].node != nullptr;
        q[Rig::Spine1] = two ? slerp(P, C, 0.30f) : C;
        q[Rig::Spine2] = three ? slerp(P, C, 0.65f) : C;
        q[Rig::Spine3] = C;
        q[Rig::Neck] = slerp(C, H, 0.45f);
        q[Rig::Head] = H;

        // --- where the hips are, in the world
        const float cy = std::cos(motion.yaw), sy = std::sin(motion.yaw);
        const auto toWorld = [&](const Vector3& b) { return Vector3(b.x * cy + b.z * sy, b.y, -b.x * sy + b.z * cy); };
        const float s = size();
        Vector3 hips = motion.position;
        hips.y = support.value;
        Vector3 off(sway * s + (over - std::sin(bank * kDeg) * 0.30f) * hipLine, 0.f, surge * s + std::sin((0.55f * lean + 5.f * uphill) * kDeg) * 0.30f * hipLine);
        off.z -= (0.055f * cr + 0.20f * give.value) * s;                       // the weight stays over the feet
        hipSide = off.x;
        hips = hips + toWorld(off + extra.hips * s);
        hips.y += hipLine + height * s;
        if (given) hips = given->hips;

        const Vector3 hipMid = (d.bones[Rig::ThighL].position + d.bones[Rig::ThighR].position) * 0.5f;

        // --- the feet, as ankle targets
        struct Target {
            Vector3 ankle;
            Quat foot, toe;
            float bend = 0.f;
        } target[2];
        // Walking on, the leg that carries is straight but for a few degrees, and so is the one about to land.
        // Down to a lower foothold it stays bent: `straight` is the share of the first, for each leg.
        float straight[2];
        for (int i = 0; i < 2; ++i) straight[i] = walks * (1.f - smooth(0.03f, 0.10f, (support.value - (feet[i].planted ? feet[i].base.y : feet[i].to.y)) / size()));
        const Quat Pw = heading * P;

        const auto hipAt = [&](int i, const Vector3& mid) {
            const int j = i == 0 ? Rig::ThighL : Rig::ThighR;
            return mid + Pw * ((d.bones[j].position - hipMid) * scale);
        };
        // A distance kept as it is up to `from`, and bent over so that it never passes `most`.
        const auto limited = [](float x, float from, float most) {
            return x <= from ? x : from + (most - from) * (1.f - std::exp(-(x - from) / (most - from)));
        };
        // Walking, a heel that is about 50 degrees up rolls the foot on over the tips of its toes:
        // the pitch of the foot, and how far the toes are off the ground.
        const auto rolled = [&](float pitch) {
            constexpr float from = 50.f * kDeg, soft = 14.f * kDeg;// the toes let go little by little
            const float up = -pitch;
            if (up <= from - soft || walks <= 0.f) return std::pair{pitch, 0.f};
            const float x = up - from + soft, toes = std::min(1.1f * (x < 2.f * soft ? x * x / (4.f * soft) : up - from), 40.f * kDeg) * walks;
            if (up <= from) return std::pair{pitch, toes};
            return std::pair{-mix(up, limited(up, from, 68.f * kDeg), walks), toes};
        };
        const auto ankleAt = [&](const Vector3& base, const Vector3& normal, float yaw, float roll) {
            const auto [pitch, toes] = rolled(roll);
            const Vector3 n = normalized(normal);
            const Vector3 fwd = orthogonal({std::sin(yaw), 0.f, std::cos(yaw)}, n);
            const Vector3 pivot(0.f, 0.f, (pitch > 0.f ? -d.heel : d.ball) * scale);
            const Vector3 peeled = Vector3(0.f, std::sin(toes), 1.f - std::cos(toes)) * (d.toe * scale);
            return base + Quat::fromAxes(cross(n, fwd), n, fwd) * (pivot + peeled + Quat::aboutX(-pitch) * (Vector3(0.f, d.ankleHeight * scale, 0.f) - pivot));
        };
        const auto place = [&](int i, float pitch) {
            const auto& f = feet[i];
            const Vector3 n = normalized(f.normal);
            const Vector3 fwd = orthogonal({std::sin(f.yaw), 0.f, std::cos(f.yaw)}, n);
            const Quat onGround = Quat::fromAxes(cross(n, fwd), n, fwd);
            const auto [heel, toes] = rolled(pitch);
            const Quat tilt = Quat::aboutX(-heel);
            Target t;
            t.ankle = ankleAt(f.base, f.normal, f.yaw, pitch);
            if (!f.planted) {// in the air it goes over from its ball to its heel in one curve
                constexpr float turn = 20.f * kDeg;
                const float b = d.ball * scale, h = d.heel * scale;
                if (std::abs(pitch) < turn) {
                    const float round = (h + b) / (4.f * turn) * pitch * pitch + 0.5f * (h - b) * pitch + 0.25f * (h + b) * turn - (pitch < 0.f ? -b * pitch : h * pitch);
                    t.ankle.y += round * walks * smooth(0.f, 0.15f, f.progress) * (1.f - smooth(0.8f, 1.f, f.progress));
                }
            }
            t.foot = onGround * tilt;
            // On the ground the toes stay flat while the heel rises; in the air they straighten.
            t.bend = std::clamp(-heel - toes, 0.f, 62.f * kDeg) * (f.planted ? 1.f : 1.f - smooth(0.f, 0.32f, f.progress));
            // Walking they are held up a little, clear of the ground.
            if (!f.planted) t.bend = std::max(t.bend, 13.f * kDeg * walks * smooth(0.15f, 0.40f, f.progress) * (1.f - smooth(0.85f, 1.f, f.progress)));
            return t;
        };
        float lower = 0.f;
        for (int i = 0; i < 2 && given; ++i) {
            Target t;
            t.foot = given->foot[i].turn;
            t.ankle = given->foot[i].ankle;
            t.bend = given->foot[i].bend;
            feet[i].toes += (t.bend - feet[i].toes) * approach(40.f, dt);
            t.toe = t.foot * Quat::aboutX(-feet[i].toes);
            target[i] = t;
        }
        for (int i = 0; i < 2 && !given; ++i) {
            auto& f = feet[i];
            Target t = place(i, f.pitch);
            // A trailing leg that is too short lifts its heel ...
            overdue[i] = false;
            if (inAir < 0.5f && f.planted) {
                Vector3 hip = hipAt(i, hips);
                const float behind = smooth(0.04f * s, -0.14f * s, toBodyZ(f.base - hip));
                // It stays until it is quite straight and on the tips of its toes when he walks on, not down a tall step nor into a sharp turn.
                const auto& next = feet[1 - i];
                // Nor where he goes off to the side of it.
                const Vector3 goes_ = normalized(Vector3(motion.velocity.x, 0.f, motion.velocity.z), {std::sin(f.yaw), 0.f, std::cos(f.yaw)});
                const float follows = smooth(0.50f, 0.85f, goes_.x * std::sin(f.yaw) + goes_.z * std::cos(f.yaw));
                const float stays = walks * follows * (1.f - turning) * (1.f - smooth(0.05f, 0.16f, (f.base.y - (next.planted ? next.base.y : next.to.y)) / size()));
                // The hips have sunk for a foot that has just landed far off: its heel takes over from them little by little.
                hip.y -= std::max(drop.value, 0.f) * (1.f - smooth(0.f, 0.25f, f.stands));
                const float wanted = t.ankle.distanceTo(hip);
                float allowed = mix(wanted, limited(wanted, mix(0.968f, 0.9965f, stays) * leg(), mix(0.994f, 0.9994f, stays) * leg()), behind);
                if (!standing && still <= 0.f) {// the back knee gives while the toes still push
                    const float share = clamp01(fract(phase + (i == 0 ? 0.f : 0.5f)) / beta);
                    allowed = mix(allowed, std::min(allowed, kWalkGives(share) * leg()), behind * stays * smooth(0.02f, 0.16f, f.stands));
                }
                if (wanted - allowed > 1e-5f) {
                    // the pitch that brings the ankle closest, no steeper than a foot can stand
                    // or its ankle stretches
                    const float stretch = f.shown - std::max(50.f * kDeg + f.bent, -200.f * kDeg * dt);
                    const float steepest = std::min(std::max(mix(-62.f, -86.f, stays) * kDeg, stretch), f.pitch);
                    float lo = f.pitch, closest = wanted;
                    for (int k = 1; k <= 8; ++k) {
                        const float m = mix(f.pitch, steepest, static_cast<float>(k) / 8.f);
                        const float l = place(i, m).ankle.distanceTo(hip);
                        if (l >= closest) break;
                        closest = l;
                        lo = m;
                    }
                    float hi = f.pitch;
                    for (int k = 0; k < 14; ++k) {
                        const float m = 0.5f * (lo + hi);
                        if (place(i, m).ankle.distanceTo(hip) > allowed) hi = m;
                        else lo = m;
                    }
                    // walking, the heel comes up no faster than this
                    if (walks > 0.5f && dt > 0.f && f.stands > 2.f * dt) lo = std::max(lo, std::min(f.pitch, f.shown - 16.f * dt));
                    t = place(i, lo);
                    raised[i] = lo;
                }
                if (dt > 0.f) {
                    const float shows = raised[i].value_or(f.pitch);
                    f.rolls = std::clamp((shows - f.shown) / dt, -12.f, 0.f) * walks;
                    f.shown = shows;
                    // walking, a foot that is about to stand on the tips of its toes lets go
                    if (walks > 0.5f && shows + 0.025f * f.rolls < -86.f * kDeg) overdue[i] = true;
                }
                // ... and when that is not enough, the next step starts early
                if (t.ankle.distanceTo(hip) > mix(0.985f, 0.9996f, smooth(0.f, 0.4f, stays)) * leg()) overdue[i] = true;
                // ... and so does the one of a leg left folded on a ledge the body has stepped down from
                if (feet[1 - i].planted && f.base.y - feet[1 - i].base.y > 0.16f * s && t.ankle.distanceTo(hip) < 0.70f * leg()) overdue[i] = true;
            }
            for (const auto& g : playing) {// a gesture that moves the feet
                const auto& foot = i == 0 ? g.pose.leftFoot : g.pose.rightFoot;
                if (!foot) continue;
                const float side = i == 0 ? 1.f : -1.f, w = g.weight();
                const Quat turn = heading * Quat::aboutY(side * foot->out * kDeg) * Quat::aboutX(-foot->pitch * kDeg);
                Vector3 sole = motion.position + toWorld(Vector3(side * foot->at.x, 0.f, foot->at.z) * s);
                sole.y = groundAt(sole, motion.position.y).point.y + foot->at.y * s;
                const Vector3 pivot(0.f, 0.f, (foot->pitch > 0.f ? -d.heel : d.ball) * scale);
                const Vector3 ankle = sole + heading * Quat::aboutY(side * foot->out * kDeg) *
                                                     (pivot + Quat::aboutX(-foot->pitch * kDeg) * (Vector3(0.f, d.ankleHeight * scale, 0.f) - pivot));
                t.ankle = mix(t.ankle, ankle, w);
                t.foot = slerp(t.foot, turn, w);
                t.bend = mix(t.bend, std::clamp(-foot->pitch, 0.f, 85.f) * kDeg * (foot->at.y > 0.02f ? 0.3f : 1.f), w);
                raised[i] = std::nullopt;
                overdue[i] = false;
            }
            f.toes += (t.bend - f.toes) * (dt > 0.f ? approach(80.f, dt) : 1.f);
            t.toe = t.foot * Quat::aboutX(-f.toes);
            target[i] = t;
            // What is still missing the pelvis gives. For a foot in the air that is worked out ahead,
            // where it will land, so that the body sinks into a step down instead of falling into it.
            if (inAir < 0.5f) {
                Vector3 hip = hipAt(i, hips);
                Vector3 ankle = t.ankle;
                float weight = 1.f;
                if (!f.planted) {
                    hip = hip + Vector3(motion.velocity.x, std::min(support.velocity, 0.f), motion.velocity.z) * f.remaining;
                    hip.y += (walkHips(far, -0.5f * beta) - vault) * (1.f - r) * mv * s;
                    ankle = ankleAt(f.to, f.toNormal, f.toYaw, f.landPitch);
                    weight = smooth(mix(0.10f, 0.30f, r), mix(0.95f, 1.f, r), f.progress);
                }
                const Vector3 e = hip - ankle;
                const float reach = mix(0.996f, 0.9990f, straight[i]) * leg();
                const float most = std::sqrt(std::max(reach * reach - e.x * e.x - e.z * e.z, 0.04f * reach * reach));
                // The hips sink for a lower foothold, but hardly for a distant one: that foot lets go.
                const float below = std::max(0.f, support.value - (f.planted ? f.base.y : f.to.y));
                lower = std::max(lower, std::min(e.y - most, 0.085f * leg() + 1.1f * below) * weight);
            }
        }
        if (dt > 0.f && !given) drop.step(std::clamp(lower, 0.f, 0.45f * leg()), lower > drop.value ? 30.f : 12.f, dt);
        if (!given) hips.y -= std::max(drop.value, 0.f);
        for (int i = 0; i < 2 && !way; ++i) {// what is out of reach after all is drawn in rather than snapping the knee straight
            const Vector3 hip = hipAt(i, hips);
            const float l1 = d.thigh * scale, l2 = d.calf * scale;
            const auto bentBy = [&](float knee) { return std::sqrt(l1 * l1 + l2 * l2 + 2.f * l1 * l2 * std::cos(knee)); };
            const auto kneeAt = [&](float l) { return std::acos(std::clamp((l * l - l1 * l1 - l2 * l2) / (2.f * l1 * l2), -1.f, 1.f)); };
            Vector3 e = target[i].ankle - hip;
            if (walks > 0.f && inAir < 0.5f) {// a leg that trails in the air goes on folding its knee
                auto& f = feet[i];
                const float behind = smooth(0.06f * s, -0.24f * s, toBodyZ(e)) * walks * (1.f - smooth(0.35f, 0.75f, f.progress));
                if (f.planted) {
                    f.knee = kneeAt(e.length());
                } else if (behind > 0.f) {
                    f.knee = std::max(std::min(f.knee + 6.5f * dt, 34.f * kDeg), std::min(kneeAt(e.length()), 34.f * kDeg));
                    const float l = e.length(), most = bentBy(f.knee);
                    if (l > most) e = e * mix(1.f, most / l, behind);
                    target[i].ankle = hip + e;
                }
            }
            const float l = e.length();
            const float full = straight[i] * (feet[i].planted ? 1.f : smooth(-0.38f * s, -0.12f * s, toBodyZ(e)));// in the air not one that is far behind
            target[i].ankle = hip + e * (limited(l, mix(feet[i].planted ? 0.988f : 0.980f, 0.9970f, full) * leg(), mix(0.995f, 0.9994f, full) * leg()) / std::max(l, 1e-6f));
            // nor does a knee fold further than its shells allow
            const float least = 0.40f * leg(), folded = target[i].ankle.distanceTo(hip);
            if (folded < least) {
                const Vector3 down = normalized(target[i].ankle - hip + Vector3(0.f, -0.35f * leg(), 0.f), {0.f, -1.f, 0.f});
                target[i].ankle = mix(target[i].ankle, hip + down * least, smooth(0.f, 0.12f * leg(), least - folded));
            }
        }

        // --- off the ground the legs follow the body
        if (inAir > 0.001f && !given) {
            const float up = std::clamp(-fall / 3.2f, -1.f, 1.f);// 1 rising, -1 falling
            const float rise = smooth(-0.2f, 0.9f, up), sink = smooth(0.1f, 0.9f, -up);
            const float go = std::min(v / 3.f, 1.f);
            for (int i = 0; i < 2; ++i) {
                const bool left = i == 0, leads = left == leftLeads;
                const float side = left ? 1.f : -1.f;
                // rest, rising and falling: how far the ankle hangs below the hip, and in front of it
                float hang = mix(0.70f, leads ? 0.50f : 0.78f, rise);
                float front = mix(0.02f, leads ? 0.24f + 0.12f * go : -0.20f - 0.20f * go, rise * (0.35f + 0.65f * go));
                hang = mix(hang, leads ? 0.80f : 0.76f, sink);
                front = mix(front, leads ? 0.12f + 0.10f * go : -0.05f - 0.10f * go, sink);
                const float pitch = mix(mix(-18.f, leads ? -12.f : -48.f, rise), leads ? -4.f : -16.f, sink) * kDeg;
                Target t;
                const Quat frame = heading * Quat::aboutY(0.6f * hipTurn.value);
                t.ankle = hipAt(i, hips) + frame * (Vector3(side * 0.015f, -hang, front) * s);
                t.foot = frame * Quat::aboutX(-pitch);
                t.toe = t.foot * Quat::aboutX(-std::clamp(-0.4f * pitch, 0.f, 0.5f));
                const float under = groundAt(t.ankle, motion.position.y).point.y;
                const float sole = under + (d.ankleHeight + std::max(0.f, std::sin(-pitch)) * d.ball) * scale;
                // what is well above the feet of the body is beside it: a wall, a fence
                const float counts = smooth(0.55f * s, 0.30f * s, under - motion.position.y), lift = std::max(sole - t.ankle.y, 0.f) * counts;
                // and it lets go of the foot, also past its edge, no faster than that
                const float most = (5.f * s + std::abs(motion.velocity.y)) * dt;
                if (inAir < 0.3f || std::abs(clears[i] - lift) <= most) eases[i] = false;
                else if (counts < 1.f || clears[i] - lift > 0.20f * s) eases[i] = true;
                clears[i] = eases[i] ? std::clamp(lift, clears[i] - most, clears[i] + most) : lift;
                t.ankle.y += clears[i];
                target[i].ankle = mix(target[i].ankle, t.ankle, inAir);
                target[i].foot = slerp(target[i].foot, t.foot, inAir);
                target[i].toe = slerp(target[i].toe, t.toe, inAir);
            }
        }

        // --- on from the last pose, where one way of moving takes over from another
        const auto moveOn = [&](Follower<Vector3>& off, Follower<Vector3>& from, Vector3& p, const Vector3& moves, bool foot = false) {
            if (switched) off = {off.value + off.velocity * dt - p, off.velocity - moves};
            else if (off.value.length() > 1e-5f) off.step({}, 13.f, dt);
            else off.reset({});
            if (foot && off.value.y < 0.f) {// a foot on its way down stops at the ground
                const float least = std::min(groundAt(p + off.value, motion.position.y).point.y + d.ankleHeight * scale - p.y, 0.f);
                if (off.value.y < least) {
                    off.value.y = least;
                    off.velocity.y = std::max(off.velocity.y, 0.f);
                }
            }
            p = p + off.value;
            if (dt > 0.f) from.velocity = (p - from.value) * (1.f / dt);
            from.value = p;
        };
        moveOn(apart.hips, last.hips, hips, motion.velocity);
        for (int i = 0; i < 2; ++i) {
            moveOn(apart.ankle[i], last.ankle[i], target[i].ankle, given ? given->foot[i].rate : motion.grounded ? Vector3() : motion.velocity, true);
            target[i].foot = turnOn(apart.foot[i], last.foot[i], target[i].foot, dt);
            target[i].toe = turnOn(apart.toe[i], last.toe[i], target[i].toe, dt);
        }
        kneesTo.step(given ? 1.f : 0.f, 12.f, dt);
        if (way) {
            takeHold(hips);
        } else if (seat) {
            takeWheel();
        } else if (!given) {
            for (auto& g : grip) {// lets go
                g.come = std::max(0.f, g.come - dt / 0.22f);
                g.turned = std::min(g.turned, g.come);
            }
        }

        // --- legs, in the body's frame at rest
        Matrix4 toRootM = data().world();
        toRootM.invert();
        const auto toRoot = [&](Vector3 w) {
            w.applyMatrix4(toRootM);
            return w;
        };
        // The root's own heading, so that a model placed by someone else still fits.
        Vector3 rp, rs;
        Quaternion rq;
        data().world().decompose(rp, rq, rs);
        const Quat rootInv = Quat::from(rq).normalized().inverse();
        const Quat body = rootInv * heading;// heading frame -> root frame
        for (auto& joint : q) joint = body * joint;

        const Vector3 hipsR = toRoot(hips);
        pose.pelvis = hipsR + q[Rig::Pelvis] * (d.bones[Rig::Pelvis].position - hipMid);

        for (int i = 0; i < 2; ++i) {
            const int o = i * kRight;
            const Vector3 hip = hipsR + q[Rig::Pelvis] * (d.bones[Rig::ThighL + o].position - hipMid);
            const Vector3 ankle = toRoot(target[i].ankle);
            const Quat foot = rootInv * target[i].foot;
            // The knee points between the hips and the toes, at most a third of a turn off the hips.
            const Vector3 pelvisFwd = q[Rig::Pelvis] * Vector3(0.f, 0.f, 1.f);
            // Where the toes point, also when the foot hangs past the vertical behind the body.
            const Vector3 toes = cross(foot * Vector3(1.f, 0.f, 0.f), {0.f, 1.f, 0.f}), up = q[Rig::Pelvis] * Vector3(0.f, 1.f, 0.f);
            const Vector3 ahead = orthogonal(pelvisFwd, {0.f, 1.f, 0.f});
            const float twist = std::atan2(cross(ahead, Vector3(toes.x, 0.f, toes.z)).y, ahead.x * toes.x + ahead.z * toes.z);
            Vector3 pole = Quat::about(up, 0.5f * std::clamp(twist, -70.f * kDeg, 70.f * kDeg)) * pelvisFwd;
            pole = pole + (q[Rig::Pelvis] * Vector3(i == 0 ? 1.f : -1.f, 0.f, 0.f)) * (0.05f + 0.16f * cr);
            if (way) {
                splay[i].step(kneeOut(i, hipAt(i, hips), target[i].ankle), 18.f, dt);
                const float w = (i == 0 ? 1.f : -1.f) * splay[i].value;
                knee[i].set(std::sin(w), 0.f, std::cos(w));
            }
            if (given || kneesTo.value > 1e-3f) pole = mix(normalized(pole), body * knee[i], clamp01(kneesTo.value));

            Vector3 a = ankle - hip;
            const float l1 = d.thigh, l2 = d.calf;
            const float dist = std::clamp(a.length(), std::abs(l1 - l2) + 0.02f * (l1 + l2), 0.9995f * (l1 + l2));
            a = normalized(a, {0.f, -1.f, 0.f});
            const Vector3 bendDir = orthogonal(pole, a);
            const float c1 = std::clamp((l1 * l1 + dist * dist - l2 * l2) / (2.f * l1 * dist), -1.f, 1.f);
            const Vector3 thighDir = a * c1 + bendDir * std::sqrt(std::max(0.f, 1.f - c1 * c1));
            const Vector3 calfDir = normalized(a * dist - thighDir * l1, thighDir);
            // the rest frames fold towards +Z: the knee's forward side
            q[Rig::ThighL + o] = Quat::aim(thighDir, bendDir) * d.bones[Rig::ThighL + o].aimed.inverse();
            q[Rig::CalfL + o] = Quat::aim(calfDir, bendDir) * d.bones[Rig::CalfL + o].aimed.inverse();
            q[Rig::FootL + o] = foot;
            q[Rig::ToeL + o] = rootInv * target[i].toe;
            // in the air, also on the way to where it is to stand, it follows its shin, as far up as an ankle bends
            const Quat& shin = q[Rig::CalfL + o];
            const Vector3 points = shin.inverse() * foot * Vector3(0.f, 0.f, 1.f);
            // a foot that is turned far off its shin is not bent up by it
            const float level = std::max(std::hypot(points.x, points.z), 1e-6f), along_ = points.z / level;
            const float lifted = std::atan2(points.y, mix(points.z, level, smooth(-0.7f, 0.f, along_)));
            feet[i].bent = lifted;
            const float free = way || seat ? 0.f
                               : feet[i].planted ? given ? smooth(0.04f, 0.12f, apart.ankle[i].value.length() / scale) : 0.f
                               : given           ? 1.f
                                                 : smooth(0.f, 0.15f, feet[i].progress) * (1.f - smooth(0.85f, 1.f, feet[i].progress));
            if (free > 0.f) {
                if (const float most = limited(lifted, 24.f * kDeg, 31.f * kDeg); lifted > most) {
                    const Quat down = shin * Quat::aboutX(free * (lifted - most) * smooth(0.f, 0.6f, along_)) * shin.inverse();
                    q[Rig::FootL + o] = down * foot;
                    q[Rig::ToeL + o] = down * q[Rig::ToeL + o];
                }
            }
        }

        arms(pose, p, v, r, mv, cr, inAir, along, strength, amount, breath, shift, std::max(ahead - 8.f, 0.f), dt);
        switched = false;
        hands(pose, toRoot, body);
        write(pose, r, mv, inAir);
    }

    [[nodiscard]] float toBodyZ(const Vector3& w) const { return w.x * std::sin(motion.yaw) + w.z * std::cos(motion.yaw); }

    // On from the last pose.
    Quat turnOn(Turned& off, Turned& from, const Quat& q, float dt) const {

        if (switched) off.now = (off.step * off.now * q.inverse()).normalized();
        const Quat was = from.now;
        from.now = remains > 0.f ? slerp({}, off.now, remains) * q : q;
        if (dt > 0.f) from.step = (from.now * was.inverse()).normalized();
        return from.now;
    }

    void arms(Pose& pose, float p, float v, float r, float mv, float cr, float inAir, float along, float strength, float amount, float breath, float shift, float lean, float dt) {

        const auto& d = data();
        auto& q = pose.joint;
        const float ground = 1.f - inAir;
        const float up = std::clamp(-fall / 3.2f, -1.f, 1.f);
        for (int i = 0; i < 2; ++i) {
            const bool left = i == 0;
            const float side = left ? 1.f : -1.f;
            const int o = i * kRight;
            // An arm swings with the opposite leg, a little late.
            const float swing = -side * std::cos(math::TWO_PI * (phase + phaseOffset - 0.035f)) * along;
            const float late = -side * std::cos(math::TWO_PI * (phase + phaseOffset - 0.085f)) * along;

            ArmPose a;
            // Walking, shoulder, elbow, forearm and wrist each have their own time, as measured on people: the arm is
            // furthest back just after the heel on its side lands, the elbow folds after the shoulder, and
            // the hand trails. One arm swings a little more than the other, and no two swings are quite alike.
            const float own = p + (left ? 0.f : 0.5f);
            const auto waves = [&](float one, float at, float two, float then) {
                return (one * std::cos(math::TWO_PI * (own - at)) + two * std::cos(2.f * math::TWO_PI * (own - then))) * along;
            };
            const float drift = std::sin(0.83f * time + (left ? 0.f : 2.1f)) + 0.6f * std::sin(1.37f * time + (left ? 1.3f : 0.4f));
            const float more = (left ? 1.06f : 0.90f) * (1.f + 0.045f * drift);
            const float shoulder = std::min(19.5f * v, 34.f) * mv * more, elbow = std::min(12.8f * v * v, 34.f) * mv * more;
            const float walkSwing = 1.f - 0.6f * amount + shoulder * waves(0.474f, 0.491f, 0.056f, 0.387f);
            const float walkElbow = 13.f - 4.f * amount + 0.5f * elbow + elbow * waves(0.493f, 0.510f, 0.075f, 0.482f);
            // The shoulders lean with the chest; the elbows go no higher behind it for that.
            const float runSwing = -13.f + 0.8f * lean + (22.f + 2.6f * v) * swing * strength;
            a.swing = mix(walkSwing, runSwing, r);
            a.elbow = mix(walkElbow, 86.f + 13.f * late, r);
            a.spread = mix(8.5f - 2.8f * amount + amount * waves(1.2f, 0.362f, 0.6f, 0.466f), 13.f, r);
            a.twist = mix(12.f + amount * waves(3.6f, 0.527f, 1.6f, 0.258f), 20.f + 12.f * late, r);
            a.wrist = mix(5.f - 6.f * amount + 3.4f * amount * waves(1.f, 0.002f, 0.15f, 0.178f), 2.f, r);
            a.turn = mix(18.f + amount * waves(2.7f, 0.943f, 0.5f, 0.460f), 12.f, r);
            a.reach = mix(2.4f * amount * waves(1.f, 0.42f, 0.f, 0.f), 4.f * swing, r);
            a.shrug = mix(0.5f * breath * (1.f - mv), 1.5f, r);
            a.spread += 0.4f * breath * (1.f - mv) - side * 1.2f * shift;
            // the arms swing on with the body, and open a little when it brakes
            a.swing += 1.3f * carryPitch * (1.f - 0.5f * r);
            a.spread += 0.5f * std::abs(carryPitch) + side * 0.8f * carryRoll;
            a.elbow += 0.6f * std::max(carryPitch, 0.f);
            // crouched: hands up in front
            a.swing = mix(a.swing, 24.f + 0.4f * a.swing, cr);
            a.elbow = mix(a.elbow, 72.f + 0.2f * a.elbow, cr);
            a.spread += 7.f * cr;
            // in the air: up and out for balance
            const bool leads = left == leftLeads;
            const float airSwing = mix(leads ? -18.f : 34.f, 12.f, smooth(0.3f, -0.8f, up));
            a.swing = mix(a.swing, airSwing, inAir);
            a.elbow = mix(a.elbow, mix(62.f, 44.f, smooth(0.3f, -0.8f, up)), inAir);
            a.spread = mix(a.spread, mix(22.f, 46.f, smooth(0.5f, -0.9f, up)), inAir);
            a.spread += -110.f * give.value * ground;
            a.elbow += -120.f * give.value * ground;

            // The fingers close a little as the hand goes back, and open as it comes forward.
            loose[i] = 0.16f * waves(1.f, 0.05f, 0.f, 0.f) * std::min(amount, 1.f) * (1.f - r) * (1.f - cr) * ground;

            const Quat& chest = q[d.bones[Rig::Spine3].node ? Rig::Spine3 : (d.bones[Rig::Spine2].node ? Rig::Spine2 : Rig::Spine1)];
            const Quat collar = chest * Quat::aboutY(-side * a.reach * kDeg) * Quat::aboutZ(side * a.shrug * kDeg);
            q[Rig::ClavicleL + o] = collar;

            // hanging, spread outwards, swung forward
            const Quat swung = Quat::aboutX(-a.swing * kDeg) * Quat::aboutZ(side * a.spread * kDeg);
            const Vector3 dir = swung * Vector3(0.f, -1.f, 0.f);
            Vector3 fold = swung * Vector3(0.f, 0.f, 1.f);
            fold = Quat::about(dir, side * a.twist * kDeg) * fold;// the forearm folds forward and inwards
            const float e = std::max(a.elbow, 2.f) * kDeg;
            const Vector3 fore = dir * std::cos(e) + fold * std::sin(e);
            const Vector3 foreFold = fold * std::cos(e) - dir * std::sin(e);
            q[Rig::UpperArmL + o] = collar * Quat::aim(dir, fold) * d.bones[Rig::UpperArmL + o].aimed.inverse();
            const Vector3 half = Quat::about(fore, side * 0.5f * a.turn * kDeg) * foreFold;
            q[Rig::LowerArmL + o] = collar * Quat::aim(fore, half) * d.bones[Rig::LowerArmL + o].aimed.inverse();
            const Vector3 grip = Quat::about(fore, side * a.turn * kDeg) * foreFold;
            const Vector3 inwards = cross(fore, grip) * side;
            const Vector3 hand = normalized(fore * std::cos(a.wrist * kDeg) + inwards * std::sin(a.wrist * kDeg));
            q[Rig::HandL + o] = collar * Quat::aim(hand, grip) * d.bones[Rig::HandL + o].aimed.inverse();

            // each from the one above it, on from the last pose where one way of moving takes over from another
            Quat above = chest, now = chest;
            for (int k = 0; k < 4; ++k) {
                auto& bone = q[(k == 0 ? Rig::ClavicleL : k == 1 ? Rig::UpperArmL : k == 2 ? Rig::LowerArmL : Rig::HandL) + o];
                const Quat own = above.inverse() * bone;
                above = bone;
                now = now * turnOn(apart.arm[i][k], last.arm[i][k], own, dt);
                bone = now;
            }
        }
    }

    // ------------------------------------------------------------------ onto the bones

    void write(const Pose& pose, float r, float mv, float inAir) {

        auto& d = rig->data();
        std::array<Quat, Rig::JointCount> world;
        for (int j = 0; j < Rig::JointCount; ++j) world[j] = (pose.joint[j] * d.bones[j].rotation).normalized();
        for (int j = 0; j < Rig::JointCount; ++j) {
            const auto& b = d.bones[j];
            if (!b.node) continue;
            const Quat parent = b.parent < 0 ? b.fromParent : world[b.parent] * b.fromParent;
            const Quat l = (parent.inverse() * world[j]).normalized();
            b.node->quaternion.set(l.x, l.y, l.z, l.w);
        }
        Vector3 p = pose.pelvis;
        p.applyMatrix4(d.pelvisParentInverse);
        d.bones[Rig::Pelvis].node->position.copy(p);

        // relaxed hands that close a little when running
        static constexpr float kCurl[3] = {16.f, 24.f, 17.f}, kFist[3] = {82.f, 98.f, 66.f}, kThumb[3] = {32.f, 46.f, 58.f};
        for (auto& f : d.fingers) {
            if (!f.node) continue;
            float c = kCurl[f.segment] * (f.thumb ? 0.45f : 0.80f + 0.13f * static_cast<float>(f.digit));
            c *= 1.f + mix(0.55f, 1.35f, r) * mv - 0.35f * inAir;// a hand that swings is not held flat
            const int hand = &f - d.fingers.data() < 15 ? 0 : 1;
            c *= 1.f + loose[hand] * (0.7f + 0.15f * static_cast<float>(f.digit));
            c = mix(c, curl[hand][f.digit] * (f.thumb ? kThumb : kFist)[f.segment], curled[hand]);
            const Quat l = (f.local * Quat::about(f.axis, c * kDeg)).normalized();
            f.node->quaternion.set(l.x, l.y, l.z, l.w);
        }
    }
};

HumanoidAnimator::HumanoidAnimator(): pimpl_(std::make_unique<Impl>()) {}

HumanoidAnimator::~HumanoidAnimator() = default;

std::unique_ptr<HumanoidAnimator> HumanoidAnimator::create(Object3D& model, std::string* problem) {

    auto rig = HumanoidRig::find(model, problem);
    if (!rig) return nullptr;
    std::unique_ptr<HumanoidAnimator> out(new HumanoidAnimator());
    out->pimpl_->rig = std::move(rig);
    // A moving skeleton leaves the bounds its meshes were loaded with.
    model.traverse([](Object3D& o) { o.frustumCulled = false; });
    return out;
}

void HumanoidAnimator::setGround(GroundProbe probe) { pimpl_->probe = std::move(probe); }

std::optional<HumanoidAnimator::Ground> HumanoidAnimator::ground(const Vector3& from, float distance) const {
    return pimpl_->probe ? pimpl_->probe(from, distance) : std::nullopt;
}

void HumanoidAnimator::lookAt(const std::optional<Vector3>& target) { pimpl_->look = target; }

void HumanoidAnimator::play(HumanoidGesture gesture) {

    for (auto& g : pimpl_->playing) g.release(std::min(g.gesture.out, std::max(gesture.in, 0.2f)));
    Playing next;
    next.gesture = std::move(gesture);
    pimpl_->playing.push_back(std::move(next));
}

void HumanoidAnimator::stop() {
    for (auto& g : pimpl_->playing) g.release(g.gesture.out);
}

const std::string& HumanoidAnimator::playing() const {

    static const std::string none;
    const auto& all = pimpl_->playing;
    return all.empty() || all.back().over ? none : all.back().gesture.name;
}

void HumanoidAnimator::onFootstep(std::function<void(bool, const Vector3&, float)> callback) {
    pimpl_->footstep = std::move(callback);
}

void HumanoidAnimator::update(float dt, const Motion& motion) { pimpl_->update(dt, motion); }

void HumanoidAnimator::reset(const Motion& motion) {
    pimpl_->begin(motion);
    pimpl_->playing.clear();
    pimpl_->extra = {};
    pimpl_->letGo();
    pimpl_->update(0.f, motion);
}

const HumanoidRig& HumanoidAnimator::rig() const { return *pimpl_->rig; }

HumanoidAnimator::Foot HumanoidAnimator::foot(bool left) const {
    const auto& f = pimpl_->feet[left ? 0 : 1];
    return {f.base, f.planted, f.pitch};
}

float HumanoidAnimator::phase() const { return pimpl_->phase; }
