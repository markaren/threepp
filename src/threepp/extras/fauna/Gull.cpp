#include "threepp/extras/fauna/Gull.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

namespace threepp::fauna {

    std::shared_ptr<const GullBody> makeGullBody();// GullBody.cpp

}

using namespace threepp;
using namespace threepp::fauna;

// Lengths are in metres of a gull kGullLength long: z toward the bill, y up, x to its left.

namespace {

    using Rig = GullRig;

    constexpr float kRootX = 0.040f, kRootY = 0.040f, kRootZ = 0.050f;// where the wing's line begins
    constexpr float kHalfSpan = 0.68f;                                // and how long it is
    constexpr float kHipX = 0.026f, kHipY = -0.045f, kHipZ = -0.012f;
    constexpr float kStand = 0.105f;    // the hips above the ground
    constexpr float kSole = 0.008f;     // the foot's joint above the ground
    constexpr float kTailRest = 0.14f;  // rad, half the angle of the tail at rest
    constexpr float kTailClosed = 0.05f;// of the closed one
    constexpr float kTailSpread = 0.72f;// and of the spread one
    constexpr float kCoarseFrom = 9.f;  // m, where the coarse level takes over
    constexpr float kHold = 0.10f;      // and how much nearer it stays
    constexpr float kSlim = 0.92f;      // how wide the trunk is under folded wings
    constexpr float kNeckUp = 0.95f;    // rad, how far a standing gull raises its neck
    constexpr Vector3 kTailRoot{0.f, 0.012f, -0.135f};

    float mix(float a, float b, float t) { return a + (b - a) * t; }
    Vector3 mix(const Vector3& a, const Vector3& b, float t) { return a + (b - a) * t; }
    float ramp(float from, float to, float x) { return math::smoothstep(from, to, x); }
    Vector3 cross(const Vector3& a, const Vector3& b) { return Vector3().crossVectors(a, b); }
    Vector3 unit(const Vector3& v, const Vector3& otherwise = {0.f, 1.f, 0.f}) { return fauna::detail::safeNormalized(v, otherwise); }
    Vector3 mirrored(const Vector3& v, float side) { return {side * v.x, v.y, v.z}; }

    // Three directions and a place: where something at rest at the origin is now.
    struct Frame {
        Vector3 x{1.f, 0.f, 0.f}, y{0.f, 1.f, 0.f}, z{0.f, 0.f, 1.f}, at;

        [[nodiscard]] Vector3 turn(const Vector3& v) const { return fauna::detail::mapFrame(x, y, z, v); }
        [[nodiscard]] Vector3 operator()(const Vector3& p) const { return at + turn(p); }
        [[nodiscard]] Frame operator()(const Frame& inner) const { return {turn(inner.x), turn(inner.y), turn(inner.z), (*this)(inner.at)}; }
        void rotate(const Vector3& axis, float angle) { fauna::detail::rotateAboutAxis(x, y, z, axis, angle); }
    };

    // The turn that takes a blade that points along `d` with its upper side toward `up` to one along `e`, toward `over`.
    Quaternion turnOf(const Vector3& d, const Vector3& up, const Vector3& e, const Vector3& over) {
        const auto basis = [](const Vector3& along, const Vector3& above) {
            const Vector3 x = unit(cross(above, along), {1.f, 0.f, 0.f});
            return Matrix4().makeBasis(x, cross(along, x), along);
        };
        Matrix4 from = basis(d, up), turn = basis(e, over);
        turn.multiply(from.transpose());
        return Quaternion().setFromRotationMatrix(turn);
    }

    // A posed wing's line as a smooth curve, and what hangs on it.
    struct Line {
        const WingLine& stations;

        struct Place {
            size_t i;
            float t;
        };
        [[nodiscard]] static Place place(float s) {
            const auto& at = fauna::detail::kStationS;
            size_t i = 0;
            while (i + 2 < at.size() && s > at[i + 1]) ++i;
            return {i, (s - at[i]) / (at[i + 1] - at[i])};
        }
        [[nodiscard]] Vector3 at(const Place& p) const {
            const auto& s = fauna::detail::kStationS;
            const auto& q = stations.at;
            const float span = s[p.i + 1] - s[p.i];
            const auto slope = [&](size_t i) {
                const size_t a = i == 0 ? 0 : i - 1, b = std::min(i + 1, q.size() - 1);
                return (q[b] - q[a]) * (span / (s[b] - s[a]));
            };
            const float t = p.t, u = 1.f - t;
            return q[p.i] * (u * u * (1.f + 2.f * t)) + slope(p.i) * (u * u * t) + q[p.i + 1] * (t * t * (3.f - 2.f * t)) - slope(p.i + 1) * (t * t * u);
        }
        // Where a point of the spread wing is, and its upper side.
        [[nodiscard]] Vector3 operator()(const Vector3& rest) const {
            const auto p = place((std::abs(rest.x) - kRootX) / kHalfSpan);
            const Vector3 y = unit(mix(stations.y[p.i], stations.y[p.i + 1], p.t)), z = unit(mix(stations.z[p.i], stations.z[p.i + 1], p.t), {0.f, 0.f, 1.f});
            return at(p) + y * (rest.y - kRootY) + z * (rest.z - kRootZ);
        }
        [[nodiscard]] Vector3 above(const Vector3& rest) const {
            const auto p = place((std::abs(rest.x) - kRootX) / kHalfSpan);
            return unit(mix(stations.y[p.i], stations.y[p.i + 1], p.t));
        }
    };

    // body, neck, head, tail_0 .. 11, and with l_ or r_ before them tibia, tarsus, foot, wing_0 .. 23 and arm_0 .. 7.
    std::string nameOf(int bone) {
        constexpr std::array<const char*, 3> middle{"body", "neck", "head"}, leg{"tibia", "tarsus", "foot"};
        if (bone < Rig::Tail) return middle[static_cast<size_t>(bone)];
        if (bone < Rig::TibiaLeft) return "tail_" + std::to_string(bone - Rig::Tail);
        if (bone < Rig::WingLeft) return (bone < Rig::TibiaRight ? "l_" : "r_") + std::string(leg[static_cast<size_t>((bone - Rig::TibiaLeft) % 3)]);
        if (bone < Rig::WingRight) return "l_wing_" + std::to_string(bone - Rig::WingLeft);
        if (bone < Rig::ArmLeft) return "r_wing_" + std::to_string(bone - Rig::WingRight);
        return bone < Rig::ArmRight ? "l_arm_" + std::to_string(bone - Rig::ArmLeft) : "r_arm_" + std::to_string(bone - Rig::ArmRight);
    }

}// namespace

GullRig fauna::makeGullRig() {

    Rig rig;
    rig.rest[Rig::Body].set(0.f, 0.f, 0.f);
    rig.rest[Rig::Neck].set(0.f, 0.008f, 0.122f);
    rig.rest[Rig::Head].set(0.f, 0.026f, 0.190f);
    for (int k = 0; k < Rig::fan; ++k) {
        const float s = -1.f + 2.f * static_cast<float>(k) / (Rig::fan - 1);
        rig.rest[static_cast<size_t>(Rig::Tail + k)].copy(kTailRoot + Vector3(0.009f * s, 0.f, 0.f));
    }
    for (const int side : {0, 1}) {
        const auto first = static_cast<size_t>(side == 0 ? Rig::TibiaLeft : Rig::TibiaRight);
        const float x = side == 0 ? kHipX : -kHipX;
        rig.rest[first].set(x, -0.034f, kHipZ);
        rig.rest[first + 1].set(x, -0.104f, kHipZ);
        rig.rest[first + 2].set(x, -0.166f, kHipZ);
    }

    const auto degrees = [](float a) { return math::degToRad(a); };
    const auto flank = [](float z, float angle, float out) {
        Vector3 p = gullTrunk(z, angle);
        p.x *= kSlim;
        return p + gullTrunkNormal(z, angle) * out;
    };
    for (int i = 0; i < Rig::feathers; ++i) {

        auto& q = rig.quills[static_cast<size_t>(i)];
        if (i < Rig::arm) {
            const float u = static_cast<float>(i) / (Rig::arm - 1);
            q.base.set(0.050f + 0.275f * u, kRootY, 0.036f + 0.049f * std::pow(u, 0.8f));
            q.tip.set(q.base.x - 0.006f + 0.050f * u, kRootY, mix(-0.116f, -0.076f, 1.f - (1.f - u) * (1.f - 0.45f * u)));

            // Folded, the feathers of the arm lie on the flank like tiles, the innermost outside.
            const float length = q.base.distanceTo(q.tip);
            const float z = mix(-0.004f, 0.054f, u), out = mix(0.0040f, 0.0095f, ramp(0.f, 0.9f, u));
            const float angle = degrees(mix(28.f, 86.f, u));
            q.foldedBase = flank(z, angle, out);
            const float to = z - 0.985f * length, toAngle = degrees(mix(4.f, 63.f, u));
            q.foldedDirection = unit(flank(to, toAngle, mix(0.0085f, 0.0110f, ramp(0.f, 0.35f, u))) - q.foldedBase);
            q.foldedNormal = gullTrunkNormal(0.5f * (z + to), 0.5f * (angle + toAngle));
            // At the shoulder the arm is under the feathers of the back.
            q.foldedArmBase = q.foldedBase - gullTrunkNormal(z, angle) * mix(0.016f, 0.f, ramp(0.f, 0.75f, u));
            q.foldedArm = unit(q.foldedArmBase - flank(z + 0.05f, degrees(mix(22.f, 90.f, u)), mix(-0.014f, -0.004f, u)));
            q.foldedArmNormal = gullTrunkNormal(z + 0.025f, angle);
        } else {
            const float v = static_cast<float>(i - Rig::arm) / (Rig::feathers - Rig::arm - 1);
            q.base.set(0.337f + 0.103f * v, kRootY, 0.086f + 0.012f * v);
            const float back = v < 0.45f ? mix(-0.080f, -0.104f, ramp(-0.1f, 0.45f, v)) : mix(-0.104f, -0.040f, std::pow((v - 0.45f) / 0.55f, 1.7f));
            q.tip.set(0.392f + 0.318f * std::pow(v, 0.92f), kRootY, back);

            // Those of the hand lie under them, and reach out over the tail.
            const float z = mix(0.046f, -0.040f, v), out = mix(0.0075f, 0.003f, v);
            const float angle = degrees(mix(88.f, 98.f, v));
            q.foldedBase = flank(z, angle, out);
            const Vector3 first = flank(-0.115f, degrees(66.f), 0.004f), last{0.013f, 0.036f, -0.335f};
            q.foldedDirection = unit(mix(first, last, v) - q.foldedBase);
            q.foldedNormal = unit(mix(gullTrunkNormal(-0.02f, degrees(80.f)), Vector3{0.80f, 0.60f, 0.f}, v));
            const auto& wrist = rig.quills[Rig::arm - 1];
            q.foldedArmBase = q.foldedBase;
            q.foldedArm = unit(mix(wrist.foldedArm, q.foldedDirection, ramp(0.f, 0.6f, v)));
            q.foldedArmNormal = gullTrunkNormal(z, angle);
        }
        // The outer vane, which is the lower one now, lies over the next feather.
        const Vector3 outer = cross(q.foldedDirection, q.foldedNormal);
        q.foldedNormal = unit(q.foldedNormal - outer * 0.05f);

        const Vector3 bone{q.base.x, kRootY, kRootZ};
        rig.rest[static_cast<size_t>(Rig::WingLeft + i)] = bone;
        rig.rest[static_cast<size_t>(Rig::WingRight + i)] = mirrored(bone, -1.f);
    }
    for (int k = 0; k < Rig::sleeve; ++k) {
        for (const auto& [arm, wing] : {std::pair{Rig::ArmLeft, Rig::WingLeft}, std::pair{Rig::ArmRight, Rig::WingRight}}) {
            rig.rest[static_cast<size_t>(arm + k)] = rig.rest[static_cast<size_t>(wing + Rig::sleeves[static_cast<size_t>(k)])];
        }
    }
    return rig;
}

BirdKinematics fauna::gullKinematics(float length) {

    BirdKinematics kin;
    kin.strokeDown = 0.50f;
    kin.strokeUp = 0.62f;
    kin.downstrokeFrac = 0.46f;
    kin.spanLagCycles = 0.10f;
    kin.twistAmp = 0.26f;
    kin.wristFlex = 0.50f;
    kin.glideDihedral = 0.17f;
    kin.tipDroop = 0.24f;
    kin.perchPitch = 0.22f;
    // What raising the neck by kNeckUp comes to at the head.
    kin.perchNeckUp = 0.042f * length / kGullLength;
    kin.perchNeckBack = 0.040f * length / kGullLength;
    return kin;
}

std::array<Matrix4, GullRig::count> fauna::poseGull(const GullRig& rig, const BirdPose& pose, const BirdKinematics& kin) {

    static const BirdTemplate tmpl = gullTemplate();
    const auto rest = [&](int bone) { return rig.rest[static_cast<size_t>(bone)]; };

    const float fold = std::clamp(pose.perchFold, 0.f, 1.f), extend = std::clamp(pose.legExtend, 0.f, 1.f);
    std::array<Frame, Rig::count> bones;
    const auto put = [&](int bone, const Frame& f) { bones[static_cast<size_t>(bone)] = f; };

    // Standing, the trunk is raised about the hips.
    Frame trunk;
    const Vector3 hips{0.f, kHipY, kHipZ};
    trunk.rotate({1.f, 0.f, 0.f}, -fold * kin.perchPitch);
    trunk.at = hips - trunk.turn(hips);
    Frame slim = trunk;
    slim.x *= mix(1.f, kSlim, fold);
    put(Rig::Body, slim);

    Frame neck;
    neck.rotate({1.f, 0.f, 0.f}, -fold * kNeckUp);
    neck.rotate({0.f, 1.f, 0.f}, 0.35f * pose.headYaw);
    neck.at = trunk(rest(Rig::Neck));
    neck.at.z += 0.5f * pose.headLead;
    put(Rig::Neck, neck);

    Frame head;
    head.rotate({0.f, 1.f, 0.f}, pose.headYaw);
    head.rotate(head.x, pose.headPitch);
    head.rotate(head.z, pose.headRoll);
    head.at = neck(rest(Rig::Head) - rest(Rig::Neck));
    head.at.z += 0.5f * pose.headLead;
    put(Rig::Head, head);

    // The tail's feathers turn about their roots, and the whole of it about its own.
    Frame tail;
    tail.rotate({1.f, 0.f, 0.f}, -pose.tailPitch + 0.55f * fold * kin.perchPitch);
    tail.rotate({0.f, 0.f, 1.f}, pose.tailRoll);
    tail.at = kTailRoot;
    tail = trunk(tail);
    const float opened = mix(kTailClosed, kTailSpread, std::clamp(pose.tailSpread, 0.f, 1.f)) - kTailRest;
    for (int k = 0; k < Rig::fan; ++k) {
        Frame f;
        f.rotate({0.f, 1.f, 0.f}, -opened * (-1.f + 2.f * static_cast<float>(k) / (Rig::fan - 1)));
        f.at = rest(Rig::Tail + k) - kTailRoot;
        put(Rig::Tail + k, tail(f));
    }

    for (const int w : {0, 1}) {

        const float side = w == 0 ? 1.f : -1.f;
        BirdPose spread = pose;
        spread.perchFold = 0.f;
        spread.beatAmp *= 1.f - fold;
        const WingLine line = poseWing(tmpl, spread, kin, w);
        const Line on{line};

        for (int i = 0; i < Rig::feathers; ++i) {

            // A quill reaches from where its base is on the wing's line to where its tip is, and does not stretch.
            const auto& q = rig.quills[static_cast<size_t>(i)];
            const Vector3 base = mirrored(q.base, side), tip = mirrored(q.tip, side), up{0.f, 1.f, 0.f};
            const Vector3 along = unit(tip - base, {0.f, 0.f, -1.f});
            const Vector3 spreadAt = on(base);
            const Quaternion open = turnOf(along, up, unit(on(tip) - spreadAt, along), on.above(base) + on.above(tip));
            const auto hang = [&](int bone, const Vector3& foldedAt, const Vector3& direction, const Vector3& normal) {
                Vector3 at = mix(spreadAt, mirrored(foldedAt, side), fold);
                at.x += side * 0.05f * fold * (1.f - fold) * static_cast<float>(i) / (Rig::feathers - 1);// halfway it clears the flank
                Quaternion turn = open;
                if (fold > 0.f) turn.slerp(turnOf(along, up, mirrored(direction, side), mirrored(normal, side)), fold);
                Frame f{Vector3(1.f, 0.f, 0.f).applyQuaternion(turn), Vector3(0.f, 1.f, 0.f).applyQuaternion(turn), Vector3(0.f, 0.f, 1.f).applyQuaternion(turn), {}};
                f.at = at + f.turn(rest(bone) - base);
                put(bone, trunk(f));
            };
            hang((w == 0 ? Rig::WingLeft : Rig::WingRight) + i, q.foldedBase, q.foldedDirection, q.foldedNormal);
            if (const auto k = std::ranges::find(Rig::sleeves, i); k != Rig::sleeves.end()) {
                hang((w == 0 ? Rig::ArmLeft : Rig::ArmRight) + static_cast<int>(k - Rig::sleeves.begin()), q.foldedArmBase, q.foldedArm, q.foldedArmNormal);
            }
        }
    }

    // Each leg reaches for where its foot is: on the ground, hanging, or stowed under the tail.
    for (const int g : {0, 1}) {

        const float side = g == 0 ? 1.f : -1.f;
        const int first = g == 0 ? Rig::TibiaLeft : Rig::TibiaRight;
        const Vector3 hip = trunk(rest(first));
        const auto& foot = pose.footWorld[static_cast<size_t>(g)];
        const bool planted = pose.feetPlanted && fauna::detail::isFinite(foot);

        Vector3 to;
        float down = 1.f;// the toes point ahead at 1, back at 0
        if (planted) {
            const Vector3 d = (foot - pose.pos) * (1.f / std::max(pose.scale, 1e-6f));
            to.set(d.dot(pose.bx), d.dot(pose.by) - pose.bodyLift + kSole, d.dot(pose.bz));
        } else {
            const Vector3 hanging{side * kHipX, kHipY - kStand * mix(0.15f, 1.f, extend) + kSole, kHipZ};
            to = mix(trunk({side * 0.017f, -0.024f, -0.150f}), hanging, ramp(0.f, 1.f, extend));
            down = extend;
        }

        const float thigh = rest(first).distanceTo(rest(first + 1)), shank = rest(first + 1).distanceTo(rest(first + 2));
        const Vector3 way = to - hip;
        const float far = std::max(way.length(), 1e-5f);
        const float stretch = std::max(1.f, far / (0.999f * (thigh + shank)));
        const float a = thigh * stretch, b = shank * stretch, d = std::max(far, 1.02f * std::abs(a - b));
        const Vector3 ahead = unit(mix(Vector3{0.f, -1.f, 0.05f}, Vector3{0.f, 0.f, 1.f}, down));
        const Vector3 dir = way * (1.f / far), back = unit(dir * ahead.dot(dir) - ahead, {0.f, 0.f, -1.f});
        const float reach = (a * a - b * b + d * d) / (2.f * d);
        const Vector3 ankle = hip + dir * reach + back * std::sqrt(std::max(0.f, a * a - reach * reach));

        const auto limb = [&](const Vector3& from, const Vector3& until) {
            Frame f;
            f.y = unit(from - until);
            f.z = unit(ahead - f.y * ahead.dot(f.y), {0.f, 0.f, 1.f});
            f.x = cross(f.y, f.z);
            f.y *= stretch;
            f.at = from;
            return f;
        };
        put(first, limb(hip, ankle));
        put(first + 1, limb(ankle, to));
        Frame sole;
        sole.rotate({1.f, 0.f, 0.f}, planted ? 0.f : mix(2.95f, 0.15f, extend));
        sole.x *= mix(0.35f, 1.f, down);// the web closes
        sole.at = to;
        put(first + 2, sole);
    }

    std::array<Matrix4, Rig::count> out;
    const Frame body{pose.bx * pose.scale, pose.by * pose.scale, pose.bz * pose.scale, pose.by * (pose.bodyLift * pose.scale)};
    for (size_t i = 0; i < out.size(); ++i) {
        const Frame f = body(bones[i]);
        out[i].set(f.x.x, f.y.x, f.z.x, f.at.x,
                   f.x.y, f.y.y, f.z.y, f.at.y,
                   f.x.z, f.y.z, f.z.z, f.at.z,
                   0.f, 0.f, 0.f, 1.f);
    }
    return out;
}

BirdShape fauna::gullShape(float length) {

    const float m = length / kGullLength;
    BirdShape shape;
    shape.bodyLength = length;
    shape.bodyRadius = 0.0625f * m;
    shape.wingSpan = 2.f * (kRootX + kHalfSpan) * m;
    shape.tailFork = 0.15f;
    return shape;
}

BirdTemplate fauna::gullTemplate(float length) {

    BirdTemplate t = makeBirdTemplate(gullShape());

    const auto put = [&](int v, const Vector3& p) { t.pos[static_cast<size_t>(v)] = p; };

    // The trunk: rings of five about it, the first behind.
    constexpr std::array<float, kBodyRings> rings{-0.130f, -0.040f, 0.065f, 0.125f};
    for (int i = 0; i < kBodyRings; ++i) {
        for (int j = 0; j < kBodyRadial; ++j) {
            const float z = rings[static_cast<size_t>(i)], angle = math::TWO_PI * static_cast<float>(j) / kBodyRadial;
            // A ring of five that has about the round one's outline.
            put(5 * i + j, gullTrunk(z, angle, 0.004f));
            t.nrm[static_cast<size_t>(5 * i + j)] = gullTrunkNormal(z, angle);
        }
    }
    put(20, {0.f, 0.008f, -0.205f});
    t.neckPivot.set(0.f, 0.018f, 0.150f);
    put(21, t.neckPivot);

    // The head: a ring at the neck, one round the crown, and the bill.
    put(22, t.neckPivot - Vector3(0.f, 0.f, 0.010f));
    for (int k = 0; k < 4; ++k) {
        const float angle = math::TWO_PI * (static_cast<float>(k) + 0.5f) / 4.f;
        put(23 + k, gullTrunk(0.154f, angle, 0.003f));
        put(27 + k, gullTrunk(0.228f, angle, 0.004f));
    }
    put(31, {0.f, 0.024f, 0.300f});

    // The wings, as the feathers have them.
    constexpr std::array<float, kWingStations> front{0.088f, 0.127f, 0.118f, 0.030f, -0.036f}, behind{-0.112f, -0.092f, -0.092f, -0.104f, -0.052f}, half{0.0090f, 0.0060f, 0.0035f, 0.0015f, 0.0008f};
    for (int w = 0; w < 2; ++w) {
        const float side = w == 0 ? 1.f : -1.f;
        t.wingRoot[static_cast<size_t>(w)].set(side * kRootX, kRootY, kRootZ);
        for (int st = 0; st < kWingStations; ++st) {
            const auto s = static_cast<size_t>(st);
            const float x = side * (kRootX + kHalfSpan * fauna::detail::kStationS[s]);
            const int first = 32 + 20 * w + 4 * st;
            put(first, {x, kRootY + half[s], front[s]});
            put(first + 1, {x, kRootY + half[s], behind[s]});
            put(first + 2, {x, kRootY - half[s], behind[s]});
            put(first + 3, {x, kRootY - half[s], front[s]});
        }
    }
    for (size_t st = 0; st < kWingStations; ++st) t.segSpan[st] = fauna::detail::kSegSpanFrac[st] * kHalfSpan;

    // Folded, each corner goes with the feather that is there: at the front with where it begins, behind with where it ends.
    const auto rig = makeGullRig();
    t.hasFoldedWings = true;
    for (int st = 0; st < kWingStations; ++st) {
        for (int corner = 0; corner < 4; ++corner) {
            const int v = 4 * st + corner;
            const Vector3 p = t.pos[static_cast<size_t>(32 + v)];
            const bool ahead = corner == 0 || corner == 3;
            const auto& q = *std::ranges::min_element(rig.quills, {}, [&](const Rig::Quill& quill) { return std::abs((ahead ? quill.base.x : quill.tip.x) - p.x); });
            const bool arm = ahead && st < 3;
            const auto turn = turnOf(unit(q.tip - q.base), {0.f, 1.f, 0.f}, arm ? q.foldedArm : q.foldedDirection, arm ? q.foldedArmNormal : q.foldedNormal);
            const Vector3 at = (arm ? q.foldedArmBase : q.foldedBase) + (p - q.base).applyQuaternion(turn);
            const Vector3 normal = Vector3(0.f, corner < 2 ? 1.f : -1.f, 0.f).applyQuaternion(turn);
            for (const int w : {0, 1}) {
                t.foldedPos[static_cast<size_t>(20 * w + v)] = mirrored(at, w == 0 ? 1.f : -1.f);
                t.foldedNrm[static_cast<size_t>(20 * w + v)] = mirrored(normal, w == 0 ? 1.f : -1.f);
            }
        }
    }

    // The tail.
    t.tailRoot.copy(kTailRoot);
    t.tailLength = 0.165f;
    for (int sheet = 0; sheet < 2; ++sheet) {
        const float y = kTailRoot.y + (sheet == 0 ? 0.003f : -0.003f), end = kTailRoot.z - 0.160f, half = 0.022f;
        const int first = 72 + 5 * sheet;
        put(first, {half, y, kTailRoot.z});
        put(first + 1, {-half, y, kTailRoot.z});
        put(first + 2, {-half, y, end});
        put(first + 3, {0.f, y, end - 0.006f});
        put(first + 4, {half, y, end});
    }

    // The legs, thin sticks: what is seen of them that far off.
    t.legLength = kStand;
    for (int g = 0; g < 2; ++g) {
        const Vector3 hip{g == 0 ? kHipX : -kHipX, kHipY, kHipZ};
        t.hipAnchor[static_cast<size_t>(g)] = hip;
        for (int m = 0; m < 3; ++m) {
            const float angle = math::TWO_PI * static_cast<float>(m) / 3.f;
            const Vector3 round{std::sin(angle), 0.f, std::cos(angle)};
            put(82 + 6 * g + m, hip + round * 0.0055f);
            put(82 + 6 * g + 3 + m, hip - Vector3(0.f, kStand, 0.f) + round * 0.0050f);
        }
    }

    if (const float m = length / kGullLength; m != 1.f) {
        for (auto& p : t.pos) p *= m;
        for (auto& p : t.foldedPos) p *= m;
        for (auto* p : {&t.neckPivot, &t.tailRoot, &t.wingRoot[0], &t.wingRoot[1], &t.hipAnchor[0], &t.hipAnchor[1]}) *p *= m;
        for (auto& s : t.segSpan) s *= m;
        t.legLength *= m, t.tailLength *= m;
    }
    return t;
}

std::array<Color, kVertsPerBird> fauna::gullColors(const BirdTemplate& tmpl) {

    const Color white(0.86f, 0.865f, 0.87f), grey(0.31f, 0.345f, 0.39f), black(0.02f, 0.02f, 0.022f), bill(0.80f, 0.49f, 0.06f), leg(0.67f, 0.37f, 0.31f);
    std::array<Color, kVertsPerBird> out;
    for (size_t v = 0; v < out.size(); ++v) {
        Color& c = out[v];
        c = white;
        switch (tmpl.part[v]) {
            case BirdPart::Body:
                // Between the wings the back is grey.
                if (v >= 5 && v < 15) c.lerpColors(white, grey, ramp(-0.2f, 0.6f, tmpl.nrm[v].y));
                break;
            case BirdPart::Head:
                if (v == 31) c = bill;
                break;
            case BirdPart::Wing0:
            case BirdPart::Wing1: {
                // The hind edge has some white in it, and the black of the tip some grey.
                const auto corner = (v - 32) % 4;
                const Color hind = Color().lerpColors(grey, white, 0.30f);
                c.lerpColors(corner == 0 ? grey : corner == 1 ? hind : Color(0.72f, 0.73f, 0.745f), black, 0.88f * ramp(0.60f, 1.f, tmpl.span[v]));
                break;
            }
            case BirdPart::Leg0:
            case BirdPart::Leg1: c = leg; break;
            default: break;
        }
    }
    return out;
}

std::shared_ptr<const GullBody> fauna::gullBody() {

    static std::mutex mutex;
    static std::weak_ptr<const GullBody> kept;
    const std::scoped_lock lock(mutex);
    auto body = kept.lock();
    if (!body) kept = body = makeGullBody();
    return body;
}

float fauna::apparentDistance(const Camera& camera, const Vector3& at) {

    const auto& e = camera.projectionMatrix.elements;
    const float wide = std::sqrt(3.f) / std::max(std::abs(e[5]), 1e-6f);// against 60 degrees
    return e[15] == 1.f ? wide : wide * Vector3().setFromMatrixPosition(*camera.matrixWorld).distanceTo(at);
}

struct Gull::Impl {

    // The renderers update every LOD they meet for the camera they draw with. This one has no levels and tells the gull,
    // whose meshes are not under it: they would have no place in the Vulkan renderer until they first show, and making
    // one costs that frame its time.
    struct Eyes: LOD {
        Impl& gull;

        explicit Eyes(Impl& gull): gull(gull) {}
        void update(Camera& camera) override { gull.seenBy(camera, *matrixWorld); }
    };

    struct Level {
        std::shared_ptr<SkinnedMesh> mesh;
        std::vector<std::shared_ptr<Bone>> bones;
        bool fed = true;
    };

    std::shared_ptr<const GullBody> body = gullBody();
    float size = 1.f;
    std::array<Matrix4, GullRig::count> at;// where the bones are
    std::array<Level, 2> levels;
    size_t shown = 0;

    void feed(Level& level) const {
        for (size_t i = 0; i < at.size(); ++i) {
            level.bones[i]->matrix->copy(at[i]);// the same, as it hangs under nothing: for whoever updates it
            level.bones[i]->matrixWorld->copy(at[i]);
        }
    }

    void show(size_t l) {
        shown = l;
        for (size_t k = 0; k < levels.size(); ++k) {
            levels[k].mesh->visible = k == l;
        }
    }

    void seenBy(const Camera& camera, const Matrix4& place) {

        const float from = kCoarseFrom * Vector3().setFromMatrixScale(place).x;
        const float far = apparentDistance(camera, Vector3().setFromMatrixPosition(place));
        show(far >= from * (shown == 1 ? 1.f - kHold : 1.f) ? 1 : 0);

        // Only the level that shows follows the bones, and near the switch the other one too: it then moves as it should
        // from the first picture it is in.
        const bool near = far > from * (1.f - 2.f * kHold) && far < from * (1.f + kHold);
        for (size_t l = 0; l < levels.size(); ++l) {
            const bool feeds = near || l == shown;
            if (feeds && !levels[l].fed) feed(levels[l]);
            levels[l].fed = feeds;
        }
    }
};

Gull::Gull(float length): pimpl_(std::make_unique<Impl>()) {

    auto& d = *pimpl_;
    d.size = length / kGullLength;
    add(std::make_shared<Impl::Eyes>(d));// before the meshes, so that they are met as it has left them

    std::vector<Matrix4> inverses;
    for (const auto& r : d.body->rig.rest) inverses.push_back(Matrix4().makeTranslation(-r.x, -r.y, -r.z));
    for (size_t l = 0; l < d.levels.size(); ++l) {
        auto& level = d.levels[l];
        for (size_t i = 0; i < inverses.size(); ++i) {
            // They are given their places directly and hang under nothing.
            level.bones.push_back(Bone::create());
            level.bones.back()->matrixAutoUpdate = false;
            level.bones.back()->name = nameOf(static_cast<int>(i));
        }
        const auto skeleton = Skeleton::create(level.bones, inverses);
        const auto& shape = d.body->levels[l];
        auto mesh = SkinnedMesh::create(shape.geometry, d.body->material);
        mesh->bindMode = SkinnedMesh::BindMode::Detached;// the bones' places are the gull's own
        mesh->bind(skeleton, Matrix4());
        mesh->castShadow = mesh->receiveShadow = true;
        mesh->resident = true;
        add(mesh);
        level.mesh = mesh;
    }
    d.show(0);
    pose({});
}

Gull::~Gull() = default;

std::shared_ptr<Gull> Gull::create(float length) { return std::make_shared<Gull>(length); }

void Gull::pose(const BirdPose& pose, const BirdKinematics& kinematics) {

    auto& d = *pimpl_;
    if (!fauna::detail::isFinite(pose.pos) || !std::isfinite(pose.scale) || !fauna::detail::isFinite(pose.bx) || !fauna::detail::isFinite(pose.by) || !fauna::detail::isFinite(pose.bz)) return;

    // The size is the node's, and the bones have the modelled one.
    const float size = std::max(pose.scale * d.size, 1e-6f);
    BirdPose p = pose;
    p.scale = 1.f;
    p.bodyLift /= d.size;
    p.headLead /= d.size;
    for (auto& foot : p.footWorld) foot = pose.pos + (foot - pose.pos) * (1.f / size);
    d.at = poseGull(d.body->rig, p, kinematics);
    for (auto& level : d.levels) {
        if (level.fed) d.feed(level);
    }
    position.copy(pose.pos);
    scale.set(size, size, size);
}

int Gull::level() const { return static_cast<int>(pimpl_->shown); }

void Gull::castShadows(bool cast) {

    for (auto& level : pimpl_->levels) level.mesh->castShadow = cast;
}

Vector3 Gull::joint(int bone) const {

    return position + Vector3().setFromMatrixPosition(pimpl_->at.at(static_cast<size_t>(bone))) * scale.x;
}

const GullBody& Gull::body() const { return *pimpl_->body; }
