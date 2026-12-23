// How the buggy's suspension moves.

#include "BuggyLayout.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::vehicle;
using namespace threepp::vehicle::layout;

namespace {

    // About an axis along z through `hinge`.
    Vector3 swung(const Vector3& p, const Vector3& hinge, float angle) {
        const float c = std::cos(angle), s = std::sin(angle), x = p.x - hinge.x, y = p.y - hinge.y;
        return {hinge.x + c * x - s * y, hinge.y + s * x + c * y, p.z};
    }

    Vector3 turnedBy(Vector3 v, const Quaternion& q) { return v.applyQuaternion(q); }

    // The front with its lower arm at an angle, the wheel straight ahead.
    FrontAt frontSwung(float angle) {

        FrontAt out;
        out.lower = angle;
        out.lowerJoint = swung(front.lowerJoint, front.lowerHinge[0], angle);
        out.shockFoot = swung(front.shockFoot, front.lowerHinge[0], angle);

        // the upper joint: as far from its hinge and from the lower joint as ever, both in the plane across
        const Vector3& h = front.upperHinge[0];
        const auto flat = [](const Vector3& a, const Vector3& b) { return std::hypot(a.x - b.x, a.y - b.y); };
        const float r0 = flat(front.upperJoint, h), r1 = flat(front.upperJoint, front.lowerJoint);
        const float dx = out.lowerJoint.x - h.x, dy = out.lowerJoint.y - h.y, d = std::hypot(dx, dy);
        const float a = (r0 * r0 - r1 * r1 + d * d) / (2.f * d), b = std::sqrt(std::max(r0 * r0 - a * a, 0.f));
        out.upperJoint = {h.x + (a * dx - b * dy) / d, h.y + (a * dy + b * dx) / d, front.upperJoint.z};
        out.upper = std::atan2(out.upperJoint.y - h.y, out.upperJoint.x - h.x) - std::atan2(front.upperJoint.y - h.y, front.upperJoint.x - h.x);

        const float before = std::atan2(front.upperJoint.y - front.lowerJoint.y, front.upperJoint.x - front.lowerJoint.x);
        const float after = std::atan2(out.upperJoint.y - out.lowerJoint.y, out.upperJoint.x - out.lowerJoint.x);
        out.upright.setFromAxisAngle({0.f, 0.f, 1.f}, after - before);
        out.hub = out.lowerJoint + turnedBy(front.hub - front.lowerJoint, out.upright);
        return out;
    }

}// namespace

FrontAt layout::frontAt(float lift, float steer) {

    const float reach = front.lowerJoint.x - front.lowerHinge[0].x, aim = Buggy::hubHeight + lift;
    float angle = (aim - front.hub.y) / reach;
    FrontAt out;
    for (int i = 0; i < 6; ++i) {
        out = frontSwung(angle);
        const float off = aim - out.hub.y;
        if (std::abs(off) < 1e-6f) break;
        angle += off / (reach * std::max(std::cos(angle), 0.3f));
    }

    // about the line through both joints
    const Vector3 pin = build::unit(out.upperJoint - out.lowerJoint);
    Quaternion turn;
    turn.setFromAxisAngle(pin, steer);
    out.upright.premultiply(turn);
    out.hub = out.lowerJoint + turnedBy(front.hub - front.lowerJoint, out.upright);

    // the rod's inner end slides along the rack
    const Vector3 outer = out.lowerJoint + turnedBy(front.tieRod[1] - front.lowerJoint, out.upright);
    const Vector3& rest = front.tieRod[0];
    const float length = (front.tieRod[1] - rest).length(), dy = outer.y - rest.y, dz = outer.z - rest.z;
    out.tieRod = {Vector3(outer.x - std::sqrt(std::max(length * length - dy * dy - dz * dz, 0.f)), rest.y, rest.z), outer};
    return out;
}

RearAt layout::rearAt(float lift) {

    lift += Buggy::hubHeight - rear.hub.y;// from where it is drawn
    // three small turns of the arm about its pivot, so that both rods keep their lengths and the hub is
    // where it is to be
    const Vector3 hub = rear.hub - rear.pivot, up = rear.upperRod[1] - rear.pivot, low = rear.lowerRod[1] - rear.pivot;
    const float upLength = (rear.upperRod[1] - rear.upperRod[0]).length(), lowLength = (rear.lowerRod[1] - rear.lowerRod[0]).length();

    std::array<float, 3> turn{std::asin(std::clamp((lift + hub.y) / hub.length(), -1.f, 1.f)) - std::asin(hub.y / hub.length()), 0.f, 0.f};
    const auto pose = [](const std::array<float, 3>& t) {
        Quaternion x, y, z;
        x.setFromAxisAngle({1.f, 0.f, 0.f}, t[0]);
        y.setFromAxisAngle({0.f, 1.f, 0.f}, t[1]);
        z.setFromAxisAngle({0.f, 0.f, 1.f}, t[2]);
        return z.multiply(y).multiply(x);
    };
    const auto off = [&](const std::array<float, 3>& t) {
        const Quaternion q = pose(t);
        return std::array<float, 3>{turnedBy(hub, q).y - hub.y - lift, (rear.pivot + turnedBy(up, q) - rear.upperRod[0]).length() - upLength,
                                    (rear.pivot + turnedBy(low, q) - rear.lowerRod[0]).length() - lowLength};
    };
    for (int step = 0; step < 6; ++step) {
        const auto f = off(turn);
        if (std::abs(f[0]) + std::abs(f[1]) + std::abs(f[2]) < 2e-6f) break;
        std::array<Vector3, 3> j;// a column for each turn
        for (int k = 0; k < 3; ++k) {
            auto t = turn;
            t[k] += 2e-3f;
            const auto g = off(t);
            j[k] = Vector3(g[0] - f[0], g[1] - f[1], g[2] - f[2]) * (1.f / 2e-3f);
        }
        const Vector3 b(-f[0], -f[1], -f[2]);
        const float d = j[0].dot(build::crossed(j[1], j[2]));
        if (std::abs(d) < 1e-9f) break;
        turn[0] += b.dot(build::crossed(j[1], j[2])) / d;
        turn[1] += j[0].dot(build::crossed(b, j[2])) / d;
        turn[2] += j[0].dot(build::crossed(j[1], b)) / d;
    }

    RearAt out;
    out.arm = pose(turn);
    const auto moved = [&](const Vector3& p) { return rear.pivot + turnedBy(p - rear.pivot, out.arm); };
    out.hub = moved(rear.hub);
    out.shockFoot = moved(rear.shockFoot);
    out.upperRod = {rear.upperRod[0], moved(rear.upperRod[1])};
    out.lowerRod = {rear.lowerRod[0], moved(rear.lowerRod[1])};
    return out;
}
