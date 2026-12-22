#include "LadderRoute.hpp"

using namespace threepp;
using namespace threepp::character;

namespace {

    constexpr float kBefore = 0.34f; // from the rungs to the middle of a body that stands in front of them
    constexpr float kHang = 0.42f;   // ... and to the hips of one that climbs
    constexpr float kBeyond = 0.15f; // from the landing's edge to the middle of a body that has got there
    constexpr float kLegs = 0.865f;   // share of the lower leg's length the hips are over its ankle, on the ladder
    constexpr float kRailHold = 0.90f;// highest hold on a handrail's post

    // 0, 1 in the middle, 0
    float swell(float t) {
        const float s = std::sin(math::PI * clamp01(t));
        return s * s;
    }

    float ease(float t) {
        t = clamp01(t);
        return t * t * t * (t * (6.f * t - 15.f) + 10.f);
    }

}// namespace

LadderRoute::LadderRoute(const Climbable& ladder, float size)
    : ladder_(ladder), turn_(Quat::aboutY(ladder.yaw)), size_(size) {

    const int n = ladder.rungs;
    if (n < 3 || ladder.spacing < 0.1f) return;
    // The lower hand holds a rung this many above the one the lower foot is on: a little below the shoulders.
    const int apart = std::max(3, static_cast<int>(std::lround(1.28f * size / ladder.spacing)));
    const int last = leadsUp() ? n : n - apart;
    if (last < 2) return;

    const float top = level(n);
    const auto holdOf = [&](int k) {// for a hand
        if (k <= n) return Hold{k, 0.f};
        return Hold{landing(), std::min(level(n) + static_cast<float>(k - n) * ladder.spacing, top + kRailHold * ladder.landing->railHeight / 1.1f)};
    };
    const auto across = [&](float y) { return plane(y) - kHang * size; };

    State floor;
    floor.upright = 1.f;
    floor.on = 0.f;
    floor.forward = -kBefore * size;
    // both hands reach for it, then the right foot goes up
    floor.hands = {Window{0.10f, 0.62f}, Window{0.f, 0.52f}};
    floor.feet[1] = {0.42f, 1.f};
    floor.effort = 1.5f;
    states_.push_back(floor);

    for (int j = 1; j <= last; ++j) {
        State s;
        const bool odd = j % 2 == 1;// the left foot is the lower one, and so is the right hand
        const int left = odd ? j - 1 : j, right = odd ? j : j - 1;
        s.foot = {Hold{left, 0.f}, Hold{right, 0.f}};
        s.hand = {holdOf(right + apart), holdOf(left + apart)};
        s.ground = level(j - 1);
        s.forward = across(s.ground + 0.87f * size);
        const int hand = odd ? 1 : 0, foot = odd ? 0 : 1;
        s.hands[hand] = {0.f, 0.56f};
        s.feet[foot] = {0.22f, 0.90f};
        states_.push_back(s);
    }
    if (!leadsUp()) return;

    // Between the handrails: the foot on the last rung but one goes to the landing, then the other.
    auto& end = states_.back();
    const bool leftFirst = end.foot[0].rung < end.foot[1].rung;
    const int first = leftFirst ? 0 : 1;
    end.feet[first] = {0.22f, 0.86f};
    end.effort = 1.5f;
    State over = end;
    over.foot[first] = {landing(), 0.f};
    over.hand[0] = holdOf(n + 2 * apart);
    over.hand[1] = over.hand[0];
    over.ground = top;
    over.upright = 0.45f;
    over.forward = plane(top) + 0.08f * size;
    over.on = 0.45f;
    over.flow = 0.9f;
    over.feet[1 - first] = {0.10f, 0.74f};
    over.hands[first] = {0.30f, 1.f};
    over.hands[1 - first] = {0.12f, 0.86f};
    over.effort = 1.3f;
    State there;
    there.foot = {Hold{landing(), 0.f}, Hold{landing(), 0.f}};
    there.ground = top;
    there.upright = 1.f;
    there.forward = plane(top) + ladder.landing->gap + kBeyond * size;
    there.on = 0.f;
    states_.push_back(over);
    states_.push_back(there);
}

Vector3 LadderRoute::rung(int k) const {

    const float along = ladder_.first + static_cast<float>(k - 1) * ladder_.spacing;
    return {0.f, along * std::cos(ladder_.lean), along * std::sin(ladder_.lean)};
}

float LadderRoute::level(int k) const {

    if (k <= 0) return 0.f;
    return rung(std::min(k, ladder_.rungs)).y + ladder_.radius;
}

void LadderRoute::split(float along, int& state, float& t) const {

    along = std::clamp(along, 0.f, length());
    state = std::min(static_cast<int>(along), static_cast<int>(states_.size()) - 2);
    t = along - static_cast<float>(state);
}

float LadderRoute::effort(float along) const {

    int j;
    float t;
    split(along, j, t);
    return states_[j].effort;
}

Vector3 LadderRoute::hips(float along, const Body& body) const {

    int j;
    float t;
    split(along, j, t);
    const auto value = [&](int k) {
        const auto& s = states_[k];
        return Vector3(0.f, s.ground + mix(body.ankle + kLegs * body.leg, body.hips, s.upright), s.forward);
    };
    const int end = static_cast<int>(states_.size()) - 1;
    const auto rate = [&](int k) {
        if (k == 0) return Vector3();
        // on the landing it is already walking on
        if (k == end) return leadsUp() ? Vector3(0.f, 0.f, 0.9f * (states_[k].forward - states_[k - 1].forward)) : Vector3();
        return (value(k + 1) - value(k - 1)) * (0.5f * states_[k].flow);
    };
    const Vector3 a = value(j), b = value(j + 1), u = rate(j), v = rate(j + 1);
    const float t2 = t * t, t3 = t2 * t;
    Vector3 p = a * (2 * t3 - 3 * t2 + 1) + u * (t3 - 2 * t2 + t) + b * (3 * t2 - 2 * t3) + v * (t3 - t2);
    // They swing away from the rungs to make room for the knee that comes up, and back in while the
    // leg that carries gets long.
    const float on = mix(states_[j].on, states_[j + 1].on, smooth(0.f, 1.f, t));
    p.z -= 0.055f * body.size * on * on * (0.5f - 0.5f * std::cos(math::TWO_PI * (t - 0.2f)));
    return p;
}

Vector3 LadderRoute::place(float along) const {

    Body usual;
    usual.size = size_;
    usual.leg *= size_;
    usual.ankle *= size_;
    usual.hips *= size_;
    Vector3 p = hips(along, usual);
    p.y -= usual.hips;
    return toScene(p);
}

Vector3 LadderRoute::clear(const Vector3& place) const {

    Vector3 p = fromScene(place);
    p.z = std::min(p.z, plane(p.y) - kHang * size_);
    return toScene(p);
}

LadderRoute::Stand LadderRoute::stand(bool left, bool high) const {

    const auto& s = high ? states_.back() : states_.front();
    return {{(left ? 0.098f : -0.098f) * size_, s.ground, s.forward + (left ? 0.02f : -0.03f) * size_}, (left ? 11.f : -11.f) * kDeg};
}

LadderRoute::Foot LadderRoute::foot(int i, float along, const Body& body, const Vector3& hips, const std::array<Stand, 2>* low,
                                    const std::array<Stand, 2>* high) const {

    int j;
    float t;
    split(along, j, t);
    const bool left = i == 0;
    const float side = left ? 1.f : -1.f, s = body.size;
    const auto contactOf = [&](const Hold& h) {
        Foot f;
        if (h.rung >= 1 && h.rung <= ladder_.rungs) {
            const Vector3 at = rung(h.rung);
            f.contact.set(side * std::min(0.10f * s, 0.5f * ladder_.width - 0.055f * s), at.y + ladder_.radius, at.z);
            f.yaw = side * 10.f * kDeg;
        } else {
            const bool up = h.rung > 0;
            Stand at = stand(left, up);
            if (const auto* known = up ? high : low) at = {fromScene((*known)[i].base), wrapPi((*known)[i].yaw - ladder_.yaw)};
            f.contact = at.base + Vector3(std::sin(at.yaw), 0.f, std::cos(at.yaw)) * body.contact;
            f.yaw = at.yaw;
            f.flat = true;
        }
        return f;
    };
    // The heel comes up when the leg gets long.
    const auto stretched = [&](const Foot& f) {
        const Vector3 ankle = f.contact + Vector3(0.f, body.ankle, -body.contact);
        const float far = std::hypot(hips.y - ankle.y, hips.z - ankle.z) / body.leg;
        return -24.f * kDeg * smooth(0.84f, 0.99f, far);
    };
    const Hold &from = states_[j].foot[i], &to = states_[j + 1].foot[i];
    const Window& w = states_[j].feet[i];
    const float p = clamp01((t - w.from) / (w.to - w.from));
    Foot a = contactOf(from);
    a.pitch = stretched(a);
    if (from == to || p <= 0.f) return a;
    Foot b = contactOf(to);
    b.pitch = stretched(b);
    if (p >= 1.f) return b;

    // Off the rung backwards, up in front of the next one, and in over the one it goes to.
    Foot f;
    f.holds = false;
    f.flat = b.flat && (a.flat || p > 0.5f);
    const bool over = to.rung == landing();
    const float rise = b.contact.y - a.contact.y;
    const float atA = a.contact.z - plane(a.contact.y), atB = b.contact.z - plane(b.contact.y);
    const float lane = mix(atA, -0.15f * s, smooth(0.f, 0.2f * s, rise));
    const float y = mix(a.contact.y, b.contact.y, over ? smooth(0.f, 0.52f, p) : smooth(0.02f, 0.84f, p)) +
                    (over ? 0.085f * swell(p) : 0.045f * swell(0.15f + 0.85f * p)) * s;
    const float off = lane + (atA - lane) * (1.f - smooth(0.f, 0.32f, p)) + (atB - lane) * smooth(over ? 0.36f : 0.64f, 1.f, p);
    f.contact.set(mix(a.contact.x, b.contact.x, smooth(0.1f, 0.9f, p)) + side * 0.012f * s * swell(p), y, plane(y) + off);
    f.yaw = mix(a.yaw, b.yaw, smooth(0.1f, 0.9f, p));
    f.pitch = mix(a.pitch, b.pitch, smooth(0.05f, 0.6f, p)) + 9.f * kDeg * swell(p);
    return f;
}

LadderRoute::Hand LadderRoute::hand(int i, float along) const {

    int j;
    float t;
    split(along, j, t);
    const float side = i == 0 ? 1.f : -1.f, s = size_;
    const auto of = [&](const Hold& h) {
        Hand out;
        out.come = out.turned = out.close = 1.f;
        out.holds = true;
        out.radius = ladder_.radius;
        if (h.rung <= ladder_.rungs) {
            out.bar = rung(h.rung);
            out.bar.x = side * std::min(0.17f * s, 0.5f * ladder_.width - 0.045f * s);
        } else {
            out.bar.set(side * ladder_.landing->railOffset, h.height, rung(ladder_.rungs).z);
            out.radius = ladder_.landing->railRadius;
            out.upright = 1.f;
        }
        return out;
    };
    const Hold &from = states_[j].hand[i], &to = states_[j + 1].hand[i];
    const Window& w = states_[j].hands[i];
    float p = clamp01((t - w.from) / (w.to - w.from));
    if (from.rung == 0 && to.rung == 0) return {};
    if (from.rung == 0 || to.rung == 0) {// reaching for it, or letting go
        const bool lets = to.rung == 0;
        if (lets) p = 1.f - p;
        Hand out = of(lets ? from : to);
        out.come = ease(p / 0.92f);
        out.turned = ease((p - 0.08f) / 0.84f);
        out.close = smooth(0.80f, 1.f, p);
        out.holds = p >= 1.f;
        out.bar.z -= 0.07f * s * (1.f - smooth(0.70f, 0.96f, p));
        if (out.upright < 0.5f) out.bar.y += 0.03f * s * (1.f - smooth(0.74f, 1.f, p));
        return out;
    }
    const Hand a = of(from);
    if (from == to || p <= 0.f) return a;
    const Hand b = of(to);
    if (p >= 1.f) return b;
    Hand out = a;
    out.holds = false;
    const float y = mix(a.bar.y, b.bar.y, smooth(0.04f, 0.86f, p)) + 0.05f * s * swell(0.1f + 0.9f * p);
    const float atA = a.bar.z - plane(a.bar.y), atB = b.bar.z - plane(b.bar.y), lane = -0.085f * s;
    const float off = lane + (atA - lane) * (1.f - smooth(0.06f, 0.28f, p)) + (atB - lane) * smooth(0.70f, 0.97f, p);
    out.bar.set(mix(a.bar.x, b.bar.x, smooth(0.1f, 0.8f, p)), y, plane(y) + off);
    out.upright = mix(a.upright, b.upright, smooth(0.15f, 0.85f, p));
    out.radius = mix(a.radius, b.radius, p);
    out.close = 1.f - smooth(0.f, 0.14f, p) * (1.f - smooth(0.84f, 1.f, p));
    return out;
}

LadderRoute::Pose LadderRoute::at(float along, const Body& body, const std::array<Stand, 2>* low, const std::array<Stand, 2>* high) const {

    int j;
    float t;
    split(along, j, t);
    const auto &a = states_[j], &b = states_[j + 1];
    Pose out;

    // --- the trunk leans to the ladder, turns after the hand that reaches and rises with the foot that steps
    const float on = mix(a.on, b.on, smooth(0.f, 1.f, t));
    const auto higher = [&](const std::array<Hold, 2>& h) {// 1: the left one
        const float l = h[0].rung > ladder_.rungs ? 1e3f + h[0].height : static_cast<float>(h[0].rung);
        const float r = h[1].rung > ladder_.rungs ? 1e3f + h[1].height : static_cast<float>(h[1].rung);
        return l > r ? 1.f : (l < r ? -1.f : 0.f);
    };
    const auto moves = [&](const std::array<Hold, 2>& x, const std::array<Hold, 2>& y, const std::array<Window, 2>& w) {
        float sum = 0.f;
        for (int i = 0; i < 2; ++i) {
            if (!(x[i] == y[i])) sum += (i == 0 ? 1.f : -1.f) * swell((t - w[i].from) / (w[i].to - w[i].from));
        }
        return sum;
    };
    const float hands = mix(higher(a.hand), higher(b.hand), smooth(0.f, 0.62f, t)) * on;
    const float feet = mix(higher(a.foot), higher(b.foot), smooth(0.30f, 1.f, t)) * on;
    const float reaching = moves(a.hand, b.hand, a.hands) * on, stepping = moves(a.foot, b.foot, a.feet);
    out.pelvis.set(on * (0.75f * ladder_.lean + 5.f * kDeg), (-3.5f * feet - 5.f * stepping) * kDeg, (2.5f * feet + 4.5f * stepping) * kDeg);
    out.chest.set(on * (ladder_.lean + 10.f * kDeg), (-4.f * hands - 6.f * reaching) * kDeg, (2.5f * hands + 4.f * reaching) * kDeg);

    Vector3 p = hips(along, body);
    p.x -= 0.022f * body.size * stepping;// over the foot that carries
    out.hips = toScene(p);
    for (int i = 0; i < 2; ++i) {
        out.foot[i] = foot(i, along, body, p, low, high);
        out.foot[i].contact = toScene(out.foot[i].contact);
        out.foot[i].yaw = wrapPi(out.foot[i].yaw + ladder_.yaw);
        out.hand[i] = hand(i, along);
        out.hand[i].bar = toScene(out.hand[i].bar);
    }
    return out;
}
