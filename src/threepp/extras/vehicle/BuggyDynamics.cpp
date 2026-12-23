#include "threepp/extras/vehicle/BuggyDynamics.hpp"

#include "BuggyLayout.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::vehicle;
using build::crossed;
using build::unit;

namespace {

    constexpr float kStep = 1.f / 480.f;
    constexpr float kRadius = BuggyDynamics::rollingRadius;
    constexpr float kHub = 46.f;                    // kg that move with a wheel
    constexpr float kSprung = Buggy::mass - 4.f * kHub;
    constexpr float kSpinning = 2.1f;               // kg m2 of a wheel and what turns with it
    constexpr float kTyre = 215000.f, kTyreDamping = 1100.f;// N/m, N s/m
    constexpr float kRelax = 0.24f;                 // m that a tyre rolls until it leans
    constexpr float kStiff = 10.f;                  // its force to a slip, as a share of the load
    constexpr float kTurnIn = 5.f, kTurnOut = 12.f; // a second, of the way from straight ahead to all the way over
    constexpr float kHands = 30.f;                  // how closely the wheel follows the hands
    // What holds the tail: how firmly it turns the car as the wheel says, how firmly it brings a slide back, and how
    // far out the tail may be, with the handbrake on a good deal further.
    constexpr float kSteady = 8.f, kBack = 40.f;    // 1/s, 1/s2
    constexpr float kFree = 0.10f, kFreer = 0.25f;  // radians
    constexpr float kSwing = 1.2f;                  // radians per second that the handbrake lets it turn faster
    constexpr float kArm = 0.8f;                    // m, half its width
    constexpr float kRaySpacing = 0.125f, kRowAside = 0.085f, kAbove = 0.30f;

    // The car's axes in the world.
    struct Axes {
        Vector3 x, y, z;
        explicit Axes(const Quaternion& q): x(1.f, 0.f, 0.f), y(0.f, 1.f, 0.f), z(0.f, 0.f, 1.f) {
            x.applyQuaternion(q);
            y.applyQuaternion(q);
            z.applyQuaternion(q);
        }
        [[nodiscard]] Vector3 out(const Vector3& v) const { return x * v.x + y * v.y + z * v.z; }
        [[nodiscard]] Vector3 in(const Vector3& v) const { return {v.dot(x), v.dot(y), v.dot(z)}; }
    };

    const Vector3 kMass{0.f, BuggyDynamics::massHeight, BuggyDynamics::massAhead};

    // Where a wheel's centre is for how far it is up, on the way its arms let it go.
    struct Paths {

        static constexpr int n = 48;
        std::array<std::array<Vector3, n + 1>, 2> at;

        Paths() {
            for (int i = 0; i <= n; ++i) {
                const float lift = -Buggy::droop + (Buggy::bump + Buggy::droop) * static_cast<float>(i) / n;
                at[0][i] = layout::frontAt(lift, 0.f).hub;
                at[1][i] = layout::rearAt(lift).hub;
            }
        }
        [[nodiscard]] Vector3 hub(int corner, float lift) const {
            const auto& p = at[corner / 2];
            const float t = std::clamp((lift + Buggy::droop) / (Buggy::bump + Buggy::droop), 0.f, 1.f) * n;
            const int i = std::min(static_cast<int>(t), n - 1);
            Vector3 v = build::between(p[i], p[i + 1], t - static_cast<float>(i));
            if (corner % 2) v.x = -v.x;
            return v;
        }
    };

    const Paths& paths() {
        static const Paths p;
        return p;
    }

    // What a wheel carries when the car stands, without its own weight.
    float share(int corner) {
        const float half = 0.5f * Buggy::wheelbase;
        return 0.5f * (corner < 2 ? half + kMass.z : half - kMass.z) / Buggy::wheelbase;
    }

    float towards(float from, float to, float by) { return from + std::clamp(to - from, -by, by); }

}// namespace

BuggyDynamics::BuggyDynamics(): BuggyDynamics(Settings{}) {}

BuggyDynamics::BuggyDynamics(const Settings& settings): settings(settings) { place({}, 0.f); }

Vector3 BuggyDynamics::inertia() {

    // a heavy car's mass lies far from its middle: it dives, turns and leans slowly
    constexpr float m = Buggy::mass;
    return {m * 1.08f * 1.08f, m * 1.16f * 1.16f, m * 0.60f * 0.60f};
}

void BuggyDynamics::place(const Vector3& position, float heading) {

    body = Body{};
    body.position = position;
    body.rotation.setFromAxisAngle({0.f, 1.f, 0.f}, heading);
    for (auto& w : wheels_) {
        const float turned = w.spin;
        w = Wheel{};
        w.spin = turned;
    }
    corners_ = {};
    carried_.set(0.f, 0.f, 0.f);
    throttle_ = brake_ = turned_ = steer_ = steering_ = behind_ = going_ = speed_ = revs_ = aloft_ = 0.f;
    reverse_ = false;
    felt_.set(0.f, 0.f, 0.f);
}

void BuggyDynamics::place(const Vector3& position, float heading, const Ray& ray) {

    const auto under = [&](const Vector3& p, float otherwise) {
        const auto hit = ray({p.x, position.y + 1.5f, p.z}, {0.f, -1.f, 0.f}, 1000.f);
        return hit ? position.y + 1.5f - hit->distance : otherwise;
    };
    // the plane through what is under its four wheels
    const Vector3 ahead(std::sin(heading), 0.f, std::cos(heading)), left(std::cos(heading), 0.f, -std::sin(heading));
    constexpr float half = 0.5f * Buggy::wheelbase, aside = 0.5f * Buggy::track;
    const float middle = under(position, position.y);
    const auto at = [&](float z, float x) { return under(position + ahead * z + left * x, middle); };
    const float fl = at(half, aside), fr = at(half, -aside), rl = at(-half, aside), rr = at(-half, -aside);

    Vector3 along = ahead * (2.f * half), across = left * (2.f * aside);
    along.y = 0.5f * (fl + fr - rl - rr);
    across.y = 0.5f * (fl + rl - fr - rr);
    const Vector3 z = unit(along), up = unit(crossed(along, across));
    Matrix4 axes;
    axes.makeBasis(crossed(up, z), up, z);
    place({position.x, std::max(0.25f * (fl + fr + rl + rr), middle - 0.2f), position.z}, heading);
    body.rotation.setFromRotationMatrix(axes);

    // until it has settled on its springs
    for (int i = 0; i < 90; ++i) step(1.f / 60.f, {0.f, 0.f, true}, ray);
    body.velocity.set(0.f, 0.f, 0.f);
    body.spin.set(0.f, 0.f, 0.f);
    felt_.set(0.f, 0.f, 0.f);
}

const std::vector<BuggyDynamics::Ball>& BuggyDynamics::balls() {

    static const std::vector<Ball> all = [] {
        std::vector<Ball> out;
        const auto both = [&](float x, float y, float z, float r) {
            out.push_back({{x, y, z}, r});
            out.push_back({{-x, y, z}, r});
        };
        out.push_back({{0.f, 0.70f, 1.660f}, 0.20f});
        both(0.280f, 0.70f, 1.600f, 0.20f);  // the nose
        out.push_back({{0.f, 0.56f, 1.250f}, 0.18f});
        // the wheels' faces, no further out than the tread
        for (const float hub : {0.5f * Buggy::wheelbase, -0.5f * Buggy::wheelbase}) {
            for (const float end : {rollingRadius - 0.17f, 0.17f - rollingRadius}) both(0.780f, 0.55f, hub + end, 0.17f);
        }
        both(0.600f, 0.56f, 0.450f, 0.17f);  // the sills
        both(0.600f, 0.56f, -0.300f, 0.17f);
        out.push_back({{0.f, 0.55f, 0.300f}, 0.18f});
        out.push_back({{0.f, 0.55f, -0.500f}, 0.18f});
        both(0.300f, 0.72f, -1.580f, 0.20f); // the tail
        both(0.700f, 1.00f, 1.250f, 0.16f);  // the wings
        both(0.700f, 1.00f, -1.250f, 0.16f);
        both(0.520f, 1.73f, 0.200f, 0.12f);  // the roof
        both(0.520f, 1.73f, -0.600f, 0.12f);
        out.push_back({layout::spareHub, 0.30f});
        return out;
    }();
    return all;
}

int BuggyDynamics::wheelsOnGround() const {
    return static_cast<int>(std::count_if(wheels_.begin(), wheels_.end(), [](const Wheel& w) { return w.grounded; }));
}

Buggy::Pose BuggyDynamics::pose() const {

    Buggy::Pose out;
    for (int i = 0; i < 4; ++i) out.wheels[i] = {wheels_[i].lift, wheels_[i].steer, wheels_[i].spin};
    out.throttle = throttle_;
    out.brake = brake_;
    out.reverse = reverse_;
    out.speed = speed_;
    out.revs = revs_;
    return out;
}

void BuggyDynamics::step(float dt, const BuggyInput& input, const Ray& ray, const Near& near) {

    if (dt <= 0.f) return;
    for (auto& w : wheels_) w.push.set(0.f, 0.f, 0.f);
    const Vector3 before = body.velocity;
    const int n = std::max(1, static_cast<int>(std::ceil(dt / kStep - 0.01f)));
    const float h = dt / static_cast<float>(n);
    drive(dt, input);
    for (int k = 0; k < n; ++k) {
        if (tick_++ % 2 == 0 || k == 0) {
            for (int i = 0; i < 4; ++i) probe(i, 2.f * h, ray);
        }
        advance(h, input.handbrake);
        if (near && (tick_ % 2 == 0 || k + 1 == n)) collide(near);
    }
    const Axes a(body.rotation);
    speed_ = (body.velocity - carried_).dot(a.z);
    const Vector3 now = a.in((body.velocity - before) * (1.f / dt));
    felt_ = felt_ + (now - felt_) * (1.f - std::exp(-dt * 14.f));
}

// ---------------------------------------------------------------------- the driver

namespace {

    constexpr float kInner = 0.3f * Buggy::track / Buggy::wheelbase;

    // The mean of the front wheels where the inner one stands at `inner`.
    float between(float inner) { return std::atan(std::tan(inner) / (1.f + kInner * std::tan(inner))); }

}// namespace

// No further than the front tyres can use at that speed.
float BuggyDynamics::mostSteer(float v) const {

    const float hold = settings.grip * settings.gravity * 0.95f;
    return std::min(between(Buggy::maxSteer), std::atan(Buggy::wheelbase * hold / std::max(v * v, 1.f)) + 0.055f);
}

float BuggyDynamics::steerTo(const Vector3& place) const {

    const Vector3 way = Axes(body.rotation).in(place - body.position);
    const float far = way.x * way.x + way.z * way.z;
    if (way.z <= 0.f || far < 0.01f) return way.x < 0.f ? -1.f : 1.f;
    return std::clamp(std::atan(2.f * Buggy::wheelbase * way.x / far) / mostSteer(speed_), -1.f, 1.f);
}

void BuggyDynamics::drive(float dt, const BuggyInput& input) {

    const Axes a(body.rotation);
    const Vector3 going = body.velocity - carried_;
    const float v = going.dot(a.z), fast = std::abs(v);
    const float ask = std::clamp(input.throttle, -1.f, 1.f);

    // --- the pedals: against the way it rolls they brake
    const bool against = ask * v < 0.f && fast > 0.7f;
    if (!against && std::abs(ask) > 0.02f) reverse_ = ask < 0.f;
    const float gas = against ? 0.f : std::abs(ask), stop = against ? std::abs(ask) : 0.f;
    // round a bend the tyres are needed for the bend
    const float bend = settings.help * std::abs(turned_) * std::clamp((fast - 6.f) / 6.f, 0.f, 1.f);
    throttle_ = towards(throttle_, gas * (1.f - std::min(1.f, 1.5f * bend)), (gas > throttle_ ? 2.4f : 9.f) * dt);
    brake_ = towards(brake_, stop, (stop > brake_ ? 6.f : 10.f) * dt);

    // --- the hands: a key is all or nothing, and they are not. Back to straight ahead they are quicker.
    const float turn = std::clamp(input.steer, -1.f, 1.f);
    turned_ = towards(turned_, turn, (turn * turned_ >= 0.f && std::abs(turn) > std::abs(turned_) ? kTurnIn : kTurnOut) * dt);
    // The wheel goes where the key says and nowhere else. Turned into a slide it goes as far as the car slides.
    const float side = going.dot(a.x), pace = std::hypot(v, side);
    float most = mostSteer(pace);
    if (v > 2.f) {
        const float slide = std::atan2(side - 0.5f * Buggy::wheelbase * body.spin.dot(a.y), v);
        most += std::max(0.f, turned_ > 0.f ? slide : -slide) * std::min(1.f, 0.5f * (v - 2.f));
    }
    float aim = turned_ * most;
    // a wheel that is all the way up or down does not turn as far in its arch
    float lock = Buggy::maxSteer;
    for (int i = 0; i < 2; ++i) {
        const float in = (wheels_[i].lift - 0.86f * Buggy::bump) / (0.14f * Buggy::bump), out = (-wheels_[i].lift - 0.80f * Buggy::droop) / (0.20f * Buggy::droop);
        lock = std::min(lock, Buggy::maxSteer * (1.f - 0.45f * std::clamp(in, 0.f, 1.f) - 0.15f * std::clamp(out, 0.f, 1.f)));
    }
    lock = between(lock);
    aim = std::clamp(aim, -lock, lock);
    const float k = 1.f + 2.f * kHands * dt + kHands * kHands * dt * dt;// they move a wheel, not a switch
    steering_ = (steering_ + kHands * kHands * dt * (aim - steer_)) / k;
    steer_ += steering_ * dt;

    // the inner wheel turns further
    const float angle = std::tan(steer_);
    wheels_[Buggy::FrontLeft].steer = std::atan(angle / (1.f - kInner * angle));
    wheels_[Buggy::FrontRight].steer = std::atan(angle / (1.f + kInner * angle));

    // --- what it goes slower than the foot asks for: uphill, or up against a rock
    const float gained = reverse_ ? going_ - v : v - going_;
    going_ = v;
    behind_ = throttle_ > 0.02f ? std::clamp(behind_ + throttle_ * settings.pull * dt - gained, 0.f, 1.6f) : 0.f;

    // --- the engine turns at what the belt lets it
    float turning = 0.f;
    for (const auto& q : wheels_) turning += 0.25f * std::abs(q.speed) * kRadius;
    const float road = std::clamp(turning / settings.topSpeed, 0.f, 1.1f);
    const float want = std::clamp(0.13f + throttle_ * (0.42f + 0.45f * road) + (1.f - throttle_) * 0.28f * road, 0.f, 1.f);
    revs_ += (want - revs_) * (1.f - std::exp(-dt * (want > revs_ ? 5.5f : 3.2f)));
}

// ---------------------------------------------------------------------- the ground under a wheel

void BuggyDynamics::probe(int i, float dt, const Ray& ray) {

    const Axes a(body.rotation);
    auto& c = corners_[i];
    const auto& w = wheels_[i];
    const Vector3 hub = body.position + a.out(paths().hub(i, w.lift));
    const Vector3 ahead = a.z * std::cos(w.steer) + a.x * std::sin(w.steer), axle = a.x * std::cos(w.steer) - a.z * std::sin(w.steer);

    // an edge comes up over a hand's breadth of travel, as a tyre folds round it
    const float ease = 1.f - std::exp(-dt * (std::abs(body.velocity.dot(ahead)) / 0.045f + 25.f));
    const float far = kAbove + kRadius + 0.5f;
    for (int r = 0; r < kRows; ++r) {
        for (int k = 0; k < kRays; ++k) {
            auto& g = c.ground[r][k];
            // the rows are half a step apart, so that together they see twice as fine
            const float u = kRaySpacing * (static_cast<float>(k - kRays / 2) + (r ? 0.25f : -0.25f));
            const Vector3 from = hub + ahead * u + axle * (r ? kRowAside : -kRowAside) + a.y * kAbove;
            const auto hit = ray(from, a.y * -1.f, far);
            const bool had = g.hit && c.known;
            g.hit = hit.has_value();
            if (!hit) continue;
            const float y = from.y - a.y.y * hit->distance;
            g.eased = had ? g.eased + (y - g.eased) * ease : y;
            g.height = kAbove - hit->distance + std::clamp(g.eased - y, -0.15f, 0.15f) * a.y.y;
            g.normal = hit->normal;
            g.grip = hit->grip;
            g.velocity = hit->velocity;
            g.body = hit->body;
        }
    }
    c.known = true;
}

// ---------------------------------------------------------------------- one step

void BuggyDynamics::advance(float dt, bool handbrake) {

    const Axes a(body.rotation);
    const Vector3 down(0.f, -settings.gravity, 0.f);
    const Vector3 middle = body.position + a.out(kMass);
    const float sprungShare = kSprung * settings.gravity;

    // --- the springs, from how often the body is to rise and fall
    const float omega = math::TWO_PI * settings.ride;
    std::array<float, 4> spring{};
    for (int i = 0; i < 4; ++i) {
        const float q = wheels_[i].lift, v = corners_[i].rate, m = kSprung * share(i);
        const float k = m * omega * omega * (i < 2 ? 0.96f : 1.06f), critical = 2.f * m * omega * settings.damping;
        // They stiffen on their way in. What a bump puts into them the dampers keep: in the middle they let a stone pass,
        // towards the end of the way they stop a landing, and from there they let the body up slowly.
        const float ends = std::clamp((std::abs(q) / (q > 0.f ? Buggy::bump : Buggy::droop) - 0.25f) / 0.55f, 0.f, 1.f), deep = q > 0.f ? ends : 0.f;
        const float firmness = v > 0.f ? 0.60f + 1.05f * ends : 1.15f + 1.10f * deep;
        const float valve = v / (1.f + std::abs(v) / (v > 0.f ? math::lerp(1.f, 6.f, ends) : math::lerp(1.4f, 5.f, deep)));
        float f = m * settings.gravity + k * q + 2.2f * k * q * std::abs(q) + critical * firmness * valve;
        const float in = q - 0.72f * Buggy::bump, out = -q - 0.80f * Buggy::droop;
        if (in > 0.f) f += 5e6f * in * in + 1.6e5f * in * v;
        f = std::max(f, 0.f);
        if (out > 0.f) f -= 5e6f * out * out;
        spring[i] = f;
    }
    for (const int left : {0, 2}) {
        const float bar = settings.antiRoll * (left == 0 ? 6200.f : 3800.f) * (wheels_[left].lift - wheels_[left + 1].lift);
        spring[left] += bar;
        spring[left + 1] -= bar;
    }

    // --- what the engine and the brakes ask of each wheel
    float mean = 0.f, front = 0.f, rear = 0.f;
    for (int i = 0; i < 4; ++i) (i < 2 ? front : rear) += 0.5f * wheels_[i].speed;
    mean = 0.5f * (front + rear);
    const float rolling = std::abs(mean) * kRadius, forward = (body.velocity - carried_).dot(a.z);
    const float limit = reverse_ ? 9.f : settings.topSpeed;
    // The foot gives what it takes to gather speed at `pull`, and more where that is not enough.
    const float asked = Buggy::mass * (throttle_ * settings.pull + 5.f * behind_) * kRadius;
    float torque = std::min({4300.f, asked, throttle_ * settings.power * 1000.f / std::max(std::abs(mean), 1.f)});
    torque *= std::clamp((limit - rolling) / (0.06f * limit), 0.f, 1.f);
    // spinning far faster than it goes helps nobody
    torque /= 1.f + 1.6f * std::max(0.f, (rolling - std::abs(forward)) / std::max(std::abs(forward), 4.f) - 0.22f);
    if (reverse_) torque = -torque;
    const bool parked = throttle_ < 0.03f && std::abs(forward) < 0.6f;
    // The brakes ask for less than the ground holds, and for less still where the tyres are to turn the car too.
    const float turns = std::min(std::abs(steer_) / mostSteer(forward), 1.f), firm = 0.93f * std::sqrt(1.f - 0.5f * turns * turns);

    Vector3 force = down * Buggy::mass - body.velocity * (0.62f * body.velocity.length());
    Vector3 lifted, moment;// what the springs do, and all turning about the middle
    Vector3 carrying;
    std::array<float, 4> under{};
    float held = 0.f;// N, what the tyres can hold
    int onGround = 0;

    for (int i = 0; i < 4; ++i) {
        auto& w = wheels_[i];
        auto& c = corners_[i];
        const Vector3 local = paths().hub(i, w.lift);
        const Vector3 hub = body.position + a.out(local);
        const Vector3 ahead = a.z * std::cos(w.steer) + a.x * std::sin(w.steer), axle = a.x * std::cos(w.steer) - a.z * std::sin(w.steer);
        const Vector3 velocity = body.velocity + crossed(body.spin, hub - middle) + a.y * c.rate;

        // --- the tyre against the ground: in each row the place nearest to the hub
        Vector3 press, at, surface;
        float grip = 0.f, load = 0.f;
        for (auto& row : c.ground) {
            float best = kRadius;
            Vector2 where;
            const Ground* on = nullptr;
            const int r = &row == &c.ground[1];
            const auto along = [&](int k) { return kRaySpacing * (static_cast<float>(k - kRays / 2) + (r ? 0.25f : -0.25f)); };
            for (int k = 0; k + 1 < kRays; ++k) {
                const auto &g0 = row[k], &g1 = row[k + 1];
                if (!g0.hit && !g1.hit) continue;
                const Vector2 p(along(k), g0.hit ? g0.height : g1.height), q(along(k + 1), g1.hit ? g1.height : g0.height);
                const float dx = q.x - p.x, dy = q.y - p.y;
                const float t = std::clamp(-(p.x * dx + p.y * dy) / (dx * dx + dy * dy), g0.hit ? 0.f : 1.f, g1.hit ? 1.f : 0.f);
                const float x = p.x + dx * t, y = p.y + dy * t, d = std::hypot(x, y);
                if (y > 0.10f || d >= best) continue;
                best = d;
                where = {x, y};
                on = t < 0.5f ? &g0 : &g1;
            }
            if (!on) continue;
            const float deep = kRadius - best;
            const Vector2 n(-where.x / std::max(best, 1e-3f), -where.y / std::max(best, 1e-3f));
            // leaning with the ground across the wheel
            const float across = std::clamp(on->normal.dot(axle) / std::max(on->normal.dot(a.y), 0.25f), -1.5f, 1.5f);
            const Vector3 normal = unit(ahead * n.x + a.y * n.y + axle * (across * std::max(n.y, 0.f)));
            const float closing = -(velocity - on->velocity).dot(normal);
            // pressed flat on its rim it gives little of it back
            const float flat = std::clamp((deep - 0.03f) / 0.04f, 0.f, 1.f);
            const float f = std::max(0.f, 0.5f * (kTyre * deep + (deep > 0.07f ? 4e5f * (deep - 0.07f) : 0.f) + kTyreDamping * (1.f + 5.f * flat) * closing));
            press = press + normal * f;
            load += f;
            at = at + (hub + ahead * where.x + a.y * where.y + axle * (r ? kRowAside : -kRowAside)) * f;
            surface = surface + on->velocity * f;
            // a wall is no road, not even with the nose up against it
            grip += on->grip * f * std::clamp((on->normal.y - 0.2f) / 0.3f, 0.12f, 1.f);
            if (w.body != on->body) w.push.set(0.f, 0.f, 0.f);
            w.body = on->body;
        }
        // until the next look at the ground it stays where it is and the wheel goes on
        const auto shift = [&](const Vector3& moved) {
            for (auto& row : c.ground) {
                for (auto& g : row) {
                    if (g.hit) g.height -= (moved - g.velocity * dt).dot(g.normal) / std::max(g.normal.dot(a.y), 0.3f);
                }
            }
        };

        Vector3 onBody;// what goes straight into the body
        float roll = 0.f;
        w.load = load;
        w.slide = 0.f;
        if (load > 1.f) {
            ++onGround;
            at = at * (1.f / load);
            surface = surface * (1.f / load);
            grip /= load;
            carrying = carrying + surface;
            const Vector3 n = unit(press);
            const Vector3 fore = unit(crossed(axle, n)), aside = crossed(n, fore);
            const Vector3 v = body.velocity + crossed(body.spin, at - middle) + a.y * c.rate - surface;
            const float going = v.dot(fore), slipping = going - w.speed * kRadius, drifting = v.dot(aside);

            // the tread bends by what it slips, and rolls out of it again
            const float away = std::max(std::abs(w.speed * kRadius), std::abs(going)) / kRelax;
            c.bristle.x = (c.bristle.x + slipping * dt) / (1.f + away * dt);
            c.bristle.y = (c.bristle.y + drifting * dt) / (1.f + away * dt);
            const float over = std::hypot(slipping, drifting);
            const float mu = settings.grip * grip * (0.80f + 0.20f * std::exp(-over / 3.5f)) * (1.06f - 0.06f * std::min(load / 2700.f, 3.f));
            const float stiff = kStiff * load / kRelax;
            const float bent = std::hypot(c.bristle.x, c.bristle.y), most = mu * load;
            held += most;
            float u = stiff * bent / std::max(most, 1.f);
            Vector2 f;
            if (bent > 1e-7f) {
                const float k = std::min(u, 3.f), hold = most * (k - k * k / 3.f + k * k * k / 27.f);
                f = {-c.bristle.x / bent * hold, -c.bristle.y / bent * hold};
            }
            if (u > 3.f) {// all of it slides, and it bends no further
                c.bristle = c.bristle * (3.f / u);
                u = 3.f;
            }
            // at rest it does not ring
            const float quiet = 2600.f * std::exp(-std::max(std::abs(going), std::abs(w.speed) * kRadius) / 1.5f) * (1.f - u / 3.f);
            f.x -= quiet * slipping;
            f.y -= quiet * drifting;
            if (const float all = std::hypot(f.x, f.y); all > most) f = {f.x * most / all, f.y * most / all};

            const Vector3 whole = press + fore * f.x + aside * f.y;
            under[i] = whole.dot(a.y);
            onBody = whole - a.y * under[i];
            moment = moment + crossed(at - middle, onBody);
            force = force + onBody;
            roll = f.x;
            w.push = w.push - whole * dt;
            w.contact = at;
            w.normal = n;
            w.slide = over > 0.35f ? over : 0.f;
            c.held = 0.f;

            // the arms carry a part of it themselves: less diving, less leaning
            const float dive = -0.24f * massHeight / Buggy::wheelbase * 2.f * onBody.dot(a.z) * (i < 2 ? 1.f : -1.f);
            const float lean = 0.13f / (0.5f * Buggy::track) * onBody.dot(a.x) * (i % 2 ? 1.f : -1.f);
            spring[i] += std::clamp(dive + lean, -0.5f * sprungShare, 0.5f * sprungShare);
        } else {
            c.bristle.set(0.f, 0.f, 0.f);
            c.held += dt;
        }
        w.grounded = c.held < 0.06f;

        lifted = lifted + a.y * spring[i];
        moment = moment + crossed(hub - middle, a.y * spring[i]);

        // --- the wheel's own turning
        const float axleMean = i < 2 ? front : rear, before = w.speed;
        float turn = torque * 0.5f * (i < 2 ? 1.f - settings.rearDrive : settings.rearDrive);
        turn += std::clamp(70.f * (axleMean - w.speed), -520.f, 520.f) + std::clamp(45.f * (mean - w.speed), -380.f, 380.f);
        turn -= roll * kRadius + (0.018f * load * kRadius + (1.f - throttle_) * 32.f) * std::clamp(w.speed / 0.5f, -1.f, 1.f);
        w.speed += turn * dt / kSpinning;
        float stop = 5720.f * (i < 2 ? 0.62f : 0.38f);
        if (w.grounded && std::abs(forward) > 2.f) {// a wheel about to stand still does not steer: the driver lets go of it
            const float slips = 1.f - std::abs(w.speed) * kRadius / std::abs(forward);
            stop = std::min(stop, firm * settings.grip * grip * load * kRadius * std::clamp(1.f - 6.f * (slips - 0.08f), 0.f, 1.f));
        }
        stop *= brake_;
        if (parked) stop = std::max(stop, 1800.f);
        if (handbrake && i >= 2) stop = 2600.f;
        w.speed = towards(w.speed, 0.f, stop * dt / kSpinning);
        w.spin = std::remainder(w.spin + w.speed * dt, math::TWO_PI);
        // what turns a wheel turns the car the other way: in the air the gas lifts its nose and the brake drops it
        moment = moment - axle * (kSpinning * (w.speed - before) / dt);

        shift((velocity) *dt);
    }

    if (onGround > 0) carried_ = carrying * (1.f / static_cast<float>(onGround));

    // --- It keeps its tail behind it, by driving and braking the wheels of one side more than those of the other, and
    // so no harder than they hold. With the handbrake the tail may come out, but not round.
    if (const Vector3 way = body.velocity - carried_; forward > 2.f) {
        const float side = way.dot(a.x), pace = std::hypot(forward, side), yaw = body.spin.dot(a.y);
        const float slide = std::atan2(side - 0.5f * Buggy::wheelbase * yaw, forward), free = handbrake ? kFree + kFreer * std::abs(turned_) : kFree;
        const float round = 0.9f * settings.grip * settings.gravity / pace;
        const float wanted = std::clamp(forward * std::tan(steer_) / Buggy::wheelbase, -round, round) + (handbrake ? kSwing * turned_ : 0.f);
        const float turn = kSteady * (wanted - yaw) + kBack * (slide - std::clamp(slide, -free, free));
        const float most = kArm * held;
        moment = moment + a.y * std::clamp(settings.help * std::min(1.f, 0.3f * (forward - 2.f)) * turn * inertia().y, -most, most);
    }

    // --- the body
    const float along = 1.f / Buggy::mass;
    const Vector3 a0 = force * along + lifted * (1.f / kSprung);
    const Vector3 I = inertia();
    const Vector3 spun = a.in(body.spin), turning = a.in(moment);
    Vector3 dw((turning.x - (I.z - I.y) * spun.y * spun.z) / I.x, (turning.y - (I.x - I.z) * spun.z * spun.x) / I.y, (turning.z - (I.y - I.x) * spun.x * spun.y) / I.z);
    if (onGround == 0) {
        dw = dw - spun * 0.5f;// the air
        // a good driver lands on four wheels
        aloft_ += dt;
        Vector3 under(0.f, 1.f, 0.f);
        for (const auto& c : corners_) {
            for (const auto& row : c.ground) {
                if (row[kRays / 2].hit) under = under + row[kRays / 2].normal * 0.5f;
            }
        }
        const Vector3 tilt = a.in(crossed(a.y, unit(under)));
        const float most = 3.2f * settings.help * std::clamp((aloft_ - 0.08f) / 0.15f, 0.f, 1.f);
        dw.x += std::clamp(9.f * tilt.x - 4.f * spun.x, -most, most);
        dw.z += std::clamp(9.f * tilt.z - 4.f * spun.z, -most, most);
    } else {
        aloft_ = 0.f;
    }

    std::array<float, 4> was{};
    for (int i = 0; i < 4; ++i) was[i] = (body.velocity + crossed(body.spin, body.position + a.out(paths().hub(i, wheels_[i].lift)) - middle)).dot(a.y);
    body.velocity = body.velocity + a0 * dt;
    body.spin = body.spin + a.out(dw) * dt;
    if (const float s = body.spin.length(); s > 12.f) body.spin = body.spin * (12.f / s);

    // --- the wheels on their arms, seen from the body
    for (int i = 0; i < 4; ++i) {
        auto& w = wheels_[i];
        auto& c = corners_[i];
        const Vector3 r = body.position + a.out(paths().hub(i, w.lift)) - middle;
        const float now = (body.velocity + crossed(body.spin, r)).dot(a.y);
        c.rate += dt * ((under[i] - spring[i]) / kHub + down.dot(a.y)) - (now - was[i]);
        w.lift += c.rate * dt;
        if (w.lift > Buggy::bump || w.lift < -Buggy::droop) {// the end of the way
            w.lift = std::clamp(w.lift, -Buggy::droop, Buggy::bump);
            if (c.rate * w.lift > 0.f) {
                const Vector3 knock = a.y * (kHub * c.rate);
                body.velocity = body.velocity + knock * (1.f / Buggy::mass);
                const Vector3 t = a.in(crossed(r, knock));
                body.spin = body.spin + a.out({t.x / I.x, t.y / I.y, t.z / I.z});
                c.rate = 0.f;
            }
        }
    }

    // --- and on it goes, turning about its middle
    const Vector3 to = middle + body.velocity * dt;
    const float angle = body.spin.length() * dt;
    if (angle > 1e-9f) {
        Quaternion q;
        q.setFromAxisAngle(unit(body.spin), angle);
        body.rotation.premultiply(q);
        body.rotation.normalize();
    }
    body.position = to - Axes(body.rotation).out(kMass);
}

// ---------------------------------------------------------------------- the body against the world

void BuggyDynamics::collide(const Near& near) {

    const Axes a(body.rotation);
    const Vector3 middle = body.position + a.out(kMass), I = inertia();

    struct Contact {
        Vector3 arm, normal;
        float bias = 0.f, pushed = 0.f;
        Vector3 rubbed;
    };
    std::vector<Contact> contacts;
    Vector3 out;
    for (const auto& ball : balls()) {
        const Vector3 centre = body.position + a.out(ball.centre);
        const auto hit = near(centre, ball.radius);
        if (!hit) continue;
        const Vector3 n = unit(centre - hit->point);
        const float deep = ball.radius - hit->distance;
        contacts.push_back({hit->point - middle, n, 0.f, 0.f, {}});
        // out of it as far as nothing else has moved it yet
        const float more = 0.35f * (deep - 0.004f) - out.dot(n);
        if (more > 0.f) out = out + n * more;
    }
    if (contacts.empty()) return;

    const auto give = [&](const Vector3& arm, const Vector3& along) {
        const Vector3 t = a.in(crossed(arm, along));
        return 1.f / Buggy::mass + t.x * t.x / I.x + t.y * t.y / I.y + t.z * t.z / I.z;
    };
    const auto push = [&](const Vector3& arm, const Vector3& p) {
        body.velocity = body.velocity + p * (1.f / Buggy::mass);
        const Vector3 t = a.in(crossed(arm, p));
        body.spin = body.spin + a.out({t.x / I.x, t.y / I.y, t.z / I.z});
    };
    for (auto& c : contacts) {// a little of a hard blow comes back
        const float into = (body.velocity + crossed(body.spin, c.arm)).dot(c.normal);
        c.bias = into < -1.f ? -0.18f * into : 0.f;
    }
    for (int pass = 0; pass < 6; ++pass) {
        for (auto& c : contacts) {
            Vector3 v = body.velocity + crossed(body.spin, c.arm);
            const float before = c.pushed;
            c.pushed = std::max(0.f, before + (c.bias - v.dot(c.normal)) / give(c.arm, c.normal));
            push(c.arm, c.normal * (c.pushed - before));
            v = body.velocity + crossed(body.spin, c.arm);
            const Vector3 sliding = v - c.normal * v.dot(c.normal);
            const float s = sliding.length();
            if (s < 1e-4f) continue;
            const Vector3 way = sliding * (1.f / s), old = c.rubbed;
            c.rubbed = old - way * (s / give(c.arm, way));
            if (const float l = c.rubbed.length(), most = 0.40f * c.pushed; l > most) c.rubbed = l > 0.f ? c.rubbed * (most / l) : Vector3();
            push(c.arm, c.rubbed - old);
        }
    }
    body.position = body.position + out;
}
