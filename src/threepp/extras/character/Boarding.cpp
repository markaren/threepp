#include "Boarding.hpp"

#include "WalkTo.hpp"

using namespace threepp;
using namespace threepp::character;

namespace {

    using vehicle::Buggy;
    using vehicle::DrivenBuggy;

    // Half of the car's outline with a body beside it.
    constexpr float kHalfWide = 1.30f, kHalfLong = 2.24f;
    constexpr float kReach = 2.2f;// how far from that it may be to get in

    struct Point {
        float x = 0.f, z = 0.f;
        [[nodiscard]] float distance(const Point& b) const { return std::hypot(b.x - x, b.z - z); }
    };

    // Whether the line from a to b goes through the car.
    bool crosses(const Point& a, const Point& b) {

        float from = 0.f, to = 1.f;
        const auto cut = [&](float p, float d, float half) {
            if (std::abs(d) < 1e-6f) return std::abs(p) < half;
            float t0 = (-half - p) / d, t1 = (half - p) / d;
            if (t0 > t1) std::swap(t0, t1);
            from = std::max(from, t0);
            to = std::min(to, t1);
            return from < to;
        };
        constexpr float slack = 0.05f;
        return cut(a.x, b.x - a.x, kHalfWide - slack) && cut(a.z, b.z - a.z, kHalfLong - slack);
    }

    // On the way round the car to a place between its left wheels: what to make for next.
    Point next(const Point& from, const Point& goal) {

        if (from.x > 0.75f && std::abs(from.z - goal.z) < 0.55f) return goal;
        const Point gate{kHalfWide + 0.08f, goal.z};
        // out of what counts as the car first
        if (std::abs(from.x) < kHalfWide - 0.05f && std::abs(from.z) < kHalfLong - 0.05f) {
            const float aside = kHalfWide - std::abs(from.x), along = kHalfLong - std::abs(from.z);
            if (aside < along) return {std::copysign(kHalfWide + 0.08f, from.x), from.z};
            return {from.x, std::copysign(kHalfLong + 0.08f, from.z)};
        }
        if (!crosses(from, gate)) return gate;
        const Point corners[4] = {{gate.x, kHalfLong + 0.10f}, {-gate.x, kHalfLong + 0.10f}, {-gate.x, -kHalfLong - 0.10f}, {gate.x, -kHalfLong - 0.10f}};
        Point best = gate;
        float least = 1e9f;
        for (const auto& a : corners) {
            if (crosses(from, a)) continue;
            if (!crosses(a, gate)) {
                if (const float d = from.distance(a) + a.distance(gate); d < least) least = d, best = a;
                continue;
            }
            for (const auto& b : corners) {
                if (crosses(a, b) || crosses(b, gate)) continue;
                if (const float d = from.distance(a) + a.distance(b) + b.distance(gate); d < least) least = d, best = a;
            }
        }
        return best;
    }

}// namespace

Boarding::Place Boarding::placeOf(const DrivenBuggy& car) {

    auto& node = car.car();
    node.updateWorldMatrix(true, false);
    Vector3 position, scale;
    Quaternion turn;
    Matrix4(*node.matrixWorld).decompose(position, turn, scale);
    return {position, Quat::from(turn).normalized()};
}

bool Boarding::boardable(const DrivenBuggy& car) {

    const Vector3 up = placeOf(car).turn * Vector3(0.f, 1.f, 0.f);
    return up.y > 0.80f && std::abs(car.dynamics().speed()) < 0.4f;
}

SeatRoute::Ground Boarding::ground(const Place& at) const { return {beside_, besideYaw_, at.turn.inverse() * Vector3(0.f, 1.f, 0.f)}; }

void Boarding::add(DrivenBuggy& car) {
    if (std::find(cars_.begin(), cars_.end(), &car) == cars_.end()) cars_.push_back(&car);
}

void Boarding::remove(const DrivenBuggy& car) {

    std::erase_if(cars_, [&](const auto* c) { return c == &car; });
    if (left_ == &car) left_ = nullptr;
    if (car_ == &car) reset();
}

void Boarding::reset() {

    if (aboard()) car_->input = {0.f, 0.f, true};
    on_ = On::Ground;
    car_ = nullptr;
    left_ = nullptr;
    along_ = 0.f;
    rate_.reset(0.f);
}

void Boarding::choose(DrivenBuggy& car, const Settings& settings) {

    car_ = &car;
    route_ = std::make_shared<SeatRoute>(Buggy::cockpit(), settings.height / 1.78f);
    const auto start = route_->start();
    beside_ = start.place;
    besideYaw_ = start.yaw;
    stuck_ = 0.f;
}

void Boarding::take(DrivenBuggy& car, const Settings& settings) {

    add(car);
    reset();
    choose(car, settings);
    on_ = On::Wheel;
    along_ = SeatRoute::length();
}

DrivenBuggy* Boarding::inReach(const Vector3& position) const {

    if (on_ != On::Ground) return nullptr;
    DrivenBuggy* best = nullptr;
    float nearest = kReach;
    for (auto* car : cars_) {
        const Vector3 p = placeOf(*car).fromScene(position);
        const float far = std::hypot(std::max(0.f, std::abs(p.x) - kHalfWide), std::max(0.f, std::abs(p.z) - kHalfLong));
        if (far > nearest || std::abs(p.y) > 1.f || !boardable(*car)) continue;
        nearest = far;
        best = car;
    }
    return best;
}

const DrivenBuggy* Boarding::atDoor(const Vector3& position) const {

    const auto* car = on_ == On::Approach ? car_ : on_ == On::Ground ? left_ : nullptr;
    if (!car) return nullptr;
    const Vector3 p = placeOf(*car).fromScene(position);
    return p.x > 0.75f && p.x < 1.6f && std::abs(p.z - beside_.z) < 0.55f ? car : nullptr;
}

void Boarding::approach(Body& body, const Vector3& position, const Settings& settings, const Input& input, float dt) const {

    const Place at = placeOf(*car_);
    const Vector3 p = at.fromScene(position);
    const Point goal{beside_.x, beside_.z}, to = next({p.x, p.z}, goal);
    const Vector3 target = at.toScene({to.x, 0.f, to.z});
    if (to.x == goal.x && to.z == goal.z) {
        const Vector3 ahead = at.turn * Vector3(std::sin(besideYaw_), 0.f, std::cos(besideYaw_));
        walkTo(body, position, target, std::atan2(ahead.x, ahead.z), settings, dt);
        return;
    }
    Input go;
    go.forward = 1.f;
    go.run = input.run;
    go.viewYaw = std::atan2(target.x - position.x, target.z - position.z);
    CharacterController::steer(body, settings, go, dt);
}

bool Boarding::findWayOut(const Room& room) {

    const Place at = placeOf(*car_);
    const auto start = route_->start();
    for (const auto& off : {Vector3(), Vector3(0.f, 0.f, 0.14f), Vector3(0.06f, 0.f, -0.12f), Vector3(-0.05f, 0.f, 0.05f)}) {
        const auto found = room(at.toScene(start.place + off));
        if (!found) continue;
        const Vector3 p = at.fromScene(*found);
        if (std::abs(p.y) > 0.36f || std::hypot(p.x - start.place.x, p.z - start.place.z) > 0.30f) continue;
        beside_ = p;
        besideYaw_ = start.yaw;
        return true;
    }
    return false;
}

bool Boarding::otherwise(const Input& input) {

    const bool push = std::max(std::abs(input.forward), on_ == On::Approach ? std::abs(input.strafe) : 0.f) > 0.3f;
    pushed_ = pushed_ && push;
    return push && !pushed_;
}

Boarding::Step Boarding::update(Body& body, Vector3& position, const Settings& settings, const Input& input, float dt, const Room& room) {

    const bool pressed = input.use && !held_;
    held_ = input.use;
    if (pressed) pushed_ = true;

    if (on_ == On::Ground) {
        if (left_ && placeOf(*left_).fromScene(position).distanceTo(beside_) > 0.2f) left_ = nullptr;
        if (!pressed || !body.grounded || body.crouched) return Step::Free;
        auto* car = inReach(position);
        if (!car) return Step::Free;
        choose(*car, settings);
        on_ = On::Approach;
        lastPosition_ = position;
    } else if (on_ == On::Approach) {
        const float moved = std::hypot(position.x - lastPosition_.x, position.z - lastPosition_.z);
        stuck_ = moved < 0.25f * settings.walkSpeed * dt && std::abs(body.turning) < 0.2f ? stuck_ + dt : 0.f;
        lastPosition_ = position;
        if (pressed || otherwise(input) || input.jump || stuck_ > 0.7f || !body.grounded || !boardable(*car_)) {
            on_ = On::Ground;
            return Step::Free;
        }
        const Place at = placeOf(*car_);
        const Vector3 p = at.fromScene(position), ahead = at.turn.inverse() * Vector3(std::sin(body.yaw), 0.f, std::cos(body.yaw));
        const float yaw = std::atan2(ahead.x, ahead.z);
        if (std::hypot(p.x - beside_.x, p.z - beside_.z) < 0.05f && std::abs(wrapPi(yaw - besideYaw_)) < 7.f * kDeg && std::abs(p.y) < 0.36f) {
            on_ = On::In;
            along_ = 0.f;
            rate_.reset(0.f);
            beside_ = p;
            besideYaw_ = yaw;
        }
    }
    if (on_ == On::Approach) {
        approach(body, position, settings, input, dt);
        return Step::Approach;
    }

    // --- aboard
    auto& controls = car_->input;
    const float length = SeatRoute::length();
    if (on_ == On::Wheel) {
        controls = {std::clamp(input.forward, -1.f, 1.f), std::clamp(input.strafe, -1.f, 1.f), input.jump};
        if (pressed) on_ = On::Stopping;
    } else if (on_ == On::Stopping && (pressed || otherwise(input))) {
        on_ = On::Wheel;
    } else if ((on_ == On::In || on_ == On::Out) && pressed) {
        on_ = on_ == On::In ? On::Out : On::In;
    }
    if (on_ == On::Stopping) {
        const float speed = car_->dynamics().speed();
        controls = {std::abs(speed) > 1.f ? -std::copysign(1.f, speed) : 0.f, std::clamp(input.strafe, -1.f, 1.f), std::abs(speed) < 3.f};
        parked_ = std::abs(speed) < 0.12f ? parked_ + dt : 0.f;
        if (parked_ > 0.25f) {
            parked_ = 0.f;
            const Vector3 up = placeOf(*car_).turn * Vector3(0.f, 1.f, 0.f);
            on_ = up.y > 0.75f && findWayOut(room) ? On::Out : On::Wheel;
        }
    }
    if (on_ == On::In || on_ == On::Out) {
        controls = {0.f, 0.f, true};
        rate_.step((on_ == On::In ? 1.f : -1.f) * (input.run ? 1.4f : 1.f), 9.f, dt);
        along_ = std::clamp(along_ + rate_.value * dt, 0.f, length);
        if (on_ == On::In && along_ >= length) on_ = On::Wheel;
    }
    locate(body, position);
    if (on_ == On::Out && along_ <= 0.f) {
        body.velocity.set(0.f, 0.f, 0.f);
        body.turning = 0.f;
        on_ = On::Ground;
        left_ = car_;
    }
    return Step::Aboard;
}

Quat Boarding::facing() const {

    const Place at = placeOf(*car_);
    return at.turn * route_->facing(along_, ground(at));
}

void Boarding::locate(Body& body, Vector3& position) const {

    const Place at = placeOf(*car_);
    const auto g = ground(at);
    position = at.toScene(route_->place(along_, g));
    const Vector3 ahead = at.turn * (route_->facing(along_, g) * Vector3(0.f, 0.f, 1.f));
    body.yaw = std::atan2(ahead.x, ahead.z);
    body.velocity = car_->dynamics().body.velocity;
    body.turning = 0.f;
    body.climb = 0.f;
}

bool Boarding::describe(HumanoidAnimator::Motion& motion, const Body& body, const Settings& settings) const {

    if (on_ == On::Ground) return false;
    if (on_ == On::Approach) {
        if (!body.grounded) return false;
        Body b = body;
        Vector3 p = motion.position;
        for (int i = 1; i <= 30; ++i) {
            approach(b, p, settings, {}, 1.f / 30.f);
            p = p + Vector3(b.velocity.x, 0.f, b.velocity.z) * (1.f / 30.f);
            if (i % 3 == 0) motion.ahead.push_back({static_cast<float>(i) / 30.f, p, b.yaw});
        }
        return true;
    }
    const Place at = placeOf(*car_);
    const auto& car = car_->car();
    const auto& pose = car.pose();
    HumanoidAnimator::Motion::Ride ride;
    ride.way = route_;
    ride.along = along_;
    ride.beside = beside_;
    ride.besideYaw = besideYaw_;
    ride.position = at.position;
    ride.rotation.set(at.turn.x, at.turn.y, at.turn.z, at.turn.w);
    ride.steeringWheel = car.steeringWheelAngle();
    ride.steer = 0.5f * (pose.wheels[Buggy::FrontLeft].steer + pose.wheels[Buggy::FrontRight].steer);
    ride.throttle = pose.throttle;
    ride.brake = pose.brake;
    ride.reverse = pose.reverse;
    ride.acceleration = car_->dynamics().acceleration();
    motion.ride = ride;
    motion.grounded = true;
    return true;
}
