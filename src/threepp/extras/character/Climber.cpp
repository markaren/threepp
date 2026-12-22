#include "threepp/extras/character/CharacterController.hpp"

#include "LadderRoute.hpp"

#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/math/Matrix4.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::character;

using Climbable = CharacterController::Climbable;
using Climber = CharacterController::Climber;

struct Climber::Impl {

    struct Way {
        const Object3D* source = nullptr;
        std::shared_ptr<const LadderRoute> route;
    };
    std::vector<Way> ladders;

    enum class On {
        Ground,
        Approach,// on its way to where the climb starts
        Ladder
    } on = On::Ground;
    std::shared_ptr<const LadderRoute> route;
    const Object3D* source = nullptr;// of the route, or of the last one while it still stands by it
    Vector3 left;                    // where it got off that
    bool fromTop = false;
    float along = 0.f, rate = 0.f;// see LadderRoute, and per second
    std::optional<float> stop;    // where it comes to rest
    Follower<Vector3> off;        // what the body is off the route by, from getting on it
    Follower<float> offYaw;
    float letGo = 0.f;    // seconds until it may take hold of a ladder again
    bool jumpHeld = false;// in the last step
    // The input that brought it here, and where that leads: 1 up, -1 down, 0 since it was let go.
    float heldForward = 0.f, heldStrafe = 0.f, heldWay = 0.f;

    [[nodiscard]] Vector3 start() const { return route->place(fromTop ? route->length() : 0.f); }

    static Vector3 wish(const Input& input) {
        const float sy = std::sin(input.viewYaw), cy = std::cos(input.viewYaw);
        const Vector3 w(input.forward * sy + input.strafe * cy, 0.f, input.forward * cy - input.strafe * sy);
        return w.length() > 1.f ? normalized(w) : w;
    }

    // Whether the input takes the body to one of the ladder's ends, and which.
    [[nodiscard]] static std::optional<bool> headsFor(const LadderRoute& way, const Vector3& position, const Vector3& wish) {

        const float along = wish.length();
        if (along < 0.2f) return std::nullopt;
        const auto& ladder = way.ladder();
        const float ahead = (wish.x * std::sin(ladder.yaw) + wish.z * std::cos(ladder.yaw)) / along;
        if (std::abs(ahead) < 0.7f) return std::nullopt;
        const bool top = ahead < 0.f;
        if (top && !way.leadsUp()) return std::nullopt;
        const Vector3 d = way.fromScene(position) - way.fromScene(way.place(top ? way.length() : 0.f));
        if (std::abs(d.x) > 0.34f || std::abs(d.y) > 0.3f) return std::nullopt;
        return (top ? d.z < 0.75f && d.z > -0.2f : d.z > -0.55f && d.z < 0.15f) ? std::optional(top) : std::nullopt;
    }

    // Steering to the start of the climb, instead of steer().
    static void approachStart(Body& b, const Vector3& position, const Vector3& start, float yaw, const Settings& settings, float dt) {

        const Vector3 to(start.x - position.x, 0.f, start.z - position.z);
        const float far = to.length();
        const Vector3 target = to * (std::min(settings.walkSpeed, 7.f * far) / std::max(far, 1e-5f));
        Vector3 change(target.x - b.velocity.x, 0.f, target.z - b.velocity.z);
        change = change * approach(16.f, dt);
        const float most = settings.braking * dt;
        if (change.length() > most) change = change * (most / change.length());
        b.velocity.x += change.x;
        b.velocity.z += change.z;
        const float left = wrapPi(yaw - b.yaw), fastest = 0.6f * settings.turnSpeed;
        b.turning += (std::clamp(left * 9.f, -fastest, fastest) - b.turning) * approach(22.f, dt);
        b.yaw = wrapPi(b.yaw + (std::abs(b.turning * dt) > std::abs(left) ? left : b.turning * dt));
    }

    void leave(const Vector3& position) {
        on = On::Ground;
        route = nullptr;
        left = position;
        letGo = 0.4f;
        rate = 0.f;
    }

    void climb(float dt, Body& body, Vector3& position, const Settings& settings, const Input& input) {

        // --- which way
        const float asked = std::hypot(input.forward, input.strafe);
        if (heldWay != 0.f && (asked < 0.1f || input.forward * heldForward + input.strafe * heldStrafe < 0.6f * asked)) heldWay = 0.f;
        const float want = std::clamp(heldWay != 0.f ? heldWay * asked : input.forward, -1.f, 1.f);

        const float whole = route->length();
        const float cruise = settings.ladderSpeed * (input.run ? 1.5f : 1.f) / (route->ladder().spacing * route->effort(along));
        float target;
        if (std::abs(want) > 0.1f) {
            target = want * cruise;
            stop = std::nullopt;
        } else {// on to where all four hold on again, if it is not just there
            if (!stop) stop = std::clamp(rate >= 0.f ? std::ceil(along - 0.12f) : std::floor(along + 0.12f), 0.f, whole);
            target = std::clamp((*stop - along) * 7.f, -cruise, cruise);
        }
        rate += (target - rate) * approach(14.f, dt);
        along = std::clamp(along + rate * dt, 0.f, whole);
        if (stop && std::abs(along - *stop) < 0.004f) {
            along = *stop;
            rate = 0.f;
        }

        off.step({}, 13.f, dt);
        offYaw.step(0.f, 13.f, dt);
        const Vector3 was = position;
        position = route->place(along) + off.value;
        body.velocity = (position - was) * (1.f / dt);
        body.yaw = wrapPi(route->ladder().yaw + offYaw.value);
        body.turning = body.climb = 0.f;
        body.grounded = true;
        body.crouched = false;
        const bool ends = along <= 0.f ? rate <= 0.f : route->leadsUp() && along >= whole && rate >= 0.f;
        if (ends) {
            if (along <= 0.f) body.velocity.set(0.f, 0.f, 0.f);
            body.velocity.y = 0.f;
            leave(position);
        }
    }

    Step update(Body& body, Vector3& position, const Settings& settings, const Input& input, float dt) {

        const bool jump = input.jump && !jumpHeld;
        letGo = std::max(0.f, letGo - dt);
        if (on == On::Ladder) {
            // With a foot on its way to the landing it goes on to stand there.
            if (!jump || (route->leadsUp() && along > route->length() - 1.5f)) {
                climb(dt, body, position, settings, input);
                return Step::Climb;
            }
            const float yaw = route->ladder().yaw;
            position = route->clear(position);
            leave(position);
            body.velocity.set(-1.7f * std::sin(yaw), 0.18f * std::sqrt(2.f * settings.gravity * std::max(settings.jumpHeight, 0.f)), -1.7f * std::cos(yaw));
            body.grounded = false;
            return Step::LetGo;
        }
        if (ladders.empty()) return Step::Free;

        const Vector3 wanted = wish(input);
        if (on == On::Approach) {
            const auto way = headsFor(*route, position, wanted);
            if (!way || *way != fromTop || !body.grounded || input.jump) {
                on = On::Ground;
                left = position;
            }
        }
        if (on == On::Ground && body.grounded && letGo <= 0.f && !input.jump && !input.crouch) {
            for (const auto& w : ladders) {
                const auto way = headsFor(*w.route, position, wanted);
                if (!way) continue;
                on = On::Approach;
                route = w.route;
                source = w.source;
                fromTop = *way;
                break;
            }
        }
        if (on != On::Approach) return Step::Free;

        const Vector3 away = position - start();
        const float yaw = wrapPi(body.yaw - route->ladder().yaw);
        if (std::hypot(away.x, away.z) < 0.05f && std::abs(yaw) < 7.f * kDeg) {
            on = On::Ladder;
            along = fromTop ? route->length() : 0.f;
            rate = 0.f;
            stop = std::nullopt;
            off = {away, Vector3(body.velocity.x, 0.f, body.velocity.z)};
            offYaw = {yaw, body.turning};
            const float asked = std::max(std::hypot(input.forward, input.strafe), 1e-3f);
            heldForward = input.forward / asked;
            heldStrafe = input.strafe / asked;
            heldWay = fromTop ? -1.f : 1.f;
            climb(dt, body, position, settings, input);
            return Step::Climb;
        }
        approachStart(body, position, start(), route->ladder().yaw, settings, dt);
        return Step::Approach;
    }
};

Climbable Climbable::of(const industrial::Ladder& ladder, const Matrix4& world) {

    Climbable c;
    const auto& rungs = ladder.rungs();
    if (rungs.size() < 2) return c;
    const auto at = [&](Vector3 p) { return p.applyMatrix4(world); };
    const Vector3 zero = at({}), low = at(rungs.front()), high = at(rungs.back());
    const Vector3 across = normalized(at({1.f, 0.f, 0.f}) - zero), along = normalized(high - low);
    const Vector3 ahead = cross(along, across);// into the ladder
    const float scale = at({1.f, 0.f, 0.f}).distanceTo(zero);
    const auto& p = ladder.params();

    c.yaw = std::atan2(ahead.x, ahead.z);
    c.lean = std::atan2(along.x * std::sin(c.yaw) + along.z * std::cos(c.yaw), along.y);
    c.rungs = static_cast<int>(rungs.size());
    c.spacing = low.distanceTo(high) / static_cast<float>(c.rungs - 1);
    c.radius = ladder.rungRadius() * scale;
    c.width = p.width * scale;
    // where the line of the rungs comes down to the height of the floor
    c.first = (low.y - zero.y) / std::max(along.y, 0.1f);
    c.foot = low - along * c.first;
    if (p.rails) {
        c.landing = Landing{std::max(p.standoff, 0.05f) * scale, industrial::Ladder::railOffset * scale,
                            industrial::Ladder::railRadius * scale, industrial::Ladder::railHeight * scale};
    }
    return c;
}

Climber::Climber(): pimpl_(std::make_unique<Impl>()) {}

Climber::~Climber() = default;

Climber::Climber(Climber&&) noexcept = default;

Climber& Climber::operator=(Climber&&) noexcept = default;

bool Climber::add(const Climbable& ladder, const Settings& settings, const Object3D* source) {

    auto route = std::make_shared<LadderRoute>(ladder, settings.height / 1.78f);
    if (route->empty()) return false;
    pimpl_->ladders.push_back({source, std::move(route)});
    return true;
}

void Climber::remove(const Object3D& source) {

    std::erase_if(pimpl_->ladders, [&](const auto& w) { return w.source == &source; });
}

Climber::Step Climber::update(Body& body, Vector3& position, const Settings& settings, const Input& input, float dt) {

    if (dt <= 0.f) return climbing() ? Step::Climb : Step::Free;
    const auto step = pimpl_->update(body, position, settings, input, dt);
    pimpl_->jumpHeld = input.jump;
    return step;
}

void Climber::reset() {

    auto& d = *pimpl_;
    d.leave({});
    d.source = nullptr;
    d.letGo = 0.f;
}

bool Climber::climbing() const { return pimpl_->on == Impl::On::Ladder; }

const Object3D* Climber::passing(const Vector3& position) const {

    const auto& d = *pimpl_;
    return d.on != Impl::On::Ground || std::hypot(position.x - d.left.x, position.z - d.left.z) < 1.2f ? d.source : nullptr;
}

bool Climber::describe(HumanoidAnimator::Motion& motion, const Body& body, const Settings& settings) const {

    const auto& d = *pimpl_;
    if (d.on == Impl::On::Ladder) {
        motion.ladder = d.route;
        motion.climbed = d.along;
        return true;
    }
    if (d.on != Impl::On::Approach || !body.grounded) return false;
    Body b = body;
    Vector3 p = motion.position;
    for (int i = 1; i <= 30; ++i) {
        Impl::approachStart(b, p, d.start(), d.route->ladder().yaw, settings, 1.f / 30.f);
        p = p + Vector3(b.velocity.x, 0.f, b.velocity.z) * (1.f / 30.f);
        if (i % 3 == 0) motion.ahead.push_back({static_cast<float>(i) / 30.f, p, b.yaw});
    }
    return true;
}
