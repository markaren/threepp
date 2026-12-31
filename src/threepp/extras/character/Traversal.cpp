#include "Traversal.hpp"

#include "WalkTo.hpp"

#include <utility>

using namespace threepp;
using namespace threepp::character;

namespace {

    Vector3 ahead(float yaw) { return {std::sin(yaw), 0.f, std::cos(yaw)}; }

    Vector3 wish(const CharacterController::Input& input) {
        const Vector3 f = ahead(input.viewYaw);
        const Vector3 w(input.forward * f.x + input.strafe * f.z, 0.f, input.forward * f.z - input.strafe * f.x);
        return w.length() > 1.f ? normalized(w) : w;
    }

}// namespace

void Traversal::reset() {

    route_ = nullptr;
    aim_ = std::nullopt;
}

// `way` is where it is looked for; what comes back says the way over it.
std::optional<Traversal::Obstacle> Traversal::find(const Body& body, const Vector3& position, const Settings& settings, const Vector3& way, float reach,
                                                   const World& world) {

    const float s = settings.height / 1.78f, step = settings.stepHeight + 0.05f * s;

    // --- looked at from above, but from under a ceiling
    float top = (ObstacleRoute::kClimb + 0.10f) * s;
    if (const auto roof = world.hit(position + Vector3(0.f, 0.8f * settings.height, 0.f), {0.f, 1.f, 0.f}, top)) top = std::min(top, 0.8f * settings.height + *roof - 0.02f);
    const auto height = [&](const Vector3& at) {// over the feet
        const auto hit = world.below({at.x, position.y + top, at.z}, top + 1.5f * s);
        return hit ? hit->point.y - position.y : -1e3f;
    };
    // The near side of what is there, from a line that begins at `from`.
    const auto side = [&](const Vector3& from, float least, float most) -> std::optional<float> {
        // something higher than that is a wall, and the end of it
        if (const auto wall = world.hit({from.x, position.y + top - 0.02f, from.z}, way, most)) most = std::min(most, *wall - 0.02f);
        float last = least;
        for (float d = least; d <= most; d += 0.03f * s) {
            if (height(from + way * d) > step) {
                float lo = last, hi = d;
                for (int n = 0; n < 6; ++n) {
                    const float mid = 0.5f * (lo + hi);
                    (height(from + way * mid) > step ? hi : lo) = mid;
                }
                // stairs and slopes are walked up
                return height(from + way * (hi + 0.01f * s)) - height(from + way * std::max(lo - 0.02f * s, 0.f)) > 0.35f * s ? std::optional(hi) : std::nullopt;
            }
            last = d;
        }
        return std::nullopt;
    };
    const auto found = side(position, 0.10f * s, reach);
    if (!found) return std::nullopt;

    // --- how it runs across the way
    const Vector3 left(way.z, 0.f, -way.x);
    const float apart = 0.22f * s;
    const auto a = side(position + left * apart, std::max(*found - 0.35f * s, 0.f), *found + 0.35f * s);
    const auto b = side(position - left * apart, std::max(*found - 0.35f * s, 0.f), *found + 0.35f * s);
    Vector3 across = way;
    if (a && b) {
        const Vector3 along = left * (2.f * apart) + way * (*a - *b);
        across = normalized(Vector3(-along.z, 0.f, along.x));
        if (across.dot(way) < 0.f) across = across * -1.f;
    }
    if (across.dot(way) < 0.64f) return std::nullopt;

    float high = -1e3f, back = -1.f;
    for (float d = 0.005f * s; d <= 0.10f * s; d += 0.0125f * s) high = std::max(high, height(position + way * (*found + d)));
    for (float d = 0.02f * s; d <= 0.95f * s; d += 0.03f * s) {
        const float h = height(position + way * (*found + d));
        if (h > high + 0.12f * s && h > high * 1.12f) break;// something else stands on it
        if (h < high - 0.30f * s) {
            back = d;
            break;
        }
    }

    Obstacle o;
    o.start = position;
    const Vector3 edge = position + way * *found;
    const auto look = [&](const Vector3& go, float thick) {
        o.yaw = std::atan2(go.x, go.z);
        o.speed = std::max(0.f, body.velocity.x * go.x + body.velocity.z * go.z);
        o.front = (edge - position).dot(across) / go.dot(across);
        o.thick = thick * way.dot(across) / go.dot(across);
        o.height = high;
    };

    // --- over it
    if (back > 0.f && back <= 0.50f * s && high >= ObstacleRoute::kLowest * s && high <= ObstacleRoute::kVault * s) {
        o.kind = Kind::Vault;
        // a little askew is no matter, as long as the hand still comes down on it
        const float askew = std::acos(std::clamp(across.dot(way), -1.f, 1.f));
        const float most = std::min(25.f * kDeg, std::atan((0.5f * back + 0.02f * s) / (ObstacleRoute::kHold * s)));
        const Vector3 go = askew <= most ? way : normalized(mix(across, way, most / askew));
        look(go, back);
        const Vector3 to(go.z, 0.f, -go.x);
        const float middle = o.front + 0.5f * o.thick;
        bool holds = false;
        for (int i = 0; i < 2; ++i) {
            const Vector3 at = position + go * middle + to * ((i == 0 ? 1.f : -1.f) * ObstacleRoute::kHold * s) + Vector3(0.f, high + 0.35f * s, 0.f);
            for (const float by : {0.f, 0.02f, -0.02f, 0.05f, -0.05f}) {// it may be a rail no thicker than a thumb, and not quite straight
                const auto hit = world.below(at + across * (by * s), 0.50f * s);
                if (!hit || std::abs(hit->point.y - position.y - high) > 0.12f * s) continue;
                o.hold[i] = hit->point.y - position.y;
                holds = true;
                break;
            }
        }
        const Vector3 there = position + go * (o.front + o.thick + 0.62f * s);
        auto deep = world.room(there + Vector3(0.f, 0.05f * s, 0.f));
        if (!deep) {// further down than one steps
            if (const auto hit = world.below(there + Vector3(0.f, 0.3f * s, 0.f), 1.35f * s)) deep = hit->point;
        }
        if (holds && deep && world.free(position + go * middle + Vector3(0.f, high + 0.52f * s, 0.f), 0.24f * s) &&
            world.free(*deep + Vector3(0.f, 0.95f * s, 0.f), 0.24f * s)) {
            o.beyond = deep->y - position.y;
            if (o.beyond > -1.05f * s && o.beyond < 0.38f * s) return o;
        }
    }

    // --- up onto it
    if ((back < 0.f || back >= 0.42f * s) && high <= ObstacleRoute::kClimb * s) {
        o.kind = Kind::Climb;
        o.hold = {high, high};
        look(across, back < 0.f ? 0.95f * s : back);
        const Vector3 stand = position + across * (o.front + 0.30f * s) + Vector3(0.f, high, 0.f);
        const auto up = world.room(stand);
        if (up && a && b && std::abs(up->y - stand.y) < 0.12f * s && world.free(position + across * (o.front - 0.10f * s) + Vector3(0.f, high + 0.50f * s, 0.f), 0.22f * s)) {
            o.beyond = high;
            return o;
        }
    }
    return std::nullopt;
}

bool Traversal::begin(Body& body, const Vector3& position, const Obstacle& obstacle, const Settings& settings, const World& world) {

    const float s = settings.height / 1.78f;
    auto route = std::make_shared<ObstacleRoute>(obstacle, s);
    if (obstacle.kind == Kind::Vault) {// where it really comes down
        const Vector3 end = route->place(route->length());
        const auto ground = world.below({end.x, position.y + obstacle.beyond + 0.45f * s, end.z}, 0.95f * s);
        if (!ground) return false;
        Obstacle o = obstacle;
        o.beyond = ground->point.y - position.y;
        route = std::make_shared<ObstacleRoute>(o, s);
    }
    route_ = std::move(route);
    along_ = 0.f;
    offYaw_ = {wrapPi(body.yaw - obstacle.yaw), body.turning};
    aim_ = std::nullopt;
    return true;
}

// If there is room for it all the way, on ground that is even enough.
bool Traversal::tumble(Body& body, const Vector3& position, const Vector3& way, const Settings& settings, const World& world) {

    const float s = settings.height / 1.78f;
    Obstacle o;
    o.kind = Kind::Roll;
    o.start = position;
    o.yaw = std::atan2(way.x, way.z);
    o.speed = std::clamp(body.velocity.x * way.x + body.velocity.z * way.z, 0.f, 5.f * s);
    const auto level = ObstacleRoute(o, s);
    const Vector3 end = level.place(level.length());
    const float far = std::hypot(end.x - position.x, end.z - position.z);
    const auto ground = [&](float d) -> std::optional<float> {
        const auto hit = world.below(position + way * d + Vector3(0.f, 0.7f * s, 0.f), 1.6f * s);
        return hit ? std::optional(hit->point.y - position.y) : std::nullopt;
    };
    const auto last = ground(far);
    if (!last || std::abs(*last) > 0.30f * far) return false;
    for (float d = 0.f; d <= far + 0.2f * s; d += 0.2f * s) {
        const auto h = ground(d);
        const float even = *last * std::min(d / far, 1.f);
        if (!h || std::abs(*h - even) > 0.12f * s) return false;
        for (const float up : {0.42f, 0.75f}) {
            if (!world.free(position + way * d + Vector3(0.f, even + up * s, 0.f), 0.24f * s)) return false;
        }
    }
    o.beyond = *last;
    return begin(body, position, o, settings, world);
}

Traversal::Step Traversal::update(Body& body, Vector3& position, const Settings& settings, const Input& input, bool jump, bool roll, float dt, const World& world) {

    const float s = settings.height / 1.78f;
    if (route_) {
        along_ += dt;
        const bool ends = along_ >= route_->length();
        const float t = std::min(along_, route_->length());
        offYaw_.step(0.f, 11.f, dt);
        const Vector3 was = position;
        position = route_->place(t);
        const Vector3 go = position - was;
        const float yaw = wrapPi(route_->obstacle().yaw + offYaw_.value);
        body.turning = wrapPi(yaw - body.yaw) / dt;
        body.yaw = yaw;
        body.velocity = go * (1.f / dt);
        body.grounded = true;
        body.crouched = false;
        body.climb = 0.f;
        if (ends) {
            const float d = 0.02f, speed = (route_->place(t) - route_->place(t - d)).dot(ahead(route_->obstacle().yaw)) / d;
            body.velocity = ahead(route_->obstacle().yaw) * speed;
            body.turning = 0.f;
            route_ = nullptr;
        }
        return Step::Over;
    }

    const Vector3 wanted = wish(input);
    if (roll && body.grounded && !aim_) {
        const Vector3 way = wanted.length() > 0.2f ? normalized(wanted) : ahead(body.yaw);
        if (way.dot(ahead(body.yaw)) > 0.5f && tumble(body, position, way, settings, world)) return update(body, position, settings, input, false, false, dt, world);
    }
    if (jump && body.grounded && !body.crouched) {
        // where it goes, or looks if it stands
        const Vector3 way = wanted.length() > 0.2f ? normalized(wanted) : ahead(body.yaw);
        if (way.dot(ahead(body.yaw)) > 0.5f) {
            const float speed = std::hypot(body.velocity.x, body.velocity.z);
            const float reach = ObstacleRoute::runUp(speed, s) + 0.35f * s + 0.45f * speed;
            if (const auto o = find(body, position, settings, way, reach, world); o && (o->kind == Kind::Vault || o->front < 0.85f * s + 0.40f * speed)) {
                const Vector3 go = ahead(o->yaw);
                aim_ = {o->kind == Kind::Vault, position + go * (o->kind == Kind::Vault ? o->front : o->front - ObstacleRoute::kStand * s), o->yaw};
                tries_ = 0.f;
            }
        }
    }
    if (!aim_) return Step::Free;

    tries_ += dt;
    const Vector3 go = ahead(aim_->yaw);
    if (tries_ > 1.3f || !body.grounded || input.crouch || wanted.dot(go) < -0.3f) {
        aim_ = std::nullopt;
        return Step::Free;
    }
    const float left = (aim_->place - position).dot(go), speed = body.velocity.dot(go);
    const float off = std::abs(wrapPi(body.yaw - aim_->yaw));
    if (aim_->vault ? left <= ObstacleRoute::runUp(speed, s) && off < 35.f * kDeg
                    : std::hypot(aim_->place.x - position.x, aim_->place.z - position.z) < 0.14f * s && off < 14.f * kDeg) {
        const auto o = find(body, position, settings, go, std::max(left, 0.f) + 0.9f * s, world);
        const bool same = o && (o->kind == Kind::Vault) == aim_->vault && begin(body, position, *o, settings, world);
        aim_ = std::nullopt;
        return same ? update(body, position, settings, input, false, false, dt, world) : Step::Free;
    }
    if (aim_->vault) {
        Input on = input;
        on.forward = 1.f;
        on.strafe = 0.f;
        on.viewYaw = aim_->yaw;
        CharacterController::steer(body, settings, on, dt);
    } else {
        walkTo(body, position, aim_->place, aim_->yaw, settings, dt);
    }
    return Step::Approach;
}

bool Traversal::describe(HumanoidAnimator::Motion& motion, const Body& body, const Settings& settings) const {

    if (route_) {
        motion.over = route_;
        motion.passed = along_;
        return true;
    }
    if (!aim_ || aim_->vault || !body.grounded) return false;
    Body b = body;
    Vector3 p = motion.position;
    for (int i = 1; i <= 30; ++i) {
        walkTo(b, p, aim_->place, aim_->yaw, settings, 1.f / 30.f);
        p = p + Vector3(b.velocity.x, 0.f, b.velocity.z) * (1.f / 30.f);
        if (i % 3 == 0) motion.ahead.push_back({static_cast<float>(i) / 30.f, p, b.yaw});
    }
    return true;
}
