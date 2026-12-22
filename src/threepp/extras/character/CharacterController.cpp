#include "threepp/extras/character/CharacterController.hpp"

#include "LadderRoute.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/utils/BVH.hpp"

#include <vector>

using namespace threepp;
using namespace threepp::character;

namespace {

    struct Collider {
        const Object3D* source = nullptr;
        BVH triangles;
        Box3 bounds;
    };

    void appendTriangles(const BufferGeometry& geometry, const Matrix4& world, std::vector<float>& out) {

        const auto* position = geometry.getAttribute<float>("position");
        if (!position) return;
        const auto* index = geometry.getIndex();
        const auto total = static_cast<int>(index ? index->count() : position->count());
        const int first = std::max(0, geometry.drawRange.start);
        const int last = geometry.drawRange.count < 0 || geometry.drawRange.count > total - first ? total : first + geometry.drawRange.count;
        for (int i = first; i + 2 < last; i += 3) {
            for (int k = 0; k < 3; ++k) {
                const auto v = index ? index->getX(i + k) : static_cast<unsigned int>(i + k);
                Vector3 p(position->getX(v), position->getY(v), position->getZ(v));
                p.applyMatrix4(world);
                out.insert(out.end(), {p.x, p.y, p.z});
            }
        }
    }

}// namespace

struct CharacterController::Impl {

    std::vector<std::unique_ptr<Collider>> colliders;

    Vector3 position;
    Vector3 velocity;
    float yaw = 0.f;
    float turning = 0.f;
    float climb = 0.f;
    bool grounded = false;
    bool crouched = false;
    bool jumpHeld = false;
    Input input;// the last one, for the path ahead
    float sinceGround = 1.f; // seconds
    float sincePressed = 1.f;// seconds since jump was pressed
    Vector3 slope{0.f, 1.f, 0.f};

    Climber climber;

    [[nodiscard]] std::optional<BVH::RayHit> raycast(const Ray& ray, float distance) const {

        std::optional<BVH::RayHit> best;
        for (const auto& c : colliders) {
            const auto hit = c->triangles.raycast(ray, best ? best->distance : distance);
            if (hit && (!best || hit->distance < best->distance)) best = hit;
        }
        return best;
    }

    [[nodiscard]] std::optional<HumanoidAnimator::Ground> below(const Vector3& from, float distance) const {

        const auto hit = raycast(Ray(from, {0.f, -1.f, 0.f}), distance);
        if (!hit) return std::nullopt;
        return HumanoidAnimator::Ground{hit->point, hit->normal};
    }

    // The ground on both sides of a gap that `at` is over, such as the one between two planks: the lower of
    // the two, where both are over `height`. Nothing where it is no gap but an edge.
    [[nodiscard]] std::optional<HumanoidAnimator::Ground> bridge(const Vector3& at, float half, float up, float reach,
                                                                 float height, float walkable) const {

        std::optional<HumanoidAnimator::Ground> best;
        for (int k = 0; k < 4; ++k) {
            const float a = math::PI * static_cast<float>(k) / 4.f;
            const Vector3 out = Vector3(std::cos(a), 0.f, std::sin(a)) * half;
            const auto one = below(at + out + Vector3(0.f, up, 0.f), reach);
            if (!one || one->point.y < height || one->normal.y < walkable) continue;
            const auto two = below(at - out + Vector3(0.f, up, 0.f), reach);
            if (!two || two->point.y < height || two->normal.y < walkable) continue;
            const auto& lower = one->point.y < two->point.y ? one : two;
            if (!best || lower->point.y > best->point.y) best = lower;
        }
        return best;
    }

    // Moves a ball out of everything it touches; `contact` is told the direction of every push.
    template<class F>
    bool pushOut(Vector3& centre, float radius, F&& contact) const {

        bool touched = false;
        for (int n = 0; n < 4; ++n) {
            float depth = 0.f;
            Vector3 normal;
            for (const auto& c : colliders) {
                if (c->bounds.distanceToPoint(centre) > radius) continue;
                const auto hit = c->triangles.closestPoint(centre, radius);
                if (!hit || radius - hit->distance <= depth) continue;
                depth = radius - hit->distance;
                normal = normalized(centre - hit->point, {0.f, 1.f, 0.f});
            }
            if (depth <= 1e-4f) break;
            touched = true;
            centre = centre + normal * depth;
            contact(normal);
        }
        return touched;
    }
};

CharacterController::CharacterController(): CharacterController(Settings{}) {}

CharacterController::CharacterController(const Settings& settings)
    : settings(settings), pimpl_(std::make_unique<Impl>()) {}

CharacterController::~CharacterController() = default;

void CharacterController::addCollider(Object3D& object, bool recursive) {

    object.updateWorldMatrix(true, recursive);
    std::vector<float> points;
    const auto take = [&](Mesh& mesh) {
        const auto geometry = mesh.geometry();
        if (!geometry || mesh.as<SkinnedMesh>()) return;
        if (auto* instanced = mesh.as<InstancedMesh>()) {
            for (std::size_t i = 0; i < instanced->count(); ++i) {
                Matrix4 m;
                instanced->getMatrixAt(i, m);
                m.premultiply(*mesh.matrixWorld);
                appendTriangles(*geometry, m, points);
            }
        } else {
            appendTriangles(*geometry, *mesh.matrixWorld, points);
        }
    };
    if (recursive) object.traverseType<Mesh>(take);
    else if (auto* mesh = object.as<Mesh>()) take(*mesh);
    if (points.empty()) return;
    auto collider = std::make_unique<Collider>();
    collider->source = &object;
    collider->triangles.build(points);
    collider->bounds = collider->triangles.boundingBox();
    pimpl_->colliders.push_back(std::move(collider));
}

void CharacterController::removeCollider(const Object3D& object) {

    std::erase_if(pimpl_->colliders, [&](const auto& c) { return c->source == &object; });
}

bool CharacterController::addLadder(const Climbable& ladder) { return pimpl_->climber.add(ladder, settings); }

bool CharacterController::addLadder(industrial::Ladder& ladder) {

    ladder.updateWorldMatrix(true, false);
    return pimpl_->climber.add(Climbable::of(ladder, *ladder.matrixWorld), settings, &ladder);
}

void CharacterController::removeLadder(const industrial::Ladder& ladder) { pimpl_->climber.remove(ladder); }

void CharacterController::teleport(const Vector3& position, float yaw) {

    auto& d = *pimpl_;
    d.climber.reset();
    d.position = position;
    d.velocity.set(0.f, 0.f, 0.f);
    d.yaw = wrapPi(yaw);
    d.turning = 0.f;
    d.climb = 0.f;
    d.grounded = false;
    d.sinceGround = 1.f;
    if (const auto ground = d.below(position + Vector3(0.f, settings.stepHeight, 0.f), 2.f * settings.stepHeight)) {
        d.position.y = ground->point.y;
        d.grounded = true;
        d.sinceGround = 0.f;
    }
}

void CharacterController::Body::measureClimb(const Vector3& moved, float dt, float ahead) {

    const float run = std::hypot(moved.x, moved.z);
    float now = grounded && run > 0.2f * dt ? std::clamp(moved.y / run, -3.f, 3.f) : 0.f;
    if (grounded && std::abs(ahead) > std::abs(now)) now = ahead;
    climb += (now - climb) * approach(std::abs(now) > std::abs(climb) ? 8.f : 4.5f, dt);
}

void CharacterController::steer(Body& d, const Settings& settings, const Input& input, float dt) {

    if (dt <= 0.f) return;

    // --- where the input wants to go
    const float sy = std::sin(input.viewYaw), cy = std::cos(input.viewYaw);
    Vector3 wish(input.forward * sy + input.strafe * cy, 0.f, input.forward * cy - input.strafe * sy);
    if (wish.length() > 1.f) wish.normalize();

    // --- turning
    const float moving = wish.length();
    const Vector3 flat(d.velocity.x, 0.f, d.velocity.z);
    const float speed = flat.length();
    // How fast it goes, as a share of a run: what momentum has a hold on.
    const float momentum = std::clamp(settings.momentum, 0.f, 1.f);
    const float weight = momentum *
                         smooth(0.8f * settings.walkSpeed, std::max(settings.runSpeed, settings.walkSpeed + 0.1f), speed);
    float aim = d.yaw;
    if (settings.facing == Facing::View) {
        aim = input.viewYaw;
    } else if (moving > 0.05f) {
        // at speed the body faces where it is going, not yet where it wants to go
        const Vector3 facing = mix(wish * (1.f / moving), flat * (1.f / std::max(speed, 1e-4f)), 0.85f * std::sqrt(weight));
        aim = std::atan2(facing.x, facing.z);
    }
    const float off = wrapPi(aim - d.yaw);
    // On the spot no faster than the feet can step round.
    const float fastest = settings.turnSpeed * mix(1.f, mix(0.50f, 0.72f, smooth(0.1f, 0.9f, speed)), momentum);
    const float rate = std::clamp(off * 12.f, -fastest, fastest);
    d.turning += (rate - d.turning) * approach(22.f, dt);
    const float turn = std::abs(d.turning * dt) > std::abs(off) ? off : d.turning * dt;
    d.yaw = wrapPi(d.yaw + turn);

    // --- speed
    float top = d.crouched ? settings.crouchSpeed : (input.run ? settings.runSpeed : settings.walkSpeed);
    if (settings.facing == Facing::Movement) {
        if (moving > 0.05f) {// slow while it turns round
            const float ahead = (wish.x * std::sin(d.yaw) + wish.z * std::cos(d.yaw)) / moving;
            top *= mix(0.25f, 1.f, smooth(-0.6f, 0.7f, ahead));
        }
    } else if (moving > 0.05f) {
        const float ahead = (wish.x * std::sin(d.yaw) + wish.z * std::cos(d.yaw)) / moving;
        top *= mix(0.62f, 1.f, smooth(-0.2f, 0.7f, ahead));// slower sideways and backwards
    }
    top *= 1.f - std::clamp(settings.climbSlowdown, 0.f, 0.9f) * smooth(0.12f, 0.55f, std::abs(d.climb));
    const Vector3 target = wish * top;
    Vector3 change(target.x - d.velocity.x, 0.f, target.z - d.velocity.z);
    // eased over the last stretch, so that the speed settles instead of stopping dead
    change = change * approach(mix(14.f, 8.f, momentum), dt);
    const float air = d.grounded ? 1.f : settings.airControl;
    // Along the way: the push fades as the speed builds up, the brakes take a few steps.
    const Vector3 way = speed > 0.05f ? flat * (1.f / speed) : normalized(wish, {0.f, 0.f, 1.f});
    float along = change.dot(way);
    const float fading = mix(0.50f, 0.20f, clamp01(speed / std::max(settings.runSpeed, 0.1f)));
    along = std::clamp(along, -settings.braking * mix(1.f, 0.40f, momentum) * air * dt,
                       settings.acceleration * mix(1.f, fading, momentum) * air * dt);
    // Across it: what the feet can hold in a bend.
    Vector3 across = change - way * change.dot(way);
    const float grip = settings.acceleration * mix(1.f, 0.62f, weight) * air * dt;
    if (across.length() > grip) across = across * (grip / across.length());
    d.velocity.x += way.x * along + across.x;
    d.velocity.z += way.z * along + across.z;
    if (moving < 0.05f && std::hypot(d.velocity.x, d.velocity.z) < 0.04f) d.velocity.x = d.velocity.z = 0.f;
}

std::vector<HumanoidAnimator::Motion::Ahead> CharacterController::foresee(Body body, const Settings& settings, const Input& input,
                                                                           const Vector3& position) {

    constexpr int kSamples = 10, kParts = 3;
    constexpr float dt = 0.1f / kParts;
    std::vector<HumanoidAnimator::Motion::Ahead> out;
    out.reserve(kSamples);
    Vector3 p = position;
    for (int i = 1; i <= kSamples; ++i) {
        for (int k = 0; k < kParts; ++k) {
            steer(body, settings, input, dt);
            p.x += body.velocity.x * dt;
            p.z += body.velocity.z * dt;
        }
        out.push_back({0.1f * static_cast<float>(i), p, body.yaw});
    }
    return out;
}

void CharacterController::update(float dt, const Input& input) {

    auto& d = *pimpl_;
    dt = std::clamp(dt, 0.f, 0.1f);
    if (dt <= 0.f) return;
    d.input = input;

    Body body{d.velocity, d.yaw, d.turning, d.climb, d.grounded, d.crouched};
    const auto takeOver = [&] {
        d.velocity = body.velocity;
        d.yaw = body.yaw;
        d.turning = body.turning;
    };
    const auto way = d.climber.update(body, d.position, settings, input, dt);
    if (way == Climber::Step::Climb) {
        takeOver();
        d.climb = body.climb;
        d.grounded = true;
        d.crouched = false;
        d.sinceGround = 0.f;
        d.jumpHeld = input.jump;
        return;
    }
    if (way == Climber::Step::LetGo) {
        d.grounded = false;
        d.jumpHeld = true;
        d.sinceGround = d.sincePressed = 1.f;
    }

    // --- crouching; standing up again needs the room
    if (input.crouch) {
        d.crouched = true;
    } else if (d.crouched) {
        Vector3 head = d.position + Vector3(0.f, settings.height - settings.radius, 0.f);
        if (!d.pushOut(head, settings.radius * 0.9f, [](const Vector3&) {})) d.crouched = false;
    }

    body.crouched = d.crouched;
    if (way != Climber::Step::Approach) steer(body, settings, input, dt);
    takeOver();

    // --- jumping: a press shortly before the landing counts, and so does one just past an edge
    if (input.jump && !d.jumpHeld) d.sincePressed = 0.f;
    else d.sincePressed += dt;
    d.jumpHeld = input.jump;
    if (d.sincePressed < 0.12f && d.sinceGround < 0.10f && !d.crouched) {
        d.velocity.y = std::sqrt(2.f * settings.gravity * std::max(settings.jumpHeight, 0.f));
        d.grounded = false;
        d.sinceGround = 1.f;
        d.sincePressed = 1.f;
    }

    // --- moving, in steps no longer than a ball can notice a wall in
    const float radius = settings.radius;
    const float tall = std::max(d.crouched ? settings.crouchedHeight : settings.height, 2.f * radius + settings.stepHeight + 0.02f);
    const float low = settings.stepHeight + radius, high = tall - radius;
    if (!d.grounded) d.velocity.y -= settings.gravity * dt;
    const Vector3 start = d.position;
    const int steps = std::clamp(static_cast<int>(std::ceil(d.velocity.length() * dt / (0.4f * radius))), 1, 24);
    const float h = dt / static_cast<float>(steps);
    const float walkable = std::cos(std::clamp(settings.slopeLimit, 0.f, 1.5f));
    for (int n = 0; n < steps; ++n) {
        d.position = d.position + Vector3(d.velocity.x, d.grounded ? 0.f : d.velocity.y, d.velocity.z) * h;

        // The body above the step height is a column of balls; what is lower is for the feet.
        const int balls = 1 + static_cast<int>(std::ceil((high - low) / (1.2f * radius)));
        for (int b = 0; b < balls; ++b) {
            const float up = balls == 1 ? low : low + (high - low) * static_cast<float>(b) / static_cast<float>(balls - 1);
            Vector3 centre = d.position + Vector3(0.f, up, 0.f);
            const Vector3 before = centre;
            d.pushOut(centre, radius, [&](const Vector3& normal) {
                if (normal.y < -0.5f) {// the head meets a ceiling
                    d.velocity.y = std::min(d.velocity.y, 0.f);
                    return;
                }
                const Vector3 wall = normalized({normal.x, 0.f, normal.z}, {0.f, 0.f, 0.f});
                const float into = d.velocity.x * wall.x + d.velocity.z * wall.z;
                if (into < 0.f) {
                    d.velocity.x -= wall.x * into;
                    d.velocity.z -= wall.z * into;
                }
            });
            const Vector3 push = centre - before;
            d.position.x += push.x;
            d.position.z += push.z;
            if (push.y < 0.f && !d.grounded) d.position.y += push.y;
        }

        // The ground: straight below, or under the rim when it stands over an edge.
        const bool rising = !d.grounded && d.velocity.y > 0.f;
        std::optional<HumanoidAnimator::Ground> ground;
        if (!rising) {
            const float reach = d.grounded ? 2.f * settings.stepHeight + 0.02f : settings.stepHeight + std::max(0.f, -d.velocity.y * h) + 0.02f;
            for (int k = 0; k < 9; ++k) {
                const float a = math::TWO_PI * static_cast<float>(k - 1) / 8.f;
                const Vector3 out = k == 0 ? Vector3() : Vector3(std::cos(a), 0.f, std::sin(a)) * (0.5f * radius);
                auto hit = d.below(d.position + out + Vector3(0.f, settings.stepHeight, 0.f), reach);
                if (k == 0 && d.grounded && (!hit || hit->point.y < d.position.y - 0.02f)) {
                    // a ray falls through a gap that a foot does not: open treads, the planks of a pier
                    const float height = hit ? hit->point.y + 0.02f : d.position.y - settings.stepHeight;
                    if (const auto sides = d.bridge(d.position, 0.2f * radius, settings.stepHeight, reach, height, walkable)) hit = sides;
                }
                if (!hit) continue;
                if (k == 0) {
                    ground = hit;
                    if (hit->normal.y >= walkable) break;
                } else if (hit->normal.y >= walkable && (!ground || ground->normal.y < walkable || hit->point.y > ground->point.y)) {
                    ground = hit;
                }
            }
        }
        if (ground && ground->normal.y >= walkable) {
            d.position.y = ground->point.y;
            d.velocity.y = 0.f;
            d.grounded = true;
            d.slope = ground->normal;
        } else {
            if (ground && d.position.y <= ground->point.y + 0.02f) {// too steep: down it goes
                d.position.y = std::max(d.position.y, ground->point.y);
                const Vector3 down = orthogonal({0.f, -1.f, 0.f}, ground->normal, {0.f, -1.f, 0.f});
                const float along = std::max(d.velocity.dot(down), 0.f) + settings.gravity * (1.f - ground->normal.y) * h;
                d.velocity = down * along;
            }
            d.grounded = false;
        }
    }
    d.sinceGround = d.grounded ? 0.f : d.sinceGround + dt;
    body.climb = d.climb;
    body.grounded = d.grounded;
    float ahead = 0.f;
    if (const float v = std::hypot(d.velocity.x, d.velocity.z); d.grounded && v > 0.3f) {
        constexpr float far = 0.8f;
        const Vector3 at = d.position + Vector3(d.velocity.x, 0.f, d.velocity.z) * (far / v);
        if (const auto hit = d.below(at + Vector3(0.f, far, 0.f), 2.f * far)) ahead = (hit->point.y - d.position.y) / far;
    }
    body.measureClimb(d.position - start, dt, ahead);
    d.climb = body.climb;
}

const Vector3& CharacterController::position() const { return pimpl_->position; }

const Vector3& CharacterController::velocity() const { return pimpl_->velocity; }

float CharacterController::yaw() const { return pimpl_->yaw; }

bool CharacterController::grounded() const { return pimpl_->grounded; }

bool CharacterController::crouched() const { return pimpl_->crouched; }

bool CharacterController::climbing() const { return pimpl_->climber.climbing(); }

HumanoidAnimator::Motion CharacterController::motion() const {

    const auto& d = *pimpl_;
    HumanoidAnimator::Motion out{d.position, d.yaw, d.velocity, d.grounded, d.crouched ? 1.f : 0.f, {}, nullptr, 0.f};
    const Body body{d.velocity, d.yaw, d.turning, d.climb, d.grounded, d.crouched};
    if (d.climber.describe(out, body, settings) || !d.grounded) return out;
    out.ahead = foresee(body, settings, d.input, d.position);
    // not through walls: past the first place the body does not fit it stays there
    const Vector3 chest(0.f, settings.stepHeight + settings.radius + 0.05f, 0.f);
    Vector3 push;
    bool stopped = false;
    for (std::size_t i = 0; i < out.ahead.size(); ++i) {
        auto& a = out.ahead[i];
        if (stopped) {
            a.position = out.ahead[i - 1].position;
            continue;
        }
        Vector3 centre = a.position + chest;
        if (d.pushOut(centre, 0.95f * settings.radius, [](const Vector3&) {})) {
            a.position.x = centre.x;
            a.position.z = centre.z;
            stopped = std::hypot(centre.x - a.position.x, centre.z - a.position.z) > 0.f || i == 0 ||
                      a.position.distanceTo(out.ahead[i - 1].position) < 0.03f;
        }
    }
    return out;
}

HumanoidAnimator::GroundProbe CharacterController::groundProbe() const {

    return [this](const Vector3& from, float distance) { return pimpl_->below(from, distance); };
}

float CharacterController::clearance(const Vector3& a, const Vector3& b, float margin) const {

    const Vector3 way = b - a;
    const float length = way.length();
    if (length < 1e-5f) return 1.f;
    const auto hit = pimpl_->raycast(Ray(a, way * (1.f / length)), length + margin);
    return hit ? clamp01((hit->distance - margin) / length) : 1.f;
}

void CharacterController::place(Object3D& node) const {

    const auto& d = *pimpl_;
    Vector3 p = d.position;
    Quat q = Quat::aboutY(d.yaw);
    if (node.parent) {
        node.parent->updateWorldMatrix(true, false);
        Matrix4 inverse(*node.parent->matrixWorld);
        inverse.invert();
        p.applyMatrix4(inverse);
        Vector3 t, s;
        Quaternion r;
        Matrix4(*node.parent->matrixWorld).decompose(t, r, s);
        q = Quat::from(r).normalized().inverse() * q;
    }
    node.position.copy(p);
    node.quaternion.set(q.x, q.y, q.z, q.w);
}
