#include "threepp/extras/character/CharacterController.hpp"

#include "Boarding.hpp"
#include "LadderRoute.hpp"
#include "Lying.hpp"
#include "Traversal.hpp"
#include "WalkTo.hpp"

#include "../core/TriangleColliders.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/extras/industrial/Ladder.hpp"

#include <algorithm>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::character;

namespace {

    // To a place without turning, on hands and knees.
    void creepTo(CharacterController::Body& b, const Vector3& position, const Vector3& place, const CharacterController::Settings& settings, float dt) {

        const Vector3 to(place.x - position.x, 0.f, place.z - position.z);
        const float far = to.length(), pull = approach(10.f, dt);
        const Vector3 target = to * (std::min(settings.crawlSpeed, 5.f * far) / std::max(far, 1e-5f));
        b.velocity.x += (target.x - b.velocity.x) * pull;
        b.velocity.z += (target.z - b.velocity.z) * pull;
        b.turning *= 1.f - approach(22.f, dt);
    }

}// namespace

struct CharacterController::Impl {

    TriangleColliders colliders;

    Vector3 position;
    Vector3 velocity;
    float yaw = 0.f;
    float turning = 0.f;
    float round = 0.f;// see Body
    float climb = 0.f;
    bool grounded = false;
    bool crouched = false;
    bool jumpHeld = false;
    Input input;// the last one, for the path ahead
    Bend bend;  // ... and how it turns
    float sinceGround = 1.f; // seconds
    float standsFor = 0.f;   // ... since it came down
    float sincePressed = 1.f;// seconds since jump was pressed
    Vector3 slope{0.f, 1.f, 0.f};

    Climber climber;
    Boarding boarding;
    Traversal traversal;
    float low = 0.f; // 0 on its feet, 1 on hands and knees
    float flat = 0.f;// ... and from there to flat on the ground
    // rolling over sideways, to the left: how far, how fast; radians
    float rolled = 0.f, spin = 0.f;
    int against = 0;// the side on which something stopped it, for as long as it is still wanted there
    bool rollHeld = false;

    // Where it goes to get down or up, if it has not the room for that where it is.
    enum class Posture { Upright,
                         Kneeling,
                         Flat };
    struct Seeking {
        Posture posture = Posture::Upright;
        std::optional<Vector3> place;
        bool settled = false;// it has stopped, and goes there
        float tries = 0.f;
        std::optional<Vector3> refused;// there was no such place from here
    };
    std::optional<Seeking> seeks;

    void upright() {
        low = flat = rolled = spin = 0.f;
        against = 0;
        seeks = std::nullopt;
    }

    // Rise over run of the ground just ahead.
    [[nodiscard]] float climbs(const Vector3& place, const Vector3& speed) const {

        constexpr float far = 0.8f;
        const float v = std::hypot(speed.x, speed.z);
        if (v < 0.3f) return 0.f;
        const auto hit = below(place + Vector3(speed.x, 0.f, speed.z) * (far / v) + Vector3(0.f, far, 0.f), 2.f * far);
        return hit ? (hit->point.y - place.y) / far : 0.f;
    }

    // The body as balls, from the place it is at: a column above what it steps over, on hands and knees a row
    // from the feet to the head, and flat two of those, as wide as it is.
    struct Ball {
        Vector3 centre;
        float radius;
    };
    [[nodiscard]] std::vector<Ball> bulk(Posture posture, const Vector3& place, const Settings& settings, bool crouches = false) const {

        const float s = settings.height / 1.78f, r = settings.radius;
        const Vector3 ahead(std::sin(yaw), 0.f, std::cos(yaw)), left(ahead.z, 0.f, -ahead.x);
        std::vector<Ball> out;
        if (posture == Posture::Upright) {
            const float tall = std::max(crouches ? settings.crouchedHeight : settings.height, 2.f * r + settings.stepHeight + 0.02f);
            const float lowest = settings.stepHeight + r, highest = tall - r;
            const int n = static_cast<int>(std::ceil((highest - lowest) / (1.2f * r)));
            for (int i = 0; i <= n; ++i) out.push_back({{0.f, lowest + (highest - lowest) * static_cast<float>(i) / static_cast<float>(std::max(n, 1)), 0.f}, r});
        } else if (posture == Posture::Kneeling) {
            const float thick = 0.21f * s;
            for (int i = 0; i < 4; ++i) out.push_back({ahead * ((-0.42f + 0.265f * static_cast<float>(i)) * s) + Vector3(0.f, settings.crawlingHeight - thick - 0.01f, 0.f), thick});
        } else {
            const float thick = 0.115f * s;
            for (int i = 0; i < 7; ++i) {
                for (const float side : {0.13f, -0.13f}) out.push_back({ahead * ((-1.12f + 0.26f * static_cast<float>(i)) * s) + left * (side * s) + Vector3(0.f, thick + 0.02f * s, 0.f), thick});
            }
        }
        if (posture != Posture::Upright) {// along a slope, but not up onto what stands on the ground
            const auto climbs = [&](const Vector3& way, float far) {
                const auto at = [&](float d) { return below(place + way * d + Vector3(0.f, 0.45f * s, 0.f), 0.9f * s); };
                const auto before = at(far), here = at(0.f), behind = at(-far);
                if (!before || !here || !behind) return 0.f;
                const float a = (before->point.y - here->point.y) / far, b = (here->point.y - behind->point.y) / far;
                return a * b <= 0.f ? 0.f : std::abs(a) < std::abs(b) ? a : b;
            };
            const float up = climbs(ahead, 0.45f * s), aside = climbs(left, 0.25f * s);
            for (auto& b : out) b.centre.y += up * b.centre.dot(ahead) + aside * b.centre.dot(left);
        }
        return out;
    }

    [[nodiscard]] bool fits(Posture posture, const Vector3& place, const Settings& settings) const {

        const float s = settings.height / 1.78f;
        const auto ground = below(place + Vector3(0.f, 0.35f * s, 0.f), 0.7f * s);
        if (!ground) return false;
        bool free = true;
        const Vector3 on(place.x, ground->point.y, place.z);
        for (const auto& b : bulk(posture, on, settings)) {
            Vector3 at = on + b.centre;
            pushOut(at, posture == Posture::Upright ? 0.95f * b.radius : posture == Posture::Flat ? b.radius + 0.025f * s : b.radius,
                    [&](const Vector3& normal) { free = free && posture != Posture::Upright && normal.y > 0.5f; });
            if (!free) return false;
        }
        return true;
    }

    // The nearest place with that much room, and nothing in the way to it.
    [[nodiscard]] std::optional<Vector3> nearest(Posture posture, const Settings& settings) const {

        if (fits(posture, position, settings)) return position;
        const float s = settings.height / 1.78f, apart = 0.12f * s;
        const int most = posture == Posture::Upright ? 3 : 6;
        const Vector3 ahead(std::sin(yaw), 0.f, std::cos(yaw)), left(ahead.z, 0.f, -ahead.x);
        std::vector<std::pair<int, Vector3>> ways;
        for (int i = -most; i <= most; ++i) {
            for (int k = -most; k <= most; ++k) {
                if (const int far = i * i + k * k; far > 0 && far <= most * most) ways.emplace_back(far, (ahead * static_cast<float>(i) + left * static_cast<float>(k)) * apart);
            }
        }
        std::stable_sort(ways.begin(), ways.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [far, way] : ways) {
            bool open = true;
            const int parts = static_cast<int>(std::ceil(std::sqrt(static_cast<float>(far))));
            for (int i = 1; i <= parts && open; ++i) {
                for (const float up : {0.20f, 0.45f, 0.70f}) {
                    Vector3 at = position + way * (static_cast<float>(i) / static_cast<float>(parts)) + Vector3(0.f, up * s, 0.f);
                    pushOut(at, 0.13f * s, [&](const Vector3& normal) { open = open && normal.y > 0.5f; });
                }
            }
            if (open && fits(posture, position + way, settings)) return position + way;
        }
        return std::nullopt;
    }

    // Whether it is where it can change to that. If not it goes there, for as long as this is asked for.
    bool ready(Posture posture, const Settings& settings, float dt) {

        if (!seeks || seeks->posture != posture) seeks = Seeking{posture, std::nullopt, false, 0.f, std::nullopt};
        auto& s = *seeks;
        s.tries += dt;
        if (s.refused) {
            if (s.refused->distanceTo(position) < 0.1f && s.tries < 1.f) return false;
            s = Seeking{posture, std::nullopt, false, 0.f, std::nullopt};
        }
        const bool resting = std::hypot(velocity.x, velocity.z) < 0.15f;
        if (!s.place || (!s.settled && resting)) {
            s.settled = resting;
            s.place = nearest(posture, settings);
        }
        if (!s.place || s.tries > 3.f) {
            s = Seeking{posture, std::nullopt, false, 0.f, position};
            return false;
        }
        if (!s.settled || !resting || std::hypot(s.place->x - position.x, s.place->z - position.z) > 0.022f) return false;
        seeks = std::nullopt;
        return true;
    }
    [[nodiscard]] bool goesThere() const { return seeks && seeks->settled; }

    // One step of that.
    void goThere(Body& body, const Vector3& from, const Settings& settings, float dt) const {

        if (low > 0.f) creepTo(body, from, *seeks->place, settings, dt);
        else walkTo(body, from, *seeks->place, body.yaw, settings, dt);
    }

    // It rolls while that is wanted, and on to its front or its back. Gives back how fast it goes to its left.
    float rollOver(const Settings& settings, const Input& input, float wanted, float dt) {

        const float most = input.run ? 4.4f : 2.8f, sharp = 10.f;
        const int side = !input.lie || std::abs(wanted) < 0.3f ? 0 : wanted > 0.f ? 1 : -1;
        if (side != against) against = 0;
        float to;
        if (side != 0 && against == 0) {
            to = static_cast<float>(side) * most;
        } else {// to the next side it can rest on, and to its front if it is to get up
            const float half = input.lie ? math::PI : math::TWO_PI, n = rolled / half;
            const float rest = half * (spin > 0.3f ? std::ceil(n - 0.03f) : spin < -0.3f ? std::floor(n + 0.03f) : std::round(n)), left = rest - rolled;
            if (std::abs(left) < 0.012f && std::abs(spin) < 0.35f) {
                rolled = wrapPi(rest);
                spin = 0.f;
                return 0.f;
            }
            to = std::copysign(std::min(most, std::sqrt(1.1f * sharp * std::abs(left))), left);
        }
        const float gains = to * spin >= 0.f && std::abs(to) > std::abs(spin) ? 0.5f * sharp : sharp;// the arms have to come in first
        spin += std::clamp(to - spin, -gains * dt, gains * dt);
        rolled += spin * dt;
        return spin * Lying::height(rolled) * settings.height / 1.78f;
    }

    // The cars as things in the way, where they are now.
    struct Block {
        Vector3 centre, half;
        Quat turn;
    };
    std::vector<Block> blocks;

    void placeBlocks() {

        blocks.clear();
        const auto* open = boarding.atDoor(position);
        for (auto* car : boarding.cars()) {
            auto& node = car->car();
            node.updateWorldMatrix(true, false);
            Vector3 at, scale;
            Quaternion turned;
            Matrix4(*node.matrixWorld).decompose(at, turned, scale);
            const Quat turn = Quat::from(turned).normalized();
            const auto add = [&](const Vector3& centre, const Vector3& size, const Quat& by = {}) { blocks.push_back({at + turn * centre, size * 0.5f, turn * by}); };
            if (car != open) {
                for (const auto& box : vehicle::Buggy::colliders()) add(box.center, box.size, Quat::from(box.rotation));
                add({0.f, 1.30f, -0.10f}, {1.30f, 1.00f, 1.10f});// nobody jumps in between the tubes
            }
            for (int i = 0; i < 4; ++i) {
                const auto corner = static_cast<vehicle::Buggy::Corner>(i);
                constexpr float round = 1.8f * vehicle::Buggy::wheelRadius;
                add(node.hub(corner), {vehicle::Buggy::wheelWidth, round, round}, Quat::aboutY(node.pose().wheels[i].steer));
            }
        }
    }

    // Moves a ball out of the cars; see pushOut.
    template<class F>
    bool pushOutOfCars(Vector3& centre, float radius, F&& contact) const {

        bool touched = false;
        for (const auto& b : blocks) {
            const Vector3 p = b.turn.inverse() * (centre - b.centre);
            Vector3 q(std::clamp(p.x, -b.half.x, b.half.x), std::clamp(p.y, -b.half.y, b.half.y), std::clamp(p.z, -b.half.z, b.half.z));
            Vector3 way = p - q;
            float depth = radius - way.length();
            if (depth <= 1e-4f) continue;
            if (way.length() < 1e-5f) {// its middle is inside: out by the nearest side
                const float x = b.half.x - std::abs(p.x), z = b.half.z - std::abs(p.z);
                way = x < z ? Vector3(p.x < 0.f ? -1.f : 1.f, 0.f, 0.f) : Vector3(0.f, 0.f, p.z < 0.f ? -1.f : 1.f);
                depth = radius + std::min(x, z);
            }
            const Vector3 normal = b.turn * normalized(way);
            centre = centre + normal * depth;
            contact(normal);
            touched = true;
        }
        return touched;
    }

    // The ground at a place, if a body of this size can stand there.
    [[nodiscard]] std::optional<Vector3> room(const Vector3& place, const Settings& settings) const {

        const auto ground = below(place + Vector3(0.f, 0.6f, 0.f), 1.2f);
        if (!ground || ground->normal.y < std::cos(settings.slopeLimit)) return std::nullopt;
        for (float up = settings.stepHeight + settings.radius; up < settings.height - 0.5f * settings.radius; up += settings.radius) {
            if (const Vector3 at = ground->point + Vector3(0.f, up, 0.f); colliders.closest(at, 0.85f * settings.radius)) return std::nullopt;
        }
        return ground->point;
    }

    [[nodiscard]] Traversal::World world(const Settings& settings) const {

        return {[this](const Vector3& from, float distance) { return below(from, distance); },
                [this](const Vector3& from, const Vector3& direction, float distance) -> std::optional<float> {
                    const auto hit = colliders.raycast(Ray(from, direction), distance);
                    return hit ? std::optional(hit->distance) : std::nullopt;
                },
                [this](const Vector3& centre, float radius) {
                    Vector3 at = centre;
                    return !colliders.closest(centre, radius) && !pushOutOfCars(at, radius, [](const Vector3&) {});
                },
                [this, settings](const Vector3& place) { return room(place, settings); }};
    }

    // Whether it can stand up where it crouches or crawls.
    [[nodiscard]] bool headroom(const Settings& settings) const {

        const float from = crouched ? settings.height - settings.radius : settings.stepHeight + settings.radius + 0.1f;
        for (float up = settings.height - settings.radius; up >= from; up -= settings.radius) {
            Vector3 head = position + Vector3(0.f, up, 0.f);
            if (pushOut(head, settings.radius * 0.9f, [](const Vector3&) {})) return false;
        }
        return true;
    }

    // Aboard a car the body is wherever that is now, also after update().
    void follow() {

        if (!boarding.aboard()) return;
        Body body;
        boarding.locate(body, position);
        yaw = body.yaw;
        velocity = body.velocity;
    }

    [[nodiscard]] std::optional<HumanoidAnimator::Ground> below(const Vector3& from, float distance) const {

        const auto hit = colliders.raycast(Ray(from, {0.f, -1.f, 0.f}), distance);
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
            const auto hit = colliders.closest(centre, radius);
            if (!hit || radius - hit->distance <= 1e-4f) break;
            const float depth = radius - hit->distance;
            const Vector3 normal = normalized(centre - hit->point, {0.f, 1.f, 0.f});
            touched = true;
            centre = centre + normal * depth;
            contact(normal);
        }
        return pushOutOfCars(centre, radius, contact) || touched;
    }
};

CharacterController::CharacterController(): CharacterController(Settings{}) {}

CharacterController::CharacterController(const Settings& settings)
    : settings(settings), pimpl_(std::make_unique<Impl>()) {}

CharacterController::~CharacterController() = default;

void CharacterController::addCollider(Object3D& object, bool recursive) { pimpl_->colliders.add(object, recursive); }

void CharacterController::removeCollider(const Object3D& object) { pimpl_->colliders.remove(object); }

bool CharacterController::addLadder(const Climbable& ladder) { return pimpl_->climber.add(ladder, settings); }

bool CharacterController::addLadder(industrial::Ladder& ladder) {

    ladder.updateWorldMatrix(true, false);
    return pimpl_->climber.add(Climbable::of(ladder, *ladder.matrixWorld), settings, &ladder);
}

void CharacterController::removeLadder(const industrial::Ladder& ladder) { pimpl_->climber.remove(ladder); }

void CharacterController::addVehicle(vehicle::DrivenBuggy& vehicle) { pimpl_->boarding.add(vehicle); }

void CharacterController::removeVehicle(const vehicle::DrivenBuggy& vehicle) {

    auto& d = *pimpl_;
    d.follow();
    const bool aboard = d.boarding.aboard() && d.boarding.car() == &vehicle;
    d.boarding.remove(vehicle);
    d.placeBlocks();
    if (aboard) teleport(d.position + Vector3(0.f, 0.3f, 0.f), d.yaw);
}

void CharacterController::takeWheel(vehicle::DrivenBuggy& vehicle) {

    auto& d = *pimpl_;
    d.climber.reset();
    d.traversal.reset();
    d.boarding.take(vehicle, settings);
    d.grounded = true;
    d.crouched = false;
    d.upright();
    d.follow();
}

void CharacterController::teleport(const Vector3& position, float yaw) {

    auto& d = *pimpl_;
    d.climber.reset();
    d.boarding.reset();
    d.traversal.reset();
    d.upright();
    d.position = position;
    d.velocity.set(0.f, 0.f, 0.f);
    d.yaw = wrapPi(yaw);
    d.turning = d.round = 0.f;
    d.bend = {};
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
    // Back the way it came it goes as people do: it slows down, turns over a few steps, no faster than the feet and
    // the hips follow, and is half round before it picks up speed again. Once begun, the whole turn is like that.
    const float back = moving > 0.05f && settings.facing == Facing::Movement && !d.crawling ? std::abs(wrapPi(std::atan2(wish.x, wish.z) - d.yaw)) : 0.f;
    d.round = back < 0.45f ? d.round * (1.f - approach(7.f, dt)) : std::max(d.round, smooth(1.75f, 2.5f, back));
    const float round = momentum * d.round;
    // On the spot no faster than the feet can step round.
    const float fastest = settings.turnSpeed * (d.crawling ? 0.20f : mix(1.f, mix(mix(0.50f, 0.72f, smooth(0.1f, 0.9f, speed)), 0.47f, round), momentum));
    const float rate = std::clamp(off * mix(12.f, 7.f, round), -fastest, fastest);
    d.turning += (rate - d.turning) * approach(mix(22.f, 12.f, round), dt);
    const float turn = std::abs(d.turning * dt) > std::abs(off) ? off : d.turning * dt;
    d.yaw = wrapPi(d.yaw + turn);

    // --- speed
    float top = d.crawling ? settings.crawlSpeed * (input.run ? 1.5f : 1.f) : d.crouched ? settings.crouchSpeed : (input.run ? settings.runSpeed : settings.walkSpeed);
    if (settings.facing == Facing::Movement) {
        if (moving > 0.05f) {// slow while it turns round
            const float ahead = (wish.x * std::sin(d.yaw) + wish.z * std::cos(d.yaw)) / moving;
            top *= mix(mix(0.25f, 0.10f, round), 1.f, smooth(mix(-0.6f, -0.25f, round), mix(0.7f, 0.95f, round), ahead));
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
    along = std::clamp(along, -settings.braking * mix(1.f, mix(0.40f, 0.26f, round * (1.f - weight)), momentum) * air * dt,
                       settings.acceleration * mix(1.f, fading, momentum) * air * dt);
    // Across it: what the feet can hold in a bend.
    Vector3 across = change - way * change.dot(way);
    const float grip = settings.acceleration * mix(1.f, 0.62f, weight) * air * dt;
    if (across.length() > grip) across = across * (grip / across.length());
    d.velocity.x += way.x * along + across.x;
    d.velocity.z += way.z * along + across.z;
    if (moving < 0.05f && std::hypot(d.velocity.x, d.velocity.z) < 0.04f) d.velocity.x = d.velocity.z = 0.f;
}

void CharacterController::Bend::follow(const Input& from, const Input& to, float dt) {

    if (dt <= 0.f) return;
    const auto turn = [&](float& rate, float by) {
        by = wrapPi(by) / dt;
        // so fast it is another direction, not a bend
        rate = std::abs(by) > 7.f ? 0.f : rate + (by - rate) * approach(9.f, dt);
    };
    turn(view, to.viewYaw - from.viewYaw);
    if (std::min(std::hypot(from.forward, from.strafe), std::hypot(to.forward, to.strafe)) > 0.3f) {
        turn(stick, std::atan2(to.strafe, to.forward) - std::atan2(from.strafe, from.forward));
    } else {
        stick = 0.f;
    }
}

// `goes` is told of every little part of the way, and changes the body by what is there.
template<class Goes>
static std::vector<HumanoidAnimator::Motion::Ahead> foreseen(CharacterController::Body body, const CharacterController::Settings& settings, const CharacterController::Input& input,
                                                             const Vector3& position, const CharacterController::Bend& bend, const Goes& goes) {

    constexpr int kSamples = 10, kParts = 3;
    constexpr float dt = 0.1f / kParts;
    std::vector<HumanoidAnimator::Motion::Ahead> out;
    out.reserve(kSamples);
    Vector3 p = position;
    constexpr float lasts = 0.6f;// seconds a bend goes on for, little by little less
    const bool bends = std::max(std::abs(bend.view), std::abs(bend.stick)) > 0.02f;
    CharacterController::Input to = input;
    for (int i = 1; i <= kSamples; ++i) {
        for (int k = 0; k < kParts; ++k) {
            if (bends) {
                const float on = lasts * (1.f - std::exp(-(static_cast<float>((i - 1) * kParts + k + 1) * dt) / lasts));
                to.viewYaw = input.viewYaw + std::clamp(bend.view, -2.5f, 2.5f) * on;
                const float a = std::clamp(bend.stick, -2.5f, 2.5f) * on, s = std::sin(a), c = std::cos(a);
                to.forward = input.forward * c - input.strafe * s;
                to.strafe = input.strafe * c + input.forward * s;
            }
            CharacterController::steer(body, settings, to, dt);
            p.x += body.velocity.x * dt;
            p.z += body.velocity.z * dt;
            goes(body, p, dt);
        }
        out.push_back({0.1f * static_cast<float>(i), p, body.yaw});
    }
    return out;
}

std::vector<HumanoidAnimator::Motion::Ahead> CharacterController::foresee(Body body, const Settings& settings, const Input& input,
                                                                           const Vector3& position, const Bend& bend) {

    return foreseen(body, settings, input, position, bend, [](Body&, const Vector3&, float) {});
}

void CharacterController::update(float dt, const Input& input) {

    auto& d = *pimpl_;
    dt = std::clamp(dt, 0.f, 0.1f);
    if (dt <= 0.f) return;
    d.bend.follow(d.input, input, dt);
    d.input = input;

    Body body{d.velocity, d.yaw, d.turning, d.climb, d.grounded, d.crouched, d.low > 0.f, d.round};
    const auto takeOver = [&] {
        d.velocity = body.velocity;
        d.yaw = body.yaw;
        d.turning = body.turning;
        d.round = body.round;
    };
    const bool tumble = input.roll && !d.rollHeld;
    d.rollHeld = input.roll;
    d.placeBlocks();
    const bool busy = d.climber.climbing() || d.traversal.over() || d.low > 0.f;
    const auto ride = busy ? Boarding::Step::Free : d.boarding.update(body, d.position, settings, input, dt, [&](const Vector3& at) { return d.room(at, settings); });
    if (ride == Boarding::Step::Aboard) {
        takeOver();
        d.climb = 0.f;
        d.grounded = true;
        d.crouched = false;
        d.sinceGround = 0.f;
        d.sincePressed = 1.f;
        d.jumpHeld = input.jump;
        return;
    }
    auto way = ride == Boarding::Step::Approach ? Climber::Step::Approach
               : d.traversal.over() || d.low > 0.f  ? Climber::Step::Free
                                                  : d.climber.update(body, d.position, settings, input, dt);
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

    // --- a jump at something it can go over or up
    if (way == Climber::Step::Free && d.low <= 0.f) {
        const bool pressed = input.jump && !d.jumpHeld;
        const auto step = d.traversal.update(body, d.position, settings, input, pressed, tumble, dt, d.world(settings));
        if (step == Traversal::Step::Over) {
            takeOver();
            d.climb = 0.f;
            d.grounded = true;
            d.crouched = false;
            d.sinceGround = 0.f;
            d.sincePressed = 1.f;
            d.jumpHeld = input.jump;
            return;
        }
        if (step == Traversal::Step::Approach) {
            way = Climber::Step::Approach;
            d.jumpHeld = true;
            d.sincePressed = 1.f;
        }
    } else if (d.low > 0.f || way != Climber::Step::Free) {
        d.traversal.reset();
    }

    // --- down on hands and knees and flat on the ground, and up again, all from being still and with room for it
    d.standsFor = d.grounded ? d.standsFor + dt : 0.f;
    const bool down = (input.crawl || input.lie) && d.grounded && way == Climber::Step::Free && (d.low > 0.f || d.standsFor > 0.3f);// it lands first
    using Posture = Impl::Posture;
    if (!d.grounded) {
        d.upright();
    } else if (d.flat > 0.f || (d.low >= 1.f && input.lie)) {
        const bool prone = d.rolled == 0.f && d.spin == 0.f;
        if (input.lie) {
            if (d.flat > 0.f || d.ready(Posture::Flat, settings, dt)) d.flat = std::min(1.f, d.flat + dt / 1.25f);
        } else if (prone && (d.flat < 1.f || d.ready(Posture::Kneeling, settings, dt))) {
            d.flat = std::max(0.f, d.flat - dt / 1.15f);
        }
    } else if (down && d.low < 1.f) {
        if (d.low > 0.f || d.ready(Posture::Kneeling, settings, dt)) d.low = std::min(1.f, d.low + dt / 1.15f);
    } else if (!down && d.low > 0.f) {
        if (d.low < 1.f || d.ready(Posture::Upright, settings, dt)) d.low = std::max(0.f, d.low - dt / 1.05f);
        if (d.low <= 0.f && !d.headroom(settings)) d.crouched = true;
    } else {
        d.seeks = std::nullopt;
    }
    const bool halts = d.flat > 0.f || (d.low > 0.f && d.low < 1.f) || (d.seeks && !d.seeks->refused);
    body.crawling = d.low > 0.f;

    // --- crouching; standing up again needs the room
    if (input.crouch) {
        d.crouched = true;
    } else if (d.crouched) {
        if (d.headroom(settings)) d.crouched = false;
    }
    if (d.low > 0.f) d.crouched = false;

    body.crouched = d.crouched;
    if (d.goesThere()) {
        d.goThere(body, d.position, settings, dt);
    } else if (halts) {
        Input still = input;
        still.forward = still.strafe = 0.f;
        still.viewYaw = body.yaw;
        steer(body, settings, still, dt);
    } else if (way != Climber::Step::Approach) {
        steer(body, settings, input, dt);
    }
    takeOver();
    const Vector3 toLeft(std::cos(d.yaw), 0.f, -std::sin(d.yaw));
    float over = 0.f;
    if (d.flat >= 1.f) {
        const Vector3 f(std::sin(input.viewYaw), 0.f, std::cos(input.viewYaw));
        over = d.rollOver(settings, input, Vector3(input.forward * f.x + input.strafe * f.z, 0.f, input.forward * f.z - input.strafe * f.x).dot(toLeft), dt);
        d.velocity.x = toLeft.x * over;
        d.velocity.z = toLeft.z * over;
    }
    if (d.low > 0.f) {// down there it does not go over an edge
        const Vector3 flat(d.velocity.x, 0.f, d.velocity.z);
        if (const float v = flat.length(); v > 0.02f) {
            const float size = settings.height / 1.78f;
            const Vector3 on = d.position + flat * (0.48f * size / v);
            const auto ground = d.below(on + Vector3(0.f, 0.4f * size, 0.f), 0.75f * size);
            if (!ground) d.velocity.x = d.velocity.z = 0.f;
        }
    }

    // --- jumping: a press shortly before the landing counts, and so does one just past an edge
    if (input.jump && !d.jumpHeld) d.sincePressed = 0.f;
    else d.sincePressed += dt;
    d.jumpHeld = input.jump;
    if (d.sincePressed < 0.12f && d.sinceGround < 0.10f && !d.crouched && d.low <= 0.f) {
        d.velocity.y = std::sqrt(2.f * settings.gravity * std::max(settings.jumpHeight, 0.f));
        d.grounded = false;
        d.sinceGround = 1.f;
        d.sincePressed = 1.f;
    }

    // --- moving, in steps no longer than a ball can notice a wall in
    const float radius = settings.radius;
    const auto bulk = d.bulk(d.flat > 0.5f ? Posture::Flat : d.low >= 0.5f ? Posture::Kneeling : Posture::Upright, d.position, settings, d.crouched);
    if (!d.grounded) d.velocity.y -= settings.gravity * dt;
    const Vector3 start = d.position;
    const int steps = std::clamp(static_cast<int>(std::ceil(d.velocity.length() * dt / (0.4f * radius))), 1, 24);
    const float h = dt / static_cast<float>(steps);
    const float walkable = std::cos(std::clamp(settings.slopeLimit, 0.f, 1.5f));
    for (int n = 0; n < steps; ++n) {
        d.position = d.position + Vector3(d.velocity.x, d.grounded ? 0.f : d.velocity.y, d.velocity.z) * h;

        for (const auto& ball : bulk) {
            Vector3 centre = d.position + ball.centre;
            const Vector3 before = centre;
            d.pushOut(centre, ball.radius, [&](const Vector3& normal) {
                if (d.low >= 0.5f && std::abs(normal.y) > 0.5f) return;// its back, or a stone under it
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
    if (const float gone = (d.position - start).dot(toLeft); std::abs(over) * dt > 1e-4f && gone * over < 0.5f * over * over * dt) {
        // something is in its way: back to the side it came from
        d.rolled += (gone - over * dt) / (Lying::height(d.rolled) * settings.height / 1.78f);
        d.against = over > 0.f ? 1 : -1;
        d.spin = std::copysign(0.6f, -over);
    }
    body.climb = d.climb;
    body.grounded = d.grounded;
    body.measureClimb(d.position - start, dt, d.grounded ? d.climbs(d.position, d.velocity) : 0.f);
    d.climb = body.climb;
}

const Vector3& CharacterController::position() const {
    pimpl_->follow();
    return pimpl_->position;
}

const Vector3& CharacterController::velocity() const {
    pimpl_->follow();
    return pimpl_->velocity;
}

float CharacterController::yaw() const {
    pimpl_->follow();
    return pimpl_->yaw;
}

bool CharacterController::grounded() const { return pimpl_->grounded; }

bool CharacterController::crouched() const { return pimpl_->crouched; }

bool CharacterController::crawling() const { return pimpl_->low > 0.f && pimpl_->flat <= 0.f; }

bool CharacterController::lying() const { return pimpl_->flat > 0.f; }

bool CharacterController::climbing() const { return pimpl_->climber.climbing(); }

bool CharacterController::vaulting() const { return pimpl_->traversal.vaults(); }

bool CharacterController::scrambling() const { return pimpl_->traversal.climbs(); }

bool CharacterController::tumbling() const { return pimpl_->traversal.rolls(); }

bool CharacterController::driving() const { return pimpl_->boarding.driving(); }

vehicle::DrivenBuggy* CharacterController::vehicle() const { return pimpl_->boarding.car(); }

vehicle::DrivenBuggy* CharacterController::vehicleInReach() const {

    const auto& d = *pimpl_;
    return d.grounded && !d.crouched && !d.climber.climbing() && !d.traversal.over() && d.low <= 0.f ? d.boarding.inReach(d.position) : nullptr;
}

HumanoidAnimator::Motion CharacterController::motion() const {

    pimpl_->follow();
    const auto& d = *pimpl_;
    HumanoidAnimator::Motion out{d.position, d.yaw, d.velocity, d.grounded, d.crouched ? 1.f : 0.f, {}, nullptr, 0.f, std::nullopt};
    out.crawl = d.low;
    out.lie = d.flat;
    out.rolled = d.rolled;
    const Body body{d.velocity, d.yaw, d.turning, d.climb, d.grounded, d.crouched, d.low > 0.f, d.round};
    if (d.boarding.describe(out, body, settings) || d.climber.describe(out, body, settings) || d.traversal.describe(out, body, settings) || !d.grounded) return out;
    if ((d.low > 0.f && d.low < 1.f) || d.flat > 0.f) return out;
    if (d.goesThere()) {
        Body b = body;
        Vector3 p = d.position;
        for (int i = 1; i <= 30; ++i) {
            d.goThere(b, p, settings, 1.f / 30.f);
            p = p + Vector3(b.velocity.x, 0.f, b.velocity.z) * (1.f / 30.f);
            if (i % 3 == 0) out.ahead.push_back({static_cast<float>(i) / 30.f, p, b.yaw});
        }
        return out;
    }
    Input input = d.input;
    if (input.lie || input.crawl != (d.low > 0.f)) input.forward = input.strafe = 0.f, input.viewYaw = d.yaw;// it stops for that
    // it eases off for a stair or a slope before it is there, and the feet have to know
    Vector3 on = d.position;
    float climbs = 0.f, since = 1.f;
    out.ahead = foreseen(body, settings, input, d.position, d.bend, [&](Body& b, const Vector3& p, float dt) {
        if ((since += dt) > 0.09f) {
            since = 0.f;
            const auto hit = d.below({p.x, on.y + settings.stepHeight, p.z}, 2.f * settings.stepHeight);
            on.set(p.x, hit ? hit->point.y : on.y, p.z);
            climbs = d.climbs(on, b.velocity);
        }
        b.measureClimb({b.velocity.x * dt, 0.f, b.velocity.z * dt}, dt, climbs);
    });
    // not through walls: along them, and where that leads nowhere it stays
    Vector3 at = d.position, open = d.position;
    float ground = d.position.y;// under that place: up a steep stair the second riser is no wall, the body is a step higher by then
    bool stopped = false;
    for (auto& a : out.ahead) {
        const Vector3 way = a.position - open, from = at;
        open = a.position;
        const int parts = std::clamp(static_cast<int>(std::ceil(way.length() / (0.75f * settings.radius))), 1, 4);
        for (int k = 0; k < parts && !stopped; ++k) {
            at = at + way * (1.f / static_cast<float>(parts));
            const auto hit = d.below({at.x, ground + settings.stepHeight, at.z}, 2.f * settings.stepHeight);
            if (hit && hit->normal.y > 0.35f) ground = hit->point.y;
            Vector3 centre(at.x, ground + settings.stepHeight + settings.radius + 0.05f, at.z);
            if (!d.pushOut(centre, 0.95f * settings.radius, [](const Vector3&) {})) continue;
            a.wall = normalized({centre.x - at.x, 0.f, centre.z - at.z}, {});
            at.x = centre.x;
            at.z = centre.z;
        }
        if (stopped) a.wall = (&a - 1)->wall;
        else stopped = a.wall.length() > 0.5f && at.distanceTo(from) < 0.03f;
        a.position = at;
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
    const auto hit = pimpl_->colliders.raycast(Ray(a, way * (1.f / length)), length + margin);
    return hit ? clamp01((hit->distance - margin) / length) : 1.f;
}

void CharacterController::place(Object3D& node) const {

    pimpl_->follow();
    const auto& d = *pimpl_;
    Vector3 p = d.position;
    Quat q = d.boarding.aboard() ? d.boarding.facing() : Quat::aboutY(d.yaw);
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
