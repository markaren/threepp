
#include "threepp/extras/fauna/Butterflies.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace threepp;
using namespace threepp::fauna;

namespace {

    constexpr float kPi = 3.14159265358979f;
    constexpr float kTwoPi = 2.f * kPi;
    constexpr float kFloor = 0.06f;  // the lowest they fly over the ground
    constexpr float kMeeting = 0.3f; // two this near may dance
    constexpr float kOrbit = 0.085f; // and circle each other this far out
    constexpr float kGlideFor = 0.55f;

    enum class Wings {
        Bask,
        Shut,
        Pump,
        Quiver
    };

    float toward(float value, float target, float rate, float dt) {
        return value + (target - value) * std::min(1.f, rate * dt);
    }

    // The shortest way round from `a` to `b` (rad).
    float turnTo(float a, float b) {
        return std::remainder(b - a, kTwoPi);
    }

    ButterflyPose mix(const ButterflyPose& a, const ButterflyPose& b, float t) {
        const auto m = [t](float x, float y) { return x + (y - x) * t; };
        return {m(a.raise, b.raise), m(a.hindRaise, b.hindRaise), m(a.sweep, b.sweep), m(a.hindSweep, b.hindSweep),
                m(a.twist, b.twist), m(a.legs, b.legs), m(a.proboscis, b.proboscis)};
    }

    struct Sim {
        math::Rng rng;

        Vector3 at, velocity;// of its way
        Vector3 jink;        // what this beat throws it about by
        Vector3 goal;        // where it is wandering to
        float goalLeft = 0.f;
        float speed = 1.f, beat = 10.f, rate = 1.f;// its own pace
        float phase = 0.f;
        float yaw = 0.f, roll = 0.f;
        float glideLeft = 0.f, gliding = 0.f;
        float restIn = 5.f;// before it looks for a flower
        float since = 0.f; // in the state it is in
        float restFor = 0.f;
        float resting = 0.f;// 0 flying, 1 settled: which of the two poses it holds
        float alarm = -1.f; // startled: takes off when this runs out

        Wings wings = Wings::Bask;
        float wingsLeft = 0.f;
        ButterflyPose rest;// as it sits
        Quaternion seat;
        float drift = 0.f;// how it turns about where it sits (rad/s)

        int partner = -1;
        float angle = 0.f, danceFor = 0.f, shy = 0.f;
        Vector3 middle;// of the dance
    };

}// namespace

struct Butterflies::Impl {

    // Those of one species, drawn as one mesh to a piece.
    struct Kind {
        std::shared_ptr<const ButterflyBody> body;
        std::vector<int> who;
        std::array<std::shared_ptr<InstancedMesh>, ButterflyBody::count> meshes;
        std::array<std::vector<float>, ButterflyBody::count> matrices;
    };

    ButterfliesParams params;
    std::function<float(float, float)> height;
    std::vector<ButterflyFlower> flowers;
    std::vector<int> sitter;// of each flower, or -1
    std::vector<Sim> sims;
    std::vector<Flier> fliers;
    std::vector<int> kindOf;
    std::vector<Kind> kinds;
    float frame = 1.f / 60.f;// the usual step, smoothed

    explicit Impl(const ButterfliesParams& p): params(p) {}

    float ground(float x, float z) const {
        return height ? height(x, z) : params.center.y;
    }

    Vector3 anywhere(math::Rng& rng) const {
        const float r = params.radius * 0.92f * std::sqrt(rng.nextFloat()), a = rng.nextFloat(0.f, kTwoPi);
        const float x = params.center.x + r * std::cos(a), z = params.center.z + r * std::sin(a);
        // Most of the time low, just over the plants.
        const float up = rng.nextFloat();
        return {x, ground(x, z) + 0.24f + (params.height - 0.24f) * up * std::sqrt(up), z};
    }

    float stand(int i) const {
        return kinds[static_cast<size_t>(kindOf[i])].body->stand * fliers[i].size;
    }

    Vector3 seatOf(int i, int flower) const {
        Vector3 up = flowers[static_cast<size_t>(flower)].normal;
        up.normalize();
        return flowers[static_cast<size_t>(flower)].position + up * stand(i);
    }

    // Up along the flower, facing as near to `yaw` as that lets it.
    static Quaternion seated(const Vector3& normal, float yaw) {
        Vector3 up = normal;
        up.normalize();
        Vector3 ahead(std::sin(yaw), 0.f, std::cos(yaw));
        ahead -= up * ahead.dot(up);
        if (ahead.lengthSq() < 1e-6f) ahead = Vector3(1.f, 0.f, 0.f) - up * up.x;
        ahead.normalize();
        Vector3 left = up;
        left.cross(ahead);
        Matrix4 basis;
        basis.makeBasis(left, up, ahead);
        return Quaternion().setFromRotationMatrix(basis);
    }

    void release(int i) {
        const int f = fliers[i].flower;
        if (f >= 0 && f < static_cast<int>(sitter.size()) && sitter[f] == i) sitter[f] = -1;
        fliers[i].flower = -1;
    }

    void wantsToRest(int i) {
        auto& s = sims[i];
        int best = -1;
        float cost = std::numeric_limits<float>::max();
        for (int f = 0; f < static_cast<int>(flowers.size()); ++f) {
            if (sitter[f] >= 0) continue;
            const auto& p = flowers[f].position;
            if (std::hypot(p.x - params.center.x, p.z - params.center.z) > params.radius * 1.1f) continue;
            // A near one, mostly, with a preference for those it can feed on.
            const float c = (0.4f + s.at.distanceTo(p)) * s.rng.nextFloat(0.25f, 1.f) * (flowers[f].nectar ? 1.f : 2.5f);
            if (c < cost) cost = c, best = f;
        }
        if (best < 0) {
            s.restIn = s.rng.nextFloat(1.f, 3.f);
            return;
        }
        sitter[best] = i;
        fliers[i].flower = best;
        fliers[i].state = ButterflyState::Landing;
        s.since = 0.f;
        s.glideLeft = 0.f;
    }

    void chooseWings(int i) {
        auto& s = sims[i];
        const auto& traits = butterflyTraits(fliers[i].species);
        const int flower = fliers[i].flower;
        const bool feeding = flower >= 0 && flowers[flower].nectar;
        const float pick = s.rng.nextFloat();
        if (!traits.basks) {
            s.wings = Wings::Shut;
        } else if (traits.quivers && feeding) {
            s.wings = Wings::Quiver;
        } else {
            s.wings = pick < 0.45f ? Wings::Bask : pick < 0.72f ? Wings::Shut : Wings::Pump;
        }
        s.wingsLeft = s.rng.nextFloat(2.f, 6.f);
    }

    void sitDown(int i) {
        auto& s = sims[i];
        fliers[i].state = ButterflyState::Settled;
        s.since = 0.f;
        s.restFor = s.rng.nextFloat(5.f, 18.f);
        s.velocity.set(0.f, 0.f, 0.f);
        s.seat = seated(flowers[fliers[i].flower].normal, s.yaw);
        s.drift = 0.f;
        chooseWings(i);
        s.rest = butterflyBeat(fliers[i].species, s.phase);
        s.rest.legs = 1.f;
    }

    void takeOff(int i) {
        auto& s = sims[i];
        auto& f = fliers[i];
        Vector3 up(0.f, 1.f, 0.f);
        if (f.flower >= 0) up = flowers[f.flower].normal;
        Vector3 ahead(0.f, 0.f, 1.f);
        ahead.applyQuaternion(f.rotation);
        ahead.y = 0.f;
        ahead.normalize();
        s.velocity = up * 0.7f + ahead * 0.45f;
        s.yaw = std::atan2(ahead.x, ahead.z);
        s.phase = 0.f;
        s.rate = 1.15f;
        s.glideLeft = s.gliding = 0.f;
        s.alarm = -1.f;
        s.restIn = s.rng.nextFloat(6.f, 28.f);
        s.goal = anywhere(s.rng);
        s.goalLeft = s.rng.nextFloat(2.f, 5.f);
        s.since = 0.f;
        release(i);
        f.state = ButterflyState::Flying;
    }

    void newBeat(int i) {
        auto& s = sims[i];
        const auto& traits = butterflyTraits(fliers[i].species);
        const float wild = s.speed / 1.5f;
        s.jink.set(s.rng.nextFloat(-0.9f, 0.9f) * wild, s.rng.nextFloat(-0.55f, 0.6f) * wild, s.rng.nextFloat(-0.9f, 0.9f) * wild);
        s.rate = s.rng.nextFloat(0.88f, 1.12f);
        // Often enough that gliding takes its species' share of the flight.
        const float often = traits.glide / (kGlideFor * std::max(0.05f, 1.f - traits.glide) * traits.beat);
        if (fliers[i].state == ButterflyState::Flying && s.rng.nextFloat() < often) s.glideLeft = s.rng.nextFloat(0.25f, 0.85f);
    }

    void fly(int i, float dt) {
        auto& s = sims[i];
        auto& f = fliers[i];
        const bool landing = f.state == ButterflyState::Landing;
        const bool dancing = f.state == ButterflyState::Dancing;

        Vector3 desired;
        float keen = 4.f;// how quickly it comes onto its course
        float jinking = 1.f;
        float far = std::numeric_limits<float>::max();

        if (landing) {
            const Vector3 seat = seatOf(i, f.flower);
            far = s.at.distanceTo(seat);
            Vector3 aim = seat;
            aim.y += std::min(0.22f, 0.4f * far);// down onto it
            desired = aim - s.at;
            desired.normalize();
            desired *= std::min(s.speed, 0.12f + 2.2f * far);
            keen = 5.f + 5.f / (1.f + 8.f * far);
            jinking = std::min(1.f, far * 1.2f);
        } else if (dancing) {
            s.angle += 7.f * dt;
            s.middle.y += 0.22f * dt;
            const Vector3 round(std::cos(s.angle), 0.25f * std::sin(2.f * s.angle), std::sin(s.angle));
            const Vector3 run(-std::sin(s.angle), 0.f, std::cos(s.angle));
            desired = (s.middle + round * kOrbit - s.at) * 6.f + run * (7.f * kOrbit);
            keen = 9.f;
            jinking = 0.35f;
        } else {
            s.goalLeft -= dt;
            const float out = std::hypot(s.at.x - params.center.x, s.at.z - params.center.z);
            if (s.goalLeft <= 0.f || s.at.distanceTo(s.goal) < 0.35f || (out > params.radius * 1.15f && s.goalLeft < 4.f)) {
                s.goal = anywhere(s.rng);
                s.goalLeft = out > params.radius * 1.15f ? 6.f : s.rng.nextFloat(1.5f, 4.5f);
            }
            desired = s.goal - s.at;
            desired.normalize();
            desired *= s.speed;
            desired.y *= 0.7f;
        }

        const bool glides = s.glideLeft > 0.f && !landing && !dancing;
        s.glideLeft = std::max(0.f, s.glideLeft - dt);
        s.gliding = toward(s.gliding, glides ? 1.f : 0.f, 14.f, dt);

        const Vector3 want = desired + s.jink * (jinking * (1.f - s.gliding));
        const float pull = std::min(1.f, keen * (1.f - 0.8f * s.gliding) * dt);
        s.velocity += (want - s.velocity) * pull;
        s.velocity.y -= 0.4f * s.gliding * dt;
        s.at.addScaledVector(s.velocity, dt);

        const float floor = ground(s.at.x, s.at.z) + kFloor;
        if (s.at.y < floor && !(landing && far < 0.3f)) {
            s.at.y = floor;
            s.velocity.y = std::max(s.velocity.y, 0.35f);
            s.glideLeft = 0.f;
        }

        // Faces the way it goes, and leans into its turns.
        const float flat = std::hypot(s.velocity.x, s.velocity.z);
        float turning = 0.f;
        if (flat > 0.05f) {
            const float turn = turnTo(s.yaw, std::atan2(s.velocity.x, s.velocity.z)) * std::min(1.f, 11.f * dt);
            s.yaw = std::remainder(s.yaw + turn, kTwoPi);
            turning = turn / std::max(dt, 1e-4f);
        }
        s.roll = toward(s.roll, std::clamp(-0.12f * turning, -0.55f, 0.55f), 8.f, dt);

        const float before = s.phase;
        const float hz = std::min(s.beat * s.rate, 1.f / (4.2f * frame));
        s.phase += hz * dt;
        if (s.phase >= 1.f) s.phase -= std::floor(s.phase);
        if (s.phase < before) newBeat(i);

        if (landing && (far < 0.035f || (far < 0.06f && s.since > 1.f))) {
            sitDown(i);
        } else if (landing && s.since > 7.f) {
            release(i);
            f.state = ButterflyState::Flying;
            s.restIn = s.rng.nextFloat(2.f, 8.f);
        } else if (f.state == ButterflyState::Flying) {
            s.restIn -= dt;
            if (s.restIn <= 0.f) wantsToRest(i);
        }
    }

    void sit(int i, float dt) {
        auto& s = sims[i];
        auto& f = fliers[i];
        const Vector3 seat = seatOf(i, f.flower);
        s.at.lerp(seat, std::min(1.f, 14.f * dt));

        // Now and then it turns a little where it sits.
        if (s.rng.nextFloat() < dt * 0.5f) s.drift = s.rng.nextFloat() < 0.6f ? 0.f : s.rng.nextFloat(-0.7f, 0.7f);
        if (s.drift != 0.f) {
            Vector3 up = flowers[f.flower].normal;
            up.normalize();
            s.seat.premultiply(Quaternion().setFromAxisAngle(up, s.drift * dt));
        }

        s.wingsLeft -= dt;
        if (s.wingsLeft <= 0.f) chooseWings(i);

        ButterflyPose want;
        const float t = s.since;
        switch (s.wings) {
            case Wings::Bask: {
                // Spread to the sun, closing them half way and opening them again every so often.
                const float round = std::fmod(t + 0.9f * s.phase, 2.3f);
                const float flick = t > 0.7f && round < 0.8f ? std::sin(kPi * round / 0.8f) : 0.f;
                want.raise = 0.09f + 0.07f * std::sin(0.9f * t) + 1.0f * flick;
                want.hindRaise = 0.06f + 0.05f * std::sin(0.9f * t) + 1.0f * flick;
                want.sweep = 0.08f;
                break;
            }
            case Wings::Shut:
                want.raise = want.hindRaise = 1.6f;
                want.sweep = -0.24f;
                break;
            case Wings::Pump:
                want.raise = want.hindRaise = std::clamp(0.75f + 0.95f * std::sin(kTwoPi * 0.45f * t), 0.05f, 1.55f);
                break;
            case Wings::Quiver:
                want.raise = 0.5f + 0.32f * std::sin(kTwoPi * 9.f * t);
                want.hindRaise = 0.18f + 0.06f * std::sin(kTwoPi * 9.f * t);
                want.sweep = 0.15f;
                break;
        }
        const float rate = s.wings == Wings::Quiver ? 60.f : 7.f;
        s.rest.raise = toward(s.rest.raise, want.raise, rate, dt);
        s.rest.hindRaise = toward(s.rest.hindRaise, want.hindRaise, rate, dt);
        s.rest.sweep = toward(s.rest.sweep, want.sweep, 7.f, dt);
        s.rest.hindSweep = toward(s.rest.hindSweep, 0.f, 7.f, dt);
        s.rest.twist = toward(s.rest.twist, 0.f, 9.f, dt);
        s.rest.legs = 1.f;
        s.rest.proboscis = toward(s.rest.proboscis, flowers[f.flower].nectar && t > 0.8f && t < s.restFor - 0.4f ? 1.f : 0.f, 5.f, dt);

        if (s.alarm >= 0.f) {
            s.alarm -= dt;
            if (s.alarm < 0.f) takeOff(i);
        } else if (s.since >= s.restFor) {
            takeOff(i);
        }
    }

    // Two that cross each other's way go up round each other for a while.
    void meetings() {
        const auto n = static_cast<int>(sims.size());
        for (int i = 0; i < n; ++i) {
            if (fliers[i].state != ButterflyState::Flying || sims[i].shy > 0.f) continue;
            for (int j = i + 1; j < n; ++j) {
                if (fliers[j].state != ButterflyState::Flying || sims[j].shy > 0.f) continue;
                if (sims[i].at.distanceToSquared(sims[j].at) > kMeeting * kMeeting) continue;
                auto &a = sims[i], &b = sims[j];
                a.middle = b.middle = (a.at + b.at) * 0.5f;
                a.angle = std::atan2(a.at.z - a.middle.z, a.at.x - a.middle.x);
                b.angle = a.angle + kPi;
                a.danceFor = b.danceFor = a.rng.nextFloat(1.2f, 3.2f);
                a.since = b.since = 0.f;
                a.partner = j, b.partner = i;
                a.glideLeft = b.glideLeft = 0.f;
                fliers[i].state = fliers[j].state = ButterflyState::Dancing;
                break;
            }
        }
    }

    void part(int i) {
        auto& s = sims[i];
        fliers[i].state = ButterflyState::Flying;
        s.partner = -1;
        s.shy = s.rng.nextFloat(9.f, 20.f);
        Vector3 away = s.at - s.middle;
        away.y = 0.2f * kOrbit;
        away.normalize();
        s.velocity = away * (1.2f * s.speed);
        s.goal = anywhere(s.rng);
        s.goalLeft = s.rng.nextFloat(1.5f, 4.f);
    }

    void publish(int i) {
        auto& s = sims[i];
        auto& f = fliers[i];
        f.velocity = s.velocity;

        const float held = s.resting, air = 1.f - held;
        ButterflyPose flight = butterflyBeat(f.species, s.phase, s.gliding);
        // Legs down as it comes in to land.
        if (f.state == ButterflyState::Landing && s.at.distanceTo(seatOf(i, f.flower)) < 0.14f) flight.legs = 1.f;
        f.pose = held <= 0.f ? flight : mix(flight, s.rest, held);

        // Up on the down stroke, down on the up stroke, the nose rocking with it.
        const auto& traits = butterflyTraits(f.species);
        const float stroke = kTwoPi * s.phase;
        const float bounce = -0.13f * traits.span * f.size * std::cos(stroke - kTwoPi * 0.25f) * (1.f - s.gliding) * air;
        const float nose = (0.28f + 0.22f * std::sin(stroke) * (1.f - s.gliding) - 0.18f * s.gliding);

        Quaternion flown = Quaternion().setFromAxisAngle(Vector3(0.f, 1.f, 0.f), s.yaw);
        flown.multiply(Quaternion().setFromAxisAngle(Vector3(1.f, 0.f, 0.f), -nose));
        flown.multiply(Quaternion().setFromAxisAngle(Vector3(0.f, 0.f, 1.f), s.roll));

        if (held > 0.f) flown.slerp(s.seat, held);
        f.rotation = flown;
        f.position = s.at;
        f.position.y += bounce;
    }

    void step(float dt) {
        frame = toward(frame, std::clamp(dt, 1.f / 240.f, 0.05f), 4.f, dt);
        meetings();
        const auto n = static_cast<int>(sims.size());
        for (int i = 0; i < n; ++i) {
            auto& s = sims[i];
            s.since += dt;
            s.shy = std::max(0.f, s.shy - dt);
            if (fliers[i].state == ButterflyState::Settled) {
                sit(i, dt);
            } else {
                fly(i, dt);
                if (fliers[i].state == ButterflyState::Dancing && s.since >= s.danceFor) part(i);
            }
            s.resting = toward(s.resting, fliers[i].state == ButterflyState::Settled ? 1.f : 0.f, fliers[i].state == ButterflyState::Settled ? 10.f : 16.f, dt);
            if (s.resting < 0.002f) s.resting = 0.f;
            publish(i);
        }
    }

    void draw() {
        const Vector3 one(1.f, 1.f, 1.f);
        Matrix4 whole, piece;
        for (auto& kind : kinds) {
            for (size_t j = 0; j < kind.who.size(); ++j) {
                const Flier& f = fliers[kind.who[j]];
                whole.compose(f.position, f.rotation, one * f.size);
                const auto parts = kind.body->place(f.pose);
                for (int p = 0; p < ButterflyBody::count; ++p) {
                    piece.multiplyMatrices(whole, parts[p]);
                    std::copy(piece.elements.begin(), piece.elements.end(), kind.matrices[p].begin() + static_cast<std::ptrdiff_t>(16 * j));
                }
            }
            for (int p = 0; p < ButterflyBody::count; ++p) {
                kind.meshes[p]->setMatrices(0, kind.who.size(), kind.matrices[p].data());
            }
        }
    }
};

Butterflies::Butterflies(const ButterfliesParams& params): pimpl_(std::make_unique<Impl>(params)) {

    auto& it = *pimpl_;
    std::vector<ButterflySpecies> flying = params.species;
    if (flying.empty()) flying.assign(butterflySpecies.begin(), butterflySpecies.end());

    const int n = std::max(0, params.count);
    it.sims.resize(n);
    it.fliers.resize(n);
    it.kindOf.resize(n);
    std::array<int, 7> kindFor{};
    kindFor.fill(-1);

    for (int i = 0; i < n; ++i) {
        auto& s = it.sims[i];
        auto& f = it.fliers[i];
        f.species = flying[static_cast<size_t>(i) % flying.size()];
        int& k = kindFor[static_cast<size_t>(f.species)];
        if (k < 0) {
            k = static_cast<int>(it.kinds.size());
            it.kinds.emplace_back();
            it.kinds.back().body = butterflyBody(f.species);
        }
        it.kindOf[i] = k;
        it.kinds[static_cast<size_t>(k)].who.push_back(i);

        const auto& traits = butterflyTraits(f.species);
        s.rng = math::Rng((static_cast<std::uint64_t>(params.seed) << 24) ^ (static_cast<std::uint64_t>(i) * 2654435761u + 1u));
        f.size = s.rng.nextFloat(0.92f, 1.07f);
        s.speed = traits.speed * s.rng.nextFloat(0.75f, 1.15f);
        s.beat = traits.beat * s.rng.nextFloat(0.92f, 1.08f);
        s.phase = s.rng.nextFloat();
        s.at = it.anywhere(s.rng);
        s.goal = it.anywhere(s.rng);
        s.goalLeft = s.rng.nextFloat(1.f, 4.f);
        s.yaw = s.rng.nextFloat(-kPi, kPi);
        s.velocity.set(std::sin(s.yaw) * s.speed, 0.f, std::cos(s.yaw) * s.speed);
        s.restIn = s.rng.nextFloat(1.f, 16.f);
    }

    for (auto& kind : it.kinds) {
        for (int p = 0; p < ButterflyBody::count; ++p) {
            auto mesh = InstancedMesh::create(kind.body->geometry[p], kind.body->material[p], kind.who.size());
            mesh->castShadow = p <= ButterflyBody::Trunk;
            mesh->receiveShadow = true;
            mesh->boundingSphere = Sphere(params.center + Vector3(0.f, 0.5f * params.height, 0.f), params.radius * 1.4f + params.height);
            kind.meshes[p] = mesh;
            kind.matrices[p].resize(16 * kind.who.size());
            add(mesh);
        }
    }

    for (int i = 0; i < n; ++i) it.publish(i);
    it.draw();
}

Butterflies::~Butterflies() = default;

std::shared_ptr<Butterflies> Butterflies::create(const ButterfliesParams& params) {

    return std::make_shared<Butterflies>(params);
}

const std::string& Butterflies::type() const {

    static const std::string name = "Butterflies";
    return name;
}

void Butterflies::setGround(std::function<float(float, float)> height) {

    auto& it = *pimpl_;
    it.height = std::move(height);
    for (size_t i = 0; i < it.sims.size(); ++i) {
        auto& s = it.sims[i];
        if (it.fliers[i].state == ButterflyState::Settled) continue;
        // Over the new ground as high as they were over the flat.
        s.at.y = it.ground(s.at.x, s.at.z) + std::max(kFloor, s.at.y - it.params.center.y);
        s.goal = it.anywhere(s.rng);
        it.publish(static_cast<int>(i));
    }
    it.draw();
}

void Butterflies::setFlowers(std::vector<ButterflyFlower> flowers) {

    auto& it = *pimpl_;
    for (int i = 0; i < count(); ++i) {
        const auto state = it.fliers[i].state;
        if (state == ButterflyState::Settled) {
            it.takeOff(i);
        } else if (state == ButterflyState::Landing) {
            it.release(i);
            it.fliers[i].state = ButterflyState::Flying;
        }
        it.fliers[i].flower = -1;
    }
    it.flowers = std::move(flowers);
    it.sitter.assign(it.flowers.size(), -1);
}

void Butterflies::update(float dt) {

    if (!(dt > 0.f)) return;
    pimpl_->step(std::min(dt, 0.05f));
    pimpl_->draw();
}

void Butterflies::startle(const Vector3& from, float radius) {

    auto& it = *pimpl_;
    for (int i = 0; i < count(); ++i) {
        auto& s = it.sims[i];
        const float d = s.at.distanceTo(from);
        if (d > radius) continue;
        Vector3 away = s.at - from;
        away.y = std::abs(away.y) + 0.5f * d;
        away.normalize();
        if (it.fliers[i].state == ButterflyState::Settled) {
            if (s.alarm < 0.f) s.alarm = s.rng.nextFloat(0.f, 0.3f);
        } else {
            if (it.fliers[i].state == ButterflyState::Landing) it.release(i);
            if (it.fliers[i].state == ButterflyState::Dancing) it.part(i);
            it.fliers[i].state = ButterflyState::Flying;
            s.velocity += away * (1.5f * (1.f - 0.5f * d / radius));
            s.goal = s.at + away * 2.f;
            s.goalLeft = 1.5f;
            s.glideLeft = 0.f;
            s.restIn = std::max(s.restIn, 4.f);
        }
    }
}

int Butterflies::count() const {

    return static_cast<int>(pimpl_->fliers.size());
}

const Butterflies::Flier& Butterflies::flier(int i) const {

    return pimpl_->fliers.at(static_cast<size_t>(i));
}

void Butterflies::settle(int i, int flower) {

    auto& it = *pimpl_;
    if (i < 0 || i >= count() || flower < 0 || flower >= static_cast<int>(it.flowers.size())) return;
    it.release(i);
    if (const int other = it.sitter[flower]; other >= 0) it.takeOff(other);
    it.sitter[flower] = i;
    it.fliers[i].flower = flower;
    auto& s = it.sims[i];
    s.partner = -1;
    s.at = it.seatOf(i, flower);
    it.sitDown(i);
    s.resting = 1.f;
    // Wings spread if it ever holds them so, to be seen.
    if (butterflyTraits(it.fliers[i].species).basks) {
        s.wings = Wings::Bask;
        s.rest.raise = 0.1f;
        s.rest.hindRaise = 0.07f;
        s.rest.sweep = 0.08f;
    } else {
        s.rest.raise = s.rest.hindRaise = 1.6f;
        s.rest.sweep = -0.24f;
    }
    s.rest.twist = s.rest.hindSweep = 0.f;
    s.rest.proboscis = it.flowers[flower].nectar ? 1.f : 0.f;
    it.publish(i);
    it.draw();
}

const ButterfliesParams& Butterflies::params() const {

    return pimpl_->params;
}
