#include "threepp/extras/fauna/School.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;

namespace {

    constexpr float PI = math::PI;
    constexpr int kBones = FishRig::count;

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float toward(float x, float to, float dt, float time) { return to + (x - to) * std::exp(-dt / time); }
    inline Vector3 unit(const Vector3& v, const Vector3& otherwise) {

        const float l = v.length();
        return l > 1e-9f ? v * (1.f / l) : otherwise;
    }

    // How a species swims, in lengths of the fish. Set by eye, not measured; that the mackerel's tail goes wider than the
    // saithe's is from Videler and Hess, J. Exp. Biol. 109 (1984).
    struct Stroke {
        float cruise;// lengths a second
        float stride;// lengths a beat of the tail
        float sweep; // of the tail's tip to each side
        float wave;  // length of the wave that runs down the body
        bool glides; // rests between a few beats
        float breath, open;// breaths a second, and how far the mouth opens for one
    };
    Stroke strokeOf(FishSpecies species) {

        switch (species) {
            case FishSpecies::Cod: return {0.7f, 0.62f, 0.085f, 0.95f, true, 0.6f, 0.16f};
            case FishSpecies::Mackerel: return {1.9f, 0.72f, 0.105f, 0.95f, false, 0.f, 0.14f};// it swims with its mouth ajar
            default: return {1.1f, 0.72f, 0.085f, 1.f, false, 0.9f, 0.12f};
        }
    }
    // How far the body swings to the side at x, of the tail's: least a third of the way back.
    inline float envelope(float x) { return 0.28f - 1.10f * x + 1.82f * x * x; }
    inline float envelopeSlope(float x) { return -1.10f + 3.64f * x; }

    struct Trait {// what it was born with
        float girth, pace, phase, breath, drift, rest;
    };

    struct State: School::Swimmer {
        float yaw = 0.f, pitch = 0.f, climb = 0.f;
        float bend = 0.f;    // of the body, to the left: radians over its length
        bool gliding = false;
        float alarm = -1.f;  // when it will notice
        Vector3 flee, slip;  // away from what; and how it is edged aside by the others (m/s)
    };

    // Many copies of a fish in one mesh, each on bones of its own.
    struct Shoal {
        std::shared_ptr<SkinnedMesh> mesh;
        std::vector<int> who;// the fish drawn with each copy, -1 for none

        Shoal(const Fish& fish, std::size_t level, int copies): who(static_cast<std::size_t>(copies), -1) {

            const auto& one = *fish.levels[std::min(level, fish.levels.size() - 1)];
            const auto& position = one.getAttribute<float>("position")->array();
            const auto& normal = one.getAttribute<float>("normal")->array();
            const auto& uv = one.getAttribute<float>("uv")->array();
            const auto& index = one.getAttribute<float>("skinIndex")->array();
            const auto& weight = one.getAttribute<float>("skinWeight")->array();
            const auto& triangles = one.getIndex()->array();
            const auto vertices = position.size() / 3, n = static_cast<std::size_t>(copies);

            std::vector<float> p, m, t, b, w;
            std::vector<unsigned int> tri;
            p.reserve(n * position.size()), m.reserve(n * normal.size()), t.reserve(n * uv.size());
            b.reserve(n * index.size()), w.reserve(n * weight.size()), tri.reserve(n * triangles.size());
            std::vector<std::shared_ptr<Bone>> bones;
            std::vector<Matrix4> inverses;
            const int side = std::max(1, static_cast<int>(std::ceil(std::cbrt(static_cast<float>(copies)))));
            for (std::size_t c = 0; c < n; ++c) {
                // At rest they lie apart, for the renderer that sorts the triangles by where they are.
                const int k = static_cast<int>(c);
                const Vector3 at = Vector3(static_cast<float>(k % side), static_cast<float>(k / side % side), static_cast<float>(k / side / side)) * (1.2f * fish.length);
                for (std::size_t i = 0; i < position.size(); i += 3) p.insert(p.end(), {position[i] + at.x, position[i + 1] + at.y, position[i + 2] + at.z});
                m.insert(m.end(), normal.begin(), normal.end());
                t.insert(t.end(), uv.begin(), uv.end());
                w.insert(w.end(), weight.begin(), weight.end());
                for (const float i : index) b.push_back(i + static_cast<float>(c * kBones));
                for (const auto i : triangles) tri.push_back(i + static_cast<unsigned int>(c * vertices));
                for (const auto& rest : fish.rig.rest) {
                    const Vector3 r = rest + at;
                    auto bone = Bone::create();
                    bone->matrixAutoUpdate = false;
                    bone->matrixWorld->makeTranslation(r.x, r.y, r.z);
                    bones.push_back(bone);
                    inverses.push_back(Matrix4().makeTranslation(-r.x, -r.y, -r.z));
                }
            }
            auto g = BufferGeometry::create();
            g->setIndex(tri);
            g->setAttribute("position", FloatBufferAttribute::create(p, 3));
            g->setAttribute("normal", FloatBufferAttribute::create(m, 3));
            g->setAttribute("uv", FloatBufferAttribute::create(t, 2));
            g->setAttribute("skinIndex", FloatBufferAttribute::create(b, 4));
            g->setAttribute("skinWeight", FloatBufferAttribute::create(w, 4));
            mesh = SkinnedMesh::create(g, fish.material);
            // the bones are placed in the school's frame, not the world's
            mesh->bindMode = SkinnedMesh::BindMode::Detached;
            mesh->bind(Skeleton::create(bones, inverses), Matrix4());
            mesh->castShadow = mesh->receiveShadow = true;
        }
    };

    struct Kind {
        std::vector<int> members;
        std::unique_ptr<Shoal> all, close;
    };

}// namespace

struct School::Impl {

    SchoolParams p;
    Stroke stroke;
    FishRig rig;
    float length = 0.f, cruise = 0.f, radius = 0.f;// of a fish, its speed, and of the school as it likes to be
    std::vector<Trait> traits;
    std::vector<State> now, next;
    std::vector<float> room;    // of each, to what is solid ahead of it
    std::vector<Vector3> away;  // and which way is out
    std::vector<Matrix4> bones;
    std::vector<Kind> kinds;
    std::vector<char> close;
    std::function<float(const Vector3&)> solid;
    double time = 0.;
    float course = 0.f;// how far along its way the point they follow has come
    std::array<float, 3> turns{};
    Vector3 lead, leadWay;

    void wander(float dt) {

        constexpr std::array<float, 3> rate{1.f, 0.61f, 1.27f};
        const std::array<float, 3> reach{0.7f * p.reach.x, 0.6f * p.reach.y, 0.7f * p.reach.z};
        std::array<float, 3> at{}, slope{};
        for (std::size_t i = 0; i < 3; ++i) {
            at[i] = reach[i] * std::sin(rate[i] * course + turns[i]);
            slope[i] = reach[i] * rate[i] * std::cos(rate[i] * course + turns[i]);
        }
        const Vector3 d(slope[0], slope[1], slope[2]);
        const float l = std::max(d.length(), 0.25f * std::max(p.reach.x, p.reach.z) + 1e-3f);
        course += cruise * dt / l;
        lead = p.center + Vector3(at[0], at[1], at[2]);
        leadWay = unit(d, {0.f, 0.f, 1.f});
    }

    // How far a fish is from what is solid, now and where it will be, asked of the host's function on this thread only.
    void look() {

        for (std::size_t i = 0; i < now.size(); ++i) {
            const State& me = now[i];
            room[i] = 1e9f;
            if (!solid) continue;
            const Vector3 ahead = me.position + me.heading * (0.45f * me.length + 0.6f * me.speed);
            const float here = solid(me.position), there = solid(ahead);
            const Vector3& at = here < there ? me.position : ahead;
            room[i] = std::min(here, there);
            if (room[i] > 1.2f * me.length) continue;
            const float e = 0.05f * me.length;
            away[i] = unit(Vector3(solid(at + Vector3(e, 0.f, 0.f)) - room[i], solid(at + Vector3(0.f, e, 0.f)) - room[i], solid(at + Vector3(0.f, 0.f, e)) - room[i]), {0.f, 1.f, 0.f});
        }
    }

    void swim(int number, float dt) {

        const auto i = static_cast<std::size_t>(number);
        const State& me = now[i];
        const Trait& own = traits[i];
        State& to = next[i];
        to = me;
        const float L = me.length;

        // those it minds: the nearest few it can see
        constexpr int most = 6;
        std::array<std::pair<float, std::size_t>, most> near;
        int n = 0;
        const float sight = 6.f * p.spacing * length;
        Vector3 slip, press;
        for (std::size_t j = 0; j < now.size(); ++j) {
            if (j == i) continue;
            const Vector3 d = now[j].position - me.position;
            const float r2 = d.dot(d);
            if (r2 > sight * sight) continue;
            const float r = std::sqrt(r2);
            // side by side they slide off each other before they touch
            const float along = d.dot(me.heading), least = 0.40f * L;
            const Vector3 across = d - me.heading * along;
            const float beside = across.length();
            if (std::abs(along) < 0.75f * L && beside < least) {
                const Vector3 off = unit(across, {j < i ? 1.f : -1.f, 0.f, 0.f}) * -1.f;
                slip += off * (1.f - beside / least);
                // and give way at once where the bodies would meet
                if (const float touch = 0.20f * L * std::sqrt(1.f - std::pow(along / (0.75f * L), 2.f)); beside < touch) press += off * (touch - beside);
            }
            if (along < -0.85f * r) continue;// behind it
            int k = n < most ? n++ : most;
            if (k == most && r >= near[most - 1].first) continue;
            k = std::min(k, most - 1);
            while (k > 0 && near[static_cast<std::size_t>(k - 1)].first > r) near[static_cast<std::size_t>(k)] = near[static_cast<std::size_t>(k - 1)], --k;
            near[static_cast<std::size_t>(k)] = {r, j};
        }

        Vector3 want = me.heading * 0.6f;
        float others = 0.f, weight = 0.f;
        const float keep = 1.7f * p.spacing * length;// they give in to each other: it comes out at the spacing
        for (int k = 0; k < n; ++k) {
            const auto [r, j] = near[static_cast<std::size_t>(k)];
            const State& it = now[j];
            const Vector3 d = (it.position - me.position) * (1.f / std::max(r, 1e-4f));
            if (r < keep) want += d * (-3.f * (1.f - r / keep));
            else want += d * (0.22f * saturate((r - 1.15f * keep) / keep));
            // the first two count the most
            const float w = k < 2 ? 1.f : 0.4f;
            want += it.heading * (0.35f * w);
            others += it.speed * w, weight += w;
        }

        const Vector3 there = lead - me.position;
        const float far = there.length();
        want += there * (0.9f * std::min(far / radius, 1.5f) / std::max(far, 1e-3f)) + leadWay * 0.8f;

        // a will of its own
        const float t = static_cast<float>(time);
        const Vector3 left(std::cos(me.yaw), 0.f, -std::sin(me.yaw));
        want += left * (0.30f * std::sin(0.53f * t * own.pace + own.phase) + 0.15f * std::sin(1.31f * t + 2.f * own.phase));
        want.y += 0.12f * std::sin(0.37f * t + own.drift);

        const Vector3 out = me.position - p.center;
        const Vector3 q(out.x / std::max(p.reach.x, 0.1f), out.y / std::max(p.reach.y, 0.1f), out.z / std::max(p.reach.z, 0.1f));
        if (const float over = q.length(); over > 1.f) want += out * (-std::min(3.f * (over - 1.f), 3.f) / std::max(out.length(), 1e-3f));

        // off at the alarm
        if (me.alarm >= 0.f && t >= me.alarm) to.fear = 1.f, to.alarm = -1.f;
        else to.fear = me.fear * std::exp(-dt / 0.8f);
        const float fear = to.fear;
        if (fear > 0.02f) want = want * (1.f - 0.8f * fear) + me.flee * (6.f * fear);

        want.y *= 0.55f;// they go up and down less readily than about
        const float top = p.surface - me.position.y - 0.25f * L;
        if (top < 0.6f * L) want.y -= 3.f * (1.f - top / (0.6f * L));
        if (const float gap = room[i] - 0.18f * L, margin = 0.9f * L; gap < margin) {
            const Vector3& o = away[i];
            const float into = want.dot(o);
            if (into < 0.f) want -= o * (into * saturate(1.5f * (1.f - gap / margin)));
            want += o * (4.f * (1.f - std::max(gap, 0.f) / margin));
        }

        // turn
        const float level = std::hypot(want.x, want.z);
        const float error = std::remainder(std::atan2(want.x, want.z) - me.yaw, 2.f * PI);
        const float quick = mix(1.8f, 9.f, fear);
        to.turn = toward(me.turn, std::clamp(2.2f * error, -quick, quick), dt, mix(0.28f, 0.06f, fear));
        to.yaw = std::remainder(me.yaw + to.turn * dt, 2.f * PI);
        const float climb = std::clamp(std::atan2(want.y, std::max(level, 0.3f)), -0.6f, 0.6f);
        to.climb = toward(me.climb, std::clamp(2.f * (climb - me.pitch), -1.2f, 1.2f), dt, 0.25f);
        to.pitch = std::clamp(me.pitch + to.climb * dt, -0.75f, 0.75f);
        to.heading.set(std::sin(to.yaw) * std::cos(to.pitch), std::sin(to.pitch), std::cos(to.yaw) * std::cos(to.pitch));

        // speed: the others', its own, and more to catch up
        const float behind = std::clamp(there.dot(leadWay) / radius, -1.f, 1.f);
        float speed = cruise * own.pace * (1.f + 0.30f * behind);
        if (weight > 0.f) speed = mix(speed, others / weight, 0.5f);
        speed = mix(speed, 6.f * L, fear);
        if (stroke.glides) {
            if (me.gliding ? me.speed < 0.80f * speed || fear > 0.05f : me.speed > 1.12f * speed) to.gliding = !me.gliding;
            if (!to.gliding) speed *= 1.25f;// it swims past what it needs, then rests
        }
        const float before = me.speed;
        if (to.gliding) to.speed = me.speed * std::exp(-dt / (2.4f * own.rest));
        else to.speed = me.speed + std::clamp(speed - me.speed, -0.8f * L * dt, mix(1.2f, 26.f, fear) * L * dt);

        // the tail that makes it
        const float work = to.gliding ? 0.f : 0.55f + 0.45f * std::sqrt(to.speed / std::max(cruise, 1e-3f)) + 0.35f * std::max((to.speed - before) / (L * dt), 0.f);
        to.effort = toward(me.effort, std::min(work, 1.7f), dt, to.gliding ? 0.35f : 0.15f);
        const float rate = std::max(to.speed, 0.25f * L) / (stroke.stride * L);
        to.beat = me.beat + rate * dt * (to.gliding ? saturate(2.f * to.effort) : 1.f);
        const float bend = std::clamp(to.turn * L / std::max(to.speed, 0.4f * L), -1.7f, 1.7f);
        to.bend = toward(me.bend, bend, dt, 0.10f);

        to.slip = me.slip + (slip * (2.2f * L) - me.slip) * (1.f - std::exp(-dt / 0.20f));
        to.position = me.position + (to.heading * to.speed + to.slip) * dt + press * std::min(8.f * dt, 0.5f);
        to.position.y = std::min(to.position.y, p.surface - 0.15f * L);
    }

    void step(float dt) {

        time += dt;
        wander(dt);
        look();
        ThreadPool::shared().parallelFor(0, static_cast<int>(now.size()), [&](int i) { swim(i, dt); }, 16);
        if (solid) {
            // whatever they meant to do, none goes in
            for (auto& s : next) {
                const float least = 0.10f * s.length, d = solid(s.position);
                if (d >= least) continue;
                const float e = 0.05f * s.length;
                const Vector3& at = s.position;
                s.position += unit(Vector3(solid(at + Vector3(e, 0.f, 0.f)) - d, solid(at + Vector3(0.f, e, 0.f)) - d, solid(at + Vector3(0.f, 0.f, e)) - d), {0.f, 1.f, 0.f}) * (least - d);
            }
        }
        std::swap(now, next);
    }

    // The bones of a fish: its middle line swings with the wave and lies along the way it has come.
    void pose(int fish) {

        const auto f = static_cast<std::size_t>(fish);
        const State& s = now[f];
        const Trait& own = traits[f];
        const float L = s.length, size = s.length / length;
        const float roll = std::clamp(-0.10f * s.turn, -0.3f, 0.3f);
        const float cy = std::cos(s.yaw), sy = std::sin(s.yaw), cp = std::cos(s.pitch), sp = std::sin(s.pitch), cr = std::cos(roll), sr = std::sin(roll);
        const Vector3 Z(sy * cp, sp, cy * cp), X0(cy, 0.f, -sy), Y0(-sy * sp, cp, -cy * sp);
        const Vector3 X = X0 * cr + Y0 * sr, Y = Y0 * cr - X0 * sr;

        constexpr int S = FishRig::spine;
        constexpr float middle = 0.36f;// what the wave and the bend are measured from
        const float beat = 2.f * PI * (s.beat - std::floor(s.beat)) + own.phase, k = 2.f * PI / stroke.wave, sweep = stroke.sweep * s.effort;
        const auto side = [&](float x) { return sweep * envelope(x) * std::sin(k * x - beat) + 0.5f * s.bend * (x - middle) * (x - middle); };
        const auto slope = [&](float x) { return sweep * (envelopeSlope(x) * std::sin(k * x - beat) + envelope(x) * k * std::cos(k * x - beat)) + s.bend * (x - middle); };

        std::array<float, S> x{}, turn{}, across{}, along{};
        for (std::size_t i = 0; i < S; ++i) x[i] = 0.5f - rig.rest[i].z / length, turn[i] = std::atan(slope(x[i]));
        // from the second joint both ways, by the lengths between them, which do not change
        across[1] = side(x[1]), along[1] = 0.5f - x[1];
        for (std::size_t i = 2; i < S; ++i) {
            const float a = 0.5f * (turn[i] + turn[i - 1]), l = x[i] - x[i - 1];
            across[i] = across[i - 1] + l * std::sin(a), along[i] = along[i - 1] - l * std::cos(a);
        }
        const float a = 0.5f * (turn[0] + turn[1]), l = x[1] - x[0];
        across[0] = across[1] - l * std::sin(a), along[0] = along[1] + l * std::cos(a);

        const float wide = size * own.girth, tall = size * mix(1.f, own.girth, 0.6f);
        Matrix4* to = &bones[f * kBones];
        const auto set = [](Matrix4& m, const Vector3& x, const Vector3& y, const Vector3& z, const Vector3& at) {
            m.set(x.x, y.x, z.x, at.x, x.y, y.y, z.y, at.y, x.z, y.z, z.z, at.z, 0.f, 0.f, 0.f, 1.f);
        };
        for (std::size_t i = 0; i < S; ++i) {
            // turned so that what points aft goes to the side with the slope
            const float c = std::cos(turn[i]), n = -std::sin(turn[i]);
            set(to[i], (X * c - Z * n) * wide, Y * tall, (X * n + Z * c) * size, s.position + (X * across[i] + Z * along[i]) * L);
        }

        const float breath = stroke.breath > 0.f ? 0.5f - 0.5f * std::cos(2.f * PI * (stroke.breath * own.pace * static_cast<float>(std::fmod(time, 600.)) + own.breath)) : 0.8f;
        const float open = rig.gape * std::min(stroke.open * breath + 0.35f * s.fear, 1.f);
        const float c = std::cos(turn[0]), n = -std::sin(turn[0]);
        const Vector3 A = X * c - Z * n, C = X * n + Z * c;
        const Vector3 d = rig.rest[FishRig::jaw] - rig.rest[0];
        const Vector3 at = s.position + (X * across[0] + Z * along[0]) * L + Y * (d.y * tall) + C * (d.z * size);
        for (const auto& [bone, by] : {std::pair{FishRig::jaw, open}, std::pair{FishRig::snout, FishRig::lift * open}}) {
            const float cb = std::cos(by), sb = std::sin(by);
            set(to[bone], A * wide, (Y * cb + C * sb) * tall, (C * cb - Y * sb) * size, at);
        }
    }

    // Which are drawn finer: those nearest to the eye, and one that already is stays so a little longer.
    void pick(const Vector3& eye) {

        const float reach = 9.f * length;// up to there the rings of the coarser one are over 3 pixels apart
        for (auto& kind : kinds) {
            if (!kind.close) continue;
            std::vector<std::pair<float, int>> near;
            for (const int i : kind.members) {
                const float d = now[static_cast<std::size_t>(i)].position.distanceTo(eye) * (close[static_cast<std::size_t>(i)] ? 0.85f : 1.f);
                if (d < reach) near.emplace_back(d, i);
            }
            auto& who = kind.close->who;
            const auto n = std::min(near.size(), who.size());
            std::partial_sort(near.begin(), near.begin() + static_cast<std::ptrdiff_t>(n), near.end());
            near.resize(n);
            for (int& w : who) {
                if (w < 0) continue;
                const auto it = std::find_if(near.begin(), near.end(), [&](const auto& c) { return c.second == w; });
                if (it != near.end()) near.erase(it);// it stays where it is
                else close[static_cast<std::size_t>(w)] = 0, w = -1;
            }
            for (const auto& [d, i] : near) {
                *std::find(who.begin(), who.end(), -1) = i;
                close[static_cast<std::size_t>(i)] = 1;
            }
        }
    }

    void draw() {

        ThreadPool::shared().parallelFor(0, static_cast<int>(now.size()), [&](int i) { pose(i); }, 16);
        const auto hang = [&](Shoal& shoal, bool finer) {
            auto& skeleton = *shoal.mesh->skeleton;
            for (std::size_t c = 0; c < shoal.who.size(); ++c) {
                const int i = shoal.who[c];
                const bool here = i >= 0 && (finer || !close[static_cast<std::size_t>(i)]);
                for (std::size_t b = 0; b < kBones; ++b) {
                    auto& m = *skeleton.bones[c * kBones + b]->matrixWorld;
                    if (here) {
                        m = bones[static_cast<std::size_t>(i) * kBones + b];
                    } else {
                        // shrunk to nothing, in among the others
                        const Vector3 at = i >= 0 ? now[static_cast<std::size_t>(i)].position : now.front().position;
                        m.makeScale(0.f, 0.f, 0.f).setPosition(at);
                    }
                }
            }
        };
        for (auto& kind : kinds) {
            hang(*kind.all, false);
            if (kind.close) hang(*kind.close, true);
        }
    }
};

School::School(const SchoolParams& params): pimpl_(std::make_unique<Impl>()) {

    name = "School";
    auto& d = *pimpl_;
    d.p = params;
    d.p.count = std::clamp(d.p.count, 1, 4096);
    d.p.kinds = std::clamp(d.p.kinds, 1, d.p.count);
    d.p.level = std::clamp(d.p.level, 0, 3);
    d.p.spacing = std::max(d.p.spacing, 0.3f);
    d.p.fish.rig = true;
    d.p.fish.mouthMorph = false;
    const auto n = static_cast<std::size_t>(d.p.count);
    d.stroke = strokeOf(d.p.fish.species);
    d.length = d.p.fish.length > 0.f ? d.p.fish.length : usualLength(d.p.fish.species);
    d.p.fish.length = d.length;
    d.cruise = d.p.speed > 0.f ? d.p.speed : d.stroke.cruise * d.length;
    d.radius = 0.75f * d.p.spacing * d.length * std::cbrt(static_cast<float>(d.p.count));

    math::Rng rng(d.p.fish.seed * 7919u + 17u);
    for (auto& a : d.turns) a = rng.nextFloat(0.f, 2.f * PI);
    d.wander(0.f);

    d.traits.resize(n);
    d.now.resize(n);
    d.next.resize(n);
    d.room.assign(n, 1e9f);
    d.away.resize(n);
    d.bones.resize(n * kBones);
    d.close.assign(n, 0);
    const float yaw = std::atan2(d.leadWay.x, d.leadWay.z);
    for (std::size_t i = 0; i < n; ++i) {
        auto& own = d.traits[i];
        auto& s = d.now[i];
        // about normal, without a tail
        float g = -3.f;
        for (int k = 0; k < 6; ++k) g += rng.nextFloat();
        s.length = d.length * std::max(1.f + d.p.lengthSpread * std::sqrt(2.f) * g, 0.4f);
        own.girth = rng.nextFloat(0.93f, 1.08f);
        own.pace = rng.nextFloat(0.93f, 1.07f);
        own.phase = rng.nextFloat(0.f, 2.f * PI);
        own.breath = rng.nextFloat();
        own.drift = rng.nextFloat(0.f, 2.f * PI);
        own.rest = rng.nextFloat(0.8f, 1.3f);
        // in a loose cloud, longer than it is high
        Vector3 at;
        do at.set(rng.nextFloat(-1.f, 1.f), rng.nextFloat(-1.f, 1.f), rng.nextFloat(-1.f, 1.f));
        while (at.length() > 1.f);
        const Vector3 lies(at.x * 1.1f, at.y * std::min(0.7f, d.p.reach.y / d.radius), at.z * 1.5f);
        s.position = d.lead + Vector3(lies.x * std::cos(yaw) + lies.z * std::sin(yaw), lies.y, lies.z * std::cos(yaw) - lies.x * std::sin(yaw)) * d.radius;
        s.position.y = std::min(s.position.y, d.p.surface - 0.3f * s.length);
        s.yaw = yaw + rng.nextFloat(-0.2f, 0.2f);
        s.heading.set(std::sin(s.yaw), 0.f, std::cos(s.yaw));
        s.speed = d.cruise * own.pace;
        s.beat = rng.nextFloat();
    }
    // They find their places before anyone looks.
    for (int i = 0; i < 90; ++i) d.step(1.f / 30.f);

    d.kinds.resize(static_cast<std::size_t>(d.p.kinds));
    for (std::size_t i = 0; i < n; ++i) d.kinds[i % d.kinds.size()].members.push_back(static_cast<int>(i));
    const int finer = d.p.level > 0 ? (d.p.closeUps + d.p.kinds - 1) / d.p.kinds : 0;
    for (std::size_t k = 0; k < d.kinds.size(); ++k) {
        auto& kind = d.kinds[k];
        auto one = d.p.fish;
        one.seed = d.p.fish.seed * 64u + k;
        const Fish fish = makeFish(one);
        d.rig = fish.rig;
        kind.all = std::make_unique<Shoal>(fish, static_cast<std::size_t>(d.p.level), static_cast<int>(kind.members.size()));
        kind.all->who = kind.members;
        kind.all->mesh->name = "Fish";
        add(kind.all->mesh);
        if (const int most = std::min(finer, static_cast<int>(kind.members.size())); most > 0) {
            kind.close = std::make_unique<Shoal>(fish, static_cast<std::size_t>(d.p.level - 1), most);
            kind.close->mesh->name = "Fish, close";
            add(kind.close->mesh);
        }
    }
    d.draw();
}

School::~School() = default;

std::shared_ptr<School> School::create(const SchoolParams& params) { return std::make_shared<School>(params); }

const std::string& School::type() const {

    static const std::string typeName = "School";
    return typeName;
}

void School::update(float dt, const Camera* camera) {

    auto& d = *pimpl_;
    if (!(dt > 0.f)) return;
    dt = std::min(dt, 0.25f);// after a hitch they go on from where they were
    const int steps = std::max(1, static_cast<int>(std::ceil(dt * 30.f - 1e-3f)));
    for (int i = 0; i < steps; ++i) d.step(dt / static_cast<float>(steps));
    if (camera) {
        Vector3 eye;
        eye.setFromMatrixPosition(*camera->matrixWorld);
        d.pick(eye.applyMatrix4(Matrix4().copy(*matrixWorld).invert()));
    }
    d.draw();
}

void School::setSolids(std::function<float(const Vector3&)> distance) { pimpl_->solid = std::move(distance); }

void School::frighten(const Vector3& from, float radius) {

    auto& d = *pimpl_;
    for (auto& s : d.now) {
        const Vector3 off = s.position - from;
        const float r = off.length();
        if (r > radius) continue;
        s.flee = unit(Vector3(off.x, 0.4f * off.y, off.z), s.heading);
        s.alarm = static_cast<float>(d.time) + 0.04f + r / 9.f;
    }
}

int School::count() const { return static_cast<int>(pimpl_->now.size()); }
const School::Swimmer& School::swimmer(int i) const { return pimpl_->now.at(static_cast<std::size_t>(i)); }
const Matrix4& School::bone(int fish, int bone) const { return pimpl_->bones.at(static_cast<std::size_t>(fish) * kBones + static_cast<std::size_t>(bone)); }
const SchoolParams& School::params() const { return pimpl_->p; }
