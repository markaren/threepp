#include "threepp/extras/fauna/SoftFish.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace threepp;
using namespace threepp::fauna;

namespace {

    constexpr float PI = math::PI;

    inline float mix(float a, float b, float t) { return a + (b - a) * t; }
    inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
    inline float ramp(float from, float to, float x) {

        const float t = saturate((x - from) / (to - from));
        return t * t * (3.f - 2.f * t);
    }

    // Three of every species: some thin, some fat, some with the mouth open, their fins as they happened to dry.
    std::vector<FishParams> mixedCatch(std::uint64_t seed) {

        math::Rng rng(seed * 7u + 5u);
        std::vector<FishParams> kinds;
        for (int i = 0; i < 9; ++i) {
            FishParams p;
            p.species = static_cast<FishSpecies>(i % 3);
            p.seed = seed * 9u + static_cast<std::uint64_t>(i);
            p.length = usualLength(p.species) * rng.nextFloat(0.88f, 1.12f);
            p.condition = rng.nextFloat(0.88f, 1.15f);
            p.spread = rng.nextFloat(0.05f, 0.5f);
            p.mouth = std::max(rng.nextFloat(-0.25f, 0.55f), 0.f);
            kinds.push_back(p);
        }
        return kinds;
    }

    // The same map of all the kinds side by side, `across` of them each way: square, so that the slopes of a normal map keep
    // their proportions.
    std::shared_ptr<DataTexture> sideBySide(const std::vector<std::shared_ptr<Texture>>& maps, int across, bool srgb) {

        const auto size = static_cast<std::size_t>(maps.front()->image().width()), n = static_cast<std::size_t>(across), all = size * n;
        std::vector<unsigned char> to(4 * all * all, 0);
        for (std::size_t k = 0; k < maps.size(); ++k) {
            const auto& from = maps[k]->image().data<unsigned char>();
            for (std::size_t y = 0; y < size; ++y) {
                std::copy_n(from.data() + 4 * size * y, 4 * size, to.data() + 4 * (all * (k / n * size + y) + k % n * size));
            }
        }
        auto t = DataTexture::create(ImageData{std::move(to)}, static_cast<unsigned int>(all), static_cast<unsigned int>(all));
        texgen::finishTexture(t, srgb, false, 8);
        return t;
    }

    // How many times stiffer than its flesh a fish of length 1 is at a point, seen from its middle: the skull with the gill
    // covers, the spine from there to the tail, and the rays of the tail fin.
    float bones(const Vector3& p) {

        const float skull = 60.f * ramp(0.25f, 0.30f, p.z), rays = 5.f * ramp(-0.30f, -0.36f, p.z);
        const float spine = 60.f * std::exp(-(p.x * p.x + p.y * p.y) / (0.028f * 0.028f));
        return 1.f + std::max({skull, spine, rays});
    }

    struct Flopper {
        Vector3 rest;     // where its middle is in the geometry
        int hold = -1;    // the frame that keeps it out of the way until it is put somewhere
        math::Rng rng;
        float stamina = 1.f;
        float wait = 0.f;              // until it beats again (s)
        float since = 0.f, lasts = 0.f;// the bout it is at: how long already, and how long in all (s)
        float bend = 0.f, hard = 0.f, rate = 0.f;// 1/m, Pa and beats a second of it
        float beat = 0.f;              // rad
    };

    // The tail and the head of a fish on land go to the same side almost together: a fifth of a wave along the body.
    constexpr float kWave = 0.2f;
    constexpr float kBend = 3.0f;  // rad, from the head to the tail
    constexpr float kHard = 8e5f; // Pa: of the muscle of a fresh one, on top of its flesh
    constexpr float kSnap = 0.3f; // the body stays bent for a moment and snaps over to the other side

}// namespace

SoftMesh::Params SoftFishParams::usualFlesh() {

    SoftMesh::Params p;
    p.cells = 14;            // stiffness gets through large cells in fewer sweeps
    p.youngsModulus = 3.5e4f;// so that a limp one hangs as a limp fish does
    p.viscosity = 0.03f;     // it gives and does not quiver
    p.iterations = 3;
    p.maxSubstep = 1.f / 1200.f;// as hard as the muscle is, sound has to get through it
    p.damping = 6.f;
    p.rolling = 8.f;         // nor does it rock on what it hangs over
    p.partContact = true;
    return p;
}

struct SoftFish::Impl {

    SoftFishParams p;
    std::shared_ptr<SoftMesh> body;
    std::vector<Individual> fish;
    std::vector<Flopper> ways;

    explicit Impl(const SoftFishParams& params): p(params) {

        p.count = std::max(p.count, 1);
        if (p.kinds.empty()) p.kinds = mixedCatch(p.seed);
        const auto count = static_cast<std::size_t>(p.count);
        if (p.kinds.size() > count) p.kinds.resize(count);
        std::vector<Fish> kinds;
        std::vector<std::shared_ptr<Texture>> colour, slope, surface;
        for (auto& kind : p.kinds) {
            kind.textureSize = p.textureSize;
            kind.mouthMorph = kind.rig = false;// it is bent by its flesh
            kinds.push_back(makeFish(kind));
            const auto& m = *kinds.back().material;
            colour.push_back(m.map), slope.push_back(m.normalMap), surface.push_back(m.roughnessMap);
        }
        const int across = static_cast<int>(std::ceil(std::sqrt(static_cast<float>(kinds.size())) - 1e-4f));
        const auto material = kinds.front().material;
        if (across > 1) {
            material->map = sideBySide(colour, across, true);
            material->normalMap = sideBySide(slope, across, false);
            material->roughnessMap = material->metalnessMap = material->aoMap = sideBySide(surface, across, false);
        }

        const math::Rng seeds(p.seed);
        float longest = 0.f;
        for (std::size_t i = 0; i < count; ++i) {
            const auto kind = i % kinds.size();
            Flopper way;
            way.rng = seeds.fork(i);
            const float size = std::clamp(way.rng.nextGaussian(1.f, p.lengthSpread), 1.f - 2.5f * p.lengthSpread, 1.f + 2.5f * p.lengthSpread);
            way.stamina = std::max(p.stamina, 1e-3f) * way.rng.nextFloat(0.6f, 1.4f);
            way.wait = way.rng.nextFloat(0.f, 0.25f);
            Individual one;
            one.species = p.kinds[kind].species;
            one.kind = static_cast<int>(kind);
            one.length = kinds[kind].length * size;
            one.mass = kinds[kind].mass * size * size * size;
            longest = std::max(longest, one.length);
            fish.push_back(one);
            ways.push_back(way);
        }

        std::vector<float> position, normal, uv, part;
        std::vector<unsigned int> triangles;
        const int side = std::max(1, static_cast<int>(std::ceil(std::cbrt(static_cast<float>(count)) - 1e-4f)));
        for (std::size_t i = 0; i < count; ++i) {
            const auto& kind = kinds[static_cast<std::size_t>(fish[i].kind)];
            const auto& g = *kind.levels[std::min(static_cast<std::size_t>(std::max(p.level, 0)), kind.levels.size() - 1)];
            const auto& at = g.getAttribute<float>("position")->array();
            const auto& n = g.getAttribute<float>("normal")->array();
            const auto& t = g.getAttribute<float>("uv")->array();
            // At rest they lie apart, for the renderer that sorts the triangles by where they are.
            const int k = static_cast<int>(i);
            const Vector3 rest = ways[i].rest = Vector3(static_cast<float>(k % side), static_cast<float>(k / side % side), static_cast<float>(k / side / side)) * (1.2f * longest);
            const float size = fish[i].length / kind.length;
            const float left = static_cast<float>(fish[i].kind % across), low = static_cast<float>(fish[i].kind / across);
            const auto first = static_cast<unsigned int>(position.size() / 3);
            for (std::size_t v = 0; v < at.size(); v += 3) position.insert(position.end(), {rest.x + size * at[v], rest.y + size * at[v + 1], rest.z + size * at[v + 2]});
            for (std::size_t v = 0; v < t.size(); v += 2) uv.insert(uv.end(), {(left + t[v]) / static_cast<float>(across), (low + t[v + 1]) / static_cast<float>(across)});
            for (const auto v : g.getIndex()->array()) triangles.push_back(first + v);
            normal.insert(normal.end(), n.begin(), n.end());
            part.resize(position.size() / 3, static_cast<float>(i));
        }
        auto g = BufferGeometry::create();
        g->setIndex(triangles);
        g->setAttribute("position", FloatBufferAttribute::create(position, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setAttribute("part", FloatBufferAttribute::create(part, 1));
        auto flesh = p.flesh;
        if (!flesh.firmness) {
            flesh.firmness = [&](const Vector3& x) {
                const auto at = [&](float along) { return std::clamp(static_cast<int>(std::lround(along / (1.2f * longest))), 0, side - 1); };
                const auto i = std::min(static_cast<std::size_t>(at(x.x) + side * (at(x.y) + side * at(x.z))), count - 1);
                return bones((x - ways[i].rest) * (1.f / fish[i].length));
            };
        }
        body = SoftMesh::create(g, material, flesh);
        body->name = "Flesh";
        body->castShadow = body->receiveShadow = true;

        // Nothing to see of them yet: each is held shrunk to a point, far below.
        const Matrix4 away = Matrix4().makeScale(0.f, 0.f, 0.f).setPosition(0.f, -100.f, 0.f);
        for (std::size_t i = 0; i < count; ++i) {
            const Vector3 rest = ways[i].rest;
            const float reach = 0.6f * longest;
            ways[i].hold = body->pin([rest, reach](const Vector3& x) { return std::abs(x.x - rest.x) < reach && std::abs(x.y - rest.y) < reach && std::abs(x.z - rest.z) < reach; }, away);
            auto& muscle = body->muscles[i];
            fish[i].center = body->center(static_cast<int>(i)) - rest;
            muscle.origin = rest;
            muscle.axis.set(0.f, 0.f, 1.f);
            muscle.side.set(1.f, 0.f, 0.f);
            muscle.waveNumber = 2.f * PI * kWave / fish[i].length;
        }
        body->place(away);
    }

    // What the muscle of a fish does for the next dt.
    void flop(std::size_t i, float dt) {

        auto& one = fish[i];
        auto& way = ways[i];
        auto& muscle = body->muscles[i];
        one.life = std::max(one.life - dt / way.stamina, 0.f);
        muscle.curvature = muscle.stiffness = 0.f;
        if (way.since >= way.lasts) {
            if (one.life <= 0.f || p.vigour <= 0.f) return;
            way.wait -= dt;
            if (way.wait > 0.f) return;
            // The next bout: a few hard slaps while it is fresh, a twitch at the end.
            const float beats = std::round(mix(1.f, way.rng.nextFloat(1.f, 3.5f), one.life));
            const float power = p.vigour * mix(0.3f, 1.f, one.life) * way.rng.nextFloat(0.7f, 1.f);
            way.rate = 3.6f * std::sqrt(0.5f / one.length) * mix(0.55f, 1.f, one.life) * way.rng.nextFloat(0.85f, 1.15f);
            way.since = 0.f;
            way.lasts = beats / way.rate;
            way.bend = (way.rng.nextFloat() < 0.5f ? -1.f : 1.f) * kBend * power / one.length;
            way.hard = kHard * power;
            way.wait = way.rng.nextFloat(0.5f, 1.8f) * mix(2.5f, 1.f, one.life);
            way.beat = -0.5f * PI;
        }
        way.since += dt;
        way.beat += 2.f * PI * way.rate * dt;
        muscle.phase = way.beat - kSnap * std::sin(2.f * way.beat);
        const float pull = ramp(0.f, 0.06f, way.since) * ramp(way.lasts, way.lasts - 0.12f, way.since);
        muscle.curvature = way.bend * pull;
        muscle.stiffness = way.hard * pull;
    }
};

SoftFish::SoftFish(const SoftFishParams& params): pimpl_(std::make_unique<Impl>(params)) {

    name = "SoftFish";
    add(pimpl_->body);
}

std::shared_ptr<SoftFish> SoftFish::create(const SoftFishParams& params) { return std::make_shared<SoftFish>(params); }

const std::string& SoftFish::type() const {

    static const std::string typeName = "SoftFish";
    return typeName;
}

void SoftFish::place(int fish, const Matrix4& pose, const Vector3& velocity) {

    auto& m = *pimpl_;
    auto& one = m.fish.at(static_cast<std::size_t>(fish));
    const auto& way = m.ways[static_cast<std::size_t>(fish)];
    if (!one.placed) m.body->release(way.hold);
    one.placed = true;
    m.body->place(Matrix4(pose).multiply(Matrix4().makeTranslation(-way.rest.x, -way.rest.y, -way.rest.z)), fish, velocity);
}

void SoftFish::update(float dt) {

    if (!(dt > 0.f)) return;
    dt = std::min(dt, 0.1f);
    auto& m = *pimpl_;
    for (std::size_t i = 0; i < m.fish.size(); ++i) {
        if (m.fish[i].placed) m.flop(i, dt);
    }
    m.body->step(dt);
}

int SoftFish::count() const { return static_cast<int>(pimpl_->fish.size()); }

const SoftFish::Individual& SoftFish::fish(int i) const { return pimpl_->fish.at(static_cast<std::size_t>(i)); }

void SoftFish::setLife(int fish, float life) { pimpl_->fish.at(static_cast<std::size_t>(fish)).life = saturate(life); }

const std::shared_ptr<SoftMesh>& SoftFish::body() const { return pimpl_->body; }

const SoftFishParams& SoftFish::params() const { return pimpl_->p; }

SoftFish::~SoftFish() = default;
