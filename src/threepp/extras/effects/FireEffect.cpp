
#include "threepp/extras/effects/FireEffect.hpp"

#include "threepp/math/Rng.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;

namespace {

    constexpr float kTau = 6.28318530718f;

    // ── Per-slot hash. NO RNG OBJECT, NO STATE ──────────────────────────────
    // A slot's numbers must be a pure function of (seed, slot, stream) so that
    // update(t) can be called at any t, in any order, in any process, and
    // produce the same field. A std::mt19937 walked once per frame would give
    // the same VISUAL result and none of that, and would also make the emitter
    // order-dependent — which is exactly the property the device emitter (plan
    // F2) cannot have, since its threads run in whatever order they run in.
    // The hash itself is math::Rng's counter mode; this alias keeps call
    // sites short.
    inline float rnd01(std::uint32_t seed, std::uint32_t slot, std::uint32_t stream) {
        return math::Rng::hash01(seed, slot, stream);
    }

    // Fractional part in [0,1) for a possibly-negative argument. std::fmod
    // keeps the sign, which would make a negative t run the cycle backwards
    // from a discontinuity at 0.
    inline float frac01(float x) { return x - std::floor(x); }

    // ── THE EDDIES ──────────────────────────────────────────────────────────
    // A smooth random vector at every point of a repeating lattice. Read at a
    // parcel's MATERIAL coordinates (where in the source it left, and when) it
    // moves two parcels that left together the same way, and that is the whole
    // trick: neighbours stay neighbours while the stream they are in folds, and
    // folds are what billows and wisps are. A wobble drawn per parcel has the
    // same size and none of it: it only blurs.
    class Eddies {

    public:
        Eddies(): at_(static_cast<std::size_t>(side) * side * side * 4) {
            for (std::uint32_t i = 0; i < at_.size() / 4; ++i) {
                for (std::uint32_t k = 0; k < 3; ++k) {
                    // Two uniforms make a hump, so strong eddies are the rare ones.
                    at_[i * 4 + k] = 2.4f * (rnd01(0x5EDD1E5u, i, 2u * k) + rnd01(0x5EDD1E5u, i, 2u * k + 1u) - 1.f);
                }
            }
        }

        // Adds `gain` times the vector at (x, y, z) to `out`.
        void add(float x, float y, float z, float gain, float out[3]) const {
            const float fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
            const int ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
            const float u = ease(x - fx), v = ease(y - fy), w = ease(z - fz);
            for (int c = 0; c < 8; ++c) {
                const float* a = &at_[4u * static_cast<std::size_t>((((iz + (c >> 2)) & (side - 1)) * side + ((iy + ((c >> 1) & 1)) & (side - 1))) * side + ((ix + (c & 1)) & (side - 1)))];
                const float share = gain * ((c & 1) ? u : 1.f - u) * ((c & 2) ? v : 1.f - v) * ((c & 4) ? w : 1.f - w);
                for (int k = 0; k < 3; ++k) out[k] += share * a[k];
            }
        }

    private:
        static constexpr int side = 32;
        std::vector<float> at_;

        static float ease(float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
    };

    const Eddies& eddies() {
        static const Eddies made;
        return made;
    }

    // One smoke parcel's life, s.
    constexpr float kSmokeLife = 5.f;

    // The plume's half-width at the age fraction s: ~sqrt(t), for a plume goes
    // on spreading long after it has stopped climbing.
    float smokeWidth(const FireEffect::Params& p, float s) {
        return 0.42f * p.radius + p.smokeSpread * std::pow(s, 0.55f);
    }

}// namespace

// ── The blackbody hue ───────────────────────────────────────────────────────
// Same two fitted curves as blackbodyRGB() in shaders/particle_density.glsl,
// same coefficients, WITHOUT that function's (T/2000K)^4 magnitude: a light
// wants a colour and carries its brightness in `intensity`. Red is the maximum
// channel over the whole 700-6500 K range the fit covers, which is why the
// normalisation is simply "red = 1".
Color FireEffect::blackbodyColor(float kelvin) {
    const float s = std::clamp(kelvin, 500.f, 12000.f) * 0.001f;// kilokelvin
    const float g = std::clamp(0.22394f * s - 0.18818f, 0.f, 1.f);
    const float u = std::max(s - 2.09f, 0.f);
    const float b = std::clamp(u * (0.17759f + 0.01179f * u), 0.f, 1.f);
    return Color(1.f, g, b);
}

// ── The flicker ─────────────────────────────────────────────────────────────
// Four sines whose frequencies share no common period, so the sum never
// repeats and has the rough 1/f character firelight has: a slow breathing
// under a fast tremble. Deterministic in t, phase-shifted by the seed, and
// completely stateless — the alternative (a random walk, or filtered noise
// integrated per frame) would be neither seekable nor reproducible, and would
// make a headless capture of frame 600 depend on frames 1..599.
float FireEffect::flickerAt(float timeSec) const {
    if (p_.flicker <= 0.f) return 1.f;
    const float p1 = rnd01(p_.seed, 0u, 101u) * kTau;
    const float p2 = rnd01(p_.seed, 0u, 102u) * kTau;
    const float p3 = rnd01(p_.seed, 0u, 103u) * kTau;
    const float p4 = rnd01(p_.seed, 0u, 104u) * kTau;
    const float f = 0.21f * std::sin(2.13f * timeSec + p1) +
                    0.14f * std::sin(4.79f * timeSec + p2) +
                    0.09f * std::sin(9.31f * timeSec + p3) +
                    0.05f * std::sin(17.57f * timeSec + p4);
    return 1.f + p_.flicker * f;
}

// ── The smoke volume's box: it must CONTAIN the plume ───────────────────────
// A DensityRepr box is not a framing device, it is the domain of the volume:
// particle_density_scatter.comp DROPS a particle outside it. So a plume that
// travels further downwind than the box reaches is not clipped softly, it stops
// — a column of smoke ending on an invisible vertical plane in mid-air. That is
// the geometry behind the "locked in place" report, and it is why this is
// derived from the wind rather than authored.
//
// The far end of the plume sits at wind × life (a parcel's full advection). An AABB therefore spans the segment from the fire to that
// point, inflated by the column's own widened radius at both ends: centre it at
// half the displacement and give it half the displacement plus the radius as a
// half-extent, per axis. Axis-aligned means a diagonal wind pays for the
// bounding rectangle of a diagonal plume, which is a handful of empty voxels
// and not worth a rotated volume.
//
// FIXED PER WIND VALUE, not fitted per frame to the particles: a box that
// tracked the actual bounds every frame would re-anchor the voxel lattice
// continuously and the medium would swim inside its own grid. It changes only
// when the wind does, which is a rare, deliberate event.
void FireEffect::recomputeSmokeBox() {

    const float life     = kSmokeLife * std::max(p_.smokeLifeScale, 0.f);
    // What the eddies throw a parcel, beyond its place in the column. A few go
    // further than this; there the volume has faded to nothing anyway.
    const float width    = smokeWidth(p_, 1.f);
    const float thrown   = 0.9f * width * std::max(p_.smokeCurl, 0.f);
    const float smokeTop = p_.height * 0.50f + p_.smokeHeight + thrown;
    const float smokeBot = p_.height * 0.40f;
    const float smokeR   = width + thrown + 0.10f;
    const float driftX   = p_.wind.x * life;
    const float driftZ   = p_.wind.z * life;
    smokeBoxLocal_ = Vector3(driftX * 0.5f, 0.5f * (smokeBot + smokeTop), driftZ * 0.5f);
    smokeHalf_     = Vector3(smokeR + std::fabs(driftX) * 0.5f,
                             0.5f * (smokeTop - smokeBot),
                             smokeR + std::fabs(driftZ) * 0.5f);
}

// The ember emitter's parameters. Extracted so the constructor and setWind()
// build the SAME block — sparks and smoke leaning different ways inside one
// fire is the exact class of disagreement this whole change is about.
ParticleField::EmitterParams FireEffect::emberEmitter() const {

    ParticleField::EmitterParams e;
    // Born in a thin disc-ish slab over the fuel bed, not through the whole
    // flame volume: sparks are thrown off the burning surface.
    e.spawnCenter.set(0.f, p_.height * 0.16f, 0.f);
    e.spawnHalfExtent.set(p_.radius * 0.55f, p_.height * 0.06f, p_.radius * 0.55f);
    // Buoyant: a spark leaves fast, keeps accelerating in the thermal
    // column, and the wind pushes it the same way the smoke leans.
    e.velocity.set(p_.wind.x, p_.emberRise, p_.wind.z);
    e.speedSpread = p_.emberSpread;
    e.accel.set(0.f, 0.45f, 0.f);
    // driftGrowth 1: the base of the column is steady and the tips wander,
    // which is what turns a cone of sparks into a plume of them.
    e.driftAmplitude = 0.13f;
    e.driftFrequency = 0.55f;
    e.driftGrowth    = 1.f;
    e.driftScale     = 0.7f;
    e.lifetime = std::max(p_.emberLife, 0.05f);
    // Wide, because sparks that all die at the same height give the plume a
    // flat top. With 0.65 the ceiling is spread over 3:1 and the column
    // thins out with height the way the flame's own per-parcel ceiling does.
    e.lifetimeJitter = 0.65f;
    // Duty < 1: a fraction of the slots are dead at any instant, so the
    // spark count BREATHES instead of sitting at a constant N. This is what
    // exercises the w < 0 sentinel in the scene the plan cares about.
    e.dutyCycle  = 0.80f;
    e.size       = std::max(p_.emberSize, 1e-4f);
    e.sizeJitter = std::max(0.f, std::min(1.f, p_.emberSizeJitter));
    e.seed       = p_.seed ^ 0x5bf03635u;
    return e;
}

void FireEffect::setWind(const Vector3& worldWind) {

    p_.wind.copy(worldWind);
    recomputeSmokeBox();
    // The BOX moves; the volume's centre is re-published from it in update(),
    // which is where the effect's world position is also read. Nothing here
    // touches the volume's resolution, which stays latched (churn contract).
    smoke_->densityRepr().halfExtent.copy(smokeHalf_);
    if (embers_) embers_->setEmitter(emberEmitter());
}

FireEffect::FireEffect(const Params& params): p_(params) {

    // ── SMOKE ONLY ──────────────────────────────────────────────────────────
    // Normalised once, here, so every `if (p_.embers)` below reads the same
    // truth and no later code has to remember to test a second flag. The three
    // things suppressed are exactly the three that cost something to exist
    // rather than to be lit: a density volume holds a slot out of
    // kMaxDensityFields whether or not any particle is alive in it, and a
    // PointLight sits in the cluster list at intensity 0.
    if (p_.smokeOnly) p_.embers = false;

    // ── The boxes ───────────────────────────────────────────────────────────
    // FIXED, not fitted per frame to the particles' actual bounds. A box that
    // moved with the flame would re-anchor the voxel lattice every frame and
    // the medium would visibly swim inside its own grid; a fixed, generous box
    // costs only empty voxels.
    // Its long tongues reach past the flame's height, and the eddies throw its
    // tips aside.
    const float flameR   = p_.radius * 1.7f + 0.06f;
    const float flameTop = p_.height * 1.30f;
    const float flameBot = -0.04f;
    flameBoxLocal_ = Vector3(0.f, 0.5f * (flameTop + flameBot), 0.f);
    flameHalf_     = Vector3(flameR, 0.5f * (flameTop - flameBot), flameR);

    recomputeSmokeBox();

    // ── The fields. Created ONCE, at final capacity, PARKED ─────────────────
    if (!p_.smokeOnly) {
        ParticleField::Config cfg;
        cfg.capacity      = std::max(p_.flameParticles, 1u);
        cfg.ownership     = ParticleField::Ownership::HostRing;
        cfg.uniformRadius = 0.02f;
        flame_ = ParticleField::create(cfg);
        flame_->name = "fire.flame";
        flame_->setDensityRepr(flameBoxLocal_, flameHalf_, p_.flameSigma, p_.flameResolution);
        auto& dr = flame_->densityRepr();
        dr.albedo            = p_.flameAlbedo;
        dr.anisotropy        = 0.f;
        dr.emissiveIntensity = p_.emissiveIntensity;
        dr.tempBottomK       = p_.tempBottomK;
        dr.tempTopK          = p_.tempTopK;
        dr.tempFalloff       = p_.tempFalloff;
        add(flame_);
    }
    {
        ParticleField::Config cfg;
        cfg.capacity      = std::max(p_.smokeParticles, 1u);
        cfg.ownership     = ParticleField::Ownership::HostRing;
        cfg.uniformRadius = 0.05f;
        smoke_ = ParticleField::create(cfg);
        smoke_->name = "fire.smoke";
        smoke_->setDensityRepr(smokeBoxLocal_, smokeHalf_, p_.smokeSigma, p_.smokeResolution);
        auto& dr = smoke_->densityRepr();
        dr.albedo     = p_.smokeAlbedo;
        dr.anisotropy = p_.smokeAnisotropy;
        // No emission: smoke is the field that proves F0's per-field params
        // were needed. Sharing one albedoAniso would have made it glow warm.
        dr.emissiveIntensity = 0.f;
        add(smoke_);
    }

    if (flame_) flameHost_.resize(flame_->capacity());
    smokeHost_.resize(smoke_->capacity());

    // ── The light: the piece that puts the fire INTO the scene ──────────────
    // Absent under smokeOnly: a stove behind a wall lights nothing outside it,
    // and an intensity-0 PointLight is not free — it is a cluster entry and a
    // shadow-casting light the renderer still has to carry.
    if (!p_.smokeOnly) {
        light_ = PointLight::create(blackbodyColor(p_.lightTempK), p_.lightIntensity,
                                    p_.lightRange, /*decay*/ 2.f);
        light_->name = "fire.light";
        light_->position.set(0.f, p_.lightHeight, 0.f);
        light_->radius     = p_.lightRadius;
        light_->castShadow = true;
        light_->intensity  = 0.f;// parked until ignite()
        add(light_);
    }

    // ── Embers: a third ParticleField, device-emitted, drawn as billboards ──
    //
    // The look this replaces read as "large regular blobs" — a fixed-size soft
    // texture at a fixed brightness, integrated per frame by an RNG. Four things
    // fix that, and all four are properties of the field, not of a texture:
    //
    //   1. SIZE. Centimetre scale, with 60% per-particle jitter written into w
    //      by the emitter, so no two sparks are the same size.
    //   2. BRIGHTNESS. Hashed per particle in the billboard shader (a spark is
    //      not one of N identical lamps) AND faded over the slot's own life.
    //   3. COLOUR. A blackbody ramp from hot to cool over that same life, with
    //      a per-particle offset into the ramp — the same physics the flame's
    //      emission ramp expresses over height, expressed here over time.
    //   4. SHAPE. A slight stretch along the analytic velocity, so a rising
    //      spark reads as a moving thing rather than a floating orb.
    //
    // The age all three of the last ones need is re-derived in the shader from
    // this emitter's own closed form — there is no age buffer and no per-frame
    // CPU work of any kind here.
    if (p_.embers) {
        ParticleField::Config cfg;
        cfg.capacity  = std::max(p_.emberParticles, 1u);
        cfg.ownership = ParticleField::Ownership::Renderer;
        // The emitter writes each spark's own radius into w, which is where the
        // size variety comes from; uniformRadius is the nominal it jitters
        // around and the fallback the billboard uses if the semantic ever
        // changes underneath it.
        cfg.wSemantic     = ParticleField::WSemantic::Radius;
        cfg.uniformRadius = std::max(p_.emberSize, 1e-4f);
        embers_ = ParticleField::create(cfg);
        embers_->name = "fire.embers";

        embers_->setEmitter(emberEmitter());
        embers_->setEmitterTime(0.f, 0.f);

        embers_->setBillboardRepr(blackbodyColor(p_.emberHotK),
                                  blackbodyColor(p_.emberCoolK),
                                  p_.emberIntensity);
        auto& br = embers_->billboardRepr();
        br.texture   = p_.emberTexture;// null = the procedural spark, the default
        br.softness  = 0.34f;          // a spark, not a glow
        br.fadePower = 1.75f;          // holds bright, then goes out
        br.brightJitter    = 0.55f;
        br.sizeTaper       = 0.65f;// a cooling ember gets SMALLER
        br.stretchSeconds  = std::max(p_.emberStretch, 0.f);
        br.stretchMax      = 10.f;
        // ── F4: the spark's own bloom ───────────────────────────────────────
        // Field billboards composite after the upscaler, which is what keeps
        // them clear of TAA/DLSS/FSR — and also what puts them past the scene's
        // bloom pyramid, so until now a spark had no glow but the one its own
        // 3-px falloff could paint. This turns on the billboard-only pyramid:
        // the ember field is drawn a second time into a small linear-HDR target
        // and blurred there. Set it to 0 and not one instruction of that chain
        // is recorded.
        br.glow          = std::max(p_.emberGlow, 0.f);
        br.glowThreshold = std::max(p_.emberGlowThreshold, 0.f);
        // A spark one lens-length from the camera is a hot streak across a
        // quarter of the frame. Both caps are new in F4 and both are about the
        // SAME 1/d compounding, in the two domains it shows up in.
        br.nearFade         = 0.25f;
        br.stretchMaxScreen = 0.06f;
        // Parked until ignite(): a Renderer field's live count is its capacity
        // and is set at construction, so parking is the explicit act here.
        embers_->setLiveCount(0);
        add(embers_);
    }
}

FireEffect::~FireEffect() = default;

std::shared_ptr<FireEffect> FireEffect::create(const Params& params) {
    return std::make_shared<FireEffect>(params);
}

// The defaulted form. It lives here and not as a `= {}` in the header because
// the header is inside FireEffect's own class body, where GCC has not yet
// parsed Params's default member initializers; see the note on the
// declarations.
std::shared_ptr<FireEffect> FireEffect::create() {
    return create(Params{});
}

void FireEffect::ignite() {
    lit_ = true;
    // The two HostRing fields get their live count from the next submit(). The
    // ember field is Ownership::Renderer — no submit exists there, and its
    // count is its capacity — so un-parking it is an explicit call.
    if (embers_) embers_->setLiveCount(embers_->capacity());
    // The light is immediate so a fire ignited and rendered in the same frame
    // already casts.
    if (light_) light_->intensity = p_.lightIntensity;
}

void FireEffect::extinguish() {
    lit_ = false;
    if (flame_) flame_->setLiveCount(0);
    smoke_->setLiveCount(0);
    // Park, don't remove: a field with liveCount 0 stays in the scene at one
    // entry, skips its emit dispatch and draws nothing (churn contract).
    if (embers_) embers_->setLiveCount(0);
    if (light_) light_->intensity = 0.f;
}

// ── The flame ───────────────────────────────────────────────────────────────
// The smoke's model (below) on a faster clock: a body that narrows as it rises,
// folded by eddies that turn a few times a second. Folds are what a flame's
// tongues are, and where a fold pinches off, a tongue tears loose. Position is
// f(seed, slot, t), start to finish.
//
// A flame burns where its gas meets the air, so the parcels crowd the outside of
// the body. Outside its life a slot writes w < 0 and every consumer (the density
// splat included) drops it on the one shared predicate.
void FireEffect::emitFlame(float t) {

    const auto& field     = eddies();
    const float away      = 97.f * rnd01(p_.seed, 0u, 204u);
    const float curl      = std::max(p_.flameCurl, 0.f);
    // A parcel's way up the flame takes about as long for a tall flame as for a short one per root metre.
    const float life      = 0.85f * std::sqrt(std::max(p_.height, 0.05f));
    const float turn      = 1.0f / life;
    constexpr int octaves = 3;

    constexpr std::uint32_t chunk = 1024;
    const std::uint32_t n = flame_->capacity();
    ThreadPool::shared().parallelFor(0, static_cast<int>((n + chunk - 1) / chunk), [&](int c) {
        const std::uint32_t from = static_cast<std::uint32_t>(c) * chunk;
        for (std::uint32_t i = from; i < std::min(from + chunk, n); ++i) {

            const float s    = frac01(t / life + rnd01(p_.seed, i, 0u));
            const float age  = s * life;
            const float born = t - age;
            const float r    = std::pow(rnd01(p_.seed, i, 1u), 0.40f);
            const float th   = rnd01(p_.seed, i, 2u) * kTau;
            const float x    = r * std::cos(th);
            const float z    = r * std::sin(th);

            float d[3]{};
            float f = turn, scale = 1.3f, gain = 1.f;
            for (int k = 0; k < octaves; ++k) {
                const float shift = away + 5.9f * static_cast<float>(k);
                field.add(x * scale + shift, (born + 0.2f * age) * f + shift, z * scale + shift, gain, d);
                f *= 2.f;
                scale *= 1.6f;
                gain *= 0.62f;
            }

            // Few parcels reach the top: the flame thins to its tips. Where the
            // gas is pushed up it burns further, and that is a tongue.
            const float end = (0.30f + 0.70f * std::pow(rnd01(p_.seed, i, 7u), 1.3f)) * std::max(1.f + 1.3f * curl * d[1], 0.f);
            if (s >= end) {
                flameHost_[i] = {0.f, 0.f, 0.f, -1.f};
                continue;
            }

            // Buoyant: it leaves the fuel slowly and accelerates, pinching as it goes.
            const float rise = 0.45f * s + 0.55f * s * s;
            const float w    = p_.radius * (1.02f - 0.95f * std::pow(s, 0.65f));
            const float a    = curl * p_.radius * s * (1.9f - 1.1f * s);
            flameHost_[i] = {w * x + a * d[0] + p_.wind.x * 0.25f * s * s,
                             std::max(p_.height * rise + 1.2f * a * d[1], 0.f),
                             w * z + a * d[2] + p_.wind.z * 0.25f * s * s,
                             1.f};
        }
    });
    flame_->submit(flameHost_.data(), n);
}

// ── The smoke ───────────────────────────────────────────────────────────────
// Where a parcel is, is a steady plume plus what the eddies did to it.
//
// THE PLUME has three clocks. The climb slows as the parcel cools and loses its
// lift (s^0.62; a bent-over plume's height goes as a low power of time). The
// wind carries it at the wind's speed the whole time. The width grows as
// ~sqrt(t). Separated like that the column goes up first and lies over after;
// all on one clock it would be a straight jet at a fixed angle.
//
// THE EDDIES are octaves of one smooth field, read at the parcel's material
// coordinates: its place in the source and the moment it left. Each octave
// turns twice as fast, is smaller, and takes hold after about one turn of its
// own, so the smoke leaves the flame as a clean stream, ripples, rolls up and
// is drawn out into wisps. The field is also read a little further on as the
// parcel ages, so a fold goes on turning while it rises.
//
// THE ENDS. Parcels give out at ages of their own, so the top thins out instead
// of stopping, and the youngest are left out one by one, so the base fades in
// out of the flame. The volume holds optical mass, so the smoke thins as it
// spreads without being told.
void FireEffect::emitSmoke(float t) {

    const float lifeScale = std::max(p_.smokeLifeScale, 1e-3f);
    const float life      = kSmokeLife * lifeScale;
    const float taper     = std::clamp(p_.smokeTaper, 0.f, 1.f);
    const float curl      = std::max(p_.smokeCurl, 0.f);
    const float baseY     = p_.height * 0.50f;
    // Turns a second of the widest eddy: a plume that lives longer is wider and turns slower.
    const float turn      = 0.40f / std::sqrt(lifeScale);
    const auto& field     = eddies();
    const float away      = 97.f * rnd01(p_.seed, 0u, 203u);// its own part of the field
    constexpr int octaves = 4;

    constexpr std::uint32_t chunk = 1024;
    const std::uint32_t n = smoke_->capacity();
    ThreadPool::shared().parallelFor(0, static_cast<int>((n + chunk - 1) / chunk), [&](int c) {
        const std::uint32_t from = static_cast<std::uint32_t>(c) * chunk;
        for (std::uint32_t i = from; i < std::min(from + chunk, n); ++i) {

            const float s     = frac01(t / life + rnd01(p_.seed, i, 16u));
            const float young = rnd01(p_.seed, i, 20u);
            const float end   = 1.f - taper * (1.f - std::pow(rnd01(p_.seed, i, 22u), 0.8f));
            if (s >= end || s < 0.06f * young * young) {
                smokeHost_[i] = {0.f, 0.f, 0.f, -1.f};
                continue;
            }
            const float age  = s * life;
            const float born = t - age;

            // The place in the source: dense in the middle, with no edge.
            const float r  = 0.62f * std::sqrt(-std::log(1.f - 0.97f * rnd01(p_.seed, i, 17u)));
            const float th = rnd01(p_.seed, i, 18u) * kTau;
            const float x  = r * std::cos(th);
            const float z  = r * std::sin(th);

            float d[3]{};
            float f = turn, scale = 1.f, gain = 1.f;
            for (int k = 0; k < octaves; ++k) {
                const float shift = away + 7.3f * static_cast<float>(k);
                const float hold  = 1.f - std::exp(-1.6f * age * f);
                field.add(x * scale + shift, (born + 0.15f * age) * f + shift, z * scale + shift, gain * hold, d);
                f *= 2.f;
                scale *= 1.516f;
                gain *= 0.66f;
            }

            const float w = smokeWidth(p_, s);
            const float a = curl * w;
            smokeHost_[i] = {w * x + a * d[0] + p_.wind.x * age,
                             baseY + p_.smokeHeight * std::pow(s, 0.62f) + a * d[1],
                             w * z + a * d[2] + p_.wind.z * age,
                             1.f};
        }
    });
    smoke_->submit(smokeHost_.data(), n);
}

void FireEffect::update(float timeSec) {

    // The delta. The ember field needs it only as the motion-vector interval
    // its emit dispatch evaluates f(t - dt) at. Clamped, so a hitch, a pause or
    // a seek does not ask the emitter for a previous position half a second in
    // the past.
    //
    // A repeated update(t) at the same t therefore gives dt == 0, which freezes
    // the ember field EXACTLY (both evaluations are the same expression, so
    // every spark reprojects onto itself and TAA converges completely) — which
    // is what makes a --t capture of the fire converge WITH the embers in it.
    const float dt = haveTime_ ? std::clamp(timeSec - lastTime_, 0.f, 0.10f) : 0.f;
    lastTime_ = timeSec;
    haveTime_ = true;

    if (!lit_) return;

    if (flame_) emitFlame(timeSec);
    emitSmoke(timeSec);
    // TWO FLOATS — the entire per-frame CPU cost of the ember field, whatever
    // its capacity. Absolute t, never a delta and never a wall clock: the
    // trajectory is closed form, so a headless capture is a function of its
    // frame index and nothing else.
    if (embers_) embers_->setEmitterTime(timeSec, dt);

    // DensityRepr's box is WORLD-space by contract (one volume serves every
    // view, so it cannot be per-field-local), while the positions submitted
    // above are effect-LOCAL and are transformed on the way in by the field's
    // matrixWorld. Both halves therefore have to be told where the effect is,
    // and this is the line that keeps them agreeing when the fire is moved.
    updateMatrixWorld();
    Vector3 origin;
    getWorldPosition(origin);
    if (flame_) flame_->densityRepr().center = flameBoxLocal_ + origin;
    smoke_->densityRepr().center = smokeBoxLocal_ + origin;

    // smokeOnly: no light and no embers (the ctor forces the flag off), so the
    // plume above is the whole effect and this is the end.
    if (!light_) return;

    // ── The light ───────────────────────────────────────────────────────────
    // Brightness AND warmth flicker together: a fire that only pulses in
    // brightness reads as a failing bulb. The temperature swing is small (the
    // blackbody hue moves fast in this range) and the emissive body's own ramp
    // is left alone, so the light and the flame never disagree about colour by
    // more than the flicker itself.
    const float f = flickerAt(timeSec);
    light_->intensity = p_.lightIntensity * std::max(f, 0.05f);
    light_->color.copy(blackbodyColor(p_.lightTempK * (0.94f + 0.09f * f)));
    // The apparent source wanders with the flame it stands for — a few
    // centimetres, enough that cast shadows breathe rather than pivot about a
    // fixed point. Same sine family, so it stays a pure function of t.
    const float px = rnd01(p_.seed, 0u, 201u) * kTau;
    const float pz = rnd01(p_.seed, 0u, 202u) * kTau;
    light_->position.set(0.28f * p_.radius * std::sin(2.7f * timeSec + px),
                         p_.lightHeight + 0.10f * p_.height * (f - 1.f),
                         0.28f * p_.radius * std::cos(3.3f * timeSec + pz));
}
