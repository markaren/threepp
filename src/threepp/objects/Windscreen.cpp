#include "threepp/objects/Windscreen.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;

namespace {

    constexpr float kPi        = 3.14159265358979f;
    constexpr float kRhoWater  = 1000.f; // kg/m^3
    constexpr float kRhoAir    = 1.2f;   // kg/m^3
    constexpr float kGamma     = 0.072f; // N/m, water/air surface tension
    constexpr float kMuWater   = 1.0e-3f;// Pa s
    constexpr float kG         = 9.81f;
    // Sliding resistance of a moving drop, c * mu * a (N s/m): sets how fast
    // a drop runs once it breaks free. 350 has a 3 mm drop on a 40 degree
    // glass run about 10 cm/s, what drops on a windscreen are seen to do.
    constexpr float kSlide     = 350.f;
    // K = We^1/2 Re^1/4 above which a drop splashes on a smooth dry surface
    // (Mundo, Sommerfeld and Tropea 1995).
    constexpr float kSplashK   = 57.f;
    // Where the water of a drop that splashes goes: what stays where it hit,
    // what of the rest lands again close by and, from a large drop, what each
    // of the lumps thrown out from under it holds. The air carries off what is
    // left over, as spray.
    constexpr float kResidue   = 0.35f;
    constexpr float kRelands   = 0.35f;
    constexpr float kLargeDrop = 2.6f;// mm
    constexpr int   kLumps     = 5;
    constexpr float kLumpShare = 0.084f;
    static_assert(kResidue + kRelands * (1.f - kResidue) + kLumps * kLumpShare <= 1.f);
    // The water a drop leaves behind as it runs: this share of its volume
    // every kShedEvery contact radii it travels. It sticks and lets go
    // unevenly, so both vary from droplet to droplet, from .35 to 3.55 times
    // the distance and .6 to 3.3 times the share.
    constexpr float kShedShare = 0.04f;
    constexpr float kShedEvery = 4.f;
    // Drops smaller than this (volume-equivalent diameter) are gone.
    constexpr float kVanishD   = 0.05e-3f;
    constexpr float kMergeCell = 3.0e-3f;// m

    // The film.
    constexpr float       kNu          = 1.0e-6f;// m^2/s, water
    constexpr float       kFilmCell    = 4.0e-3f;// m
    constexpr std::size_t kMaxParcels  = 9000;
    constexpr int         kMaxThrown   = 36000;// lumps a step, those that miss the glass included
    constexpr float       kLump        = 1.5e-7f;// m^3: a lump's water, about
    constexpr float       kLumpLands   = 1.3e-3f;// m: how deep it lies as it lands,
    constexpr float       kLumpRests   = 0.32e-3f;// and once it has spread
    constexpr float       kSkin        = 0.012f; // the air's friction on a rippled film
    constexpr float       kFilmFastest = 3.2f;   // m/s: past this a film goes over into spray
    constexpr float       kParting     = 0.45f;  // the air over a windscreen parts at its middle and leaves round the pillars
    constexpr float       kLevel       = 45.f;   // m/s^2 for a slope of 1: how hard deep places push outward
    constexpr float       kWet         = 0.12e-3f;// m: a drop under more film than this is part of it
    constexpr float       kFoamLasts   = 0.30f;  // s
    constexpr float       kLeastLump   = 1.2e-8f;// m^3: a lump of less than this is a drop
    constexpr float       kBead        = 2.2e-8f;// m^3: one that comes to rest with no more than this is one drop

    // The film draws a lump as a soft disc: its radius for a lump of `radius`.
    float discRadius(float radius) { return std::max(1.55f * radius, 1.5f * kFilmCell); }

    float capFactor(float theta) {// V = pi a^3 / 3 * capFactor
        const float c = std::cos(theta), s = std::sin(theta);
        return (2.f - 3.f * c + c * c * c) / std::max(s * s * s, 1e-4f);
    }

    float sphereVolume(float d) { return kPi / 6.f * d * d * d; }

    float equivalentDiameter(float v) { return std::cbrt(6.f * v / kPi); }

    // Atlas, Srivastava and Sekhon (1973): terminal fall speed of a rain drop
    // of diameter dMm millimetres, m/s.
    float fallSpeed(float dMm) { return std::max(0.f, 9.65f - 10.3f * std::exp(-0.6f * dMm)); }

    float wrapPi(float a) {
        while (a > kPi) a -= 2.f * kPi;
        while (a <= -kPi) a += 2.f * kPi;
        return a;
    }

}// namespace

struct Windscreen::Body {
    float x = 0, y = 0;
    float volume = 0;// m^3
    float radius = 0;// contact radius, m: refreshed by move() and merge()
    float vx = 0, vy = 0;
    float travel = 0;// since it last shed a droplet
    float uneven = 1;// share of the usual distance until it sheds the next
    float age = 0;
    bool  alive = true;
};

struct Windscreen::Parcel {
    float x = 0, y = 0;
    float vx = 0, vy = 0;
    float volume = 0;// m^3
    float radius = 0;// m: the disc it covers
    float air = 0;   // 0 clear .. 1 white
    float age = 0;
    float shedAt = 0;// m of travel until it leaves its next drop
    std::uint64_t lot = 0;// decides the drops it breaks up into
    bool  alive = true;
};

struct Windscreen::Pour {
    Vector2 centre, size, velocity;
    // In doubles: a lump is nothing to a float that holds some thousand litres.
    double  litres = 0;// still to land
    double  due    = 0;// of the litres, what should have landed by now
    float   rate   = 0;// litres/s
};

namespace {

    // splitmix64: one state word, the same sequence on every platform.
    float nextUniform(std::uint64_t& s) {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return static_cast<float>(z >> 40) * (1.f / 16777216.f);
    }

    int poisson(std::uint64_t& s, float lambda) {
        if (lambda <= 0.f) return 0;
        if (lambda < 30.f) {
            const float limit = std::exp(-lambda);
            float       p     = 1.f;
            int         k     = -1;
            do {
                ++k;
                p *= nextUniform(s);
            } while (p > limit && k < 200);
            return k;
        }
        // Box-Muller normal approximation.
        const float u1 = std::max(nextUniform(s), 1e-7f), u2 = nextUniform(s);
        const float z  = std::sqrt(-2.f * std::log(u1)) * std::cos(2.f * kPi * u2);
        return std::max(0, static_cast<int>(std::lround(lambda + std::sqrt(lambda) * z)));
    }

    // fn(first, last, out) over [0, count) on the pool, in blocks of a fixed
    // size: what the blocks put out is handed back in the drops' own order, so
    // the water never depends on how many threads there are.
    template<class Out, class Fn>
    std::vector<std::vector<Out>> inBlocks(std::size_t count, const Fn& fn) {
        constexpr std::size_t kBlock = 1024;
        std::vector<std::vector<Out>> out((count + kBlock - 1) / kBlock);
        ThreadPool::shared().parallelFor(0, static_cast<int>(out.size()), [&](int k) {
            const std::size_t first = static_cast<std::size_t>(k) * kBlock;
            fn(first, std::min(first + kBlock, count), out[k]);
        }, 1);
        return out;
    }

}// namespace

Windscreen::Windscreen(): Windscreen(Shape{}) {}

Windscreen::Windscreen(const Shape& shape)
    : Mesh(BufferGeometry::create(), MeshBasicMaterial::create()), shape_(shape) {

    // GLRenderer draws the pane as this material (a dark tint blended over
    // what is behind it); VulkanRenderer draws it from `tint` and the drops.
    auto* m        = dynamic_cast<MeshBasicMaterial*>(material().get());
    m->transparent = true;
    m->depthWrite  = false;
    m->side        = Side::Double;
    m->opacity     = 1.f - (tint.r + tint.g + tint.b) / 3.f;
    m->color.setRGB(tint.r * 0.2f, tint.g * 0.2f, tint.b * 0.2f);

    rebuildGeometry();
    clear();
}

Windscreen::~Windscreen() = default;

std::shared_ptr<Windscreen> Windscreen::create() {
    return std::make_shared<Windscreen>();
}

std::shared_ptr<Windscreen> Windscreen::create(const Shape& shape) {
    return std::make_shared<Windscreen>(shape);
}

const std::string& Windscreen::type() const {
    static const std::string t = "Windscreen";
    return t;
}

std::shared_ptr<Object3D> Windscreen::createDefault() {
    return std::make_shared<Windscreen>(shape_);
}

void Windscreen::copy(const Object3D& source, bool recursive) {
    Mesh::copy(source, recursive);

    const auto* w = dynamic_cast<const Windscreen*>(&source);
    if (!w || w == this) return;

    rain     = w->rain;
    surface  = w->surface;
    wipers   = w->wipers;
    tint     = w->tint;
    cabin    = w->cabin;
    dropBlur = w->dropBlur;
    maxDrops = w->maxDrops;
    shape_   = w->shape_;
    rebuildGeometry();// its own: setShape() on one leaves the other's glass alone

    bodies_    = w->bodies_;
    parcels_   = w->parcels_;
    pours_     = w->pours_;
    filmDepth_ = w->filmDepth_;
    filmAir_   = w->filmAir_;
    film_      = w->film_;
    filmNx_ = w->filmNx_, filmNy_ = w->filmNy_;
    rng_    = w->rng_;
    for (std::size_t i = 0; i < std::min(wiperState_.size(), w->wiperState_.size()); ++i) {
        const auto& from = w->wiperState_[i];
        auto&       to   = wiperState_[i];
        to.time = from.time, to.u = from.u, to.angle = from.angle, to.gathered = from.gathered;
    }
    publish();
}

bool Windscreen::isOwnPart(const Object3D& child) const {
    return std::any_of(wiperState_.begin(), wiperState_.end(),
                       [&](const WiperState& ws) { return ws.mesh.get() == &child; });
}

void Windscreen::setSeed(std::uint32_t seed) {
    rng_ = 0x9E3779B97F4A7C15ull ^ (static_cast<std::uint64_t>(seed) * 0xD1B54A32D192ED03ull);
}

void Windscreen::place(const Vector3& bottomCentre, const Vector3& topCentre, const Vector3& right) {
    Vector3 up = topCentre.clone().sub(bottomCentre);
    const float h = up.length();
    if (h <= 0.f) return;
    up.divideScalar(h);
    Vector3 x = right.clone().sub(up.clone().multiplyScalar(right.dot(up))).normalize();
    Vector3 z = x.clone().cross(up);// toward the seat
    Matrix4 basis;
    basis.makeBasis(x, up, z);
    quaternion.setFromRotationMatrix(basis);
    position.copy(bottomCentre).add(topCentre).multiplyScalar(0.5f);
    if (std::abs(h - shape_.height) > 1e-6f) {
        Shape s  = shape_;
        s.height = h;
        setShape(s);
    }
}

void Windscreen::setShape(const Shape& shape) {
    shape_ = shape;
    rebuildGeometry();
    for (auto& b : bodies_) {
        if (outline(b.x, b.y) > 0.f) b.alive = false;
    }
    bodies_.erase(std::remove_if(bodies_.begin(), bodies_.end(), [](const Body& b) { return !b.alive; }),
                  bodies_.end());
    parcels_.erase(std::remove_if(parcels_.begin(), parcels_.end(),
                                  [&](const Parcel& p) { return outline(p.x, p.y) > 0.f; }),
                   parcels_.end());
    layFilm();
    publish();
}

float Windscreen::surfaceZ(float x, float y) const {
    const float kx = shape_.bendRadius > 0.f ? 0.5f / shape_.bendRadius : 0.f;
    const float ky = shape_.bendRadiusY > 0.f ? 0.5f / shape_.bendRadiusY : 0.f;
    return kx * x * x + ky * y * y;
}

float Windscreen::outline(float x, float y) const {
    const float hh = 0.5f * shape_.height;
    const float t  = std::clamp((y + hh) / std::max(shape_.height, 1e-6f), 0.f, 1.f);
    const float hw = 0.5f * (shape_.width + (shape_.topWidth - shape_.width) * t);
    const float r  = std::min(shape_.cornerRadius, std::min(hw, hh));
    const float qx = std::abs(x) - hw + r;
    const float qy = std::abs(y) - hh + r;
    const float ox = std::max(qx, 0.f), oy = std::max(qy, 0.f);
    return std::sqrt(ox * ox + oy * oy) + std::min(std::max(qx, qy), 0.f) - r;
}

void Windscreen::rebuildGeometry() {
    constexpr int nx = 48, ny = 24;
    std::vector<float>        pos, nrm, uv;
    std::vector<unsigned int> idx;
    pos.reserve((nx + 1) * (ny + 1) * 3);
    const float hh = 0.5f * shape_.height;
    for (int j = 0; j <= ny; ++j) {
        const float v  = static_cast<float>(j) / ny;
        const float y  = -hh + v * shape_.height;
        const float hw = 0.5f * (shape_.width + (shape_.topWidth - shape_.width) * v);
        for (int i = 0; i <= nx; ++i) {
            const float u = static_cast<float>(i) / nx;
            const float x = (2.f * u - 1.f) * hw;
            pos.insert(pos.end(), {x, y, surfaceZ(x, y)});
            const float kx = shape_.bendRadius > 0.f ? 1.f / shape_.bendRadius : 0.f;
            const float ky = shape_.bendRadiusY > 0.f ? 1.f / shape_.bendRadiusY : 0.f;
            Vector3     n(-kx * x, -ky * y, 1.f);
            n.normalize();
            nrm.insert(nrm.end(), {n.x, n.y, n.z});
            uv.insert(uv.end(), {u, v});
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const unsigned a = j * (nx + 1) + i, b = a + 1, c = a + (nx + 1), d = c + 1;
            idx.insert(idx.end(), {a, b, d, a, d, c});
        }
    }
    auto g = BufferGeometry::create();
    g->setAttribute("position", FloatBufferAttribute::create(pos, 3));
    g->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
    g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
    g->setIndex(idx);
    setGeometry(g);
    rebuildWiperMeshes();
}

void Windscreen::rebuildWiperMeshes() {
    for (auto& ws : wiperState_) {
        if (ws.mesh) remove(*ws.mesh);
        ws.mesh.reset();
    }
    wiperState_.resize(wipers.size());
    for (std::size_t i = 0; i < wipers.size(); ++i) {
        auto& ws = wiperState_[i];
        const auto& w = wipers[i];
        if (ws.time == 0.f) ws.angle = w.parkAngle;
        ws.length      = w.length;
        ws.bladeLength = w.bladeLength;
        ws.drawn       = w.drawn;
        if (!w.drawn) continue;
        auto group    = Group::create();
        group->name   = "wiper";
        auto rubber   = MeshStandardMaterial::create();
        rubber->color.setRGB(0.02f, 0.02f, 0.02f);
        rubber->roughness = 0.6f;
        auto arm = MeshStandardMaterial::create();
        arm->color.setRGB(0.03f, 0.03f, 0.035f);
        arm->roughness = 0.45f;
        arm->metalness = 0.3f;
        auto blade     = Mesh::create(BoxGeometry::create(w.bladeLength, 0.009f, 0.011f), rubber);
        blade->name    = "blade";
        auto armMesh   = Mesh::create(BoxGeometry::create(std::max(0.05f, w.length - 0.5f * w.bladeLength), 0.008f, 0.006f), arm);
        armMesh->name  = "arm";
        group->add(blade);
        group->add(armMesh);
        add(group);
        ws.mesh = group;
    }
}

void Windscreen::syncWiperMeshes() {
    bool same = wiperState_.size() == wipers.size();
    for (std::size_t i = 0; same && i < wipers.size(); ++i) {
        const auto& ws = wiperState_[i];
        const auto& w  = wipers[i];
        same = ws.drawn == w.drawn && ws.length == w.length && ws.bladeLength == w.bladeLength;
    }
    if (!same) rebuildWiperMeshes();
}

void Windscreen::clear() {
    bodies_.clear();
    parcels_.clear();
    pours_.clear();
    layFilm();
    syncWiperMeshes();
    for (std::size_t i = 0; i < wipers.size(); ++i) {
        wiperState_[i].time     = 0.f;
        wiperState_[i].u        = 0.f;
        wiperState_[i].gathered = 0.f;
        wiperState_[i].angle    = wipers[i].parkAngle;
    }
    publish();
}

float Windscreen::wiperAngle(std::size_t i) const {
    if (i < wiperState_.size()) return wiperState_[i].angle;
    return i < wipers.size() ? wipers[i].parkAngle : 0.f;
}

float Windscreen::water() const {
    float v = 0.f;
    for (const auto& b : bodies_) v += b.volume;
    for (const auto& p : parcels_) v += p.volume;
    return v * 1000.f;
}

void Windscreen::addBody(float x, float y, float volume, float age) {
    if (volume < sphereVolume(kVanishD)) return;
    if (!(outline(x, y) <= 0.f)) return;
    if (bodies_.size() >= maxDrops) return;
    Body b;
    b.x = x, b.y = y, b.volume = volume, b.age = age;
    const float theta = math::degToRad(std::clamp(surface.contactAngle, 5.f, 170.f));
    b.radius = std::cbrt(3.f * volume / (kPi * capFactor(theta)));
    bodies_.push_back(b);
}

void Windscreen::step(float dt, const Vector3& velocity) {
    if (!(dt > 0.f)) return;
    syncWiperMeshes();

    // World -> pane rotation, for gravity, the rain and the air.
    updateWorldMatrix(true, false);
    Quaternion q;
    getWorldQuaternion(q);
    const Quaternion inv = q.clone().invert();
    Vector3          gLocal(0.f, -kG, 0.f);
    gLocal.applyQuaternion(inv);
    // A speed that is no number, from a physics engine's broken frame, is none.
    Vector3 vLocal = std::isfinite(velocity.x + velocity.y + velocity.z) ? velocity : Vector3();
    vLocal.applyQuaternion(inv);
    Vector3 windLocal = rain.wind;
    windLocal.applyQuaternion(inv);
    Vector3 downLocal(0.f, -1.f, 0.f);
    downLocal.applyQuaternion(inv);

    // Sub-steps only past 30 Hz: the wiper test takes the whole arc a step
    // sweeps, and drops that touch merge once per step.
    const int   n = std::clamp(static_cast<int>(std::ceil(dt / (1.f / 30.f))), 1, 8);
    const float h = dt / static_cast<float>(n);
    for (int i = 0; i < n; ++i) {
        land(h, vLocal, windLocal, downLocal);
        pour(h);
        move(h, vLocal, gLocal, windLocal);
        flow(h, vLocal, gLocal, windLocal);
        wipe(h);
        parcels_.erase(std::remove_if(parcels_.begin(), parcels_.end(), [](const Parcel& p) { return !p.alive; }),
                       parcels_.end());
        layFilm();
    }
    merge();
    bodies_.erase(std::remove_if(bodies_.begin(), bodies_.end(), [](const Body& b) { return !b.alive; }),
                  bodies_.end());
    publish();
}

void Windscreen::land(float dt, const Vector3& vLocal, const Vector3& windLocal, const Vector3& down) {
    if (rain.rate <= 0.f && rain.drip <= 0.f) return;

    const float maxHalf = 0.5f * std::max(shape_.width, shape_.topWidth);
    const float hh      = 0.5f * shape_.height;
    const float area    = 0.5f * (shape_.width + shape_.topWidth) * shape_.height;

    // One drop of diameter dMm (mm) meeting the glass.
    auto impact = [&](float dMm) {
        const float d = dMm * 1e-3f;
        float       x = 0, y = 0;
        bool        in = false;
        for (int t = 0; t < 8 && !in; ++t) {
            x  = (2.f * nextUniform(rng_) - 1.f) * maxHalf;
            y  = (2.f * nextUniform(rng_) - 1.f) * hh;
            in = outline(x, y) < 0.f;
        }
        if (!in) return;

        const float vt = fallSpeed(dMm);
        const float rx = windLocal.x + down.x * vt - vLocal.x;
        const float ry = windLocal.y + down.y * vt - vLocal.y;
        const float vn = std::max(0.f, windLocal.z + down.z * vt - vLocal.z);
        const float volume = sphereVolume(d);

        const float we = kRhoWater * d * vn * vn / kGamma;
        const float re = kRhoWater * d * vn / kMuWater;
        const float K  = std::sqrt(we) * std::pow(std::max(re, 1.f), 0.25f);
        if (K <= kSplashK) {
            addBody(x, y, volume);
            return;
        }
        // Splash: a residue where it hit and a crown thrown outward, mostly
        // downstream of the drop's slide along the glass. Most of the crown
        // breaks into spray the air over the glass carries off; a share of it
        // lands again close by, in a few droplets.
        const float residue = kResidue * volume;
        addBody(x, y, residue);
        if (dMm > kLargeDrop) {
            // Lumps of it, thrown out all round. They are drops at once
            // (kLeastLump), but for those of the very largest drops, which lie
            // on the glass for a moment as a torn white star.
            const float push = 0.5f + 0.02f * vn;
            const float a0   = nextUniform(rng_) * 2.f * kPi;
            for (int f = 0; f < kLumps; ++f) {
                const float ang = a0 + 2.f * kPi * (static_cast<float>(f) + 0.5f * nextUniform(rng_)) / kLumps;
                const float out = push * (0.4f + nextUniform(rng_));
                addParcel(x + 0.8f * d * std::cos(ang), y + 0.8f * d * std::sin(ang), out * std::cos(ang) + 0.02f * rx,
                          out * std::sin(ang) + 0.02f * ry, kLumpShare * volume, 0.8f);
            }
        }
        const float landed = kRelands * (volume - residue);
        const int   frags  = std::clamp(static_cast<int>(K / 90.f), 1, 4);
        float       w[4], wsum = 0.f;
        for (int f = 0; f < frags; ++f) {
            const float u = 0.2f + 0.8f * nextUniform(rng_);
            w[f] = u * u;
            wsum += w[f];
        }
        const float tang  = std::sqrt(rx * rx + ry * ry);
        const float along = std::atan2(ry, rx);
        for (int f = 0; f < frags; ++f) {
            const float fv = landed * w[f] / wsum;
            if (equivalentDiameter(fv) < 0.5f * rain.smallest * 1e-3f) continue;
            const float ang = tang > 1.f ? along + (nextUniform(rng_) - 0.5f) * 1.2f * kPi
                                         : nextUniform(rng_) * 2.f * kPi;
            const float r = d * (1.2f + 2.3f * nextUniform(rng_)) * (1.f + 0.05f * tang);
            addBody(x + r * std::cos(ang), y + r * std::sin(ang), fv);
        }
    };
    // How fast drops of diameter dMm, at `perM3` of them in a cubic metre of
    // air, meet the glass (each falls at its own speed; the glass moves).
    auto rateOf = [&](float dMm, float perM3) {
        const float vn = windLocal.z + down.z * fallSpeed(dMm) - vLocal.z;
        return vn > 0.f ? perM3 * vn * area : 0.f;
    };

    if (rain.rate > 0.f) {
        // Marshall-Palmer: N(D) = N0 exp(-L D) drops per m^3 per mm of diameter.
        const float     lambdaMP = 4.1f * std::pow(rain.rate, -0.21f);
        constexpr float kN0      = 8000.f;
        constexpr float kDD      = 0.1f;// mm
        constexpr int   kBins    = 60;
        float           flux[kBins];
        float           total = 0.f;
        for (int b = 0; b < kBins; ++b) {
            const float d = rain.smallest + (b + 0.5f) * kDD;
            flux[b] = rateOf(d, kN0 * std::exp(-lambdaMP * d) * kDD);
            total += flux[b];
        }
        const int count = poisson(rng_, total * dt);
        for (int k = 0; k < count; ++k) {
            float pick = nextUniform(rng_) * total;
            int   b    = 0;
            while (b < kBins - 1 && pick > flux[b]) pick -= flux[b++];
            impact(rain.smallest + (b + nextUniform(rng_)) * kDD);
        }
    }
    if (rain.drip > 0.f) {
        // The drips' volume flux (mm/h) over their median drop and fall speed
        // gives how many hang in a cubic metre of the air under the canopy.
        const float dMed  = std::max(rain.dripSize, 0.5f);
        const float perM3 = rain.drip / 3.6e6f / sphereVolume(dMed * 1e-3f) / std::max(fallSpeed(dMed), 0.5f);
        const int   count = poisson(rng_, rateOf(dMed, perM3) * dt);
        for (int k = 0; k < count; ++k) {
            // lognormal, sigma 0.25
            const float u1 = std::max(nextUniform(rng_), 1e-7f), u2 = nextUniform(rng_);
            const float z  = std::sqrt(-2.f * std::log(u1)) * std::cos(2.f * kPi * u2);
            impact(std::clamp(dMed * std::exp(0.25f * z), 1.0f, 6.5f));
        }
    }
}

void Windscreen::move(float dt, const Vector3& vLocal, const Vector3& gLocal, const Vector3& windLocal) {
    const float theta = math::degToRad(std::clamp(surface.contactAngle, 5.f, 170.f));
    const float cap   = capFactor(theta);
    const float hOverA = (1.f - std::cos(theta)) / std::max(std::sin(theta), 1e-3f);
    const float kx = shape_.bendRadius > 0.f ? 1.f / shape_.bendRadius : 0.f;
    const float ky = shape_.bendRadiusY > 0.f ? 1.f / shape_.bendRadiusY : 0.f;
    // The air over the glass, relative to it (the wind as the moving car
    // meets it), slowed to what is left of it inside the boundary layer.
    Vector3 air = windLocal.clone().sub(vLocal).multiplyScalar(surface.airflow);
    const float evap = 1.7e-9f * std::max(0.f, 1.f - surface.humidity);// m^2/s

    struct Shed {
        float x, y, volume;
    };
    const auto shed = inBlocks<Shed>(bodies_.size(), [&](std::size_t first, std::size_t last, std::vector<Shed>& out) {
        for (std::size_t i = first; i < last; ++i) {
            Body& b = bodies_[i];
            if (!b.alive) continue;
            b.age += dt;
            const float a    = b.radius = std::cbrt(3.f * b.volume / (kPi * cap));
            const float mass = kRhoWater * b.volume;

            Vector3     nrm(-kx * b.x, -ky * b.y, 1.f);
            nrm.normalize();
            const float gn = gLocal.dot(nrm);
            const float an = air.dot(nrm);
            const float gx = gLocal.x - gn * nrm.x, gy = gLocal.y - gn * nrm.y;
            const float ux = air.x - an * nrm.x, uy = air.y - an * nrm.y;
            const float u  = std::sqrt(ux * ux + uy * uy);
            const float frontal = 4.f / 3.f * a * a * hOverA;
            const float drag    = 0.5f * kRhoAir * 1.0f * frontal * u;// times (ux, uy)
            const float fx      = mass * gx + drag * ux;
            const float fy      = mass * gy + drag * uy;
            const float f       = std::sqrt(fx * fx + fy * fy);
            const float hold    = kGamma * 2.f * a * surface.hysteresis;
            if (f <= hold) {
                b.vx = b.vy = 0.f;
            } else {
                const float speed = std::min((f - hold) / (kSlide * kMuWater * std::max(a, 1e-5f)), 2.f);
                b.vx = speed * fx / f;
                b.vy = speed * fy / f;
                const float stepLen = speed * dt;
                b.x += b.vx * dt;
                b.y += b.vy * dt;
                b.travel += stepLen;
                if (b.travel > kShedEvery * b.uneven * a) {
                    b.travel = 0.f;
                    // where on the glass it stands decides, so any number of threads gives the same water
                    const float h = std::sin(b.x * 12989.8f + b.y * 78233.f) * 43758.547f, r = h - std::floor(h);
                    const float left = kShedShare * (0.3f + 1.4f * b.uneven * 0.6f) * b.volume;
                    b.uneven = 0.35f + 3.2f * r * r;
                    b.volume -= left;
                    out.push_back({b.x - b.vx / speed * 1.3f * a, b.y - b.vy / speed * 1.3f * a, left});
                }
            }
            b.volume -= evap * a * dt;
            if (b.volume < sphereVolume(kVanishD) || !(outline(b.x, b.y) <= 0.f)) b.alive = false;
        }
    });
    for (const auto& block : shed) {
        for (const auto& d : block) addBody(d.x, d.y, d.volume, 0.f);
    }
}

void Windscreen::splash(const Vector2& centre, const Vector2& size, const Vector2& velocity, float litres, float seconds) {
    const float given[] = {centre.x, centre.y, size.x, size.y, velocity.x, velocity.y, litres, seconds};
    if (!(litres > 0.f) || !std::all_of(std::begin(given), std::end(given), [](float v) { return std::isfinite(v); })) return;
    Pour p;
    p.centre = centre, p.size = size, p.velocity = velocity;
    p.litres = litres;
    p.rate   = litres / std::max(seconds, 1e-3f);
    pours_.push_back(p);
}

void Windscreen::addParcel(float x, float y, float vx, float vy, float volume, float air) {
    if (parcels_.size() >= kMaxParcels || volume <= 0.f || !(outline(x, y) <= 0.f)) return;
    Parcel p;
    p.x = x, p.y = y, p.vx = vx, p.vy = vy;
    p.volume = volume;
    p.radius = std::sqrt(volume / (kPi * kLumpLands));
    p.air    = air;
    p.shedAt = 0.03f + 0.22f * nextUniform(rng_);
    p.lot    = rng_ * 0xD1342543DE82EF95ull;// a stream apart: the rain's goes on as it was
    parcels_.push_back(p);
}

void Windscreen::pour(float dt) {
    auto normal = [&] {
        const float u1 = std::max(nextUniform(rng_), 1e-7f), u2 = nextUniform(rng_);
        return std::sqrt(-2.f * std::log(u1)) * std::cos(2.f * kPi * u2);
    };
    for (auto& p : pours_) {
        p.due = std::min(p.due + static_cast<double>(p.rate) * dt, p.litres);
        // It lands in lumps: less than one waits, what one lands too much
        // comes off the next, and the last step lands all that is left.
        const bool   last  = p.due >= p.litres;
        const double ready = p.due * 1e-3;// m^3
        if (ready < kLump && !last) continue;
        // Thrown water comes in ropes and torn sheets: a few dozen gouts a
        // step, each spreading out from where it strikes.
        const float  lumps  = static_cast<float>(std::min(ready / kLump, static_cast<double>(kMaxThrown)));
        const int    gouts  = std::max(1, static_cast<int>(lumps / 14.f + nextUniform(rng_)));
        const double none   = 1e-12;// m^3
        double       left   = p.litres * 1e-3;
        int          thrown = 0;
        const auto   room   = [&] { return parcels_.size() < kMaxParcels && thrown < kMaxThrown; };
        for (int g = 0; (g < gouts || last) && left > none && room(); ++g) {
            const float gx = p.centre.x + 0.55f * p.size.x * normal(), gy = p.centre.y + 0.55f * p.size.y * normal();
            const float s  = 0.5f + nextUniform(rng_);
            const float wide = 0.012f + 0.030f * nextUniform(rng_), out = 0.5f + 1.8f * nextUniform(rng_);
            const int   n    = std::max(1, static_cast<int>(lumps / gouts * 2.f * nextUniform(rng_) + 0.5f));
            for (int k = 0; k < n && left > none && room(); ++k, ++thrown) {
                const float ang = nextUniform(rng_) * 2.f * kPi, r = std::sqrt(nextUniform(rng_));
                const float c = std::cos(ang), q = std::sin(ang);
                const float v = std::min(kLump * std::exp(0.6f * normal() - 0.18f), static_cast<float>(left));
                left -= v;
                addParcel(gx + wide * r * c, gy + 1.6f * wide * r * q, s * p.velocity.x + out * r * c,
                          s * p.velocity.y + out * r * q, v, 0.55f + 0.45f * nextUniform(rng_));
            }
        }
        // More than the glass carries runs off it.
        const double landed = room() ? p.litres - left * 1e3 : p.due;
        p.due -= landed;
        p.litres -= landed;
    }
    pours_.erase(std::remove_if(pours_.begin(), pours_.end(), [](const Pour& p) { return p.litres * 1e-3 < 0.01 * kLump; }),
                 pours_.end());
}

float Windscreen::filmDepth(float x, float y) const {
    if (filmDepth_.empty() || std::isnan(x) || std::isnan(y)) return 0.f;
    const float u = std::clamp((x + 0.5f * filmNx_ * kFilmCell) / kFilmCell - 0.5f, 0.f, filmNx_ - 1.001f);
    const float v = std::clamp((y + 0.5f * filmNy_ * kFilmCell) / kFilmCell - 0.5f, 0.f, filmNy_ - 1.001f);
    const int   i = static_cast<int>(u), j = static_cast<int>(v);
    const float f = u - i, g = v - j;
    const float* row = filmDepth_.data() + static_cast<std::size_t>(j) * filmNx_ + i;
    return (row[0] * (1.f - f) + row[1] * f) * (1.f - g) + (row[filmNx_] * (1.f - f) + row[filmNx_ + 1] * f) * g;
}

void Windscreen::flow(float dt, const Vector3& vLocal, const Vector3& gLocal, const Vector3& windLocal) {
    if (parcels_.empty()) return;
    const float   kx = shape_.bendRadius > 0.f ? 1.f / shape_.bendRadius : 0.f;
    const float   ky = shape_.bendRadiusY > 0.f ? 1.f / shape_.bendRadiusY : 0.f;
    const float   hw = 0.5f * std::max(shape_.width, shape_.topWidth);
    const Vector3 rel = windLocal.clone().sub(vLocal);// the air as the moving glass meets it
    const float   clears = std::exp(-dt / kFoamLasts);

    struct Left {
        float x, y, volume;
        float own;// m of the film there that are the lump's own, which ends with it
    };
    const auto left = inBlocks<Left>(parcels_.size(), [&](std::size_t first, std::size_t last, std::vector<Left>& out) {
        for (std::size_t i = first; i < last; ++i) {
            Parcel& p = parcels_[i];
            p.age += dt;
            p.air *= clears;
            // It spreads until it is as thin as water lies on glass.
            const float rest = std::sqrt(p.volume / (kPi * kLumpRests));
            p.radius += (rest - p.radius) * std::min(1.f, 5.f * dt);
            const float own = p.volume / (kPi * p.radius * p.radius);
            const float e   = 1.5f * kFilmCell;
            const float h   = std::clamp(filmDepth(p.x, p.y), own, 4.0e-3f);
            const float sx  = (filmDepth(p.x + e, p.y) - filmDepth(p.x - e, p.y)) / (2.f * e);
            const float sy  = (filmDepth(p.x, p.y + e) - filmDepth(p.x, p.y - e)) / (2.f * e);

            Vector3 nrm(-kx * p.x, -ky * p.y, 1.f);
            nrm.normalize();
            const float gn = gLocal.dot(nrm), an = rel.dot(nrm);
            const float ux = rel.x - an * nrm.x + kParting * std::abs(an) * p.x / hw, uy = rel.y - an * nrm.y;
            const float shear = 0.5f * kRhoAir * kSkin * std::sqrt(ux * ux + uy * uy);// N/m^2 per m/s
            // The mean speed of a laminar film: the air's pull on its face, its own weight.
            float wx = shear * ux * h / (2.f * kMuWater) + (gLocal.x - gn * nrm.x) * h * h / (3.f * kNu);
            float wy = shear * uy * h / (2.f * kMuWater) + (gLocal.y - gn * nrm.y) * h * h / (3.f * kNu);
            const float w = std::sqrt(wx * wx + wy * wy);
            if (w > kFilmFastest) wx *= kFilmFastest / w, wy *= kFilmFastest / w;
            const float k = 1.f - std::exp(-dt * (3.f * kNu / (h * h) + 4.f));
            p.vx += (wx - p.vx) * k - kLevel * sx * dt;
            p.vy += (wy - p.vy) * k - kLevel * sy * dt;
            const float mx = p.vx * dt, my = p.vy * dt;
            p.x += mx;
            p.y += my;
            if (!(outline(p.x, p.y) <= 0.f)) {
                p.alive = false;
                continue;
            }
            // What it leaves behind, and what it ends as.
            p.shedAt -= std::sqrt(mx * mx + my * my);
            if (p.shedAt < 0.f) {
                p.shedAt = 0.16f;
                const float drop = std::min(0.12f * p.volume, 9.0e-9f);
                p.volume -= drop;
                out.push_back({p.x - 0.5f * p.radius * (p.vy > 0.f ? 0.3f : -0.3f), p.y - 0.7f * p.radius * (p.vy > 0.f ? 1.f : -1.f), drop, 0.f});
            }
            const float speed2 = p.vx * p.vx + p.vy * p.vy;
            if (p.volume < kLeastLump || (p.age > 0.35f && speed2 < 0.0036f && h < 1.3f * kLumpRests)) {
                // It breaks up into drops that hold all its water: each takes
                // a share of what is left, somewhere on the disc it covered.
                p.alive = false;
                const float r     = discRadius(p.radius);
                const float top   = 3.f * p.volume / (kPi * r * r);
                const bool  one   = p.volume <= kBead;
                float       water = p.volume;
                while (water > 0.f) {
                    const float drop = one || water < 0.25f * kBead ? water : water * (0.25f + 0.35f * nextUniform(p.lot));
                    const float at   = one ? 0.f : p.radius * std::sqrt(nextUniform(p.lot));
                    const float ang  = one ? 0.f : 2.f * kPi * nextUniform(p.lot);
                    const float q    = 1.f - at * at / (r * r);
                    out.push_back({p.x + at * std::cos(ang), p.y + at * std::sin(ang), drop, top * q * q});
                    water -= drop;
                }
            }
        }
    });
    for (const auto& block : left) {
        for (const auto& d : block) {
            if (filmDepth(d.x, d.y) - d.own < 2.5f * kWet) addBody(d.x, d.y, d.volume);
        }
    }
    // The drops the film lies over go under in it. Beside its water theirs is
    // next to nothing, and it is not kept.
    if (!filmDepth_.empty()) {
        for (auto& b : bodies_) {
            if (b.age > 0.05f && filmDepth(b.x, b.y) > 3.f * kWet) b.alive = false;
        }
    }
}

void Windscreen::layFilm() {
    if (parcels_.empty()) {
        filmDepth_.clear();
        filmAir_.clear();
        film_.clear();
        return;
    }
    filmNx_ = std::max(2, static_cast<int>(std::ceil(std::max(shape_.width, shape_.topWidth) / kFilmCell)));
    filmNy_ = std::max(2, static_cast<int>(std::ceil(shape_.height / kFilmCell)));
    const std::size_t cells = static_cast<std::size_t>(filmNx_) * filmNy_;
    // Each lump a soft disc, drawn out along its way. A few layers, each with
    // its own share of the lumps, summed in order: the same whatever the
    // number of threads.
    constexpr int kLayers = 6;
    std::vector<float> depth[kLayers], air[kLayers];
    const float x0 = -0.5f * filmNx_ * kFilmCell, y0 = -0.5f * filmNy_ * kFilmCell;
    ThreadPool::shared().parallelFor(0, kLayers, [&](int l) {
        auto& D = depth[l];
        auto& A = air[l];
        D.assign(cells, 0.f);
        A.assign(cells, 0.f);
        const std::size_t first = parcels_.size() * l / kLayers, last = parcels_.size() * (l + 1) / kLayers;
        for (std::size_t i = first; i < last; ++i) {
            const Parcel& p = parcels_[i];
            const float   v = std::sqrt(p.vx * p.vx + p.vy * p.vy);
            const float   e = 1.f + 1.6f * std::min(v, 2.2f) / 2.2f;
            const float   r = discRadius(p.radius);
            const float   a = r * std::sqrt(e), b = r / std::sqrt(e);
            const float   tx = v > 1e-4f ? p.vx / v : 1.f, ty = v > 1e-4f ? p.vy / v : 0.f;
            const float   ia = 1.f / a, ib = 1.f / b;
            const float   top = 3.f * p.volume / (kPi * a * b);
            const float   ex = std::sqrt(a * a * tx * tx + b * b * ty * ty), ey = std::sqrt(a * a * ty * ty + b * b * tx * tx);
            const int     i0 = std::max(0, static_cast<int>((p.x - ex - x0) / kFilmCell)), i1 = std::min(filmNx_ - 1, static_cast<int>((p.x + ex - x0) / kFilmCell));
            const int     j0 = std::max(0, static_cast<int>((p.y - ey - y0) / kFilmCell)), j1 = std::min(filmNy_ - 1, static_cast<int>((p.y + ey - y0) / kFilmCell));
            for (int j = j0; j <= j1; ++j) {
                const float dy  = y0 + (j + 0.5f) * kFilmCell - p.y;
                float*      row = D.data() + static_cast<std::size_t>(j) * filmNx_;
                float*      wh  = A.data() + static_cast<std::size_t>(j) * filmNx_;
                for (int c = i0; c <= i1; ++c) {
                    const float dx = x0 + (c + 0.5f) * kFilmCell - p.x;
                    const float s = (dx * tx + dy * ty) * ia, t = (dy * tx - dx * ty) * ib;
                    const float q = std::max(0.f, 1.f - s * s - t * t);
                    const float d = top * q * q;
                    row[c] += d;
                    wh[c] += d * p.air;
                }
            }
        }
    }, 1);
    filmDepth_.resize(cells);
    filmAir_.resize(cells);
    film_.resize(cells);
    ThreadPool::shared().parallelFor(0, filmNy_, [&](int j) {
        for (std::size_t k = static_cast<std::size_t>(j) * filmNx_, end = k + filmNx_; k < end; ++k) {
            float d = 0.f, a = 0.f;
            for (int l = 0; l < kLayers; ++l) d += depth[l][k], a += air[l][k];
            filmDepth_[k] = d;
            filmAir_[k]   = a;
            const auto deep  = static_cast<std::uint32_t>(std::min(d / kFilmDeepest, 1.f) * 65535.f + 0.5f);
            const auto white = static_cast<std::uint32_t>(std::clamp(a / std::max(d, 1e-6f), 0.f, 1.f) * 255.f + 0.5f);
            film_[k] = deep | (white << 16u);
        }
    }, 16);
}

void Windscreen::wipe(float dt) {
    for (std::size_t i = 0; i < wipers.size(); ++i) {
        const Wiper& w  = wipers[i];
        WiperState&  ws = wiperState_[i];
        const float  a0 = ws.angle;
        const float  period = std::max(w.period, 0.05f);
        if (w.on || ws.time > 0.f) {
            ws.time += dt;
            if (ws.time >= period + std::max(w.pause, 0.f)) ws.time = 0.f;
        }
        // The linkage turns the arm about sinusoidally: slow at both ends.
        const float u      = std::min(ws.time / period, 1.f);
        const float prevU  = ws.u;
        ws.u               = u;
        ws.angle           = w.parkAngle + w.sweep * 0.5f * (1.f - std::cos(2.f * kPi * u));
        const bool farEnd  = prevU < 0.5f && u >= 0.5f;
        const bool parkEnd = (prevU < 1.f && u >= 1.f) || u < prevU;// back, or already into the next stroke
        const float a1 = ws.angle;
        const float d1 = wrapPi(a1 - a0);

        if (std::abs(d1) > 1e-7f) {
            const float rIn = w.length - w.bladeLength, rOut = w.length;
            const auto wiped = inBlocks<float>(bodies_.size(), [&](std::size_t first, std::size_t last, std::vector<float>& out) {
                for (std::size_t k = first; k < last; ++k) {
                    Body& b = bodies_[k];
                    if (!b.alive) continue;
                    const float dx = b.x - w.pivot.x, dy = b.y - w.pivot.y;
                    const float r  = std::sqrt(dx * dx + dy * dy);
                    const float a  = b.radius;
                    if (r < rIn - a || r > rOut + a || r < 1e-3f) continue;
                    const float m  = (a + 0.004f) / r;
                    const float d  = wrapPi(std::atan2(dy, dx) - a0);
                    if (d >= std::min(0.f, d1) - m && d <= std::max(0.f, d1) + m) {
                        b.alive = false;
                        out.push_back(b.volume);
                    }
                }
            });
            for (const auto& block : wiped) {
                for (const float volume : block) ws.gathered += volume;
            }
            // The film it ploughs ahead of it, and off its end; what heaps up
            // too high for the blade is thrown off the glass.
            const float way = d1 > 0.f ? 1.f : -1.f, turn = d1 / dt;
            for (auto& p : parcels_) {
                if (!p.alive) continue;
                const float dx = p.x - w.pivot.x, dy = p.y - w.pivot.y;
                const float r  = std::sqrt(dx * dx + dy * dy);
                if (r < rIn || r > rOut + 0.004f) continue;
                const float m = 0.012f / r;
                const float d = wrapPi(std::atan2(dy, dx) - a0);
                if (d < std::min(0.f, d1) - (way > 0.f ? 0.3f * m : m) || d > std::max(0.f, d1) + (way > 0.f ? m : 0.3f * m)) continue;
                if (nextUniform(rng_) < std::min(0.5f, 900.f * filmDepth(p.x, p.y) * dt)) {
                    p.alive = false;
                    continue;
                }
                const float ang = a1 + way * (0.007f + 0.016f * nextUniform(rng_)) / r, c = std::cos(ang), s = std::sin(ang);
                const float out = r + (0.35f + 0.12f * std::abs(turn) * r) * dt;
                p.x = w.pivot.x + out * c, p.y = w.pivot.y + out * s;
                p.vx = -s * turn * r + 0.5f * c, p.vy = c * turn * r + 0.5f * s;
                p.air = std::max(p.air, 0.45f);
                if (outline(p.x, p.y) > 0.f) p.alive = false;
            }
        }

        // At each end of the stroke the blade leaves what it pushed in a row
        // of beads just past the end of its sweep (or off the glass's edge).
        // At each end of the stroke the blade leaves half of what it pushed in
        // a row of beads just past the end of its sweep; the rest it threw
        // off, and a bead that lands past the glass's edge is gone with it.
        if ((farEnd || parkEnd) && ws.gathered > 0.f) {
            const float endAngle = farEnd ? w.parkAngle + w.sweep : w.parkAngle;
            const float way      = (farEnd ? 1.f : -1.f) * (w.sweep >= 0.f ? 1.f : -1.f);
            const float bead     = sphereVolume(3.0e-3f);
            const int   beads    = std::clamp(static_cast<int>(ws.gathered * 0.5f / bead), 1, 24);
            const float each     = ws.gathered * 0.5f / beads;
            for (int k = 0; k < beads; ++k) {
                const float r   = w.length - w.bladeLength * nextUniform(rng_);
                const float ang = endAngle + way * 0.015f / std::max(r, 0.05f) * (1.f + nextUniform(rng_));
                addBody(w.pivot.x + r * std::cos(ang), w.pivot.y + r * std::sin(ang), each);
            }
            ws.gathered = 0.f;
        }
    }
}

void Windscreen::merge() {
    const float theta = math::degToRad(std::clamp(surface.contactAngle, 5.f, 170.f));
    const float cap   = capFactor(theta);
    const float maxHalf = 0.5f * std::max(shape_.width, shape_.topWidth);
    const float hh      = 0.5f * shape_.height;
    const int   nx = std::max(1, static_cast<int>(std::ceil(2.f * maxHalf / kMergeCell)));
    const int   ny = std::max(1, static_cast<int>(std::ceil(2.f * hh / kMergeCell)));
    grid_.assign(static_cast<std::size_t>(nx) * ny, -1);
    next_.assign(bodies_.size(), -1);
    std::vector<float> radius(bodies_.size(), 0.f);
    float              aMax = 0.f;
    auto cellOf = [&](float x, float y, int& cx, int& cy) {
        cx = std::clamp(static_cast<int>((x + maxHalf) / kMergeCell), 0, nx - 1);
        cy = std::clamp(static_cast<int>((y + hh) / kMergeCell), 0, ny - 1);
    };
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        if (!bodies_[i].alive) continue;
        radius[i] = bodies_[i].radius;
        aMax      = std::max(aMax, radius[i]);
        int cx, cy;
        cellOf(bodies_[i].x, bodies_[i].y, cx, cy);
        const std::size_t c = static_cast<std::size_t>(cy) * nx + cx;
        next_[i] = grid_[c];
        grid_[c] = static_cast<int>(i);
    }
    // First, which drops touch another at all: few do, and looking changes
    // nothing, so it is shared among threads. Nearly every drop is small, and
    // two of those meet only from neighbouring cells; the cells a larger one
    // can reach a small one in are marked, for a wider look.
    constexpr float           kSmall = 0.5f * kMergeCell;
    std::vector<std::uint8_t> marked(grid_.size(), 0);
    auto mark = [&](const Body& b, float reach) {
        int cx, cy;
        cellOf(b.x, b.y, cx, cy);
        const int k = static_cast<int>(std::ceil(reach / kMergeCell));
        for (int y = std::max(cy - k, 0); y <= std::min(cy + k, ny - 1); ++y) {
            const auto row = marked.begin() + static_cast<std::ptrdiff_t>(y) * nx;
            std::fill(row + std::max(cx - k, 0), row + std::min(cx + k, nx - 1) + 1, std::uint8_t{1});
        }
    };
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        if (bodies_[i].alive && radius[i] > kSmall) mark(bodies_[i], radius[i] + kSmall);
    }
    const auto touching = inBlocks<std::size_t>(bodies_.size(), [&](std::size_t first, std::size_t last, std::vector<std::size_t>& out) {
        for (std::size_t i = first; i < last; ++i) {
            const Body& b = bodies_[i];
            if (!b.alive) continue;
            int cx, cy;
            cellOf(b.x, b.y, cx, cy);
            const bool wide = radius[i] > kSmall || marked[static_cast<std::size_t>(cy) * nx + cx];
            const int  k    = wide ? static_cast<int>(std::ceil((radius[i] + aMax) / kMergeCell)) : 1;
            bool       hit  = false;
            for (int y = std::max(cy - k, 0); y <= std::min(cy + k, ny - 1) && !hit; ++y) {
                for (int x = std::max(cx - k, 0); x <= std::min(cx + k, nx - 1) && !hit; ++x) {
                    for (int j = grid_[static_cast<std::size_t>(y) * nx + x]; j >= 0 && !hit; j = next_[j]) {
                        const Body& o  = bodies_[j];
                        const float dx = o.x - b.x, dy = o.y - b.y;
                        const float touch = 0.9f * (radius[i] + radius[j]);
                        hit = static_cast<std::size_t>(j) != i && o.alive && dx * dx + dy * dy < touch * touch;
                    }
                }
            }
            if (hit) out.push_back(i);
        }
    });
    std::vector<std::uint8_t> touches(bodies_.size(), 0);
    for (const auto& block : touching) {
        for (const std::size_t i : block) touches[i] = 1;
    }

    // Then the merging itself, one drop after the other. A merged drop is
    // larger and sits elsewhere, so the drops round it look again.
    const float aLargest = aMax;
    std::fill(marked.begin(), marked.end(), std::uint8_t{0});
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        Body& b = bodies_[i];
        if (!b.alive) continue;
        int cx, cy;
        cellOf(b.x, b.y, cx, cy);
        if (!touches[i] && !marked[static_cast<std::size_t>(cy) * nx + cx]) continue;
        const int reach = static_cast<int>(std::ceil((radius[i] + aMax) / kMergeCell));
        for (int oy = -reach; oy <= reach; ++oy) {
            const int y = cy + oy;
            if (y < 0 || y >= ny) continue;
            for (int ox = -reach; ox <= reach; ++ox) {
                const int x = cx + ox;
                if (x < 0 || x >= nx) continue;
                for (int j = grid_[static_cast<std::size_t>(y) * nx + x]; j >= 0; j = next_[j]) {
                    if (static_cast<std::size_t>(j) == i) continue;
                    Body& o = bodies_[j];
                    if (!o.alive) continue;
                    const float dx = o.x - b.x, dy = o.y - b.y;
                    const float touch = 0.9f * (radius[i] + radius[j]);
                    if (dx * dx + dy * dy >= touch * touch) continue;
                    // Coalesce: the new drop sits at the centre of the water,
                    // and runs (or rests) as the bigger of the two did.
                    const float v = b.volume + o.volume;
                    b.x = (b.x * b.volume + o.x * o.volume) / v;
                    b.y = (b.y * b.volume + o.y * o.volume) / v;
                    if (o.volume > b.volume) {
                        b.vx = o.vx, b.vy = o.vy;
                        b.age = o.age;
                    }
                    b.volume  = v;
                    o.alive   = false;
                    radius[i] = b.radius = std::cbrt(3.f * v / (kPi * cap));
                    aMax      = std::max(aMax, radius[i]);
                    mark(b, radius[i] + aLargest);
                }
            }
        }
    }
}

void Windscreen::publish() {
    drops_.clear();
    drops_.reserve(bodies_.size());
    for (const auto& b : bodies_) {
        if (!b.alive) continue;
        Drop d;
        d.x = b.x, d.y = b.y;
        d.radius = b.radius;
        const float speed = std::sqrt(b.vx * b.vx + b.vy * b.vy);
        d.speed = speed;
        d.age   = b.age;
        if (speed > 1e-4f) {
            d.dirX       = b.vx / speed;
            d.dirY       = b.vy / speed;
            d.elongation = 1.f + 0.6f * std::min(speed / 0.15f, 1.f);
        }
        drops_.push_back(d);
    }
    ++dropsVersion_;

    // The wipers, laid on the outer face: a straight blade along the arm,
    // held out from the curved glass by the bend it spans.
    for (std::size_t i = 0; i < wiperState_.size() && i < wipers.size(); ++i) {
        auto& ws = wiperState_[i];
        if (!ws.mesh) continue;
        const Wiper& w  = wipers[i];
        const float  c  = std::cos(ws.angle), s = std::sin(ws.angle);
        const float  kx = shape_.bendRadius > 0.f ? 0.5f / shape_.bendRadius : 0.f;
        const float  ky = shape_.bendRadiusY > 0.f ? 0.5f / shape_.bendRadiusY : 0.f;
        // How far the glass bows out past the straight arm, at its middle.
        const float  sag = 0.25f * (kx * c * c + ky * s * s) * w.length * w.length;
        const Vector3 p0(w.pivot.x, w.pivot.y, surfaceZ(w.pivot.x, w.pivot.y));
        const float   tx = w.pivot.x + c * w.length, ty = w.pivot.y + s * w.length;
        Vector3       dir(tx - w.pivot.x, ty - w.pivot.y, surfaceZ(tx, ty) - p0.z);
        dir.normalize();
        Vector3 nIn(0.f, 0.f, 1.f);
        Vector3 side = nIn.clone().cross(dir).normalize();
        Vector3 up   = dir.clone().cross(side).normalize();// toward the seat
        Matrix4 basis;
        basis.makeBasis(dir, side, up);
        ws.mesh->quaternion.setFromRotationMatrix(basis);
        const float lift = sag + 0.006f;// the rubber's half height
        ws.mesh->position.set(p0.x, p0.y, p0.z - lift);
        if (auto blade = ws.mesh->getObjectByName("blade")) {
            blade->position.set(w.length - 0.5f * w.bladeLength, 0.f, 0.f);
        }
        if (auto arm = ws.mesh->getObjectByName("arm")) {
            const float len = std::max(0.05f, w.length - 0.5f * w.bladeLength);
            arm->position.set(0.5f * len, 0.f, -0.008f);
        }
    }
}
