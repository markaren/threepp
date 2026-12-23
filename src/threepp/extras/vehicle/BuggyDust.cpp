#include "threepp/extras/vehicle/BuggyDust.hpp"

#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/ParticleSprites.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace threepp;
using namespace threepp::vehicle;

namespace {

    constexpr std::size_t kPuffs = 900, kGrit = 500;

    float ramp(float a, float b, float x) {
        const float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
        return t * t * (3.f - 2.f * t);
    }

    // White, its shape in the alpha: `alpha` of a place, -1 to 1 both ways.
    template<class Alpha>
    std::shared_ptr<Texture> picture(int size, Alpha&& alpha) {

        std::vector<unsigned char> texels(static_cast<std::size_t>(size) * size * 4, 255);
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const float at = alpha(2.f * (static_cast<float>(x) + 0.5f) / static_cast<float>(size) - 1.f, 2.f * (static_cast<float>(y) + 0.5f) / static_cast<float>(size) - 1.f);
                texels[(static_cast<std::size_t>(y) * size + x) * 4 + 3] = static_cast<unsigned char>(std::lround(255.f * std::clamp(at, 0.f, 1.f)));
            }
        }
        auto out = DataTexture::create(ImageData{std::move(texels)}, size, size);
        out->minFilter = Filter::LinearMipmapLinear;
        out->magFilter = Filter::Linear;
        out->generateMipmaps = true;
        out->needsUpdate();
        return out;
    }

    // A billow, thicker here than there and ragged at its edge.
    std::shared_ptr<Texture> billow() {

        const math::ImprovedNoise noise;
        return picture(128, [&](float x, float y) {
            float lumps = 0.f, share = 0.55f, size = 1.7f;
            for (int octave = 0; octave < 4; ++octave, share *= 0.55f, size *= 2.1f) lumps += share * noise.noise(size * x + 7.3f, size * y + 2.9f, 3.7f * static_cast<float>(octave));
            const float r = std::hypot(x, y);
            return ramp(1.f, 0.1f, r + 0.55f * lumps * ramp(0.f, 0.5f, r)) * ramp(1.f, 0.8f, r) * (0.8f + 0.7f * lumps);
        });
    }

    // A crumb of soil.
    std::shared_ptr<Texture> crumb() {

        return picture(32, [](float x, float y) {
            const float a = std::atan2(y, x), edge = 0.72f + 0.13f * std::sin(3.f * a + 0.7f) + 0.07f * std::sin(5.f * a);
            return ramp(edge + 0.1f, edge - 0.1f, std::hypot(x, y));
        });
    }

}// namespace

struct BuggyDust::Impl {

    struct Bit {
        Vector3 at, going;
        float age = 0.f, life = 0.f, from = 0.f, to = 0.f, opacity = 0.f, angle = 0.f, turning = 0.f, floor = 0.f, shade = 1.f;
    };

    // Some particles of a kind, the oldest making room for the next.
    struct Kind {
        std::vector<Bit> bits;
        std::size_t next = 0, alive = 0;
        std::shared_ptr<ParticleSprites> sprites;

        Kind(std::size_t count, const std::shared_ptr<Texture>& image): bits(count), sprites(ParticleSprites::create(count, image)) {
            sprites->hideAll();
            sprites->commit();
        }

        void add(const Bit& bit) {
            bits[next] = bit;
            next = (next + 1) % bits.size();
        }

        // `move` says where a bit goes, `draw` what it looks like; drawn once more when the last has gone.
        template<class Move, class Draw>
        void update(float dt, Move&& move, Draw&& draw) {
            const auto before = alive;
            alive = 0;
            for (std::size_t i = 0; i < bits.size(); ++i) {
                auto& b = bits[i];
                if (b.life <= 0.f) continue;
                b.age += dt;
                if (b.age < b.life) move(b);
                if (b.age >= b.life) {
                    b.life = 0.f;
                    sprites->hide(i);
                    continue;
                }
                draw(i, b);
                ++alive;
            }
            if (alive > 0 || before > 0) sprites->commit();
        }
    };

    Kind puffs{kPuffs, billow()}, grit{kGrit, crumb()};
    math::Rng rng{41};
    std::array<float, 4> dusty{}, gritty{};// what each wheel still owes

    float some(float a, float b) { return rng.nextFloat(a, b); }

    void leave(const BuggyDynamics& car, int i, float dt, const Params& params) {

        const auto& w = car.wheels()[i];
        if (!w.grounded || dt <= 0.f) return;
        const float share = params.amount * (params.ground ? std::clamp(params.ground(w.contact), 0.f, 1.f) : 1.f);
        if (share <= 0.f) return;

        Vector3 ahead(std::sin(w.steer), 0.f, std::cos(w.steer)), aside(1.f, 0.f, 0.f);
        ahead.applyQuaternion(car.body.rotation);
        aside.applyQuaternion(car.body.rotation);
        const Vector3& going = car.body.velocity;
        const float pressed = std::clamp(w.load / (0.25f * Buggy::mass * car.settings.gravity), 0.f, 1.6f);
        const float over = going.dot(ahead), spun = w.speed * BuggyDynamics::rollingRadius - over;// the tread runs off to the rear
        const float rolls = ramp(2.5f, 14.f, std::abs(over)), slides = ramp(0.6f, 7.f, w.slide);
        const Vector3 thrown = ahead * (-0.32f * std::clamp(spun, -12.f, 12.f));

        dusty[i] += dt * share * pressed * (24.f * rolls + 42.f * slides);
        for (; dusty[i] >= 1.f; dusty[i] -= 1.f) {
            Bit b;
            const float strong = std::clamp(0.45f * rolls + 0.8f * slides, 0.f, 1.f);
            // from anywhere along the way of this frame, so that it comes in no waves
            b.at = w.contact - going * some(0.f, dt) + aside * some(-0.16f, 0.16f) - ahead * some(0.05f, 0.35f) + Vector3(0.f, some(0.08f, 0.22f), 0.f);
            b.going = going * some(0.12f, 0.32f) + thrown * some(0.3f, 1.f) + aside * some(-0.7f, 0.7f) + Vector3(0.f, some(0.3f, 0.7f) + 1.1f * strong * some(0.f, 1.f), 0.f);
            b.life = some(1.6f, 2.9f) + 1.8f * strong * some(0.2f, 1.f);
            b.from = some(0.3f, 0.5f);
            b.to = some(1.5f, 2.4f) + 1.8f * strong * some(0.3f, 1.f);
            b.opacity = some(0.26f, 0.44f) * (0.5f + 0.7f * strong) * std::sqrt(share);
            b.angle = some(0.f, 6.28f);
            b.turning = some(-0.5f, 0.5f);
            b.floor = w.contact.y;
            b.shade = some(0.88f, 1.08f);
            puffs.add(b);
        }

        gritty[i] += dt * share * pressed * (5.f * rolls + 110.f * slides * ramp(0.5f, 4.f, std::abs(spun) + 0.4f * w.slide));
        for (; gritty[i] >= 1.f; gritty[i] -= 1.f) {
            Bit b;
            b.at = w.contact - going * some(0.f, dt) + aside * some(-0.13f, 0.13f) + Vector3(0.f, some(0.f, 0.06f), 0.f);
            const float hard = some(0.4f, 1.6f);
            b.going = going * some(0.1f, 0.35f) + thrown * hard + aside * some(-0.9f, 0.9f) + Vector3(0.f, some(0.6f, 1.5f) + 0.22f * hard * std::min(12.f, std::abs(spun) + 0.5f * w.slide), 0.f);
            b.life = 1.5f;
            b.from = b.to = some(0.012f, 0.03f) * (rng.nextFloat() < 0.12f ? 1.9f : 1.f);
            b.opacity = 1.f;
            b.angle = some(0.f, 6.28f);
            b.turning = some(-14.f, 14.f);
            b.floor = w.contact.y - 0.12f;
            b.shade = some(0.25f, 0.5f);
            grit.add(b);
        }
    }

    void update(float dt, const BuggyDynamics& car, const Params& params) {

        for (int i = 0; i < 4; ++i) leave(car, i, dt, params);
        const auto tint = [&](float shade) { return Color(params.color).multiplyScalar(shade); };

        const float drag = std::exp(-1.9f * dt);
        puffs.update(
                dt,
                [&](Bit& b) {
                    b.going = params.wind + (b.going - params.wind) * drag;
                    b.at.addScaledVector(b.going, dt);
                    b.at.y = std::max(b.at.y, b.floor + 0.12f);
                    b.angle += b.turning * dt;
                },
                [&](std::size_t i, const Bit& b) {
                    const float t = b.age / b.life;
                    puffs.sprites->set(i, b.at, b.from + (b.to - b.from) * std::sqrt(t), b.opacity * ramp(0.f, 0.08f, t) * (1.f - t) * (1.f - 0.4f * t), tint(b.shade), b.angle);
                });

        const float slowed = std::exp(-0.35f * dt);
        grit.update(
                dt,
                [&](Bit& b) {
                    b.going *= slowed;
                    b.going.y -= 9.81f * dt;
                    b.at.addScaledVector(b.going, dt);
                    b.angle += b.turning * dt;
                    if (b.at.y < b.floor) b.age = b.life;
                },
                [&](std::size_t i, const Bit& b) { grit.sprites->set(i, b.at, b.from, 1.f, tint(b.shade), b.angle); });
    }
};

BuggyDust::BuggyDust(const Params& p): params(p), pimpl_(std::make_unique<Impl>()) {

    // Thick enough to shade itself: brightest with the sun behind the one who looks.
    pimpl_->puffs.sprites->setAnisotropy(0.1f);
    pimpl_->puffs.sprites->setSelfShadowing(0.35f);
    pimpl_->grit.sprites->setAnisotropy(0.f);
    for (auto* kind : {&pimpl_->puffs, &pimpl_->grit}) add(kind->sprites);
}

BuggyDust::~BuggyDust() = default;

std::shared_ptr<BuggyDust> BuggyDust::create() { return create(Params()); }

std::shared_ptr<BuggyDust> BuggyDust::create(const Params& params) { return std::shared_ptr<BuggyDust>(new BuggyDust(params)); }

void BuggyDust::update(float dt, const BuggyDynamics& car) { pimpl_->update(dt, car, params); }

void BuggyDust::clear() {

    for (auto* kind : {&pimpl_->puffs, &pimpl_->grit}) {
        for (auto& b : kind->bits) b.life = 0.f;
        kind->alive = 0;
        kind->sprites->hideAll();
        kind->sprites->commit();
    }
    pimpl_->dusty = pimpl_->gritty = {};
}
