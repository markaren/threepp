// Four effects on ParticleSprites, which draws particles and leaves their lives to the
// caller: the Emitter below starts them, moves them and ends them.

#include "renderer_factory.hpp"

#include "threepp/objects/ParticleSprites.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <cmath>
#include <functional>
#include <limits>

using namespace threepp;

namespace {

    struct Particle {
        Vector3 position;
        Vector3 velocity;
        float angle = 0.f;// radians
        float spin = 0.f; // radians per second
        float age = std::numeric_limits<float>::infinity();
    };

    // A value over a particle's age: linear between the keys, held before the first and after the last.
    template<class T>
    struct Curve {
        struct Key {
            float age;
            T value;
        };
        std::vector<Key> keys;

        [[nodiscard]] T at(float age) const {
            if (age <= keys.front().age) return keys.front().value;
            for (size_t i = 1; i < keys.size(); ++i) {
                const Key& a = keys[i - 1];
                const Key& b = keys[i];
                if (age < b.age) return a.value + (b.value - a.value) * ((age - a.age) / (b.age - a.age));
            }
            return keys.back().value;
        }
    };

    struct Effect {
        std::string name;
        std::string texture;
        Blending blending = Blending::Normal;// Normal is lit by the scene, Additive glows

        float rate = 100;                                        // particles per second
        float lifetime = 1;                                      // seconds
        float duration = std::numeric_limits<float>::infinity();// seconds of emission: short is a burst

        std::function<void(Particle&)> launch;// gives a new particle its place and motion
        Vector3 acceleration;

        Curve<float> size;
        Curve<float> opacity;
        Curve<Vector3> hsl;
    };

    class Emitter {

    public:
        explicit Emitter(Effect effect)
            : effect_(std::move(effect)),
              // every particle that can be alive at once
              particles_(static_cast<size_t>(std::ceil(effect_.rate * std::min(effect_.lifetime, effect_.duration))) + 1),
              sprites_(ParticleSprites::create(particles_.size(), TextureLoader().load(std::string(DATA_FOLDER) + "/textures/" + effect_.texture, ColorSpace::sRGB))) {

            sprites_->mesh().material()->blending = effect_.blending;
            sprites_->hideAll();
            sprites_->commit();
        }

        [[nodiscard]] const std::shared_ptr<ParticleSprites>& sprites() const { return sprites_; }

        void update(float dt) {

            if (age_ < effect_.duration) due_ += effect_.rate * std::min(dt, effect_.duration - age_);
            age_ += dt;

            for (size_t i = 0; i < particles_.size(); ++i) {
                auto& p = particles_[i];

                p.age += dt;
                if (p.age < effect_.lifetime) {
                    p.position.addScaledVector(p.velocity, dt);
                    p.velocity.addScaledVector(effect_.acceleration, dt);
                    p.angle += p.spin * dt;
                } else if (due_ >= 1) {
                    due_ -= 1;
                    p = {};
                    p.age = 0;
                    effect_.launch(p);
                } else {
                    sprites_->hide(i);
                    continue;
                }

                const auto hsl = effect_.hsl.at(p.age);
                sprites_->set(i, p.position, effect_.size.at(p.age), effect_.opacity.at(p.age), Color().setHSL(hsl.x, hsl.y, hsl.z), p.angle);
            }
            sprites_->commit();
        }

    private:
        Effect effect_;
        std::vector<Particle> particles_;
        std::shared_ptr<ParticleSprites> sprites_;
        float age_ = 0;
        float due_ = 0;// particles to start
    };

    Vector3 randomIn(const Vector3& box) {

        return {math::randFloatSpread(box.x), math::randFloatSpread(box.y), math::randFloatSpread(box.z)};
    }

    Vector3 randomDirection() {

        const float z = math::randFloat(-1, 1);
        const float turn = math::randFloat(0, math::TWO_PI);
        const float r = std::sqrt(1 - z * z);
        return {r * std::cos(turn), r * std::sin(turn), z};
    }

    Effect fountain() {

        Effect e;
        e.name = "fountain";
        e.texture = "star.png";
        e.rate = 200;
        e.lifetime = 3;
        e.launch = [](Particle& p) {
            p.position = randomIn({1, 0, 1});
            p.velocity = Vector3(0, 16, 0) + randomIn({10, 2, 10});
            p.angle = math::randFloatSpread(math::TWO_PI);
            p.spin = math::randFloatSpread(math::degToRad(144));
        };
        e.acceleration = {0, -10, 0};
        e.size = {{{0, 0.1}, {1, 2}}};
        e.opacity = {{{2, 1}, {3, 0}}};
        e.hsl = {{{0.5, {0, 1, 0.5}}, {2, {0.8, 1, 0.5}}}};
        return e;
    }

    Effect smoke() {

        Effect e;
        e.name = "smoke";
        e.texture = "smokeparticle.png";
        e.rate = 200;
        e.lifetime = 2;
        e.launch = [](Particle& p) {
            p.position = randomIn({1, 0, 1});
            p.velocity = Vector3(0, 15, 0) + randomIn({8, 5, 8});
            p.angle = math::randFloatSpread(math::TWO_PI);
            p.spin = math::randFloatSpread(math::degToRad(72));
        };
        e.acceleration = {0, -1, 0};
        e.size = {{{0, 1}, {1, 10}}};
        e.opacity = {{{0.8, 0.5}, {2, 0}}};
        e.hsl = {{{0.4, {0, 0, 0.2}}, {1, {0, 0, 0.5}}}};
        return e;
    }

    Effect fireball() {

        Effect e;
        e.name = "fireball";
        e.texture = "smokeparticle.png";
        e.blending = Blending::Additive;
        e.rate = 60;
        e.lifetime = 1.5;
        e.launch = [](Particle& p) { p.position = Vector3(0, 5, 0) + randomDirection() * 2.f; };
        e.size = {{{0, 0.1}, {1, 15}}};
        e.opacity = {{{0.7, 1}, {1, 0}}};
        e.hsl = {{{0, {0.02, 1, 0.2}}}};
        return e;
    }

    Effect firework() {

        Effect e;
        e.name = "firework";
        e.texture = "spark.png";
        e.blending = Blending::Additive;
        e.rate = 3000;
        e.lifetime = 2.5;
        e.duration = 0.2;
        e.launch = [](Particle& p) {
            const auto outward = randomDirection();
            p.position = Vector3(0, 10, 0) + outward * 10.f;
            p.velocity = outward * (9 + math::randFloatSpread(10));
        };
        e.acceleration = {0, -8, 0};
        e.size = {{{0.3, 0.5}, {0.6, 4}, {1.3, 0.1}}};
        e.opacity = {{{0.2, 0.75}, {0.7, 1}, {2.5, 0}}};
        e.hsl = {{{0.4, {0, 1, 1}}, {0.8, {0, 1, 0.6}}, {1, {0.8, 1, 0.6}}}};
        return e;
    }

}// namespace

int main() {

    Canvas canvas("Particle system", {{"aa", 4}});
    auto renderer = createRenderer(canvas);
    renderer->checkShaderErrors = true;

    Scene scene;
    scene.background = Color::gray;
    // As much light from all round as shows a lit sprite in its own colour.
    scene.add(AmbientLight::create(0xffffff, math::PI));
    PerspectiveCamera camera(75, canvas.aspect(), 0.1f, 1000);
    camera.position.set(0, 10, 35);

    auto grid = GridHelper::create();
    scene.add(grid);

    OrbitControls controls{camera, canvas};

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    const std::vector<Effect> demos{fountain(), smoke(), fireball(), firework()};
    size_t selected = 0;
    std::unique_ptr<Emitter> emitter;
    const auto start = [&](size_t index) {
        if (emitter) scene.remove(*emitter->sprites());
        selected = index;
        emitter = std::make_unique<Emitter>(demos[index]);
        scene.add(emitter->sprites());
    };
    start(0);

    std::vector<std::string> names;
    for (const auto& demo : demos) names.emplace_back(demo.name);

    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Make selection");
    panel.select("Demos", 0, names, {}).bind({[&] { return static_cast<int>(selected); },
                                              [&](const int& index) { start(index); }});
    panel.body().add<ui::RendererSettings>(*renderer, scene);


    Clock clock;
    canvas.animate([&] {
        const auto dt = clock.getDelta();

        emitter->update(dt * 0.5f);
        renderer->render(scene, camera);

        ui.render(*renderer);
    });
}
