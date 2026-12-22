// Generated fish of flesh: they land, flop, tire and go limp.
//
//   soft_fish [--vulkan | --gl] [--view tub | floor | rail] [--count N] [--seed N] [--stamina s] [--vigour f] [--at s]
//             [--camera x,y,z,X,Y,Z] [--size WxH] [--film out.mp4 [--seconds s] [--fps f]]
//
// `--view tub` pours three dozen of them into a tub, `floor` lets a few flop on a wet floor and `rail` lays limp ones over a
// bar. `--at` lets that long pass first, `--camera` looks from one point to another. Space does it all again. `--film`
// writes a film with ffmpeg, which has to be on the PATH.

#include "renderer_factory.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/extras/fauna/SoftFish.hpp"
#include "threepp/geometries/RoundedBoxGeometry.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/threepp.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;

namespace {

    float cloud(float x, float y, int octaves, float seed) {

        static const math::ImprovedNoise noise;
        float sum = 0.f, a = 0.5f;
        for (int i = 0; i < octaves; ++i, a *= 0.5f, x *= 2.03f, y *= 2.03f) sum += a * noise.noise(x, y, seed + 3.7f * static_cast<float>(i));
        return sum;
    }

    // Concrete that has been hosed down: dark and shiny where the water stands.
    std::shared_ptr<Mesh> makeFloor() {

        constexpr int n = 3072;
        constexpr float field = 2.4f, side = 4.f * field;// m, of the piece that is painted: the floor is made of its mirror images
        std::vector<unsigned char> colour(4 * n * n), surface(4 * n * n);
        const auto byte = [](float f) { return static_cast<unsigned char>(std::lround(255.f * std::clamp(f, 0.f, 1.f))); };
        ThreadPool::shared().parallelFor(0, n, [&](int y) {
            for (int x = 0; x < n; ++x) {
                const float u = side * static_cast<float>(x) / n, v = side * static_cast<float>(y) / n;
                const float wet = std::clamp(2.6f * cloud(u * 0.8f, v * 0.8f, 6, 4.f) + 0.5f, 0.f, 1.f);
                const float worn = cloud(u * 1.7f, v * 1.7f, 7, 9.f), grit = cloud(u * 75.f, v * 75.f, 2, 1.f), stone = cloud(u * 31.f, v * 31.f, 2, 6.f);
                // cast in fields, with a joint between them
                const float joint = std::min(std::abs(std::fmod(u, field) - 0.5f * field), std::abs(std::fmod(v, field) - 0.5f * field));
                const float grey = (0.47f + 0.10f * worn + 0.12f * grit + 0.09f * stone) * (1.f - 0.22f * wet) * (joint < 0.004f ? 0.45f : 1.f);
                const std::size_t i = 4 * (static_cast<std::size_t>(y) * n + static_cast<std::size_t>(x));
                colour[i] = byte(grey * 1.02f), colour[i + 1] = byte(grey), colour[i + 2] = byte(grey * 0.95f), colour[i + 3] = 255;
                surface[i] = 0, surface[i + 1] = byte(0.68f + 0.2f * grit * (1.f - wet) - 0.5f * wet * wet * (3.f - 2.f * wet)), surface[i + 2] = 0, surface[i + 3] = 255;
            }
        });
        const auto texture = [&](std::vector<unsigned char>& from, bool srgb) {
            auto t = DataTexture::create(ImageData{std::move(from)}, n, n);
            texgen::finishTexture(t, srgb, false, 8);
            t->wrapS = t->wrapT = TextureWrapping::MirroredRepeat;
            t->repeat.set(5.f, 5.f);
            return t;
        };
        auto m = MeshStandardMaterial::create();
        m->map = texture(colour, true);
        m->roughnessMap = texture(surface, false);
        m->roughness = 1.f;
        m->metalness = 0.f;
        auto floor = Mesh::create(PlaneGeometry::create(5.f * side, 5.f * side), m);
        floor->rotateX(-math::PI / 2);
        floor->receiveShadow = true;
        return floor;
    }

    // An insulated fish tub: thick walls of moulded plastic with a rim, on two feet. Inside it is 2 a long, 2 b wide and
    // `deep` deep, its bottom at `up`.
    struct Tub {
        float a = 0.56f, b = 0.41f, deep = 0.46f, up = 0.17f, wall = 0.055f;

        [[nodiscard]] std::shared_ptr<Object3D> make() const {
            auto g = Group::create();
            auto m = MeshStandardMaterial::create();
            m->color = Color(0x8d9ba3);
            m->roughness = 0.5f;
            m->metalness = 0.f;
            const auto box = [&](float x, float y, float z, float w, float h, float d, float r) {
                auto mesh = Mesh::create(RoundedBoxGeometry::create(w, h, d, 5, r), m);
                mesh->position.set(x, y, z);
                mesh->castShadow = mesh->receiveShadow = true;
                g->add(mesh);
            };
            const float t = wall, high = up + deep, w = 2.f * (a + t), d = 2.f * (b + t), base = 0.055f;
            box(0.f, base + 0.5f * (up - base), 0.f, w, up - base, d, 0.02f);
            for (float s : {-1.f, 1.f}) {
                box(s * (a + 0.5f * t), 0.5f * (high + base), 0.f, t, high - base, d, 0.022f);
                box(0.f, 0.5f * (high + base), s * (b + 0.5f * t), w, high - base, t, 0.022f);
                // the rim, and a rib round the middle
                box(s * (a + t), high - 0.035f, 0.f, 0.05f, 0.07f, d + 0.05f, 0.018f);
                box(0.f, high - 0.035f, s * (b + t), w + 0.05f, 0.07f, 0.05f, 0.018f);
                box(s * (a + t), base + 0.24f, 0.f, 0.022f, 0.05f, d + 0.022f, 0.01f);
                box(0.f, base + 0.24f, s * (b + t), w + 0.022f, 0.05f, 0.022f, 0.01f);
                box(s * (a - 0.10f), 0.04f, 0.f, 0.16f, 0.08f, d - 0.02f, 0.015f);
            }
            return g;
        }

        void holds(SoftMesh& body) const {
            const auto side = [&](const Vector3& at, const Vector3& normal, float friction) {
                SoftMesh::Collider c;
                c.a = at;
                c.b = normal;
                c.friction = friction;
                body.colliders.push_back(c);
            };
            side({0.f, up, 0.f}, {0.f, 1.f, 0.f}, 0.25f);
            for (float s : {-1.f, 1.f}) side({s * a, 0.f, 0.f}, {-s, 0.f, 0.f}, 0.15f), side({0.f, 0.f, s * b}, {0.f, 0.f, -s}, 0.15f);
        }
    };

    struct Film {
        std::FILE* pipe = nullptr;
        Film(const std::string& to, int w, int h, float fps, bool bottomUp) {
            const std::string run = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s " + std::to_string(w) + "x" + std::to_string(h) + " -r " + std::to_string(fps) +
                                    " -i - " + (bottomUp ? "-vf vflip " : "") + "-c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -movflags +faststart \"" + to + "\"";
#ifdef _WIN32
            pipe = _popen(run.c_str(), "wb");
#else
            pipe = popen(run.c_str(), "w");
#endif
        }
        [[nodiscard]] bool add(const std::vector<unsigned char>& rgb) const { return pipe && std::fwrite(rgb.data(), 1, rgb.size(), pipe) == rgb.size(); }
        ~Film() {
            if (!pipe) return;
#ifdef _WIN32
            _pclose(pipe);
#else
            pclose(pipe);
#endif
        }
    };

    struct Drop {
        float when;
        Matrix4 pose;
        Vector3 velocity;
    };

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string view = "tub", film;
    SoftFishParams params;
    params.count = 0;
    params.stamina = 0.f;
    int width = 0, height = 0;
    float at = 0.f, seconds = 10.f, fps = 60.f;
    Vector3 eye, aim;
    bool placed = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool more = i + 1 < argc;
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--view" && more) view = argv[++i];
        else if (arg == "--count" && more) params.count = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--seed" && more) params.seed = static_cast<std::uint64_t>(std::atoi(argv[++i]));
        else if (arg == "--stamina" && more) params.stamina = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--vigour" && more) params.vigour = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--at" && more) at = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--seconds" && more) seconds = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--fps" && more) fps = std::max(1.f, static_cast<float>(std::atof(argv[++i])));
        else if (arg == "--film" && more) film = argv[++i];
        else if (arg == "--size" && more) std::sscanf(argv[++i], "%dx%d", &width, &height);
        else if (arg == "--camera" && more) placed = std::sscanf(argv[++i], "%f,%f,%f,%f,%f,%f", &eye.x, &eye.y, &eye.z, &aim.x, &aim.y, &aim.z) == 6;
    }
    const bool tubbed = view == "tub", railed = view == "rail";
    if (params.count == 0) params.count = tubbed ? 36 : 5;
    if (params.stamina == 0.f) params.stamina = 7.f;

    auto window = Canvas::Parameters().title("Soft fish").antialiasing(4);
    if (width > 0 && height > 0) window.size(width, height);
    Canvas canvas(window);
    auto renderer = createRenderer(canvas, api);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFC;

#ifdef THREEPP_WITH_VULKAN
    // every pixel for a film or a picture
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get()); vk && (!film.empty() || canvas.headless())) vk->setRenderScale(1.f);
#endif

    Scene scene;
    RGBELoader loader;
    if (auto hall = loader.load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) {
        scene.environment = hall;
        scene.background = hall;
    }
    auto sun = DirectionalLight::create(Color(1.f, 0.96f, 0.90f), 2.2f);
    sun->position.set(2.2f, 4.6f, 1.4f);
    sun->castShadow = true;
    auto* reach = sun->shadow->camera->as<OrthographicCamera>();
    reach->left = reach->bottom = -1.8f;
    reach->right = reach->top = 1.8f;
    reach->nearPlane = 0.5f;
    reach->farPlane = 9.f;
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0004f;
    sun->shadow->normalBias = 0.004f;
    scene.add(sun);
    scene.add(makeFloor());

    auto fish = SoftFish::create(params);
    scene.add(fish);
    auto& body = *fish->body();
    const Tub tub;
    constexpr float bar = 0.95f, thick = 0.03f;
    if (tubbed) {
        scene.add(tub.make());
        tub.holds(body);
    } else {
        SoftMesh::Collider ground;
        ground.friction = 0.35f;
        body.colliders.push_back(ground);
    }
    if (railed) {
        auto steel = MeshStandardMaterial::create();
        steel->color = Color(0xb8bcc0);
        steel->roughness = 0.35f;
        steel->metalness = 1.f;
        const auto pipe = [&](const Vector3& from, const Vector3& to) {
            const Vector3 way = to - from;
            auto mesh = Mesh::create(CylinderGeometry::create(thick, thick, way.length(), 48), steel);
            mesh->position = (from + to) * 0.5f;
            mesh->quaternion.setFromUnitVectors({0.f, 1.f, 0.f}, way * (1.f / way.length()));
            mesh->castShadow = mesh->receiveShadow = true;
            scene.add(mesh);
        };
        pipe({0.f, bar, -1.1f}, {0.f, bar, 1.1f});
        for (float s : {-1.f, 1.f}) pipe({0.f, 0.f, s * 1.1f}, {0.f, bar + thick, s * 1.1f});
        SoftMesh::Collider c;
        c.shape = SoftMesh::Collider::Shape::Capsule;
        c.a.set(0.f, bar, -1.1f);
        c.b.set(0.f, bar, 1.1f);
        c.radius = thick;
        c.friction = 0.9f;
        body.colliders.push_back(c);
    }

    // Who comes when, from where.
    std::vector<Drop> drops;
    math::Rng rng(params.seed + 77);
    for (int i = 0; i < fish->count(); ++i) {
        Drop d;
        const float side = rng.nextFloat() < 0.5f ? 1.f : -1.f;
        if (railed) {
            const float z = fish->count() > 1 ? -0.8f + 1.6f * static_cast<float>(i) / static_cast<float>(fish->count() - 1) : 0.f;
            d.when = 0.f;// they are there when the picture starts
            // across the bar on their sides, about where they balance
            d.pose.makeRotationFromEuler(Euler(0.f, side * 0.5f * math::PI + rng.nextFloat(-0.2f, 0.2f), side * 0.5f * math::PI, Euler::RotationOrders::YXZ));
            Vector3 middle = fish->fish(i).center;
            middle.transformDirection(d.pose).multiplyScalar(fish->fish(i).center.length());
            d.pose.setPosition(rng.nextFloat(-0.02f, 0.02f) - middle.x, 1.2f, z - middle.z);
        } else if (tubbed) {
            d.when = 0.15f + 0.14f * static_cast<float>(i) + rng.nextFloat(0.f, 0.07f);
            const float turn = side * 0.5f * math::PI + rng.nextFloat(-0.7f, 0.7f);
            d.pose.makeRotationFromEuler(Euler(rng.nextFloat(-0.4f, 0.6f), turn, rng.nextFloat(-math::PI, math::PI)));
            d.pose.setPosition(rng.nextFloat(-0.14f, 0.14f), 1.75f, rng.nextFloat(-0.13f, 0.13f));
            d.velocity.set(rng.nextFloat(-0.2f, 0.2f), -1.2f, rng.nextFloat(-0.2f, 0.2f));
        } else {
            d.when = 0.1f + 0.35f * static_cast<float>(i);
            const float a = 2.f * math::PI * (static_cast<float>(i) * 0.382f), r = 0.55f * std::sqrt((static_cast<float>(i) + 0.4f) / static_cast<float>(fish->count()));
            d.pose.makeRotationFromEuler(Euler(rng.nextFloat(-0.2f, 0.2f), rng.nextFloat(-math::PI, math::PI), side * rng.nextFloat(1.1f, 1.6f)));
            d.pose.setPosition(r * std::cos(a), 1.25f, r * std::sin(a));
        }
        drops.push_back(d);
    }

    float time = 0.f;
    const auto advance = [&](float dt) {
        for (int i = 0; i < fish->count(); ++i) {
            const auto& d = drops[static_cast<std::size_t>(i)];
            if (d.when >= time && d.when < time + dt) {
                fish->setLife(i, railed ? 0.f : 1.f);
                fish->place(i, d.pose, d.velocity);
            }
        }
        fish->update(dt);
        time += dt;
    };

    PerspectiveCamera camera(tubbed ? 34.f : 32.f, canvas.aspect(), 0.02f, 60.f);
    OrbitControls controls{camera, canvas};
    if (tubbed) {
        camera.position.set(0.95f, 1.95f, 1.30f);
        controls.target.set(0.f, 0.40f, 0.02f);
    } else if (railed) {
        camera.position.set(2.3f, 1.25f, 0.95f);
        controls.target.set(0.f, 0.74f, 0.05f);
    } else {
        camera.position.set(1.25f, 0.95f, 1.45f);
        controls.target.set(0.f, 0.06f, 0.f);
    }
    if (placed) {
        camera.position.copy(eye);
        controls.target.copy(aim);
    }
    controls.update();

    for (float t = 0.f; t < at; t += 1.f / 60.f) {
        advance(1.f / 60.f);
        // a renderer takes the steps as it draws, and a mesh nobody draws gives them up
        if (dynamic_cast<GLRenderer*>(renderer.get())) body.solve();
        else renderer->render(scene, camera);
    }

    if (!film.empty()) {
        const auto size = canvas.size();
        Film out(film, size.width(), size.height(), fps, dynamic_cast<GLRenderer*>(renderer.get()) != nullptr);
        const int frames = static_cast<int>(seconds * fps);
        for (int f = -20; f < frames; ++f) {
            // it settles on the first picture before it starts
            if (f > 0) advance(1.f / fps);
            renderer->setSimTime(static_cast<double>(std::max(f, 0)) / fps);
            renderer->render(scene, camera);
            if (f >= 0 && !out.add(renderer->readRGBPixels())) {
                std::cerr << "ffmpeg took no frames" << std::endl;
                return 1;
            }
        }
        return 0;
    }

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });
    KeyAdapter keys(KeyAdapter::Mode::KEY_PRESSED, [&](KeyEvent e) {
        if (e.key == Key::SPACE) time = 0.f;
    });
    canvas.addKeyListener(keys);
    Clock clock;
    canvas.animate([&] {
        advance(std::min(clock.getDelta(), 0.05f));
        renderer->render(scene, camera);
    });
}
