// Schools of generated fish, swimming round the piles of a quay: saithe, a faster school of mackerel over them, and a few cod
// by the bottom.
//
//   school [--vulkan | --gl] [--view water | near | plain | above] [--species 0..2] [--count N] [--seed N] [--speed f]
//          [--at s] [--fright s] [--size WxH] [--film out.mp4 [--seconds s] [--fps f]]
//
// `--view near` goes along with one fish, `plain` shows one school in the light of a hall, from the side, and `above` from over it.
// Space gives them a fright, and `--fright` does so that long into a film. `--at` lets them swim that long first. `--film` writes a film with ffmpeg, which has to be on the PATH.

#include "renderer_factory.hpp"

#include "threepp/extras/fauna/School.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/threepp.hpp"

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

    // The bottom, falling off from the quay.
    float bottom(float x, float z) {

        static const math::ImprovedNoise noise;
        return -6.6f + 0.9f * noise.noise(x * 0.07f, 1.3f, z * 0.07f) + 0.28f * noise.noise(x * 0.33f, 5.1f, z * 0.33f) - 0.06f * z;
    }

    struct Pile {
        float x, z, radius;
    };
    constexpr Pile piles[]{{-3.2f, -3.5f, 0.24f}, {0.6f, -3.8f, 0.26f}, {4.4f, -3.4f, 0.24f}, {-3.0f, -7.4f, 0.25f}, {0.9f, -7.6f, 0.24f}, {4.6f, -7.2f, 0.25f}};

    std::shared_ptr<Mesh> makeBottom() {

        static const math::ImprovedNoise noise;
        auto g = PlaneGeometry::create(70.f, 70.f, 560, 560);
        g->rotateX(-math::PI / 2);
        auto* p = g->getAttribute<float>("position");
        std::vector<float> colours;
        for (int i = 0; i < p->count(); ++i) {
            const float x = p->getX(i), z = p->getZ(i);
            // ripples in the sand between patches of gravel
            const float gravel = std::clamp(0.35f + 1.6f * noise.noise(x * 0.16f, 7.f, z * 0.16f), 0.f, 1.f);
            const float bent = z + 0.5f * noise.noise(x * 0.5f, 2.f, z * 0.5f);
            p->setY(i, bottom(x, z) + (1.f - gravel) * 0.012f * std::sin(26.f * bent) + gravel * 0.035f * noise.noise(x * 5.3f, 1.f, z * 5.3f));
            const float grain = 1.f + 0.45f * noise.noise(x * 5.7f, 3.f, z * 5.7f) + 0.2f * noise.noise(x * 1.1f, 9.f, z * 1.1f);
            const Vector3 sand(0.36f, 0.31f, 0.22f), stones(0.15f, 0.14f, 0.11f);
            for (int c = 0; c < 3; ++c) colours.push_back(grain * (sand[c] + (stones[c] - sand[c]) * gravel));
        }
        g->setAttribute("color", FloatBufferAttribute::create(colours, 3));
        g->computeVertexNormals();
        auto m = MeshStandardMaterial::create();
        m->vertexColors = true;
        m->roughness = 1.f;
        auto mesh = Mesh::create(g, m);
        mesh->receiveShadow = true;
        return mesh;
    }

    std::shared_ptr<Group> makeRocks() {

        using namespace terrain;
        auto group = Group::create();
        math::Rng rng(41);
        struct Kind {
            RockShape shape;
            RockLook look;
            float size, from, to;
            int count;
        };
        const Kind kinds[]{{RockShape::Boulder, RockLook::Weathered, 1.7f, 0.5f, 1.2f, 16},
                           {RockShape::Block, RockLook::Textured, 1.5f, 0.4f, 1.2f, 14},
                           {RockShape::Slab, RockLook::Weathered, 1.6f, 0.6f, 1.2f, 8},
                           {RockShape::Cobble, RockLook::Weathered, 0.3f, 0.4f, 1.3f, 260}};
        std::uint64_t seed = 70;
        for (const auto& kind : kinds) {
            RockParams p;
            p.shape = kind.shape;
            p.size = kind.size;
            p.seed = ++seed;
            p.dress(kind.look);
            p.moss = 0.35f;// weed
            p.lichen = 0.f;
            const auto rock = makeRock(p);
            auto mesh = InstancedMesh::create(rock.levels[1], rock.material, static_cast<std::size_t>(kind.count));
            mesh->castShadow = mesh->receiveShadow = true;
            for (int i = 0; i < kind.count; ++i) {
                // in heaps, thinning outwards
                const float a = rng.nextFloat(0.f, 2.f * math::PI), r = 5.5f * std::sqrt(rng.nextFloat()) * rng.nextFloat(0.3f, 1.f);
                const int heap = rng.nextInt(0, 3);
                const float x = std::array{-6.f, 3.5f, 8.5f, -1.f}[static_cast<std::size_t>(heap)] + r * std::cos(a), z = std::array{-2.f, 1.5f, -6.f, -9.f}[static_cast<std::size_t>(heap)] + r * std::sin(a);
                const float scale = rng.nextFloat(kind.from, kind.to);
                Quaternion q;
                q.setFromAxisAngle({0.f, 1.f, 0.f}, rng.nextFloat(0.f, 2.f * math::PI));
                mesh->setMatrixAt(static_cast<std::size_t>(i), Matrix4().compose({x, bottom(x, z) - 0.05f * kind.size * scale, z}, q, {scale, scale, scale}));
            }
            group->add(mesh);
        }
        return group;
    }

    std::shared_ptr<Group> makePiles(float top) {

        static const math::ImprovedNoise noise;
        auto group = Group::create();
        auto m = MeshStandardMaterial::create();
        m->vertexColors = true;
        m->roughness = 0.9f;
        for (const auto& pile : piles) {
            const float from = bottom(pile.x, pile.z) - 0.5f, height = top - from;
            auto g = CylinderGeometry::create(pile.radius, pile.radius * 1.06f, height, 128, 480);
            auto* p = g->getAttribute<float>("position");
            std::vector<float> colours;
            for (int i = 0; i < p->count(); ++i) {
                const float x = p->getX(i), y = p->getY(i) + from + 0.5f * height, z = p->getZ(i), a = std::atan2(z, x);
                // timber, and what grows on it: thick below the tide mark
                const float grown = std::clamp(0.7f + 1.2f * noise.noise(4.f * std::cos(a) + pile.x, 1.7f * y, 4.f * std::sin(a)), 0.f, 1.f) * std::clamp(-2.f * (y + 0.3f), 0.f, 1.f);
                const float out = 1.f + grown * (0.10f + 0.16f * noise.noise(14.f * std::cos(a), 9.f * y, 14.f * std::sin(a) + pile.z)) + 0.02f * std::sin(9.f * a);
                p->setX(i, x * out), p->setZ(i, z * out);
                const float grain = 1.f + 0.4f * noise.noise(11.f * std::cos(a), 6.f * y, 11.f * std::sin(a));
                const Vector3 wood(0.13f, 0.095f, 0.065f), weed(0.12f, 0.13f, 0.06f);
                for (int c = 0; c < 3; ++c) colours.push_back(grain * (wood[c] + (weed[c] - wood[c]) * grown));
            }
            g->setAttribute("color", FloatBufferAttribute::create(colours, 3));
            g->computeVertexNormals();
            auto mesh = Mesh::create(g, m);
            mesh->position.set(pile.x, from + 0.5f * height, pile.z);
            mesh->castShadow = mesh->receiveShadow = true;
            group->add(mesh);
        }
        return group;
    }

    // A film, frame by frame down a pipe to ffmpeg.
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

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string view = "water", film;
    int species = 0, count = 0, seed = 0, width = 0, height = 0;
    float at = 0.f, fright = -1.f, seconds = 10.f, fps = 60.f, speed = 0.f;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool more = i + 1 < argc;
        if (arg == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (arg == "--gl") api = GraphicsAPI::OpenGL;
        else if (arg == "--view" && more) view = argv[++i];
        else if (arg == "--species" && more) species = std::clamp(std::atoi(argv[++i]), 0, 2);
        else if (arg == "--count" && more) count = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--seed" && more) seed = std::atoi(argv[++i]);
        else if (arg == "--speed" && more) speed = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--at" && more) at = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--fright" && more) fright = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--seconds" && more) seconds = static_cast<float>(std::atof(argv[++i]));
        else if (arg == "--fps" && more) fps = std::max(1.f, static_cast<float>(std::atof(argv[++i])));
        else if (arg == "--film" && more) film = argv[++i];
        else if (arg == "--size" && more) std::sscanf(argv[++i], "%dx%d", &width, &height);
    }
    const bool wet = view == "water" || view == "near";

    auto window = Canvas::Parameters().title("School").antialiasing(4);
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
    const std::string sky = std::string(DATA_FOLDER) + "/textures/env/" + (wet ? "kloofendal_48d_partly_cloudy_puresky_2k.hdr" : "empty_warehouse_01_2k.hdr");
    if (auto light = loader.load(sky)) scene.environment = light;
    auto sun = DirectionalLight::create(Color(1.f, 0.96f, 0.90f), wet ? 5.f : 2.2f);
    if (wet) sun->position.set(5.f, 14.f, -4.f);
    else sun->position.set(6.f, 5.2f, 3.2f);
    sun->castShadow = true;
    auto* reach = sun->shadow->camera->as<OrthographicCamera>();
    reach->left = reach->bottom = wet ? -14.f : -4.f;
    reach->right = reach->top = wet ? 14.f : 4.f;
    reach->nearPlane = 0.5f;
    reach->farPlane = 40.f;
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0004f;
    sun->shadow->normalBias = 0.01f;
    scene.add(sun);

    // How far a point is from the bottom and the piles.
    const auto solid = [](const Vector3& p) {
        float d = p.y - bottom(p.x, p.z);
        for (const auto& pile : piles) d = std::min(d, std::hypot(p.x - pile.x, p.z - pile.z) - 1.25f * pile.radius);
        return d;
    };
    Vector3 lens(0.f, 1e3f, 0.f);
    const float room = view == "near" ? 0.12f : 0.45f;
    std::vector<std::shared_ptr<School>> schools;
    if (wet) {
        const Color water(0.022f, 0.115f, 0.125f);
        scene.add(makeBottom());
        scene.add(makeRocks());
        bool sea = false;
#ifdef THREEPP_WITH_VULKAN
        if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get())) {
            sea = true;
            Ocean::Options o;
            o.size = 400.f;
            o.windSpeed = 4.f;
            scene.add(Ocean::create(o));
            scene.background = scene.environment;
            vk->setFogWaterSurfaceY(0.f);
            vk->setUnderwaterMurk(VulkanRenderer::murkExtinctionFromColor(0.09f, water, 0.6f), water);
            vk->setUnderwaterAmbientFalloff(1.f);
        }
#endif
        if (!sea) {
            // GLRenderer has no water to be under: a haze of its colour, that the piles go up into
            const Color haze(0.10f, 0.33f, 0.36f);
            scene.background = haze;
            scene.fog = FogExp2(haze, 0.085f);
        }
        scene.add(makePiles(sea ? 1.6f : 30.f));
        const auto put = [&](FishSpecies kind, int n, const Vector3& center, const Vector3& extent) {
            SchoolParams p;
            p.fish.species = kind;
            p.fish.seed = static_cast<std::uint64_t>(seed);
            p.fish.spread = kind == FishSpecies::Mackerel ? 0.25f : 0.5f;
            p.count = n;
            p.center = center;
            p.reach = extent;
            schools.push_back(School::create(p));
            // they keep off the lens as well, as they would off a diver
            schools.back()->setSolids([&](const Vector3& p) { return std::min(solid(p), p.distanceTo(lens) - room); });
            scene.add(schools.back());
        };
        put(FishSpecies::Saithe, count ? count : 90, {0.f, -3.4f, -3.f}, {7.f, 1.2f, 5.f});
        put(FishSpecies::Mackerel, count ? count : 110, {0.f, -1.8f, -4.f}, {9.f, 0.7f, 6.f});
        put(FishSpecies::Cod, 8, {1.f, -5.4f, -1.f}, {6.f, 0.6f, 4.f});
    } else {
        scene.background = Color(0x9aa3a8);
        SchoolParams p;
        p.fish.species = static_cast<FishSpecies>(species);
        p.fish.seed = static_cast<std::uint64_t>(seed);
        p.fish.textureSize = 2048;
        p.fish.spread = species == 2 ? 0.25f : 0.5f;
        p.count = count ? count : 24;
        p.speed = speed;
        p.center.set(0.f, 0.f, 0.f);
        p.reach.set(2.5f, 0.8f, 2.5f);
        p.surface = 5.f;
        schools.push_back(School::create(p));
        scene.add(schools.back());
    }
    const auto advance = [&](float dt, const Camera* eye) { for (const auto& s : schools) s->update(dt, eye); };

    PerspectiveCamera camera(wet ? 55.f : 32.f, canvas.aspect(), 0.01f, 300.f);
    const auto middle = [&] {
        Vector3 sum;
        const auto& s = *schools.front();
        for (int i = 0; i < s.count(); ++i) sum += s.swimmer(i).position;
        return sum * (1.f / static_cast<float>(s.count()));
    };
    // A point moved out to a distance from the bottom and the piles.
    const auto clear = [&](Vector3 p, float distance) {
        for (int i = 0; i < 4; ++i) {
            const float d = solid(p), h = 0.02f;
            if (d > distance) break;
            const Vector3 out(solid({p.x + h, p.y, p.z}) - d, solid({p.x, p.y + h, p.z}) - d, solid({p.x, p.y, p.z + h}) - d);
            p += out * ((distance - d) / h);
        }
        return p;
    };
    Vector3 target = middle();
    float time = 0.f;
    // The camera keeps the school in the picture, without any hurry.
    const auto look = [&](float dt) {
        time += dt;
        target.lerp(middle(), dt > 0.f ? 1.f - std::exp(-dt / 1.5f) : 1.f);
        if (view == "near") {
            const auto& one = schools.front()->swimmer(0);
            const Vector3 left(one.heading.z, 0.f, -one.heading.x);
            const Vector3 eye = one.position + left * (1.3f * one.length) + one.heading * (0.9f * one.length) + Vector3(0.f, 0.12f, 0.f);
            const float k = dt > 0.f ? 1.f - std::exp(-dt / 0.35f) : 1.f;
            camera.position = clear(camera.position.lerp(clear(eye, 0.4f), k), 0.2f);
            target = one.position;
        } else if (view == "water") {
            // a diver's distance off, a little under them
            const float a = 0.35f + 0.25f * std::sin(0.11f * time);
            Vector3 eye = target + Vector3(4.6f * std::sin(a), -0.7f, 4.6f * std::cos(a));
            camera.position.lerp(clear(eye, 0.7f), dt > 0.f ? 1.f - std::exp(-dt / 1.2f) : 1.f);
        } else if (view == "above") {
            camera.position.copy(target).add({0.01f, 5.5f, 0.f});
        } else {
            camera.position.copy(target).add({4.f, 0.45f, 0.f});
        }
        camera.lookAt(target);
        lens = camera.position;
    };
    // the camera joins them for the last seconds, for them to make room
    const int before = static_cast<int>(at * 60.f), joins = std::max(0, before - 180);
    for (int i = 0; i < before; ++i) {
        advance(1.f / 60.f, nullptr);
        if (i >= joins) look(i == joins ? 0.f : 1.f / 60.f);
    }
    if (before == 0) look(0.f);

    const auto frighten = [&] { for (const auto& s : schools) s->frighten(camera.position + (target - camera.position) * 0.8f, 5.f); };

    if (!film.empty()) {
        const auto size = canvas.size();
        Film out(film, size.width(), size.height(), fps, dynamic_cast<GLRenderer*>(renderer.get()) != nullptr);
        const int frames = static_cast<int>(seconds * fps);
        for (int f = -20; f < frames; ++f) {
            // it settles on the first picture before it starts
            const float dt = f > 0 ? 1.f / fps : 0.f;
            if (fright >= 0.f && f == static_cast<int>(fright * fps)) frighten();
            advance(dt, &camera);
            look(dt);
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
        if (e.key == Key::SPACE) frighten();
    });
    canvas.addKeyListener(keys);
    Clock clock;
    canvas.animate([&] {
        const float dt = clock.getDelta();
        advance(dt, &camera);
        look(dt);
        renderer->render(scene, camera);
    });
}
