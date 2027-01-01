// A layer cake and a knife. The cake is a SoftMesh with an `inside` material, so the knife parts it wherever its edge
// goes: along any way, all through or only some of it, and the pieces can be cut again. The layers are a picture of the
// inside that hangs on where a point was at rest (Params::insideUv), so they fit from cut to cut.
//
//   soft_cutting [--gl | --vulkan] [--film folder [--seconds s]] [--size WxH]
//
// It cuts by itself until you take the knife: hold the left button and move the mouse. Q and E lean it, A and D turn it,
// the arrows go round the cake, R brings a new one. --film writes every frame of the first seconds, without a window.
//
// VulkanRenderer solves the cake on the GPU; with GLRenderer it runs on the CPU.

#include "renderer_factory.hpp"

#include "threepp/extras/core/Shape.hpp"
#include "threepp/geometries/ExtrudeGeometry.hpp"
#include "threepp/geometries/RoundedBoxGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/objects/SoftMesh.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/threepp.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <map>

using namespace threepp;

namespace {

    constexpr float kLong = 0.20f, kHigh = 0.08f, kDeep = 0.10f;// m, the cake
    constexpr float kAcross = 0.40f;                            // m of it that the picture of the inside is wide

    // ── the inside ──────────────────────────────────────────────────────────────────────────────────────────────

    // Where a point of the cake is on that picture: up is up, and along is a bit of both ways, for a cut in any direction.
    Vector2 insideUv(const Vector3& p) { return {0.5f + (p.x + 1.7f * p.z) / kAcross, p.y / kHigh}; }

    std::shared_ptr<Material> makeInside() {
        constexpr int              w = 2048, h = 512;
        const math::ImprovedNoise  noise;
        std::vector<unsigned char> color(w * h * 4), normal(w * h * 4);
        std::vector<float>         up(w * h);
        struct Layer {
            float top;
            Color color;
            float pores;
        };
        const Color chocolate(0x2b140b), sponge(0xe2b066), cream(0xfff3dd), jam(0x9c1226);
        const std::array<Layer, 8> layers{{{0.04f, chocolate, 0.f}, {0.32f, sponge, 1.f}, {0.39f, cream, 0.f}, {0.62f, sponge, 1.f}, {0.655f, jam, 0.2f}, {0.70f, cream, 0.f}, {0.95f, sponge, 1.f}, {2.f, chocolate, 0.f}}};
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const float a = static_cast<float>(x) / w * kAcross * 1000.f, b = static_cast<float>(y) / h * kHigh * 1000.f;// mm
                const float v = b / (kHigh * 1000.f) + 0.012f * noise.noise(a * 0.09f, b * 0.05f, 3.f) + 0.006f * noise.noise(a * 0.5f, b * 0.5f, 9.f);
                const auto& l = *std::find_if(layers.begin(), layers.end(), [v](const Layer& s) { return v < s.top; });
                // Holes of two sizes, and a grain.
                const float big = std::max(0.f, noise.noise(a * 0.45f, b * 0.6f, 20.f) - 0.28f) * 3.f, small = std::max(0.f, noise.noise(a * 1.5f, b * 1.8f, 40.f) - 0.15f) * 1.6f;
                const float hole = std::min(1.f, big + small) * l.pores, grain = 1.f + (0.12f * l.pores + 0.03f) * noise.noise(a * 3.f, b * 3.f, 60.f);
                up[y * w + x] = -1.2f * hole;
                Color c = l.color;
                c.multiplyScalar((1.f - 0.5f * hole) * grain).convertLinearToSRGB();
                for (int k = 0; k < 3; ++k) color[(y * w + x) * 4 + k] = static_cast<unsigned char>(std::clamp(c[k], 0.f, 1.f) * 255.f);
                color[(y * w + x) * 4 + 3] = 255;
            }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const auto at = [&](int i, int j) { return up[std::clamp(j, 0, h - 1) * w + std::clamp(i, 0, w - 1)]; };
                Vector3    n(at(x - 1, y) - at(x + 1, y), at(x, y - 1) - at(x, y + 1), 0.8f);
                n.normalize();
                for (int k = 0; k < 3; ++k) normal[(y * w + x) * 4 + k] = static_cast<unsigned char>((n[k] * 0.5f + 0.5f) * 255.f);
                normal[(y * w + x) * 4 + 3] = 255;
            }
        const auto texture = [](std::vector<unsigned char> data, bool srgb) {
            auto t             = DataTexture::create(ImageData(std::move(data)), w, h);
            t->colorSpace      = srgb ? SRGBColorSpace : NoColorSpace;
            t->magFilter       = Filter::Linear;
            t->minFilter       = Filter::LinearMipmapLinear;
            t->generateMipmaps = true;
            t->anisotropy      = 8;
            t->needsUpdate();
            return t;
        };
        auto m       = MeshStandardMaterial::create();
        m->map       = texture(std::move(color), true);
        m->normalMap = texture(std::move(normal), false);
        m->roughness = 0.85f;
        return m;
    }

    // ── the cake ────────────────────────────────────────────────────────────────────────────────────────────────

    std::shared_ptr<SoftMesh> makeCake(const std::shared_ptr<Material>& inside) {
        static const auto shape = [] {
            auto g = RoundedBoxGeometry::create(kLong, kHigh, kDeep, 24, 0.008f);
            g->translate(0.f, 0.5f * kHigh, 0.f);
            return g;
        }();
        auto icing                = MeshPhysicalMaterial::create();
        icing->color              = Color(0x3a1a0e);
        icing->roughness          = 0.42f;
        icing->clearcoat          = 0.6f;
        icing->clearcoatRoughness = 0.18f;

        SoftMesh::Params p;
        p.cells         = 16;
        p.youngsModulus = 3e4f;
        p.poissonRatio  = 0.3f;
        p.density       = 450.f;
        p.viscosity     = 0.004f;// with more, a slice that the knife pushes aside wants more iterations, or it tips over
        p.damping       = 1.f;
        p.maxSubstep    = 1.f / 960.f;
        p.inside        = inside;
        p.insideUv      = insideUv;
        p.friction      = 0.5f;
        auto cake = SoftMesh::create(shape->clone(), icing, p);

        SoftMesh::Collider board;
        board.shape = SoftMesh::Collider::Shape::Plane;
        board.a.set(0.f, 0.f, 0.f);
        board.b.set(0.f, 1.f, 0.f);
        board.friction = 0.45f;
        cake->colliders.push_back(board);
        cake->castShadow = cake->receiveShadow = true;
        cake->inside()->castShadow = cake->inside()->receiveShadow = true;
        return cake;
    }

    // ── the knife ───────────────────────────────────────────────────────────────────────────────────────────────

    constexpr float kBlade = 0.26f, kWide = 0.042f, kThick = 0.0016f;

    // Its edge along z through the origin, the spine above it.
    std::shared_ptr<Object3D> makeKnife() {
        auto steel             = MeshStandardMaterial::create();
        steel->color           = Color(0xc9ccd0);
        steel->metalness       = 1.f;
        steel->roughness       = 0.24f;
        auto wood              = MeshPhysicalMaterial::create();
        wood->color            = Color(0x2a1a12);
        wood->roughness        = 0.5f;
        wood->clearcoat        = 0.3f;

        Shape side;// along the blade, and up
        side.moveTo(-0.5f * kBlade, 0.f);
        side.lineTo(0.5f * kBlade, 0.f);
        side.lineTo(0.5f * kBlade, kWide);
        side.lineTo(-0.36f * kBlade, kWide);
        side.quadraticCurveTo(-0.47f * kBlade, 0.8f * kWide, -0.5f * kBlade, 0.f);
        ExtrudeGeometry::Options o;
        o.depth        = kThick;
        o.bevelEnabled = false;
        auto g = ExtrudeGeometry::create(std::vector<Shape>{side}, o);
        g->translate(0.f, 0.f, -0.5f * kThick);
        g->rotateY(-math::PI / 2.f);
        auto blade  = Mesh::create(g, steel);
        auto handle = Mesh::create(RoundedBoxGeometry::create(0.017f, 0.026f, 0.11f, 6, 0.007f), wood);
        handle->position.set(0.f, 0.62f * kWide, 0.5f * kBlade + 0.053f);
        auto knife = Group::create();
        knife->add(blade);
        knife->add(handle);
        knife->traverse([](Object3D& x) { x.castShadow = true; });
        return knife;
    }

    struct Hold {
        float x = 0.055f, y = 0.16f, z = 0.f, lean = 0.f, turn = 0.f;

        [[nodiscard]] Matrix4 pose() const {
            return Matrix4().makeRotationY(turn).multiply(Matrix4().makeRotationZ(-lean)).setPosition(x, y, z);
        }
        [[nodiscard]] Hold to(const Hold& b, float t) const {
            const float s = t * t * (3.f - 2.f * t);
            return {x + (b.x - x) * s, y + (b.y - y) * s, z + (b.z - z) * s, lean + (b.lean - lean) * s, turn + (b.turn - turn) * s};
        }
    };

    // Two slices, one cut that stops on the way and is gone into again, and one aslant through what is left.
    Hold byItself(float t) {
        constexpr float up = 0.16f, down = 0.0002f;
        static const std::vector<std::pair<float, Hold>> way{
                {0.0f, {0.052f, up}}, {0.4f, {0.052f, up}}, {1.5f, {0.052f, down}}, {1.6f, {0.052f, down}}, {2.5f, {0.108f, down}}, {3.0f, {0.108f, up}},
                {3.6f, {0.010f, up}}, {4.7f, {0.010f, down}}, {4.8f, {0.010f, down}}, {5.5f, {0.044f, down}}, {6.0f, {0.044f, up}},
                {6.7f, {-0.030f, up, 0.f, 0.f, 0.6f}}, {7.5f, {-0.030f, 0.035f, 0.f, 0.f, 0.6f}}, {8.1f, {-0.030f, 0.1f, 0.f, 0.f, 0.6f}}, {9.1f, {-0.030f, down, 0.f, 0.f, 0.6f}}, {9.2f, {-0.030f, down, 0.f, 0.f, 0.6f}}, {9.8f, {-0.030f, up, 0.f, 0.f, 0.6f}},
                {10.5f, {0.000f, up, 0.f, 0.7f, -0.4f}}, {11.6f, {-0.098f, down, 0.f, 0.7f, -0.4f}}, {11.7f, {-0.098f, down, 0.f, 0.7f, -0.4f}}, {12.4f, {0.000f, up, 0.f, 0.7f, -0.4f}}, {14.0f, {0.052f, up}}};
        for (std::size_t i = 0; i + 1 < way.size(); ++i) {
            if (t < way[i + 1].first) return way[i].second.to(way[i + 1].second, (t - way[i].first) / (way[i + 1].first - way[i].first));
        }
        return way.back().second;
    }

}// namespace

int main(int argc, char** argv) {

    std::optional<GraphicsAPI> api;
    std::string                film;
    float                      seconds = 14.f;
    WindowSize                 size{1600, 900};
    for (int i = 1; i < argc; ++i) {
        const std::string a    = argv[i];
        const auto        next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--gl") api = GraphicsAPI::OpenGL;
        else if (a == "--vulkan") api = GraphicsAPI::Vulkan;
        else if (a == "--film") film = next();
        else if (a == "--seconds") seconds = std::stof(next());
        else if (a == "--size") {
            const auto s = next();
            size         = {std::stoi(s), std::stoi(s.substr(s.find('x') + 1))};
        }
    }
    const bool headless = !film.empty();

    Canvas canvas(Canvas::Parameters().title("Cutting a cake").size(size).antialiasing(4).headless(headless));
    auto   renderer = createRenderer(canvas, api);
    renderer->toneMapping         = ToneMapping::AgX;
    renderer->toneMappingExposure = 1.15f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type    = ShadowMap::PFCSoft;
#ifdef THREEPP_WITH_VULKAN
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get()); vk && headless) vk->setRenderScale(1.f);
#endif

    Scene scene;
    scene.background  = Color(0x3d3934);
    scene.environment = RGBELoader().load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr");
    auto window = DirectionalLight::create(Color(1.f, 0.93f, 0.82f), 3.2f);
    window->position.set(-0.55f, 0.75f, 0.25f);
    window->castShadow = true;
    {
        auto* c = window->shadow->camera->as<OrthographicCamera>();
        c->left = c->bottom = -0.35f;
        c->right = c->top = 0.35f;
        c->nearPlane = 0.1f, c->farPlane = 2.f;
        window->shadow->mapSize.set(2048, 2048);
        window->shadow->bias       = -0.0005f;
        window->shadow->normalBias = 0.0015f;
    }
    scene.add(window);

    auto table = Mesh::create(PlaneGeometry::create(8.f, 8.f), MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x4a4540)).roughness(0.9f)));
    table->rotateX(-math::PI / 2.f);
    table->position.y    = -0.022f;
    table->receiveShadow = true;
    scene.add(table);
    auto board = Mesh::create(RoundedBoxGeometry::create(0.46f, 0.022f, 0.27f, 6, 0.006f), MeshPhysicalMaterial::create(MeshPhysicalMaterial::Params{}.color(Color(0xa9713d)).roughness(0.55f).clearcoat(0.15f)));
    board->position.y    = -0.011f;
    board->receiveShadow = board->castShadow = true;
    scene.add(board);

    const auto inside = makeInside();
    auto       knife  = makeKnife();
    scene.add(knife);

    Hold                      held;
    std::shared_ptr<SoftMesh> cake;
    const auto                serve = [&] {
        if (cake) scene.remove(*cake);
        cake = makeCake(inside);
        SoftMesh::Blade b;
        b.a.set(0.f, 0.f, -0.5f * kBlade);
        b.b.set(0.f, 0.f, 0.5f * kBlade);
        b.height    = kWide;
        b.thickness = kThick;
        b.bevel     = 0.006f;
        b.frame     = cake->addFrame(held.pose());
        cake->blades.push_back(b);
        scene.add(cake);
    };
    serve();

    PerspectiveCamera camera(32.f, canvas.aspect(), 0.02f, 20.f);
    float             round = 0.55f;
    const auto        look  = [&] {
        camera.position.set(0.68f * std::sin(round), 0.4f, 0.68f * std::cos(round));
        camera.lookAt(Vector3(0.f, 0.02f, 0.f));
    };
    look();

    // The knife in the hand: where the mouse is, on the upright plane through the cake that faces you.
    bool    mine = false, pressed = false;
    Vector2 mouse;
    canvas.onMouseDown([&](int button, Vector2 pos) { if (button == 0) mine = pressed = true, mouse = pos; });
    canvas.onMouseUp([&](int button, Vector2) { if (button == 0) pressed = false; });
    canvas.onMouseMove([&](Vector2 pos) { mouse = pos; });
    std::map<Key, bool> down;
    canvas.onKeyPressed([&](KeyEvent e) {
        down[e.key] = true;
        if (e.key == Key::R) serve();
    });
    canvas.onKeyReleased([&](KeyEvent e) { down[e.key] = false; });
    canvas.onWindowResize([&](WindowSize s) {
        camera.aspect = s.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(s);
    });
    const auto byHand = [&](float dt) {
        const auto key = [&](Key a, Key b) { return static_cast<float>(down[a]) - static_cast<float>(down[b]); };
        held.lean = std::clamp(held.lean + key(Key::E, Key::Q) * dt, -1.2f, 1.2f);
        held.turn += key(Key::A, Key::D) * 1.5f * dt;
        if (!pressed) return;
        const auto s = canvas.size();
        camera.updateMatrixWorld();
        const Vector3 to = Vector3(mouse.x / static_cast<float>(s.width()) * 2.f - 1.f, 1.f - mouse.y / static_cast<float>(s.height()) * 2.f, 0.5f).unproject(camera).sub(camera.position);
        const Vector3 n(std::sin(round), 0.f, std::cos(round));
        const float   far = -camera.position.dot(n) / to.dot(n);
        Vector3       want = camera.position + to * far;
        want.y = std::max(want.y, 0.0002f);
        Vector3     way(want.x - held.x, want.y - held.y, want.z - held.z);
        const float most = 0.5f * dt;// m/s: no faster than a hand
        if (way.length() > most) way.setLength(most);
        held.x += way.x, held.y += way.y, held.z += way.z;
    };

    if (headless) std::filesystem::create_directories(film);
    Clock clock;
    float time  = 0.f;
    int   frame = 0;
    canvas.animate([&] {
        const float dt = headless ? 1.f / 60.f : std::min(clock.getDelta(), 1.f / 30.f);
        time += dt;
        round += (static_cast<float>(down[Key::RIGHT]) - static_cast<float>(down[Key::LEFT])) * dt + (headless ? 0.03f * dt : 0.f);
        look();
        if (mine) {
            byHand(dt);
        } else {
            if (time > 14.f) time = 0.f, serve();
            held = byItself(time);
        }
        const Matrix4 pose = held.pose();
        pose.decompose(knife->position, knife->quaternion, knife->scale);

        cake->setFrame(cake->blades[0].frame, pose);
        cake->step(dt);
        renderer->render(scene, camera);

        if (headless) {
            char name[32];
            std::snprintf(name, sizeof(name), "/%05d.png", frame);
            renderer->writeFramebuffer(film + name);
            if (++frame >= static_cast<int>(seconds * 60.f)) canvas.close();
        }
    });
}
