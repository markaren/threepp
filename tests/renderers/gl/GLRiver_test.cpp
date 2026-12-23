// River as GLRenderer draws it: solved on the GPU through Vulkan compute where the two can share memory, and on the CPU
// where they cannot. Either way the water, and the vertex buffers it is drawn from, are the CPU solver's of the same site.

#include "gl_test_helpers.hpp"

#include "threepp/materials/MeshNormalMaterial.hpp"
#include "threepp/objects/River.hpp"

using namespace gltest;

namespace {

    constexpr float kLip = 4.f, kDrop = 0.6f;

    // 2 m wide and 9 m long along z: a run, a ledge and a pool with a stone in it
    River::Site site() {
        River::Site s;
        s.x0 = -1.5f, s.z0 = -0.5f;
        s.width = 3.f, s.length = 10.f;
        s.cellSize = 0.1f;
        s.bed      = [](float x, float z) {
            if (std::abs(x) > 1.f || z < 0.f || z > 9.f) return 3.f;
            if (std::hypot(x - 0.2f, z - 6.5f) < 0.25f) return 0.f;
            return z < kLip ? 0.1f * x * x - 0.02f * z : -kDrop - 0.03f * (z - kLip);
        };
        s.level    = [](float, float z) { return z < kLip ? -9.f : -kDrop + 0.1f; };
        s.inflows  = {{-1.f, 0.f, 1.f, 0.4f, 0.3f}};
        s.outflows = {{-1.f, 8.5f, 1.f, 9.f, -kDrop + 0.1f}};
        return s;
    }

    double apart(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
        REQUIRE(a.size() == b.size());
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) sum += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        return sum / static_cast<double>(a.size());
    }

}// namespace

TEST_CASE("A River in GLRenderer is the CPU's, in what it says and in what is drawn") {

    GLRenderer renderer(glCanvas());
    Scene      scene;
    scene.background = Color(0x000000);
    scene.add(AmbientLight::create(Color(0xffffff), 1.f));
    auto sun = DirectionalLight::create(Color(0xffffff), 2.f);
    sun->position.set(1.f, 2.f, 1.f);
    scene.add(sun);
    PerspectiveCamera camera(45.f, 1.f, 0.1f, 100.f);
    camera.position.set(2.5f, 3.f, 9.f);
    camera.lookAt({0.f, -0.5f, 5.f});

    const auto draw = [&](River& river, int frames) {
        for (int i = 0; i < frames; ++i) {
            river.step(1.f / 60.f);
            renderer.render(scene, camera);
        }
        for (int i = 0; i < 4; ++i) renderer.render(scene, camera);// what the GPU did reaches the CPU
    };

    auto drawn = River::create(site()), cpu = River::create(site());
    // one more, made and dropped, and one that lives on beside it
    {
        auto gone = River::create(site());
        scene.add(gone);
        draw(*gone, 3);
        scene.remove(*gone);
    }
    auto beside = River::create(site());
    scene.add(beside);
    scene.add(drawn);

    // The CPU's own start is what the GPU goes on from
    drawn->settle(10.f), drawn->solve();
    drawn->settle(20.f);
    draw(*drawn, 30);
    cpu->settle(10.f), cpu->solve();
    cpu->settle(20.f), cpu->solve();
    for (int i = 0; i < 30; ++i) cpu->step(1.f / 60.f), cpu->solve();

    REQUIRE(cpu->volume() > 0.3f);
    CHECK(std::abs(drawn->volume() / cpu->volume() - 1.f) < 0.01f);
    float depth = 0.f, speed = 0.f;
    int   n     = 0;
    for (float z = 0.25f; z < 8.4f; z += 0.1f) {
        for (float x = -0.95f; x < 1.f; x += 0.1f, ++n) {
            const auto a = drawn->at(x, z), b = cpu->at(x, z);
            depth += std::abs(a.depth - b.depth);
            speed += a.velocity.distanceTo(b.velocity);
        }
    }
    CHECK(depth / static_cast<float>(n) < 2e-3f);
    CHECK(speed / static_cast<float>(n) < 0.05f);

    // The surface the CPU made, drawn as any mesh is, in the same materials: its shape, and what it says of the water
    scene.remove(*beside);
    auto        plain  = Mesh::create(cpu->geometry(), drawn->material());
    auto        target = RenderTarget::create(256, 256, RenderTarget::Options{});
    const auto  look   = [&](Mesh& of) {
        drawn->visible = &of == drawn.get();
        plain->visible = !drawn->visible;
        renderer.setRenderTarget(target.get());
        renderer.render(scene, camera);
        auto pixels = renderer.readRGBPixels();
        renderer.setRenderTarget(nullptr);
        return pixels;
    };
    scene.add(plain);
    scene.overrideMaterial = MeshNormalMaterial::create();
    const auto shape = look(*drawn);
    CHECK(averageColor(shape).b > 20.0);
    CHECK(apart(shape, look(*plain)) < 1.0);
    scene.overrideMaterial = nullptr;
    const auto water = look(*drawn);
    CHECK(averageColor(water).g > 5.0);
    CHECK(apart(water, look(*plain)) < 1.5);
    drawn->visible = true;
    scene.remove(*plain);

    // It stands still while nobody steps it
    const float volume = drawn->volume();
    for (int i = 0; i < 5; ++i) renderer.render(scene, camera);
    CHECK(drawn->volume() == volume);
}
