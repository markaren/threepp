// What a scene has to look like on the Vulkan renderer, in values worked out by
// hand: instanced meshes without instances, lamps without a range, geometry
// without normals, layers, alpha maps, blended unlit textures, area lights and
// meshes with several materials; shadow maps in the frame a light moves, the fast
// mode's light against the default's, a scene edited as a view is added, bloom
// and depth of field in a split screen, and the stars of a night sky. Most surfaces
// are unlit, so a pixel is the colour the scene names. Every case but the fast mode's
// and the stars' runs with DLSS and without it.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/lights/RectAreaLight.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    constexpr int W = 160, H = 120;

    using Rgb = std::array<double, 3>;

    // A frame, addressed from its upper left corner in 0..1.
    struct Shot {

        std::vector<unsigned char> px;
        int w = W, h = H;

        // Mean of the 5x5 pixels around the point, 0..255.
        [[nodiscard]] Rgb at(double u, double v) const {
            Rgb sum{};
            const int cx = static_cast<int>(u * w), cy = static_cast<int>(v * h);
            int n = 0;
            for (int y = std::max(cy - 2, 0); y <= std::min(cy + 2, h - 1); ++y) {
                for (int x = std::max(cx - 2, 0); x <= std::min(cx + 2, w - 1); ++x, ++n) {
                    for (size_t c = 0; c < 3; ++c) sum[c] += px[(static_cast<size_t>(y) * w + x) * 3 + c];
                }
            }
            for (auto& c : sum) c /= n;
            return sum;
        }

        // Mean linear luminance of the same pixels, equal weights.
        [[nodiscard]] double linear(double u, double v) const {
            const Rgb c = at(u, v);
            return (vktest::srgbByteToLinear(c[0]) + vktest::srgbByteToLinear(c[1]) + vktest::srgbByteToLinear(c[2])) / 3;
        }
    };

    struct Rig {

        vktest::HeadlessVulkan gpu = vktest::openHeadlessVulkan("VulkanPicture_test", W, H);
        Scene scene;
        PerspectiveCamera camera{60.f, float(W) / float(H), 0.1f, 2000.f};

        // DLSS Ray Reconstruction carries the picture before an edit for some
        // fifty frames (a mesh hidden with `visible` too), the renderer's own
        // denoiser for fewer than ten.
        int patience = 1;

        explicit Rig(bool dlss) {
            if (!gpu) return;
            vktest::pinNativeOutput(*gpu.renderer);// DLSS off
            if (dlss && gpu.renderer->dlssAvailable()) {
                gpu.renderer->setDlss(true);
                REQUIRE(gpu.renderer->dlss());
                patience = 4;
            }
            gpu.renderer->toneMapping = ToneMapping::None;
            scene.background = Color(0x000000);
            camera.position.z = 5;
        }

        void render(int frames) {
            for (int i = 0; i < frames; ++i) {
                gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
            }
        }

        // One frame is one frame.
        Shot shoot(int frames = 8) {
            render(frames > 1 ? frames * patience : 1);
            return {gpu.renderer->readRGBPixels()};
        }

        // Into the fast mode or out of it. Each mode draws on until the other's shaders are compiled.
        void switchTo(bool fast) {
            gpu.renderer->setFastMode(fast);
            const auto until = std::chrono::steady_clock::now() + std::chrono::minutes(5);
            do render(1);
            while (gpu.renderer->fastModeActive() != fast && std::chrono::steady_clock::now() < until);
            REQUIRE(gpu.renderer->fastModeActive() == fast);
        }

        // An unlit plane that fills the picture behind the origin.
        std::shared_ptr<Mesh> wall(const Color& color, float z = -1) {
            auto mesh = Mesh::create(PlaneGeometry::create(60, 60), MeshBasicMaterial::create({{"color", color}}));
            mesh->position.z = z;
            scene.add(mesh);
            return mesh;
        }
    };

    // The faults these cases are about are 60 and more from the colour wanted;
    // DLSS is still 12 from it after a hundred frames.
    bool near(const Rgb& got, const Rgb& want, double tolerance = 16) {
        for (size_t c = 0; c < 3; ++c) {
            if (std::abs(got[c] - want[c]) > tolerance) return false;
        }
        return true;
    }

    std::string text(const Rgb& c) {
        char b[48];
        std::snprintf(b, sizeof b, "(%.0f %.0f %.0f)", c[0], c[1], c[2]);
        return b;
    }

// The pixel around (u, v) has to be `want`; both are in the message.
#define CHECK_PIXEL(shot, u, v, ...)                                             \
    do {                                                                         \
        const Rgb got_ = (shot).at(u, v);                                        \
        const Rgb want_ __VA_ARGS__;                                             \
        INFO("at " << (u) << ", " << (v) << ": " << text(got_) << ", expected "  \
                   << text(want_));                                              \
        CHECK(near(got_, want_));                                                \
    } while (false)

    // RGBA texels as they are stored, `size` a side, nearest filtered.
    template<class F>
    std::shared_ptr<Texture> texture(int size, ColorSpace space, F&& texel) {
        std::vector<unsigned char> data(static_cast<size_t>(size) * size * 4);
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const std::array<int, 4> t = texel(x, y);
                for (size_t c = 0; c < 4; ++c)
                    data[(static_cast<size_t>(y) * size + x) * 4 + c] = static_cast<unsigned char>(t[c]);
            }
        }
        auto tex = Texture::create(Image{std::move(data), static_cast<unsigned>(size), static_cast<unsigned>(size), 0});
        tex->format = Format::RGBA;
        tex->colorSpace = space;
        tex->magFilter = Filter::Nearest;
        tex->minFilter = Filter::Nearest;
        tex->generateMipmaps = false;
        tex->needsUpdate();
        return tex;
    }

    std::shared_ptr<Mesh> unlitQuad(float size, const Color& color) {
        return Mesh::create(PlaneGeometry::create(size, size), MeshBasicMaterial::create({{"color", color}}));
    }

}// namespace

TEST_CASE("An instanced mesh draws as many instances as it counts, none at 0") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    rig.wall(0x0000ff);
    auto boxes = InstancedMesh::create(BoxGeometry::create(1, 1, 1), MeshBasicMaterial::create({{"color", Color(0xff0000)}}), 2);
    Matrix4 m;
    boxes->setMatrixAt(0, m.makeTranslation(0, 0, 0));
    boxes->setMatrixAt(1, m.makeTranslation(2, 0, 0));
    boxes->instanceMatrix()->needsUpdate();
    boxes->setCount(0);
    rig.scene.add(boxes);

    const double right = 0.5 + 0.5 * 2.0 / (5.0 * std::tan(math::degToRad(30.f)) * W / H);

    {
        INFO("added with count 0");
        const auto shot = rig.shoot();
        CHECK_PIXEL(shot, 0.5, 0.5, {0, 0, 255});
        CHECK_PIXEL(shot, right, 0.5, {0, 0, 255});
    }
    {
        INFO("count 2");
        boxes->setCount(2);
        const auto shot = rig.shoot();
        CHECK_PIXEL(shot, 0.5, 0.5, {255, 0, 0});
        CHECK_PIXEL(shot, right, 0.5, {255, 0, 0});
    }
    {
        INFO("count 1");
        boxes->setCount(1);
        const auto shot = rig.shoot();
        CHECK_PIXEL(shot, 0.5, 0.5, {255, 0, 0});
        CHECK_PIXEL(shot, right, 0.5, {0, 0, 255});
    }
    {
        INFO("back to count 0");
        boxes->setCount(0);
        const auto shot = rig.shoot();
        CHECK_PIXEL(shot, 0.5, 0.5, {0, 0, 255});
        CHECK_PIXEL(shot, right, 0.5, {0, 0, 255});
    }
}

TEST_CASE("Instances scaled to nothing are left out, the others keep their places and colours") {

    // Enough of them for the draws and records a large mesh keeps from frame to frame, each of its own, and of clusters.
    const bool clusters = GENERATE(false, true);
    INFO((clusters ? "a box of 320 triangles" : "a box of 12 triangles"));
    Rig rig(false);
    if (!rig.gpu) SKIP("no Vulkan device");
    rig.wall(0x0000ff);
    constexpr int across = 12, down = 8, rows = across * down;
    const unsigned int cells = clusters ? 8 : 1;
    auto boxes = InstancedMesh::create(BoxGeometry::create(0.5f, 0.5f, 0.1f, cells, cells), MeshBasicMaterial::create(), rows);
    const std::array<Color, 4> colours{Color(1.f, 0.f, 0.f), Color(0.f, 1.f, 0.f), Color(1.f, 1.f, 0.f), Color(1.f, 0.f, 1.f)};
    const auto place = [](int k) { return Vector3(0.6f * (k % across - 0.5f * (across - 1)), 0.6f * (k / across - 0.5f * (down - 1)), 0.f); };
    for (int k = 0; k < rows; ++k) boxes->setColorAt(k, colours[k % 4]);
    rig.scene.add(boxes);

    const float high = 5.f * std::tan(math::degToRad(30.f));
    const auto check = [&](const std::string& what, auto&& there) {
        INFO(what);
        Matrix4 m;
        for (int k = 0; k < rows; ++k) {
            const float s = there(k) ? 1.f : 1e-9f;
            boxes->setMatrixAt(k, m.makeScale(s, s, s).setPosition(place(k)));
        }
        boxes->instanceMatrix()->needsUpdate();
        rig.gpu.renderer->resetTemporalHistory();// which would show the frames before, too
        const auto shot = rig.shoot(1);
        int wrong = 0;
        for (int k = 0; k < rows; ++k) {
            const Vector3 p = place(k);
            const Color c = there(k) ? colours[k % 4] : Color(0.f, 0.f, 1.f);
            const Rgb got = shot.at(0.5 + 0.5 * p.x / (high * W / H), 0.5 - 0.5 * p.y / high);
            if (near(got, {255. * c.r, 255. * c.g, 255. * c.b})) continue;
            ++wrong;
            UNSCOPED_INFO("instance " << k << (there(k) ? "" : ", scaled to nothing") << ": " << text(got));
        }
        CHECK(wrong == 0);
    };
    rig.render(1);
    rig.gpu.renderer->waitForVirtualization();
    check("some away", [](int k) { return k % 5 != 2 && (k < 30 || k > 44); });
    check("the others", [](int k) { return k % 5 == 2 || (k >= 30 && k <= 44); });
    check("none away", [](int) { return true; });
    check("all but one away", [](int k) { return k == 50; });
}

TEST_CASE("A lamp without a range reaches a surface at any distance") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    auto white = MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 1.f}, {"metalness", 0.f}});
    rig.scene.add(Mesh::create(PlaneGeometry::create(400, 400), white));

    // Decay 0: the same light at every distance. It casts shadows, so a shadow
    // map that ends short of the surface shows too.
    for (const bool spot : {false, true}) {

        std::shared_ptr<Light> lamp;
        if (spot) {
            auto s = SpotLight::create(0xffffff, 0.8f, 0.f, math::degToRad(20.f), 0.f, 0.f);
            lamp = s;
        } else {
            lamp = PointLight::create(0xffffff, 0.8f, 0.f, 0.f);
        }
        lamp->castShadow = true;
        rig.scene.add(lamp);

        double near = 0;
        for (const float distance : {100.f, 490.f, 510.f, 1500.f}) {
            lamp->position.set(0, 0, distance);
            const double lit = rig.shoot(30).linear(0.3, 0.5);
            std::printf("%s lamp at %g: %.3f\n", spot ? "spot" : "point", distance, lit);
            if (distance == 100.f) near = lit;
            INFO((spot ? "spot" : "point") << " lamp at " << distance << ": " << lit << ", at 100: " << near);
            CHECK(near > 0.1);
            CHECK(std::abs(lit - near) < 0.05 * near);
        }
        lamp->removeFromParent();
    }
}

TEST_CASE("Geometry without normals is drawn, lit by the normals of its triangles") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    rig.wall(0x0000ff);

    const auto bare = [](std::shared_ptr<BufferGeometry> g, bool indexed) {
        if (!indexed) g = g->toNonIndexed();
        g->deleteAttribute("normal");
        return g;
    };

    SECTION("unlit") {
        for (const bool indexed : {true, false}) {
            auto mesh = Mesh::create(bare(BoxGeometry::create(2, 2, 2), indexed), MeshBasicMaterial::create({{"color", Color(0xff0000)}}));
            rig.scene.add(mesh);
            const auto shot = rig.shoot();
            CHECK_PIXEL(shot, 0.5, 0.5, {255, 0, 0});
            CHECK_PIXEL(shot, 0.05, 0.5, {0, 0, 255});
            mesh->removeFromParent();
        }
    }
    SECTION("lit") {
        // A box turned to show two faces, by a lamp off the camera's axis: the
        // box with its own (flat) normals is the reference.
        auto lamp = PointLight::create(0xffffff, 1.f, 0.f, 0.f);
        lamp->position.set(1, 2, 6);
        rig.scene.add(lamp);
        auto material = MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 1.f}, {"metalness", 0.f}});
        std::vector<Shot> shots;
        for (const int kind : {0, 1, 2}) {
            std::shared_ptr<BufferGeometry> g = BoxGeometry::create(2, 2, 2);
            if (kind > 0) g = bare(g, kind == 1);
            auto mesh = Mesh::create(g, material);
            mesh->rotation.y = math::degToRad(35.f);
            rig.scene.add(mesh);
            shots.push_back(rig.shoot(60));
            mesh->removeFromParent();
        }
        for (const double u : {0.38, 0.62}) {
            const double want = shots[0].linear(u, 0.5);
            for (size_t k = 1; k < shots.size(); ++k) {
                const double got = shots[k].linear(u, 0.5);
                std::printf("without normals, u %.2f: %.3f, with them %.3f\n", u, got, want);
                INFO("u " << u << ", " << (k == 1 ? "indexed" : "not indexed") << ": " << got << ", with normals " << want);
                CHECK(want > 0.05);
                CHECK(std::abs(got - want) < 0.05 * want);
            }
        }
        // The two faces differ, so the comparison sees a wrong normal.
        CHECK(std::abs(shots[0].linear(0.38, 0.5) - shots[0].linear(0.62, 0.5)) > 0.05);
    }
}

TEST_CASE("A camera draws the objects it shares a layer with") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    rig.wall(0x0000ff);
    auto quad = unlitQuad(2, 0xff0000);
    rig.scene.add(quad);

    const Rgb red{255, 0, 0}, blue{0, 0, 255};
    // Ray Reconstruction shows a trail of what left the pixel for some frames.
    const auto centre = [&] { return rig.shoot(24).at(0.5, 0.5); };
#define CHECK_CENTRE(want)                                                          \
    do {                                                                            \
        const Rgb got_ = centre();                                                  \
        INFO("centre " << text(got_) << ", expected " << text(want));               \
        CHECK(near(got_, want));                                                    \
    } while (false)

    CHECK_CENTRE(red);
    quad->layers.set(1);// not the camera's
    CHECK_CENTRE(blue);
    rig.camera.layers.enable(1);
    CHECK_CENTRE(red);
    rig.camera.layers.set(0);
    CHECK_CENTRE(blue);
    quad->layers.enable(0);
    CHECK_CENTRE(red);
    // Every layer: the camera's among them.
    quad->layers.enableAll();
    CHECK_CENTRE(red);

    // A second view with another mask: each view draws its own.
    quad->layers.set(1);
    PerspectiveCamera other{60.f, float(W) / float(H), 0.1f, 2000.f};
    other.position.z = 5;
    other.layers.enable(1);
    const uint32_t view = rig.gpu.renderer->addView(other, W, H);
    REQUIRE(view != 0u);
    const auto primary = rig.shoot(24).at(0.5, 0.5);
    const auto second = Shot{rig.gpu.renderer->readViewRGBPixels(view)}.at(0.5, 0.5);
    INFO("primary " << text(primary) << ", view " << text(second));
    CHECK(near(primary, blue));
    CHECK(near(second, red));
    rig.gpu.renderer->removeView(view);

    // And two halves of a split screen, one frame.
    auto& renderer = *rig.gpu.renderer;
    for (int i = 0; i < 48; ++i) {
        rig.gpu.canvas->animateOnce([&] {
            renderer.setScissorTest(true);
            for (const bool right : {false, true}) {
                renderer.setViewport(right ? W / 2 : 0, 0, W / 2, H);
                renderer.setScissor(right ? W / 2 : 0, 0, W / 2, H);
                renderer.render(rig.scene, right ? other : rig.camera);
            }
            renderer.setScissorTest(false);
            renderer.setViewport(0, 0, W, H);
        });
    }
    const Shot split{renderer.readRGBPixels()};
    INFO("halves " << text(split.at(0.25, 0.5)) << " and " << text(split.at(0.75, 0.5)));
    CHECK(near(split.at(0.25, 0.5), blue));
    CHECK(near(split.at(0.75, 0.5), red));
}

TEST_CASE("Lines and lights are seen through the camera's layers too") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    // A lit wall, red lines across it.
    auto wall = Mesh::create(PlaneGeometry::create(60, 60),
                             MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 1.f}}));
    wall->position.z = -1;
    rig.scene.add(wall);
    auto lamp = AmbientLight::create(Color(0xffffff), 1.f);
    rig.scene.add(lamp);
    std::vector<float> points;
    for (int i = -40; i <= 40; ++i) {
        const float y = 0.005f * static_cast<float>(i);
        points.insert(points.end(), {-1.f, y, 0.f, 1.f, y, 0.f});
    }
    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(points, 3));
    auto lines = LineSegments::create(geometry, LineBasicMaterial::create({{"color", Color(0xff0000)}}));
    rig.scene.add(lines);

    const auto shot = [&] { return rig.shoot(24); };
    const auto reddish = [](const Rgb& c) { return c[0] > 100 && c[1] < 0.6 * c[0]; };
    {
        const auto s = shot();
        INFO("centre " << text(s.at(0.5, 0.5)) << ", wall " << text(s.at(0.1, 0.1)));
        CHECK(reddish(s.at(0.5, 0.5)));
        CHECK(s.linear(0.1, 0.1) > 0.1);
    }
    lines->layers.set(3);
    {
        const auto s = shot();
        INFO("lines on layer 3: centre " << text(s.at(0.5, 0.5)));
        CHECK_FALSE(reddish(s.at(0.5, 0.5)));
    }
    rig.camera.layers.enable(3);
    {
        const auto s = shot();
        INFO("camera on layer 3 too: centre " << text(s.at(0.5, 0.5)));
        CHECK(reddish(s.at(0.5, 0.5)));
    }
    lamp->layers.set(4);
    {
        // As slow to go dark as after the lamp is hidden or removed.
        const auto s = rig.shoot(400 / rig.patience);
        INFO("lamp on layer 4: wall " << text(s.at(0.1, 0.1)));
        CHECK(s.linear(0.1, 0.1) < 0.01);
    }
}

TEST_CASE("An alpha map cuts and blends a surface") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    rig.wall(0x0000ff);
    // Left half 0, right half 1, in green alone: the channel three.js reads.
    auto halves = texture(4, ColorSpace::Linear, [](int x, int) { return std::array<int, 4>{255, x < 2 ? 0 : 255, 255, 255}; });

    SECTION("alpha test") {
        for (const bool lit : {false, true}) {
            std::shared_ptr<Material> material;
            if (lit) {
                auto m = MeshStandardMaterial::create({{"color", Color(0x000000)}, {"roughness", 1.f}});
                m->emissive = Color(0xff0000);
                m->alphaMap = halves;
                material = m;
            } else {
                auto m = MeshBasicMaterial::create({{"color", Color(0xff0000)}});
                m->alphaMap = halves;
                material = m;
            }
            material->alphaTest = 0.5f;
            auto quad = Mesh::create(PlaneGeometry::create(3, 3), material);
            rig.scene.add(quad);
            const auto shot = rig.shoot(30);
            INFO((lit ? "standard" : "basic"));
            CHECK_PIXEL(shot, 0.4, 0.5, {0, 0, 255});
            CHECK_PIXEL(shot, 0.6, 0.5, {255, 0, 0});
            quad->removeFromParent();
        }
    }
    SECTION("blending") {
        auto m = MeshBasicMaterial::create({{"color", Color(0xff0000)}});
        m->alphaMap = halves;
        m->transparent = true;
        rig.scene.add(Mesh::create(PlaneGeometry::create(3, 3), m));
        const auto shot = rig.shoot(30);
        CHECK_PIXEL(shot, 0.4, 0.5, {0, 0, 255});
        CHECK_PIXEL(shot, 0.6, 0.5, {255, 0, 0});
    }
}

TEST_CASE("An unlit textured surface blends by its opacity and adds when it is additive") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    auto solid = [](int r, int g, int b) {
        return texture(2, ColorSpace::sRGB, [=](int, int) { return std::array<int, 4>{r, g, b, 255}; });
    };

    // Without ray tracing nothing but the environment is seen through a
    // surface, blended or refracting (VulkanRenderer::rayTracingSupported).
    const double blue = rig.gpu.renderer->rayTracingSupported() ? 255 : 0;

    // The blend is in linear light here, on every blended surface.
    const auto encode = [](double linear) {
        return 255 * (linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1 / 2.4) - 0.055);
    };

    SECTION("opacity 0.5 over blue") {
        rig.wall(0x0000ff);
        auto m = MeshBasicMaterial::create();
        m->map = solid(255, 0, 0);
        m->transparent = true;
        m->opacity = 0.5f;
        rig.scene.add(Mesh::create(PlaneGeometry::create(3, 3), m));
        const auto shot = rig.shoot(30);
        CHECK_PIXEL(shot, 0.5, 0.5, {encode(0.5), 0, blue > 0 ? encode(0.5) : 0});
        CHECK_PIXEL(shot, 0.05, 0.5, {0, 0, 255});
    }
    SECTION("additive over blue") {
        rig.wall(0x0000ff);
        auto m = MeshBasicMaterial::create();
        m->map = solid(255, 0, 0);
        m->transparent = true;
        m->blending = Blending::Additive;
        rig.scene.add(Mesh::create(PlaneGeometry::create(3, 3), m));
        const auto shot = rig.shoot(30);
        CHECK_PIXEL(shot, 0.5, 0.5, {255, 0, blue});
        CHECK_PIXEL(shot, 0.05, 0.5, {0, 0, 255});
    }
}

TEST_CASE("An area light lights a surface once") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    // 1 m x 1 m of radiance 1, 1 m over a floor of albedo 0.8 and seen from the
    // side. The form factor from the point under its centre is 0.2395, so the
    // floor there reads 0.8 x 0.2395 = 0.1916.
    const Color albedo(0.8f, 0.8f, 0.8f);
    auto floor = Mesh::create(PlaneGeometry::create(20, 20),
                              MeshStandardMaterial::create({{"color", albedo}, {"roughness", 1.f}, {"metalness", 0.f}}));
    floor->rotation.x = -math::PI / 2;
    rig.scene.add(floor);
    auto light = RectAreaLight::create(0xffffff, 1.f, 1.f, 1.f);
    light->position.set(0, 1, 0);
    light->rotation.x = -math::PI / 2;// its -Z face down
    rig.scene.add(light);
    rig.camera.position.set(0, 0.8f, 3);
    rig.camera.lookAt(0, 0, 0);

    // What the path trace makes of it, 0.193 at the picture's middle.
    double traced = 0.193;
    if (rig.gpu.renderer->rayTracingSupported()) {
        std::vector<float> rgb;
        int w = 0, h = 0;
        REQUIRE(rig.gpu.renderer->pathTrace(rig.scene, rig.camera, 1024, rgb, w, h));
        traced = rgb[(static_cast<size_t>(h / 2) * w + w / 2) * 3];
        CHECK(std::abs(traced - 0.193) < 0.01);
    }
    // The frame reads 0.83 of it lit by the panel's glow and 1.13 by the light
    // without its panel. Lit by both it read 1.8.
    for (const bool shown : {true, false}) {
        light->mesh()->visible = shown;
        const double got = rig.shoot(120).linear(0.5, 0.5);
        INFO("panel " << (shown ? "shown" : "hidden") << ": " << got << ", path traced " << traced);
        CHECK(got > 0.75 * traced);
        CHECK(got < 1.25 * traced);
    }
}

namespace {

    const std::array<int, 6> kFaceColours{0xff0000, 0x00ff00, 0x0000ff, 0xffff00, 0x00ffff, 0xff00ff};// +x -x +y -y +z -z

    std::vector<std::shared_ptr<Material>> faceMaterials() {
        std::vector<std::shared_ptr<Material>> out;
        for (const int c : kFaceColours) out.push_back(MeshBasicMaterial::create({{"color", Color(c)}}));
        return out;
    }

    // A cube of side 2 at the origin seen from (4, 4, 4): where its +x, +y and
    // +z faces are.
    constexpr double kX[2]{0.572, 0.556}, kY[2]{0.5, 0.389}, kZ[2]{0.428, 0.556};

#define CHECK_FACES(shot, x, y, z)                       \
    do {                                                 \
        const auto shot_ = (shot);                       \
        CHECK_PIXEL(shot_, kX[0], kX[1], = (x));       \
        CHECK_PIXEL(shot_, kY[0], kY[1], = (y));       \
        CHECK_PIXEL(shot_, kZ[0], kZ[1], = (z));       \
    } while (false)

}// namespace

TEST_CASE("Each group of a geometry is drawn in its own material") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    const bool indexed = GENERATE(true, false);
    INFO((indexed ? "indexed" : "not indexed"));
    auto materials = faceMaterials();
    std::shared_ptr<BufferGeometry> geometry = BoxGeometry::create(2, 2, 2);
    if (!indexed) {
        const auto groups = geometry->groups;
        geometry = geometry->toNonIndexed();
        geometry->groups = groups;
    }
    auto box = Mesh::create(geometry, materials);
    rig.scene.add(box);
    rig.camera.position.set(4, 4, 4);
    rig.camera.lookAt(0, 0, 0);

    const Rgb red{255, 0, 0}, blue{0, 0, 255}, cyan{0, 255, 255}, white{255, 255, 255}, black{0, 0, 0};
    CHECK_FACES(rig.shoot(), red, blue, cyan);
    {
        INFO("a colour edited, another material hidden");
        materials[0]->as<MeshBasicMaterial>()->color = Color(0xffffff);
        materials[4]->visible = false;
        CHECK_FACES(rig.shoot(24), white, blue, black);// the back faces are culled
        materials[0]->as<MeshBasicMaterial>()->color = Color(0xff0000);
        materials[4]->visible = true;
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("the mesh hidden, then shown");
        box->visible = false;
        CHECK_FACES(rig.shoot(24), black, black, black);
        box->visible = true;
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("the materials in another order");
        auto turned = materials;
        std::swap(turned[0], turned[2]);
        box->setMaterials(turned);
        CHECK_FACES(rig.shoot(24), blue, red, cyan);
        box->setMaterials(materials);
    }
    {
        INFO("a material fewer: its group is not drawn");
        box->setMaterials({materials[0], materials[1], materials[2], materials[3]});
        CHECK_FACES(rig.shoot(24), red, blue, black);
        box->setMaterials(materials);
    }
    {
        INFO("the groups replaced: +x and +y in the third material, +z in none");
        const auto groups = geometry->groups;
        geometry->clearGroups();
        geometry->addGroup(0, 24, 2);
        CHECK_FACES(rig.shoot(24), blue, blue, black);
        geometry->groups = groups;
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("a draw range over the first face alone");
        geometry->setDrawRange(0, 6);
        CHECK_FACES(rig.shoot(24), red, black, black);
        geometry->setDrawRange(0, 36);
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("the vertices moved: the +y face down to the bottom");
        auto* position = geometry->getAttribute<float>("position");
        const auto before = position->array();
        for (int i = 0; i < position->count(); ++i) position->setY(i, -1.f + 0.1f * (position->getY(i) + 1.f));
        position->needsUpdate();
        // The point the +y face had in the picture looks past the slab.
        const auto shot = rig.shoot(24);
        CHECK_PIXEL(shot, kY[0], 0.33, {0, 0, 0});
        CHECK_PIXEL(shot, 0.5, 0.58, {0, 0, 255});
        position->array() = before;
        position->needsUpdate();
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("the mesh moved out of the picture and back");
        box->position.x = 100;
        CHECK_FACES(rig.shoot(24), black, black, black);
        box->position.x = 0;
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("one material for the whole, then six again");
        box->setMaterial(materials[1]);
        const Rgb green{0, 255, 0};
        CHECK_FACES(rig.shoot(24), green, green, green);
        box->setMaterials(materials);
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("the mesh removed, and another in its place");
        box->removeFromParent();
        box.reset();
        CHECK_FACES(rig.shoot(24), black, black, black);
        auto turned = materials;
        std::swap(turned[2], turned[4]);
        box = Mesh::create(geometry, turned);
        rig.scene.add(box);
        CHECK_FACES(rig.shoot(24), red, cyan, blue);
    }
}

TEST_CASE("Instances and labels of a mesh with several materials") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    rig.camera.position.set(4, 4, 4);
    rig.camera.lookAt(0, 0, 0);
    const Rgb red{255, 0, 0}, blue{0, 0, 255}, cyan{0, 255, 255}, black{0, 0, 0};

    auto boxes = InstancedMesh::create(BoxGeometry::create(2, 2, 2), nullptr, 3);
    boxes->setMaterials(faceMaterials());
    Matrix4 m;
    boxes->setMatrixAt(0, m.makeTranslation(100, 0, 0));
    boxes->setMatrixAt(1, m.makeTranslation(0, 0, 0));
    boxes->setMatrixAt(2, m.makeTranslation(0, 100, 0));
    boxes->instanceMatrix()->needsUpdate();
    rig.scene.add(boxes);
    CHECK_FACES(rig.shoot(24), red, blue, cyan);
    {
        INFO("the instance moved away, another in its place");
        boxes->setMatrixAt(1, m.makeTranslation(0, 0, 100));
        boxes->instanceMatrix()->needsUpdate();
        CHECK_FACES(rig.shoot(24), black, black, black);
        const Matrix4 origin;
        boxes->setMatrices(2, 1, origin.elements.data());
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }
    {
        INFO("count 2, without the one in the picture");
        boxes->setCount(2);
        CHECK_FACES(rig.shoot(24), black, black, black);
        boxes->setCount(3);
        CHECK_FACES(rig.shoot(24), red, blue, cyan);
    }

    // The labels name the mesh, whichever of its materials a pixel shows.
    rig.gpu.renderer->setObjectInstanceId(*boxes, 77);
    rig.gpu.renderer->setObjectClassId(*boxes, 5);
    rig.render(2);
    Renderer::LabelImage labels;
    REQUIRE(rig.gpu.renderer->readLabels(rig.scene, rig.camera, labels));
    for (const auto* face : {kX, kY, kZ}) {
        const auto at = static_cast<size_t>(face[1] * labels.height) * labels.width + static_cast<size_t>(face[0] * labels.width);
        INFO("label at " << face[0] << ", " << face[1]);
        CHECK(labels.instanceIds[at] == 77);
        CHECK(labels.classIds[at] == 5);
    }
}

TEST_CASE("Shadow maps are drawn for the lights of their own frame") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    rig.gpu.renderer->setShadowMode(VulkanRenderer::ShadowMode::ShadowMaps);

    // A floor seen from straight above, a slab over it. The sun leans to one
    // side: the slab's shadow falls to the other.
    auto white = MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 1.f}});
    auto floor = Mesh::create(PlaneGeometry::create(40, 40), white);
    floor->rotation.x = -math::PI / 2;
    floor->receiveShadow = true;
    rig.scene.add(floor);
    auto slab = Mesh::create(BoxGeometry::create(1, 0.1f, 1), white);
    slab->position.y = 2;
    slab->castShadow = true;
    rig.scene.add(slab);
    auto sun = DirectionalLight::create(0xffffff, 1.f);
    sun->castShadow = true;
    sun->position.set(-2, 2, 0);
    rig.scene.add(sun);
    rig.camera.position.set(0, 9, 0);
    rig.camera.up.set(0, 0, -1);
    rig.camera.lookAt(0, 0, 0);

    // The shadow's middle, 2 m to the side of the slab's own.
    const double off = 0.5 * 2.0 / (9.0 * std::tan(math::degToRad(30.f)) * W / H);
    const double right = 0.5 + off, left = 0.5 - off;
    {
        // The first frame there is.
        const auto shot = rig.shoot(1);
        INFO("frame 1: right " << shot.linear(right, 0.5) << ", left " << shot.linear(left, 0.5));
        CHECK(shot.linear(right, 0.5) < 0.35 * shot.linear(left, 0.5));
    }
    const double lit = rig.shoot(40).linear(left, 0.5);
    REQUIRE(lit > 0.1);
    sun->position.set(2, 2, 0);
    {
        // The accumulators hold what was there before, but not all of it.
        const auto shot = rig.shoot(1);
        INFO("the sun moved: right " << shot.linear(right, 0.5) << ", left " << shot.linear(left, 0.5) << " of " << lit);
        CHECK(shot.linear(right, 0.5) > 0.15 * lit);
        CHECK(shot.linear(left, 0.5) < 0.85 * lit);
    }
    const auto settled = rig.shoot(40);
    INFO("settled: right " << settled.linear(right, 0.5) << ", left " << settled.linear(left, 0.5));
    CHECK(settled.linear(right, 0.5) > 0.9 * lit);
    CHECK(settled.linear(left, 0.5) < 0.1 * lit);
}

TEST_CASE("The fast mode lights and shadows a scene as the default does") {

    Rig rig(false);
    if (!rig.gpu) SKIP("no Vulkan device");
    auto& renderer = *rig.gpu.renderer;
    if (!renderer.rayTracingSupported()) {
        renderer.setFastMode(true);
        rig.render(2);
        CHECK(renderer.fastMode());
        CHECK_FALSE(renderer.fastModeActive());// such a device has no rays to save
        return;
    }

    // A floor, a slab over it, and one light at a time up to the left. The picture shows a few
    // metres of the floor right of the slab from straight above: its shadow in the lower half,
    // and clear floor in the upper.
    auto white = MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 1.f}});
    auto floor = Mesh::create(PlaneGeometry::create(40, 40), white);
    floor->rotation.x = -math::PI / 2;
    floor->receiveShadow = true;
    rig.scene.add(floor);
    auto slab = Mesh::create(BoxGeometry::create(1.5f, 0.1f, 1.5f), white);
    slab->position.y = 1;
    slab->castShadow = true;
    rig.scene.add(slab);
    rig.camera.fov = 21.4f;// 3.4 m from top to bottom
    rig.camera.updateProjectionMatrix();
    rig.camera.position.set(1.15f, 9, -1.25f);
    rig.camera.up.set(0, 0, -1);
    rig.camera.lookAt(1.15f, 0, -1.25f);

    const Vector3 at(-1.5f, 4, 0);
    const auto glow = [](float intensity) {
        return MeshStandardMaterial::create({{"color", Color(0x000000)}, {"emissive", Color(0xffffff)}, {"emissiveIntensity", intensity}});
    };
    const auto lamp = [&](bool castShadow) {
        auto light = PointLight::create(0xffffff, 8.f);
        light->castShadow = castShadow;
        light->position.copy(at);
        return light;
    };
    // The first directional light has the maps, a second one has none.
    const auto sun = [&](float intensity, float x) {
        auto light = DirectionalLight::create(0xffffff, intensity);
        light->castShadow = true;
        light->position.set(x, 4, 0);
        return light;
    };
    auto rect = RectAreaLight::create(0xffffff, 164.f, 0.5f, 0.5f);
    rect->position.copy(at);
    rect->lookAt(at.x, 0, 0);
    auto panel = Mesh::create(PlaneGeometry::create(0.5f, 0.5f), glow(164.f));
    panel->rotation.x = math::PI / 2;
    panel->position.copy(at);
    auto ball = Mesh::create(SphereGeometry::create(0.2f, 32, 16), glow(270.f));
    ball->position.copy(at);
    const std::vector<std::pair<std::string, std::vector<std::shared_ptr<Object3D>>>> kinds{
            {"the sun", {sun(1.3f, -3.f)}},
            {"a second sun", {sun(1e-4f, 3.f), sun(1.3f, -3.f)}},
            {"a lamp with a map", {lamp(true)}},
            {"a lamp without one", {lamp(false)}},
            {"an area light", {rect}},
            {"a glowing panel", {panel}},
            {"a glowing ball", {ball}},
    };

    // Two points of the floor, 2.5 m apart.
    const double clear = 0.5 - 1.25 / 3.4, shaded = 0.5 + 1.25 / 3.4;
    const auto shoot = [&](std::size_t kind) {
        for (auto& o : kinds[kind].second) rig.scene.add(o);
        renderer.resetTemporalHistory();// the light before this one is out of it at once, the probes' too
        const auto shot = rig.shoot(200);
        for (auto& o : kinds[kind].second) rig.scene.remove(*o);
        return std::pair{shot.linear(0.5, clear), shot.linear(0.5, shaded)};
    };

    std::vector<std::pair<double, double>> wanted;
    for (std::size_t k = 0; k < kinds.size(); ++k) wanted.push_back(shoot(k));
    rig.switchTo(true);
    for (std::size_t k = 0; k < kinds.size(); ++k) {
        const auto [lit, dark] = shoot(k);
        INFO(kinds[k].first << ": lit " << lit << " and shadowed " << dark << ", by default " << wanted[k].first << " and " << wanted[k].second);
        REQUIRE(wanted[k].first > 0.1);
        CHECK(std::abs(lit / wanted[k].first - 1) < 0.1);
        CHECK(std::abs(dark - wanted[k].second) < 0.1 * lit);
        CHECK(dark < 0.3 * lit);
    }
    rig.switchTo(false);
    const auto [lit, dark] = shoot(3);
    INFO("back again: lit " << lit << " and shadowed " << dark << ", before " << wanted[3].first << " and " << wanted[3].second);
    CHECK(std::abs(lit / wanted[3].first - 1) < 0.05);
    CHECK(std::abs(dark - wanted[3].second) < 0.05 * lit);
}

TEST_CASE("The fast mode lights smooth, coated and soft surfaces as the default does") {

    Rig rig(false);
    if (!rig.gpu) SKIP("no Vulkan device");
    if (!rig.gpu.renderer->rayTracingSupported()) SKIP("no fast mode without ray tracing");

    // Four squares side by side, under a lamp without a shadow map whose mirror image is above them.
    // Three face the eye. The smooth one is long and laid back, for it mirrors at a flat angle only.
    const std::array<const char*, 4> names{"smooth", "coated", "cloth", "skin"};
    for (int i = 0; i < 4; ++i) {
        auto material = MeshPhysicalMaterial::create();
        material->color = Color(0xb0b0b0);
        material->roughness = i == 0 ? 0.2f : 0.7f;
        if (i == 1) material->clearcoat = 1.f;
        if (i == 2) material->sheenColor = Color(0x8080ff);
        if (i == 3) material->skin = 1.f;
        auto square = Mesh::create(PlaneGeometry::create(1, 1), material);
        square->position.x = 1.2f * (float(i) - 1.5f);
        if (i == 0) {
            square->scale.y = 4;
            square->rotation.x = math::degToRad(-78.f);
        }
        rig.scene.add(square);
    }
    auto lamp = PointLight::create(0xffffff, 12.f);
    lamp->position.set(0, 2.5f, 1.5f);
    rig.scene.add(lamp);

    const auto shoot = [&](bool fast) {
        rig.switchTo(fast);
        rig.gpu.renderer->resetTemporalHistory();
        const auto shot = rig.shoot(60);
        std::array<double, 4> light{};
        // (The picture is 7.7 m wide where the squares are.)
        for (int i = 0; i < 4; ++i) light[i] = shot.linear(0.5 + 1.2 * (i - 1.5) / 7.7, 0.5);
        return light;
    };
    const auto wanted = shoot(false), got = shoot(true);
    for (std::size_t i = 0; i < names.size(); ++i) {
        INFO(names[i] << ": " << got[i] << ", by default " << wanted[i]);
        REQUIRE(wanted[i] > 0.05);
        CHECK(std::abs(got[i] / wanted[i] - 1) < 0.1);
    }
}

TEST_CASE("The fast mode draws no black specks on a near edge before a far wall that a lamp lights") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    auto& renderer = *rig.gpu.renderer;
    if (!renderer.rayTracingSupported()) SKIP("no fast mode without ray tracing");

    // A card with its back to the lamp, which it hides. The only light of the lamp round the card's edges is the wall's, far behind.
    rig.scene.add(AmbientLight::create(0xffffff, 1.5f));
    auto white = MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 1.f}});
    auto card = Mesh::create(PlaneGeometry::create(1.2f, 1.2f), white);
    card->position.z = 3;
    card->rotation.z = 0.35f;// so that its edges cross the pixels' rows and columns
    rig.scene.add(card);
    auto wall = Mesh::create(PlaneGeometry::create(300, 300), white);
    wall->position.z = -95;
    rig.scene.add(wall);
    auto lamp = Mesh::create(SphereGeometry::create(2, 32, 16),
                             MeshStandardMaterial::create({{"color", Color(0x000000)}, {"emissive", Color(0xff8040)}, {"emissiveIntensity", 60.f}}));
    lamp->position.z = -75;
    rig.scene.add(lamp);

    renderer.setFastMode(true);
    const auto until = std::chrono::steady_clock::now() + std::chrono::minutes(5);
    do rig.render(1);
    while (!renderer.fastModeActive() && std::chrono::steady_clock::now() < until);
    REQUIRE(renderer.fastModeActive());

    int black = 0;
    for (int frame = 0; frame < 32; ++frame) {
        const auto shot = rig.shoot(1);
        for (std::size_t i = 0; i < shot.px.size(); i += 3) black += std::max({shot.px[i], shot.px[i + 1], shot.px[i + 2]}) < 40;
        if (frame == 31) {
            INFO("the card " << text(shot.at(0.5, 0.5)) << ", the wall " << text(shot.at(0.05, 0.5)));
            CHECK(shot.linear(0.5, 0.5) > 0.2);
            CHECK(shot.linear(0.05, 0.5) > 0.2);
        }
    }
    CHECK(black == 0);
}

TEST_CASE("The fast mode lights a surface with the colours of the lamps it sees") {

    Rig rig(false);
    if (!rig.gpu) SKIP("no Vulkan device");
    if (!rig.gpu.renderer->rayTracingSupported()) SKIP("no fast mode without ray tracing");

    // A white floor from straight above, red, green and blue lamps side by side over it, and two black walls
    // between them that end 1.5 m in front of the lamps. (Black: nothing here lights a floor but the lamps.)
    const auto matte = [](int color) { return MeshStandardMaterial::create({{"color", Color(color)}, {"roughness", 1.f}}); };
    auto floor = Mesh::create(PlaneGeometry::create(40, 40), matte(0xffffff));
    floor->rotation.x = -math::PI / 2;
    rig.scene.add(floor);
    for (const float x : {-1.f, 1.f}) {
        auto wall = Mesh::create(BoxGeometry::create(0.1f, 2.5f, 3), matte(0x000000));
        wall->position.set(x, 1.25f, 0);
        rig.scene.add(wall);
    }
    // (The first sun has rays of its own, whose light has nothing to do with this.)
    rig.scene.add(DirectionalLight::create(0xffffff, 1e-4f));
    rig.camera.fov = 33.4f;// 6 m of the floor from top to bottom, z from -1 to 5
    rig.camera.updateProjectionMatrix();
    rig.camera.position.set(0, 10, 2);
    rig.camera.up.set(0, 0, -1);
    rig.camera.lookAt(0, 0, 2);

    using Lamps = std::vector<std::shared_ptr<Object3D>>;
    const auto colour = [](int k) { return Color(0xff0000 >> (8 * k)); };
    // side x side of them close together over their part of the floor.
    const auto block = [](int k, int side, const auto& make) {
        Lamps lamps;
        for (int i = 0; i < side * side; ++i) {
            const float off = 0.5f * float(side - 1);
            lamps.push_back(make());
            lamps.back()->position.set(2.f * float(k - 1) + 0.12f * (float(i % side) - off), 1, 0.12f * (float(i / side) - off));
        }
        return lamps;
    };
    const auto balls = [&](int k, int side) {
        const auto ball = SphereGeometry::create(0.2f / float(side), 32, 16);
        const auto glow = MeshStandardMaterial::create({{"color", Color(0x000000)}, {"emissive", colour(k)}, {"emissiveIntensity", 8.f}});
        return block(k, side, [&] { return Mesh::create(ball, glow); });
    };
    const auto points = [&](int k, int side) {
        return block(k, side, [&] { return PointLight::create(colour(k), 2.f / float(side * side), 0.f, 2.f); });
    };
    struct Kind {
        const char* name;
        bool sun;
        std::function<Lamps(int)> of;
    };
    const std::vector<Kind> kinds{
            {"a glowing ball of each colour", false, [&](int k) { return balls(k, 1); }},
            {"25 glowing balls of each, which the fast mode takes in groups", false, [&](int k) { return balls(k, 5); }},
            {"a point light of each", false, [&](int k) { return points(k, 1); }},
            {"nine point lights of each, more than have a ray each", false, [&](int k) { return points(k, 3); }},
            {"an area light of each, its own picture hidden", false, [&](int k) {
                 auto light = RectAreaLight::create(colour(k), 50.f, 0.4f, 0.4f);
                 light->mesh()->visible = false;
                 light->rotation.x = -math::PI / 2;
                 light->position.set(2.f * float(k - 1), 1, 0);
                 return Lamps{light};
             }},
            {"a sun of each, from the left, from above, from the right", true, [&](int k) {
                 auto light = DirectionalLight::create(colour(k), 0.8f);
                 light->position.set(3.f * float(k - 1), 3, 0);
                 return Lamps{light};
             }},
    };

    // Places of the floor, and which of the lamps and of the suns they see.
    using Seen = std::array<bool, 3>;
    struct Place {
        float x, z;
        Seen lamps, suns;
    };
    const std::vector<Place> places{
            {-2, 1, {true, false, false}, {true, true, false}},
            {0, 1, {false, true, false}, {false, true, false}},
            {2, 1, {false, false, true}, {false, true, true}},
            {-2, 4, {true, true, false}, {true, true, true}},
            {2, 4, {false, true, true}, {true, true, true}},
            {0, 4, {true, true, true}, {true, true, true}},
    };
    const auto shoot = [&](const Lamps& lamps) {
        for (auto& l : lamps) rig.scene.add(l);
        rig.render(1);
        rig.gpu.renderer->resetTemporalHistory();
        const auto shot = rig.shoot(200);
        for (auto& l : lamps) rig.scene.remove(*l);
        std::vector<Rgb> light;
        for (const auto& p : places) {
            Rgb c = shot.at(0.5 + p.x / 8, (p.z + 1) / 6);
            for (auto& v : c) v = vktest::srgbByteToLinear(v);
            light.push_back(c);
        }
        return light;
    };

    // The light of all of them is that of each colour's on their own, added up.
    rig.switchTo(true);
    for (const auto& kind : kinds) {
        Lamps all;
        std::array<std::vector<Rgb>, 3> alone;
        for (int k = 0; k < 3; ++k) {
            const auto lamps = kind.of(k);
            alone[k]         = shoot(lamps);
            all.insert(all.end(), lamps.begin(), lamps.end());
        }
        const auto got = shoot(all);
        for (std::size_t i = 0; i < places.size(); ++i) {
            const auto& p    = places[i];
            const Rgb  want{alone[0][i][0], alone[1][i][1], alone[2][i][2]};
            const double most = *std::max_element(want.begin(), want.end());
            INFO(kind.name << ", at " << p.x << ", " << p.z << ": " << got[i][0] << " " << got[i][1] << " " << got[i][2]
                           << ", one colour at a time " << want[0] << " " << want[1] << " " << want[2]);
            for (std::size_t c = 0; c < 3; ++c) {
                REQUIRE((want[c] > 0.3 * most) == (kind.sun ? p.suns : p.lamps)[c]);
                CHECK(std::abs(got[i][c] - want[c]) < 0.06 * most + 1e-3);// (a picture's byte is up to that much of it)
            }
        }
    }
}

TEST_CASE("A view added with an edit of the scene leaves the first view its own") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    if (!rig.gpu.renderer->rayTracingSupported()) SKIP("no reflections without ray tracing");

    // A quad over the camera's head, seen in a mirror only.
    const auto solid = [](int r, int g, int b) {
        return Image{std::vector<unsigned char>{static_cast<unsigned char>(r), static_cast<unsigned char>(g),
                                                static_cast<unsigned char>(b), 255},
                     1u, 1u, 0};
    };
    auto map = Texture::create(solid(255, 0, 0));
    map->format = Format::RGBA;
    map->colorSpace = ColorSpace::sRGB;
    map->generateMipmaps = false;
    map->minFilter = Filter::Nearest;
    map->needsUpdate();
    auto material = MeshBasicMaterial::create();
    material->map = map;
    material->side = Side::Double;
    auto quad = Mesh::create(PlaneGeometry::create(30, 30), material);
    quad->position.z = 9;
    rig.scene.add(quad);
    rig.scene.add(Mesh::create(PlaneGeometry::create(20, 20),
                               MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 0.f}, {"metalness", 1.f}})));
    const auto before = rig.shoot(24).at(0.5, 0.5);
    INFO("before: " << text(before));
    REQUIRE((before[0] > 150 && before[1] < 60));

    map->image() = solid(0, 255, 0);
    map->needsUpdate();
    PerspectiveCamera other{60.f, float(W) / float(H), 0.1f, 2000.f};
    other.position.z = 5;
    const uint32_t view = rig.gpu.renderer->addView(other, W, H);
    REQUIRE(view != 0u);
    const auto after = rig.shoot(40).at(0.5, 0.5);
    INFO("the map painted green as a view was added: " << text(after));
    CHECK(after[1] > 150);
    CHECK(after[0] < 60);
}

TEST_CASE("Bloom and depth of field stay in their half of a split screen") {

    const bool dlss = GENERATE(true, false);
    INFO("DLSS " << (dlss ? "on" : "off"));
    Rig rig(dlss);
    if (!rig.gpu) SKIP("no Vulkan device");
    auto& renderer = *rig.gpu.renderer;
    rig.scene.add(unlitQuad(1, 0xffffff));
    rig.camera.aspect = 0.5f * W / H;
    rig.camera.updateProjectionMatrix();

    const auto half = [&](bool right) {
        for (int i = 0; i < 24; ++i) {
            rig.gpu.canvas->animateOnce([&] {
                renderer.setScissorTest(true);
                renderer.setViewport(right ? W / 2 : 0, 0, W / 2, H);
                renderer.setScissor(right ? W / 2 : 0, 0, W / 2, H);
                renderer.render(rig.scene, rig.camera);
                renderer.setScissorTest(false);
                renderer.setViewport(0, 0, W, H);
            });
        }
        return Shot{renderer.readRGBPixels()};
    };
    // The quad is in the middle of the pane, 21 pixels a side; the samples to
    // its left and right are the same way from it, mirrored.
    for (const bool right : {false, true}) {
        INFO((right ? "right half" : "left half"));
        const double middle = right ? 0.75 : 0.25;
        const auto beside = [&](const Shot& shot, int pixels) {
            return std::pair{shot.linear(middle - double(pixels) / W, 0.5), shot.linear(middle + double(pixels - 1) / W, 0.5)};
        };
        {
            renderer.setBloomIntensity(1.f);
            renderer.setBloomThreshold(0.5f);
            const auto shot = half(right);
            renderer.setBloomIntensity(0.f);
            const auto [a, b] = beside(shot, 18);
            const double up = shot.linear(middle, 0.5 - 18.0 / H);
            INFO("glow left of it " << a << ", right of it " << b << ", over it " << up);
            CHECK(a > 0.004);
            CHECK(std::abs(a - b) < 0.1 * std::max(a, b));
            CHECK(std::abs(up - a) < 0.15 * up);
        }
        {
            renderer.setDepthOfField(true);
            renderer.setFocusDistance(0.3f);
            const auto shot = half(right);
            renderer.setDepthOfField(false);
            const double in = shot.linear(middle, 0.5);
            const auto [a, b] = beside(shot, 11);
            INFO("out of focus: middle " << in << ", its left edge " << a << ", its right edge " << b);
            CHECK(in > 0.8);
            CHECK(a > 0.02);
            CHECK(std::abs(a - b) < 0.1 * std::max(a, b));
        }
    }
}

TEST_CASE("Ray Reconstruction keeps the stars of a sky it sees for the first time") {

    constexpr int w = 640, h = 400;
    auto gpu = vktest::openHeadlessVulkan("VulkanPicture_test", w, h);
    if (!gpu) SKIP("no Vulkan device");
    auto& renderer = *gpu.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setDlss(true);
    renderer.setRenderScale(0.67f);
    renderer.toneMapping = ToneMapping::None;
    renderer.setDeferredStarfield(0.3f);

    // A dark night with nothing in view but its stars, each about a pixel wide.
    Scene scene;
    scene.background = vktest::constantEnv(0.004f, 0.006f, 0.011f);
    PerspectiveCamera camera{19.f, float(w) / float(h), 0.1f, 2000.f};
    const auto render = [&](int frames, float from, float to) {
        for (int i = 1; i <= frames; ++i) {
            const float a = math::degToRad(from + (to - from) * float(i) / float(frames));
            camera.lookAt(10 * std::sin(a), 4, -10 * std::cos(a));
            gpu.canvas->animateOnce([&] { renderer.render(scene, camera); });
        }
    };
    // Draws until the denoiser is the one asked for, whose shaders may have to be compiled, and
    // starts its history afresh. False where Ray Reconstruction cannot run.
    const auto reconstruct = [&](bool on) {
        renderer.setDlssRayReconstruction(on);
        const auto until = std::chrono::steady_clock::now() + std::chrono::minutes(5);
        do {
            render(1, 0, 0);
            if (!renderer.dlss() || !renderer.dlssRayReconstructionAvailable()) return false;
        } while (renderer.dlssRayReconstruction() != on && std::chrono::steady_clock::now() < until);
        REQUIRE(renderer.dlssRayReconstruction() == on);
        renderer.resetTemporalHistory();
        return true;
    };
    // The squares of 8x8 pixels with a star in them: how sharp a star is drawn makes no difference.
    const auto stars = [&] {
        const auto px = renderer.readRGBPixels();
        const auto green = [&](int x, int y) { return int(px[(size_t(y) * w + x) * 3 + 1]); };
        std::vector<int> brightest;
        for (int y = 0; y < h; y += 8) {
            for (int x = 0; x < w; x += 8) {
                int top = 0;
                for (int k = 0; k < 64; ++k) top = std::max(top, green(x + k % 8, y + k / 8));
                brightest.push_back(top);
            }
        }
        auto sorted = brightest;
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 4, sorted.end());
        const int sky = sorted[sorted.size() / 4];// most squares have none
        return std::count_if(brightest.begin(), brightest.end(), [&](int v) { return v > sky + 20; });
    };

    // A sheet over the whole picture that lets most of the light through.
    auto sheet = unlitQuad(4, 0x000000);
    sheet->material()->transparent = true;
    sheet->material()->opacity = 0.3f;
    sheet->position.set(0, 0.4f, -1);
    sheet->visible = false;
    scene.add(sheet);
    const auto throughSheet = [&] {
        sheet->visible = true;
        renderer.resetTemporalHistory();
        render(60, 0, 0);
        sheet->visible = false;
        return stars();
    };

    // At rest, then turning slowly: 2 degrees in a second; then past the sheet, at rest.
    if (!reconstruct(false)) SKIP("no DLSS Ray Reconstruction");
    render(60, 0, 0);
    const auto wanted = stars();
    render(60, 2, 2);
    const auto wantedLater = stars();
    const auto wantedPast = throughSheet();
    REQUIRE(wanted > 50);
    REQUIRE(wantedLater > 50);
    REQUIRE(wantedPast > 50);

    if (!reconstruct(true)) SKIP("no DLSS Ray Reconstruction");
    render(60, 0, 0);
    const auto still = stars();
    render(60, 0, 2);
    const auto turning = stars();
    const auto past = throughSheet();
    INFO("stars: " << still << " of " << wanted << " at rest, " << turning << " of " << wantedLater << " while turning, "
                   << past << " of " << wantedPast << " past the sheet");
    CHECK(still > 0.8 * double(wanted));
    CHECK(turning > 0.8 * double(wantedLater));
    CHECK(past > 0.8 * double(wantedPast));
}
