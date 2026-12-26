// The screen's frame of linear light (gl/GLHdrFrame.hpp): fog mixes light,
// the tone curve comes once at the end, and what a program gives as a
// colour of the screen still comes out as that colour.

#include "gl_test_helpers.hpp"

#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshNormalMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/scenes/Fog.hpp"
#include "threepp/scenes/FogExp2.hpp"

#include <algorithm>
#include <cmath>

namespace {

    constexpr ToneMapping kCurves[] = {ToneMapping::None, ToneMapping::Linear, ToneMapping::Reinhard, ToneMapping::Cineon,
                                       ToneMapping::ACESFilmic, ToneMapping::Neutral, ToneMapping::AgX};

    std::shared_ptr<OrthographicCamera> frontCamera() {

        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 100.f);
        camera->position.z = 50;
        return camera;
    }

    std::shared_ptr<MeshBasicMaterial> unlit(const Color& color) {

        auto material = MeshBasicMaterial::create();
        material->color = color;
        return material;
    }

    double off(const AvgColor& a, double r, double g, double b) {

        return std::max({std::abs(a.r - r), std::abs(a.g - g), std::abs(a.b - b)});
    }

}// namespace

TEST_CASE("a background colour is shown as authored under every curve") {

    auto scene = Scene::create();
    scene->background = Color(0x6688aa);
    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    renderer.toneMappingExposure = 1.4f;
    for (const auto curve : kCurves) {
        renderer.toneMapping = curve;
        renderer.render(*scene, *camera);
        const auto c = averageColor(renderer.readRGBPixels());
        INFO("curve " << static_cast<int>(curve) << ": " << c.r << ", " << c.g << ", " << c.b);
        CHECK(off(c, 102, 136, 170) <= 1.0);
    }
}

TEST_CASE("full fog meets a background of its colour under every curve") {

    auto scene = Scene::create();
    scene->background = Color(0x6688aa);
    scene->fog = Fog(Color(0x6688aa), 1.f, 5.f);
    scene->add(Mesh::create(PlaneGeometry::create(1, 4), unlit(0x000000)));
    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    for (const auto curve : kCurves) {
        renderer.toneMapping = curve;
        renderer.render(*scene, *camera);
        const auto px = renderer.readRGBPixels();
        const auto [low, high] = std::minmax_element(px.begin(), px.end());
        const auto c = averageColor(px);
        INFO("curve " << static_cast<int>(curve) << ": " << c.r << ", " << c.g << ", " << c.b << ", from " << int(*low) << " to " << int(*high));
        CHECK(off(c, 102, 136, 170) <= 2.0);
    }
}

TEST_CASE("a half-open black pane halves the picture behind it, as in the Vulkan renderer") {

    const auto shown = [](bool pane) {
        auto scene = Scene::create();
        scene->background = Color(0x000000);
        scene->add(Mesh::create(PlaneGeometry::create(4, 4), unlit(Color(0.5f, 0.5f, 0.5f))));
        if (pane) {
            auto material = unlit(0x000000);
            material->transparent = true;
            material->opacity = 0.5f;
            auto mesh = Mesh::create(PlaneGeometry::create(4, 4), material);
            mesh->position.z = 1;
            scene->add(mesh);
        }
        auto camera = frontCamera();
        GLRenderer renderer(glCanvas());
        renderer.toneMapping = ToneMapping::ACESFilmic;
        renderer.render(*scene, *camera);
        return averageColor(renderer.readRGBPixels());
    };
    const auto with = shown(true), without = shown(false);
    INFO("with the pane " << with.r << ", without " << without.r);
    CHECK(without.r > 100);
    CHECK(off(with, without.r / 2, without.g / 2, without.b / 2) <= 1.0);
}

TEST_CASE("half fog lets half the light through") {

    const auto shown = [](float light, bool fog) {
        auto scene = Scene::create();
        scene->background = Color(0x000000);
        if (fog) scene->fog = FogExp2(Color(0x000000), std::log(2.f) / 50.f);// the camera is 50 away
        scene->add(Mesh::create(PlaneGeometry::create(4, 4), unlit(Color(light, light, light))));
        auto camera = frontCamera();
        GLRenderer renderer(glCanvas());
        renderer.toneMapping = ToneMapping::ACESFilmic;
        renderer.render(*scene, *camera);
        return averageColor(renderer.readRGBPixels());
    };
    const auto fogged = shown(1.f, true), half = shown(0.5f, false);
    INFO("light 1 in half fog " << fogged.r << ", light 0.5 " << half.r);
    CHECK(half.r < 250);
    CHECK(off(fogged, half.r, half.g, half.b) <= 2.0);
}

TEST_CASE("the scene's fog is air, as in the Vulkan renderer") {

    // e^(-distance / span) for a Fog, e^(-distance * density) for a FogExp2,
    // along the way to the pixel and from the eye on. White in black fog, so
    // the light that is left is what the fog lets through.
    auto camera = PerspectiveCamera::create(90, 1.f, 0.1f, 100.f);
    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::Linear;
    const auto through = [&](const FogVariant& fog, int x, int y) {
        auto scene = Scene::create();
        scene->background = Color(0x000000);
        scene->fog = fog;
        auto wall = Mesh::create(PlaneGeometry::create(100, 100), unlit(0xffffff));
        wall->position.z = -10;
        scene->add(wall);
        renderer.render(*scene, *camera);
        return renderer.readRGBPixels()[static_cast<size_t>(y * RT_WIDTH + x) * 3] / 255.0;
    };
    const auto way = [](int x, int y) {
        const double u = (x + 0.5) / RT_WIDTH * 2 - 1, v = (y + 0.5) / RT_HEIGHT * 2 - 1;
        return 10 * std::sqrt(1 + u * u + v * v);
    };
    for (const auto& [x, y] : {std::pair{RT_WIDTH / 2, RT_HEIGHT / 2}, std::pair{1, 1}}) {
        INFO("pixel " << x << ", " << y << ", " << way(x, y) << " away");
        CHECK(std::abs(through(Fog(Color(0x000000), 5.f, 25.f), x, y) - std::exp(-way(x, y) / 20)) < 0.006);
        CHECK(std::abs(through(FogExp2(Color(0x000000), 0.08f), x, y) - std::exp(-way(x, y) * 0.08)) < 0.006);
    }
}

TEST_CASE("a callback that goes back to the screen goes back to the frame") {

    auto scene = Scene::create();
    scene->background = Color(0x000000);
    auto first = Mesh::create(PlaneGeometry::create(0.1f, 0.1f), unlit(0xffffff));
    first->renderOrder = -1;
    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, RenderTarget::Options{});
    auto inner = Scene::create();
    first->onBeforeRender = RenderCallback([&](void*, Object3D*, Camera*, BufferGeometry*, Material*, std::optional<GeometryGroup>) {
        renderer.setRenderTarget(target.get());
        renderer.render(*inner, *camera);
        renderer.setRenderTarget(nullptr);
    });
    scene->add(first);
    scene->add(Mesh::create(PlaneGeometry::create(4, 4), unlit(Color(0.5f, 0.5f, 0.5f))));
    renderer.render(*scene, *camera);
    CHECK(averageColor(renderer.readRGBPixels()).r > 150);
}

TEST_CASE("what is not tone mapped is shown as authored under every curve") {

    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    for (const bool transparent : {false, true}) {
        auto scene = Scene::create();
        scene->background = Color(0x000000);
        auto material = unlit(0x6688aa);
        material->toneMapped = false;
        material->transparent = transparent;
        scene->add(Mesh::create(PlaneGeometry::create(4, 4), material));
        for (const auto curve : kCurves) {
            renderer.toneMapping = curve;
            renderer.render(*scene, *camera);
            const auto c = averageColor(renderer.readRGBPixels());
            INFO("curve " << static_cast<int>(curve) << (transparent ? " transparent: " : " opaque: ") << c.r << ", " << c.g << ", " << c.b);
            CHECK(off(c, 102, 136, 170) <= 2.0);
        }
    }
}

TEST_CASE("a shader that writes the screen's colours is shown as it writes them") {

    auto scene = Scene::create();
    scene->background = Color(0x000000);
    auto material = ShaderMaterial::create();
    material->vertexShader = "void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }";
    material->fragmentShader = "void main() { gl_FragColor = vec4( 0.4, 0.5333, 0.6667, 1.0 ); }";
    scene->add(Mesh::create(PlaneGeometry::create(4, 4), material));
    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    for (const auto curve : kCurves) {
        renderer.toneMapping = curve;
        renderer.render(*scene, *camera);
        const auto c = averageColor(renderer.readRGBPixels());
        INFO("curve " << static_cast<int>(curve) << ": " << c.r << ", " << c.g << ", " << c.b);
        CHECK(off(c, 102, 136, 170) <= 2.0);
    }
}

TEST_CASE("a material whose own shader does not encode is shown as it writes") {

    // facing the camera: the normal (0, 0, 1) as a colour
    auto scene = Scene::create();
    scene->background = Color(0x000000);
    scene->add(Mesh::create(PlaneGeometry::create(4, 4), MeshNormalMaterial::create()));
    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    for (const auto curve : {ToneMapping::None, ToneMapping::Linear}) {
        renderer.toneMapping = curve;
        renderer.render(*scene, *camera);
        const auto c = averageColor(renderer.readRGBPixels());
        INFO("curve " << static_cast<int>(curve) << ": " << c.r << ", " << c.g << ", " << c.b);
        CHECK(off(c, 127.5, 127.5, 255) <= 2.0);
    }
}

TEST_CASE("a scene laid over another keeps the picture under it") {

    auto under = Scene::create();
    under->add(Mesh::create(PlaneGeometry::create(4, 4), unlit(Color(0.2f, 0.3f, 0.4f))));
    auto over = Scene::create();
    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.render(*under, *camera);
    const auto before = averageColor(renderer.readRGBPixels());
    renderer.autoClear = false;
    renderer.render(*over, *camera);
    const auto after = averageColor(renderer.readRGBPixels());
    CHECK(before.b > 20);
    CHECK(off(after, before.r, before.g, before.b) == 0.0);
}
