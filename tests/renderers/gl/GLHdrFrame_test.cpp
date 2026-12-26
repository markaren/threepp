// The screen's frame of linear light (gl/GLHdrFrame.hpp): fog mixes light,
// the tone curve comes once at the end, and what a program gives as a
// colour of the screen still comes out as that colour.

#include "gl_test_helpers.hpp"

#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshNormalMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/scenes/Fog.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/textures/DataTexture.hpp"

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
    // light in which the fog has its own colour
    scene->environmentIntensity = 0.f;
    scene->add(AmbientLight::create(0xffffff, math::PI));
    scene->add(Mesh::create(PlaneGeometry::create(1, 4), unlit(0x000000)));
    auto camera = frontCamera();
    GLRenderer renderer(glCanvas());
    for (const auto curve : kCurves) {
        renderer.toneMapping = curve;
        renderer.render(*scene, *camera);
        const auto px = renderer.readRGBPixels();
        // the wall is in the middle, the background at the side
        const auto at = [&](int column, int k) { return static_cast<double>(px[static_cast<size_t>(RT_HEIGHT / 2 * RT_WIDTH + column) * 3 + k]); };
        const AvgColor wall{at(RT_WIDTH / 2, 0), at(RT_WIDTH / 2, 1), at(RT_WIDTH / 2, 2)};
        INFO("curve " << static_cast<int>(curve) << ": wall " << wall.r << ", " << wall.g << ", " << wall.b
                      << ", background " << at(2, 0) << ", " << at(2, 1) << ", " << at(2, 2));
        CHECK(off(wall, at(2, 0), at(2, 1), at(2, 2)) <= 1.0);
        // fog is light, so a curve bends it; without one it has its own colour
        if (curve == ToneMapping::None) CHECK(off(wall, 102, 136, 170) <= 2.0);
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

TEST_CASE("fog has the light that falls into it, as in the Vulkan renderer") {

    // the authored colour times ambient / pi, a sun's 4 pi-th and the background's light
    auto camera = PerspectiveCamera::create(50, 1.f, 0.1f, 1000.f);
    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::Linear;
    const auto fogged = [&](const std::shared_ptr<Light>& light, float sky) {
        auto scene = Scene::create();
        scene->background = Color(sky, sky, sky);
        scene->fog = Fog(Color(0.8f, 0.5f, 0.25f), 0.f, 1.f);
        if (light) scene->add(light);
        auto wall = Mesh::create(PlaneGeometry::create(400, 400), unlit(0x000000));
        wall->position.z = -50;
        scene->add(wall);
        renderer.render(*scene, *camera);
        return averageColor(renderer.readRGBPixels());
    };
    const auto isLit = [&](const std::shared_ptr<Light>& light, float sky, float by) {
        const auto c = fogged(light, sky);
        INFO("light " << by << ": " << c.r << ", " << c.g << ", " << c.b);
        CHECK(off(c, 255 * 0.8 * by, 255 * 0.5 * by, 255 * 0.25 * by) <= 1.5);
    };
    isLit(nullptr, 0.f, 0.f);
    isLit(nullptr, 0.6f, 0.6f);
    isLit(AmbientLight::create(0xffffff, 2.f), 0.f, 2.f / math::PI);
    isLit(HemisphereLight::create(0xffffff, 0x000000, 2.f), 0.1f, 1.f / math::PI + 0.1f);
    isLit(DirectionalLight::create(0xffffff, 6.f), 0.f, 6.f / (4 * math::PI));
}

TEST_CASE("fog has the light of the sky beyond it") {

    // an environment that is bright toward +x and dark toward -x
    constexpr unsigned int width = 64, height = 32;
    std::vector<float> texels;
    for (unsigned int i = 0; i < width * height; ++i) {
        const float light = i % width >= width / 4 && i % width < width * 3 / 4 ? 0.8f : 0.1f;
        texels.insert(texels.end(), {light, light, light, 1.f});
    }
    auto sky = DataTexture::create(texels, width, height);
    sky->format = Format::RGBA;
    sky->type = Type::Float;
    sky->mapping = Mapping::EquirectangularReflection;
    sky->magFilter = sky->minFilter = Filter::Linear;
    sky->needsUpdate();

    auto scene = Scene::create();
    scene->background = Color(0x000000);
    scene->environment = sky;
    scene->fog = Fog(Color(0xffffff), 0.f, 1.f);
    auto room = Mesh::create(BoxGeometry::create(100, 100, 100), unlit(0x000000));
    room->material()->side = Side::Double;
    scene->add(room);
    auto camera = PerspectiveCamera::create(30, 1.f, 0.1f, 1000.f);
    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::Linear;
    const auto toward = [&](const Vector3& at) {
        camera->lookAt(at);
        renderer.render(*scene, *camera);
        return averageColor(renderer.readRGBPixels()).r / 255;
    };
    const auto bright = toward({1, 0, 0}), dark = toward({-1, 0, 0}), between = toward({0, 0, 1}), over = toward({0, 1, 0});
    INFO("bright side " << bright << ", dark side " << dark << ", between " << between << ", overhead " << over);
    CHECK(bright > 2 * dark);
    CHECK(bright < 0.85);
    CHECK(std::abs(between - 0.45) < 0.06);
    CHECK(std::abs(over - 0.45) < 0.06);

    scene->environmentRotation.y = math::PI;
    CHECK(std::abs(toward({-1, 0, 0}) - bright) < 0.02);
    CHECK(std::abs(toward({1, 0, 0}) - dark) < 0.02);
}

TEST_CASE("far ground meets the background under fog of any colour") {

    auto scene = Scene::create();
    scene->background = Color(0x6688aa);
    scene->fog = Fog(Color(0xc09060), 0.f, 8.f);
    scene->add(AmbientLight::create(0xffffff, 1.f));
    auto ground = Mesh::create(PlaneGeometry::create(4000, 4000), unlit(0x203010));
    ground->rotation.x = -math::PI / 2;
    ground->position.y = -2;
    scene->add(ground);
    // narrow, for the haze before the sky thins with every row above the horizon
    auto camera = PerspectiveCamera::create(20, 1.f, 0.1f, 5000.f);
    GLRenderer renderer(glCanvas());
    for (const auto curve : kCurves) {
        renderer.toneMapping = curve;
        renderer.render(*scene, *camera);
        const auto px = renderer.readRGBPixels();
        const auto at = [&](int row, int k) { return static_cast<int>(px[static_cast<size_t>(row * RT_WIDTH + RT_WIDTH / 2) * 3 + k]); };
        for (int k = 0; k < 3; ++k) {
            INFO("curve " << static_cast<int>(curve) << ", channel " << k << ": ground " << at(RT_HEIGHT / 2 - 1, k) << ", sky " << at(RT_HEIGHT / 2, k));
            CHECK(std::abs(at(RT_HEIGHT / 2 - 1, k) - at(RT_HEIGHT / 2, k)) <= 4);
        }
    }
}

TEST_CASE("a floor that writes no depth is not taken for the background") {

    auto scene = Scene::create();
    scene->background = Color(0xffffff);
    scene->fog = Fog(Color(0xffffff), 0.f, 100.f);
    auto wall = Mesh::create(PlaneGeometry::create(100, 100), unlit(0x000000));
    wall->material()->depthWrite = false;
    wall->position.z = -1;
    scene->add(wall);
    auto camera = PerspectiveCamera::create(50, 1.f, 0.1f, 1000.f);
    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::Linear;
    renderer.render(*scene, *camera);
    CHECK(averageColor(renderer.readRGBPixels()).r < 6);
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
