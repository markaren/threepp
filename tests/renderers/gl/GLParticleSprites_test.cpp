// ParticleSprites on the GL renderer: sprites are drawn where they are set, square on
// screen at any aspect ratio, hidden ones draw nothing, and the anisotropy decides from
// which side a lit sprite is brightest, and self-shadowing dims the sun on a sprite but not
// the light from all round, a scene's environment lights them, and a scene with a point
// light still draws them. VulkanParticleSprites_test checks the same on Vulkan, but for the
// environment.

#include "gl_test_helpers.hpp"

#include "threepp/objects/ParticleSprites.hpp"

namespace {

    int lum(const std::vector<unsigned char>& px, int x, int y) {
        const size_t i = (static_cast<size_t>(y) * gltest::RT_WIDTH + x) * 3;
        return px[i] + px[i + 1] + px[i + 2];
    }

    // The run of lit pixels through (x, y), along a row and along a column.
    std::pair<int, int> extent(const std::vector<unsigned char>& px, int x, int y, int threshold) {
        int w = 0, h = 0;
        for (int i = 0; i < gltest::RT_WIDTH; ++i) w += lum(px, i, y) > threshold;
        for (int j = 0; j < gltest::RT_HEIGHT; ++j) h += lum(px, x, j) > threshold;
        return {w, h};
    }

    struct Setup {
        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<PerspectiveCamera> camera;
        std::shared_ptr<ParticleSprites> sprites = ParticleSprites::create(4);

        explicit Setup(float aspect) {
            camera = PerspectiveCamera::create(50, aspect, 0.1f, 100.f);
            camera->position.set(0, 0, 5);
            camera->lookAt(Vector3());
            sprites->hideAll();
            scene->add(sprites);
        }
    };

}// namespace

TEST_CASE("A sprite is drawn square on a wide view") {

    // A 2:1 view in the middle of the 64x64 target: one scale for both axes stretched
    // the sprite to twice its height.
    Setup s(2.f);
    s.scene->add(AmbientLight::create(Color(1, 1, 1), math::PI));// lit colour = albedo
    s.sprites->set(0, Vector3(), 1.6f, 1.f);
    s.sprites->commit();

    GLRenderer renderer(glCanvas());
    renderer.setViewport(0, 16, 64, 32);
    renderer.render(*s.scene, *s.camera);
    const auto px = renderer.readRGBPixels();

    const auto [w, h] = extent(px, 32, 32, 60);
    INFO("lit run " << w << " px wide, " << h << " px tall");
    REQUIRE(h > 4);
    CHECK(std::abs(w - h) <= 2);
}

TEST_CASE("Hidden sprites draw nothing") {

    Setup s(1.f);
    s.scene->add(AmbientLight::create(Color(1, 1, 1), math::PI));
    s.sprites->set(0, Vector3(), 2.f, 1.f);
    s.sprites->set(1, Vector3(0.5f, 0, 0), 2.f, 0.f);// opacity 0 hides it too
    s.sprites->hide(0);
    s.sprites->commit();

    GLRenderer renderer(glCanvas());
    renderer.render(*s.scene, *s.camera);
    CHECK(gltest::countNonBlack(renderer.readRGBPixels()) == 0);
}

TEST_CASE("Anisotropy decides from which side a lit sprite is brightest") {

    // centre brightness of one grey sprite lit by a sun at `sunZ`, for a given g
    auto centre = [](float sunZ, float g) {
        Setup s(1.f);
        auto sun = DirectionalLight::create(Color(1, 1, 1), 0.6f);
        sun->position.set(0, 0, sunZ);
        s.scene->add(sun);
        s.sprites->setAnisotropy(g);
        s.sprites->set(0, Vector3(), 2.f, 1.f, Color(0.5f, 0.5f, 0.5f));
        s.sprites->commit();
        GLRenderer renderer(glCanvas());
        renderer.render(*s.scene, *s.camera);
        return lum(renderer.readRGBPixels(), 32, 32);
    };

    // sun behind the camera: a dense billow (g < 0) shows its lit face
    const int behindDense = centre(10.f, -0.2f), behindThin = centre(10.f, 0.35f);
    // looking into the sun: thin haze (g > 0) glows
    const int aheadDense = centre(-10.f, -0.2f), aheadThin = centre(-10.f, 0.35f);
    INFO("sun behind: dense " << behindDense << ", thin " << behindThin
                              << "; sun ahead: dense " << aheadDense << ", thin " << aheadThin);
    CHECK(behindDense > behindThin + 30);
    CHECK(aheadThin > aheadDense + 30);
}

TEST_CASE("Self-shadowing dims the sun on a sprite, not the ambient light") {

    // centre brightness of one grey sprite, lit by a sun (or an ambient light) alone
    auto centre = [](bool sunLit, float k) {
        Setup s(1.f);
        if (sunLit) {
            auto sun = DirectionalLight::create(Color(1, 1, 1), 0.6f);
            sun->position.set(0, 0, 10);
            s.scene->add(sun);
        } else {
            s.scene->add(AmbientLight::create(Color(1, 1, 1), 1.5f));
        }
        s.sprites->setSelfShadowing(k);
        s.sprites->set(0, Vector3(), 2.f, 1.f, Color(0.5f, 0.5f, 0.5f));
        s.sprites->commit();
        GLRenderer renderer(glCanvas());
        renderer.render(*s.scene, *s.camera);
        return lum(renderer.readRGBPixels(), 32, 32);
    };

    const int sunOpen = centre(true, 0.f), sunDense = centre(true, 0.5f);
    const int ambOpen = centre(false, 0.f), ambDense = centre(false, 0.9f);
    INFO("sun: " << sunOpen << " -> " << sunDense << "; ambient: " << ambOpen << " -> " << ambDense);
    CHECK(sunOpen > sunDense + 30);
    CHECK(std::abs(ambOpen - ambDense) <= 3);
    CHECK(ambOpen > 30);
}

TEST_CASE("The environment lights a sprite, as much as the scene says") {

    // An even sky of `above` and an even ground of `below`.
    auto surroundings = [](float above, float below) {
        constexpr unsigned W = 64, H = 32;
        std::vector<float> data(static_cast<size_t>(W) * H * 4, 1.f);
        for (size_t i = 0; i < data.size(); ++i) {
            if (i % 4 != 3) data[i] = i < data.size() / 2 ? below : above;
        }
        auto texture = Texture::create(Image(std::move(data), W, H, 0));
        texture->format = Format::RGBA;
        texture->type = Type::Float;
        texture->mapping = Mapping::EquirectangularReflection;
        texture->minFilter = Filter::LinearMipmapLinear;
        texture->generateMipmaps = true;
        texture->needsUpdate();
        return texture;
    };

    // One grey sprite, in linear light: a pixel is 255 times it.
    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::NoColorSpace;
    Setup s(1.f);
    s.sprites->setAnisotropy(0.f);
    s.sprites->set(0, Vector3(), 2.f, 1.f, Color(0.5f, 0.5f, 0.5f));
    s.sprites->commit();
    const auto picture = [&] {
        renderer.render(*s.scene, *s.camera);
        return renderer.readRGBPixels();
    };
    const auto centre = [&] { return lum(picture(), 32, 32) / 3; };
    const auto level = [](double radiance) { return static_cast<int>(std::lround(255.0 * 0.5 * radiance)); };

    CHECK(countNonBlack(picture()) == 0);

    SECTION("with its intensity") {

        s.scene->environment = surroundings(0.8f, 0.8f);
        CHECK(std::abs(centre() - level(0.8)) <= 2);
        s.scene->environmentIntensity = 0.5f;
        CHECK(std::abs(centre() - level(0.4)) <= 2);
        s.scene->environmentIntensity = 0.f;
        CHECK(countNonBlack(picture()) == 0);
    }

    SECTION("from above and from below") {

        s.scene->environment = surroundings(1.2f, 0.4f);
        const int upright = centre();
        CHECK(std::abs(upright - level(0.8)) <= 4);
        // On its side it is above and below that there is half of each.
        s.scene->environmentRotation.set(math::PI / 2, 0.f, 0.f);
        CHECK(std::abs(centre() - upright) <= 4);
        // Dark above and below, bright round the horizon, and the same on its side.
        auto ring = surroundings(0.f, 0.f);
        auto& data = ring->image().data<float>();
        for (size_t row = 12; row < 20; ++row) {
            for (size_t i = 0; i < 64 * 4; ++i) data[row * 64 * 4 + i] = 2.f;
        }
        ring->needsUpdate();
        s.scene->environment = ring;
        s.scene->environmentRotation.set(0.f, 0.f, 0.f);
        const int standing = centre();
        s.scene->environmentRotation.set(math::PI / 2, 0.f, 0.f);
        CHECK(centre() > standing + 10);
    }

    SECTION("on top of the sun, which it leaves alone") {

        auto sun = DirectionalLight::create(Color(1, 1, 1), 1.5f);
        sun->position.set(0, 0, 10);
        s.scene->add(sun);
        const auto sunOnly = picture();
        CHECK(std::abs(lum(sunOnly, 32, 32) / 3 - level(1.5 / math::PI)) <= 2);

        s.scene->environment = surroundings(0.4f, 0.4f);
        CHECK(std::abs(centre() - level(1.5 / math::PI + 0.4)) <= 3);
        s.scene->environmentIntensity = 0.f;
        CHECK(picture() == sunOnly);
        s.scene->environmentIntensity = 1.f;
        s.scene->environment = nullptr;
        CHECK(picture() == sunOnly);
    }

    SECTION("not one that glows by itself") {

        s.sprites->mesh().material()->blending = Blending::Additive;
        s.sprites->commit();
        const auto glow = picture();
        CHECK(countNonBlack(glow) > 0);
        s.scene->environment = surroundings(0.8f, 0.8f);
        CHECK(picture() == glow);
    }
}

TEST_CASE("A scene with a point light still draws its sprites") {

    // The sprite's shader takes lights_pars_begin, whose point and spot lights need bsdfs'
    // distance falloff: without it a scene with such a light failed to compile the program
    // and drew no sprites at all. (The sprites take their light from the suns, the ambient
    // and the hemisphere lights; a point light does not light them.)
    auto centre = [](bool withLamp) {
        Setup s(1.f);
        s.scene->add(AmbientLight::create(Color(1, 1, 1), math::PI));
        if (withLamp) {
            auto lamp = PointLight::create(Color(1, 1, 1), 6.f, 0.f, 2.f);
            lamp->position.set(0, 0, 1.5f);
            s.scene->add(lamp);
        }
        s.sprites->set(0, Vector3(), 2.f, 1.f, Color(0.5f, 0.5f, 0.5f));
        s.sprites->commit();
        GLRenderer renderer(glCanvas());
        renderer.render(*s.scene, *s.camera);
        return lum(renderer.readRGBPixels(), 32, 32);
    };

    const int without = centre(false), with = centre(true);
    INFO("without a point light " << without << ", with one " << with);
    CHECK(without > 30);
    CHECK(with == without);
}

TEST_CASE("A sprite shows its sRGB texture as it is") {

    const auto centre = [](ColorSpace colorSpace) {
        auto texture = DataTexture::create(std::vector<unsigned char>{128, 128, 128, 255}, 1, 1);
        texture->colorSpace = colorSpace;
        texture->needsUpdate();
        Setup s(1.f);
        s.scene->add(AmbientLight::create(Color(1, 1, 1), math::PI));// lit colour = albedo
        auto sprites = ParticleSprites::create(1, texture);
        sprites->set(0, Vector3(), 2.f, 1.f);
        sprites->commit();
        s.scene->add(sprites);
        GLRenderer renderer(glCanvas());
        renderer.render(*s.scene, *s.camera);
        return lum(renderer.readRGBPixels(), 32, 32) / 3;
    };

    CHECK(std::abs(centre(ColorSpace::sRGB) - 128) <= 2);
    CHECK(centre(ColorSpace::Linear) > 170);// linear 0.5 is 188
}

TEST_CASE("ParticleSprites keeps its settings in range") {

    auto s = ParticleSprites::create(3);
    CHECK(s->capacity() == 3);
    CHECK(s->anisotropy() == 0.35f);
    s->setAnisotropy(-4.f);
    CHECK(s->anisotropy() == -0.9f);
    CHECK(s->selfShadowing() == 0.f);
    s->setSelfShadowing(2.f);
    CHECK(s->selfShadowing() == 0.95f);
    s->setSelfShadowing(-1.f);
    CHECK(s->selfShadowing() == 0.f);
    s->set(3, Vector3(), 1.f, 1.f);// past the end: ignored
    s->hide(7);
    CHECK_THROWS(ParticleSprites::create(0));
}
