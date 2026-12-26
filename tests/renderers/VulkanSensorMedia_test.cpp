// What the simulated sensors measure is what the picture shows.
//
// Each case is held against a closed form, or against the same scan with one
// thing taken away:
//
//   * a surface behind glass returns what it returns without the glass, times
//     what the pane lets through. The second return took its 1/r^2 and its
//     atmospheric loss from the glass on, not from the sensor, and a wall 2 m
//     behind a pane 10 m away read 36 times too bright;
//   * a beam goes through the holes of an alpha-tested or blended texture (leaf
//     cards, a wire fence from afar), where each such sheet was a solid board;
//   * all eight density volumes a frame can hold are in the beam's way, where
//     the fifth and later ones were not;
//   * the height fog (setHeightFog) takes a beam as Beer-Lambert says for its
//     exponential profile; it was not there at all, and scene.fog under it
//     was taken as uniform;
//   * what a medium sends back falls with the square of its distance, as what
//     a surface does; it did not fall at all, and a light haze 30 m away
//     came back at full strength;
//   * a mesh stretched along one axis has the normal of the surface it shows;
//   * each scan of a fog draws its own noise, where every scan stopped the same
//     number of beams;
//   * the event camera's own shading goes by the surface's normal; it took the
//     stored one, which is packed into [0, 1], and so never faces away from a
//     light on the positive side of an axis;
//   * and it sees the surface's texture, where a pattern sliding past gave no
//     event at all;
//   * and in strong sunlight a light card over a grey floor still fires;
//   * a beam that a medium stopped does not go on to the wall behind, however
//     many returns are asked for;
//   * a still picture under the event camera stands still. The camera turns
//     the raster's sub-pixel jitter off, and DLSS and FSR were told of one all
//     the same, so every edge moved with it;
//   * the depth read back is the one that was drawn, whether FSR ran or not.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/extras/industrial/SafetyFence.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/helpers/LidarTypes.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 64, kH = 64;

    struct Rig {

        vktest::HeadlessVulkan gpu;
        Scene scene;
        PerspectiveCamera camera;

        explicit Rig(int width = kW, int height = kH)
            : gpu(vktest::openHeadlessVulkan("VulkanSensorMedia_test", width, height)),
              camera(60.f, static_cast<float>(width) / static_cast<float>(height), 0.1f, 200.f) {}

        [[nodiscard]] bool traces() const { return gpu && gpu.renderer->rayTracingSupported(); }

        void frames(int n) {
            for (int i = 0; i < n; ++i) gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
        }

        std::vector<LidarReturn> scan(const std::vector<LidarBeam>& beams, const LidarParams& params) {
            std::vector<LidarReturn> out;
            gpu.renderer->scanLidar(beams, out, params);
            REQUIRE(out.size() == beams.size() * params.maxReturns * params.samplesPerBeam);
            return out;
        }

        std::shared_ptr<Mesh> wall(float z) {
            auto material = MeshStandardMaterial::create();
            material->color = Color(1.f, 1.f, 1.f);
            auto mesh = Mesh::create(PlaneGeometry::create(200, 200), material);
            mesh->position.z = z;
            scene.add(mesh);
            return mesh;
        }
    };

    // The share of beams a medium stopped before the wall, and the mean of how
    // far the stopped ones got.
    struct Stopped {
        double share = 0, distance = 0;
    };

    Stopped stopped(const std::vector<LidarReturn>& returns) {
        Stopped s;
        size_t n = 0;
        for (const auto& r : returns) {
            if (r.returnNo != 1 || r.returnKind != 1) continue;
            ++n;
            s.distance += r.distance;
        }
        if (n) s.distance /= static_cast<double>(n);
        s.share = static_cast<double>(n) / static_cast<double>(returns.size());
        return s;
    }

    // The same two numbers for an extinction sigma(distance), by quadrature.
    template<class Sigma>
    Stopped expected(double length, Sigma sigma) {
        constexpr int kSteps = 20000;
        const double h = length / kSteps;
        double tau = 0, share = 0, mean = 0;
        for (int i = 0; i < kSteps; ++i) {
            const double s = (i + 0.5) * h;
            const double d = sigma(s) * h;
            const double p = std::exp(-tau) * (1.0 - std::exp(-d));
            share += p;
            mean += p * s;
            tau += d;
        }
        return {share, share > 0 ? mean / share : 0};
    }

    // White, with an alpha that goes by the column.
    template<class Alpha>
    std::shared_ptr<Texture> alphaTexture(Alpha alpha) {
        constexpr unsigned int n = 64;
        std::vector<unsigned char> pixels(n * n * 4, 255);
        for (unsigned int y = 0; y < n; ++y) {
            for (unsigned int x = 0; x < n; ++x) {
                pixels[(y * n + x) * 4 + 3] = static_cast<unsigned char>(alpha(x));
            }
        }
        auto texture = DataTexture::create(pixels, n, n);
        texture->needsUpdate();
        return texture;
    }

    // Parallel beams towards -z from all over a rectangle at z.
    std::vector<LidarBeam> beamsThrough(float x0, float x1, float y0, float y1, float z) {
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        std::vector<LidarBeam> beams;
        for (int i = 0; i < 8192; ++i) {
            const float x = x0 + (x1 - x0) * u(rng), y = y0 + (y1 - y0) * u(rng);
            beams.push_back({Vector3(x, y, z), Vector3(0, 0, -1)});
        }
        return beams;
    }

    // The share of beams that came back from this far, to 5 cm.
    double shareAt(const std::vector<LidarReturn>& returns, float distance) {
        size_t n = 0;
        for (const auto& r : returns) n += r.returnNo == 1 && std::abs(r.distance - distance) < 0.05f;
        return static_cast<double>(n) / static_cast<double>(returns.size());
    }

}// namespace

TEST_CASE("Lidar: a surface behind glass returns by its distance from the sensor") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-12.f);
    auto glassMaterial = MeshPhysicalMaterial::create();
    glassMaterial->transmission = 1.f;
    glassMaterial->roughness = 0.f;
    auto glass = Mesh::create(PlaneGeometry::create(20, 20), glassMaterial);
    glass->position.z = -10.f;
    rig.scene.add(glass);
    auto light = AmbientLight::create();
    rig.scene.add(light);

    const std::vector<LidarBeam> beams{{Vector3(0, 0, 0), Vector3(0, 0, -1)},
                                       {Vector3(1, 1, 0), Vector3(0, 0, -1)}};
    LidarParams params;
    params.maxReturns = 4;
    params.detectorThreshold = 1e-5f;

    for (const float extinction : {0.f, 0.05f}) {
        INFO("atmospheric extinction " << extinction);
        params.atmosphericExtinction = extinction;

        const auto wallReturn = [&] {
            rig.frames(3);
            for (const auto& r : rig.scan(beams, params)) {
                if (r.returnNo > 0 && std::abs(r.distance - 12.f) < 0.05f) return r;
            }
            return LidarReturn{};
        };
        glass->visible = false;
        const auto alone = wallReturn();
        glass->visible = true;
        const auto behind = wallReturn();

        REQUIRE(alone.returnNo == 1);
        REQUIRE(behind.returnNo >= 1);
        // 4 % goes back at the pane
        CHECK(behind.intensity / alone.intensity == Catch::Approx(0.96).margin(0.01));
    }
}

TEST_CASE("Lidar: a cut-out's holes let the beam through") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-12.f);
    rig.scene.add(AmbientLight::create());

    // Clear on the left, solid on the right.
    auto material = MeshStandardMaterial::create();
    material->map = alphaTexture([](unsigned int x) { return x < 32 ? 0 : 255; });
    material->alphaTest = 0.5f;
    auto card = Mesh::create(PlaneGeometry::create(4, 4), material);
    card->position.z = -5.f;
    rig.scene.add(card);

    const std::vector<LidarBeam> beams{{Vector3(-1, 0.3f, 0), Vector3(0, 0, -1)},
                                       {Vector3(1, 0.3f, 0), Vector3(0, 0, -1)}};
    LidarParams params;
    params.detectorThreshold = 1e-6f;

    card->visible = false;
    rig.frames(3);
    const auto alone = rig.scan(beams, params);
    card->visible = true;

    // The second: the picture's own rays take a card farther away than this
    // for solid. The sensor does not.
    for (const float solidBeyond : {0.f, 0.5f}) {
        INFO("cutout ray distance " << solidBeyond);
        rig.gpu.renderer->setCutoutRayDistance(solidBeyond);
        rig.frames(3);
        const auto r = rig.scan(beams, params);
        REQUIRE(r[0].returnNo == 1);
        CHECK(r[0].distance == Catch::Approx(12.f).margin(0.01));
        CHECK(r[0].intensity == Catch::Approx(alone[0].intensity).epsilon(1e-4));
        REQUIRE(r[1].returnNo == 1);
        CHECK(r[1].distance == Catch::Approx(5.f).margin(0.01));
    }
}

TEST_CASE("Lidar: a blended texture stops the share of beams it covers") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-12.f);
    rig.scene.add(AmbientLight::create());

    auto material = MeshStandardMaterial::create();
    material->map = alphaTexture([](unsigned int) { return 64; });
    material->transparent = true;
    auto card = Mesh::create(PlaneGeometry::create(4, 4), material);
    card->position.z = -5.f;
    rig.scene.add(card);
    rig.frames(3);

    const auto beams = beamsThrough(-1.5f, 1.5f, -1.5f, 1.5f, 0.f);
    LidarParams params;
    params.detectorThreshold = 1e-6f;
    params.pairedCleanTrace = true;
    std::vector<LidarReturn> out, clean;
    rig.gpu.renderer->scanLidar(beams, out, params, &clean);
    REQUIRE(out.size() == beams.size());
    REQUIRE(clean.size() == beams.size());
    CHECK(shareAt(out, 5.f) == Catch::Approx(64.0 / 255.0).margin(0.03));
    CHECK(shareAt(out, 5.f) + shareAt(out, 12.f) == Catch::Approx(1.0));
    // The two legs of a paired scan differ by the dust between, of which there
    // is none.
    size_t differ = 0;
    for (size_t i = 0; i < out.size(); ++i) differ += out[i].distance != clean[i].distance;
    CHECK(differ == 0);
}

TEST_CASE("Lidar: a wire fence seen from afar is not a wall") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-5.f);
    rig.scene.add(AmbientLight::create());
    rig.scene.add(industrial::SafetyFence::create());
    // Beyond 6.5 m its wires are one textured sheet.
    rig.camera.position.set(0.f, 1.1f, 10.f);
    rig.frames(4);

    // Within one panel, clear of its frame and of the posts.
    const auto beams = beamsThrough(0.45f, 1.05f, 0.7f, 1.0f, 10.f);
    LidarParams params;
    params.detectorThreshold = 1e-6f;
    const auto r = rig.scan(beams, params);
    // Wires 3.2 mm thick, 30 mm apart one way and 50 mm the other.
    const double wires = 1.0 - (1.0 - 3.2 / 30.0) * (1.0 - 3.2 / 50.0);
    CHECK(shareAt(r, 10.f) == Catch::Approx(wires).margin(0.03));
    CHECK(shareAt(r, 15.f) == Catch::Approx(1.0 - wires).margin(0.03));
}

TEST_CASE("Lidar: every density volume is in the beam's way") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-30.f);
    rig.scene.add(AmbientLight::create());

    constexpr int kFields = 8;
    std::vector<std::shared_ptr<ParticleField>> fields;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int f = 0; f < kFields; ++f) {
        constexpr std::uint32_t n = 4096;
        ParticleField::Config config;
        config.capacity = n;
        auto field = ParticleField::create(config);
        const float x = 4.f * static_cast<float>(f);
        std::vector<float> positions;
        for (std::uint32_t i = 0; i < n; ++i) positions.insert(positions.end(), {x + u(rng), u(rng), -10.f + u(rng), 0.01f});
        field->submit(positions.data(), n);
        // 8 voxels a side: 8 particles in each, 1 / m
        field->setDensityRepr(Vector3(x, 0.f, -10.f), Vector3(1.f, 1.f, 1.f), 1.f / 8.f, 8);
        rig.scene.add(field);
        fields.push_back(field);
    }
    rig.camera.position.set(14.f, 0.f, 10.f);
    rig.frames(6);

    LidarParams params;
    params.detectorThreshold = 0.f;
    for (int f = 0; f < kFields; ++f) {
        std::vector<LidarBeam> beams;
        for (int i = 0; i < 400; ++i) {
            beams.push_back({Vector3(4.f * static_cast<float>(f) + 0.5f * u(rng), 0.5f * u(rng), 0.f), Vector3(0, 0, -1)});
        }
        const auto s = stopped(rig.scan(beams, params));
        INFO("volume " << f + 1 << ": " << s.share << " of the beams stopped, at " << s.distance << " m");
        // 2 m at 1 / m, thinner at its faces
        CHECK(s.share > 0.5);
        CHECK(s.share < 0.95);
        CHECK(s.distance > 9.0);
        CHECK(s.distance < 11.0);
    }
}

TEST_CASE("Lidar: the height fog takes a beam as its profile says") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-40.f);
    rig.scene.add(AmbientLight::create());

    constexpr int kBeams = 6000;
    const auto bundle = [](const Vector3& from, const Vector3& towards) {
        return std::vector<LidarBeam>(kBeams, LidarBeam{from, Vector3(towards).normalize()});
    };
    LidarParams params;
    params.detectorThreshold = 0.f;
    params.maxRange = 100.f;

    const double sigma0 = 0.06, falloff = 3.0, base = 1.0;
    double air = 0;
    const auto sigma = [&](double y) { return air + sigma0 * std::exp(-std::max(y - base, 0.0) / falloff); };

    VulkanRenderer::HeightFogSettings fog;
    fog.density = static_cast<float>(sigma0);
    fog.baseY = static_cast<float>(base);
    fog.falloff = static_cast<float>(falloff);
    fog.noiseAmount = 0.f;

    SECTION("on its own") {
        rig.gpu.renderer->setHeightFog(fog);
    }
    SECTION("over a thin scene fog") {
        rig.gpu.renderer->setHeightFog(fog);
        rig.scene.fog = FogExp2(Color(1.f, 1.f, 1.f), 0.01f);
        air = 0.01;
    }
    SECTION("as the shape of the scene fog") {
        fog.density = 0.f;
        rig.gpu.renderer->setHeightFog(fog);
        rig.scene.fog = FogExp2(Color(1.f, 1.f, 1.f), static_cast<float>(sigma0));
    }
    rig.frames(4);

    struct Leg {
        Vector3 from, towards;
        const char* what;
    };
    for (const auto& leg : {Leg{{0, 0, 0}, {0, 0, -1}, "along the ground"},
                            Leg{{0, 30, 0}, {0, 0, -1}, "high above it"},
                            Leg{{0, 12, 0}, {0, -0.25f, -1}, "down into it"},
                            Leg{{0, 1, 0}, {0, 0.3f, -1}, "up out of it"}}) {
        INFO(leg.what);
        const Vector3 dir = Vector3(leg.towards).normalize();
        const double length = 40.0 / -dir.z;
        const auto want = expected(length, [&](double s) { return sigma(leg.from.y + dir.y * s); });
        const auto returns = rig.scan(bundle(leg.from, leg.towards), params);
        const auto got = stopped(returns);
        INFO("stopped " << got.share << " at " << got.distance << " m, expected " << want.share << " at " << want.distance << " m");
        CHECK(got.share == Catch::Approx(want.share).margin(0.025));
        if (want.share > 0.1) CHECK(got.distance == Catch::Approx(want.distance).margin(1.0));

        // What gets through loses the way back as well.
        const double back = std::exp(-[&] {
            double tau = 0;
            for (int i = 0; i < 20000; ++i) tau += sigma(leg.from.y + dir.y * (i + 0.5) * length / 20000) * length / 20000;
            return tau;
        }());
        LidarParams clear = params;
        clear.opticalMedia = false;
        const auto bare = rig.scan(bundle(leg.from, leg.towards), clear);
        REQUIRE(bare[0].returnNo == 1);
        for (const auto& r : returns) {
            if (r.returnNo != 1 || r.returnKind != 0) continue;
            CHECK(r.intensity / bare[0].intensity == Catch::Approx(back).epsilon(0.01));
            break;
        }
    }
}

TEST_CASE("Lidar: what the fog sends back falls with the square of its distance") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-60.f);
    rig.scene.add(AmbientLight::create());
    rig.gpu.renderer->setFogAnisotropy(0.f);

    const double sigma = 0.05;
    SECTION("scene fog") {
        rig.scene.fog = FogExp2(Color(1.f, 1.f, 1.f), static_cast<float>(sigma));
    }
    SECTION("height fog") {
        VulkanRenderer::HeightFogSettings fog;
        fog.density = static_cast<float>(sigma);
        fog.baseY = 10.f;// the beams are all under it
        fog.noiseAmount = 0.f;
        rig.gpu.renderer->setHeightFog(fog);
    }
    rig.frames(4);

    LidarParams params;
    params.detectorThreshold = 0.f;
    params.atmosphericExtinction = 0.01f;
    const auto returns = rig.scan(std::vector<LidarBeam>(2000, LidarBeam{Vector3(0, 0, 0), Vector3(0, 0, -1)}), params);

    constexpr double pi = 3.14159265358979323846;
    size_t n = 0;
    double worst = 0;
    for (const auto& r : returns) {
        if (r.returnNo != 1 || r.returnKind != 1) continue;
        // white, scattering evenly; 1 is a white wall at the reference range
        const double d = r.distance;
        const double want = std::min(1.0, 1.0 / (4 * pi) * std::exp(-(sigma + 2 * 0.01) * d) / (d * d) *
                                                  pi * params.referenceRange * params.referenceRange);
        worst = std::max(worst, std::abs(r.intensity - want) / want);
        ++n;
    }
    CHECK(n > 1500);
    CHECK(worst < 0.01);
}

TEST_CASE("Lidar: a stretched mesh has the normal of the surface it shows") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    // A ramp of 1 in 5, drawn out five times in depth: 45 degrees in the world.
    auto geometry = PlaneGeometry::create(10, 10);
    geometry->rotateX(-std::atan(0.2f));
    auto ramp = Mesh::create(geometry, MeshStandardMaterial::create());
    ramp->position.z = -10.f;
    ramp->scale.z = 5.f;
    rig.scene.add(ramp);
    rig.scene.add(AmbientLight::create());
    rig.frames(3);

    const auto r = rig.scan({{Vector3(0, 0, 0), Vector3(0, 0, -1)}}, {}).front();
    REQUIRE(r.returnNo == 1);
    CHECK(r.normal.y == Catch::Approx(std::sqrt(0.5)).margin(0.002));
    CHECK(r.normal.z == Catch::Approx(std::sqrt(0.5)).margin(0.002));
}

TEST_CASE("Lidar: maps and vertex colours count as the constants do") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    // glTF has a metalness of 1 beside a map that says "not metal": a wall like
    // that is the wall with the numbers written out.
    const auto plain = [](unsigned char r, unsigned char g, unsigned char b) {
        std::vector<unsigned char> pixels;
        for (int i = 0; i < 16; ++i) pixels.insert(pixels.end(), {r, g, b, 255});
        auto map = DataTexture::create(pixels, 4, 4);
        map->needsUpdate();
        return map;
    };
    const auto wall = rig.wall(-5);
    const auto intensity = [&](const std::shared_ptr<MeshPhysicalMaterial>& material, float degrees) {
        wall->setMaterial(material);
        rig.frames(3);
        const float a = degrees * 3.14159265f / 180.f;
        LidarParams params;
        params.detectorThreshold = 0.f;
        const auto out = rig.scan({{Vector3(0, 0, 0), Vector3(std::sin(a), 0, -std::cos(a))}}, params);
        REQUIRE(out.front().returnNo == 1);
        return static_cast<double>(out.front().intensity);
    };
    const auto physical = [](float albedo, float metalness, float roughness, float transmission) {
        auto m = MeshPhysicalMaterial::create();
        m->color = Color(albedo, albedo, albedo);
        m->metalness = metalness;
        m->roughness = roughness;
        m->transmission = transmission;
        return m;
    };

    for (const float degrees : {0.f, 60.f}) {
        INFO(degrees << " degrees");

        const double numbers = intensity(physical(0.5f, 0.f, 0.6f, 0.f), degrees);
        auto mapped = physical(0.5f, 1.f, 1.f, 0.f);
        mapped->metalnessMap = mapped->roughnessMap = plain(0, 153, 0);
        const double maps = intensity(mapped, degrees);
        std::printf("wall at %.0f degrees: %.4f by numbers, %.4f by maps\n", degrees, numbers, maps);
        CHECK(maps == Catch::Approx(numbers).epsilon(0.01));

        auto painted = physical(1.f, 0.f, 0.6f, 0.f);
        painted->map = plain(51, 51, 51);
        painted->map->colorSpace = ColorSpace::Linear;
        CHECK(intensity(painted, degrees) ==
              Catch::Approx(intensity(physical(0.2f, 0.f, 0.6f, 0.f), degrees)).epsilon(0.01));

        auto glazed = physical(0.5f, 0.f, 0.6f, 1.f);
        glazed->transmissionMap = plain(128, 0, 0);
        CHECK(intensity(glazed, degrees) ==
              Catch::Approx(intensity(physical(0.5f, 0.f, 0.6f, 128.f / 255.f), degrees)).epsilon(0.01));
    }

    const double grey = intensity(physical(0.2f, 0.f, 0.6f, 0.f), 0);
    auto tinted = physical(1.f, 0.f, 0.6f, 0.f);
    tinted->vertexColors = true;
    const auto count = static_cast<size_t>(wall->geometry()->getAttribute<float>("position")->count());
    wall->geometry()->setAttribute("color", FloatBufferAttribute::create(std::vector<float>(count * 3, 0.2f), 3));
    CHECK(intensity(tinted, 0) == Catch::Approx(grey).epsilon(0.02));
}

TEST_CASE("Lidar: asking for more returns lets no more of the beam through a medium") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-20.f);
    rig.scene.add(AmbientLight::create());
    rig.frames(3);

    const std::vector<LidarBeam> beams(8000, LidarBeam{Vector3(0, 0, 0), Vector3(0, 0, -1)});
    LidarParams params;
    params.detectorThreshold = 0.f;
    params.maxRange = 100.f;
    params.opticalMedia = false;
    params.maxReturns = 1;
    const auto bare = rig.scan(beams, params);
    REQUIRE(bare[0].returnNo == 1);

    // Dark water: it takes the light and sends none back. 2 optical depths to
    // the wall, so e^-2 of the beams get there and the echo's mean is e^-4.
    params.opticalMedia = true;
    params.mediumExtinction = 0.1f;
    params.mediumAlbedo = 0.f;
    for (const unsigned int most : {1u, 2u, 4u}) {
        params.maxReturns = most;
        size_t onWall = 0;
        double echo = 0;
        for (const auto& r : rig.scan(beams, params)) {
            if (r.returnNo == 0 || r.returnKind != 0) continue;
            ++onWall;
            echo += r.intensity;
        }
        INFO("up to " << most << " returns");
        CHECK(static_cast<double>(onWall) / 8000.0 == Catch::Approx(std::exp(-2.0)).margin(0.02));
        CHECK(echo / 8000.0 / bare[0].intensity == Catch::Approx(std::exp(-4.0)).margin(0.004));
    }
}

TEST_CASE("Lidar: each scan of a fog draws its own noise") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");

    rig.wall(-5.f);
    rig.scene.add(AmbientLight::create());
    rig.scene.fog = FogExp2(Color(1.f, 1.f, 1.f), 0.15f);
    rig.frames(4);

    // Half the beams are stopped, give or take 16 of 1024. A scan that only
    // deals the last one's numbers out to other beams stops as many each time.
    LidarParams params;
    params.detectorThreshold = 0.f;
    const std::vector<LidarBeam> beams(1024, LidarBeam{Vector3(0, 0, 0), Vector3(0, 0, -1)});
    std::vector<double> shares;
    for (int i = 0; i < 8; ++i) {
        rig.frames(1);
        shares.push_back(stopped(rig.scan(beams, params)).share);
    }
    const auto [least, most] = std::minmax_element(shares.begin(), shares.end());
    CHECK(*most - *least > 0.01);
    CHECK(*most - *least < 0.12);
    CHECK(*least > 0.45);
}

TEST_CASE("Event camera: a light from behind a surface does not light it") {

    Rig rig;
    if (!rig.gpu) SKIP("no Vulkan device");
    auto& renderer = *rig.gpu.renderer;
    vktest::pinNativeOutput(renderer);

    auto wall = Mesh::create(PlaneGeometry::create(20, 20), MeshStandardMaterial::create());
    rig.scene.add(wall);
    rig.scene.add(AmbientLight::create(Color(1.f, 1.f, 1.f), 0.2f));
    auto light = DirectionalLight::create(Color(1.f, 1.f, 1.f), 0.f);
    rig.scene.add(light);
    rig.camera.position.z = 4.f;
    renderer.setEventCameraEnabled(true);

    // Events in the frames after the light comes on.
    const auto eventsFrom = [&](const Vector3& at) {
        light->position.copy(at);
        light->intensity = 0.f;
        const auto read = [&] {
            const auto [w, h] = renderer.eventCameraResolution();
            std::vector<VulkanRenderer::Event> events(size_t(w) * h * 24u);
            return renderer.readEventStreamInto(events.data(), events.size(), nullptr);
        };
        for (int i = 0; i < 8; ++i) {
            rig.frames(1);
            (void) read();
        }
        light->intensity = 4.f;
        size_t n = 0;
        for (int i = 0; i < 6; ++i) {
            rig.frames(1);
            n += read();
        }
        return n;
    };

    CHECK(eventsFrom({0, 0, 5}) > 1000);// from the front: the control
    CHECK(eventsFrom({5, 0, -0.5f}) == 0);
    CHECK(eventsFrom({0, 5, -0.5f}) == 0);
    CHECK(eventsFrom({-5, 0, -0.5f}) == 0);
}

TEST_CASE("Event camera: a pattern on a surface gives events when it slides past") {

    Rig rig;
    if (!rig.gpu) SKIP("no Vulkan device");
    auto& renderer = *rig.gpu.renderer;
    vktest::pinNativeOutput(renderer);

    // A checkerboard larger than the view: no outline can fire, only the pattern.
    std::vector<unsigned char> texels;
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const unsigned char v = ((x / 4 + y / 4) & 1) ? 230 : 25;
            texels.insert(texels.end(), {v, v, v, 255});
        }
    }
    auto map = DataTexture::create(texels, 64, 64);
    map->format = Format::RGBA;
    map->needsUpdate();
    auto material = MeshStandardMaterial::create();
    material->map = map;
    auto wall = Mesh::create(PlaneGeometry::create(20, 20), material);
    rig.scene.add(wall);
    rig.scene.add(AmbientLight::create(Color(1.f, 1.f, 1.f), 0.8f));
    rig.camera.position.z = 4.f;
    renderer.setEventCameraEnabled(true);

    const auto eventsOver = [&](int frames, float step) {
        const auto [w, h] = renderer.eventCameraResolution();
        std::vector<VulkanRenderer::Event> events(size_t(w) * h * 24u);
        size_t n = 0;
        for (int i = 0; i < frames; ++i) {
            wall->position.x += step;
            rig.frames(1);
            n += renderer.readEventStreamInto(events.data(), events.size(), nullptr);
        }
        return n;
    };
    (void) eventsOver(10, 0.f);
    CHECK(eventsOver(6, 0.f) == 0);
    // Half a square a frame.
    CHECK(eventsOver(8, 0.6f) > 3000);
}

TEST_CASE("Event camera: light surfaces keep their contrast in sunlight") {

    Rig rig;
    if (!rig.gpu) SKIP("no Vulkan device");
    auto& renderer = *rig.gpu.renderer;
    vktest::pinNativeOutput(renderer);

    const auto grey = [](float albedo) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(albedo, albedo, albedo);
        return m;
    };
    rig.scene.add(Mesh::create(PlaneGeometry::create(20, 20), grey(0.45f)));
    auto card = Mesh::create(PlaneGeometry::create(1, 1), grey(0.8f));
    card->position.z = 0.01f;
    rig.scene.add(card);
    auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 1.f);
    sun->position.set(0, 0, 5);
    rig.scene.add(sun);
    rig.camera.position.z = 4.f;
    renderer.setEventCameraEnabled(true);

    const auto eventsAt = [&](float intensity) {
        sun->intensity = intensity;
        size_t n = 0;
        for (int i = 0; i < 16; ++i) {
            card->position.x = i < 10 ? 0.f : 0.1f * static_cast<float>(i - 9);
            rig.frames(1);
            const auto [w, h] = renderer.eventCameraResolution();
            std::vector<VulkanRenderer::Event> events(size_t(w) * h * 24u);
            const auto got = renderer.readEventStreamInto(events.data(), events.size(), nullptr);
            if (i >= 10) n += got;
        }
        return n;
    };
    // The pixels the card's two upright edges run over in the six frames. The
    // step from wall to card is more than one threshold at both.
    const auto [w, h] = renderer.eventCameraResolution();
    const float pixel = 2.f * 4.f * std::tan(30.f * 3.14159265f / 180.f) / static_cast<float>(h);
    const double swept = 2 * (1.f / pixel) * (0.6f / pixel);
    for (const float intensity : {1.f, 3.f}) {
        INFO("sun " << intensity);
        const auto n = static_cast<double>(eventsAt(intensity));
        std::printf("sun %.0f: %.0f events on %ux%u, %.0f pixels swept\n", intensity, n, w, h, swept);
        CHECK(n > 0.6 * swept);
    }
}

TEST_CASE("Event camera: a still picture stands still under an upscaler") {

    Rig rig(640, 360);
    if (!rig.gpu) SKIP("no Vulkan device");
    auto& renderer = *rig.gpu.renderer;
    renderer.setAutoExposure(false);

    struct Upscaler {
        const char* name;
        bool dlss, rr, fsr;
    };
    std::vector<Upscaler> upscalers;
    if (renderer.dlssAvailable()) upscalers.push_back({"DLSS", true, false, false});
    // FSR is made by the first frame that DLSS does not draw.
    renderer.setDlss(false);
    rig.frames(1);
    if (renderer.fsrAvailable()) upscalers.push_back({"FSR", false, false, true});
    if (upscalers.empty()) SKIP("neither DLSS nor FSR in this build or on this device");

    // Thin slanted bars, unlit: the edges are all there is to move.
    rig.scene.background = Color(0.02f, 0.02f, 0.03f);
    auto material = MeshBasicMaterial::create();
    material->color = Color(0.85f, 0.80f, 0.62f);
    auto bar = BoxGeometry::create(0.04f, 6.f, 0.04f);
    for (int i = 0; i < 25; ++i) {
        auto mesh = Mesh::create(bar, material);
        mesh->position.x = 0.25f * static_cast<float>(i - 12);
        mesh->rotation.z = 0.2f;
        rig.scene.add(mesh);
    }
    rig.camera.position.z = 4.f;

    int frame = 0;
    const auto use = [&](const Upscaler& u, bool eventCamera) {
        renderer.setDlss(u.dlss);
        renderer.setDlssRayReconstruction(u.rr);
        renderer.setFsr(u.fsr);
        renderer.setEventCameraEnabled(eventCamera);
        renderer.resetTemporalHistory();
        for (int i = 0; i < 48; ++i) {
            renderer.setSimTime(frame++ / 60.0);
            rig.frames(1);
        }
        REQUIRE(renderer.dlss() == u.dlss);
        REQUIRE(renderer.fsr() == u.fsr);
    };
    // The mean change of a byte from one frame to the next, over more frames
    // than the jitter takes to come round.
    const auto shake = [&] {
        double sum = 0;
        size_t n = 0;
        auto before = renderer.readRGBPixels();
        for (int i = 0; i < 24; ++i) {
            renderer.setSimTime(frame++ / 60.0);
            rig.frames(1);
            auto now = renderer.readRGBPixels();
            REQUIRE(now.size() == before.size());
            for (size_t k = 0; k < now.size(); ++k) sum += std::abs(int(now[k]) - int(before[k]));
            n += now.size();
            before = std::move(now);
        }
        return sum / static_cast<double>(n);
    };
    const auto depth = [&] {
        std::vector<uint8_t> out;
        int w = 0, h = 0, bytes = 0;
        REQUIRE(renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, out, w, h, bytes));
        return out;
    };

    // The control: with the event camera on, what an upscaler is given is the
    // same picture and the same depth every frame.
    use({"TAA", false, false, false}, true);
    const auto drawn = depth();
    CHECK(shake() < 0.001);// 0.00004 measured
    CHECK(depth() == drawn);

    for (const auto& u : upscalers) {
        INFO(u.name);
        use(u, false);
        const double jittered = shake();
        use(u, true);
        const double still = shake();
        std::printf("%s: event camera off %.4f, on %.4f\n", u.name, jittered, still);
        // 0.17 of it under DLSS and 0.44 under FSR; told of a jitter that was
        // not drawn, 3.5 and 1.05.
        CHECK(still < 0.7 * jittered);
        CHECK(depth() == drawn);
    }
}
