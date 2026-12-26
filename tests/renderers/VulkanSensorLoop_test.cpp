// Sensors in a frame loop on the Vulkan renderer: many ranging sensors that
// share the scanner, and the time and pose of a colour camera's pictures.

#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/extras/editor/SensorConfig.hpp"
#include "threepp/extras/editor/SensorPlaySession.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/helpers/CameraSensor.hpp"
#include "threepp/helpers/DepthSensor.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/splats/SplatData.hpp"
#include "threepp/splats/SplatLod.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

using namespace threepp;

namespace {

    constexpr double kFrame = 1.0 / 60.0;

    struct Rig {

        vktest::HeadlessVulkan gpu = vktest::openHeadlessVulkan("VulkanSensorLoop_test", 160, 120);
        Scene scene;
        PerspectiveCamera camera{60.f, 160.f / 120.f, 0.1f, 100.f};

        [[nodiscard]] bool traces() const { return gpu && gpu.renderer->rayTracingSupported(); }

        void render() {
            gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
        }

        std::shared_ptr<Mesh> wall(float z) {
            auto mesh = Mesh::create(PlaneGeometry::create(50, 50), MeshBasicMaterial::create());
            mesh->position.z = z;
            scene.add(mesh);
            return mesh;
        }
    };

    struct Driven {
        std::unique_ptr<DepthSensor> sensor;
        std::vector<Vector3> cloud;
        int delivered = 0;
    };

    std::vector<Driven> depthSensors(int count, double rateHz) {
        std::vector<Driven> out(static_cast<size_t>(count));
        for (auto& d : out) {
            d.sensor = std::make_unique<DepthSensor>(60.f, 32u, 24u, 0.1f, 50.f);
            d.sensor->setRateHz(rateHz);
        }
        return out;
    }

    // The loop of TracedRasterVisionSensor.hpp: collect what is ready, tick,
    // fire what is due.
    void step(Rig& rig, std::vector<Driven>& sensors, double time) {
        for (auto& d : sensors) {
            if (d.sensor->scanReady(*rig.gpu.renderer) && d.sensor->scanCollect(*rig.gpu.renderer, d.cloud) &&
                !d.cloud.empty()) ++d.delivered;
        }
        for (auto& d : sensors) {
            d.sensor->tick(kFrame, time);
            if (d.sensor->scanDue() && !d.sensor->scanPending())
                d.sensor->scanBegin(*rig.gpu.renderer, rig.scene, d.cloud);
        }
        rig.render();
    }

}// namespace

TEST_CASE("Every ranging sensor of a large rig delivers its scans") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");
    rig.wall(-5);
    for (int i = 0; i < 3; ++i) rig.render();

    // 20 at once is more than the scanner runs at a time: the last ones are
    // refused in the frame they are due and have to fire in a later one.
    for (const int count : {5, 20}) {
        auto sensors = depthSensors(count, 10.0);
        constexpr int kFrames = 120;
        for (int i = 1; i <= kFrames; ++i) step(rig, sensors, i * kFrame);
        int least = kFrames, most = 0;
        for (const auto& d : sensors) {
            least = std::min(least, d.delivered);
            most = std::max(most, d.delivered);
        }
        std::printf("%d depth sensors at 10 Hz for 2 s: %d to %d scans each\n", count, least, most);
        // 20 are due in 2 s; the last can still be on its way.
        CHECK(least >= 18);
        CHECK(most <= 20);
    }
}

TEST_CASE("A sensor whose scan was replaced goes on scanning") {

    Rig rig;
    if (!rig.traces()) SKIP("no Vulkan ray tracing device");
    rig.wall(-5);
    for (int i = 0; i < 3; ++i) rig.render();

    // A scan nobody collects gives its place to later ones.
    auto sensors = depthSensors(1, 0.0);
    auto& lone = sensors.front();
    lone.sensor->scanBegin(*rig.gpu.renderer, rig.scene, lone.cloud);
    REQUIRE(lone.sensor->scanPending());
    auto others = depthSensors(20, 0.0);
    for (int i = 0; i < 4; ++i) {
        rig.render();
        for (auto& o : others) o.sensor->scanBegin(*rig.gpu.renderer, rig.scene, o.cloud);
    }
    // A scan is ready when the GPU is done with it, some frames later.
    for (int i = 0; i < 60; ++i) step(rig, sensors, i * kFrame);
    CHECK(lone.delivered >= 5);

    // The scan with colours between a scanBegin() and its scanCollect().
    auto rgbd = depthSensors(1, 0.0);
    auto& one = rgbd.front();
    one.sensor->scanBegin(*rig.gpu.renderer, rig.scene, one.cloud);
    rig.render();
    std::vector<Color> colors;
    one.sensor->scan(*rig.gpu.renderer, rig.scene, one.cloud, colors);
    CHECK(one.cloud.size() == 32 * 24);
    for (int i = 0; i < 60; ++i) step(rig, rgbd, i * kFrame);
    CHECK(one.delivered >= 5);
}

TEST_CASE("A camera sensor sees the parts of a scan the main view left out") {

    Rig rig;
    if (!rig.gpu) SKIP("no Vulkan device");

    // Two clumps of splats, 40 m apart, and a table with one level that has
    // both. The main view asks for the first clump only, as splats::selectLod
    // does for a camera that has the second one outside its picture.
    constexpr size_t kHalf = 4000;
    SplatData data;
    for (size_t i = 0; i < 2 * kHalf; ++i) {
        const auto n = static_cast<float>(i % kHalf);
        data.means.emplace_back((i < kHalf ? -20.f : 20.f) + std::sin(n * 12.9f), std::sin(n * 78.2f), std::sin(n * 37.7f));
        data.scales.emplace_back(0.08f, 0.08f, 0.08f);
        data.rotations.emplace_back();
        data.opacities.push_back(0.9f);
        data.sh.insert(data.sh.end(), {1.5f, 1.5f, 1.5f});
    }
    auto cloud = SplatCloud::create(data);
    splats::LodTable table;
    splats::LodLevel level;
    level.count = 2 * kHalf;
    table.levels.push_back(level);
    cloud->setLodTable(std::move(table));
    rig.scene.add(cloud);

    CameraSensor sensor(60.f, 64u, 48u, 0.1f, 100.f);
    sensor.position.set(20.f, 0.f, 6.f);
    rig.scene.addRef(sensor);
    const auto lit = [&] {
        for (int i = 0; i < 10; ++i) {
            rig.render();
            sensor.capture(*rig.gpu.renderer, rig.scene);
        }
        const auto& rgb = sensor.image();
        REQUIRE(rgb.size() == 64 * 48 * 3);
        size_t n = 0;
        for (size_t i = 0; i < rgb.size(); i += 3) n += rgb[i] > 60;
        return n;
    };

    const size_t whole = lit();
    REQUIRE(whole > 200);
    cloud->setSubmitRanges({{0u, static_cast<uint32_t>(kHalf)}});
    const size_t other = lit();
    cloud->setSubmitRanges({{0u, 0u}});// all of it outside the main view
    const size_t none = lit();
    std::printf("the second clump in the sensor's picture: %zu pixels, %zu with the main view on the first, "
                "%zu with the main view on neither\n", whole, other, none);
    CHECK(other == whole);
    CHECK(none == whole);
}

TEST_CASE("A colour camera's picture is of the pose at its time stamp") {

    Rig rig;
    if (!rig.gpu) SKIP("no Vulkan device");

    // A white post at x = 0. Where it is in the picture says where the camera
    // stood, which moves sideways at 1 m/s.
    rig.gpu.renderer->setRenderScale(1.f);
    constexpr float kDistance = 3.f;
    auto post = Mesh::create(BoxGeometry::create(0.1f, 6.f, 0.02f), MeshBasicMaterial::create());
    post->position.z = -kDistance;
    rig.scene.add(post);

    editor::SensorConfig config;
    config.enabled = true;
    config.type = editor::SensorConfig::Type::Camera;
    config.fovY = 60.f;
    config.width = 640;
    config.height = 480;

    const float half = std::tan(30.f * 3.14159265f / 180.f) * 640.f / 480.f;
    const auto postX = [&](const std::vector<unsigned char>& rgb) {
        double sum = 0, weight = 0;
        for (int x = 0; x < 640; ++x) {
            const double v = rgb[(240 * 640 + x) * 3];
            sum += v * x;
            weight += v;
        }
        REQUIRE(weight > 0);
        const double ndc = (sum / weight + 0.5) / 640.0 * 2.0 - 1.0;
        return ndc * half * kDistance;
    };

    for (const float rate : {0.f, 10.f, 2.f}) {

        auto mount = Object3D::create();
        config.rateHz = rate;
        config.write(*mount);
        rig.scene.add(mount);
        auto group = Group::create();
        rig.scene.add(group);
        const auto cameraX = [](double t) { return t - 1.5; };
        mount->position.x = static_cast<float>(cameraX(0));

        editor::SensorPlaySession session;
        session.setRig(group.get());
        session.setRenderer(rig.gpu.renderer.get());
        session.start(rig.scene);
        REQUIRE(session.liveCount() == 1);
        const auto& entry = *session.entries().front();
        REQUIRE(entry.camera != nullptr);

        std::size_t seen = 0;
        double worst = 0;
        for (int i = 1; i <= 170; ++i) {
            mount->position.x = static_cast<float>(cameraX(i * kFrame));
            session.update(static_cast<float>(kFrame));
            if (entry.camera->frames() != seen) {
                seen = entry.camera->frames();
                const double at = -postX(entry.camera->image());
                worst = std::max(worst, std::abs(at - cameraX(entry.camera->lastCaptureTime())));
            }
            rig.render();
        }
        std::printf("camera at 1 m/s, %.0f Hz: %zu pictures, at most %.4f m from the pose at their time\n",
                    rate, seen, worst);
        CHECK(seen >= 4);
        CHECK(worst < 0.008);// a pixel is 0.007 m, a frame 0.017 m

        session.stop();
        rig.scene.remove(*mount);
        rig.scene.remove(*group);
    }
}
