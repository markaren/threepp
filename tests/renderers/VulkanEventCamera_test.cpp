// VulkanEventCamera_test: the GPU event camera's stream and visualisation
// readbacks hold nothing but what the GPU wrote.
//
// The detector keeps a ring of three stream buffers (and three visualisation
// buffers) and the host reads the OLDEST slot, the one the GPU writes next. For
// the first frames after the camera is switched on, after a resize, and after
// the stream was regrown for a larger per-pixel cap, that slot has never been
// written: its 16-byte header (count, capacity, overflow) was whatever the
// memory held, and the readback trusted it, copying `count` events bounded by
// the header's own `capacity`. The buffers' headers and the visualisation
// buffers are zeroed when they are allocated now, and the copy is bounded by
// the capacity the buffer really has.
//
// Rounds, each reading the stream and the visualisation after every frame:
//
//   1. on, a still scene: no events and no overflow on any of the first frames,
//      and the first two visualisations (slots the GPU has not written) blank;
//   *. a box moving each frame: events arrive, inside the sensor and of either
//      polarity (the control: the reads of the still scene were not simply of
//      a detector that never fires), here and again after rounds 2 and 3;
//   2. the stream regrown (a larger maxEventsPerPixel) with frames in flight:
//      the very next read returns no events and no overflow;
//   3. the sensor resolution changed: the same.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;
using vktest::failures;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 192, kH = 128;

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    auto vk = vktest::openHeadlessVulkan("VulkanEventCamera_test", kW, kH);
    if (!vk) return kSkipCode;
    Canvas& canvas           = *vk.canvas;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);

    Scene scene;
    scene.background = Color(0.05f, 0.06f, 0.08f);
    auto sun         = DirectionalLight::create(Color(1.f, 1.f, 1.f), 1.f);
    sun->position.set(3.f, 6.f, 4.f);
    scene.add(sun);
    scene.add(AmbientLight::create(Color(1.f, 1.f, 1.f), 0.3f));
    // A pale floor and a dark box: contrast to fire on where the box's edges sweep.
    auto floorMat   = MeshStandardMaterial::create();
    floorMat->color = Color(0.8f, 0.8f, 0.8f);
    auto floor = Mesh::create(PlaneGeometry::create(20.f, 20.f), floorMat);
    floor->rotateX(-math::PI / 2.f);
    scene.add(floor);
    auto boxMat   = MeshStandardMaterial::create();
    boxMat->color = Color(0.03f, 0.03f, 0.03f);
    auto box = Mesh::create(BoxGeometry::create(1.f, 1.f, 1.f), boxMat);
    box->position.set(0.f, 0.5f, 0.f);
    scene.add(box);

    PerspectiveCamera camera(50.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(0.f, 2.f, 5.f);
    camera.lookAt(Vector3(0.f, 0.5f, 0.f));

    double t         = 0.0;
    const auto frame = [&] {
        t += 1.0 / 60.0;
        renderer.setSimTime(t);
        canvas.animateOnce([&] { renderer.render(scene, camera); });
    };

    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    std::vector<VulkanRenderer::Event> events;
    // What one read gives: the number of events, whether the stream said it
    // overflowed, and whether every event lies inside the sensor.
    struct Read {
        std::size_t n        = 0;
        bool        overflow = true;
        bool        inside   = true;
    };
    const auto readStream = [&] {
        Read r;
        const auto [w, h] = renderer.eventCameraResolution();
        events.assign(std::size_t(w) * std::size_t(h) * 24u, VulkanRenderer::Event{});
        r.n = renderer.readEventStreamInto(events.data(), events.size(), &r.overflow);
        for (std::size_t i = 0; i < r.n; ++i) {
            const auto& e = events[i];
            if (e.x >= w || e.y >= h || (e.polarity != 1 && e.polarity != -1)) r.inside = false;
        }
        return r;
    };
    const auto blank = [&] {
        const auto vis = renderer.readEventCameraVisualisation();
        if (vis.empty()) return false;
        for (const unsigned char v : vis)
            if (v != 0u) return false;
        return true;
    };

    // A box that moves every frame, read after each: events arrive, inside the
    // sensor and of either polarity (the control: the reads of the still scene
    // are not simply of a detector that never fires).
    float boxX         = -1.2f;
    int stampMicros    = 0;
    const auto moving = [&](const char* when) {
        std::size_t total = 0;
        bool inside = true, plus = false, minus = false;
        for (int f = 0; f < 14; ++f) {
            boxX += 0.18f;
            box->position.x = boxX;
            auto p          = renderer.eventCameraParams();
            p.frameTimeUs   = static_cast<std::uint32_t>(stampMicros += 16667);
            renderer.setEventCameraParams(p);
            frame();
            const Read r = readStream();
            total += r.n;
            inside = inside && r.inside;
            for (std::size_t i = 0; i < r.n; ++i) {
                plus  = plus || events[i].polarity > 0;
                minus = minus || events[i].polarity < 0;
            }
        }
        std::printf("  [info] %s: %zu events from the moving box (+ %d, - %d)\n", when, total, int(plus), int(minus));
        check(total > 0, std::string("a moving box fires events ") + when);
        check(inside, std::string("every event lies inside the sensor, with polarity +1 or -1 ") + when);
        check(plus && minus, std::string("both polarities arrive ") + when);
        boxX = -1.2f;
        box->position.x = boxX;
        // The jump back is worth some 30 events a pixel where the box's shaded
        // side was (a contrast of about 95 at 0.15 an event), at 5 a frame.
        for (int f = 0; f < 10; ++f) frame();
    };

    renderer.setEventCameraEnabled(true);
    check(renderer.eventCameraEnabled(), "the event camera is on");
    const auto [sw, sh] = renderer.eventCameraResolution();
    std::printf("  [info] sensor %u x %u\n", unsigned(sw), unsigned(sh));

    std::printf("round 1: the first frames after switching on\n");
    for (int f = 0; f < 6; ++f) {
        frame();
        const Read r = readStream();
        check(r.n == 0 && !r.overflow, "frame " + std::to_string(f + 1) + ": no events, no overflow");
        // The ring has three slots: reads after frames 1 and 2 are of slots no
        // frame has filled yet.
        if (f < 2) check(blank(), "frame " + std::to_string(f + 1) + ": the visualisation is blank");
    }

    std::printf("control: a box moving each frame, right after switching on\n");
    moving("right after switching on");

    std::printf("round 2: the stream regrown\n");
    {
        auto p              = renderer.eventCameraParams();
        p.maxEventsPerPixel = p.maxEventsPerPixel * 4u + 3u;
        renderer.setEventCameraParams(p);
        for (int f = 0; f < 4; ++f) {
            const Read r = readStream();
            check(r.n == 0 && !r.overflow, "after growth, read " + std::to_string(f) + ": no events, no overflow");
            frame();
        }
    }

    std::printf("round 3: the sensor resolution changed\n");
    {
        renderer.setEventCameraResolution(96, 64);
        for (int f = 0; f < 4; ++f) {
            const Read r = readStream();
            check(r.n == 0 && !r.overflow, "after the resize, read " + std::to_string(f) + ": no events, no overflow");
            if (f < 2) check(blank(), "after the resize, read " + std::to_string(f) + ": the visualisation is blank");
            frame();
        }
        renderer.setEventCameraResolution(0, 0);
        for (int f = 0; f < 4; ++f) frame();
    }

    std::printf("round 4: a box moving each frame, after all that\n");
    moving("after the regrowth and the resize");

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    if (failures) {
        std::printf("FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
