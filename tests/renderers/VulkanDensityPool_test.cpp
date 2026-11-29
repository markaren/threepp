// VulkanDensityPool_test: a density field the pool has no sets for is refused
// once, not allocated and destroyed again every frame, and has its volume when
// a field's sets come back.
//
// The pool of descriptor sets behind the density volumes is sized for eight
// fields (kMaxDensityFields), and a PARKED field (liveCount 0) keeps its sets.
// The pass admits eight volumes a frame, so with the earlier fields parked a
// later visible one was let in, made its two volume images, found no set to
// name them with and destroyed them again, every frame it was visible, in
// silence. How many fields a pool gives sets to before it refuses is the
// driver's to say (some count descriptors by type, some only the sets), so the
// rounds make no assumption about it beyond "sixteen is more":
//
//   1. four waves of four fields, each wave visible while the ones before it are
//      parked: some fields have no volume at the end, and one warning was made
//      for each of them, however many frames go by;
//   2. four of the parked fields are destroyed: their sets go back to the pool
//      and the last wave, still asking, has its volumes, with no new warning.
//
// The volumes are 8^3, so the test costs no memory to speak of. CTest runs it
// under strict validation.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/Log.hpp"

#include "vulkan_test_util.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    using vktest::check;
    using vktest::failures;

    std::vector<std::string> gLines;

    int linesAbout(const std::string& what) {
        int n = 0;
        for (const auto& l : gLines)
            if (l.find(what) != std::string::npos) ++n;
        return n;
    }

    std::shared_ptr<ParticleField> makeField(float x) {
        constexpr std::uint32_t n = 64;
        ParticleField::Config cfg;
        cfg.capacity = n;
        auto field   = ParticleField::create(cfg);
        std::vector<float> positions(std::size_t(n) * 4);// x y z w, as PxVec4
        for (std::uint32_t i = 0; i < n; ++i) {
            positions[i * 4 + 0] = x + 0.02f * float(i % 4);
            positions[i * 4 + 1] = 1.f + 0.02f * float((i / 4) % 4);
            positions[i * 4 + 2] = 0.02f * float(i / 16);
            positions[i * 4 + 3] = 1.f;
        }
        field->submit(positions.data(), n);
        field->setDensityRepr(Vector3(x, 1.f, 0.f), Vector3(0.3f, 0.3f, 0.3f), 0.5f, 8);
        return field;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");

    constexpr int kW = 128, kH = 96;
    auto vk = vktest::openHeadlessVulkan("VulkanDensityPool_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    Canvas& canvas    = *vk.canvas;
    VulkanRenderer& r = *vk.renderer;

    log::setSink([](const log::Record& rec) {
        gLines.emplace_back(rec.message);
        std::fprintf(stderr, "[%.*s] %.*s\n", int(rec.category.size()), rec.category.data(),
                     int(rec.message.size()), rec.message.data());
    });

    Scene scene;
    scene.background = Color(0.02f, 0.02f, 0.03f);
    PerspectiveCamera camera(50.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(4.f, 2.f, 10.f);
    camera.lookAt(Vector3(4.f, 1.f, 0.f));

    const auto frames = [&](int n) {
        for (int i = 0; i < n; ++i) canvas.animateOnce([&] { r.render(scene, camera); });
    };
    const auto hasVolume = [&](const ParticleField& f) {
        std::vector<std::uint32_t> voxels;
        std::uint32_t resolution = 0;
        return r.readParticleDensityVolume(f, voxels, resolution) && resolution == 8;
    };
    const auto without = [&](const std::vector<std::shared_ptr<ParticleField>>& fields) {
        int n = 0;
        for (const auto& f : fields)
            if (f && !hasVolume(*f)) ++n;
        return n;
    };
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    std::printf("round 1: four waves of four fields, the earlier ones parked\n");
    std::vector<std::shared_ptr<ParticleField>> fields;
    for (int wave = 0; wave < 4; ++wave) {
        for (int i = 0; i < 4; ++i) {
            fields.push_back(makeField(0.5f * float(fields.size())));
            scene.add(fields.back());
        }
        frames(6);
        // The wave that has just had its frames is parked once the next one is in.
        for (std::size_t i = 0; i < fields.size() - 4; ++i)
            if (fields[i]->liveCount() > 0) fields[i]->setLiveCount(0);
    }
    frames(6);
    const int refused = without(fields);
    std::printf("  %d of %zu fields have no volume\n", refused, fields.size());
    check(refused >= 1, "some field was refused its volume");
    check(without({fields.end() - 4, fields.end()}) >= 1, "among the last wave, which has been visible throughout");
    check(linesAbout("density volume") == refused,
          "one warning for each of them (" + std::to_string(linesAbout("density volume")) + ")");
    frames(40);
    check(linesAbout("density volume") == refused,
          "forty more frames, no more (" + std::to_string(linesAbout("density volume")) + ")");

    std::printf("round 2: four parked fields are destroyed\n");
    for (int i = 0; i < 4; ++i) {
        scene.remove(*fields[i]);
        fields[i].reset();
    }
    frames(20);
    const std::vector<std::shared_ptr<ParticleField>> last(fields.end() - 4, fields.end());
    check(without(last) == 0, "the last wave, still asking, has its volumes");
    check(linesAbout("density volume") == refused,
          "with no further warning (" + std::to_string(linesAbout("density volume")) + ")");

    const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
    check(errors == 0, "no validation errors (" + std::to_string(errors) + ")");

    log::setSink({});
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
