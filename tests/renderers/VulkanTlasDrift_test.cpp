// VulkanTlasDrift_test: the TLAS is built anew when its instances have ended up
// far from where the last build found them.
//
// A refit keeps the tree's shape. Once rows that were neighbours at the build
// stand apart, their common boxes span all that is between them and every ray
// walks into all of them: the picture stays right and the frame slow, for good.
// 5,000 leaves handed to other places took 31 ms a frame where 7 would do.
//
// Read through TlasStats:
//   * a still scene, and instances that sway about their place: refits alone;
//   * a pool's rows handed to other places: one build, in that very frame, and
//     none after it, set as moved or as placed;
//   * the same rows walking apart: a build now and then, refits between;
//   * they stop: what is left is settled by one build at most.
//
// Run standalone (plain exit-code program) or via CTest. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available, or one without ray queries.

#include "threepp/threepp.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "vulkan_test_util.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 160, kH = 120;
    using vktest::check;
    using vktest::failures;
    using vktest::kSkipCode;

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanTlasDrift_test", kW, kH);
    if (!gpu) return kSkipCode;
    VulkanRenderer& renderer = *gpu.renderer;

    Scene scene;
    auto light = DirectionalLight::create(0xffffff, 2.f);
    light->position.set(4, 8, 6);
    scene.add(light);

    PerspectiveCamera camera(60.f, static_cast<float>(kW) / static_cast<float>(kH), 0.1f, 500.f);
    camera.position.set(0, 20, 40);
    camera.lookAt({0, 0, 0});

    // Still things, and a pool of 2,000 among them.
    constexpr size_t kStill = 4000, kPool = 2000;
    const auto fill = [&](InstancedMesh& im, const std::vector<Vector3>& p, bool placed = false) {
        std::vector<float> m(p.size() * 16);
        for (size_t i = 0; i < p.size(); ++i) {
            Matrix4 one;
            one.makeTranslation(p[i].x, p[i].y, p[i].z);
            std::copy(one.elements.begin(), one.elements.end(), m.begin() + i * 16);
        }
        im.setMatrices(0, p.size(), m.data(), placed);
    };
    const auto places = [](size_t n, float x, unsigned seed) {
        std::mt19937 rng(seed);
        std::vector<Vector3> p;
        for (size_t i = 0; i < n; ++i) {
            const auto u = [&] { return static_cast<float>(rng() % 10000u) * 1e-4f - 0.5f; };
            const float a = u(), b = u(), c = u();
            p.emplace_back(x + 40.f * a, 5.f + 10.f * b, 40.f * c);
        }
        return p;
    };
    auto still = InstancedMesh::create(BoxGeometry::create(0.4f, 0.4f, 0.4f), MeshStandardMaterial::create(), kStill);
    auto pool = InstancedMesh::create(BoxGeometry::create(0.2f, 0.8f, 0.2f), MeshStandardMaterial::create(), kPool);
    fill(*still, places(kStill, 0.f, 1));
    auto p = places(kPool, 0.f, 2);
    fill(*pool, p);
    scene.add(still);
    scene.add(pool);

    struct Count {
        uint64_t builds, refits, drift;
    };
    auto last = renderer.tlasStats();
    const auto since = [&] {
        const auto now = renderer.tlasStats();
        const Count c{now.fullRebuilds - last.fullRebuilds, now.updates - last.updates,
                      now.driftRebuilds - last.driftRebuilds};
        last = now;
        return c;
    };
    const auto say = [](const Count& c) {
        return " (" + std::to_string(c.builds) + " builds, " + std::to_string(c.drift) + " of them for drift, " +
               std::to_string(c.refits) + " refits)";
    };
    const auto frames = [&](int n, const auto& each) {
        for (int k = 0; k < n; ++k) {
            each(k);
            renderer.render(scene, camera);
        }
    };
    const auto nothing = [](int) {};

    frames(5, nothing);
    if (renderer.tlasStats().fullRebuilds == 0) {
        std::printf("no ray queries here: no TLAS to look after\n");
        return kSkipCode;
    }
    since();

    frames(60, nothing);
    auto c = since();
    check(c.builds == 0 && c.refits == 0, "a still scene: neither a build nor a refit" + say(c));

    const auto rest = p;
    frames(60, [&](int k) {
        for (size_t i = 0; i < kPool; ++i) p[i].x = rest[i].x + 0.03f * std::sin(0.2f * float(k) + float(i));
        fill(*pool, p);
    });
    c = since();
    check(c.builds == 0 && c.refits == 60, "swaying about their place: a refit a frame" + say(c));

    for (const bool placed : {false, true}) {
        const std::string how = placed ? " (placed)" : " (moved)";
        p = places(kPool, placed ? 0.f : 80.f, placed ? 4 : 3);
        fill(*pool, p, placed);
        frames(1, nothing);
        c = since();
        check(c.builds == 1 && c.drift == 1, "the pool's rows handed to other places" + how + ": a build that frame" + say(c));
        frames(120, nothing);
        c = since();
        check(c.builds == 0, "...and no more after it" + how + say(c));
    }

    frames(120, [&](int) {
        for (size_t i = 0; i < kPool; ++i) {// each its own way, 5 m/s
            const float a = 2.399963f * float(i);
            p[i].x += std::cos(a) * 5.f / 60.f;
            p[i].z += std::sin(a) * 5.f / 60.f;
        }
        fill(*pool, p);
    });
    c = since();
    check(c.drift >= 3 && c.drift <= 40 && c.builds + c.refits == 120,
          "walking apart: a build now and then, refits between" + say(c));

    frames(600, nothing);
    c = since();
    check(c.builds <= 1, "standing again: what was left is settled once" + say(c));

    std::printf("%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
