// VulkanWakeFade_test: what is left on the water fades by the clock, not by
// the number of steps.
//
// The wake field keeps its foam, air, turbulence, lane and flow in half
// floats, and each step changes them by a little. A store that rounds toward
// zero takes up to a whole half-float step more, and one that rounds to the
// nearest takes nothing at all once the change is under half of one, so the
// foam died too early, or never, the shorter the step: in slow motion, where
// the clock moves a fraction of a frame, and at high frame rates. The shaders
// round at random instead (half_round.glsl), right on average. And what the
// water carries moves by less than the 1/256 of a texel that a sampler can
// tell, so the shaders weigh the four texels themselves.
//
// Two patches of one ocean, the same four seconds at 60, 240 and 960 steps a
// second:
//   * still water: a round patch of foam, air and lane with no flow and no
//     turbulence, so each texel fades on its own and is compared with the
//     lives' own formulas (wake_field.comp, SETTLE);
//   * stirred water: foam and air in a turbulent race. It has no formula; the
//     totals over the patch and how far its foam has come are compared with
//     the run at 60 steps a second.
// And, where the device traces rays, the foam the sea lays round a pile
// (shore_source.comp): it goes by the speed of the water there, the difference
// of two steps over their time, so the surface it keeps from the last step has
// to be exact to far less than the water moves in one.
//
// And the whitecaps (foam_crest.comp), which are kept the same way: a sea's
// foam is turned off and what lies on it is left to fade.
//
// Plain exit-code program, the same shape as the other Vulkan tests here.
// Exits 42 (CTest "Skipped") when no Vulkan GPU is available.

#include "threepp/canvas/Canvas.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <vector>

using namespace threepp;
using vktest::kSkipCode;

namespace {

    constexpr int      kW = 64, kH = 64;
    constexpr uint32_t kRes     = 256;
    constexpr float    kSize    = 64.f;// m: quarter metre texels
    constexpr double   kSeconds = 4.0;

    struct Field {
        std::vector<float> state, velocity;// foam, air, turbulence, lane; flow x, z
    };
    struct Run {
        std::array<Field, 2> laid, left;// [patch], as laid and after kSeconds
        bool ok = true;
    };

    Run runScene(Canvas& canvas, VulkanRenderer& renderer, std::vector<std::shared_ptr<Ocean>>& keep, int rate) {
        Run run;
        Scene scene;
        PerspectiveCamera camera(50.f, float(kW) / kH, 0.5f, 3000.f);
        camera.position.set(0.f, 150.f, 100.f);
        camera.lookAt(Vector3{0.f, 0.f, 0.f});

        Ocean::Options opt;
        opt.windSpeed = 0.2f;
        auto ocean = Ocean::create(opt);
        ocean->wakeField.resolution = kRes;
        ocean->wakeField.patches    = 2;
        scene.add(ocean);
        keep.push_back(ocean);// (alive to the end: the renderer keys its state by the mesh)
        for (int p = 0; p < 2; ++p) {
            ocean->wakePatches[p].centerX = p == 0 ? 0.f : 200.f;
            ocean->wakePatches[p].size    = kSize;
        }

        const auto read = [&](std::array<Field, 2>& out) {
            for (uint32_t p = 0; p < 2; ++p) {
                uint32_t n = 0;
                if (!renderer.readWakeField(*ocean, p, out[p].state, out[p].velocity, n) || n != kRes) run.ok = false;
            }
        };
        const auto frame = [&](double t) {
            renderer.setSimTime(t);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
        };

        // Laid in the first step, which takes no time.
        DisplacedMesh::WakeSource still;
        still.radius = 5.f;
        still.foam = still.aeration = still.lane = 1.f;
        for (const float x : {-18.f, 0.f, 18.f}) {// (a source's foam comes in gulps: nine of them hold some)
            for (const float z : {-18.f, 0.f, 18.f}) {
                still.x0 = still.x1 = x;
                still.z0 = still.z1 = z;
                ocean->addWakeSource(still);
            }
        }
        DisplacedMesh::WakeSource race = still;
        race.x0 = race.x1 = 200.f;
        race.z0 = race.z1 = 0.f;
        race.lane       = 0.f;
        race.turbulence = 0.3f;
        race.vx         = 0.5f;
        ocean->addWakeSource(race);
        frame(10.0);
        read(run.laid);
        ocean->clearWakeSources();
        const int steps = int(kSeconds * rate);
        for (int i = 1; i <= steps; ++i) frame(10.0 + double(i) / rate);
        read(run.left);
        scene.remove(*ocean);
        return run;
    }

    // What is left of a sea's whitecaps 2 s after they are turned off, as a
    // share of what lay there; less than 0 when they are not read.
    double whitecapsLeft(Canvas& canvas, VulkanRenderer& renderer, std::vector<std::shared_ptr<Ocean>>& keep, int rate) {
        Scene scene;
        PerspectiveCamera camera(50.f, float(kW) / kH, 0.5f, 3000.f);
        camera.position.set(0.f, 34.f, 0.1f);
        camera.lookAt(Vector3{0.f, 0.f, 0.f});
        Ocean::Options opt;
        opt.windSpeed = 12.f;// (more, and the wind's lines change how fast the foam goes)
        auto ocean = Ocean::create(opt);
        scene.add(ocean);
        keep.push_back(ocean);
        const auto frame = [&](double t) {
            renderer.setSimTime(t);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
        };
        for (int i = 0; i <= 300; ++i) frame(25.0 + double(i) / 60.0);
        std::vector<float> laid, left;
        uint32_t res = 0;
        float    extent = 0.f;
        if (!renderer.readOceanCrestFoam(*ocean, laid, res, extent)) return -1;
        ocean->params.foamAmount = 0.f;
        for (int i = 1; i <= 2 * rate; ++i) frame(30.0 + double(i) / rate);
        if (!renderer.readOceanCrestFoam(*ocean, left, res, extent)) return -1;
        scene.remove(*ocean);
        double a = 0, b = 0;
        for (size_t k = 0; k < laid.size() && k < left.size(); ++k) {
            if (laid[k] < 0.2f) continue;
            a += laid[k];
            b += left[k];
        }
        return a > 0 ? b / a : -1;
    }

    // The foam round a pile in a sea of 10 m/s (m2, the mean of eight readings
    // over the last two of four seconds), or less than 0 when it is not read.
    double pileFoam(Canvas& canvas, VulkanRenderer& renderer, std::vector<std::shared_ptr<Ocean>>& keep, int rate) {
        Scene scene;
        PerspectiveCamera camera(50.f, float(kW) / kH, 0.5f, 3000.f);
        camera.position.set(0.f, 34.f, 0.1f);
        camera.lookAt(Vector3{0.f, 0.f, 0.f});
        Ocean::Options opt;
        opt.windSpeed = 10.f;
        auto ocean = Ocean::create(opt);
        scene.add(ocean);
        keep.push_back(ocean);
        auto pile = Mesh::create(BoxGeometry::create(8, 60, 8), MeshStandardMaterial::create());
        pile->position.y = -24.f;
        scene.add(pile);
        const auto frame = [&](double t) {
            renderer.setSimTime(t);
            canvas.animateOnce([&] { renderer.render(scene, camera); });
        };
        for (int i = 0; i < 240; ++i) frame(30.0 - double(240 - i) / 60.0);// (the shore's maps are taken and the foam has come)
        double sum = 0;
        int    n = 0;
        for (int i = 0; i <= 4 * rate; ++i) {
            frame(30.0 + double(i) / rate);
            if (i <= 2 * rate || i % (rate / 4) != 0) continue;
            std::vector<float> state, velocity;
            uint32_t res = 0;
            if (!renderer.readWakeField(*ocean, 0, state, velocity, res)) return -1;// (no producer's patch: 0 is the near window)
            for (size_t k = 0; k < state.size(); k += 4) sum += state[k];
            ++n;
        }
        scene.remove(*ocean);
        return sum / n * 0.25 * 0.25;// (kShoreTexel)
    }

    // A texel of still water after kSeconds, from what was laid there.
    double faded(double x, double life, double thinning) {
        constexpr int kSub = 4000;
        const double  h    = kSeconds / kSub;
        for (int i = 0; i < kSub; ++i) x *= std::exp(-h * (thinning + (1.0 - thinning) * std::clamp(x, 0.0, 1.0)) / life);
        return x;
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto gpu = vktest::openHeadlessVulkan("VulkanWakeFade_test", kW, kH);
    if (!gpu) return kSkipCode;
    vktest::pinNativeOutput(*gpu.renderer);

    int failures = 0;
    const auto check = [&](const char* what, double got, double want, double tolerance) {
        const bool ok = std::abs(got - want) <= tolerance;
        std::printf("    %-34s %9.4f   want %9.4f +- %.4f   %s\n", what, got, want, tolerance, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    };
    try {
        std::vector<std::shared_ptr<Ocean>> keep;
        const DisplacedMesh::WakeField lives;// (the defaults, which the scene has)
        double ref[5] = {};
        for (const int rate : {60, 240, 960}) {
            const Run run = runScene(*gpu.canvas, *gpu.renderer, keep, rate);
            std::printf("%d steps a second\n", rate);
            if (!run.ok) {
                std::printf("  FAIL: the field was not read back\n");
                ++failures;
                continue;
            }
            // Still water: the mean over the texels that held a fair amount.
            const double laneLife = lives.laneLife / (1.0 + (0.2 / 5.0) * (0.2 / 5.0));
            const char*  names[2] = {"still water, foam", "still water, air"};
            for (int c = 0; c < 2; ++c) {
                double got = 0, want = 0;
                int    n = 0;
                for (size_t i = 0; i < run.laid[0].state.size(); i += 4) {
                    const double x0 = run.laid[0].state[i + c];
                    if (x0 < 0.3) continue;
                    got += run.left[0].state[i + c];
                    want += c == 0 ? faded(x0, lives.foamLife, lives.foamThinning) : faded(x0, lives.aerationLife, 2.0);
                    ++n;
                }
                if (n < 500) ++failures;
                check(names[c], got / std::max(n, 1), want / std::max(n, 1), 0.015 * want / std::max(n, 1));
            }
            {
                double got = 0, want = 0;
                int    n = 0;
                for (size_t i = 0; i < run.laid[0].state.size(); i += 4) {
                    const double x0 = run.laid[0].state[i + 3];
                    if (x0 < 0.3) continue;
                    got += run.left[0].state[i + 3];
                    want += x0 - kSeconds / laneLife;
                    ++n;
                }
                check("still water, lane", got / std::max(n, 1), want / std::max(n, 1), 0.004);
            }
            // Stirred water: foam, air and flow over the patch, and the foam's way.
            // (The sum of the foam's squares falls when it is smeared.)
            double sum[4] = {}, way = 0, from = 0, laid = 0;
            const auto& a = run.laid[1];
            const auto& b = run.left[1];
            for (size_t i = 0; i < b.state.size() / 4; ++i) {
                const double x = (double(i % kRes) + 0.5) * kSize / kRes;
                sum[0] += b.state[4 * i];
                sum[1] += b.state[4 * i + 1];
                sum[2] += b.velocity[2 * i];
                sum[3] += double(b.state[4 * i]) * b.state[4 * i];
                way += x * b.state[4 * i];
                laid += a.state[4 * i];
                from += x * a.state[4 * i];
            }
            way = way / std::max(sum[0], 1e-9) - from / std::max(laid, 1e-9);
            const double area = double(kSize) * kSize / (double(kRes) * kRes);
            const double got[5] = {sum[0] * area, sum[1] * area, sum[2] * area, way, sum[3] * area};
            if (rate == 60) std::copy(std::begin(got), std::end(got), std::begin(ref));
            const char* what[5] = {"stirred water, foam (m2)", "stirred water, air (m2)", "stirred water, flow (m3/s)",
                                   "stirred water, foam's way (m)", "stirred water, foam squared"};
            for (int k = 0; k < 5; ++k) check(what[k], got[k], ref[k], 0.03 * std::abs(ref[k]));
        }
        for (const int rate : {60, 240, 960}) {
            std::printf("whitecaps turned off, %d steps a second\n", rate);
            const double want = std::exp(-2.0 / 2.5);// (kOceanCrestFoamTau)
            check("share left after 2 s", whitecapsLeft(*gpu.canvas, *gpu.renderer, keep, rate), want, 0.01 * want);
        }
        if (gpu.renderer->rayTracingSupported()) {
            double at60 = 0;
            for (const int rate : {60, 240, 960}) {
                const double foam = pileFoam(*gpu.canvas, *gpu.renderer, keep, rate);
                if (rate == 60) at60 = foam;
                std::printf("a pile in the sea, %d steps a second\n", rate);
                check("foam round it (m2)", foam, at60, 0.05 * at60);
                if (!(foam > 1.0)) {
                    std::printf("    FAIL: the sea lays no foam there\n");
                    ++failures;
                }
            }
        }
    } catch (const std::exception& e) {
        std::printf("  FAIL: the renderer threw: %s\n", e.what());
        ++failures;
    }

    std::printf("wake fade: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
