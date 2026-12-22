// VulkanSensorRealism_test — analytic checks for the camera-realism stages of
// the Vulkan sensor pass: vignetting, lateral chromatic aberration and rolling
// shutter (VulkanRenderer::setVignetting / setChromaticAberration /
// setRollingShutter, sensor_image.comp).
//
// Each effect has a closed form, so each is checked against it rather than
// against a golden image:
//
//   * vignetting: a uniform field divided by the same field unvignetted is
//     V = cos^4(theta) (natural) and 1 - m * smoothstep(r, 1, rho)
//     (mechanical), with theta from the reported intrinsics;
//   * chromatic aberration: a small disc at radius r from the principal point
//     moves to r(1 + red) in red and r(1 + blue) in blue, and green does not
//     change by a single bit;
//   * rolling shutter: a bar moving delta pixels per frame leans by
//     delta * readout / (H - 1) pixels per row, in the direction of motion
//     for the rows read later (that sign is the physics: a row read later sees
//     the object further along), the middle row is the rendered instant, and
//     the instance-id AOV leans with it.
//
// And all three must leave the default image byte-identical while off.
//
// The unjittered raster (MSAA, no upscaler, fixed exposure) is used
// throughout, so the same frame twice is the same bytes. Run standalone or via
// CTest; exits 42 (CTest "Skipped") without a Vulkan GPU. An optional first
// argument names a directory to write the frames into (PPM), for looking at.

#include "threepp/threepp.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace threepp;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 320, kH = 240;// 4:3

    using vktest::check;
    using vktest::failures;
    using Pixels = std::vector<unsigned char>;

    std::filesystem::path gDumpDir;

    void dump(const Pixels& px, const char* name) {
        if (gDumpDir.empty() || px.size() < static_cast<size_t>(kW) * kH * 3) return;
        vktest::writePpm(gDumpDir / (std::string(name) + ".ppm"), px, kW, kH);
    }

    void checkNear(double got, double want, double tol, const std::string& what) {
        const bool ok = std::abs(got - want) <= tol;
        std::printf("  %s %s (got %.4f, want %.4f, tol %.4f)\n", ok ? "[ ok ]" : "[FAIL]", what.c_str(), got,
                    want, tol);
        if (!ok) ++failures;
    }

    // "n bytes differ, by at most m": what an identity check failed by.
    std::string diffStats(const Pixels& a, const Pixels& b, int stride = 1, int offset = 0) {
        if (a.size() != b.size()) return "sizes differ";
        size_t n = 0;
        int    worst = 0;
        for (size_t i = offset; i < a.size(); i += stride) {
            const int d = std::abs(int(a[i]) - int(b[i]));
            n += d != 0;
            worst = std::max(worst, d);
        }
        return std::to_string(n) + " bytes differ, by at most " + std::to_string(worst);
    }

    double lin(const Pixels& px, int x, int y, int ch) {
        return vktest::srgbByteToLinear(px[(static_cast<size_t>(y) * kW + x) * 3 + ch]);
    }

    std::shared_ptr<MeshStandardMaterial> emissive(float level) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(0.f, 0.f, 0.f);// MeshBasic is lit here: black albedo + emissive is flat
        m->emissive = Color(level, level, level);
        m->emissiveIntensity = 1.f;
        m->roughness = 1.f;
        m->metalness = 0.f;
        return m;
    }

}// namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 1) {
        gDumpDir = argv[1];
        std::filesystem::create_directories(gDumpDir);
    }

    auto gpu = vktest::openHeadlessVulkan("VulkanSensorRealism_test", kW, kH);
    if (!gpu) return kSkipCode;
    VulkanRenderer& renderer = *gpu.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setGbufferMsaa(2);// > 1 without an upscaler: the jitter is gated off

    // About 70 degrees across a 4:3 frame.
    const float hfov = 70.f * 3.14159265f / 180.f;
    const float vfov = 2.f * std::atan(std::tan(hfov * 0.5f) * kH / kW) * 180.f / 3.14159265f;
    PerspectiveCamera camera(vfov, static_cast<float>(kW) / kH, 0.1f, 100.f);

    Scene scene;
    scene.background = Color(0.f, 0.f, 0.f);

    // render() + readRGBPixels() a few times: the readback is only steady
    // once the render/readback cadence is (VulkanCameraModel_test).
    auto grab = [&](int frames = 8) {
        Pixels px;
        for (int i = 0; i < frames; ++i) {
            // The last frame from a fresh temporal history, so frames that
            // are compared byte for byte do not carry different histories.
            if (i == frames - 1) renderer.resetTemporalHistory();
            renderer.render(scene, camera);
            px = renderer.readRGBPixels();
        }
        return px;
    };

    renderer.render(scene, camera);
    const auto K = renderer.cameraIntrinsics();
    std::printf("intrinsics: fx=%.2f fy=%.2f cx=%.2f cy=%.2f\n", K.fx, K.fy, K.cx, K.cy);
    // cameraIntrinsics() centres pixel i on i (OpenCV). Every position below is
    // a continuous coordinate in which pixel i spans [i, i + 1] and is centred on
    // i + 0.5 (the interpolated edges, the centroids, the pixel centres the
    // vignette laws are evaluated at), whose origin is half a pixel up-left:
    // cxE, cyE are the same principal point in those.
    const float cxE = K.cx + 0.5f, cyE = K.cy + 0.5f;

    // ── Off is off ──────────────────────────────────────────────────────────
    std::printf("default off:\n");
    {
        auto ball = Mesh::create(SphereGeometry::create(0.6f, 32, 16), emissive(0.6f));
        ball->position.set(0.4f, -0.2f, -4.f);
        scene.add(ball);
        scene.background = Color(0.2f, 0.25f, 0.3f);
        const auto untouched = grab(12);
        check(untouched.size() == static_cast<size_t>(kW) * kH * 3, "readback");
        {
            const auto again = grab();
            check(again == untouched, "baseline: the unjittered frame is frame-invariant (" +
                                              diffStats(again, untouched) + ")");
        }

        // Disabled with non-default values: still off.
        renderer.setVignetting({false, 0.3f, 0.7f, 0.2f});
        renderer.setChromaticAberration({false, 0.01f, -0.01f});
        renderer.setRollingShutter({false, 0.5f});
        renderer.setLensSoftness({false, 0.002f});
        {
            const auto off = grab();
            check(off == untouched, "all four disabled (non-default values) -> byte-identical (" +
                                            diffStats(off, untouched) + ")");
        }

        // On, then off again: back to the same bytes.
        // Each effect on its own changes the frame. The rolling shutter needs
        // motion: the ball slides 12 px a frame for it, compared against the
        // same slide without one.
        renderer.setVignetting({true, 1.f, 0.3f, 0.4f});
        check(grab() != untouched, "vignetting alone -> the frame changes");
        renderer.setVignetting({});
        renderer.setChromaticAberration({true, 0.01f, -0.01f});
        check(grab() != untouched, "chromatic aberration alone -> the frame changes");
        renderer.setChromaticAberration({});
        auto grabSliding = [&] {
            Pixels px;
            for (int k = 0; k < 8; ++k) {
                ball->position.set(0.4f + (static_cast<float>(k) - 7.f) * 12.f * 4.f / K.fx, -0.2f, -4.f);
                if (k == 7) renderer.resetTemporalHistory();
                renderer.render(scene, camera);
                px = renderer.readRGBPixels();
            }
            return px;
        };
        const auto slidingOff = grabSliding();
        renderer.setRollingShutter({true, 1.f});
        const auto slidingOn = grabSliding();
        check(slidingOn != slidingOff, "rolling shutter alone (moving ball) -> the frame changes (" +
                                               diffStats(slidingOn, slidingOff) + ")");
        renderer.setRollingShutter({});
        ball->position.set(0.4f, -0.2f, -4.f);
        // All three at once, then all off again: back to the same bytes.
        renderer.setVignetting({true, 1.f, 0.3f, 0.4f});
        renderer.setChromaticAberration({true, 0.01f, -0.01f});
        renderer.setRollingShutter({true, 1.f});
        check(grab() != untouched, "all three enabled -> the frame changes");
        renderer.setVignetting({});
        renderer.setChromaticAberration({});
        renderer.setRollingShutter({});
        {
            const auto off = grab();
            check(off == untouched, "disabled again -> byte-identical to the untouched frame (" +
                                            diffStats(off, untouched) + ")");
        }
        scene.remove(*ball);
    }

    // ── Vignetting ──────────────────────────────────────────────────────────
    // A uniform field (the background) divided, pixel by pixel, by the same
    // frame without vignetting: the ratio in linear light IS V.
    std::printf("vignetting:\n");
    {
        scene.background = Color(0.7f, 0.7f, 0.7f);
        const auto ref = grab(12);
        std::printf("  reference level at the centre: %d/255\n", ref[(static_cast<size_t>(kH / 2) * kW + kW / 2) * 3 + 1]);

        auto ratioAt = [&](const Pixels& img, int x, int y) {
            // 3x3 average, green channel, linear light.
            double a = 0, b = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = std::clamp(x + dx, 0, kW - 1), yy = std::clamp(y + dy, 0, kH - 1);
                    a += lin(img, xx, yy, 1);
                    b += lin(ref, xx, yy, 1);
                }
            return a / b;
        };
        auto expectAt = [&](int x, int y, auto&& law) {
            double s = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = std::clamp(x + dx, 0, kW - 1), yy = std::clamp(y + dy, 0, kH - 1);
                    s += law(xx + 0.5, yy + 0.5);
                }
            return s / 9.0;
        };
        auto cos4 = [&](double x, double y) {
            const double tx = (x - cxE) / K.fx, ty = (y - cyE) / K.fy;
            const double c2 = 1.0 / (1.0 + tx * tx + ty * ty);
            return c2 * c2;
        };
        const double farCorner = std::hypot(std::max<double>(cxE, kW - cxE), std::max<double>(cyE, kH - cyE));
        auto rhoOf = [&](double x, double y) { return std::hypot(x - cxE, y - cyE) / farCorner; };

        // Natural: cos^4.
        renderer.setVignetting({true, 1.f, 0.f, 0.5f});
        const auto nat = grab();
        dump(ref, "vignette_ref");
        dump(nat, "vignette_natural");
        checkNear(ratioAt(nat, kW / 2, kH / 2), expectAt(kW / 2, kH / 2, cos4), 0.02, "natural: V(centre) = cos^4 ~ 1");
        checkNear(ratioAt(nat, 1, 1) / expectAt(1, 1, cos4), 1.0, 0.02, "natural: V(corner) / cos^4(theta_corner)");
        std::printf("    corner cos^4(theta) = %.4f\n", expectAt(1, 1, cos4));
        checkNear(ratioAt(nat, kW - 2, kH - 2) / expectAt(kW - 2, kH - 2, cos4), 1.0, 0.02,
                  "natural: V(opposite corner) / cos^4");
        checkNear(ratioAt(nat, kW - 2, kH / 2) / expectAt(kW - 2, kH / 2, cos4), 1.0, 0.02,
                  "natural: V(right edge midpoint) / cos^4");
        checkNear(ratioAt(nat, kW / 2, 1) / expectAt(kW / 2, 1, cos4), 1.0, 0.02,
                  "natural: V(top edge midpoint) / cos^4");

        // Mechanical only.
        constexpr float kMech = 0.5f, kRad = 0.5f;
        renderer.setVignetting({true, 0.f, kMech, kRad});
        const auto mech = grab();
        dump(mech, "vignette_mechanical");
        auto mechLaw = [&](double x, double y) {
            const double r = rhoOf(x, y);
            const double t = std::clamp((r - kRad) / (1.0 - kRad), 0.0, 1.0);
            return 1.0 - kMech * t * t * (3.0 - 2.0 * t);
        };
        int insideOff = 0;
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) {
                if (rhoOf(x + 0.5, y + 0.5) >= kRad) continue;
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t i = (static_cast<size_t>(y) * kW + x) * 3 + ch;
                    if (mech[i] != ref[i]) ++insideOff;
                }
            }
        check(insideOff == 0, "mechanical: exactly 1 inside the radius (" + std::to_string(insideOff) +
                                      " channel bytes differ)");
        // Monotone non-increasing along the diagonal (to 8-bit quantisation).
        bool monotone = true;
        double prev = 2.0;
        for (int i = 0; i <= 100; ++i) {
            const int x = std::clamp(static_cast<int>(std::lround(cxE + (0.5 - cxE) * i / 100.0)), 0, kW - 1);
            const int y = std::clamp(static_cast<int>(std::lround(cyE + (0.5 - cyE) * i / 100.0)), 0, kH - 1);
            const double r = lin(mech, x, y, 1) / lin(ref, x, y, 1);
            if (r > prev + 0.01) monotone = false;
            prev = std::min(prev, r);
        }
        check(monotone, "mechanical: monotone non-increasing from the centre to the corner");
        checkNear(ratioAt(mech, 0, 0) / expectAt(0, 0, mechLaw), 1.0, 0.02,
                  "mechanical: V(corner) / (1 - m * smoothstep(r, 1, rho))");
        std::printf("    corner law = %.4f (1 - mechanical = %.2f at rho = 1)\n", expectAt(0, 0, mechLaw), 1.0 - kMech);

        renderer.setVignetting({});
    }

    // ── Lateral chromatic aberration ────────────────────────────────────────
    std::printf("chromatic aberration:\n");
    {
        scene.background = Color(0.f, 0.f, 0.f);
        constexpr float kD = 5.f;
        const float pxR = 4.f * kD / K.fx;// ~4 px disc radius
        struct Target {
            float u, v;
        };
        const std::vector<Target> targets = {
                {cxE + 120.f, cyE}, {cxE, cyE - 90.f}, {cxE - 100.f, cyE + 70.f}, {cxE + 60.f, cyE + 60.f}};
        std::vector<std::shared_ptr<Mesh>> discs;
        for (const auto& t : targets) {
            auto m = Mesh::create(SphereGeometry::create(pxR, 24, 12), emissive(0.8f));
            m->position.set((t.u - cxE) / K.fx * kD, -(t.v - cyE) / K.fy * kD, -kD);
            scene.add(m);
            discs.push_back(m);
        }
        const auto ref = grab(12);

        constexpr float kRed = 0.01f, kBlue = -0.012f;
        renderer.setChromaticAberration({true, kRed, kBlue});
        const auto ca = grab();
        dump(ref, "ca_ref");
        dump(ca, "ca_on");

        // Intensity centroid of one channel in a window, in continuous pixel
        // coordinates (pixel i spans [i, i + 1]).
        auto centroid = [&](const Pixels& img, int ch, float u, float v, double& cx, double& cy) {
            double s = 0, sx = 0, sy = 0;
            for (int y = static_cast<int>(v) - 12; y <= static_cast<int>(v) + 12; ++y)
                for (int x = static_cast<int>(u) - 12; x <= static_cast<int>(u) + 12; ++x) {
                    if (x < 0 || y < 0 || x >= kW || y >= kH) continue;
                    const double w = img[(static_cast<size_t>(y) * kW + x) * 3 + ch];
                    s += w;
                    sx += w * (x + 0.5);
                    sy += w * (y + 0.5);
                }
            cx = s > 0 ? sx / s : 0;
            cy = s > 0 ? sy / s : 0;
            return s > 0;
        };
        for (const auto& t : targets) {
            double rx, ry, ax, ay;
            char what[160];
            for (const auto& [ch, k, name] : {std::tuple<int, float, const char*>{0, kRed, "red"},
                                              std::tuple<int, float, const char*>{2, kBlue, "blue"}}) {
                const bool ok = centroid(ref, ch, t.u, t.v, rx, ry) && centroid(ca, ch, t.u, t.v, ax, ay);
                const double r0 = std::hypot(rx - cxE, ry - cyE);
                const double r1 = std::hypot(ax - cxE, ay - cyE);
                std::snprintf(what, sizeof what, "disc at r = %.1f px: %s radius = r(1 %+.3f) = %.2f px", r0, name, k,
                              r0 * (1.0 + k));
                check(ok, "disc found");
                checkNear(r1, r0 * (1.0 + k), 0.25, what);
            }
        }
        bool greenSame = ref.size() == ca.size();
        for (size_t i = 1; greenSame && i < ref.size(); i += 3) greenSame = ref[i] == ca[i];
        check(greenSame, "green is bit-identical to the no-CA frame (" + diffStats(ref, ca, 3, 1) + ")");
        {
            const auto again = grab();
            std::printf("    (CA frame vs itself a few frames later, green: %s)\n", diffStats(again, ca, 3, 1).c_str());
        }

        renderer.setChromaticAberration({});
        for (auto& m : discs) scene.remove(*m);
    }

    // ── Lens softness ───────────────────────────────────────────────────────
    // A straight edge's profile across it, differentiated, is the point spread
    // seen from the side: its variance grows by sigma^2 (in px^2) over the sharp
    // frame's own, in linear light. A flat field stays as it was.
    std::printf("lens softness:\n");
    {
        constexpr float kD = 5.f;
        auto slab = Mesh::create(BoxGeometry::create(kD, 6.f * kD, 0.02f), emissive(0.8f));
        slab->position.set(-0.5f * kD, 0.f, -kD);// its right edge down the middle of the frame
        scene.background = Color(0.05f, 0.05f, 0.05f);
        scene.add(slab);
        const auto sharp = grab(12);
        auto spread = [&](const Pixels& img) {
            double m = 0, mx = 0, mxx = 0;
            for (int y = kH / 2 - 20; y < kH / 2 + 20; ++y)
                for (int x = kW / 2 - 12; x < kW / 2 + 12; ++x) {
                    const double w = lin(img, x, y, 1) - lin(img, x + 1, y, 1), u = x - kW / 2;
                    m += w;
                    mx += w * u;
                    mxx += w * u * u;
                }
            return mxx / m - (mx / m) * (mx / m);
        };
        const double before = spread(sharp);
        for (const float sigma : {0.002f, 0.003f}) {
            renderer.setLensSoftness({true, sigma});
            const auto soft = grab();
            dump(soft, sigma < 0.0025f ? "soft_2" : "soft_3");
            const double px = sigma * kH;
            char what[96];
            std::snprintf(what, sizeof what, "sigma %.3f of the height: an edge's variance grows by (%.2f px)^2", sigma, px);
            checkNear(spread(soft) - before, px * px, 0.06, what);
            bool flat = true;
            for (int y = 40; y < kH - 40; ++y) flat = flat && std::abs(lin(soft, 40, y, 1) - lin(sharp, 40, y, 1)) < 0.01;
            check(flat, "a flat field keeps its level");
        }
        // Past the limit it stays at the limit; a value that is not a number leaves it alone.
        renderer.setLensSoftness({true, 1.f});
        checkNear(renderer.lensSoftness().sigma, 0.003, 1e-6, "sigma is held at 0.003");
        renderer.setLensSoftness({true, std::nanf("")});
        checkNear(renderer.lensSoftness().sigma, 0.003, 1e-6, "NaN leaves sigma as it was");
        renderer.setLensSoftness({});
        const auto again = grab();
        check(again == sharp, "off again -> byte-identical (" + diffStats(again, sharp) + ")");
        scene.remove(*slab);
    }

    // ── Rolling shutter ─────────────────────────────────────────────────────
    std::printf("rolling shutter:\n");
    {
        scene.background = Color(0.f, 0.f, 0.f);
        constexpr float kD = 5.f;
        constexpr float kDelta = 16.f;// pixels per frame
        constexpr float kBarPx = 28.f;// bar width in pixels
        // Pixel sizes at the bar's FRONT face, so its edges land on pixel
        // boundaries and no edge pixel is half covered at rest.
        constexpr float kDepth = 0.02f;
        const float pxToWorld = (kD - 0.5f * kDepth) / K.fx;
        auto bar = Mesh::create(BoxGeometry::create(kBarPx * pxToWorld, 3.f * kD, kDepth), emissive(0.8f));
        scene.add(bar);
        renderer.setObjectInstanceId(*bar, 91u);

        // Frame k puts the bar's centre at x0 + k * delta pixels: the motion
        // G-buffer then holds exactly delta for its pixels.
        auto run = [&](int frames, std::vector<VulkanRenderer::AOVReadback>* aovs) {
            Pixels px;
            const float x0 = cxE - 90.f;
            for (int k = 0; k < frames; ++k) {
                const float u = x0 + static_cast<float>(k) * kDelta;
                bar->position.set((u - cxE) * pxToWorld, 0.f, -kD);
                // The last frame without the TAA's history: at 16 px a frame
                // the history leaves fading copies of the bar behind it, which
                // is the resolve's business, not the sensor's.
                if (k == frames - 1) renderer.resetTemporalHistory();
                renderer.render(scene, camera);
                px = renderer.readRGBPixels();
                if (aovs && k == frames - 1)
                    (void) renderer.readGBufferAOVs({VulkanRenderer::GBufferAOV::Ids}, *aovs);
            }
            return px;
        };
        constexpr int kFrames = 10;
        // Left and right edges per row: 50% crossings of the bar's level.
        auto edges = [&](const Pixels& img, int y, double& left, double& right) {
            double peak = 0;
            for (int x = 0; x < kW; ++x) peak = std::max(peak, lin(img, x, y, 1));
            if (peak <= 0) return false;
            const double half = 0.5 * peak;
            left = right = -1;
            for (int x = 1; x < kW; ++x) {
                const double a = lin(img, x - 1, y, 1), b = lin(img, x, y, 1);
                if (left < 0 && a < half && b >= half) left = x - 0.5 + (half - a) / (b - a);
                if (a >= half && b < half) right = x - 0.5 + (a - half) / (a - b);
            }
            return left >= 0 && right >= 0;
        };
        auto fitSlope = [&](const Pixels& img, bool useLeft, double& slope) {
            double sx = 0, sy = 0, sxx = 0, sxy = 0;
            int n = 0;
            for (int y = 8; y < kH - 8; ++y) {
                double l, r;
                if (!edges(img, y, l, r)) continue;
                const double e = useLeft ? l : r;
                sx += y;
                sy += e;
                sxx += double(y) * y;
                sxy += y * e;
                ++n;
            }
            if (n < 10) return false;
            slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
            return true;
        };

        const auto still = run(kFrames, nullptr);
        dump(still, "rs_off");
        {
            double l, r;
            const bool ok = edges(still, kH / 2, l, r);
            const double want = cxE - 90.f + (kFrames - 1) * kDelta;
            checkNear(ok ? 0.5 * (l + r) : -1, want, 1.0, "no rolling shutter: the bar sits where it was rendered");
            double s = 1;
            check(fitSlope(still, true, s) && std::abs(s) < 0.005, "no rolling shutter: the bar is upright");
        }

        renderer.setRollingShutter({true, 0.f});
        check(run(kFrames, nullptr) == still, "readout 0 -> byte-identical to no rolling shutter");

        for (const float readout : {1.f, 0.5f}) {
            renderer.setRollingShutter({true, readout});
            std::vector<VulkanRenderer::AOVReadback> aovs;
            const auto rs = run(kFrames, &aovs);
            dump(rs, readout == 1.f ? "rs_readout1" : "rs_readout05");
            const double want = kDelta * readout / (kH - 1);
            char what[160];
            for (const bool left : {true, false}) {
                double s = 0;
                const bool ok = fitSlope(rs, left, s);
                std::snprintf(what, sizeof what, "readout %.1f: %s edge leans %.4f px/row, want +%.4f (10%%)", readout,
                              left ? "trailing" : "leading", s, want);
                check(ok && std::abs(s - want) <= 0.1 * want, what);
            }
            double l0, r0, l1, r1;
            const bool mid = edges(still, kH / 2, l0, r0) && edges(rs, kH / 2, l1, r1);
            std::snprintf(what, sizeof what, "readout %.1f: middle row within 0.5 px of the rendered instant (%.2f, %.2f)",
                          readout, mid ? l1 - l0 : 99.0, mid ? r1 - r0 : 99.0);
            check(mid && std::abs(l1 - l0) <= 0.5 && std::abs(r1 - r0) <= 0.5, what);

            // The labels lean with the colour, row by row.
            const VulkanRenderer::AOVReadback* ids = nullptr;
            for (const auto& a : aovs)
                if (a.aov == VulkanRenderer::GBufferAOV::Ids) ids = &a;
            check(ids && ids->width == kW && ids->height == kH, "ids AOV at the render extent");
            if (ids && ids->width == kW && ids->height == kH) {
                const auto* id32 = reinterpret_cast<const uint32_t*>(ids->data.data());
                // Continuous coordinates: the ids span [idL, idR + 1), the
                // colour's edges are its 50% crossings (an edge pixel the
                // bar half covers is half bright and fully labelled).
                double worst = 0;
                int    rows  = 0;
                for (int y = 0; y < kH; ++y) {
                    int idL = -1, idR = -1;
                    for (int x = 0; x < kW; ++x) {
                        if (id32[(static_cast<size_t>(y) * kW + x) * 4 + 1] == 91u) {
                            if (idL < 0) idL = x;
                            idR = x;
                        }
                    }
                    double cl, cr;
                    if (idL < 0 || !edges(rs, y, cl, cr)) {
                        worst = 99;
                        continue;
                    }
                    const double d = std::max(std::abs(idL - cl), std::abs(idR + 1 - cr));
                    if (d > 1.0)
                        std::printf("    row %d: ids [%d, %d), colour [%.2f, %.2f)\n", y, idL, idR + 1, cl, cr);
                    worst = std::max(worst, d);
                    ++rows;
                }
                std::snprintf(what, sizeof what,
                              "readout %.1f: instance-id edges match the colour edges on every row (worst %.2f px over %d rows)",
                              readout, worst, rows);
                check(worst <= 1.0 && rows == kH, what);
            }
        }

        // ── Vertical motion: the y sign ─────────────────────────────────────
        // A wide horizontal bar T px thick moving DOWN v px a frame. Its top
        // edge appears at y_t = y_c + v * tau(y_t), tau(y) = (y/(H-1) - 0.5) *
        // readout, so the thickness scales by 1 / (1 - v*readout/(H-1)); moving
        // UP, by 1 / (1 + v*readout/(H-1)). A flipped y would swap the two.
        {
            bar->position.set(1000.f, 0.f, -kD);// out of the way
            // T = 80: the gather decides on the NEAREST motion texel, so each
            // edge lands on the pixel grid (up to half a pixel off the
            // continuous answer, which the ids AOV shares); about 1 px over
            // the two edges, under 1.5 % of 80 px and not of 40.
            constexpr float kT = 80.f, kV = 16.f;
            const float pyToWorld = (kD - 0.5f * kDepth) / K.fy;
            auto hbar = Mesh::create(BoxGeometry::create(3.f * kD, kT * pyToWorld, kDepth), emissive(0.8f));
            scene.add(hbar);
            renderer.setObjectInstanceId(*hbar, 92u);
            // The last frame has the bar's centre at the principal point (its
            // edges on pixel rows 80 and 160); earlier ones step by v.
            auto runV = [&](float dir, std::vector<VulkanRenderer::AOVReadback>* aovs) {
                Pixels px;
                for (int k = 0; k < kFrames; ++k) {
                    const float v = cyE + dir * kV * static_cast<float>(k - (kFrames - 1));
                    hbar->position.set(0.f, -(v - cyE) * pyToWorld, -kD);
                    if (k == kFrames - 1) renderer.resetTemporalHistory();
                    renderer.render(scene, camera);
                    px = renderer.readRGBPixels();
                    if (aovs && k == kFrames - 1)
                        (void) renderer.readGBufferAOVs({VulkanRenderer::GBufferAOV::Ids}, *aovs);
                }
                return px;
            };
            // 50% crossings down one column, continuous coordinates.
            auto colEdges = [&](const Pixels& img, int x, double& top, double& bottom) {
                double peak = 0;
                for (int y = 0; y < kH; ++y) peak = std::max(peak, lin(img, x, y, 1));
                if (peak <= 0) return false;
                const double half = 0.5 * peak;
                top = bottom = -1;
                for (int y = 1; y < kH; ++y) {
                    const double a = lin(img, x, y - 1, 1), b = lin(img, x, y, 1);
                    if (top < 0 && a < half && b >= half) top = y - 0.5 + (half - a) / (b - a);
                    if (a >= half && b < half) bottom = y - 0.5 + (a - half) / (a - b);
                }
                return top >= 0 && bottom >= 0;
            };
            const int xc = static_cast<int>(cxE);
            renderer.setRollingShutter({});
            const auto stillV = runV(1.f, nullptr);
            double t0 = 0, b0 = 0;
            const bool okStill = colEdges(stillV, xc, t0, b0);
            checkNear(okStill ? b0 - t0 : -1, kT, 0.5, "vertical: no rolling shutter, the bar is T px thick");

            renderer.setRollingShutter({true, 1.f});
            for (const float dir : {1.f, -1.f}) {
                std::vector<VulkanRenderer::AOVReadback> aovs;
                const auto img = runV(dir, &aovs);
                dump(img, dir > 0 ? "rs_vertical_down" : "rs_vertical_up");
                double t1 = 0, b1 = 0;
                const bool ok = okStill && colEdges(img, xc, t1, b1);
                const double want = 1.0 / (1.0 - dir * kV * 1.0 / (kH - 1));
                const double got  = ok ? (b1 - t1) / (b0 - t0) : -1;
                char what[200];
                std::snprintf(what, sizeof what,
                              "vertical, moving %s: thickness %.2f px, ratio %.4f, want 1/(1 %s v/(H-1)) = %.4f (1.5%%)",
                              dir > 0 ? "down" : "up", ok ? b1 - t1 : -1.0, got, dir > 0 ? "-" : "+", want);
                check(ok && std::abs(got / want - 1.0) <= 0.015, what);

                const VulkanRenderer::AOVReadback* ids = nullptr;
                for (const auto& a : aovs)
                    if (a.aov == VulkanRenderer::GBufferAOV::Ids) ids = &a;
                if (!ids || ids->width != kW || ids->height != kH) {
                    check(false, "vertical: ids AOV at the render extent");
                    continue;
                }
                const auto* id32 = reinterpret_cast<const uint32_t*>(ids->data.data());
                double worst = 0;
                int    cols  = 0;
                for (int x = 0; x < kW; ++x) {
                    int idT = -1, idB = -1;
                    for (int y = 0; y < kH; ++y)
                        if (id32[(static_cast<size_t>(y) * kW + x) * 4 + 1] == 92u) {
                            if (idT < 0) idT = y;
                            idB = y;
                        }
                    double ct, cb;
                    if (idT < 0 || !colEdges(img, x, ct, cb)) {
                        worst = 99;
                        continue;
                    }
                    worst = std::max({worst, std::abs(idT - ct), std::abs(idB + 1 - cb)});
                    ++cols;
                }
                std::snprintf(what, sizeof what,
                              "vertical, moving %s: instance-id edges match the colour edges in every column (worst %.2f px over %d columns)",
                              dir > 0 ? "down" : "up", worst, cols);
                check(worst <= 1.0 && cols == kW, what);
            }
            renderer.setRollingShutter({});
            scene.remove(*hbar);
        }

        // A spinning propeller: only has to stay sane.
        {
            scene.remove(*bar);
            auto prop = Mesh::create(BoxGeometry::create(3.f, 0.12f, 0.05f), emissive(0.8f));
            prop->position.set(0.f, 0.f, -kD);
            scene.add(prop);
            renderer.setRollingShutter({true, 1.f});
            Pixels px;
            for (int k = 0; k < 12; ++k) {
                prop->rotation.z = 0.35f * static_cast<float>(k);
                renderer.render(scene, camera);
                px = renderer.readRGBPixels();
            }
            dump(px, "rs_propeller");
            std::vector<VulkanRenderer::AOVReadback> aovs;
            const bool got = renderer.readGBufferAOVs({VulkanRenderer::GBufferAOV::Ids, VulkanRenderer::GBufferAOV::Depth}, aovs);
            int lit = 0;
            for (size_t i = 1; i < px.size(); i += 3) lit += px[i] > 60;
            bool finite = got && aovs.size() == 2;
            for (const auto& a : aovs)
                if (a.aov == VulkanRenderer::GBufferAOV::Depth)
                    for (size_t i = 0; i + 4 <= a.data.size(); i += 4) {
                        float d;
                        std::memcpy(&d, a.data.data() + i, 4);
                        finite = finite && std::isfinite(d);
                    }
            check(px.size() == static_cast<size_t>(kW) * kH * 3 && lit > 100 && finite,
                  "spinning propeller: a frame, the propeller in it (" + std::to_string(lit) +
                          " px), finite AOVs");
            scene.remove(*prop);
        }
        renderer.setRollingShutter({});
    }

    std::printf(failures == 0 ? "\nOK\n" : "\n%d CHECK(S) FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
