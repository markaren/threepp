// SensorStageParity_test — the image-space camera model gives the same image on
// GL as on Vulkan.
//
// GLRenderer's sensor stage is a port of the Vulkan sensor pass (same structs and
// setter rules in cameras/SensorModel.hpp, same intrinsics formula, the same
// shader maths), so one scene with one camera and one set of lens, vignette,
// chromatic-aberration and noise settings must come out the same on both:
//
//   * emissive balls on chosen pixels, through a Brown-Conrady lens with
//     overscan, vignetting and chromatic aberration: every ball's green, red
//     and blue centroid within 0.2 px across the backends;
//   * a flat field's vignette ratio (vignetted / clean, linear light) within
//     1.5 % at the centre, the corners and the edge midpoints;
//   * sensor noise on a flat field: each backend's mean within one level of its
//     clean frame, and the standard deviations, in electrons, within 10 % of
//     each other once normalised by each frame's own signal;
//   * a fisheye (the side-view rig, LensRig.hpp) on a 110 degree camera: balls
//     inside the primary and beyond 90 degrees off axis within 0.3 px across
//     the backends, and a uniform field (an inside-out sphere, ACES on) equal
//     to each backend's plain frame everywhere to within one level.
//
// Both backends in one process: the Vulkan canvas first (SensorBackendParity_test
// explains why). Plain exit-code program; exits 42 without a Vulkan GPU. The
// noise is compared statistically, not bit for bit: a headless Vulkan render()
// forms several frames per call (each advancing the noise sequence) and the two
// backends' clean frames differ by their tone-mapping paths, so the same seed
// does not land on the same frame index and level.

#include "threepp/threepp.hpp"

#include "threepp/cameras/LensDistortion.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 320, kH = 240;
    using Pixels = std::vector<unsigned char>;// top row first
    using vktest::check;
    using vktest::failures;

    void checkNear(double got, double want, double tol, const std::string& what) {
        const bool ok = std::abs(got - want) <= tol;
        std::printf("  %s %s (GL %.4f, VK %.4f, tol %.4f)\n", ok ? "[ ok ]" : "[FAIL]", what.c_str(), got, want, tol);
        if (!ok) ++failures;
    }

    double srgbToLinear(double c) {
        return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    }
    double lin(const Pixels& img, int x, int y, int ch) {
        return srgbToLinear(img[(static_cast<size_t>(y) * kW + x) * 3 + ch] / 255.0);
    }

    std::shared_ptr<MeshStandardMaterial> emissive(float level) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(0.f, 0.f, 0.f);// black albedo + emissive is flat on both backends
        m->emissive = Color(level, level, level);
        m->roughness = 1.f;
        m->metalness = 0.f;
        return m;
    }

    bool centroid(const Pixels& img, int ch, double u, double v, double& cx, double& cy) {
        const int x0 = static_cast<int>(std::lround(u)), y0 = static_cast<int>(std::lround(v));
        double s = 0, sx = 0, sy = 0;
        for (int y = y0 - 14; y <= y0 + 14; ++y)
            for (int x = x0 - 14; x <= x0 + 14; ++x) {
                if (x < 0 || y < 0 || x >= kW || y >= kH) continue;
                const double w = img[(static_cast<size_t>(y) * kW + x) * 3 + ch];
                s += w;
                sx += w * x;
                sy += w * y;
            }
        if (s <= 0) return false;
        cx = sx / s;
        cy = sy / s;
        return true;
    }

    // A ball's variance across (px^2, linear light) round where it lands.
    double variance(const Pixels& img, double u, double v) {
        const int x0 = static_cast<int>(std::lround(u)), y0 = static_cast<int>(std::lround(v));
        double s = 0, sx = 0, sxx = 0;
        for (int y = y0 - 14; y <= y0 + 14; ++y)
            for (int x = x0 - 14; x <= x0 + 14; ++x) {
                const double w = lin(img, x, y, 1);
                s += w;
                sx += w * (x - x0);
                sxx += w * (x - x0) * (x - x0);
            }
        return sxx / s - (sx / s) * (sx / s);
    }

    constexpr float kSoftSigma = 0.003f;

    struct Target {
        double u, v;
    };
    const Target kTargets[] = {{159.5, 119.5}, {60.25, 40.75}, {250.0, 70.0}, {100.0, 200.0}, {270.5, 205.5}};

    // The scenes, built for a given set of intrinsics (identical on both backends).
    void addBalls(Scene& scene, const CameraIntrinsics& K) {
        constexpr double kDepth = 4.0;
        for (const Target& t : kTargets) {
            const double x = (t.u - K.cx) / K.fx, y = (t.v - K.cy) / K.fy;
            auto ball = Mesh::create(SphereGeometry::create(static_cast<float>(5.0 * kDepth / K.fx), 24, 12), emissive(0.8f));
            ball->position.set(static_cast<float>(x * kDepth), static_cast<float>(-y * kDepth), static_cast<float>(-kDepth));
            scene.add(ball);
        }
    }

    LensDistortion lens() {
        LensDistortion bc;
        bc.model = LensModel::BrownConrady;
        bc.k1 = -0.2f;
        bc.k2 = 0.05f;
        bc.p1 = 0.0008f;
        bc.p2 = -0.0006f;
        return bc;
    }

    struct Frames {
        Pixels balls, flatClean, flatVignette, flatNoise, sharp, soft;
        CameraIntrinsics K;
    };

    // Everything both backends render, in the same order, through `grab`.
    template<class R, class Grab>
    Frames renderAll(R& renderer, Camera& camera, Grab&& grab) {
        Frames f;
        Scene empty;
        empty.background = Color(0.f, 0.f, 0.f);
        renderer.render(empty, camera);
        f.K = renderer.cameraIntrinsics();

        Scene balls;
        balls.background = Color(0.f, 0.f, 0.f);
        addBalls(balls, f.K);
        renderer.setLensDistortion(lens());
        renderer.setLensOverscan(1.2f);
        renderer.setVignetting({true, 1.f, 0.2f, 0.6f});
        renderer.setChromaticAberration({true, 0.008f, -0.01f});
        f.balls = grab(balls);
        renderer.setLensDistortion(LensDistortion{});
        renderer.setLensOverscan(1.f);
        renderer.setChromaticAberration({});

        renderer.setVignetting({});
        f.sharp = grab(balls);
        renderer.setLensSoftness({true, kSoftSigma});
        f.soft = grab(balls);
        renderer.setLensSoftness({});
        renderer.setVignetting({true, 1.f, 0.2f, 0.6f});

        Scene flatField;
        flatField.background = Color(0.6f, 0.6f, 0.6f);
        f.flatVignette = grab(flatField);
        renderer.setVignetting({});
        f.flatClean = grab(flatField);

        renderer.setSensorNoise({true, 2000.f, 3.f, 5.f, 0.5f, 21u});
        f.flatNoise = grab(flatField);
        renderer.setSensorNoise({});
        return f;
    }

    // The fisheye case: a 110 degree (vertical) camera on this 4:3 canvas, so
    // the equidistant fisheye reaches ~109 degrees off axis at the left and
    // right edges and ~136 at the corners: every side view is in use.
    struct FisheyeTarget {
        double thetaDeg, phiDeg;
    };
    const FisheyeTarget kFisheyeTargets[] = {{0, 0}, {30, 200}, {95, 0}, {75, 180}, {105, 35}, {100, 215}, {50, 270}};

    struct FisheyeFrames {
        Pixels balls, uniformPlain, uniformFisheye;
        CameraIntrinsics K;
    };

    template<class R, class Grab>
    FisheyeFrames renderFisheye(R& renderer, Camera& camera, Grab&& grab) {
        FisheyeFrames f;
        Scene empty;
        empty.background = Color(0.f, 0.f, 0.f);
        renderer.render(empty, camera);
        f.K = renderer.cameraIntrinsics();

        LensDistortion fe;
        fe.model = LensModel::Fisheye;
        Scene balls;
        balls.background = Color(0.f, 0.f, 0.f);
        constexpr double kDist = 4.0, kDeg = 3.14159265358979 / 180.0;
        for (const auto& t : kFisheyeTargets) {
            const double th = t.thetaDeg * kDeg, ph = t.phiDeg * kDeg;
            const double ang = 3.0 / f.K.fx;
            auto ball = Mesh::create(SphereGeometry::create(static_cast<float>(kDist * std::sin(ang)), 24, 12), emissive(0.8f));
            ball->position.set(static_cast<float>(kDist * std::sin(th) * std::cos(ph)),
                               static_cast<float>(-kDist * std::sin(th) * std::sin(ph)),
                               static_cast<float>(-kDist * std::cos(th)));
            balls.add(ball);
        }
        renderer.setLensDistortion(fe);
        f.balls = grab(balls);

        Scene room;
        auto mat = emissive(0.f);
        mat->emissive = Color(0.9f, 0.45f, 0.12f);
        mat->side = Side::Back;
        room.add(Mesh::create(SphereGeometry::create(20.f, 64, 32), mat));
        const ToneMapping tmWas = renderer.toneMapping;
        renderer.toneMapping = ToneMapping::ACESFilmic;
        f.uniformFisheye = grab(room);
        renderer.setLensDistortion(LensDistortion{});
        f.uniformPlain = grab(room);
        renderer.toneMapping = tmWas;
        return f;
    }

    // Worst per-byte difference of a frame from a plain frame's centre colour.
    int uniformSpread(const Pixels& plain, const Pixels& img) {
        const unsigned char* c0 = &plain[(static_cast<size_t>(kH / 2) * kW + kW / 2) * 3];
        int worst = 0;
        for (size_t i = 0; i < img.size(); ++i) worst = std::max(worst, std::abs(int(img[i]) - int(c0[i % 3])));
        return worst;
    }

    struct NoiseStats {
        double cleanMean, mean, stdElectrons, modelStd;
    };

    NoiseStats noiseStats(const Frames& f) {
        constexpr double kFull = 2000.0;
        double c = 0, s = 0, s2 = 0;
        size_t n = 0;
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) {
                c += f.flatClean[(static_cast<size_t>(y) * kW + x) * 3 + 1];
                s += f.flatNoise[(static_cast<size_t>(y) * kW + x) * 3 + 1];
                const double e = lin(f.flatNoise, x, y, 1) * kFull;
                s2 += e * e;
                ++n;
            }
        double se = 0;
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) se += lin(f.flatNoise, x, y, 1) * kFull;
        const double meanE = se / n;
        const double e0 = lin(f.flatClean, kW / 2, kH / 2, 1) * kFull;
        const double model = std::sqrt(e0 + 9.0 + 5.0 / 125.0 + (0.005 * e0) * (0.005 * e0));
        return {c / n, s / n, std::sqrt(std::max(0.0, s2 / n - meanE * meanE)), model};
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto camera = PerspectiveCamera::create(50.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera->filmGauge = 6.3f;
    camera->setFocalLength(4.8f);
    camera->updateProjectionMatrix();
    auto wide = PerspectiveCamera::create(110.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    wide->updateProjectionMatrix();

    // ── Vulkan first ────────────────────────────────────────────────────────
    Frames vk;
    FisheyeFrames vkFe;
    {
        auto gpu = vktest::openHeadlessVulkan("SensorStageParity-vk", kW, kH);
        if (!gpu) return kSkipCode;
        VulkanRenderer& r = *gpu.renderer;
        vktest::pinNativeOutput(r);
        r.setGbufferMsaa(4);
        vk = renderAll(r, *camera, [&](Scene& scene) {
            Pixels px;
            for (int i = 0; i < 8; ++i) {
                if (i == 7) r.resetTemporalHistory();
                r.render(scene, *camera);
                px = r.readRGBPixels();
            }
            return px;
        });
        vkFe = renderFisheye(r, *wide, [&](Scene& scene) {
            Pixels px;
            for (int i = 0; i < 8; ++i) {
                if (i == 7) r.resetTemporalHistory();
                r.render(scene, *wide);
                px = r.readRGBPixels();
            }
            return px;
        });
    }

    // ── GL second ───────────────────────────────────────────────────────────
    Frames gl;
    FisheyeFrames glFe;
    {
        Canvas canvas(Canvas::Parameters().title("SensorStageParity-gl").size(kW, kH).headless(true).vsync(false));
        GLRenderer r(canvas);
        auto grabWith = [&](Camera& cam) {
            return [&r, &cam](Scene& scene) {
                r.render(scene, cam);
                const Pixels up = r.readRGBPixels();
                Pixels px(up.size());
                const size_t row = static_cast<size_t>(kW) * 3;
                for (int y = 0; y < kH; ++y)
                    std::copy_n(up.begin() + static_cast<std::ptrdiff_t>((kH - 1 - y) * row), row,
                                px.begin() + static_cast<std::ptrdiff_t>(y * row));
                return px;
            };
        };
        gl = renderAll(r, *camera, grabWith(*camera));
        glFe = renderFisheye(r, *wide, grabWith(*wide));
    }

    std::printf("intrinsics: GL fx=%.3f cx=%.3f cy=%.3f %ux%u | VK fx=%.3f cx=%.3f cy=%.3f %ux%u\n", gl.K.fx, gl.K.cx,
                gl.K.cy, gl.K.width, gl.K.height, vk.K.fx, vk.K.cx, vk.K.cy, vk.K.width, vk.K.height);
    checkNear(gl.K.fx, vk.K.fx, 1e-3, "fx");
    checkNear(gl.K.cx, vk.K.cx, 1e-3, "cx");
    checkNear(gl.K.cy, vk.K.cy, 1e-3, "cy");

    // Lens + overscan + vignette + CA: per-channel ball centroids.
    std::printf("balls through lens + vignette + chromatic aberration:\n");
    double worst = 0;
    const LensDistortion bc = lens();
    for (const Target& t : kTargets) {
        const double u = t.u, v = t.v;
        // Where the ball lands (OpenCV forward map), to centre the window.
        const double x = (u - vk.K.cx) / vk.K.fx, y = (v - vk.K.cy) / vk.K.fy, r2 = x * x + y * y;
        const double rad = 1.0 + bc.k1 * r2 + bc.k2 * r2 * r2;
        const double xd = x * rad + 2.0 * bc.p1 * x * y + bc.p2 * (r2 + 2.0 * x * x);
        const double yd = y * rad + bc.p1 * (r2 + 2.0 * y * y) + 2.0 * bc.p2 * x * y;
        const double eu = vk.K.fx * xd + vk.K.cx, ev = vk.K.fy * yd + vk.K.cy;
        for (int ch = 0; ch < 3; ++ch) {
            double gx, gy, kx, ky;
            const bool ok = centroid(gl.balls, ch, eu, ev, gx, gy) && centroid(vk.balls, ch, eu, ev, kx, ky);
            char what[160];
            std::snprintf(what, sizeof what, "ball for (%.2f, %.2f), channel %d: centroids found", u, v, ch);
            check(ok, what);
            if (!ok) continue;
            std::snprintf(what, sizeof what, "ball for (%.2f, %.2f), channel %d: column", u, v, ch);
            checkNear(gx, kx, 0.2, what);
            std::snprintf(what, sizeof what, "ball for (%.2f, %.2f), channel %d: row", u, v, ch);
            checkNear(gy, ky, 0.2, what);
            worst = std::max({worst, std::abs(gx - kx), std::abs(gy - ky)});
        }
    }
    std::printf("  worst GL-VK centroid difference: %.3f px\n", worst);

    // The lens softness: a ball spreads by sigma^2, and by the same on both.
    std::printf("lens softness, sigma %.3f of the height (%.2f px):\n", kSoftSigma, kSoftSigma * kH);
    for (const Target& t : kTargets) {
        const double g = variance(gl.soft, t.u, t.v) - variance(gl.sharp, t.u, t.v);
        const double k = variance(vk.soft, t.u, t.v) - variance(vk.sharp, t.u, t.v);
        char what[96];
        std::snprintf(what, sizeof what, "ball at (%.2f, %.2f): what its variance grows by, px^2", t.u, t.v);
        checkNear(g, k, 0.03, what);
        check(std::abs(k - std::pow(kSoftSigma * kH, 2)) < 0.08, "and that is sigma squared");
    }

    // Vignette ratio on the flat field.
    std::printf("flat-field vignette ratio (vignetted / clean, linear):\n");
    auto ratio = [](const Frames& f, int x0, int y0) {
        double a = 0, b = 0;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = std::clamp(x0 + dx, 0, kW - 1), y = std::clamp(y0 + dy, 0, kH - 1);
                a += lin(f.flatVignette, x, y, 1);
                b += lin(f.flatClean, x, y, 1);
            }
        return a / b;
    };
    double worstV = 0;
    for (auto [x, y] : {std::pair{kW / 2, kH / 2}, std::pair{1, 1}, std::pair{kW - 2, kH - 2}, std::pair{kW - 2, kH / 2},
                        std::pair{kW / 2, 1}, std::pair{1, kH - 2}}) {
        const double g = ratio(gl, x, y), k = ratio(vk, x, y);
        char what[96];
        std::snprintf(what, sizeof what, "V(%d, %d)", x, y);
        checkNear(g / k, 1.0, 0.015, std::string(what) + " GL / VK");
        worstV = std::max(worstV, std::abs(g / k - 1.0));
    }
    std::printf("  worst |V_GL / V_VK - 1| = %.4f\n", worstV);

    // Noise statistics.
    const auto ng = noiseStats(gl), nv = noiseStats(vk);
    std::printf("noise: GL clean %.2f noisy %.2f std %.2f e- (model %.2f) | VK clean %.2f noisy %.2f std %.2f e- (model %.2f)\n",
                ng.cleanMean, ng.mean, ng.stdElectrons, ng.modelStd, nv.cleanMean, nv.mean, nv.stdElectrons, nv.modelStd);
    checkNear(ng.mean, ng.cleanMean, 1.0, "GL: noisy mean within one level of the clean frame");
    checkNear(nv.mean, nv.cleanMean, 1.0, "VK: noisy mean within one level of the clean frame");
    checkNear(ng.stdElectrons / ng.modelStd, nv.stdElectrons / nv.modelStd, 0.1,
              "std / model std, GL vs VK (10 %)");

    // Fisheye: ball centroids (inside the primary and beyond 90 degrees) and
    // the uniform field.
    std::printf("fisheye rig, 110 degree camera (GL fx %.3f, VK fx %.3f):\n", glFe.K.fx, vkFe.K.fx);
    double worstFe = 0;
    for (const auto& t : kFisheyeTargets) {
        const double th = t.thetaDeg * 3.14159265358979 / 180.0, ph = t.phiDeg * 3.14159265358979 / 180.0;
        const double eu = vkFe.K.cx + vkFe.K.fx * th * std::cos(ph), ev = vkFe.K.cy + vkFe.K.fy * th * std::sin(ph);
        double gx, gy, kx, ky;
        const bool ok = centroid(glFe.balls, 1, eu, ev, gx, gy) && centroid(vkFe.balls, 1, eu, ev, kx, ky);
        char what[160];
        std::snprintf(what, sizeof what, "fisheye ball at %.0f deg (azimuth %.0f): centroids found", t.thetaDeg, t.phiDeg);
        check(ok, what);
        if (!ok) continue;
        std::printf("  ball at %.0f deg (azimuth %.0f): model (%.3f, %.3f), GL (%.3f, %.3f), VK (%.3f, %.3f)\n",
                    t.thetaDeg, t.phiDeg, eu, ev, gx, gy, kx, ky);
        std::snprintf(what, sizeof what, "fisheye ball at %.0f deg (azimuth %.0f): column", t.thetaDeg, t.phiDeg);
        checkNear(gx, kx, 0.3, what);
        std::snprintf(what, sizeof what, "fisheye ball at %.0f deg (azimuth %.0f): row", t.thetaDeg, t.phiDeg);
        checkNear(gy, ky, 0.3, what);
        worstFe = std::max({worstFe, std::abs(gx - kx), std::abs(gy - ky)});
    }
    std::printf("  worst GL-VK fisheye centroid difference: %.3f px\n", worstFe);
    const int spreadGl = uniformSpread(glFe.uniformPlain, glFe.uniformFisheye);
    const int spreadVk = uniformSpread(vkFe.uniformPlain, vkFe.uniformFisheye);
    const int plainGl = uniformSpread(glFe.uniformPlain, glFe.uniformPlain);
    const int plainVk = uniformSpread(vkFe.uniformPlain, vkFe.uniformPlain);
    std::printf("  uniform field (ACES): plain spread GL %d / VK %d, fisheye vs plain GL %d / VK %d level(s)\n",
                plainGl, plainVk, spreadGl, spreadVk);
    check(plainGl <= 1 && spreadGl <= 1, "GL: the fisheye's uniform field equals the plain frame within one level");
    check(plainVk <= 1 && spreadVk <= 1, "VK: the fisheye's uniform field equals the plain frame within one level");

    std::printf(failures == 0 ? "\nOK\n" : "\n%d CHECK(S) FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
