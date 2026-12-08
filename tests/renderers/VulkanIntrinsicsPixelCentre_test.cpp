// VulkanIntrinsicsPixelCentre_test — cameraIntrinsics() puts pixel CENTRES on
// integers, as OpenCV does, and a rendered point lands where it says.
//
// VulkanCameraModel_test checks the reported fx/fy/cx/cy against the renderer's
// own projection matrix, which is algebra: a principal point read from the pixel
// EDGE (W / 2, the first version of cameraIntrinsics) agrees with a matrix that
// is itself counted from the edge, and passes. What a user does with the numbers
// is project a 3D point into an image and look at that pixel, so this test does
// that with the rendered image: small emissive balls are placed, through the
// reported intrinsics, on chosen pixels; the intensity centroid of each rendered
// ball, in index coordinates (pixel i centred on i, array[row][col] is the pixel
// at (col, row)), must be where the ball was put.
//
// A principal point half a pixel off puts every ball half a pixel off, and fails
// this against a tolerance of a fifth. Four cameras, so the convention holds
// where cx, cy are not simply the centre and under both lens models:
//
//   * centred sensor;
//   * an off-centre sensor (PerspectiveCamera::filmOffset, carried through the
//     projection's skew terms);
//   * a Brown-Conrady lens, and a fisheye one: the lens pass takes its centre
//     from the same projection, so a ball put on the IDEAL pixel (u, v) must
//     appear at fx * x_d + cx, with OpenCV's x_d for x = (u - cx) / fx.
//
// The unjittered raster (4x MSAA, no upscaler) is used, so the frame is steady
// and the sample pattern is symmetric about the pixel centre. Run standalone or
// via CTest; exits 42 (CTest "Skipped") without a Vulkan GPU.

#include "threepp/threepp.hpp"

#include "threepp/cameras/LensDistortion.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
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

    constexpr int kW = 320, kH = 240;// 4:3

    using vktest::check;
    using vktest::failures;
    using Pixels = std::vector<unsigned char>;

    constexpr double kTol = 0.2;// px; the half-pixel error this guards is 0.5

    void checkNear(double got, double want, double tol, const std::string& what) {
        const bool ok = std::abs(got - want) <= tol;
        std::printf("  %s %s (got %.3f, want %.3f, tol %.3f)\n", ok ? "[ ok ]" : "[FAIL]", what.c_str(), got, want, tol);
        if (!ok) ++failures;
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

    // Intensity centroid (green channel) of the window around (u, v), in OpenCV's
    // index coordinates. False when the window is dark.
    bool centroid(const Pixels& img, double u, double v, double& cx, double& cy) {
        const int x0 = static_cast<int>(std::lround(u)), y0 = static_cast<int>(std::lround(v));
        double s = 0, sx = 0, sy = 0;
        for (int y = y0 - 14; y <= y0 + 14; ++y)
            for (int x = x0 - 14; x <= x0 + 14; ++x) {
                if (x < 0 || y < 0 || x >= kW || y >= kH) continue;
                const double w = img[(static_cast<size_t>(y) * kW + x) * 3 + 1];
                s += w;
                sx += w * x;
                sy += w * y;
            }
        if (s <= 0) return false;
        cx = sx / s;
        cy = sy / s;
        return true;
    }

    // OpenCV's forward map of a normalised ideal point: Brown-Conrady (k1, k2, p1, p2, k3)
    // or cv::fisheye (k1..k4 over the incidence angle theta = atan(r)).
    void distort(const LensDistortion& d, double x, double y, double& xd, double& yd) {
        const double r2 = x * x + y * y;
        if (d.model == LensModel::Fisheye) {
            const double r = std::sqrt(r2);
            if (r < 1e-12) {
                xd = x;
                yd = y;
                return;
            }
            const double th = std::atan(r), t2 = th * th;
            const double thD = th * (1.0 + t2 * (d.k1 + t2 * (d.k2 + t2 * (d.k3 + t2 * d.k4))));
            xd = x * thD / r;
            yd = y * thD / r;
            return;
        }
        const double radial = 1.0 + d.k1 * r2 + d.k2 * r2 * r2 + d.k3 * r2 * r2 * r2;
        xd = x * radial + 2.0 * d.p1 * x * y + d.p2 * (r2 + 2.0 * x * x);
        yd = y * radial + d.p1 * (r2 + 2.0 * y * y) + 2.0 * d.p2 * x * y;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanIntrinsicsPixelCentre_test", kW, kH);
    if (!gpu) return kSkipCode;
    VulkanRenderer& renderer = *gpu.renderer;
    vktest::pinNativeOutput(renderer);
    renderer.setGbufferMsaa(4);// > 1 without an upscaler: the jitter is gated off

    // A real small camera, set the real way: 1/2.3" sensor, 4.8 mm lens.
    PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    camera.filmGauge = 6.3f;
    camera.setFocalLength(4.8f);
    camera.updateProjectionMatrix();

    Scene scene;
    scene.background = Color(0.f, 0.f, 0.f);

    // Pixels (OpenCV convention) the balls are put on: fractional on purpose, and
    // one on the exact image centre of a camera with a centred principal point.
    struct Target {
        double u, v;
    };
    const std::vector<Target> targets = {
            {159.5, 119.5}, {60.25, 40.75}, {250.0, 70.0}, {100.0, 200.0}, {270.5, 205.5}};

    // Several frames, the last from a fresh temporal history.
    auto grab = [&](int frames = 8) {
        Pixels px;
        for (int i = 0; i < frames; ++i) {
            if (i == frames - 1) renderer.resetTemporalHistory();
            renderer.render(scene, camera);
            px = renderer.readRGBPixels();
        }
        return px;
    };

    // One camera: read its intrinsics, put a ball on each target through them, render,
    // and compare every ball's centroid with where the intrinsics (and the lens, if any)
    // project it.
    auto runCase = [&](const char* name, const LensDistortion* lens) {
        std::printf("%s:\n", name);
        renderer.render(scene, camera);// the intrinsics are valid after a render
        const auto K = renderer.cameraIntrinsics();
        std::printf("  intrinsics: fx=%.2f fy=%.2f cx=%.3f cy=%.3f\n", K.fx, K.fy, K.cx, K.cy);
        check(K.width == static_cast<uint32_t>(kW) && K.height == static_cast<uint32_t>(kH),
              "intrinsics report the render extent");

        constexpr double kDepth = 4.0;
        constexpr double kBallPx = 5.0;// radius on the image, before any lens
        std::vector<std::shared_ptr<Mesh>> balls;
        for (const auto& t : targets) {
            // The ideal ray through pixel (u, v): OpenCV x right, y DOWN, z forward.
            const double x = (t.u - K.cx) / K.fx, y = (t.v - K.cy) / K.fy;
            auto ball = Mesh::create(SphereGeometry::create(static_cast<float>(kBallPx * kDepth / K.fx), 24, 12), emissive(0.8f));
            ball->position.set(static_cast<float>(x * kDepth), static_cast<float>(-y * kDepth), static_cast<float>(-kDepth));
            scene.add(ball);
            balls.push_back(ball);
        }

        const auto img = grab();
        for (const auto& t : targets) {
            double ex = t.u, ey = t.v;
            if (lens) {
                double xd, yd;
                distort(*lens, (t.u - K.cx) / K.fx, (t.v - K.cy) / K.fy, xd, yd);
                ex = K.fx * xd + K.cx;
                ey = K.fy * yd + K.cy;
            }
            double mx = 0, my = 0;
            char what[160];
            std::snprintf(what, sizeof what, "ball on pixel (%.2f, %.2f) is found", ex, ey);
            if (!(centroid(img, ex, ey, mx, my))) {
                check(false, what);
                continue;
            }
            std::snprintf(what, sizeof what, "ball for (%.2f, %.2f): column of its centroid", t.u, t.v);
            checkNear(mx, ex, kTol, what);
            std::snprintf(what, sizeof what, "ball for (%.2f, %.2f): row of its centroid", t.u, t.v);
            checkNear(my, ey, kTol, what);
        }
        for (auto& b : balls) scene.remove(*b);
        return K;
    };

    // A centred sensor: cx = (W - 1) / 2 and the ball on (159.5, 119.5) sits between the
    // four middle pixels.
    {
        const auto K = runCase("centred sensor, pinhole", nullptr);
        checkNear(K.cx, (kW - 1) * 0.5, 1e-3, "cx = (W - 1) / 2");
        checkNear(K.cy, (kH - 1) * 0.5, 1e-3, "cy = (H - 1) / 2");
    }

    // An off-centre sensor: 1 mm of the 6.3 mm gauge.
    {
        camera.filmOffset = 1.f;
        camera.updateProjectionMatrix();
        const auto K = runCase("off-centre sensor (filmOffset 1 mm), pinhole", nullptr);
        check(std::abs(K.cx - (kW - 1) * 0.5) > 10.0, "filmOffset moves cx off centre");
        camera.filmOffset = 0.f;
        camera.updateProjectionMatrix();
    }

    // A lens: OpenCV's coefficients, the ideal pixel goes where Brown-Conrady sends it.
    {
        LensDistortion bc;
        bc.model = LensModel::BrownConrady;
        bc.k1 = -0.20f;
        bc.k2 = 0.05f;
        bc.p1 = 0.0008f;
        bc.p2 = -0.0006f;
        renderer.setLensDistortion(bc);
        runCase("Brown-Conrady lens (k1 -0.20, k2 0.05, p1, p2)", &bc);
        renderer.setLensDistortion(LensDistortion{});
    }

    // A fisheye (cv::fisheye, Kannala-Brandt): the distorted radius is the incidence angle,
    // in fx units, about the same principal point. The balls sit inside the primary view.
    {
        LensDistortion fe;
        fe.model = LensModel::Fisheye;
        fe.k1 = 0.03f;
        renderer.setLensDistortion(fe);
        runCase("fisheye lens (equidistant, k1 0.03)", &fe);
        renderer.setLensDistortion(LensDistortion{});
    }

    std::printf("%s\n", failures == 0 ? "OK" : "FAILED");
    return failures == 0 ? 0 : 1;
}
