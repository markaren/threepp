// GLSensorCamera_test — GLRenderer's image-space camera model (cameraIntrinsics,
// lens distortion + overscan, vignetting, lateral chromatic aberration, sensor
// noise), the GL port of the Vulkan renderer's sensor pass, checked against the
// same closed forms VulkanSensorRealism_test uses:
//
//   * off is off: defaults, and every effect configured but disabled, leave the
//     frame byte-identical; after a frame with effects on, a frame with them off
//     equals a fresh renderer's (the stage leaves no GL state behind);
//   * balls put on chosen fractional pixels through the reported intrinsics land
//     there (centroid in OpenCV index coordinates), for a centred and an
//     off-centre sensor, a Brown-Conrady lens and a fisheye, within 0.2 px;
//   * vignetting is cos^4 (natural) and 1 - m * smoothstep(r, 1, rho);
//   * red / blue disc centroids move to r(1 + k), green is bit-identical;
//   * noise is deterministic per seed, restarts on reset, changes per frame, its
//     PRNU is a fixed pattern, and a flat field's mean and variance match the
//     electron model;
//   * overscan brings geometry outside the nominal frustum into a barrel lens's
//     border;
//   * the fisheye rig (side views, LensRig.hpp): balls within 0.3 px of the
//     Kannala-Brandt model inside and beyond 90 degrees off axis, across the
//     primary / face and face / face seams (one blob at every step), a uniform
//     field equal to the plain frame everywhere (ACES on: the side views hold
//     the same display-referred bytes as the primary), chromatic aberration
//     and vignetting as on the pinhole, the overscan ignored, and no state
//     left behind.

#include "gl_test_helpers.hpp"

#include "threepp/cameras/LensDistortion.hpp"
#include "threepp/geometries/SphereGeometry.hpp"

#include <catch2/catch_approx.hpp>

#include <cstdio>
#include <tuple>

using namespace threepp;

namespace {

    constexpr int kW = 320, kH = 240;
    using Pixels = std::vector<unsigned char>;

    Canvas& sensorCanvas() {
        // No MSAA: the checks hold readbacks to sub-pixel figures, and what readRGBPixels returns of a multisampled
        // default framebuffer is the driver's choice. llvmpipe (CI) returns one sample, which moves a frame drawn
        // without the camera model's pass by (0.125, 0.375) px against one that went through it.
        static Canvas c(Canvas::Parameters().size(kW, kH).headless(true).vsync(false).antialiasing(0));
        return c;
    }

    // readRGBPixels is bottom row first; everything here is top-left origin, as
    // OpenCV and cameraIntrinsics().
    Pixels topDown(const Pixels& bottomUp) {
        Pixels out(bottomUp.size());
        const size_t row = static_cast<size_t>(kW) * 3;
        for (int y = 0; y < kH; ++y)
            std::copy_n(bottomUp.begin() + static_cast<std::ptrdiff_t>((kH - 1 - y) * row), row,
                        out.begin() + static_cast<std::ptrdiff_t>(y * row));
        return out;
    }

    Pixels grab(GLRenderer& r, Scene& scene, Camera& camera) {
        r.render(scene, camera);
        return topDown(r.readRGBPixels());
    }

    bool same(const Pixels& a, const Pixels& b) {
        return a == b;
    }

    double srgbToLinear(double c) {
        return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    }

    double lin(const Pixels& img, int x, int y, int ch) {
        return srgbToLinear(img[(static_cast<size_t>(y) * kW + x) * 3 + ch] / 255.0);
    }

    std::shared_ptr<MeshBasicMaterial> flat(float level) {
        auto m = MeshBasicMaterial::create();// unlit on GL
        m->color = Color(level, level, level);
        return m;
    }

    std::shared_ptr<PerspectiveCamera> smallCamera() {
        // A real small camera, set the real way: 1/2.3" sensor, 4.8 mm lens.
        auto camera = PerspectiveCamera::create(50.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
        camera->filmGauge = 6.3f;
        camera->setFocalLength(4.8f);
        camera->updateProjectionMatrix();
        return camera;
    }

    // Intensity centroid of one channel in a window around (u, v), in OpenCV
    // index coordinates (pixel i centred on i).
    bool centroid(const Pixels& img, int ch, double u, double v, double& cx, double& cy, int half = 14) {
        const int x0 = static_cast<int>(std::lround(u)), y0 = static_cast<int>(std::lround(v));
        double s = 0, sx = 0, sy = 0;
        for (int y = y0 - half; y <= y0 + half; ++y)
            for (int x = x0 - half; x <= x0 + half; ++x) {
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

    // OpenCV's forward map of a normalised ideal point.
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

    // A lit, textured-ish scene for the byte-identity checks.
    void litScene(Scene& scene) {
        scene.background = Color(0.2f, 0.25f, 0.3f);
        scene.add(HemisphereLight::create(0xffffff, 0x404040, 1.f));
        auto key = DirectionalLight::create(0xffffff, 2.f);
        key->position.set(3, 5, 2);
        scene.add(key);
        for (int i = 0; i < 3; ++i) {
            auto m = MeshStandardMaterial::create();
            m->color = Color(0.3f + 0.3f * i, 0.8f - 0.2f * i, 0.4f);
            m->roughness = 0.4f;
            auto ball = Mesh::create(SphereGeometry::create(0.5f, 32, 16), m);
            ball->position.set(-1.2f + 1.2f * i, 0.2f * i - 0.2f, -4.f);
            scene.add(ball);
        }
    }

}// namespace

TEST_CASE("GLSensorCamera: off is off, and the stage leaves no GL state behind") {

    Scene scene;
    litScene(scene);
    auto camera = smallCamera();

    Pixels untouched;
    {
        GLRenderer fresh(sensorCanvas());
        untouched = grab(fresh, scene, *camera);
        REQUIRE(untouched.size() == static_cast<size_t>(kW) * kH * 3);
    }

    GLRenderer r(sensorCanvas());
    CHECK(same(grab(r, scene, *camera), untouched));

    // Every effect configured, none enabled (the lens model None, the overscan
    // with no lens to apply to).
    LensDistortion noLens;
    noLens.k1 = -0.3f;
    noLens.p1 = 0.01f;
    r.setLensDistortion(noLens);
    r.setLensOverscan(1.5f);
    r.setVignetting({false, 0.3f, 0.7f, 0.2f});
    r.setChromaticAberration({false, 0.01f, -0.01f});
    r.setSensorNoise({false, 1000.f, 10.f, 50.f, 2.f, 9u});
    r.setLensSoftness({false, 0.002f});
    CHECK(same(grab(r, scene, *camera), untouched));

    // Each on its own changes the frame.
    r.setVignetting({true, 1.f, 0.3f, 0.4f});
    CHECK_FALSE(same(grab(r, scene, *camera), untouched));
    r.setVignetting({});
    r.setChromaticAberration({true, 0.01f, -0.01f});
    CHECK_FALSE(same(grab(r, scene, *camera), untouched));
    r.setChromaticAberration({});
    r.setLensSoftness({true, 0.002f});
    CHECK_FALSE(same(grab(r, scene, *camera), untouched));
    r.setLensSoftness({});
    r.setSensorNoise({true, 1000.f, 10.f, 50.f, 2.f, 9u});
    CHECK_FALSE(same(grab(r, scene, *camera), untouched));
    r.setSensorNoise({});
    LensDistortion bc;
    bc.model = LensModel::BrownConrady;
    bc.k1 = -0.2f;
    r.setLensDistortion(bc);
    CHECK_FALSE(same(grab(r, scene, *camera), untouched));

    // All on, with a scissor-free viewport and the default clear: then all off.
    // The frame after must be a fresh renderer's, and the viewport as it was.
    r.setVignetting({true, 1.f, 0.3f, 0.4f});
    r.setChromaticAberration({true, 0.01f, -0.01f});
    r.setSensorNoise({true, 1000.f, 10.f, 50.f, 2.f, 9u});
    Vector4 vpBefore, vpAfter;
    r.getCurrentViewport(vpBefore);
    CHECK_FALSE(same(grab(r, scene, *camera), untouched));
    r.getCurrentViewport(vpAfter);
    CHECK(vpAfter.equals(vpBefore));
    CHECK(camera->projectionMatrix.elements[0] == Catch::Approx(smallCamera()->projectionMatrix.elements[0]));

    r.setLensDistortion(LensDistortion{});
    r.setVignetting({});
    r.setChromaticAberration({});
    r.setSensorNoise({});
    CHECK(same(grab(r, scene, *camera), untouched));
}

TEST_CASE("GLSensorCamera: balls put through the reported intrinsics land on their pixels") {

    GLRenderer r(sensorCanvas());
    r.setClearColor(Color(0, 0, 0));
    auto camera = smallCamera();
    Scene scene;

    struct Target {
        double u, v;
    };
    const std::vector<Target> targets = {
            {159.5, 119.5}, {60.25, 40.75}, {250.0, 70.0}, {100.0, 200.0}, {270.5, 205.5}};

    auto runCase = [&](const char* name, const LensDistortion* lens, double tol = 0.2) {
        std::printf("%s:\n", name);
        r.render(scene, *camera);// the intrinsics are valid after a render
        const auto K = r.cameraIntrinsics();
        std::printf("  intrinsics: fx=%.2f fy=%.2f cx=%.3f cy=%.3f\n", K.fx, K.fy, K.cx, K.cy);
        CHECK(K.width == static_cast<uint32_t>(kW));
        CHECK(K.height == static_cast<uint32_t>(kH));

        constexpr double kDepth = 4.0;
        constexpr double kBallPx = 5.0;
        std::vector<std::shared_ptr<Mesh>> balls;
        for (const auto& t : targets) {
            const double x = (t.u - K.cx) / K.fx, y = (t.v - K.cy) / K.fy;
            auto ball = Mesh::create(SphereGeometry::create(static_cast<float>(kBallPx * kDepth / K.fx), 24, 12), flat(0.8f));
            ball->position.set(static_cast<float>(x * kDepth), static_cast<float>(-y * kDepth), static_cast<float>(-kDepth));
            scene.add(ball);
            balls.push_back(ball);
        }
        const auto img = grab(r, scene, *camera);
        double worst = 0;
        for (const auto& t : targets) {
            double ex = t.u, ey = t.v;
            if (lens) {
                double xd, yd;
                distort(*lens, (t.u - K.cx) / K.fx, (t.v - K.cy) / K.fy, xd, yd);
                ex = K.fx * xd + K.cx;
                ey = K.fy * yd + K.cy;
            }
            double mx = 0, my = 0;
            const bool found = centroid(img, 1, ex, ey, mx, my);
            CHECK(found);
            if (!found) continue;
            std::printf("  ball for (%.2f, %.2f): want (%.3f, %.3f), got (%.3f, %.3f)\n", t.u, t.v, ex, ey, mx, my);
            CHECK(std::abs(mx - ex) <= tol);
            CHECK(std::abs(my - ey) <= tol);
            worst = std::max({worst, std::abs(mx - ex), std::abs(my - ey)});
        }
        std::printf("  worst centroid deviation: %.3f px\n", worst);
        for (auto& b : balls) scene.remove(*b);
        return K;
    };

    {
        const auto K = runCase("centred sensor, pinhole", nullptr);
        CHECK(K.cx == Catch::Approx((kW - 1) * 0.5).margin(1e-3));
        CHECK(K.cy == Catch::Approx((kH - 1) * 0.5).margin(1e-3));
    }
    {
        camera->filmOffset = 1.f;
        camera->updateProjectionMatrix();
        const auto K = runCase("off-centre sensor (filmOffset 1 mm), pinhole", nullptr);
        CHECK(std::abs(K.cx - (kW - 1) * 0.5) > 10.0);
        camera->filmOffset = 0.f;
        camera->updateProjectionMatrix();
    }
    {
        LensDistortion bc;
        bc.model = LensModel::BrownConrady;
        bc.k1 = -0.20f;
        bc.k2 = 0.05f;
        bc.p1 = 0.0008f;
        bc.p2 = -0.0006f;
        r.setLensDistortion(bc);
        r.setLensOverscan(1.2f);
        const auto K = runCase("Brown-Conrady lens (k1 -0.20, k2 0.05, p1, p2), overscan 1.2", &bc);
        // The overscan widens the rendered field, never the reported camera.
        CHECK(K.cx == Catch::Approx((kW - 1) * 0.5).margin(1e-3));
        r.setLensDistortion(LensDistortion{});
        r.setLensOverscan(1.f);
    }
    {
        LensDistortion fe;
        fe.model = LensModel::Fisheye;
        fe.k1 = 0.03f;
        r.setLensDistortion(fe);
        const auto K = runCase("fisheye lens (equidistant, k1 0.03), side-view rig", &fe, 0.3);
        // The reported camera is the camera's own pinhole (the fisheye's
        // centre focal length), as on Vulkan.
        CHECK(K.cx == Catch::Approx((kW - 1) * 0.5).margin(1e-3));
        r.setLensDistortion(LensDistortion{});
    }
}

TEST_CASE("GLSensorCamera: vignetting is cos^4 and the mechanical law") {

    GLRenderer r(sensorCanvas());
    auto camera = smallCamera();
    Scene scene;
    scene.background = Color(0.7f, 0.7f, 0.7f);

    const auto ref = grab(r, scene, *camera);
    const auto K = r.cameraIntrinsics();
    const double cxE = K.cx + 0.5, cyE = K.cy + 0.5;// pixel i spans [i, i + 1]

    auto ratioAt = [&](const Pixels& img, int x, int y) {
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

    r.setVignetting({true, 1.f, 0.f, 0.5f});
    const auto nat = grab(r, scene, *camera);
    double worst = 0;
    for (auto [x, y] : {std::pair{kW / 2, kH / 2}, std::pair{1, 1}, std::pair{kW - 2, kH - 2},
                        std::pair{kW - 2, kH / 2}, std::pair{kW / 2, 1}, std::pair{1, kH - 2}}) {
        const double q = ratioAt(nat, x, y) / expectAt(x, y, cos4);
        std::printf("  natural V(%d, %d) / cos^4 = %.4f (cos^4 = %.4f)\n", x, y, q, expectAt(x, y, cos4));
        CHECK(q == Catch::Approx(1.0).margin(0.02));
        worst = std::max(worst, std::abs(q - 1.0));
    }
    std::printf("  natural: worst |V / cos^4 - 1| = %.4f\n", worst);

    constexpr float kMech = 0.5f, kRad = 0.5f;
    r.setVignetting({true, 0.f, kMech, kRad});
    const auto mech = grab(r, scene, *camera);
    auto mechLaw = [&](double x, double y) {
        const double rr = rhoOf(x, y);
        const double t = std::clamp((rr - kRad) / (1.0 - kRad), 0.0, 1.0);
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
    CHECK(insideOff == 0);
    const double qc = ratioAt(mech, 0, 0) / expectAt(0, 0, mechLaw);
    const double qc2 = ratioAt(mech, kW - 1, kH - 1) / expectAt(kW - 1, kH - 1, mechLaw);
    std::printf("  mechanical V(corner) / law = %.4f, opposite corner %.4f\n", qc, qc2);
    CHECK(qc == Catch::Approx(1.0).margin(0.02));
    CHECK(qc2 == Catch::Approx(1.0).margin(0.02));
}

TEST_CASE("GLSensorCamera: lateral chromatic aberration scales red and blue, green untouched") {

    GLRenderer r(sensorCanvas());
    r.setClearColor(Color(0, 0, 0));
    auto camera = smallCamera();
    Scene scene;
    r.render(scene, *camera);
    const auto K = r.cameraIntrinsics();

    constexpr float kD = 5.f;
    const float pxR = 4.f * kD / K.fx;
    struct Target {
        double u, v;
    };
    const std::vector<Target> targets = {
            {K.cx + 120.0, K.cy}, {K.cx, K.cy - 90.0}, {K.cx - 100.0, K.cy + 70.0}, {K.cx + 60.0, K.cy + 60.0}};
    for (const auto& t : targets) {
        auto m = Mesh::create(SphereGeometry::create(pxR, 24, 12), flat(0.8f));
        m->position.set(static_cast<float>((t.u - K.cx) / K.fx * kD), static_cast<float>(-(t.v - K.cy) / K.fy * kD), -kD);
        scene.add(m);
    }
    const auto ref = grab(r, scene, *camera);
    constexpr float kRed = 0.01f, kBlue = -0.012f;
    r.setChromaticAberration({true, kRed, kBlue});
    const auto ca = grab(r, scene, *camera);

    double worst = 0;
    for (const auto& t : targets) {
        for (const auto& [ch, k, name] : {std::tuple<int, float, const char*>{0, kRed, "red"},
                                          std::tuple<int, float, const char*>{2, kBlue, "blue"}}) {
            double rx, ry, ax, ay;
            REQUIRE(centroid(ref, ch, t.u, t.v, rx, ry, 12));
            REQUIRE(centroid(ca, ch, t.u, t.v, ax, ay, 12));
            const double r0 = std::hypot(rx - K.cx, ry - K.cy);
            const double r1 = std::hypot(ax - K.cx, ay - K.cy);
            std::printf("  disc at r = %.2f px: %s radius %.3f, want r(1 %+.3f) = %.3f\n", r0, name, r1, k, r0 * (1.0 + k));
            CHECK(std::abs(r1 - r0 * (1.0 + k)) <= 0.25);
            worst = std::max(worst, std::abs(r1 - r0 * (1.0 + k)));
        }
    }
    std::printf("  CA: worst radius error %.4f px\n", worst);
    bool greenSame = ref.size() == ca.size();
    for (size_t i = 1; greenSame && i < ref.size(); i += 3) greenSame = ref[i] == ca[i];
    CHECK(greenSame);
}

TEST_CASE("GLSensorCamera: sensor noise is deterministic and matches the electron model") {

    GLRenderer r(sensorCanvas());
    auto camera = smallCamera();
    Scene scene;
    scene.background = Color(0.5f, 0.5f, 0.5f);
    const auto ref = grab(r, scene, *camera);

    // Determinism and the sequence.
    r.setSensorNoise({true, 2000.f, 3.f, 5.f, 0.5f, 7u});
    const auto f0 = grab(r, scene, *camera);
    const auto f1 = grab(r, scene, *camera);
    CHECK_FALSE(same(f0, f1));
    r.resetSensorNoise();
    CHECK(same(grab(r, scene, *camera), f0));
    CHECK(same(grab(r, scene, *camera), f1));
    // Changing a sigma does not restart the sequence; changing the seed does.
    r.setSensorNoise({true, 2000.f, 3.5f, 5.f, 0.5f, 7u});
    const auto f2 = grab(r, scene, *camera);
    r.setSensorNoise({true, 2000.f, 3.f, 5.f, 0.5f, 7u});
    r.resetSensorNoise();
    (void) grab(r, scene, *camera);
    (void) grab(r, scene, *camera);
    const auto f2same = grab(r, scene, *camera);
    CHECK_FALSE(same(f2, f2same));// the read noise differed, at the same frame index
    r.setSensorNoise({true, 2000.f, 3.f, 5.f, 0.5f, 8u});
    CHECK_FALSE(same(grab(r, scene, *camera), f0));
    r.setSensorNoise({true, 2000.f, 3.f, 5.f, 0.5f, 7u});
    CHECK(same(grab(r, scene, *camera), f0));// a changed seed restarted at frame 0

    // PRNU alone (a full well so deep the shot noise vanishes, no read or dark
    // noise): a fixed pattern, the same every frame. The shot noise left at
    // 1e9 electrons is ~1e-2 of a level, so a byte sitting on a rounding edge
    // may still flip by one; the pattern itself (5 % gain, ~5 levels) must not.
    r.setSensorNoise({true, 1e9f, 0.f, 0.f, 5.f, 3u});
    const auto p0 = grab(r, scene, *camera);
    const auto p1 = grab(r, scene, *camera);
    size_t frameToFrame = 0, vsClean = 0;
    int maxStep = 0;
    for (size_t i = 0; i < p0.size(); ++i) {
        const int d = std::abs(static_cast<int>(p0[i]) - static_cast<int>(p1[i]));
        frameToFrame += d != 0;
        maxStep = std::max(maxStep, d);
        vsClean += p0[i] != ref[i];
    }
    std::printf("  PRNU only: %zu of %zu bytes differ frame to frame (max %d), %zu differ from the clean frame\n",
                frameToFrame, p0.size(), maxStep, vsClean);
    CHECK(maxStep <= 1);
    CHECK(frameToFrame * 100 < p0.size());
    CHECK(vsClean * 2 > p0.size());

    // Flat field: mean and variance in electrons against the model.
    constexpr double kFull = 2000.0, kRead = 3.0, kDarkRate = 5.0, kPrnu = 0.005;
    r.setSensorNoise({true, static_cast<float>(kFull), static_cast<float>(kRead), static_cast<float>(kDarkRate),
                      static_cast<float>(kPrnu * 100.0), 11u});
    const auto nf = grab(r, scene, *camera);
    const double e0 = lin(ref, kW / 2, kH / 2, 1) * kFull;
    double s = 0, s2 = 0;
    size_t n = 0;
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x)
            for (int ch = 0; ch < 3; ++ch) {
                const double e = lin(nf, x, y, ch) * kFull;
                s += e;
                s2 += e * e;
                ++n;
            }
    const double mean = s / n, var = s2 / n - mean * mean;
    // The 8-bit encode quantises: one level at this signal is dE electrons.
    const double level = lin(ref, kW / 2, kH / 2, 1);
    const double enc = std::pow((level < 0.0031308 ? level * 12.92 : 1.055 * std::pow(level, 1.0 / 2.4) - 0.055), 1.0);
    const double dE = (srgbToLinear(enc + 1.0 / 255.0) - srgbToLinear(enc)) * kFull;
    const double model = e0 + kRead * kRead + kDarkRate / 125.0 + (kPrnu * e0) * (kPrnu * e0) + dE * dE / 12.0;
    std::printf("  flat field: e0 = %.1f e-, mean %.1f e-, variance %.1f e-^2, model %.1f (std %.2f vs %.2f)\n",
                e0, mean, var, model, std::sqrt(var), std::sqrt(model));
    CHECK(std::abs(mean - e0) <= dE);// within one 8-bit level
    CHECK(std::sqrt(var) == Catch::Approx(std::sqrt(model)).epsilon(0.05));
}

TEST_CASE("GLSensorCamera: overscan fills a barrel lens's border with real geometry") {

    GLRenderer r(sensorCanvas());
    r.setClearColor(Color(0, 0, 0));
    auto camera = smallCamera();
    Scene scene;
    r.render(scene, *camera);
    const auto K = r.cameraIntrinsics();

    // A ball OUTSIDE the nominal frame, left of the left edge.
    constexpr double kDepth = 4.0;
    const double u = -15.0, v = K.cy;
    const double x = (u - K.cx) / K.fx, y = (v - K.cy) / K.fy;
    auto ball = Mesh::create(SphereGeometry::create(static_cast<float>(5.0 * kDepth / K.fx), 24, 12), flat(0.8f));
    ball->position.set(static_cast<float>(x * kDepth), static_cast<float>(-y * kDepth), static_cast<float>(-kDepth));
    scene.add(ball);

    LensDistortion bc;
    bc.model = LensModel::BrownConrady;
    bc.k1 = -0.3f;
    double xd, yd;
    distort(bc, x, y, xd, yd);
    const double ex = K.fx * xd + K.cx, ey = K.fy * yd + K.cy;
    std::printf("  barrel k1 -0.3 maps the ball at u = %.1f to u = %.2f\n", u, ex);
    REQUIRE(ex > 6.0);

    CHECK(countNonBlack(grab(r, scene, *camera)) == 0);// pinhole: outside the frame

    r.setLensDistortion(bc);
    double mx = 0, my = 0;
    {
        const auto img = grab(r, scene, *camera);
        CHECK_FALSE(centroid(img, 1, ex, ey, mx, my, 8));// no geometry was rendered there
    }
    r.setLensOverscan(1.3f);
    {
        const auto img = grab(r, scene, *camera);
        REQUIRE(centroid(img, 1, ex, ey, mx, my, 8));
        std::printf("  overscan 1.3: ball centroid (%.3f, %.3f), want (%.3f, %.3f)\n", mx, my, ex, ey);
        CHECK(std::abs(mx - ex) <= 0.3);
        CHECK(std::abs(my - ey) <= 0.3);
    }
}

namespace {

    // A fisheye frame's ball at (theta, phi): theta off the optical axis,
    // phi the azimuth in the image (0 = right, pi/2 = down). Returns where
    // the Kannala-Brandt model puts its centre, in OpenCV index coordinates:
    // the principal point + theta_d * f along the azimuth.
    struct FisheyeBall {
        std::shared_ptr<Mesh> mesh;
        double ex = 0, ey = 0;
    };

    FisheyeBall fisheyeBall(const CameraIntrinsics& K, const LensDistortion& fe, double theta, double phi,
                            double radiusPx, float level = 0.8f) {
        constexpr double kDist = 4.0;
        const double t2 = theta * theta;
        const double thD = theta * (1.0 + t2 * (fe.k1 + t2 * (fe.k2 + t2 * (fe.k3 + t2 * fe.k4))));
        // The ball's angular radius such that it spans ~radiusPx along the
        // radius (d theta_d / d theta ~ 1 for the small k used here).
        const double ang = radiusPx / K.fx;
        auto ball = Mesh::create(SphereGeometry::create(static_cast<float>(kDist * std::sin(ang)), 24, 12), flat(level));
        // Image coordinates (x right, y down, z forward) -> camera space.
        const double dx = std::sin(theta) * std::cos(phi), dy = std::sin(theta) * std::sin(phi), dz = std::cos(theta);
        ball->position.set(static_cast<float>(dx * kDist), static_cast<float>(-dy * kDist), static_cast<float>(-dz * kDist));
        return {ball, K.cx + K.fx * thD * std::cos(phi), K.cy + K.fy * thD * std::sin(phi)};
    }

    // theta for a wanted distorted radius theta_d (Newton, the small k here).
    double thetaFor(const LensDistortion& fe, double thD) {
        double th = thD;
        for (int i = 0; i < 30; ++i) {
            const double t2 = th * th;
            const double f = th * (1.0 + t2 * (fe.k1 + t2 * (fe.k2 + t2 * (fe.k3 + t2 * fe.k4)))) - thD;
            const double df = 1.0 + t2 * (3.0 * fe.k1 + t2 * (5.0 * fe.k2 + t2 * (7.0 * fe.k3 + t2 * 9.0 * fe.k4)));
            th -= f / df;
        }
        return th;
    }

    // Connected blobs (green above a threshold, 4-connected) in a window.
    int blobsAround(const Pixels& img, double u, double v, int half = 14, int threshold = 20) {
        const int x0 = static_cast<int>(std::lround(u)) - half, y0 = static_cast<int>(std::lround(v)) - half;
        const int n = 2 * half + 1;
        std::vector<int> seen(static_cast<size_t>(n) * n, 0);
        auto on = [&](int i, int j) {
            const int x = x0 + i, y = y0 + j;
            if (x < 0 || y < 0 || x >= kW || y >= kH) return false;
            return img[(static_cast<size_t>(y) * kW + x) * 3 + 1] > threshold;
        };
        int blobs = 0;
        std::vector<std::pair<int, int>> stack;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                if (seen[j * n + i] || !on(i, j)) continue;
                ++blobs;
                stack.emplace_back(i, j);
                seen[j * n + i] = 1;
                while (!stack.empty()) {
                    auto [a, b] = stack.back();
                    stack.pop_back();
                    const int nb[4][2] = {{a + 1, b}, {a - 1, b}, {a, b + 1}, {a, b - 1}};
                    for (auto& q : nb) {
                        if (q[0] < 0 || q[1] < 0 || q[0] >= n || q[1] >= n) continue;
                        if (seen[q[1] * n + q[0]] || !on(q[0], q[1])) continue;
                        seen[q[1] * n + q[0]] = 1;
                        stack.emplace_back(q[0], q[1]);
                    }
                }
            }
        return blobs;
    }

    // A wide camera for the rig cases: 110 degrees vertical on this 4:3
    // canvas, so the equidistant fisheye reaches ~109 degrees off axis at the
    // left and right edges and ~136 at the corners (all four side views).
    std::shared_ptr<PerspectiveCamera> wideCamera() {
        auto camera = PerspectiveCamera::create(110.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
        camera->updateProjectionMatrix();
        return camera;
    }

}// namespace

TEST_CASE("GLSensorCamera: the fisheye rig puts balls beyond 90 degrees where the model does") {

    GLRenderer r(sensorCanvas());
    r.setClearColor(Color(0, 0, 0));
    auto camera = wideCamera();
    Scene scene;
    r.render(scene, *camera);
    const auto K = r.cameraIntrinsics();
    std::printf("wide camera: fx=%.2f, edge theta %.1f deg, corner theta %.1f deg\n", K.fx,
                (kW * 0.5) / K.fx * 180.0 / 3.14159265, std::hypot(kW * 0.5, kH * 0.5) / K.fx * 180.0 / 3.14159265);

    LensDistortion fe;
    fe.model = LensModel::Fisheye;// equidistant: theta_d = theta
    r.setLensDistortion(fe);
    // CHECK the intrinsics stay the camera's own pinhole under the fisheye.
    r.render(scene, *camera);
    CHECK(r.cameraIntrinsics().fx == Catch::Approx(K.fx).margin(1e-3));

    const double kDeg = 3.14159265358979 / 180.0;
    struct Case {
        double thetaDeg, phiDeg;
    };
    // 95 degrees right (the Right face, behind the camera's plane), 75 left
    // (the Left face), 105 toward the lower-right corner (Right / Down), 100
    // toward the upper-left (Left / Up), 50 up (the Up face).
    double worst = 0;
    for (const Case c : {Case{95, 0}, Case{75, 180}, Case{105, 35}, Case{100, 215}, Case{50, 270}}) {
        auto b = fisheyeBall(K, fe, c.thetaDeg * kDeg, c.phiDeg * kDeg, 3.0);
        scene.add(b.mesh);
        const auto img = grab(r, scene, *camera);
        scene.remove(*b.mesh);
        double mx = 0, my = 0;
        const bool found = centroid(img, 1, b.ex, b.ey, mx, my);
        CHECK(found);
        if (!found) continue;
        const int blobs = blobsAround(img, b.ex, b.ey);
        std::printf("  ball at %.0f deg (azimuth %.0f): want (%.3f, %.3f), got (%.3f, %.3f), %d blob(s)\n",
                    c.thetaDeg, c.phiDeg, b.ex, b.ey, mx, my, blobs);
        CHECK(blobs == 1);
        CHECK(std::abs(mx - b.ex) <= 0.3);
        CHECK(std::abs(my - b.ey) <= 0.3);
        worst = std::max({worst, std::abs(mx - b.ex), std::abs(my - b.ey)});
    }
    std::printf("  beyond 90: worst centroid deviation %.3f px\n", worst);

    // The overscan does nothing to a fisheye (its primary renders as the
    // camera describes it, as on Vulkan).
    auto b = fisheyeBall(K, fe, 95 * kDeg, 0, 3.0);
    scene.add(b.mesh);
    const auto plain = grab(r, scene, *camera);
    r.setLensOverscan(1.4f);
    CHECK(same(grab(r, scene, *camera), plain));
    r.setLensOverscan(1.f);
}

TEST_CASE("GLSensorCamera: a ball crossing the fisheye rig's seams moves smoothly") {

    GLRenderer r(sensorCanvas());
    r.setClearColor(Color(0, 0, 0));
    auto camera = smallCamera();
    Scene scene;
    r.render(scene, *camera);
    const auto K = r.cameraIntrinsics();

    LensDistortion fe;
    fe.model = LensModel::Fisheye;
    fe.k1 = 0.03f;
    r.setLensDistortion(fe);

    auto step = [&](double theta, double phi, double& worst) {
        auto b = fisheyeBall(K, fe, theta, phi, 3.0);
        scene.add(b.mesh);
        const auto img = grab(r, scene, *camera);
        scene.remove(*b.mesh);
        double mx = 0, my = 0;
        const bool found = centroid(img, 1, b.ex, b.ey, mx, my, 10);
        CHECK(found);
        if (!found) {
            std::printf("    no ball near (%.3f, %.3f)\n", b.ex, b.ey);
            return;
        }
        const int blobs = blobsAround(img, b.ex, b.ey, 10);
        CHECK(blobs == 1);
        CHECK(std::abs(mx - b.ex) <= 0.3);
        CHECK(std::abs(my - b.ey) <= 0.3);
        const double d = std::max(std::abs(mx - b.ex), std::abs(my - b.ey));
        if (d > 0.15 || blobs != 1)
            std::printf("    want (%.3f, %.3f), got (%.3f, %.3f), %d blob(s)\n", b.ex, b.ey, mx, my, blobs);
        worst = std::max(worst, d);
    };

    // Primary / Right face: along the horizontal axis, the distorted column
    // from 286 to 314 in half-pixel steps (the primary's frame, less its
    // 3 px margin, ends near column 299.5).
    double worstA = 0;
    for (double x = 286.0; x <= 314.0; x += 0.5) step(thetaFor(fe, (x - K.cx) / K.fx), 0.0, worstA);
    std::printf("  primary / Right face seam: worst centroid deviation %.3f px over 57 steps\n", worstA);

    // Right / Down faces: 41 degrees off axis (outside the primary's frame
    // there, whose corner is at 39.4), the azimuth swept across the diagonal
    // through the primary frustum's corner (36.9 degrees on this 4:3 sensor),
    // the ball kept clear of the frame's own edge.
    const double kDeg = 3.14159265358979 / 180.0;
    double worstB = 0;
    for (double phi = 33.0; phi <= 39.5; phi += 0.5) step(41.0 * kDeg, phi * kDeg, worstB);
    std::printf("  Right / Down face seam: worst centroid deviation %.3f px over 14 steps\n", worstB);
}

TEST_CASE("GLSensorCamera: a uniform field stays uniform through the fisheye rig (display-referred faces)") {

    // An inside-out sphere of one colour around the camera, ACES on: every
    // view of the rig (primary and side views) must hold the same tone-mapped,
    // sRGB-encoded bytes, so the fisheye frame equals the plain frame's
    // colour everywhere, seams included, to within one level.
    auto camera = wideCamera();
    Scene scene;
    auto mat = MeshBasicMaterial::create();
    mat->color = Color(0.9f, 0.45f, 0.12f);
    mat->side = Side::Back;
    scene.add(Mesh::create(SphereGeometry::create(20.f, 64, 32), mat));

    GLRenderer r(sensorCanvas());
    r.toneMapping = ToneMapping::ACESFilmic;
    const auto plain = grab(r, scene, *camera);
    const unsigned char* c0 = &plain[(static_cast<size_t>(kH / 2) * kW + kW / 2) * 3];
    int plainSpread = 0;
    for (size_t i = 0; i < plain.size(); ++i) plainSpread = std::max(plainSpread, std::abs(int(plain[i]) - int(c0[i % 3])));
    std::printf("  plain frame: (%d, %d, %d), spread %d\n", c0[0], c0[1], c0[2], plainSpread);
    REQUIRE(plainSpread <= 1);

    LensDistortion fe;
    fe.model = LensModel::Fisheye;
    r.setLensDistortion(fe);
    const auto fish = grab(r, scene, *camera);
    int worst = 0, off = 0;
    for (size_t i = 0; i < fish.size(); ++i) {
        const int d = std::abs(int(fish[i]) - int(c0[i % 3]));
        worst = std::max(worst, d);
        off += d > 1;
    }
    std::printf("  fisheye frame: worst |difference| %d level(s), %d byte(s) beyond one level\n", worst, off);
    CHECK(worst <= 1);

    // Without tone mapping as well (a target that skipped the display encode
    // would show here as a much darker field).
    r.toneMapping = ToneMapping::None;
    r.setLensDistortion(LensDistortion{});
    const auto plainNo = grab(r, scene, *camera);
    r.setLensDistortion(fe);
    const auto fishNo = grab(r, scene, *camera);
    int worstNo = 0;
    for (size_t i = 0; i < fishNo.size(); ++i) worstNo = std::max(worstNo, std::abs(int(fishNo[i]) - int(plainNo[i % 3])));
    std::printf("  no tone mapping: worst |difference| %d level(s)\n", worstNo);
    CHECK(worstNo <= 1);
}

TEST_CASE("GLSensorCamera: chromatic aberration and vignetting on a fisheye frame behave as on the pinhole") {

    auto camera = smallCamera();
    LensDistortion fe;
    fe.model = LensModel::Fisheye;
    fe.k1 = 0.03f;

    {
        GLRenderer r(sensorCanvas());
        r.setClearColor(Color(0, 0, 0));
        Scene scene;
        r.render(scene, *camera);
        const auto K = r.cameraIntrinsics();
        r.setLensDistortion(fe);
        // Two in the primary, two in the Right side view (one across the
        // seam), clear of the frame's own edge once magnified.
        const double kDeg = 3.14159265358979 / 180.0;
        std::vector<FisheyeBall> balls;
        for (auto [th, ph] : {std::pair{20.0, 0.0}, std::pair{18.0, 250.0}, std::pair{34.0, 0.0}, std::pair{36.0, 20.0}}) {
            balls.push_back(fisheyeBall(K, fe, th * kDeg, ph * kDeg, 4.0));
            scene.add(balls.back().mesh);
        }
        const auto ref = grab(r, scene, *camera);
        constexpr float kRed = 0.01f, kBlue = -0.012f;
        r.setChromaticAberration({true, kRed, kBlue});
        const auto ca = grab(r, scene, *camera);
        double worst = 0;
        for (const auto& b : balls) {
            for (const auto& [ch, k, name] : {std::tuple<int, float, const char*>{0, kRed, "red"},
                                              std::tuple<int, float, const char*>{2, kBlue, "blue"}}) {
                double rx, ry, ax, ay;
                REQUIRE(centroid(ref, ch, b.ex, b.ey, rx, ry, 12));
                REQUIRE(centroid(ca, ch, b.ex, b.ey, ax, ay, 12));
                const double r0 = std::hypot(rx - K.cx, ry - K.cy);
                const double r1 = std::hypot(ax - K.cx, ay - K.cy);
                std::printf("  fisheye disc at r = %.2f px: %s radius %.3f, want r(1 %+.3f) = %.3f\n", r0, name, r1, k,
                            r0 * (1.0 + k));
                CHECK(std::abs(r1 - r0 * (1.0 + k)) <= 0.25);
                worst = std::max(worst, std::abs(r1 - r0 * (1.0 + k)));
            }
        }
        std::printf("  fisheye CA: worst radius error %.4f px\n", worst);
        bool greenSame = true;
        for (size_t i = 1; greenSame && i < ref.size(); i += 3) greenSame = ref[i] == ca[i];
        CHECK(greenSame);
    }
    {
        GLRenderer r(sensorCanvas());
        Scene scene;
        scene.background = Color(0.7f, 0.7f, 0.7f);
        r.setLensDistortion(fe);
        const auto ref = grab(r, scene, *camera);
        const auto K = r.cameraIntrinsics();
        const double cxE = K.cx + 0.5, cyE = K.cy + 0.5;
        r.setVignetting({true, 1.f, 0.f, 0.5f});
        const auto nat = grab(r, scene, *camera);
        double worst = 0;
        for (auto [x, y] : {std::pair{kW / 2, kH / 2}, std::pair{1, 1}, std::pair{kW - 2, kH - 2},
                            std::pair{kW - 2, kH / 2}, std::pair{kW / 2, 1}, std::pair{1, kH - 2}}) {
            double a = 0, b = 0, e = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = std::clamp(x + dx, 0, kW - 1), yy = std::clamp(y + dy, 0, kH - 1);
                    a += lin(nat, xx, yy, 1);
                    b += lin(ref, xx, yy, 1);
                    const double tx = (xx + 0.5 - cxE) / K.fx, ty = (yy + 0.5 - cyE) / K.fy;
                    const double c2 = 1.0 / (1.0 + tx * tx + ty * ty);
                    e += c2 * c2 / 9.0;
                }
            const double q = (a / b) / e;
            std::printf("  fisheye natural V(%d, %d) / cos^4 = %.4f\n", x, y, q);
            CHECK(q == Catch::Approx(1.0).margin(0.01));
            worst = std::max(worst, std::abs(q - 1.0));
        }
        std::printf("  fisheye vignette: worst |V / cos^4 - 1| = %.4f\n", worst);
    }
}

TEST_CASE("GLSensorCamera: a fisheye frame leaves no state behind") {

    Scene scene;
    litScene(scene);
    auto camera = smallCamera();
    Pixels untouched;
    {
        GLRenderer fresh(sensorCanvas());
        untouched = grab(fresh, scene, *camera);
    }

    GLRenderer r(sensorCanvas());
    r.setClearColor(Color(0.1f, 0.2f, 0.3f), 1.f);
    r.autoClear = true;
    Vector4 vp0, sc0;
    r.getCurrentViewport(vp0);
    r.getScissor(sc0);
    const bool scTest0 = r.getScissorTest();
    Color cc0;
    r.getClearColor(cc0);

    LensDistortion fe;
    fe.model = LensModel::Fisheye;
    fe.k1 = 0.03f;
    r.setLensDistortion(fe);
    r.setVignetting({true, 1.f, 0.3f, 0.4f});
    const auto fish = grab(r, scene, *camera);
    CHECK_FALSE(same(fish, untouched));

    CHECK(r.getRenderTarget() == nullptr);
    Vector4 vp1, sc1;
    r.getCurrentViewport(vp1);
    r.getScissor(sc1);
    CHECK(vp1.equals(vp0));
    CHECK(sc1.equals(sc0));
    CHECK(r.getScissorTest() == scTest0);
    CHECK(r.autoClear);
    Color cc1;
    r.getClearColor(cc1);
    CHECK(cc1.equals(cc0));

    r.setLensDistortion(LensDistortion{});
    r.setVignetting({});
    r.setClearColor(Color(0, 0, 0), 1.f);
    CHECK(same(grab(r, scene, *camera), untouched));
}

TEST_CASE("GLSensorCamera: the picture follows a change of size") {

    // A canvas of its own: the others' size is the file's.
    Canvas canvas(Canvas::Parameters().size(kW, kH).headless(true).vsync(false).antialiasing(0));
    GLRenderer r(canvas);
    Scene scene;
    scene.background = Color(0.7f, 0.7f, 0.7f);
    auto camera = smallCamera();
    r.setVignetting({.enabled = true});

    // Each new snapshot texture may be given the name of the one before it.
    for (const auto& [w, h] : {std::pair{kW, kH}, std::pair{kW - 20, kH - 20}, std::pair{kW, kH}, std::pair{kW - 60, kH - 30}}) {
        INFO(w << " x " << h);
        r.setSize({w, h});
        r.render(scene, *camera);
        const auto px = r.readRGBPixels();
        REQUIRE(px.size() == static_cast<size_t>(w) * h * 3);
        CHECK(px[(static_cast<size_t>(h / 2) * w + w / 2) * 3 + 1] > 150);
    }
}
