// VulkanHitLamps_test: what a ray hits is lit by every lamp of the scene.
//
// The lights UBO holds the eight strongest point lights and the eight
// strongest spot lights. A primary pixel reads every lamp through the cluster
// grid, but a traced hit (what a mirror shows, what a GI ray or a probe ray
// lands on, a path-traced vertex) was lit from the UBO's lists alone: a wall
// under a ninth lamp was lit on screen, black in a mirror, and bounced no
// light.
//
// Every scene here has nine lamps of one type and no other light. Eight strong
// ones stand hundreds of metres from everything, with a range of 4 m: they
// light nothing a pixel or a ray meets, and being the strongest they take the
// UBO's eight slots. The ninth, weaker, lights the scene.
//
//   mirror, point lights  A white wall under the ninth lamp, over a mirror
//                         floor. The wall's image in the mirror is the wall
//                         times the mirror's reflectance (0.95). The lamp's
//                         range ends above the floor, so the mirror shows no
//                         glint of the lamp and throws none of its light back.
//   mirror, spot lights   The same with nine spot lights, the ninth aimed at
//                         the wall.
//   mirror, path traced   The first scene through the path tracer: the wall is
//                         as bright as in the frame, and so is its image.
//   bounce, probe GI off  A floor under the ninth lamp, and on it a panel with
//                         the lamp behind its face: the face has the floor's
//                         bounce and nothing else, the per-pixel gather's hit.
//   bounce, probe GI on   The panel again, and the floor in the shadow of a
//                         table. That floor sees the table's underside alone,
//                         which the floor around it lights: a second bounce.
//                         The gather makes one bounce (the shadow is black
//                         with probe GI off), so this is the probe rays' hit.
//
//   VulkanHitLamps_test --dump <dir>   also writes each picture there as a PPM
//
// Plain exit-code program like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") without a Vulkan GPU, and without ray query: nothing is traced.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 320, kH = 200;
    // Frames until the readings are within 2 % of where they settle. The
    // probes' second bounce is the slowest.
    constexpr int kSettleFrames = 60;
    constexpr int kProbeFrames = 240;
    constexpr float kFarIntensity = 100.f;

    // Mean linear luminance of the (2rx+1) x (2ry+1) pixels around the one the
    // world point P lands on. img: linear RGB, three floats a pixel.
    double patchAt(const std::vector<float>& img, const Camera& camera, Vector3 P, int rx, int ry) {
        P.project(camera);
        const int cx = static_cast<int>((P.x * 0.5f + 0.5f) * kW);
        const int cy = static_cast<int>((0.5f - P.y * 0.5f) * kH);
        double sum = 0;
        int n = 0;
        for (int y = cy - ry; y <= cy + ry; ++y) {
            for (int x = cx - rx; x <= cx + rx; ++x) {
                if (x < 0 || y < 0 || x >= kW || y >= kH) continue;
                const float* p = &img[(static_cast<size_t>(y) * kW + x) * 3];
                sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                ++n;
            }
        }
        return n > 0 ? sum / n : 0.0;
    }

    void dumpImage(const std::filesystem::path& dir, const char* name, const std::vector<float>& img) {
        if (dir.empty()) return;
        std::vector<unsigned char> rgb(img.size());
        for (size_t i = 0; i < img.size(); ++i) {
            const double c = std::clamp(static_cast<double>(img[i]), 0.0, 1.0);
            rgb[i] = static_cast<unsigned char>(
                    std::lround(255.0 * (c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055)));
        }
        vktest::writePpm(dir / (std::string(name) + ".ppm"), rgb, kW, kH);
    }

    std::shared_ptr<MeshStandardMaterial> surface(float albedo, float roughness, float metalness) {
        auto mat = MeshStandardMaterial::create();
        mat->color = Color(albedo, albedo, albedo);
        mat->roughness = roughness;
        mat->metalness = metalness;
        return mat;
    }

    // Nine lamps of one type: the eight far ones, then the ninth at `at`
    // (a spot is aimed at `aim`).
    void addLamps(Scene& scene, bool spots, const Vector3& at, const Vector3& aim, float intensity, float range) {
        for (int i = 0; i < 8; ++i) {
            std::shared_ptr<Light> distant;
            if (spots) {
                distant = SpotLight::create(Color(1, 1, 1), kFarIntensity, 4.f, math::PI / 4, 0.f, 2.f);
            } else {
                distant = PointLight::create(Color(1, 1, 1), kFarIntensity, 4.f, 2.f);
            }
            distant->position.set(400.f + 6.f * static_cast<float>(i), 2.f, -300.f);
            scene.add(distant);
        }
        if (spots) {
            auto target = Object3D::create();
            target->position.copy(aim);
            scene.add(target);
            // The patch read on the wall lies well inside the inner cone.
            auto lamp = SpotLight::create(Color(1, 1, 1), intensity, range, 1.f, 0.3f, 2.f);
            lamp->position.copy(at);
            lamp->setTarget(*target);
            scene.add(lamp);
        } else {
            auto lamp = PointLight::create(Color(1, 1, 1), intensity, range, 2.f);
            lamp->position.copy(at);
            scene.add(lamp);
        }
    }

}// namespace

int main(int argc, char** argv) {

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::filesystem::path dump;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--dump") == 0) dump = argv[i + 1];

    auto gpu = vktest::openHeadlessVulkan("VulkanHitLamps_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;
    if (!renderer.rayTracingSupported()) {
        std::printf("[skip] no ray query: nothing is traced\n");
        return vktest::kSkipCode;
    }
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();

    renderer.setDenoise(true);
    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;

    const auto black = vktest::constantEnv(0.f);

    // The settled frame, linear.
    const auto frame = [&](Scene& scene, Camera& camera, int frames, const char* name) {
        for (int i = 0; i < frames; ++i) {
            canvas.animateOnce([&] { renderer.render(scene, camera); });
        }
        const auto rgb = renderer.readRGBPixels();
        std::vector<float> img(static_cast<size_t>(kW) * kH * 3, 0.f);
        if (rgb.size() < img.size()) {
            check(false, std::string(name) + ": the readback is short");
            return img;
        }
        for (size_t i = 0; i < img.size(); ++i) img[i] = static_cast<float>(vktest::srgbByteToLinear(rgb[i]));
        dumpImage(dump, name, img);
        return img;
    };

    char line[320];

    // The mirror. The lamp is 0.7 m in front of the wall and 1.3 m over the
    // floor, its range 1.25 m. The camera looks level, so the wall and its
    // image in the floor are both parallel to the picture: equal patches of
    // pixels are equal patches of wall, here the one under the lamp.
    PerspectiveCamera wallCamera(50.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    wallCamera.position.set(0.f, 0.6f, 3.2f);
    wallCamera.lookAt(Vector3{0.f, 0.6f, -2.f});
    wallCamera.updateMatrixWorld();
    const Vector3 underLamp{0.f, 1.3f, -2.f}, itsImage{0.f, -1.3f, -2.f};

    const auto mirrorScene = [&](Scene& scene, bool spots) {
        scene.environment = black;
        scene.background = black;
        auto wall = Mesh::create(PlaneGeometry::create(5.f, 3.f), surface(0.8f, 1.f, 0.f));
        wall->position.set(0.f, 1.5f, -2.f);
        scene.add(wall);
        auto mirror = Mesh::create(PlaneGeometry::create(5.f, 5.f), surface(0.95f, 0.02f, 1.f));
        mirror->rotation.x = -math::PI / 2;
        mirror->position.set(0.f, 0.f, 0.5f);
        scene.add(mirror);
        addLamps(scene, spots, Vector3{0.f, 1.3f, -1.3f}, underLamp, 1.5f, 1.25f);
    };
    // The image is the wall times the mirror's reflectance: 0.94 measured,
    // 0 when the hit is unlit. frameWall: the same wall in the frame, for a
    // path trace (none: negative).
    const auto mirrorCheck = [&](const char* name, const std::vector<float>& img, double frameWall) {
        const double wall = patchAt(img, wallCamera, underLamp, 12, 8);
        const double image = patchAt(img, wallCamera, itsImage, 12, 8);
        bool ok = wall > 0.1 && image >= 0.6 * wall && image <= 1.1 * wall;
        char ofFrame[64] = "";
        if (frameWall >= 0.0) {
            std::snprintf(ofFrame, sizeof ofFrame, " (%.3f of the frame's, 0.7 to 1.4)", wall / std::max(frameWall, 1e-6));
            ok = ok && wall >= 0.7 * frameWall && wall <= 1.4 * frameWall;
        }
        std::snprintf(line, sizeof line, "%s: wall %.4f%s, its image in the mirror %.4f, ratio %.3f (0.6 to 1.1)", name,
                      wall, ofFrame, image, image / std::max(wall, 1e-6));
        check(ok, line);
        return wall;
    };

    {
        Scene scene;
        mirrorScene(scene, false);
        const double frameWall =
                mirrorCheck("mirror, point lights", frame(scene, wallCamera, kSettleFrames, "mirror_point"), -1.0);

        VulkanRenderer::PathTraceParams params;
        params.samplesPerFrame = 16;
        params.maxBounces = 4;
        std::vector<float> traced;
        int w = 0, h = 0;
        if (!renderer.pathTrace(scene, wallCamera, 64, traced, w, h, params) || w != kW || h != kH) {
            check(false, "mirror, path traced: no picture");
        } else {
            dumpImage(dump, "mirror_path_traced", traced);
            mirrorCheck("mirror, path traced", traced, frameWall);
        }
    }
    {
        Scene scene;
        mirrorScene(scene, true);
        mirrorCheck("mirror, spot lights", frame(scene, wallCamera, kSettleFrames, "mirror_spot"), -1.0);
    }

    // The bounce. The lamp is 3 m over the floor and 0.4 m behind the panel's
    // face. The camera sits lower than the panel and the table, so it sees
    // neither's lit top.
    {
        Scene scene;
        scene.environment = black;
        scene.background = black;
        auto floor = Mesh::create(PlaneGeometry::create(8.f, 8.f), surface(0.8f, 1.f, 0.f));
        floor->rotation.x = -math::PI / 2;
        floor->position.set(0.f, 0.f, 0.5f);
        scene.add(floor);
        auto panel = Mesh::create(BoxGeometry::create(1.2f, 0.6f, 0.1f), surface(0.8f, 1.f, 0.f));
        panel->position.set(-1.f, 0.3f, -0.05f);// its face at z = 0, towards the camera
        scene.add(panel);
        auto table = Mesh::create(BoxGeometry::create(1.7f, 0.06f, 1.7f), surface(0.8f, 1.f, 0.f));
        table->position.set(1.3f, 0.55f, 0.6f);
        scene.add(table);
        addLamps(scene, false, Vector3{0.f, 3.f, -0.4f}, Vector3{}, 28.f, 12.f);

        PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
        camera.position.set(0.f, 0.45f, 4.f);
        camera.lookAt(Vector3{0.f, 0.45f, 0.f});
        camera.updateMatrixWorld();
        // The floor in front of the panel, the middle of the panel's face, and
        // the floor under the table, half a metre and more inside its shadow.
        const Vector3 litFloor{-1.f, 0.f, 1.2f}, panelFace{-1.f, 0.3f, 0.f}, underTable{1.3f, 0.f, 0.7f};

        // Measured, of the lit floor: the face 0.36, the shadow 0.14 with the
        // probes; both 0 when the hits are unlit.
        const auto bounceCheck = [&](bool probes) {
            renderer.setProbeGI(probes);
            const auto img = frame(scene, camera, probes ? kProbeFrames : kSettleFrames,
                                   probes ? "bounce_probes_on" : "bounce_probes_off");
            const double lit = patchAt(img, camera, litFloor, 10, 3);
            const double face = patchAt(img, camera, panelFace, 14, 5);
            const double shade = patchAt(img, camera, underTable, 12, 3);
            std::snprintf(line, sizeof line,
                          "bounce, probe GI %s: lit floor %.4f, panel face %.4f (%.3f of it, > 0.1), "
                          "floor under the table %.4f (%.3f of it, %s)",
                          probes ? "on" : "off", lit, face, face / std::max(lit, 1e-6), shade,
                          shade / std::max(lit, 1e-6), probes ? "> 0.04" : "< 0.01");
            check(lit > 0.1 && face > 0.1 * lit && (probes ? shade > 0.04 * lit : shade < 0.01 * lit), line);
        };
        bounceCheck(false);
        bounceCheck(true);
    }

    if (vulkan::validationActive()) {
        const std::uint32_t errors = vulkan::validationErrorCount() - errorsBefore;
        std::snprintf(line, sizeof line, "validation errors: %u", errors);
        check(errors == 0, line);
    }

    std::printf("hit lamps: %d failed\n", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
