// VulkanDofNearEdge_test: in the depth of field, how soft the edge of a thing
// slightly nearer than the focus plane is does not depend on what is behind it.
//
// A black card 2.5 half-res pixels out of focus covers the left half of the
// picture, unlit, before a wall that fills the rest. The wall is in the focus
// plane in the first picture and 12 pixels out of focus in the others.
//   * Before the wall in focus the card's edge is soft at all.
//   * Before the far wall it is as wide, to an eighth, and has no step over 0.3
//     of the contrast from one pixel to the next. Where the near field looks for
//     the card as far out as the wall's blur reaches (dof_gather.comp,
//     nearRadius) it misses it: 2.1 px with a step of 0.56, against 5.0 px
//     before the wall in focus.
//   * A striped far wall is as even next to the card as away from it. A tile or
//     two from the card the near radius falls to nothing, and there the near
//     field must not lay the half-res picture of the stripes over their blur.
// The edges are measured again under DLSS ray reconstruction, where it is there:
// the pass then runs on the upscaled picture and takes its depth from several
// samples round a pixel, on both sides of an outline (dof_depth.glsl, nearCoc).
// The clock is pinned and each picture restarts the temporal histories.
//
//   VulkanDofNearEdge_test [--shot <dir>]     writes the pictures too, as PPMs

#include "threepp/threepp.hpp"

#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int   kW = 480, kH = 270;
    constexpr float kFov = 40.f;
    constexpr float kFocus = 4.f;   // m
    constexpr float kCocInf = 40.f; // full-res px: the circle of confusion at infinity
    constexpr float kEdge = 243.3f; // px: the card's right edge
    constexpr float kCardCoc = -2.5f, kFarCoc = 12.f;// half-res px, negative in front of the focus plane
    constexpr int   kStripe = 4;    // px
    constexpr int   kFrames = 24;
    // The last reads of a picture: the one read back is the newest once frames
    // are read at a steady pace.
    constexpr int kReads = 4;

    using Pixels = std::vector<unsigned char>;

    float tanHalfFov() { return std::tan(math::degToRad(0.5f * kFov)); }

    // Where a point is `coc` half-res px out of focus: a thin lens focused at S
    // draws a point at depth d as a disc of radius kCocInf * (1 - S / d).
    float depthOf(float coc) { return kFocus / (1.f - 2.f * coc / kCocInf); }

    // A plane facing the camera from pixel column x0 to x1, over every row.
    std::shared_ptr<Mesh> plane(float x0, float x1, float coc, float gray, bool striped) {
        const float d = depthOf(coc), px = 2.f * tanHalfFov() * d / static_cast<float>(kH);
        auto mat = MeshBasicMaterial::create();
        mat->color = Color(gray, gray, gray);
        if (striped) {
            auto tex = DataTexture::create(std::vector<unsigned char>{255, 255, 255, 255, 0, 0, 0, 255}, 2, 1);
            tex->format = Format::RGBA;
            tex->wrapS = tex->wrapT = TextureWrapping::Repeat;
            tex->magFilter = tex->minFilter = Filter::Nearest;
            tex->colorSpace = ColorSpace::Linear;
            tex->repeat.set((x1 - x0) / (2.f * kStripe), 1.f);
            tex->needsUpdate();
            mat->map = tex;
        }
        auto mesh = Mesh::create(PlaneGeometry::create((x1 - x0) * px, 1.5f * kH * px), mat);
        mesh->position.set((0.5f * (x0 + x1) - 0.5f * kW) * px, 0.f, -d);
        return mesh;
    }

    // Linear light by column, the mean over the middle half of the rows.
    std::vector<double> columns(const Pixels& p) {
        std::vector<double> out(kW, 0.0);
        for (int y = kH / 4; y < kH * 3 / 4; ++y)
            for (int x = 0; x < kW; ++x) out[x] += vktest::srgbByteToLinear(p[(static_cast<size_t>(y) * kW + x) * 3 + 1]);
        const int rows = kH * 3 / 4 - kH / 4;
        for (auto& v : out) v /= rows;
        return out;
    }

    double mean(const std::vector<double>& v, int x0, int x1) {
        double s = 0;
        for (int x = x0; x < x1; ++x) s += v[x];
        return s / (x1 - x0);
    }

    struct Edge {
        double width;// px from 10 % to 90 % of the way from the card to the wall
        double step; // the largest between two pixels, as a share of the whole
    };

    Edge edgeOf(const Pixels& p) {
        auto v = columns(p);
        const double card = mean(v, 20, 140), wall = mean(v, kW - 140, kW - 20);
        for (auto& c : v) c = (c - card) / (wall - card);
        const auto cross = [&](double level) {
            int x = 1;
            while (x < kW - 1 && v[x] < level) ++x;
            return x - (v[x] - level) / std::max(v[x] - v[x - 1], 1e-6);
        };
        double step = 0;
        for (int x = 1; x < kW; ++x) step = std::max(step, std::abs(v[x] - v[x - 1]));
        return {cross(0.9) - cross(0.1), step};
    }

    // How much of the stripes is left over columns [x0, x1): the mean difference
    // between two columns a stripe apart, as a share of the wall's light.
    double stripes(const std::vector<double>& v, int x0, int x1) {
        double s = 0;
        for (int x = x0; x < x1; ++x) s += std::abs(v[x + kStripe] - v[x]);
        return s / (x1 - x0) / mean(v, kW - 140, kW - 20);
    }

}// namespace

int main(int argc, char** argv) {
    std::string shotDir;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--shot") == 0) shotDir = argv[i + 1];

    auto vk = vktest::openHeadlessVulkan("VulkanDofNearEdge_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    auto& r = *vk.renderer;
    vktest::pinNativeOutput(r);
    r.setBloomIntensity(0.f);
    r.setSharpenStrength(0.f);
    r.toneMapping = ToneMapping::None;

    // A film gauge of 350 mm keeps the f-number of so shallow a focus above the
    // renderer's smallest, 0.1.
    PerspectiveCamera cam(kFov, static_cast<float>(kW) / kH, 0.1f, 100.f);
    cam.filmGauge = 350.f;
    cam.updateProjectionMatrix();
    const float sensorH = cam.getFilmHeight() * 1e-3f;
    const float focal = 0.5f * sensorH / tanHalfFov();
    r.setCameraExposure(focal * focal / (kCocInf * (kFocus - focal)) * (kH / sensorH) * 0.5f, 1.f / 125.f, 100.f);
    r.setFocusDistance(kFocus);
    r.setDepthOfField(true);

    const auto picture = [&](const std::string& name, float wallCoc, bool striped) {
        Scene scene;
        scene.add(plane(-0.25f * kW, 1.25f * kW, wallCoc, 0.5f, striped));
        scene.add(plane(-0.25f * kW, kEdge, kCardCoc, 0.f, false));
        r.resetTemporalHistory();
        Pixels p;
        for (int i = 0; i < kFrames; ++i) {
            r.setSimTime(static_cast<double>(i) / 60.0);
            vk.canvas->animateOnce([&] { r.render(scene, cam); });
            if (i >= kFrames - kReads) p = r.readRGBPixels();
        }
        if (!shotDir.empty()) vktest::writePpm(shotDir + "/dof_near_edge_" + name + ".ppm", p, kW, kH);
        return p;
    };

    const auto gateEdge = [&](const std::string& resolver) {
        const Edge onFocus = edgeOf(picture(resolver + "_focus", 0.f, false));
        const Edge onFar = edgeOf(picture(resolver + "_far", kFarCoc, false));
        std::printf("[%s] 10-90 %% width and largest step: before the wall in focus %.2f px, %.2f; before the far one %.2f px, %.2f\n",
                    resolver.c_str(), onFocus.width, onFocus.step, onFar.width, onFar.step);
        check(onFocus.width > 3.0, "the card's edge is soft before a wall in focus");
        check(std::abs(onFar.width / onFocus.width - 1.0) < 0.125, "and as wide before a wall far out of focus");
        check(onFar.step < 0.3, "with no hard step in it");
    };
    gateEdge("taa");

    const auto wall = columns(picture("stripes", kFarCoc, true));
    const double away = stripes(wall, kW - 140, kW - 20);
    double beside = 0;
    for (int x = static_cast<int>(kEdge) + 10; x < kEdge + 50; x += 2) beside = std::max(beside, stripes(wall, x, x + 2 * kStripe));
    std::printf("[stripes] of a striped far wall's contrast %.3f remains beside the card, %.3f away from it\n", beside, away);
    check(beside < away + 0.05, "the far wall is blurred as evenly beside the card");

    if (r.dlssAvailable() && r.dlssRayReconstructionAvailable()) {
        r.setRenderScale(0.67f);
        r.setDlss(true);
        r.setDlssRayReconstruction(true);
        gateEdge("dlss-rr");
        check(r.dlss() && r.dlssRayReconstruction(), "ray reconstruction resolved those frames");
    } else {
        std::printf("[dlss-rr] not available here\n");
    }

    std::printf(vktest::failures == 0 ? "\nOK\n" : "\n%d CHECK(S) FAILED\n", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
