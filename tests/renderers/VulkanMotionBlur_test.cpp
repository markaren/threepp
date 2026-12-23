// VulkanMotionBlur_test: setMotionBlur does the same whichever pass resolves
// the frame (DLSS with and without Ray Reconstruction, FSR, the built-in TAA).
//
// The camera turns past a ring of checks, unlit, so the picture holds nothing
// but edges and the turn moves them all sideways by nearly the same amount. The
// width of the edges is measured across the turn and along it:
//   * across it the blur widens them, by as much as it does on the TAA path,
//     and by as much as the shutter says: of the means of sharp pictures taken
//     all through the time a shutter is open, it is closest to that one's;
//   * along it they come out as they do on the TAA path;
//   * a still camera's picture is the same byte for byte (on the TAA path to
//     two levels: with the blur on, its 8-bit rounding is done elsewhere);
//   * a secondary view (addView) has no motion blur, on any path;
//   * a fisheye picture is blurred out to its sides, which come from views of
//     their own;
//   * a narrow thing that rushes past a still background is spread over every
//     pixel of its streak, out to the ends.
// The clock is pinned and every capture restarts the temporal histories, so two
// captures differ by what is being tested and nothing else.
//
//   VulkanMotionBlur_test                  the checks above
//   VulkanMotionBlur_test --shot <dir>     and the pictures, as PPMs
//   VulkanMotionBlur_test --bench          GPU times per resolver, no checks

#include "threepp/threepp.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int   kW = 960, kH = 540;
    constexpr int   kVW = 480, kVH = 270;// the secondary view
    constexpr float kFov = 50.f;
    constexpr float kTurn = 0.05f;// radians a frame: 29 px at this field of view
    constexpr float kShutter = 0.5f;
    constexpr int   kFrames = 24;
    // The last reads of a capture: the picture read back is the newest once
    // frames are read at a steady pace.
    constexpr int kReads = 5;

    using Pixels = std::vector<unsigned char>;

    struct Resolver {
        const char* name;
        bool dlss, rr, fsr;
    };
    constexpr Resolver kTaa{"taa", false, false, false};
    constexpr Resolver kUpscalers[] = {{"dlss-rr", true, true, false},
                                       {"dlss-sr", true, false, false},
                                       {"fsr", false, false, true}};

    // Two colours of boxes, chequered, in a ring around the camera.
    void buildScene(Scene& scene) {
        constexpr int kAround = 72, kRows = 9;
        constexpr float kRadius = 10.f;
        const float side = 2.f * math::PI * kRadius / kAround;
        scene.background = Color(0.02f, 0.02f, 0.03f);
        auto box = BoxGeometry::create(side, side, 0.2f);
        const Color colours[2] = {Color(0.85f, 0.80f, 0.62f), Color(0.05f, 0.09f, 0.20f)};
        for (int c = 0; c < 2; ++c) {
            auto mat = MeshBasicMaterial::create();
            mat->color = colours[c];
            auto mesh = InstancedMesh::create(box, mat, kAround * kRows / 2);
            size_t n = 0;
            Object3D at;
            for (int row = 0; row < kRows; ++row) {
                for (int i = 0; i < kAround; ++i) {
                    if (((row + i) & 1) != c) continue;
                    const float a = 2.f * math::PI * (static_cast<float>(i) + 0.5f) / kAround;
                    at.position.set(kRadius * std::sin(a), side * static_cast<float>(row - kRows / 2),
                                    -kRadius * std::cos(a));
                    at.rotation.y = -a;
                    at.updateMatrix();
                    if (n < mesh->count()) mesh->setMatrixAt(n++, *at.matrix);
                }
            }
            mesh->frustumCulled = false;
            scene.add(mesh);
        }
    }

    // How wide the edges are, in pixels, across x or y: a ramp of L pixels
    // between two flat levels H apart has sum|d| = H and sum d^2 = H^2 / L.
    // Over the columns [x0, x1) and the middle half of the rows.
    float edgeWidth(const Pixels& p, int w, int h, bool alongX, int x0, int x1) {
        const auto luma = [&](int x, int y) {
            const auto* c = &p[(static_cast<size_t>(y) * w + x) * 3];
            return 0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2];
        };
        std::vector<float> levels;
        double sum = 0, sq = 0;
        for (int y = h / 4; y < h * 3 / 4; ++y) {
            for (int x = x0; x < x1 - 1; ++x) {
                const float v = luma(x, y);
                const float d = (alongX ? luma(x + 1, y) : luma(x, y + 1)) - v;
                sum += std::abs(d);
                sq += static_cast<double>(d) * d;
                levels.push_back(v);
            }
        }
        if (sq <= 0) return 0.f;
        const auto pct = [&](double q) {
            const auto it = levels.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(levels.size() - 1));
            std::nth_element(levels.begin(), it, levels.end());
            return *it;
        };
        const float range = pct(0.95) - pct(0.05);
        return static_cast<float>(range * sum / sq);
    }

    struct Diff {
        int max = 0;
        size_t count = 0;
    };
    Diff diff(const Pixels& a, const Pixels& b) {
        Diff d;
        if (a.empty() || a.size() != b.size()) return {255, std::max(a.size(), b.size())};
        for (size_t i = 0; i < a.size(); ++i) {
            const int v = std::abs(int(a[i]) - int(b[i]));
            d.max = std::max(d.max, v);
            d.count += v != 0;
        }
        return d;
    }

    struct Shot {
        Pixels primary, view;
        bool ok = false;// the resolver asked for is the one that ran
    };

    class Rig {
    public:
        Rig(Canvas& canvas, VulkanRenderer& r)
            : canvas_(canvas), r_(r), cam_(kFov, float(kW) / kH, 0.1f, 100.f),
              viewCam_(kFov, float(kVW) / kVH, 0.1f, 100.f) {
            buildScene(scene_);
        }

        [[nodiscard]] bool use(const Resolver& m) {
            // Off first: DLSS SR restarts its history on this hand-over only,
            // resetTemporalHistory() leaves it.
            r_.setDlss(false);
            r_.setDlss(m.dlss);
            r_.setDlssRayReconstruction(m.rr);
            r_.setFsr(m.fsr);
            return available(m);
        }

        // Ends at the same heading whatever the turn, so captures compare
        // (`past` moves that heading).
        Shot capture(const Resolver& m, float shutter, float sharpen, float turn, uint32_t view = 0, float past = 0.f) {
            (void) use(m);
            r_.setMotionBlur(shutter);
            r_.setSharpenStrength(sharpen);
            r_.resetTemporalHistory();
            Shot out;
            for (int i = 0; i < kFrames; ++i) {
                frame(kEnd + past - turn * static_cast<float>(kFrames - 1 - i), i);
                if (i < kFrames - kReads) continue;
                out.primary = r_.readRGBPixels();
                if (view) out.view = r_.readViewRGBPixels(view);
            }
            out.ok = r_.dlss() == m.dlss && r_.fsr() == m.fsr && (!m.dlss || r_.dlssRayReconstruction() == m.rr);
            return out;
        }

        void frame(float heading, int i) {
            r_.setSimTime(static_cast<double>(i) / 60.0);
            cam_.rotation.y = heading;
            viewCam_.rotation.y = heading;
            viewCam_.updateMatrixWorld();
            canvas_.animateOnce([&] { r_.render(scene_, cam_); });
        }

        VulkanRenderer& renderer() { return r_; }
        Canvas& canvas() { return canvas_; }
        PerspectiveCamera& camera() { return cam_; }
        PerspectiveCamera& viewCamera() { return viewCam_; }

    private:
        [[nodiscard]] bool available(const Resolver& m) const {
            if (m.dlss) return r_.dlssAvailable() && (!m.rr || r_.dlssRayReconstructionAvailable());
            return !m.fsr || r_.fsrAvailable();
        }

        static constexpr float kEnd = 0.7f;
        Canvas& canvas_;
        VulkanRenderer& r_;
        Scene scene_;
        PerspectiveCamera cam_, viewCam_;
    };

    std::string shotDir;
    void shot(const std::string& name, const Pixels& p, int w = kW, int h = kH) {
        if (!shotDir.empty() && !p.empty()) vktest::writePpm(shotDir + "/" + name + ".ppm", p, w, h);
    }

    float acrossTurn(const Pixels& p) { return edgeWidth(p, kW, kH, true, 0, kW); }
    float alongTurn(const Pixels& p) { return edgeWidth(p, kW, kH, false, 0, kW); }

    void gateTurn(Rig& rig, float sharpen, uint32_t view) {
        std::printf("\n[turn] sharpen %.1f: edge widths in px, without the blur and with it\n", sharpen);
        const std::string tag = sharpen > 0.f ? "_sharp" : "";

        const Shot off = rig.capture(kTaa, 0.f, sharpen, kTurn, view);
        const Shot on = rig.capture(kTaa, kShutter, sharpen, kTurn, view);
        shot(std::string("turn_taa_off") + tag, off.primary);
        shot(std::string("turn_taa_on") + tag, on.primary);
        const float taaOff = acrossTurn(off.primary), taaOn = acrossTurn(on.primary);
        const float taaAlong = alongTurn(on.primary);
        std::printf("  taa      across %5.2f -> %5.2f   along %5.2f -> %5.2f\n", taaOff, taaOn,
                    alongTurn(off.primary), taaAlong);
        check(off.ok && on.ok && taaOn > 3.f * taaOff, "taa: the blur widens the edges across the turn");
        check(!on.view.empty() && diff(off.view, on.view).max == 0, "taa: the secondary view is not blurred");

        for (const auto& m : kUpscalers) {
            const std::string name = m.name;
            if (!rig.use(m)) {
                std::printf("  %-8s not available here\n", m.name);
                continue;
            }
            const Shot a = rig.capture(m, 0.f, sharpen, kTurn, view);
            const Shot b = rig.capture(m, kShutter, sharpen, kTurn, view);
            shot("turn_" + name + "_off" + tag, a.primary);
            shot("turn_" + name + "_on" + tag, b.primary);
            const float xOff = acrossTurn(a.primary), xOn = acrossTurn(b.primary);
            const float yOff = alongTurn(a.primary), yOn = alongTurn(b.primary);
            std::printf("  %-8s across %5.2f -> %5.2f   along %5.2f -> %5.2f\n", m.name, xOff, xOn, yOff, yOn);
            check(a.ok && b.ok, name + ": it resolved the frames");
            check(std::abs(xOn / taaOn - 1.f) < 0.15f, name + ": as wide across the turn as on the TAA path");
            check(std::abs(yOn / taaAlong - 1.f) < 0.15f, name + ": and along it");
            check(!b.view.empty() && diff(a.view, b.view).max == 0, name + ": the secondary view is not blurred");
        }
    }

    // The blur against what it stands for: the mean of sharp pictures, the camera
    // still in each, at headings spread evenly over the time the shutter is open
    // (half of it to either side of the frame's own).
    void gateLength(Rig& rig) {
        std::printf("\n[length] the shutter whose mean of sharp pictures the blur is closest to\n");
        constexpr int kPerFrame = 32, kParts = kPerFrame * 3 / 2;// over a frame and a half, evenly around the frame's own time
        const size_t bytes = static_cast<size_t>(kW) * kH * 3;
        // Sums over the middle 2, 4, 6 ... of the pictures.
        std::vector<std::vector<int>> sums(kParts / 2);
        std::vector<int> sum(bytes, 0);
        for (int half = 1; half <= kParts / 2; ++half) {
            for (const float side : {-1.f, 1.f}) {
                const float at = side * (static_cast<float>(half) - 0.5f) / kPerFrame;
                const Pixels part = rig.capture(kTaa, 0.f, 0.f, 0.f, 0, kTurn * at).primary;
                for (size_t i = 0; i < bytes; ++i) sum[i] += part[i];
            }
            sums[half - 1] = sum;
        }
        const auto off = [&](const Pixels& p, int half) {
            double d = 0;
            for (size_t i = 0; i < bytes; ++i) d += std::abs(p[i] - static_cast<double>(sums[half - 1][i]) / (2 * half));
            return d / static_cast<double>(bytes);
        };
        std::vector<Resolver> all{kTaa};
        all.insert(all.end(), std::begin(kUpscalers), std::end(kUpscalers));
        for (const float shutter : {0.5f, 1.f}) {
            const int own = static_cast<int>(std::lround(shutter * kPerFrame / 2));
            const std::string tag = shutter < 1.f ? "_half" : "_full";
            Pixels mean(bytes);
            for (size_t i = 0; i < bytes; ++i) mean[i] = static_cast<unsigned char>((sums[own - 1][i] + own) / (2 * own));
            shot("length_mean" + tag, mean);
            for (const auto& m : all) {
                if (!rig.use(m)) continue;
                const Pixels blurred = rig.capture(m, shutter, 0.f, kTurn).primary;
                shot("length_" + std::string(m.name) + tag, blurred);
                int best = 1;
                for (int half = 2; half <= kParts / 2; ++half) {
                    if (off(blurred, half) < off(blurred, best)) best = half;
                }
                const float like = 2.f * static_cast<float>(best) / kPerFrame;
                std::printf("  %-8s shutter %.2f   like %.2f   off by %.2f there, %.2f at its own\n", m.name, shutter, like,
                            off(blurred, best), off(blurred, own));
                check(std::abs(like / shutter - 1.f) < 0.15f, std::string(m.name) + ": the blur is as long as the shutter says");
            }
        }
    }

    void gateStill(Rig& rig, float sharpen) {
        std::printf("\n[still] sharpen %.1f: bytes that differ with the blur on\n", sharpen);
        std::vector<Resolver> all(std::begin(kUpscalers), std::end(kUpscalers));
        all.push_back(kTaa);
        for (const auto& m : all) {
            if (!rig.use(m)) continue;
            const Shot a = rig.capture(m, 0.f, sharpen, 0.f);
            const Shot again = rig.capture(m, 0.f, sharpen, 0.f);
            const Shot b = rig.capture(m, kShutter, sharpen, 0.f);
            const Diff floor = diff(a.primary, again.primary), d = diff(a.primary, b.primary);
            std::printf("  %-8s off/off %zu (max %d)   off/on %zu (max %d)\n", m.name, floor.count, floor.max,
                        d.count, d.max);
            const bool same = m.dlss || m.fsr ? d.max <= floor.max && d.count <= floor.count : d.max <= 2;
            check(same, std::string(m.name) + ": a still picture is unchanged");
        }
    }

    // The outer sixths of a fisheye picture are its side views'.
    void gateFisheye(Rig& rig) {
        std::printf("\n[fisheye] edge widths across the turn, in the side views' part and in the middle\n");
        auto& r = rig.renderer();
        rig.camera().fov = 100.f;
        rig.camera().updateProjectionMatrix();
        LensDistortion fe;
        fe.model = LensModel::Fisheye;
        r.setLensDistortion(fe);
        const auto sides = [](const Pixels& p) {
            return 0.5f * (edgeWidth(p, kW, kH, true, 0, kW / 6) + edgeWidth(p, kW, kH, true, kW * 5 / 6, kW));
        };
        const auto middle = [](const Pixels& p) { return edgeWidth(p, kW, kH, true, kW / 3, kW * 2 / 3); };
        float taaSides = 0.f;
        const Resolver order[] = {kTaa, kUpscalers[0], kUpscalers[1]};
        for (const auto& m : order) {
            if (!rig.use(m)) continue;
            const Shot a = rig.capture(m, 0.f, 0.f, kTurn), b = rig.capture(m, kShutter, 0.f, kTurn);
            shot(std::string("fisheye_") + m.name + "_off", a.primary);
            shot(std::string("fisheye_") + m.name + "_on", b.primary);
            const float s0 = sides(a.primary), s1 = sides(b.primary);
            std::printf("  %-8s sides %5.2f -> %5.2f   middle %5.2f -> %5.2f\n", m.name, s0, s1, middle(a.primary),
                        middle(b.primary));
            if (!m.dlss) taaSides = s1;
            check(s1 > 2.f * s0 && std::abs(s1 / taaSides - 1.f) < 0.2f,
                  std::string(m.name) + ": the side views blur with the rest of the picture");
        }
        r.setLensDistortion({});
        rig.camera().fov = kFov;
        rig.camera().updateProjectionMatrix();
    }

    // A white bar on black, 116 px on each frame, its shutter open all of the
    // time: the streak goes 58 px to either side, nearly as far as one can, and
    // the bar is over each of its pixels for a seventh of the time.
    void gateReach(Rig& rig) {
        std::printf("\n[reach] pixels of a bar's streak that stay as black as the background\n");
        auto& r = rig.renderer();
        (void) rig.use(kTaa);
        r.setMotionBlur(1.f);
        r.setSharpenStrength(0.f);
        Scene scene;
        scene.background = Color(0.f, 0.f, 0.f);
        auto white = MeshBasicMaterial::create();
        white->color = Color(1.f, 1.f, 1.f);
        PerspectiveCamera cam(kFov, float(kW) / kH, 0.1f, 100.f);
        cam.position.z = 10.f;
        const float perUnit = kH / (20.f * std::tan(math::degToRad(0.5f * kFov)));// px
        for (const bool sideways : {true, false}) {
            auto bar = Mesh::create(sideways ? BoxGeometry::create(0.3f, 4.f, 0.1f) : BoxGeometry::create(4.f, 0.3f, 0.1f), white);
            bar->frustumCulled = false;
            scene.add(bar);
            size_t bare = 0, all = 0;
            for (const float off : {-0.4f, 0.f, 0.4f, 0.8f}) {// another place in the blur's tiles each time
                r.resetTemporalHistory();
                Pixels p;
                for (int i = 0; i < kFrames; ++i) {
                    const float at = off + 2.f * static_cast<float>(i - (kFrames - 1));
                    bar->position.set(sideways ? at : 0.f, sideways ? 0.f : at, 0.f);
                    r.setSimTime(static_cast<double>(i) / 60.0);
                    rig.canvas().animateOnce([&] { r.render(scene, cam); });
                    if (i >= kFrames - kReads) p = r.readRGBPixels();
                }
                shot(std::string("reach_") + (sideways ? "x" : "y") + std::to_string(static_cast<int>(off * 10.f)), p);
                const int cx = kW / 2 + static_cast<int>(std::lround(sideways ? off * perUnit : 0.f));
                const int cy = kH / 2 - static_cast<int>(std::lround(sideways ? 0.f : off * perUnit));
                for (int along = -52; along <= 52; ++along) {
                    for (int across = -60; across <= 60; ++across) {
                        const int x = cx + (sideways ? along : across), y = cy + (sideways ? across : along);
                        bare += p[(static_cast<size_t>(y) * kW + x) * 3 + 1] < 12;
                        ++all;
                    }
                }
            }
            scene.remove(*bar);
            const double share = 100.0 * static_cast<double>(bare) / static_cast<double>(all);
            std::printf("  %-8s %.2f %%\n", sideways ? "sideways" : "upwards", share);
            check(share < 0.1, std::string(sideways ? "sideways" : "upwards") + ": the streak has no holes");
        }
        r.setMotionBlur(0.f);
    }

    // Medians over a steady turn: the frame, and its finalize pass (the TAA
    // path's is part of the resolve).
    void bench(Rig& rig) {
        const auto median = [](std::vector<float>& v) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.f : v[v.size() / 2];
        };
        std::vector<Resolver> all(std::begin(kUpscalers), std::end(kUpscalers));
        all.push_back(kTaa);
        for (const auto& m : all) {
            if (!rig.use(m)) continue;
            for (const float shutter : {0.f, kShutter}) {
                rig.renderer().setMotionBlur(shutter);
                std::vector<float> total, last;
                for (int i = 0; i < 700; ++i) {
                    rig.frame(kTurn * static_cast<float>(i), i);
                    if (i < 100) continue;
                    const auto t = rig.renderer().lastFrameTimings();
                    total.push_back(t.gpuTotalMs);
                    for (const auto& p : t.passes)
                        if (p.view == 0 && p.name == (m.dlss || m.fsr ? "finalize" : "taa")) last.push_back(p.gpuMs);
                }
                (void) rig.renderer().readRGBPixels();
                std::printf("bench %-8s blur %.1f  frame %.4f ms  finalize %.4f ms\n", m.name, shutter, median(total),
                            median(last));
            }
        }
    }

}// namespace

int main(int argc, char** argv) {
    bool benchOnly = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shot") == 0 && i + 1 < argc) shotDir = argv[++i];
        else if (std::strcmp(argv[i], "--bench") == 0) benchOnly = true;
    }

    // Every pass here once more under the validation layer, where it is
    // installed: an error it reports fails the run.
    if (!benchOnly) {
        vktest::setEnv("THREEPP_VULKAN_VALIDATION", "1");
        vktest::setEnv("THREEPP_VULKAN_STRICT_VALIDATION", "1");
    }

    auto vk = vktest::openHeadlessVulkan("VulkanMotionBlur_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    auto& r = *vk.renderer;
    r.setAutoExposure(false);
    r.setRenderScale(0.67f);

    Rig rig(*vk.canvas, r);
    if (benchOnly) {
        bench(rig);
        return 0;
    }

    rig.frame(0.f, 0);// a view shares passes the first frame makes
    const uint32_t view = r.addView(rig.viewCamera(), kVW, kVH);
    check(view != 0, "addView returned a handle");
    for (const float sharpen : {0.f, 0.5f}) gateTurn(rig, sharpen, view);
    (void) r.removeView(view);
    gateLength(rig);
    for (const float sharpen : {0.f, 0.5f}) gateStill(rig, sharpen);
    gateFisheye(rig);
    gateReach(rig);
    (void) r.readRGBPixels();

    std::printf(vktest::failures == 0 ? "\nOK\n" : "\n%d CHECK(S) FAILED\n", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
