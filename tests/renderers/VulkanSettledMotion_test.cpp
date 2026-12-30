// VulkanSettledMotion_test: a body counts as standing still (no motion vector)
// by what a camera sees of its movement, not by how far it moves.
//
// A physics solver leaves a body at rest trembling by some hundredths of a
// millimetre, and the renderer takes that for no movement. The limit was 0.1 mm
// a frame, whatever looked at it: through a lens of a few degrees that is more
// than a pixel. A sight that sways with the eye stands still in the picture, and
// had the eye's motion for its own until the sum of its frames passed the limit.
//
// Each case is measured frame by frame in the Motion AOV: every pixel's point is
// taken back by hand, through its body's last pose and the last camera, and held
// against the vector there, in output pixels.
//   * A body that rides along with the eye, a body that creeps, a lens drawn in,
//     a parallel projection, instances, a picture drawn at half the size, a
//     second camera close by: right in every frame.
//   * An eye that moves, in an ordinary view and a wide one: no vector is off by
//     more than the limit, a hundredth of a pixel.
//   * An eye that stands still: a body trembling at rest has no vector at all,
//     close by too, and one that creeps is never off by more than the limit
//     there, a tenth.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU.

#include "threepp/threepp.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int   kW = 960, kH = 540;
    constexpr float kNarrow = 3.f;  // degrees: 10300 pixels to the radian
    constexpr float kArm = 0.9f;    // m, from the eye to the sight
    constexpr double kRight = 0.06; // px: as good as right

    float half(std::uint16_t h) {
        const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
        const float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? 1e30f : std::ldexp(float(m + 1024), e - 25);
        return s ? -v : v;
    }

    // The bodies and the cameras of one case, and where they were last frame.
    struct Rig {

        VulkanRenderer& r;
        Canvas& canvas;
        Scene scene;
        PerspectiveCamera eye{kNarrow, float(kW) / kH, 0.05f, 100.f};
        OrthographicCamera flat{-0.08f, 0.08f, 0.045f, -0.045f, 0.05f, 100.f};
        Camera* camera = &eye;     // what the renderer draws
        Camera* seenBy = &eye;     // whose picture is measured
        std::uint32_t view = 0;    // ... and that view's handle
        std::vector<Matrix4> now, before;
        Matrix4 vpBefore;

        Rig(VulkanRenderer& r, Canvas& c): r(r), canvas(c) {
            auto light = DirectionalLight::create(0xffffff, 2.f);
            light->position.set(1.f, 2.f, 3.f);
            scene.add(light);
        }

        Matrix4 vp() {
            seenBy->updateMatrixWorld(true);
            Matrix4 inv, out;
            inv.copy(*seenBy->matrixWorld).invert();
            out.multiplyMatrices(seenBy->projectionMatrix, inv);
            return out;
        }

        struct Seen { double off = 0, longest = 0; int pixels = 0; };

        // The worst error and the longest vector over the pixels of a body.
        Seen measure() {
            std::vector<std::uint8_t> motion, depth;
            int w = 0, h = 0, bpp = 0;
            Seen e;
            if (!r.readViewGBufferAOV(view, VulkanRenderer::GBufferAOV::Motion, motion, w, h, bpp) || bpp != 8) return e;
            if (!r.readViewGBufferAOV(view, VulkanRenderer::GBufferAOV::Depth, depth, w, h, bpp) || bpp != 4) return e;
            const auto* raw = reinterpret_cast<const float*>(depth.data());
            const auto* vec = reinterpret_cast<const std::uint16_t*>(motion.data());
            const Matrix4 vpNow = vp();
            // reversed Z: the depth buffer holds 1 at the near plane, 0 at the far one
            Matrix4 back;
            back.copy(vpNow).invert();
            std::vector<Matrix4> taken(now.size());
            for (size_t k = 0; k < now.size(); ++k) {
                Matrix4 inv;
                inv.copy(now[k]).invert();
                taken[k].multiplyMatrices(before[k], inv);
            }
            for (int y = 2; y < h; y += 5) {
                for (int x = 2; x < w; x += 5) {
                    const size_t i = size_t(y) * w + x;
                    if (raw[i] <= 0.f) continue;
                    const Vector3 at(2.f * (x + 0.5f) / w - 1.f, 1.f - 2.f * (y + 0.5f) / h, 1.f - 2.f * raw[i]);
                    Vector3 p = at;
                    p.applyMatrix4(back);
                    size_t own = 0;
                    float best = 1e30f;
                    for (size_t k = 0; k < now.size(); ++k) {
                        const auto& m = now[k].elements;
                        const float q = Vector3(m[12], m[13], m[14]).distanceToSquared(p);
                        if (q < best) best = q, own = k;
                    }
                    Vector3 was = p;
                    was.applyMatrix4(taken[own]).applyMatrix4(vpBefore);
                    Vector3 is = p;// there and back again, so that both carry the same rounding
                    is.applyMatrix4(vpNow);
                    const double gotX = half(vec[i * 4]) * 0.5 * kW, gotY = half(vec[i * 4 + 1]) * 0.5 * kH;
                    e.off = std::max(e.off, std::hypot(gotX - (was.x - is.x) * 0.5 * kW, gotY - (was.y - is.y) * 0.5 * kH));
                    e.longest = std::max(e.longest, std::hypot(gotX, gotY));
                    ++e.pixels;
                }
            }
            return e;
        }
    };

    using Step = std::function<void(Rig&, int)>;

    // Runs a case and reports it over the frames from `from` on.
    Rig::Seen run(const std::string& what, VulkanRenderer& r, Canvas& c, const std::function<Step(Rig&)>& setup,
                  int frames = 16, int from = 4) {
        Rig rig(r, c);
        const Step step = setup(rig);
        Rig::Seen all;
        int least = 1 << 30;
        for (int f = 0; f < frames; ++f) {
            rig.vpBefore = rig.vp();
            rig.before = rig.now;
            step(rig, f);
            if (f == 0) rig.before = rig.now;
            c.animateOnce([&] { r.render(rig.scene, *rig.camera); });
            if (f < from) continue;
            const auto e = rig.measure();
            all.off = std::max(all.off, e.off);
            all.longest = std::max(all.longest, e.longest);
            least = std::min(least, e.pixels);
        }
        all.pixels = least;
        if (rig.view != 0) (void) r.removeView(rig.view);
        std::printf("%-44s off by %.3f px at worst; the longest vector %.3f px; %d points\n", what.c_str(), all.off, all.longest, all.pixels);
        return all;
    }

    Matrix4 pose(const Vector3& at, float angle = 0.f, float scale = 1.f) {
        Quaternion q;
        q.setFromAxisAngle(Vector3(0.3f, 1.f, 0.2f).normalize(), angle);
        Matrix4 m;
        m.compose(at, q, Vector3(scale, scale, scale));
        return m;
    }

    std::shared_ptr<Mesh> body(Rig& g, float size) {
        auto mesh = Mesh::create(BoxGeometry::create(size, size, size), MeshStandardMaterial::create());
        g.scene.add(mesh);
        g.now.resize(1);
        return mesh;
    }

    void put(Rig& g, Mesh& mesh, const Vector3& at, float angle = 0.f) {
        g.now[0] = pose(at, angle);
        Vector3 unused;
        g.now[0].decompose(mesh.position, mesh.quaternion, unused);
    }

    // How a hand sways: some hundredths of a millimetre a frame, never 0.1.
    Vector3 sway(int f) {
        return {4e-4f * std::sin(0.13f * f), 3e-4f * std::cos(0.17f * f), 0.f};
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto gpu = vktest::openHeadlessVulkan("VulkanSettledMotion_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    auto& r = *gpu.renderer;
    auto& c = *gpu.canvas;
    vktest::pinNativeOutput(r);
    using vktest::check;

    const auto right = [&](const std::string& what, const Rig::Seen& s) {
        check(s.pixels > 100 && s.off < kRight, what);
    };

    const auto riding = [](Rig& g) -> Step {
        auto sight = body(g, 0.02f);
        return [sight](Rig& g, int f) {
            g.camera->position.copy(sway(f));
            put(g, *sight, sway(f) + Vector3(0.f, 0.f, -kArm), 0.3f);
        };
    };
    right("a sight that sways with the eye", run("a sight and the eye swaying together", r, c, riding));

    r.setRenderScale(0.5f);
    right("the same drawn at half the size", run("... at render scale 0.5", r, c, riding));
    r.setRenderScale(1.f);

    r.setOrthographicSceneRendering(true);
    right("... and in a parallel projection", run("... in a parallel projection", r, c, [&](Rig& g) {
        g.camera = g.seenBy = &g.flat;
        return riding(g);
    }));
    r.setOrthographicSceneRendering(false);

    right("a body that creeps", run("a body creeping 0.03 mm a frame", r, c, [](Rig& g) -> Step {
        auto b = body(g, 0.02f);
        return [b](Rig& g, int f) { put(g, *b, {3e-5f * f, 0.f, -kArm}, 0.3f); };
    }));

    // Its matrix hardly changes, but the body is far from its origin: it swings.
    right("a long body that turns", run("a body turning about a point 5 m off", r, c, [](Rig& g) -> Step {
        auto b = body(g, 0.02f);
        b->geometry()->translate(0.f, 0.f, 5.f);
        return [b](Rig& g, int f) {
            Matrix4 turn;
            turn.makeRotationY(1.5e-5f * f);
            g.now[0].makeTranslation(0.f, 0.f, -kArm - 5.f).multiply(turn);
            Vector3 unused;
            g.now[0].decompose(b->position, b->quaternion, unused);
        };
    }));

    // In a wide view it creeps by less than shows and comes to rest; then the
    // lens is drawn in, and at last it moves: from where the last picture
    // showed it, not from where it was first held.
    right("the lens drawn in, and the body off again", run("a lens drawn in on a body come to rest", r, c, [](Rig& g) -> Step {
        auto b = body(g, 0.02f);
        return [b](Rig& g, int f) {
            g.eye.fov = f < 10 ? 50.f : kNarrow;
            g.eye.updateProjectionMatrix();
            const float x = f < 8 ? 1.1e-5f * f : f < 12 ? 7.7e-5f : 7.7e-5f + 2e-4f * (f - 11);
            put(g, *b, {x, 0.f, -kArm}, 0.3f);
        }; }, 16, 11));

    // It sets off in the very frame the lens is drawn in, by less than the wide
    // view showed. Held for that, its first step would come in the next vector.
    right("a body off as the lens is drawn in", run("a body off as the lens is drawn in", r, c, [](Rig& g) -> Step {
        auto b = body(g, 0.02f);
        return [b](Rig& g, int f) {
            g.eye.fov = f < 10 ? 50.f : kNarrow;
            g.eye.updateProjectionMatrix();
            put(g, *b, {1e-5f * std::max(0, f - 9), 0.f, -kArm}, 0.3f);
        }; }, 16, 11));

    right("instances, each by its own", run("instances creeping, one in three", r, c, [](Rig& g) -> Step {
        auto im = InstancedMesh::create(BoxGeometry::create(0.006f, 0.006f, 0.006f), MeshStandardMaterial::create(), 15);
        g.scene.add(im);
        g.now.resize(15);
        return [im](Rig& g, int f) {
            for (size_t k = 0; k < 15; ++k) {
                const float x = k % 3 ? 0.f : 3e-5f * f;
                g.now[k] = pose({float(k % 5) * 0.012f - 0.024f + x, float(k / 5) * 0.012f - 0.012f, -kArm}, 0.2f * k);
                im->setMatrixAt(k, g.now[k]);
            }
            im->instanceMatrix()->needsUpdate();
            im->computeBoundingSphere();
        };
    }));

    // Enough of them that their rows are walked in chunks.
    const auto many = [](Rig& g) {
        auto im = InstancedMesh::create(BoxGeometry::create(0.002f, 0.002f, 0.002f), MeshStandardMaterial::create(), 400);
        im->frustumCulled = false;
        g.scene.add(im);
        g.now.resize(400);
        return im;
    };
    const auto cell = [](size_t k, float x) {
        return pose({float(k % 20) * 0.004f - 0.038f + x, float(k / 20) * 0.004f - 0.038f, -kArm}, 0.2f * k);
    };
    right("many instances riding with the eye", run("400 riding with the eye, one in three creeping", r, c, [&](Rig& g) -> Step {
        auto im = many(g);
        return [im, cell](Rig& g, int f) {
            g.eye.position.copy(sway(f));
            for (size_t k = 0; k < 400; ++k) {
                g.now[k] = cell(k, k % 3 ? 0.f : 3e-5f * f);
                g.now[k].elements[12] += sway(f).x;
                g.now[k].elements[13] += sway(f).y;
                im->setMatrixAt(k, g.now[k]);
            }
            im->instanceMatrix()->needsUpdate();
        };
    }));

    // Edited row by row: one keeps moving, and another comes to rest a little
    // (under the limit) off the pose it is held at. It leaves again from where
    // it rested.
    right("a row at rest among moving ones", run("a row at rest while another moves", r, c, [&](Rig& g) -> Step {
        auto im = many(g);
        for (size_t k = 0; k < 400; ++k) {
            g.now[k] = cell(k, 0.f);
            im->setMatrixAt(k, g.now[k]);
        }
        return [im, cell](Rig& g, int f) {
            const auto set = [&](size_t k, float x) {
                g.now[k] = cell(k, x);
                im->setMatrices(k, 1, g.now[k].elements.data());
            };
            set(230, 3e-5f * f);
            if (f <= 4) set(170, 2e-6f * f);
            if (f >= 10) set(170, 8e-6f + 3e-5f * (f - 9));
        };
    }));

    // The window's camera stands well off; the second one is close.
    PerspectiveCamera wide(50.f, float(kW) / kH, 0.1f, 100.f);
    right("a second camera that is close", run("a second camera close to the body", r, c, [&](Rig& g) -> Step {
        auto b = body(g, 0.02f);
        wide.position.z = 20.f;
        g.camera = &wide;
        g.view = r.addView(g.eye, kW, kH);
        return [b](Rig& g, int f) {
            g.eye.position.copy(sway(f));
            put(g, *b, sway(f) + Vector3(0.f, 0.f, -kArm), 0.3f);
        }; }, 16, 6));

    // ── At rest ────────────────────────────────────────────────────────────────
    const auto ordinary = [](Rig& g) {
        g.eye.fov = 50.f;
        g.eye.updateProjectionMatrix();
    };
    const auto trembling = [&](float z, float much) {
        return [=](Rig& g) -> Step {
            ordinary(g);
            auto b = body(g, 1.f);
            return [=](Rig& g, int f) {
                const float s = f % 2 ? much : -much, t = f % 3 ? much : -much;
                put(g, *b, {0.5f * s, t, z}, 0.3f + 0.5f * t);
            };
        };
    };
    const auto still = [&](const std::string& what, const Rig::Seen& s) {
        check(s.pixels > 100 && s.longest == 0.0, what);
    };
    still("a body trembling at rest has no motion vector", run("a body trembling at rest, ordinary view", r, c, trembling(-6.f, 1e-5f)));
    still("... nor when it trembles more", run("... by four times as much", r, c, trembling(-6.f, 4e-5f)));
    still("... nor close by", run("... close by", r, c, trembling(-1.5f, 1e-5f)));

    // A body that creeps by less than 0.1 mm a frame, near enough to show.
    const auto creeping = [&](bool swaying) {
        return [=](Rig& g) -> Step {
            ordinary(g);
            auto b = body(g, 0.03f);
            return [=](Rig& g, int f) {
                if (swaying) g.eye.position.copy(sway(f));
                put(g, *b, {(swaying ? 3e-6f : 2e-5f) * f, 0.f, -0.3f}, 0.3f);
            };
        };
    };
    const auto within = [&](const std::string& what, const Rig::Seen& s, double limit) {
        check(s.pixels > 100 && s.off < limit, what);
    };
    within("an eye standing still: off by a tenth of a pixel at most",
           run("a body creeping past an eye at rest", r, c, creeping(false), 24), 0.105);
    within("an eye on the move: by a hundredth at most", run("... past an eye that sways", r, c, creeping(true), 40), 0.0115);

    // Straight towards a wide lens, near the picture's edge: there a body moves
    // outwards by more than it would across the middle.
    within("and so at the edge of a wide view", run("a body coming on at the edge of a wide view", r, c, [](Rig& g) -> Step {
        g.eye.fov = 100.f;
        g.eye.updateProjectionMatrix();
        auto b = body(g, 0.2f);
        return [b](Rig& g, int f) {
            g.eye.position.copy(sway(f));
            put(g, *b, {1.8f, 0.f, -1.f + 3e-6f * f}, 0.3f);
        }; }, 40), 0.0115);

    (void) r.readRGBPixels();
    std::printf("%s (%d)\n", vktest::failures ? "FAIL" : "PASS", vktest::failures);
    return vktest::failures ? 1 : 0;
}
