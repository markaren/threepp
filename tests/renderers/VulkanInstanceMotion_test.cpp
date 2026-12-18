// The motion vectors of moving instances say where each point of them was in
// the frame before.
//
// The temporal passes and the upscalers follow a surface back by its motion
// vector; where that is wrong the surface smears. Here every pixel's point is
// taken back by hand, through the matrix its object had in the last frame and
// that frame's camera, and held against the Motion AOV, in pixels.
//
// Geometry in millimetres on a mesh scaled to metres is in it: a turn changed the
// elements of its matrix, each 0.001 at most, by less than the threshold that
// stood for "at rest", and the surface turned with no motion vector at all.
//
// Plain exit-code program. Exits 42 (CTest "Skipped") without a Vulkan GPU.

#include "threepp/threepp.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 320, kH = 240;

    float half(std::uint16_t h) {
        const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
        const float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? 1e30f : std::ldexp(float(m + 1024), e - 25);
        return s ? -v : v;
    }

    Matrix4 pose(const Vector3& at, float angle = 0.f, float scale = 1.f) {
        Quaternion q;
        q.setFromAxisAngle(Vector3(0.3f, 1.f, 0.2f).normalize(), angle);
        Matrix4 m;
        m.compose(at, q, Vector3(scale, scale, scale));
        return m;
    }

    // The objects on screen as of this frame and the last, by world matrix.
    struct Rig {

        VulkanRenderer& r;
        Canvas& canvas;
        Scene scene;
        PerspectiveCamera camera{50.f, float(kW) / kH, 0.1f, 200.f};
        std::vector<Matrix4> now, before;
        Matrix4 vpBefore;

        Rig(VulkanRenderer& r, Canvas& c): r(r), canvas(c) {
            auto light = DirectionalLight::create(0xffffff, 2.f);
            light->position.set(1.f, 2.f, 3.f);
            scene.add(light);
            camera.position.z = 12.f;
        }

        void frame() {
            canvas.animateOnce([&] { r.render(scene, camera); });
        }

        Matrix4 vp() {
            camera.updateMatrixWorld();
            Matrix4 inv;
            inv.copy(*camera.matrixWorld).invert();
            Matrix4 out;
            out.multiplyMatrices(camera.projectionMatrix, inv);
            return out;
        }

        // The worst and the mean error over the pixels, px, and how many.
        struct Error { double worst = 0, mean = 0, moved = 0; int pixels = 0; };

        // What a frame may be off by: the point is rebuilt at the pixel's middle,
        // not at the jittered sample, which a large motion shows.
        static double allowed(const Error& e) { return 0.1 + 0.02 * e.moved; }

        Error measure() {
            std::vector<std::uint8_t> motion, depth;
            int w = 0, h = 0, bpp = 0;
            Error e;
            if (!r.readGBufferAOV(VulkanRenderer::GBufferAOV::Motion, motion, w, h, bpp) || bpp != 8) return e;
            if (!r.readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, depth, w, h, bpp) || bpp != 4) return e;
            std::vector<float> d(size_t(w) * h);
            const auto* raw = reinterpret_cast<const float*>(depth.data());
            VulkanRenderer::decodeDepthAOV(raw, d.size(), camera, d.data());
            const Matrix4 vpNow = vp();
            const float p00 = camera.projectionMatrix.elements[0], p11 = camera.projectionMatrix.elements[5];
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t i = size_t(y) * w + x;
                    if (raw[i] <= 0.f) continue;
                    const float nx = 2.f * (x + 0.5f) / w - 1.f, ny = 1.f - 2.f * (y + 0.5f) / h;
                    Vector3 p(nx * d[i] / p00, ny * d[i] / p11, -d[i]);
                    p.applyMatrix4(*camera.matrixWorld);
                    // whose it is: the nearest centre
                    size_t own = 0;
                    float best = 1e30f;
                    for (size_t k = 0; k < now.size(); ++k) {
                        const auto& m = now[k].elements;
                        const float q = Vector3(m[12], m[13], m[14]).distanceToSquared(p);
                        if (q < best) best = q, own = k;
                    }
                    Vector3 was = p;
                    Matrix4 inv;
                    inv.copy(now[own]).invert();
                    was.applyMatrix4(inv).applyMatrix4(before[own]);
                    Vector3 a = p, b = was;
                    a.applyMatrix4(vpNow);
                    b.applyMatrix4(vpBefore);
                    const auto* f = reinterpret_cast<const std::uint16_t*>(motion.data()) + i * 4;
                    const double wantX = (b.x - a.x) * 0.5 * w, wantY = (b.y - a.y) * 0.5 * h;
                    const double gotX = half(f[0]) * 0.5 * w, gotY = half(f[1]) * 0.5 * h;
                    const double err = std::hypot(gotX - wantX, gotY - wantY);
                    e.worst = std::max(e.worst, err);
                    e.mean += err;
                    e.moved = std::max(e.moved, std::hypot(wantX, wantY));
                    ++e.pixels;
                }
            }
            if (e.pixels) e.mean /= e.pixels;
            return e;
        }
    };

    // Runs `step` for a number of frames and measures the later ones.
    void run(const std::string& what, VulkanRenderer& r, Canvas& c, const std::function<std::function<void(Rig&, int)>(Rig&)>& setup,
             int frames = 12) {
        Rig rig(r, c);
        auto step = setup(rig);
        Rig::Error all;
        int bad = 0, seen = 0;
        for (int f = 0; f < frames; ++f) {
            rig.vpBefore = rig.vp();
            rig.before = rig.now;
            step(rig, f);
            if (rig.before.size() != rig.now.size()) {// newcomers were where they are
                const size_t n = rig.before.size();
                rig.before.resize(rig.now.size());
                for (size_t k = n; k < rig.now.size(); ++k) rig.before[k] = rig.now[k];
            }
            rig.frame();
            if (f < 4) continue;
            const auto e = rig.measure();
            ++seen;
            bad += e.worst > Rig::allowed(e);
            all.worst = std::max(all.worst, e.worst);
            all.mean = std::max(all.mean, e.mean);
            all.moved = std::max(all.moved, e.moved);
            all.pixels = std::max(all.pixels, e.pixels);
        }
        char line[256];
        std::snprintf(line, sizeof line, "%-52s off by %7.3f px at worst, %7.3f mean; moves %6.2f px, %d px seen, %d of %d frames bad",
                      what.c_str(), all.worst, all.mean, all.moved, all.pixels, bad, seen);
        vktest::check(all.pixels > 100 && bad == 0, line);
    }

    std::shared_ptr<MeshStandardMaterial> grey() { return MeshStandardMaterial::create(); }

    Vector3 slot(size_t k) { return {float(k % 5) * 2.f - 4.f, float(k / 5 % 3) * 2.f - 2.f, 0.f}; }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto gpu = vktest::openHeadlessVulkan("VulkanInstanceMotion_test", kW, kH);
    if (!gpu) return vktest::kSkipCode;
    auto& r = *gpu.renderer;
    auto& c = *gpu.canvas;
    vktest::pinNativeOutput(r);

    const auto path = [](size_t k, int f) {
        return pose(slot(k) + Vector3(0.05f * std::sin(0.7f * f + k), 0.06f * std::cos(0.9f * f + 2.f * k), 0.f), 0.08f * f + k);
    };

    run("plain meshes", r, c, [&](Rig& g) {
        std::vector<std::shared_ptr<Mesh>> m;
        for (int k = 0; k < 15; ++k) g.scene.add(m.emplace_back(Mesh::create(BoxGeometry::create(), grey())));
        g.now.resize(15);
        return [m, path](Rig& g, int f) {
            for (size_t k = 0; k < m.size(); ++k) {
                g.now[k] = path(k, f);
                Vector3 unused;
                g.now[k].decompose(m[k]->position, m[k]->quaternion, unused);
            }
        };
    });

    // How an instance's matrix is written.
    enum class Way { SetMatrixAt, SetMatrices, OneByOne };
    const auto instances = [&](size_t n, Way way, std::function<Matrix4(size_t, int)> at, std::shared_ptr<BufferGeometry> box = nullptr) {
        return [=](Rig& g) -> std::function<void(Rig&, int)> {
            auto im = InstancedMesh::create(box ? box : BoxGeometry::create(), grey(), n);
            g.scene.add(im);
            g.now.resize(std::min<size_t>(n, 15));
            return [=](Rig& g, int f) {
                for (size_t k = 0; k < n; ++k) {
                    Matrix4 m = k < 15 ? at(k, f) : pose(Vector3(0.f, 500.f + float(k % 100), float(k / 100) + 0.01f * f));
                    if (k < 15) g.now[k] = m;
                    if (way == Way::SetMatrixAt) im->setMatrixAt(k, m);
                    else im->setMatrices(k, 1, m.elements.data());
                }
                if (way == Way::SetMatrixAt) im->instanceMatrix()->needsUpdate();
                im->computeBoundingSphere();
            };
        };
    };
    run("15 instances, setMatrixAt + needsUpdate", r, c, instances(15, Way::SetMatrixAt, path));
    run("15 instances, setMatrices", r, c, instances(15, Way::SetMatrices, path));
    run("20000 instances, setMatrixAt + needsUpdate", r, c, instances(20000, Way::SetMatrixAt, path));
    run("every third instance moving", r, c, instances(15, Way::SetMatrixAt, [&](size_t k, int f) { return path(k, k % 3 ? 0 : f); }));
    run("moving every other frame", r, c, instances(15, Way::SetMatrixAt, [&](size_t k, int f) { return path(k, f / 2); }), 14);
    run("stopping and starting", r, c, instances(15, Way::SetMatrixAt, [&](size_t k, int f) { return path(k, f / 3 % 2 ? f : 0); }), 20);

    run("the instanced mesh itself moving", r, c, [&](Rig& g) {
        auto im = InstancedMesh::create(BoxGeometry::create(), grey(), 15);
        for (size_t k = 0; k < 15; ++k) im->setMatrixAt(k, pose(slot(k), float(k)));
        g.scene.add(im);
        g.now.resize(15);
        return [im](Rig& g, int f) {
            im->position.x = 0.1f * std::sin(0.8f * f);
            im->rotation.z = 0.02f * f;
            im->updateMatrixWorld(true);
            for (size_t k = 0; k < 15; ++k) {
                Matrix4 m;
                im->getMatrixAt(k, m);
                g.now[k].multiplyMatrices(*im->matrixWorld, m);
            }
        };
    });
    run("the mesh and its instances moving", r, c, [&](Rig& g) {
        auto im = InstancedMesh::create(BoxGeometry::create(), grey(), 15);
        g.scene.add(im);
        g.now.resize(15);
        return [im, path](Rig& g, int f) {
            im->position.x = 0.1f * std::sin(0.8f * f);
            im->updateMatrixWorld(true);
            for (size_t k = 0; k < 15; ++k) {
                im->setMatrixAt(k, path(k, f));
                g.now[k].multiplyMatrices(*im->matrixWorld, path(k, f));
            }
            im->instanceMatrix()->needsUpdate();
        };
    });
    run("the camera moving as well", r, c, [&](Rig& g) {
        auto step = instances(15, Way::SetMatrixAt, path)(g);
        return [step](Rig& g, int f) {
            g.camera.position.x = 0.15f * f;
            g.camera.rotation.y = 0.01f * f;
            step(g, f);
        };
    });
    run("instances added while they move", r, c, [&](Rig& g) {
        auto im = InstancedMesh::create(BoxGeometry::create(), grey(), 15);
        im->setCount(3);
        g.scene.add(im);
        g.now.resize(3);
        return [im, path](Rig& g, int f) {
            const size_t n = std::min(15, 3 + f);
            im->setCount(n);
            g.now.resize(n);
            for (size_t k = 0; k < n; ++k) im->setMatrixAt(k, g.now[k] = path(k, f));
            im->instanceMatrix()->needsUpdate();
            im->computeBoundingSphere();
        };
    });
    run("meshes coming and going beside them", r, c, [&](Rig& g) {
        auto step = instances(15, Way::SetMatrixAt, path)(g);
        auto extra = std::make_shared<std::shared_ptr<Mesh>>();
        return [step, extra](Rig& g, int f) {
            if (*extra) g.scene.remove(**extra);
            *extra = Mesh::create(BoxGeometry::create(), grey());
            (*extra)->position.y = 500.f;
            g.scene.add(*extra);
            step(g, f);
        };
    });
    run("far from the origin (2 km)", r, c, [&](Rig& g) {
        g.camera.position.x = 2000.f;
        return instances(15, Way::SetMatrixAt, [&](size_t k, int f) {
            Matrix4 m = path(k, f);
            m.elements[12] += 2000.f;
            return m;
        })(g);
    });

    // A row given to another object was never anywhere else, from the mesh's
    // first such edit on.
    run("rows re-used for new objects (placed)", r, c, [&](Rig& g) {
        auto im = InstancedMesh::create(BoxGeometry::create(), grey(), 15);
        g.now.resize(15);
        for (size_t k = 0; k < 15; ++k) im->setMatrixAt(k, g.now[k] = pose(slot(k), float(k)));
        g.scene.add(im);
        return [im](Rig& g, int f) {
            if (f < 4) return;// built and drawn before its first edit
            for (size_t k = 0; k < 15; ++k) {
                g.now[k] = pose(slot(k) + Vector3(0.2f * float((f + 1) % 2), 0.f, 0.f), float(k) + 0.3f * float((f + 1) % 2));
                im->setMatrices(k, 1, g.now[k].elements.data(), true);
            }
            g.before = g.now;
        };
    });
    run("first edit moving some rows, re-using others", r, c, [&](Rig& g) {
        auto im = InstancedMesh::create(BoxGeometry::create(), grey(), 15);
        g.now.resize(15);
        for (size_t k = 0; k < 15; ++k) im->setMatrixAt(k, g.now[k] = pose(slot(k), float(k)));
        g.scene.add(im);
        return [im](Rig& g, int f) {
            if (f < 4) return;
            for (size_t k = 0; k < 10; ++k) {// the last five are left alone
                g.now[k] = pose(slot(k) + Vector3(0.2f * float((f + 1) % 2), 0.f, 0.f), float(k) + 0.3f * float((f + 1) % 2));
                const bool placed = k < 5;
                im->setMatrices(k, 1, g.now[k].elements.data(), placed);
                if (placed) g.before[k] = g.now[k];
            }
        };
    });

    // Geometry in millimetres, as CAD files have it, scaled to metres.
    const auto mm = BoxGeometry::create(1000, 1000, 1000);
    const auto turning = [&](float perFrame) {
        return [&, perFrame](size_t k, int f) { return pose(slot(k), perFrame * f + k, 0.001f); };
    };
    run("geometry in mm, turning 0.1 rad a frame", r, c, instances(15, Way::SetMatrixAt, turning(0.1f), mm));
    run("geometry in mm, turning 0.03 rad a frame", r, c, instances(15, Way::SetMatrixAt, turning(0.03f), mm));
    run("plain meshes in mm, turning 0.03 rad a frame", r, c, [&](Rig& g) {
        std::vector<std::shared_ptr<Mesh>> m;
        for (int k = 0; k < 15; ++k) g.scene.add(m.emplace_back(Mesh::create(mm, grey())));
        g.now.resize(15);
        return [m, turning](Rig& g, int f) {
            for (size_t k = 0; k < m.size(); ++k) {
                g.now[k] = turning(0.03f)(k, f);
                g.now[k].decompose(m[k]->position, m[k]->quaternion, m[k]->scale);
            }
        };
    });

    std::printf("%s (%d)\n", vktest::failures ? "FAIL" : "PASS", vktest::failures);
    return vktest::failures ? 1 : 0;
}
