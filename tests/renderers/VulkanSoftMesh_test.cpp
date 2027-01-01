// VulkanSoftMesh_test: SoftMesh as the renderer solves it on the GPU, held to the CPU solver of the same body.
//
//   a held, flexing body with a bone in it, between colliders, follows the CPU's motion, node for node;
//   the picture shows the outline the CPU's surface has, and it stands still in it when nobody steps;
//   a run repeats to the bit;
//   a body can be removed and another take its place;
//   two bodies in a moving tray press on one another as they do on the CPU;
//   a blade cuts one while it is being drawn: as many pieces as on the CPU, in the same places, and the cut face shows.
//
// CTest runs it under strict validation (tests/renderers/CMakeLists.txt): the solver is seventy passes a frame over
// device addresses, and the barriers between them are what the layer can see.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest "Skipped") when no Vulkan GPU is available.
// Headless: no window opens.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/SoftMesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 256, kH = 192;

    using vktest::check;

    std::shared_ptr<SoftMesh> makeBody() {
        SoftMesh::Params p;
        p.cells         = 12;
        p.youngsModulus = 3e4f;
        p.viscosity     = 0.01f;
        p.firmness      = [](const Vector3& x) { return x.x > 0.15f ? 20.f : 1.f; };
        auto m = SoftMesh::create(BoxGeometry::create(0.6f, 0.1f, 0.12f, 24, 4, 4), MeshStandardMaterial::create(), p);
        m->pin([](const Vector3& x) { return x.x < -0.28f; });
        SoftMesh::Collider ball;
        ball.shape  = SoftMesh::Collider::Shape::Sphere;
        ball.a.set(0.1f, -0.25f, 0.f);
        ball.radius = 0.1f;
        m->colliders.push_back(ball);
        m->place(Matrix4(), -1, {0.f, 0.5f, 0.3f});// its free end on the way up and aside
        return m;
    }

    // One sixtieth of a second of the same story for either solver.
    void tell(SoftMesh& m, int frame) {
        const float t = float(frame) / 60.f;
        m.setFrame(0, Matrix4().makeRotationZ(0.3f * std::sin(6.f * t)).setPosition(0.f, 0.05f * std::sin(9.f * t), 0.f));
        auto& muscle      = m.muscles[0];
        muscle.curvature  = 3.f * std::min(t, 1.f);
        muscle.waveNumber = 6.f;
        muscle.phase      = 12.f * t;
        muscle.stiffness  = 5e4f * std::min(2.f * t, 1.f);
        m.step(1.f / 60.f);
    }

    // Two balls in one geometry, one over the other and a little aside, in a tray that is already on its way.
    constexpr float kTraySpeed = 3.f;
    Matrix4 tray(float t) { return Matrix4().makeTranslation(kTraySpeed * t, 0.01f * std::sin(20.f * t), 0.f); }

    std::shared_ptr<SoftMesh> makePair(bool contact) {
        auto g = BufferGeometry::create();
        std::vector<float> pos, nrm, uv, part;
        std::vector<unsigned int> index;
        const auto ball = SphereGeometry::create(0.05f, 20, 14);
        for (int k = 0; k < 2; ++k) {
            const auto* p    = ball->getAttribute<float>("position");
            const auto* n    = ball->getAttribute<float>("normal");
            const auto  base = static_cast<unsigned int>(pos.size() / 3);
            for (int i = 0; i < p->count(); ++i) {
                pos.insert(pos.end(), {p->getX(i) + 0.008f * float(k), p->getY(i) + 0.051f + 0.115f * float(k), p->getZ(i) + 0.005f * float(k)});
                nrm.insert(nrm.end(), {n->getX(i), n->getY(i), n->getZ(i)});
                uv.insert(uv.end(), {0.f, 0.f});
                part.push_back(float(k));
            }
            for (int i = 0; i < ball->getIndex()->count(); ++i) index.push_back(base + ball->getIndex()->getX(i));
        }
        g->setAttribute("position", FloatBufferAttribute::create(pos, 3));
        g->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
        g->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        g->setAttribute("part", FloatBufferAttribute::create(part, 1));
        g->setIndex(index);
        SoftMesh::Params p;
        p.cells       = 8;
        p.partContact = contact;
        p.rolling     = 5.f;
        auto m        = SoftMesh::create(g, MeshStandardMaterial::create(), p);
        const int f   = m->addFrame(tray(0.f));
        const auto wall = [&](const Vector3& at, const Vector3& normal) {
            SoftMesh::Collider c;
            c.shape = SoftMesh::Collider::Shape::Plane;
            c.a     = at;
            c.b     = normal;
            c.frame = f;
            m->colliders.push_back(c);
        };
        wall({0.f, 0.f, 0.f}, {0.f, 1.f, 0.f});
        for (float s : {1.f, -1.f}) wall({s * 0.07f, 0.f, 0.f}, {-s, 0.f, 0.f}), wall({0.f, 0.f, s * 0.07f}, {0.f, 0.f, -s});
        m->place(tray(0.f), -1, {kTraySpeed, 0.f, 0.f});
        m->step(0.f);
        return m;
    }

    // How far the upper ball's middle is above the lower one's.
    float apart(const std::vector<Vector3>& n) {
        float d = 0.f;
        for (std::size_t i = 0; i < n.size(); ++i) d += (i < n.size() / 2 ? -1.f : 1.f) * n[i].y;
        return 2.f * d / float(n.size());
    }

    float worst(const std::vector<Vector3>& a, const std::vector<Vector3>& b) {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float w = 0.f;
        for (std::size_t i = 0; i < a.size(); ++i) w = std::max(w, a[i].distanceTo(b[i]));
        return w;
    }

    std::string mm(float metres) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.4f mm", metres * 1000.f);
        return b;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto vk = vktest::openHeadlessVulkan("VulkanSoftMesh_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    Canvas&         canvas = *vk.canvas;
    VulkanRenderer& r      = *vk.renderer;
    vktest::pinNativeOutput(r);

    Scene scene;
    scene.background  = Color(0.f, 0.f, 0.f);
    scene.environment = vktest::constantEnv(0.8f);
    PerspectiveCamera camera(45.f, float(kW) / kH, 0.1f, 100.f);
    camera.position.set(0.f, 0.f, 1.2f);
    const auto draw = [&] { canvas.animateOnce([&] { r.render(scene, camera); }); };

    std::printf("the GPU's motion and the CPU's\n");
    auto gpu = makeBody(), cpu = makeBody();
    scene.add(gpu);
    const auto run = [&](SoftMesh& m, int frames) {
        for (int i = 0; i < frames; ++i) {
            tell(m, i);
            draw();
        }
        for (int i = 0; i < 4; ++i) draw();// what it did reaches the CPU
        return m.nodes();
    };
    const auto here = run(*gpu, 45);
    for (int i = 0; i < 45; ++i) {
        tell(*cpu, i);
        cpu->solve();
    }
    const float off = worst(here, cpu->nodes());
    float       travelled = 0.f;
    {
        const auto fresh = makeBody();
        travelled        = worst(fresh->nodes(), cpu->nodes());
    }
    check(travelled > 0.05f, "it moved " + mm(travelled));
    check(off < 5e-4f, "after 45 frames the two are within " + mm(off) + " of each other");

    std::printf("in the picture\n");
    const auto still = r.readRGBPixels();
    {
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f, n = 0.f;// of what is drawn
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) {
                const std::size_t i = (std::size_t(y) * kW + x) * 3;
                if (still[i] + still[i + 1] + still[i + 2] < 90) continue;
                x0 = std::min(x0, float(x)), x1 = std::max(x1, float(x + 1)), y0 = std::min(y0, float(y)), y1 = std::max(y1, float(y + 1)), n += 1.f;
            }
        const float half = std::tan(22.5f * 3.14159265f / 180.f);
        float u0 = 1e9f, v0 = 1e9f, u1 = -1e9f, v1 = -1e9f;// of the CPU's surface through the same camera
        const auto* p = cpu->geometry()->getAttribute<float>("position");
        for (int i = 0; i < p->count(); ++i) {
            const float per = 0.5f * kH / (half * (1.2f - p->getZ(i)));
            const float u = 0.5f * kW + p->getX(i) * per, v = 0.5f * kH - p->getY(i) * per;
            u0 = std::min(u0, u), u1 = std::max(u1, u), v0 = std::min(v0, v), v1 = std::max(v1, v);
        }
        u0 = std::max(u0, 0.f), v0 = std::max(v0, 0.f), u1 = std::min(u1, float(kW)), v1 = std::min(v1, float(kH));
        const float apart = std::max({std::abs(x0 - u0), std::abs(x1 - u1), std::abs(y0 - v0), std::abs(y1 - v1)});
        char text[160];
        std::snprintf(text, sizeof(text), "drawn from (%.0f, %.0f) to (%.0f, %.0f), the CPU has it from (%.1f, %.1f) to (%.1f, %.1f)", x0, y0, x1, y1, u0, v0, u1, v1);
        check(n > 500.f && apart < 3.f, text);
    }
    for (int i = 0; i < 3; ++i) draw();
    const auto later = r.readRGBPixels();
    int        changed = 0;// pixels it covers in one and not in the other: both are sampled anew each frame
    for (std::size_t i = 0; i < still.size(); i += 3) changed += (still[i] > 25) != (later[i] > 25);
    check(changed <= 40, "nobody steps it and it stands still (" + std::to_string(changed) + " pixels of its outline changed)");

    std::printf("again, as another body\n");
    scene.remove(*gpu);
    gpu.reset();
    draw();
    auto       second = makeBody();
    scene.add(second);
    const auto again = run(*second, 45);
    bool       same  = again.size() == here.size();
    for (std::size_t i = 0; same && i < here.size(); ++i) same = here[i].x == again[i].x && here[i].y == again[i].y && here[i].z == again[i].z;
    check(same, "the same run is the same to the bit");

    std::printf("two bodies in a moving tray\n");
    scene.remove(*second);
    second.reset();
    draw();
    const auto carry = [&](bool contact) {
        auto a = makePair(contact), b = makePair(contact);
        scene.add(a);
        for (int i = 1; i <= 30; ++i) {
            a->setFrame(0, tray(float(i) / 60.f));
            b->setFrame(0, tray(float(i) / 60.f));
            // The upper one squirms and the lower one lies still.
            for (auto* m : {a.get(), b.get()}) m->muscles[1].curvature = 8.f * std::sin(0.4f * float(i)), m->muscles[1].stiffness = 3e4f;
            a->step(1.f / 60.f);
            b->step(1.f / 60.f);
            draw();
            b->solve();
        }
        for (int i = 0; i < 4; ++i) draw();
        const auto n = a->nodes();
        scene.remove(*a);
        return std::pair{n, b->nodes()};
    };
    {
        const auto [onGpu, onCpu] = carry(true);
        const float d = worst(onGpu, onCpu);
        Vector3     mid;
        for (const auto& v : onGpu) mid.add(v);
        mid.multiplyScalar(1.f / float(std::max<std::size_t>(onGpu.size(), 1)));
        check(std::abs(mid.x - 0.5f * kTraySpeed) < 0.04f, "the tray took them along, to " + mm(mid.x));
        check(apart(onGpu) > 0.05f, "one lies on the other, " + mm(apart(onGpu)) + " up");
        check(d < 1e-3f, "the two solvers are within " + mm(d) + " of each other");
        const auto through = carry(false).first;
        check(apart(through) < 0.02f, "without contact it would have sunk through, to " + mm(apart(through)));
    }

    std::printf("a blade through it\n");
    {
        const auto loaf = [] {
            SoftMesh::Params p;
            p.cells         = 12;
            p.youngsModulus = 3e4f;
            p.viscosity     = 0.004f;
            auto crumb      = MeshStandardMaterial::create();
            crumb->color    = Color(0.f, 1.f, 0.f);
            p.inside        = crumb;
            auto crust      = MeshStandardMaterial::create();
            crust->color    = Color(1.f, 0.f, 0.f);
            auto               m = SoftMesh::create(BoxGeometry::create(0.48f, 0.24f, 0.24f, 30, 15, 15), crust, p);
            SoftMesh::Collider floor;
            floor.shape = SoftMesh::Collider::Shape::Plane;
            floor.a.set(0.f, -0.12f, 0.f);
            floor.b.set(0.f, 1.f, 0.f);
            m->colliders.push_back(floor);
            SoftMesh::Blade b;
            b.a.set(0.f, 0.f, -0.3f);
            b.b.set(0.f, 0.f, 0.3f);
            b.height = 0.4f;
            b.frame  = m->addFrame(Matrix4().makeTranslation(0.03f, 0.2f, 0.f));
            m->blades.push_back(b);
            return m;
        };
        // Down through it, and then to the right with what is there.
        const auto cutIt = [](SoftMesh& m, int i) {
            const float down = std::min(float(i) / 45.f, 1.f), aside = std::clamp(float(i - 50) / 30.f, 0.f, 1.f);
            m.setFrame(m.blades[0].frame, Matrix4().makeTranslation(0.03f + 0.15f * aside, 0.2f - 0.319f * down, 0.f));
            m.step(1.f / 60.f);
        };
        camera.position.set(0.6f, 0.5f, 1.1f);
        camera.lookAt(Vector3(0.f, 0.f, 0.f));
        const auto greens = [&] {
            const auto px = r.readRGBPixels();
            int        n  = 0;
            for (std::size_t i = 0; i < px.size(); i += 3) n += px[i + 1] > 60 && px[i + 1] > 2 * px[i];
            return n;
        };
        auto a = loaf(), b = loaf();
        scene.add(a);
        draw();
        const int before = greens();
        for (int i = 1; i <= 90; ++i) {
            cutIt(*a, i);
            draw();
            cutIt(*b, i);
            b->solve();
        }
        for (int i = 0; i < 4; ++i) draw();
        check(a->partCount() == 2 && b->partCount() == 2, "it is in two: " + std::to_string(a->partCount()) + " pieces, on the CPU " + std::to_string(b->partCount()));
        float d = 0.f, grown = std::abs(a->volume() - b->volume());
        for (int p = 0; p < std::min(a->partCount(), b->partCount()); ++p) {
            d     = std::max(d, a->center(p).distanceTo(b->center(p)));
            grown = std::max(grown, std::abs(a->volume(p) - b->volume(p)));
        }
        check(a->center(0).distanceTo(a->center(1)) > 0.3f, "the blade pushed them apart, to " + mm(a->center(0).distanceTo(a->center(1))));
        check(d < 4e-3f, "their middles are within " + mm(d) + " of where the CPU has them");
        check(grown < 2e-5f, "and weigh the same, to " + std::to_string(grown * 1e6f) + " cm3 of 27648");
        const int after = greens();
        check(before == 0 && after > 150, "the cut face shows: " + std::to_string(before) + " pixels of it before, " + std::to_string(after) + " after");
        scene.remove(*a);
        draw();
    }

    (void) r.readRGBPixels();// nothing left in flight
    return vktest::failures == 0 ? 0 : 1;
}
