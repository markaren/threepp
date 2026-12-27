// VulkanInstanceSway_test — InstancedMesh::sway on the GPU is the picture of
// the same shear written into the instance matrices.
//
// A swaying mesh keeps its instance matrices at rest: the vertex shaders shear
// what they draw and a compute pass writes the same shear into the swaying TLAS
// instances (VulkanCoreSway.cpp, instance_sway.comp). The reference here is the
// same shear (vulkan::sway, the CPU mirror of the shader) written into a copy of
// the scene's instance matrices every frame, which is how a scene moved its
// plants before.
//
// The scene: two instanced meshes of upright cards on a floor, a low sun
// casting their shadows across it, an overlay line behind them (so the overlay's
// depth prepass draws the scene) and a secondary view from the side.
//
//   1. Calm (strength 0) is the scene without sway, byte for byte.
//   2. A gust: the swayed pictures (primary and secondary view) match the
//      reference's, the motion vectors match, and both differ from the rest
//      picture (so the comparison can fail). A mesh hidden and shown again on the
//      way does the same.
//   3. instanceSwayCheck: the GPU rows match the CPU reference, and the TLAS
//      instances match the rest transforms sheared by them.
//   4. A held clock reports no motion.
//   5. The same with the GPU instance producers on.
//   6. Sway removed at runtime: the rest picture again, rows and TLAS at rest.
//   7. No camera is updated by two threads at once, nor the primary's by any
//      thread but the one that renders. (The two chains of a view's prep both
//      updated it, so 3 of 15 runs of this test without ray tracing had one
//      frame drawn or reprojected with a half-inverted view matrix.)
//   8. Virtualized plants are not cut off where they lean: posts dense enough
//      to be drawn from clusters stand outside the frame, and behind a wall, at
//      rest and lean into the picture. Every pixel shows the same instance as
//      with virtualized geometry off. (The cluster culls tested the spheres
//      where the posts stand at rest.)
//   9. No validation errors.
//
// With THREEPP_VULKAN_NO_RT=1 the shadows are shadow maps and there is no TLAS.
//
// Plain exit-code program, like the other renderer tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available.

#include "threepp/threepp.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/renderers/vulkan/SwayMotion.hpp"
#include "threepp/renderers/vulkan/ValidationReport.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 640, kH = 400;
    constexpr int kViewW = 320, kViewH = 240;
    constexpr int kFrames = 12;
    constexpr float kT0 = 4.2f;
    constexpr float kZero = 5e-4f;// NDC; a pixel is 2/640 = 0.0031

    using vktest::check;
    using vktest::failures;

    // Counts, while watched, the updates of its world matrices that began
    // during another one and those made off the thread it was built on. An
    // update takes 0.2 ms longer then, so that two at once do meet.
    struct WatchedCamera: PerspectiveCamera {
        using PerspectiveCamera::PerspectiveCamera;
        std::atomic<bool> watched{false};
        std::atomic<int> updates{0}, overlapping{0}, elsewhere{0};

        void updateMatrixWorld(bool force = false) override {
            if (!watched) return PerspectiveCamera::updateMatrixWorld(force);
            ++updates;
            if (std::this_thread::get_id() != home_) ++elsewhere;
            if (running_.fetch_add(1) > 0) ++overlapping;
            const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
            while (std::chrono::steady_clock::now() < until) {}
            PerspectiveCamera::updateMatrixWorld(force);
            running_.fetch_sub(1);
        }

    private:
        std::thread::id home_ = std::this_thread::get_id();
        std::atomic<int> running_{0};
    };

    InstanceSway cardSway() {
        InstanceSway s;
        s.lean      = 0.22f;
        s.flutter   = 0.04f;
        s.flutterHz = 1.7f;
        s.pivot.set(0.f, 0.f, 0.f);
        return s;
    }

    SceneWind windAt(float t, float strength) {
        SceneWind w;
        w.toward.set(1.f, 0.35f);
        w.strength = strength;
        w.time     = t;
        return w;
    }

    struct Rig {
        std::shared_ptr<Scene> scene;
        std::vector<std::shared_ptr<InstancedMesh>> meshes;
        std::vector<std::vector<Matrix4>>           rest;
    };

    Rig makeRig(bool swaying) {
        Rig rig;
        rig.scene             = Scene::create();
        rig.scene->background = Color(0.35f, 0.45f, 0.6f);
        auto sun              = DirectionalLight::create(Color(0xfff0dd), 3.f);
        sun->position.set(-4.f, 3.f, 2.f);
        sun->castShadow = true;
        rig.scene->add(sun);
        rig.scene->add(AmbientLight::create(Color(0xffffff), 0.35f));

        auto floorMat   = MeshStandardMaterial::create();
        floorMat->color = Color(0x8a8378);
        auto floor      = Mesh::create(PlaneGeometry::create(14.f, 14.f), floorMat);
        floor->rotation.x    = -math::PI / 2;
        floor->receiveShadow = true;
        rig.scene->add(floor);

        auto card = BoxGeometry::create(0.09f, 1.0f, 0.03f);
        card->translate(0.f, 0.5f, 0.f);// the foot at the geometry's origin
        for (int part = 0; part < 2; ++part) {
            auto mat       = MeshStandardMaterial::create();
            mat->color     = part == 0 ? Color(0x4f8a2c) : Color(0xa36b2a);
            mat->roughness = 0.8f;
            constexpr int kCount = 24;
            auto mesh = InstancedMesh::create(card, mat, kCount);
            std::vector<Matrix4> rest;
            for (int i = 0; i < kCount; ++i) {
                const int col = i % 6, row = i / 6;
                const float x = -1.8f + 0.7f * float(col) + (part == 0 ? 0.f : 0.33f);
                const float z = -1.6f + 0.8f * float(row) + (part == 0 ? 0.f : 0.4f);
                Matrix4 m;
                Quaternion q;
                q.setFromAxisAngle(Vector3(0.f, 1.f, 0.f), 0.7f * float(i * 7 % 11));
                const float s = 0.8f + 0.05f * float(i * 3 % 7);
                m.compose(Vector3(x, 0.f, z), q, Vector3(s, s * 1.1f, s));
                mesh->setMatrixAt(i, m);
                rest.push_back(m);
            }
            mesh->instanceMatrix()->needsUpdate();
            mesh->castShadow    = true;
            mesh->receiveShadow = true;
            if (swaying) mesh->sway = cardSway();
            rig.scene->add(mesh);
            rig.meshes.push_back(mesh);
            rig.rest.push_back(std::move(rest));
        }

        // An overlay line behind the cards: its depth test reads the overlay's
        // prepass of the swayed scene.
        auto g = BufferGeometry::create();
        g->setFromPoints(std::vector<Vector3>{{-2.6f, 0.55f, -2.1f}, {2.6f, 0.55f, -2.1f}});
        auto lm   = LineBasicMaterial::create();
        lm->color = Color(0xffffff);
        rig.scene->add(Line::create(g, lm));
        return rig;
    }

    // The reference: the sway's shear written into the instance matrices, as
    // vulkan::sway (the CPU mirror of instance_sway.comp) computes it.
    void shearByCpu(Rig& rig, const SceneWind& wind) {
        const auto sway = cardSway();
        const auto now  = vulkan::sway::instantAt(wind);
        float      wave[4][4];
        vulkan::sway::waves(wind, wave);
        for (std::size_t p = 0; p < rig.meshes.size(); ++p) {
            auto& mesh = *rig.meshes[p];
            for (std::size_t i = 0; i < rig.rest[p].size(); ++i) {
                const Matrix4& m = rig.rest[p][i];
                Vector3 foot = sway.pivot;
                foot.applyMatrix4(m);
                float own[4];
                vulkan::sway::ownOf(sway, foot, own);// the mesh stands at the origin
                const auto k = vulkan::sway::shearAt(now, wave, foot.x, foot.z, own);
                Matrix4 shear;
                shear.set(1.f, k[0], 0.f, -k[0] * foot.y,
                          0.f, 1.f, 0.f, 0.f,
                          0.f, k[1], 1.f, -k[1] * foot.y,
                          0.f, 0.f, 0.f, 1.f);
                Matrix4 out;
                out.multiplyMatrices(shear, m);
                mesh.setMatrixAt(i, out);
            }
            mesh.instanceMatrix()->needsUpdate();
        }
    }

    struct Shot {
        std::vector<unsigned char> main, side;
        std::vector<std::uint8_t> motion, ids;
        int motionW = 0, motionH = 0;
    };

    float halfToFloat(std::uint16_t v) {
        const std::uint32_t sign = std::uint32_t(v >> 15) << 31;
        const std::int32_t exp = (v >> 10) & 0x1F;
        const std::uint32_t man = v & 0x3FF;
        std::uint32_t bits;
        if (exp == 0) {
            float f = float(man) * 5.9604645e-8f;
            std::memcpy(&bits, &f, 4);
            bits |= sign;
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (man << 13);
        } else {
            bits = sign | (std::uint32_t(exp - 15 + 127) << 23) | (man << 13);
        }
        float out;
        std::memcpy(&out, &bits, 4);
        return out;
    }

    struct Diff {
        double mean = 0.0;// levels
        double over8 = 0.0;// share of channels more than 8 levels apart
        bool same = false;
    };

    Diff compare(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
        Diff d;
        if (a.size() != b.size() || a.empty()) return d;
        d.same = a == b;
        std::size_t far = 0;
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const int e = std::abs(int(a[i]) - int(b[i]));
            sum += e;
            if (e > 8) ++far;
        }
        d.mean = sum / double(a.size());
        d.over8 = double(far) / double(a.size());
        return d;
    }

    // Over the pixels something was hit on in both pictures (the ids differ
    // between two scenes, so only a hit is asked): how many move in either,
    // how many of those differ by more than kZero, and the largest motion in `a`.
    struct MotionDiff {
        std::size_t pixels = 0, moving = 0, apart = 0;
        float largest = 0.f;
    };

    MotionDiff compareMotion(const Shot& a, const Shot& b) {
        MotionDiff d;
        const std::size_t n = std::size_t(a.motionW) * std::size_t(a.motionH);
        if (a.motion.size() != n * 8 || b.motion.size() != n * 8 || a.ids.size() != n * 16) return d;
        const auto* ma = reinterpret_cast<const std::uint16_t*>(a.motion.data());
        const auto* mb = reinterpret_cast<const std::uint16_t*>(b.motion.data());
        const auto* ia = reinterpret_cast<const std::uint32_t*>(a.ids.data());
        const auto* ib = reinterpret_cast<const std::uint32_t*>(b.ids.data());
        for (std::size_t i = 0; i < n; ++i) {
            if (ia[i * 4] == 0u || ib[i * 4] == 0u) continue;
            ++d.pixels;
            const float ax = halfToFloat(ma[i * 4]), ay = halfToFloat(ma[i * 4 + 1]);
            const float bx = halfToFloat(mb[i * 4]), by = halfToFloat(mb[i * 4 + 1]);
            if (std::max(std::hypot(ax, ay), std::hypot(bx, by)) > kZero) {
                ++d.moving;
                if (std::hypot(ax - bx, ay - by) > kZero) ++d.apart;
            }
            d.largest = std::max(d.largest, std::hypot(ax, ay));
        }
        return d;
    }

}// namespace

int main() {
    std::printf("VulkanInstanceSway_test\n");

    auto vk = vktest::openHeadlessVulkan("VulkanInstanceSway_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;
    vktest::pinNativeOutput(renderer);
    const std::uint32_t errorsBefore = vulkan::validationErrorCount();
    const bool traced = renderer.rayTracingSupported();
    std::printf("  %s\n", traced ? "ray traced shadows" : "no ray query: shadow maps");

    WatchedCamera camera(45.f, float(kW) / float(kH), 0.1f, 100.f);
    camera.position.set(0.4f, 1.9f, 4.4f);
    camera.lookAt(0.f, 0.45f, -0.3f);
    WatchedCamera sideCamera(50.f, float(kViewW) / float(kViewH), 0.1f, 100.f);
    sideCamera.position.set(4.2f, 1.4f, 1.0f);
    sideCamera.lookAt(0.f, 0.4f, -0.2f);
    const std::uint32_t side = renderer.addView(sideCamera, kViewW, kViewH);

    double clock = 1.0;
    // `frames` frames of `rig` from a cold temporal history: `at` poses frame k.
    // With hideSome the second mesh is hidden for frames 5 to 7.
    const auto shoot = [&](Rig& rig, const std::function<void(int)>& at, bool hideSome, int frames = kFrames) {
        at(0);
        renderer.setSimTime(clock);
        vk.canvas->animateOnce([&] { renderer.render(*rig.scene, camera); });
        renderer.resetTemporalHistory();
        for (int k = 0; k < frames; ++k) {
            at(k);
            if (hideSome) rig.meshes[1]->visible = !(k >= 5 && k < 8);
            clock += 1.0 / 60.0;
            renderer.setSimTime(1.0 + double(k) / 60.0);
            vk.canvas->animateOnce([&] { renderer.render(*rig.scene, camera); });
        }
        Shot s;
        s.main = renderer.readRGBPixels();
        s.side = renderer.readViewRGBPixels(side);
        int bpp = 0, iw = 0, ih = 0, ibpp = 0;
        if (!renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Motion, s.motion, s.motionW, s.motionH, bpp))
            s.motion.clear();
        if (!renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Ids, s.ids, iw, ih, ibpp)) s.ids.clear();
        return s;
    };

    Rig sway = makeRig(true);
    Rig plain = makeRig(false);
    Rig cpu = makeRig(false);

    // ── 1. Calm ─────────────────────────────────────────────────────────────
    std::printf("\n1. calm\n");
    const Shot restShot = shoot(plain, [](int) {}, false);
    const Shot calm = shoot(sway, [&](int k) { sway.scene->wind = windAt(kT0 + k / 60.f, 0.f); }, false);
    {
        const Diff m = compare(calm.main, restShot.main), v = compare(calm.side, restShot.side);
        std::printf("  primary mean %.4f over8 %.5f; side mean %.4f over8 %.5f\n", m.mean, m.over8, v.mean, v.over8);
        check(m.same, "calm: the primary view is the rest scene byte for byte");
        check(v.same, "calm: the secondary view is the rest scene byte for byte");
    }

    // ── 2 and 5. A gust, with the GPU producers off then on ─────────────────
    for (const bool producers : {false, true}) {
        std::printf("\n%s\n", producers ? "5. a gust, GPU instance producers on" : "2. a gust");
        renderer.setGpuInstanceExpansion(producers);
        renderer.setGpuDrawGeneration(producers);
        renderer.setGpuTlasInstances(producers);
        const auto gustAt = [](int k) { return windAt(kT0 + float(k) / 60.f * 4.f, 1.f); };
        const Shot got = shoot(sway, [&](int k) { sway.scene->wind = gustAt(k); }, true);

        VulkanRenderer::InstanceSwayCheck chk;
        const bool ran = renderer.instanceSwayCheck(chk);
        std::printf("  sway check: %zu entries, %zu TLAS instances, shear diff %.2e of %.3f, transform diff %.2e\n",
                    chk.entries, chk.instances, double(chk.maxShearDiff), double(chk.maxShear),
                    double(chk.maxTransformDiff));
        check(ran && chk.entries == 48, "every instance of both meshes sways");
        check(chk.maxShear > 0.05f, "the gust shears them visibly");
        check(chk.maxShearDiff < 1e-4f, "the GPU rows are the CPU reference's");
        if (traced) {
            check(chk.instances == 48, "every swaying TLAS instance was checked");
            check(chk.maxTransformDiff < 1e-4f, "the TLAS instances are rest x shear");
        }

        const Shot want = shoot(cpu, [&](int k) { shearByCpu(cpu, gustAt(k)); }, true);
        const Diff m = compare(got.main, want.main), v = compare(got.side, want.side);
        const Diff nullM = compare(got.main, restShot.main), nullV = compare(got.side, restShot.side);
        const MotionDiff md = compareMotion(got, want);
        std::printf("  vs CPU matrices: primary mean %.4f over8 %.5f; side mean %.4f over8 %.5f\n", m.mean, m.over8,
                    v.mean, v.over8);
        std::printf("  vs rest:         primary mean %.4f over8 %.5f; side mean %.4f over8 %.5f\n", nullM.mean,
                    nullM.over8, nullV.mean, nullV.over8);
        std::printf("  motion: %zu hit pixels, %zu moving, %zu of them apart, largest %.5f NDC\n", md.pixels,
                    md.moving, md.apart, double(md.largest));
        check(nullM.over8 > 0.01 && nullV.over8 > 0.01, "the gust changes the picture (the comparison can fail)");
        check(m.over8 < 0.002 && m.mean < 0.35, "the primary view matches the CPU matrices'");
        check(v.over8 < 0.002 && v.mean < 0.35, "the secondary view matches the CPU matrices'");
        check(md.moving > 1000 && md.largest > 4 * kZero, "the swaying instances report motion");
        check(md.apart <= md.moving / 50, "the motion vectors match the CPU matrices'");
    }
    renderer.setGpuInstanceExpansion(false);
    renderer.setGpuDrawGeneration(false);
    renderer.setGpuTlasInstances(false);

    // ── 4. A held clock ─────────────────────────────────────────────────────
    std::printf("\n4. a held clock\n");
    {
        const Shot held = shoot(sway, [&](int) { sway.scene->wind = windAt(kT0, 1.f); }, false);
        const MotionDiff md = compareMotion(held, held);
        std::printf("  %zu hit pixels, largest motion %.5f NDC\n", md.pixels, double(md.largest));
        check(md.pixels > 1000 && md.largest < kZero, "a held clock reports no motion");
    }

    // ── 6. Sway removed at runtime ──────────────────────────────────────────
    // The instances that stood leaning move back, so they count as moving for
    // some frames (the shadow cache redraws them): the picture is compared
    // once those have passed.
    std::printf("\n6. sway removed\n");
    {
        constexpr int kSettle = 64;
        for (auto& m : sway.meshes) m->sway.reset();
        const Shot removed = shoot(sway, [&](int k) { sway.scene->wind = windAt(kT0 + k / 60.f, 1.f); }, false, kSettle);
        VulkanRenderer::InstanceSwayCheck chk;
        const bool ran = renderer.instanceSwayCheck(chk);
        const Shot still = shoot(plain, [](int) {}, false, kSettle);
        const Diff m = compare(removed.main, still.main), v = compare(removed.side, still.side);
        std::printf("  primary mean %.4f over8 %.5f; side mean %.4f over8 %.5f; shear %.3f, transform diff %.2e\n",
                    m.mean, m.over8, v.mean, v.over8, double(chk.maxShear), double(chk.maxTransformDiff));
        check(ran && chk.maxShear == 0.f && chk.maxTransformDiff < 1e-6f, "removed sway shears nothing");
        check(m.over8 < 0.001 && v.over8 < 0.001, "removed sway: the rest picture");
    }

    // ── 7. One update of a camera at a time ─────────────────────────────────
    std::printf("\n7. camera updates\n");
    {
        camera.watched = sideCamera.watched = true;
        shoot(plain, [](int) {}, false);
        camera.watched = sideCamera.watched = false;
        std::printf("  primary: %d updates, %d during another, %d on another thread; side: %d updates, %d during another\n",
                    camera.updates.load(), camera.overlapping.load(), camera.elsewhere.load(),
                    sideCamera.updates.load(), sideCamera.overlapping.load());
        check(camera.updates > 0 && sideCamera.updates > 0, "both cameras' updates were watched");
        check(camera.overlapping == 0 && sideCamera.overlapping == 0, "no camera is updated by two threads at once");
        check(camera.elsewhere == 0, "the primary's camera is updated on the render thread only");
    }

    // ── 8. Virtualized plants ───────────────────────────────────────────────
    std::printf("\n8. virtualized plants\n");
    {
        // Rows of posts along the view, each 2.5 m tall: the rows left and right stand outside the frame, the ones
        // in the middle behind a wall. The wind is along x. Two meshes, since the draw build hands the clusters of
        // one with 64 instances or more over on a path of its own.
        auto tall = Scene::create();
        tall->background = Color(0.35f, 0.45f, 0.6f);
        tall->add(AmbientLight::create(Color(0xffffff), 1.f));
        auto post = BoxGeometry::create(0.06f, 2.5f, 0.06f, 2, 60, 2);// 976 triangles
        post->translate(0.f, 1.25f, 0.f);
        InstanceSway bend;
        bend.lean = 0.6f;
        std::vector<std::shared_ptr<InstancedMesh>> rows;
        for (const int deep : {6, 11}) {
            std::vector<Matrix4> feet;
            for (const float x : {-3.f, -2.7f, -0.2f, 0.1f, 2.7f, 3.f}) {
                for (int k = 0; k < deep; ++k)
                    feet.push_back(Matrix4().makeTranslation(deep == 6 ? x : x + 0.1f, 0.f, -0.6f * float(k) / float(deep)));
            }
            auto posts = InstancedMesh::create(post, MeshStandardMaterial::create(), feet.size());
            for (std::size_t k = 0; k < feet.size(); ++k) posts->setMatrixAt(k, feet[k]);
            posts->instanceMatrix()->needsUpdate();
            tall->add(posts);
            rows.push_back(posts);
        }
        auto wall = Mesh::create(BoxGeometry::create(0.8f, 3.f, 0.05f), MeshStandardMaterial::create());
        wall->position.set(0.f, 1.5f, 0.6f);
        tall->add(wall);
        PerspectiveCamera front(40.f, float(kW) / float(kH), 0.1f, 100.f);
        front.position.set(0.f, 1.3f, 3.6f);

        renderer.setVirtualizedCacheDir("");
        const float px = renderer.virtualizedErrorPx();
        renderer.setVirtualizedErrorPx(0.f);// the mesh's own triangles, so that a pixel can only differ by the cull
        // Which instance each pixel shows, 40 frames into the same wind, or with posts that stand (strength 0).
        renderer.setOcclusionCulling(false);
        const auto shown = [&](bool virtualized, float strength) {
            renderer.setVirtualizedGeometry(virtualized);
            for (auto& posts : rows) {
                posts->sway.reset();
                if (strength > 0.f) posts->sway = bend;
            }
            for (int k = 0; k < 40; ++k) {
                tall->wind = windAt(kT0 + float(k) / 60.f, strength);
                renderer.setSimTime(1.0 + double(k) / 60.0);
                vk.canvas->animateOnce([&] { renderer.render(*tall, front); });
                if (virtualized && k == 0) renderer.waitForVirtualization();
            }
            std::vector<std::uint8_t> raw;
            int w = 0, h = 0, bpp = 0;
            std::vector<std::uint32_t> out;
            if (!renderer.readGBufferAOV(VulkanRenderer::GBufferAOV::Ids, raw, w, h, bpp) || bpp != 16) return out;
            const auto* id = reinterpret_cast<const std::uint32_t*>(raw.data());
            for (std::size_t i = 0; i < std::size_t(w) * std::size_t(h); ++i) out.push_back(id[i * 4]);
            return out;
        };
        // In the picture's left half (the posts that lean in from outside) and its right half (those from behind
        // the wall).
        const auto apart = [](const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
            std::array<std::size_t, 2> n{};
            for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
                n[i % std::size_t(kW) < std::size_t(kW / 2) ? 0 : 1] += a[i] != b[i];
            return n;
        };
        const auto rest = shown(false, 0.f);
        const auto want = shown(false, 1.f);
        const auto moved = apart(want, rest);
        std::printf("  pixels moved by the wind, left and right: %zu and %zu\n", moved[0], moved[1]);
        check(want.size() == std::size_t(kW * kH) && rest.size() == want.size(), "the ids were read");
        check(moved[0] > 2000 && moved[1] > 2000, "the posts lean into the picture");
        // With occlusion culling the frame has two phases, and clusters are tested against what stands before them
        // (they are without it too, where thousands are in view).
        for (const bool occlusion : {false, true}) {
            std::printf("  occlusion culling %s\n", occlusion ? "on" : "off");
            renderer.setOcclusionCulling(occlusion);
            const auto still = apart(shown(true, 0.f), rest);
            const auto hidden = renderer.virtualizedStats().clustersHidden;
            const auto got = shown(true, 1.f);
            const auto stats = renderer.virtualizedStats();
            const auto wrong = apart(got, want);
            std::printf("  %u meshes from clusters, %llu clusters drawn (%llu hidden while they stand), pixels wrong: %zu and %zu\n",
                        stats.meshesDrawn, static_cast<unsigned long long>(stats.clustersVisible),
                        static_cast<unsigned long long>(hidden), wrong[0], wrong[1]);
            check(stats.meshesDrawn == 2 && got.size() == want.size(), "both meshes of posts are drawn from clusters");
            check((hidden > 0) == occlusion, occlusion ? "the wall hides clusters" : "no cluster is tested against the wall");
            check(still[0] + still[1] == 0, "standing posts: the same picture");
            check(wrong[0] == 0, "none is cut off where it leans in from outside the frame");
            check(wrong[1] == 0, "none is cut off where it leans out from behind the wall");
        }
        renderer.setOcclusionCulling(false);
        renderer.setVirtualizedErrorPx(px);
    }

    // ── 9. Validation ───────────────────────────────────────────────────────
    if (!vulkan::validationActive()) {
        std::printf("\n[note] no validation layer (THREEPP_VULKAN_VALIDATION=1 asks for it): the zero-error\n"
                    "       check is skipped.\n");
    } else {
        const std::uint32_t errs = vulkan::validationErrorCount() - errorsBefore;
        std::printf("\n[info] validation errors: %u\n", errs);
        check(errs == 0, "the sway path provokes no validation errors");
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
