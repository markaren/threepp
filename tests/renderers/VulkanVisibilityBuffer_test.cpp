// The G-buffer drawn as a visibility buffer (first which triangle each pixel
// shows, then each pixel's surface once: VisibilityPass) holds what drawing
// every mesh straight into it does: depth, normals, motion, ids and colours of
// one scene with a mesh of every kind, some of them moving. And a view that is
// full of small triangles is drawn that way without being asked.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/geometries/TorusKnotGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using AOV = VulkanRenderer::GBufferAOV;

namespace {

    constexpr int W = 480, H = 360;
    constexpr const char* kSwitch = "THREEPP_VK_VISIBILITY_BUFFER";

    template<class F>
    std::shared_ptr<Texture> texture(int size, ColorSpace space, F&& texel) {
        std::vector<unsigned char> data(static_cast<size_t>(size) * size * 4);
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const std::array<int, 4> t = texel(x, y);
                for (size_t c = 0; c < 4; ++c)
                    data[(static_cast<size_t>(y) * size + x) * 4 + c] = static_cast<unsigned char>(t[c]);
            }
        }
        auto tex = Texture::create(Image{std::move(data), static_cast<unsigned>(size), static_cast<unsigned>(size), 0});
        tex->format = Format::RGBA;
        tex->colorSpace = space;
        tex->wrapS = tex->wrapT = TextureWrapping::Repeat;
        tex->magFilter = Filter::Linear;
        tex->minFilter = Filter::LinearMipmapLinear;
        tex->generateMipmaps = true;
        tex->needsUpdate();
        return tex;
    }

    // A mesh of every kind the draw build and the vertex stage tell apart, on a wall of four by three places.
    struct World {

        Scene scene;
        PerspectiveCamera camera{40.f, float(W) / float(H), 0.1f, 200.f};
        std::shared_ptr<Mesh> mover;
        std::shared_ptr<InstancedMesh> crowd;
        std::shared_ptr<Bone> bone;

        World() {
            scene.background = Color(0x203040);
            auto sun = DirectionalLight::create(0xffffff, 3.f);
            sun->position.set(2, 4, 6);
            scene.add(sun);
            camera.position.set(0.3f, 0.4f, 11.f);
            camera.lookAt(0, 0, 0);

            const auto checks = texture(32, ColorSpace::sRGB, [](int x, int y) {
                return (x / 4 + y / 4) % 2 ? std::array<int, 4>{230, 200, 90, 255} : std::array<int, 4>{40, 90, 160, 255};
            });
            const auto bumps = texture(32, ColorSpace::Linear, [](int x, int y) {
                const float a = 0.5f * std::sin(x * 0.4f), b = 0.5f * std::cos(y * 0.4f);
                return std::array<int, 4>{int(127.5f + 127.5f * a), int(127.5f + 127.5f * b), 220, 255};
            });
            const auto dots = texture(32, ColorSpace::Linear, [](int x, int y) {
                const int on = (x % 16 - 8) * (x % 16 - 8) + (y % 16 - 8) * (y % 16 - 8) < 36 ? 255 : 0;
                return std::array<int, 4>{on, on, on, 255};
            });

            // Maps, and a second set of coordinates for one of them.
            {
                auto m = MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 0.6f}});
                m->map = checks;
                m->normalMap = bumps;
                m->roughnessMap = bumps;
                m->aoMap = dots;
                auto g = BoxGeometry::create(1.5f, 1.5f, 1.5f);
                auto uv2 = g->getAttribute<float>("uv")->array();
                for (auto& v : uv2) v *= 2.f;
                g->setAttribute("uv2", FloatBufferAttribute::create(uv2, 2));
                place(Mesh::create(g, m), 0, 0)->rotation.set(0.5f, 0.6f, 0);
            }
            // No index, colours at the vertices, flat triangles.
            {
                auto g = SphereGeometry::create(0.9f, 24, 16)->toNonIndexed();
                std::vector<float> colors;
                for (const float v : g->getAttribute<float>("position")->array()) colors.push_back(0.5f + 0.5f * v);
                g->setAttribute("color", FloatBufferAttribute::create(colors, 3));
                auto m = MeshStandardMaterial::create({{"roughness", 0.9f}});
                m->vertexColors = true;
                m->flatShading = true;
                place(Mesh::create(g, m), 1, 0);
            }
            // Mirrored, seen from both sides.
            {
                auto m = MeshStandardMaterial::create({{"color", Color(0xcc6644)}, {"metalness", 0.8f}, {"roughness", 0.4f}});
                m->side = Side::Double;
                auto mesh = place(Mesh::create(TorusKnotGeometry::create(0.6f, 0.2f, 96, 12), m), 2, 0);
                mesh->scale.set(-1, 1.2f, 1);
            }
            // The inside of a box.
            {
                auto m = MeshStandardMaterial::create({{"color", Color(0x44aa66)}});
                m->side = Side::Back;
                m->map = checks;
                place(Mesh::create(BoxGeometry::create(1.6f, 1.6f, 1.6f), m), 3, 0)->rotation.set(0.3f, -0.4f, 0);
            }
            // Instances: moving, mirrored, stretched, coloured.
            {
                auto m = MeshStandardMaterial::create({{"color", Color(0xffffff)}});
                m->normalMap = bumps;
                crowd = InstancedMesh::create(BoxGeometry::create(0.5f, 0.5f, 0.5f), m, 9);
                for (int i = 0; i < 9; ++i) crowd->setColorAt(i, Color(0.2f + 0.08f * i, 0.9f - 0.08f * i, 0.5f));
                place(crowd, 0, 1);
            }
            // Cut by a map, and a sheet with holes behind it.
            {
                auto m = MeshStandardMaterial::create({{"color", Color(0xffaa22)}});
                m->alphaMap = dots;
                m->alphaTest = 0.5f;
                m->side = Side::Double;
                place(Mesh::create(PlaneGeometry::create(1.8f, 1.8f), m), 1, 1)->rotation.y = 0.5f;
                place(Mesh::create(BoxGeometry::create(1.f, 1.f, 1.f), m), 1, 1)->position.z = -1.5f;
            }
            // A picture laid over a board, blended.
            {
                auto board = MeshStandardMaterial::create({{"color", Color(0x888888)}});
                board->map = checks;
                place(Mesh::create(BoxGeometry::create(1.8f, 1.8f, 0.2f), board), 2, 1);
                auto m = MeshStandardMaterial::create({{"color", Color(0xff2020)}});
                m->alphaMap = dots;
                m->transparent = true;
                m->opacity = 0.7f;
                m->depthWrite = false;
                m->polygonOffset = true;
                m->polygonOffsetFactor = -4.f;
                place(Mesh::create(PlaneGeometry::create(1.4f, 1.4f), m), 2, 1)->position.z = 0.101f;
            }
            // One bone.
            {
                auto g = BoxGeometry::create(0.7f, 1.6f, 0.7f, 1, 12, 1);
                const auto n = static_cast<size_t>(g->getAttribute<float>("position")->count());
                std::vector<float> weights(n * 4, 0.f);
                for (size_t i = 0; i < n; ++i) weights[i * 4] = 1.f;
                g->setAttribute("skinIndex", FloatBufferAttribute::create(std::vector<float>(n * 4, 0.f), 4));
                g->setAttribute("skinWeight", FloatBufferAttribute::create(weights, 4));
                auto m = MeshStandardMaterial::create({{"color", Color(0x9966cc)}});
                m->map = checks;
                auto mesh = SkinnedMesh::create(g, m);
                mesh->frustumCulled = false;
                bone = Bone::create();
                mesh->add(bone);
                place(mesh, 3, 1);
                scene.updateMatrixWorld(true);
                mesh->bind(Skeleton::create({bone}), *mesh->matrixWorld);
            }
            // Finer than the pixels, so drawn from clusters: textured, and a bent mirrored one that moves.
            {
                auto m = MeshStandardMaterial::create({{"color", Color(0xffffff)}, {"roughness", 0.7f}});
                m->map = checks;
                m->normalMap = bumps;
                place(Mesh::create(SphereGeometry::create(1.f, 220, 160), m), 0, 2);
                auto k = MeshStandardMaterial::create({{"color", Color(0x66bbdd)}});
                k->side = Side::Double;
                mover = place(Mesh::create(TorusKnotGeometry::create(0.6f, 0.22f, 600, 40), k), 1, 2);
                mover->scale.x = -1;
            }
            // A material that takes no light, and two materials on one mesh.
            {
                auto m = MeshBasicMaterial::create({{"color", Color(0xffffff)}});
                m->map = checks;
                place(Mesh::create(SphereGeometry::create(0.8f, 20, 12), m), 2, 2);
                auto a = MeshStandardMaterial::create({{"color", Color(0xdd3355)}});
                auto b = MeshStandardMaterial::create({{"color", Color(0x33dd99)}, {"roughness", 0.3f}});
                place(Mesh::create(BoxGeometry::create(1.2f, 1.2f, 1.2f), std::vector<std::shared_ptr<Material>>{a, b, a, b, a, b}), 3, 2)
                        ->rotation.set(0.6f, 0.5f, 0.2f);
            }
            // Behind all of it, hidden for the most part.
            auto wall = Mesh::create(PlaneGeometry::create(30, 20), MeshStandardMaterial::create({{"color", Color(0x707880)}}));
            wall->position.z = -3;
            scene.add(wall);
        }

        void pose(int frame) {
            const float t = 0.05f * static_cast<float>(frame);
            mover->rotation.set(t, 0.7f * t, 0);
            bone->rotation.z = 0.4f * std::sin(t);
            for (int i = 0; i < 9; ++i) {
                Matrix4 m;
                m.compose(Vector3(0.65f * float(i % 3 - 1), 0.65f * float(i / 3 - 1), 0.2f * std::sin(t + float(i))),
                          Quaternion().setFromAxisAngle(Vector3(0, 1, 0), t + float(i)),
                          Vector3(i % 2 ? -1.f : 1.f, 1.f, 0.6f + 0.1f * float(i)));
                crowd->setMatrixAt(i, m);
            }
            crowd->instanceMatrix()->needsUpdate();
            camera.position.x = 0.3f + 0.02f * static_cast<float>(frame);
        }

    private:
        template<class M>
        std::shared_ptr<M> place(std::shared_ptr<M> mesh, int column, int row) {
            mesh->position.set(-3.6f + 2.4f * float(column), 2.3f - 2.3f * float(row), 0);
            scene.add(mesh);
            return mesh;
        }
    };

    struct Buffers {
        std::vector<VulkanRenderer::AOVReadback> aovs;
        bool asked = false, drawnSo = false;

        [[nodiscard]] const std::vector<uint8_t>& of(AOV a) const {
            for (const auto& r : aovs)
                if (r.aov == a) return r.data;
            static const std::vector<uint8_t> none;
            return none;
        }
    };

    // The last of `frames`, drawn the one way or the other.
    std::unique_ptr<Buffers> draw(bool visibilityBuffer, bool occlusionCulling, int frames) {
        vktest::setEnv(kSwitch, visibilityBuffer ? "1" : "0");
        auto gpu = vktest::openHeadlessVulkan("VulkanVisibilityBuffer_test", W, H);
        vktest::setEnv(kSwitch, "");
        if (!gpu) return nullptr;
        vktest::pinNativeOutput(*gpu.renderer);
        gpu.renderer->setOcclusionCulling(occlusionCulling);
        World world;
        for (int i = 0; i < frames; ++i) {
            world.pose(i);
            gpu.canvas->animateOnce([&] { gpu.renderer->render(world.scene, world.camera); });
            if (i == 0) gpu.renderer->waitForVirtualization();
        }
        auto out = std::make_unique<Buffers>();
        REQUIRE(gpu.renderer->readGBufferAOVs({AOV::Depth, AOV::Normal, AOV::Motion, AOV::Ids, AOV::Albedo}, out->aovs));
        const auto stats = gpu.renderer->virtualizedStats();
        out->asked   = visibilityBuffer;
        out->drawnSo = stats.visibilityBuffer;
        CHECK(stats.meshesDrawn >= 2u);
        return out;
    }

    float half(uint16_t h) {
        const int   e = h >> 10 & 31, m = h & 1023;
        const float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), e - 25);
        return h & 0x8000 ? -v : v;
    }

    // How many pixels differ by more than `most` in any of `n` channels, the pixels that show another mesh or sky left out.
    template<class T, class F>
    size_t apart(const Buffers& a, const Buffers& b, AOV aov, int n, float most, F&& value) {
        const auto *x = reinterpret_cast<const T*>(a.of(aov).data()), *y = reinterpret_cast<const T*>(b.of(aov).data());
        const auto *i = reinterpret_cast<const uint32_t*>(a.of(AOV::Ids).data()), *j = reinterpret_cast<const uint32_t*>(b.of(AOV::Ids).data());
        const size_t stride = a.of(aov).size() / sizeof(T) / (size_t(W) * H);
        size_t count = 0;
        for (size_t p = 0; p < size_t(W) * H; ++p) {
            if (i[p * 4] != j[p * 4] || i[p * 4] == 0u) continue;
            float d = 0;
            for (int c = 0; c < n; ++c) d = std::max(d, std::abs(value(x[p * stride + c]) - value(y[p * stride + c])));
            count += d > most;
        }
        return count;
    }

}// namespace

TEST_CASE("A visibility buffer leaves the G-buffer that drawing into it does") {

    const bool occlusionCulling = GENERATE(false, true);
    INFO("occlusion culling " << (occlusionCulling ? "on" : "off"));
    const auto a = draw(false, occlusionCulling, 12);
    if (!a) SKIP("no Vulkan device");
    const auto b = draw(true, occlusionCulling, 12);
    REQUIRE(b);
    CHECK_FALSE(a->drawnSo);
    if (!b->drawnSo) SKIP("the device cannot draw one");

    constexpr size_t kPixels = size_t(W) * H;
    for (const auto* s : {a.get(), b.get()}) {
        REQUIRE(s->of(AOV::Ids).size() == kPixels * 16);
        REQUIRE(s->of(AOV::Depth).size() == kPixels * 4);
        REQUIRE(s->of(AOV::Normal).size() == kPixels * 8);
        REQUIRE(s->of(AOV::Motion).size() == kPixels * 8);
        REQUIRE(s->of(AOV::Albedo).size() == kPixels * 4);
    }
    // Which mesh is seen, the flags and the depth are the same to the bit.
    CHECK(a->of(AOV::Ids) == b->of(AOV::Ids));
    CHECK(a->of(AOV::Depth) == b->of(AOV::Depth));
    // The rest is worked out from the corners instead of handed on by the hardware, and what a pixel sees of a map at the
    // edge of a triangle comes from that triangle alone, not from the plane its neighbours go on in.
    const auto float16 = [](uint16_t v) { return half(v); };
    const auto byte    = [](uint8_t v) { return float(v); };
    CHECK(apart<uint16_t>(*a, *b, AOV::Normal, 4, 0.01f, float16) < kPixels / 100);
    CHECK(apart<uint16_t>(*a, *b, AOV::Normal, 4, 0.10f, float16) < kPixels / 1000);
    CHECK(apart<uint16_t>(*a, *b, AOV::Motion, 2, 1e-4f, float16) == 0);
    // (the depth a frame ago comes in two parts, and what one rounds the other holds: motion_prev_depth.glsl)
    const auto *m = reinterpret_cast<const uint16_t*>(a->of(AOV::Motion).data()), *n = reinterpret_cast<const uint16_t*>(b->of(AOV::Motion).data());
    size_t strayed = 0;
    for (size_t p = 0; p < kPixels * 4; p += 4) strayed += std::abs(half(m[p + 2]) + half(m[p + 3]) - half(n[p + 2]) - half(n[p + 3])) > 1e-5f;
    CHECK(strayed == 0);
    CHECK(apart<uint8_t>(*a, *b, AOV::Albedo, 4, 3.f, byte) < kPixels / 100);
    CHECK(apart<uint8_t>(*a, *b, AOV::Albedo, 4, 40.f, byte) < kPixels / 1000);
}

TEST_CASE("A view full of small triangles is drawn as a visibility buffer") {

    auto gpu = vktest::openHeadlessVulkan("VulkanVisibilityBuffer_test", 240, 180);
    if (!gpu) SKIP("no Vulkan device");
    vktest::pinNativeOutput(*gpu.renderer);
    gpu.renderer->setVirtualizedErrorPx(0.f);// every triangle there is

    Scene scene;
    auto sun = DirectionalLight::create(0xffffff, 3.f);
    sun->position.set(2, 4, 6);
    scene.add(sun);
    auto ball = Mesh::create(SphereGeometry::create(1.f, 600, 400), MeshStandardMaterial::create({{"color", Color(0x4488cc)}}));
    scene.add(ball);
    PerspectiveCamera camera(45.f, 4.f / 3.f, 0.1f, 100.f);
    camera.position.z = 3.2f;

    const auto render = [&](int frames) {
        for (int i = 0; i < frames; ++i) {
            gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
            if (i == 0) gpu.renderer->waitForVirtualization();
        }
        return gpu.renderer->virtualizedStats();
    };

    auto stats = render(12);
    INFO(stats.trianglesDrawn << " triangles");
    CHECK(stats.trianglesDrawn > 100000u);
    if (!stats.visibilityBuffer) {
        vktest::setEnv(kSwitch, "1");
        auto forced = vktest::openHeadlessVulkan("VulkanVisibilityBuffer_test", 240, 180);
        vktest::setEnv(kSwitch, "");
        forced.canvas->animateOnce([&] { forced.renderer->render(scene, camera); });
        if (!forced.renderer->virtualizedStats().visibilityBuffer) SKIP("the device cannot draw one");
    }
    CHECK(stats.visibilityBuffer);

    // Drawn from its own triangles, and from clusters again: those are counted on the device, and known some frames later. It
    // stays as it is until then.
    for (const bool clusters : {false, true}) {
        gpu.renderer->setVirtualizedGeometry(clusters);
        int other = 0;
        for (int i = 0; i < 8; ++i) other += !render(1).visibilityBuffer;
        INFO("from clusters: " << clusters);
        CHECK(other == 0);
    }

    // As coarse as a pixel, and it is not worth it any more.
    gpu.renderer->setVirtualizedErrorPx(1.f);
    CHECK_FALSE(render(12).visibilityBuffer);
}

TEST_CASE("A scene with nothing in it is not drawn as a visibility buffer") {

    vktest::setEnv(kSwitch, "1");
    auto gpu = vktest::openHeadlessVulkan("VulkanVisibilityBuffer_test", 240, 180);
    vktest::setEnv(kSwitch, "");
    if (!gpu) SKIP("no Vulkan device");
    vktest::pinNativeOutput(*gpu.renderer);

    World world;// (whose bone makes the renderer list the scene anew: of plain meshes it would keep the rows, as free ones)
    Scene bare;
    const auto drawnSo = [&](Scene& scene) {
        for (int i = 0; i < 4; ++i) gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, world.camera); });
        return gpu.renderer->virtualizedStats().visibilityBuffer;
    };
    if (!drawnSo(world.scene)) SKIP("the device cannot draw one");

    // Not even where the frame before it was: its images are that frame's, and the G-buffer may have others by now.
    REQUIRE_FALSE(drawnSo(bare));
    gpu.renderer->setGbufferMsaa(4);
    CHECK_FALSE(drawnSo(bare));
    gpu.renderer->setGbufferMsaa(1);
    CHECK_FALSE(drawnSo(bare));
    CHECK(drawnSo(world.scene));
}
