// A mesh with a negative scale is drawn right side out.
//
// A mirrored matrix turns every triangle's winding round, so a single-sided
// mesh lost its near faces to the cull and showed the inside of its far ones:
// depth, normals and labels from the wrong side of the object, where a lidar
// beam met the near one. A double-sided mesh kept its faces and shaded them
// with the normal turned inwards.
//
// The box here is its own mirror image, so a mirrored one has to give the same
// G-buffer as the plain one.

#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 96, kH = 96;

    struct Picture {
        std::vector<float> depth;
        std::vector<std::uint8_t> normal;
        std::vector<unsigned char> rgb;
    };

    Picture take(vktest::HeadlessVulkan& gpu, const std::shared_ptr<Object3D>& object) {

        Scene scene;
        scene.background = Color(0x000000);
        auto light = DirectionalLight::create(0xffffff, 3.f);
        light->position.set(1.f, 2.f, 3.f);
        light->castShadow = true;
        scene.add(light);
        object->castShadow = true;
        scene.add(object);
        auto floor = Mesh::create(BoxGeometry::create(8, 0.1f, 8), MeshStandardMaterial::create());
        floor->position.y = -1.5f;
        floor->receiveShadow = true;
        scene.add(floor);

        PerspectiveCamera camera(45.f, 1.f, 0.1f, 100.f);
        camera.position.set(0.f, 2.f, 6.f);
        camera.lookAt(0.f, 0.f, 0.f);

        for (int i = 0; i < 8; ++i) gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });

        Picture out;
        std::vector<std::uint8_t> raw;
        int w = 0, h = 0, bpp = 0;
        REQUIRE(gpu.renderer->readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, raw, w, h, bpp));
        REQUIRE(bpp == 4);
        out.depth.resize(size_t(w) * h);
        VulkanRenderer::decodeDepthAOV(reinterpret_cast<const float*>(raw.data()), out.depth.size(), camera, out.depth.data());
        REQUIRE(gpu.renderer->readGBufferAOV(VulkanRenderer::GBufferAOV::Normal, out.normal, w, h, bpp));
        out.rgb = gpu.renderer->readRGBPixels();
        scene.remove(*object);
        return out;
    }

    void checkSame(const Picture& a, const Picture& b) {

        REQUIRE(a.depth.size() == b.depth.size());
        size_t deep = 0;
        for (size_t i = 0; i < a.depth.size(); ++i) deep += std::abs(a.depth[i] - b.depth[i]) > 0.01f;
        CHECK(deep < a.depth.size() / 200);// an edge pixel or two

        REQUIRE(a.normal.size() == b.normal.size());
        size_t turned = 0;
        for (size_t i = 0; i < a.normal.size(); ++i) turned += a.normal[i] != b.normal[i];
        CHECK(turned < a.normal.size() / 50);

        REQUIRE(a.rgb.size() == b.rgb.size());
        double sum = 0;
        for (size_t i = 0; i < a.rgb.size(); ++i) sum += std::abs(int(a.rgb[i]) - int(b.rgb[i]));
        const double mean = sum / static_cast<double>(a.rgb.size());
        INFO("mean difference " << mean);
        CHECK(mean < 1.0);
    }

}// namespace

TEST_CASE("Vulkan: a mirrored mesh is drawn like the one it mirrors") {

    auto gpu = vktest::openHeadlessVulkan("VulkanMirroredMesh_test", kW, kH);
    if (!gpu) SKIP("no Vulkan device");
    vktest::pinNativeOutput(*gpu.renderer);

    for (const Side side : {Side::Front, Side::Back, Side::Double}) {

        INFO("side " << static_cast<int>(side));
        auto material = MeshStandardMaterial::create();
        material->side = side;
        const auto box = BoxGeometry::create(2, 2, 2);

        // Taken anew before each mirrored one: the bounced light goes on
        // settling from picture to picture.
        auto plain = take(gpu, Mesh::create(box, material));
        const float nearest = *std::min_element(plain.depth.begin(), plain.depth.end());
        if (side != Side::Back) CHECK(nearest < 5.5f);// the near faces are there

        for (const Vector3& scale : {Vector3(-1, 1, 1), Vector3(1, 1, -1), Vector3(-1, -1, -1), Vector3(-1, -1, 1)}) {
            INFO("scale " << scale.x << ", " << scale.y << ", " << scale.z);
            auto mesh = Mesh::create(box, material);
            mesh->scale.copy(scale);
            plain = take(gpu, Mesh::create(box, material));
            checkSame(plain, take(gpu, mesh));
        }

        INFO("a mirrored instance");
        auto instanced = InstancedMesh::create(box, material, 1);
        instanced->setMatrixAt(0, Matrix4().makeScale(-1, 1, 1));
        instanced->instanceMatrix()->needsUpdate();
        plain = take(gpu, Mesh::create(box, material));
        checkSame(plain, take(gpu, instanced));
    }
}

TEST_CASE("Vulkan: a mirrored mesh may start its draw range anywhere") {

    auto gpu = vktest::openHeadlessVulkan("VulkanMirroredMesh_test", kW, kH);
    if (!gpu) SKIP("no Vulkan device");
    vktest::pinNativeOutput(*gpu.renderer);

    const auto box = BoxGeometry::create(2, 2, 2);
    const auto plain = take(gpu, Mesh::create(box, MeshStandardMaterial::create()));

    // The box's own triangles, after `lead` elements that are not drawn and
    // before one that finishes no triangle.
    for (const bool indexed : {false, true}) {
        for (const int lead : {0, 1, 2}) {
            INFO((indexed ? "indexed" : "not indexed") << ", from " << lead);
            auto soup = box->clone();
            if (!indexed) soup = soup->toNonIndexed();
            const auto grow = [&](std::vector<float> data, int size) {
                data.insert(data.begin(), static_cast<size_t>(lead) * size, 0.f);
                data.insert(data.end(), size, 0.f);
                return FloatBufferAttribute::create(data, size);
            };
            auto geometry = BufferGeometry::create();
            const auto positions = soup->getAttribute<float>("position")->array();
            const auto normals = soup->getAttribute<float>("normal")->array();
            int elements = 0;
            if (indexed) {
                geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
                geometry->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
                auto index = soup->getIndex()->array();
                elements = static_cast<int>(index.size());
                index.insert(index.begin(), lead, 0u);
                index.push_back(0u);
                geometry->setIndex(index);
            } else {
                elements = static_cast<int>(positions.size() / 3);
                geometry->setAttribute("position", grow(positions, 3));
                geometry->setAttribute("normal", grow(normals, 3));
            }
            geometry->setDrawRange(lead, elements + 1);
            auto mesh = Mesh::create(geometry, MeshStandardMaterial::create());
            mesh->scale.x = -1.f;
            const auto mirrored = take(gpu, mesh);
            REQUIRE(mirrored.depth.size() == plain.depth.size());
            size_t deep = 0;
            for (size_t i = 0; i < plain.depth.size(); ++i) deep += std::abs(mirrored.depth[i] - plain.depth[i]) > 0.01f;
            CHECK(deep < plain.depth.size() / 200);
        }
    }
}

TEST_CASE("Vulkan: mirrored meshes on the overlay layer and in a lit pane face the viewer") {

    auto gpu = vktest::openHeadlessVulkan("VulkanMirroredMesh_test", kW, kH);
    if (!gpu) SKIP("no Vulkan device");
    vktest::pinNativeOutput(*gpu.renderer);
    auto& renderer = *gpu.renderer;

    Scene world;
    world.background = Color(0x000000);
    PerspectiveCamera camera(45.f, 1.f, 0.1f, 100.f);
    camera.position.z = 4.f;

    const auto centre = [&](int y) {
        const auto rgb = renderer.readRGBPixels();
        return static_cast<int>(rgb[(y * kW + kW / 2) * 3]);
    };

    SECTION("overlay layer") {
        constexpr int layer = 5;
        renderer.setOverlayLayer(layer);
        camera.layers.enable(layer);
        auto mesh = Mesh::create(PlaneGeometry::create(2, 2), MeshBasicMaterial::create());
        mesh->layers.set(layer);
        world.add(mesh);
        for (const float x : {1.f, -1.f}) {
            INFO("scale.x " << x);
            mesh->scale.x = x;
            for (int i = 0; i < 4; ++i) gpu.canvas->animateOnce([&] { renderer.render(world, camera); });
            CHECK(centre(kH / 2) > 200);
        }
    }

    SECTION("lit pane") {
        Scene pane;
        pane.background = Color(0x000000);
        auto light = DirectionalLight::create(0xffffff, 2.f);
        light->position.z = 5.f;
        pane.add(light);
        auto mesh = Mesh::create(PlaneGeometry::create(2, 2), MeshStandardMaterial::create());
        pane.add(mesh);
        PerspectiveCamera second(45.f, 2.f, 0.1f, 100.f);
        second.position.z = 4.f;
        int plain = 0;
        for (const float x : {1.f, -1.f}) {
            INFO("scale.x " << x);
            mesh->scale.x = x;
            for (int i = 0; i < 4; ++i) {
                gpu.canvas->animateOnce([&] {
                    renderer.render(world, camera);
                    renderer.setScissorTest(true);
                    renderer.setViewport(0, 0, kW, kH / 2);
                    renderer.setScissor(0, 0, kW, kH / 2);
                    renderer.render(pane, second);
                    renderer.setScissorTest(false);
                    renderer.setViewport(0, 0, kW, kH);
                });
            }
            const int lit = centre(kH * 3 / 4);
            if (x > 0.f) plain = lit;
            CHECK(plain > 100);
            CHECK(lit == plain);
        }
    }
}

TEST_CASE("Vulkan: a mesh mirrored while it is in the scene turns right side out") {

    auto gpu = vktest::openHeadlessVulkan("VulkanMirroredMesh_test", kW, kH);
    if (!gpu) SKIP("no Vulkan device");
    vktest::pinNativeOutput(*gpu.renderer);

    Scene scene;
    auto mesh = Mesh::create(BoxGeometry::create(2, 2, 2), MeshStandardMaterial::create());
    scene.add(mesh);
    PerspectiveCamera camera(45.f, 1.f, 0.1f, 100.f);
    camera.position.z = 6.f;

    for (const float x : {1.f, -1.f, 1.f, -1.f}) {
        INFO("scale.x " << x);
        mesh->scale.x = x;
        for (int i = 0; i < 2; ++i) gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
        std::vector<std::uint8_t> raw;
        int w = 0, h = 0, bpp = 0;
        REQUIRE(gpu.renderer->readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, raw, w, h, bpp));
        float depth = 0.f;
        VulkanRenderer::decodeDepthAOV(reinterpret_cast<const float*>(raw.data()) + (h / 2) * w + w / 2, 1, camera, &depth);
        CHECK(std::abs(depth - 5.f) < 0.01f);
    }
}
