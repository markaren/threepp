// A geometry whose attributes are replaced is drawn with the new ones.
//
// setFromPoints, setAttribute and setIndex each make a new attribute, which
// starts at version 0. The renderer told an edit by the versions alone, so the
// new attribute passed for the one it had uploaded, and a line, a point cloud
// or a mesh with as many vertices as before went on being drawn as it was.

#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/PointsMaterial.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 64, kH = 64;

    struct View {

        vktest::HeadlessVulkan gpu = vktest::openHeadlessVulkan("VulkanReplacedAttribute_test", kW, kH);
        Scene scene;
        PerspectiveCamera camera{60.f, 1.f, 0.1f, 100.f};

        View() {
            if (gpu) vktest::pinNativeOutput(*gpu.renderer);
            scene.background = Color(0x000000);
            camera.position.z = 2.f;// the view is 2.3 units wide at z = 0
        }

        void frames(int n) {
            for (int i = 0; i < n; ++i) gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
        }

        // How much of the left and of the right half a surface covers, 0..1.
        std::pair<float, float> covered() {
            frames(2);
            std::vector<std::uint8_t> raw;
            int w = 0, h = 0, bpp = 0;
            REQUIRE(gpu.renderer->readGBufferAOV(VulkanRenderer::GBufferAOV::Depth, raw, w, h, bpp));
            REQUIRE(bpp == 4);
            const auto* depth = reinterpret_cast<const float*>(raw.data());
            float left = 0, right = 0;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    if (depth[y * w + x] > 0.f) (x < w / 2 ? left : right) += 1.f;
            return {left / (w * h / 2.f), right / (w * h / 2.f)};
        }

        // The same of lit pixels: lines and points are not in the G-buffer.
        std::pair<float, float> lit() {
            frames(2);
            const auto rgb = gpu.renderer->readRGBPixels();
            REQUIRE(rgb.size() == size_t(kW) * kH * 3);
            float left = 0, right = 0;
            for (int y = 0; y < kH; ++y)
                for (int x = 0; x < kW; ++x)
                    if (rgb[(y * kW + x) * 3] > 60) (x < kW / 2 ? left : right) += 1.f;
            return {left, right};
        }
    };

    // Two triangles over part of the left or of the right half.
    std::vector<float> square(bool right) {
        const float a = right ? 0.2f : -1.f, b = right ? 1.f : -0.2f;
        return {a, -0.8f, 0, b, -0.8f, 0, b, 0.8f, 0, a, -0.8f, 0, b, 0.8f, 0, a, 0.8f, 0};
    }

    // +Z for every vertex: this renderer draws no mesh without normals.
    std::unique_ptr<FloatBufferAttribute> normals(size_t vertices) {
        std::vector<float> data;
        for (size_t i = 0; i < vertices; ++i) data.insert(data.end(), {0.f, 0.f, 1.f});
        return FloatBufferAttribute::create(data, 3);
    }

    std::shared_ptr<MeshBasicMaterial> white() {
        return MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(0xffffff));
    }

}// namespace

TEST_CASE("Vulkan: replaced positions and indices of a mesh are drawn") {

    View view;
    if (!view.gpu) SKIP("no Vulkan device");

    const auto check = [&](bool right) {
        const auto [l, r] = view.covered();
        INFO("left " << l << ", right " << r);
        CHECK((right ? r : l) > 0.3f);
        CHECK((right ? l : r) == 0.f);
    };

    SECTION("positions, as many as before") {
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(square(false), 3));
        geometry->setAttribute("normal", normals(6));
        view.scene.add(Mesh::create(geometry, white()));
        for (int i = 0; i < 8; ++i) {
            INFO("round " << i);
            if (i > 0) geometry->setAttribute("position", FloatBufferAttribute::create(square(i % 2 == 1), 3));
            geometry->computeBoundingSphere();
            check(i % 2 == 1);
        }
    }

    SECTION("positions and normals, as many as before") {
        auto geometry = BufferGeometry::create();
        view.scene.add(Mesh::create(geometry, white()));
        for (int i = 0; i < 24; ++i) {
            INFO("round " << i);
            geometry->setAttribute("position", FloatBufferAttribute::create(square(i % 2 == 1), 3));
            geometry->setAttribute("normal", normals(6));
            geometry->computeBoundingSphere();
            check(i % 2 == 1);
        }
    }

    SECTION("positions, more and fewer") {
        auto geometry = BufferGeometry::create();
        view.scene.add(Mesh::create(geometry, white()));
        for (int i = 0; i < 6; ++i) {
            INFO("round " << i);
            auto positions = square(i % 2 == 1);
            for (int k = 0; k < (i % 3) * 9; ++k) positions.push_back(positions[k]);
            geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
            geometry->setAttribute("normal", normals(positions.size() / 3));
            geometry->computeBoundingSphere();
            check(i % 2 == 1);
        }
    }

    SECTION("positions that mark a part as edited") {
        // the mark is about the attribute it is on, not the one it replaces
        auto geometry = BufferGeometry::create();
        view.scene.add(Mesh::create(geometry, white()));
        geometry->setAttribute("normal", normals(6));
        for (int i = 0; i < 4; ++i) {
            INFO("round " << i);
            auto positions = FloatBufferAttribute::create(square(i % 2 == 1), 3);
            positions->updateRange = {0, 3};
            positions->needsUpdate();
            geometry->setAttribute("position", std::move(positions));
            geometry->computeBoundingSphere();
            check(i % 2 == 1);
        }
    }

    SECTION("the index") {
        auto positions = square(false);
        const auto right = square(true);
        positions.insert(positions.end(), right.begin(), right.end());
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
        geometry->setAttribute("normal", normals(12));
        view.scene.add(Mesh::create(geometry, white()));
        for (int i = 0; i < 8; ++i) {
            INFO("round " << i);
            const unsigned int o = i % 2 == 1 ? 6 : 0;
            geometry->setIndex(std::vector<unsigned int>{o, o + 1, o + 2, o + 3, o + 4, o + 5});
            check(i % 2 == 1);
        }
    }
}

TEST_CASE("Vulkan: colours a mesh is given, changed and rid of are drawn") {

    View view;
    if (!view.gpu) SKIP("no Vulkan device");

    auto material = white();
    material->vertexColors = true;
    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(square(false), 3));
    geometry->setAttribute("normal", normals(6));
    view.scene.add(Mesh::create(geometry, material));

    const auto colours = [](float r, float g, float b) {
        std::vector<float> data;
        for (int i = 0; i < 6; ++i) data.insert(data.end(), {r, g, b});
        return FloatBufferAttribute::create(data, 3);
    };
    const auto drawn = [&] {
        view.frames(6);
        const auto rgb = view.gpu.renderer->readRGBPixels();
        const unsigned char* p = &rgb[(kH / 2 * kW + kW / 4) * 3];
        return std::vector<bool>{p[0] > 100, p[1] > 100, p[2] > 100};
    };

    CHECK(drawn() == std::vector<bool>{true, true, true});
    geometry->setAttribute("color", colours(1, 0, 0));
    CHECK(drawn() == std::vector<bool>{true, false, false});
    geometry->setAttribute("color", colours(0, 1, 0));
    CHECK(drawn() == std::vector<bool>{false, true, false});
    geometry->setAttribute("color", colours(0, 0, 1));
    CHECK(drawn() == std::vector<bool>{false, false, true});
    geometry->deleteAttribute("color");
    CHECK(drawn() == std::vector<bool>{true, true, true});
}

TEST_CASE("Vulkan: replaced points of a line and of a point cloud are drawn") {

    View view;
    if (!view.gpu) SKIP("no Vulkan device");

    auto geometry = BufferGeometry::create();
    std::shared_ptr<Object3D> object;
    bool hud = false;

    SECTION("line segments") {
        object = LineSegments::create(geometry, LineBasicMaterial::create(LineBasicMaterial::Params{}.color(0xffffff)));
    }
    SECTION("points") {
        auto material = PointsMaterial::create();
        material->color = Color(0xffffff);
        material->size = 4;
        material->sizeAttenuation = false;
        object = Points::create(geometry, material);
    }
    SECTION("line segments in an overlay") {
        hud = true;
        object = LineSegments::create(geometry, LineBasicMaterial::create(LineBasicMaterial::Params{}.color(0xffffff)));
    }

    Scene overlay;
    OrthographicCamera flat(-1.15f, 1.15f, 1.15f, -1.15f, 0.1f, 10.f);
    flat.position.z = 2.f;
    (hud ? static_cast<Object3D&>(overlay) : view.scene).add(object);

    for (int i = 0; i < 8; ++i) {
        INFO("round " << i);
        const bool right = i % 2 == 1;
        const float x = right ? 0.6f : -0.6f;
        std::vector<Vector3> points;
        for (int k = 0; k < 10; ++k) {
            const float y = -0.9f + 0.2f * static_cast<float>(k);
            points.emplace_back(x - 0.3f, y, 0.f);
            points.emplace_back(x + 0.3f, y, 0.f);
        }
        geometry->setFromPoints(points);
        geometry->computeBoundingSphere();

        std::pair<float, float> lit;
        if (hud) {
            for (int f = 0; f < 2; ++f) {
                view.gpu.canvas->animateOnce([&] {
                    view.gpu.renderer->render(view.scene, view.camera);
                    view.gpu.renderer->render(overlay, flat);
                });
            }
            const auto rgb = view.gpu.renderer->readRGBPixels();
            for (int y = 0; y < kH; ++y)
                for (int px = 0; px < kW; ++px)
                    if (rgb[(y * kW + px) * 3] > 60) (px < kW / 2 ? lit.first : lit.second) += 1.f;
        } else {
            lit = view.lit();
        }
        INFO("left " << lit.first << ", right " << lit.second);
        CHECK((right ? lit.second : lit.first) > 30);
        CHECK((right ? lit.first : lit.second) == 0);
    }
}
