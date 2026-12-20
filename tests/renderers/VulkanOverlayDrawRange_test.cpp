// VulkanOverlayDrawRange_test: the overlay draws the part of a geometry that
// BufferGeometry::drawRange names, as GLRenderer does: meshes (indexed or not,
// in a HUD render() or a lit split pane), lines and points.
//
// A range is read at draw time and bumps no attribute version, so one changed
// after the first upload has to take effect too.
//
// Plain exit-code program, like the other Vulkan tests here. Exits 42 (CTest
// "Skipped") when no Vulkan GPU is available. Headless: no window opens.

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/PointsMaterial.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/scenes/Scene.hpp"

#include "vulkan_test_util.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 128, kH = 96;

    using vktest::check;
    using vktest::failures;

    // Whether something covers the pixel or the one above or below it: it differs
    // from the middle column of its row, which nothing here is drawn over.
    // y is the image row, from the top.
    bool drawn(const std::vector<unsigned char>& image, int x, int y) {
        for (int dy = -1; dy <= 1; ++dy) {
            const size_t row = static_cast<size_t>(y + dy) * kW;
            const size_t at = (row + x) * 3, empty = (row + kW / 2) * 3;
            if (image.size() < (row + kW) * 3) return false;
            for (int c = 0; c < 3; ++c) {
                if (std::abs(image[at + c] - image[empty + c]) > 8) return true;
            }
        }
        return false;
    }

    std::string shown(bool left, bool right) {
        return std::string("left ") + (left ? "drawn" : "empty") + ", right " + (right ? "drawn" : "empty");
    }

    void expect(bool left, bool right, bool wantLeft, bool wantRight, const std::string& what) {
        check(left == wantLeft && right == wantRight, what + ": " + shown(left, right));
    }

    std::shared_ptr<BufferGeometry> geometryOf(const std::vector<float>& positions,
                                               const std::vector<unsigned int>& index = {}) {
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
        if (!index.empty()) geometry->setIndex(index);
        return geometry;
    }

    std::shared_ptr<Mesh> whiteMesh(const std::shared_ptr<BufferGeometry>& geometry) {
        auto material = MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(0xffffff));
        material->side = Side::Double;
        auto mesh = Mesh::create(geometry, material);
        mesh->frustumCulled = false;
        return mesh;
    }

}// namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto vk = vktest::openHeadlessVulkan("VulkanOverlayDrawRange_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    Canvas& canvas = *vk.canvas;
    VulkanRenderer& r = *vk.renderer;
    r.setRenderScale(1.f);

    Scene world;
    world.background = Color(0x000000);
    PerspectiveCamera eye(50.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
    eye.position.z = 5.f;

    // The HUD camera, one unit per pixel, y up.
    OrthographicCamera pixels(0.f, kW, kH, 0.f, 0.1f, 10.f);
    pixels.position.z = 1.f;

    const auto hudFrame = [&](const std::shared_ptr<Object3D>& object) {
        Scene hud;
        hud.add(object);
        for (int i = 0; i < 4; ++i) {
            canvas.animateOnce([&] {
                r.render(world, eye);
                r.render(hud, pixels);
            });
        }
        return r.readRGBPixels();
    };

    // One triangle in the left half and one in the right.
    const std::vector<float> triangles{8, 16, 0, 56, 16, 0, 32, 80, 0,
                                       72, 16, 0, 120, 16, 0, 96, 80, 0};
    const auto check2 = [&](const std::shared_ptr<Object3D>& object, bool left, bool right, const std::string& what) {
        const auto image = hudFrame(object);
        expect(drawn(image, 32, kH - 37), drawn(image, 96, kH - 37), left, right, what);
    };

    std::printf("HUD meshes\n");
    {
        const auto geometry = geometryOf(triangles);
        const auto mesh = whiteMesh(geometry);
        check2(mesh, true, true, "the default range draws both");
        geometry->setDrawRange(0, 3);
        check2(mesh, true, false, "range 0, 3");
        geometry->setDrawRange(3, 3);
        check2(mesh, false, true, "range 3, 3");
        geometry->setDrawRange(0, 0);
        check2(mesh, false, false, "an empty range");
        geometry->setDrawRange(3, 300);
        check2(mesh, false, true, "a count past the end");
    }
    {
        // The index lists the right triangle first: the range counts indices.
        const auto geometry = geometryOf(triangles, {3, 4, 5, 0, 1, 2});
        const auto mesh = whiteMesh(geometry);
        geometry->setDrawRange(0, 3);
        check2(mesh, false, true, "indexed, range 0, 3");
        geometry->setDrawRange(3, 3);
        check2(mesh, true, false, "indexed, range 3, 3");
    }

    std::printf("HUD lines and points\n");
    {
        const auto geometry = geometryOf({8, 48.5f, 0, 56, 48.5f, 0, 72, 48.5f, 0, 120, 48.5f, 0});
        const auto lines = LineSegments::create(geometry, LineBasicMaterial::create(LineBasicMaterial::Params{}.color(0xffffff)));
        geometry->setDrawRange(0, 2);
        const auto image = hudFrame(lines);
        expect(drawn(image, 32, kH - 49), drawn(image, 96, kH - 49), true, false, "lines, range 0, 2");
    }
    {
        const auto geometry = geometryOf({32, 48, 0, 96, 48, 0});
        auto material = PointsMaterial::create();
        material->color = Color(0xffffff);
        material->size = 8;
        material->sizeAttenuation = false;
        geometry->setDrawRange(1, 1);
        const auto image = hudFrame(Points::create(geometry, material));
        expect(drawn(image, 32, kH - 48), drawn(image, 96, kH - 48), false, true, "points, range 1, 1");
    }
    {
        // As for meshes, the range counts the index where there is one.
        const auto geometry = geometryOf({32, 48, 0, 96, 48, 0}, {1, 0});
        auto material = PointsMaterial::create();
        material->color = Color(0xffffff);
        material->size = 8;
        material->sizeAttenuation = false;
        geometry->setDrawRange(0, 1);
        const auto image = hudFrame(Points::create(geometry, material));
        expect(drawn(image, 32, kH - 48), drawn(image, 96, kH - 48), false, true, "indexed points, range 0, 1");
    }

    // A second perspective render() into a scissored region, the bottom half:
    // meshes with normals are drawn there by a pipeline of their own.
    std::printf("lit split pane\n");
    const std::vector<float> panePositions{-4, -1, 0, -2, -1, 0, -3, 1, 0,
                                           2, -1, 0, 4, -1, 0, 3, 1, 0};
    const std::vector<float> paneNormals{0, 0, 1, 0, 0, 1, 0, 0, 1,
                                         0, 0, 1, 0, 0, 1, 0, 0, 1};
    const auto paneFrame = [&](const std::shared_ptr<Mesh>& mesh) {
        Scene pane;
        pane.background = Color(0x3366cc);
        pane.add(mesh);
        PerspectiveCamera camera(50.f, static_cast<float>(kW) / (kH / 2), 0.1f, 100.f);
        camera.position.z = 5.f;
        for (int i = 0; i < 4; ++i) {
            canvas.animateOnce([&] {
                r.render(world, eye);
                r.setScissorTest(true);
                r.setViewport(0, 0, kW, kH / 2);
                r.setScissor(0, 0, kW, kH / 2);
                r.render(pane, camera);
                r.setScissorTest(false);
                r.setViewport(0, 0, kW, kH);
            });
        }
        return r.readRGBPixels();
    };
    for (const bool indexed : {false, true}) {
        const auto geometry = geometryOf(panePositions, indexed ? std::vector<unsigned int>{3, 4, 5, 0, 1, 2}
                                                                : std::vector<unsigned int>{});
        geometry->setAttribute("normal", FloatBufferAttribute::create(paneNormals, 3));
        const auto mesh = whiteMesh(geometry);
        const std::string name = indexed ? "indexed pane mesh" : "pane mesh";

        auto image = paneFrame(mesh);
        expect(drawn(image, 33, 75), drawn(image, 95, 75), true, true, name + ", default range");

        geometry->setDrawRange(0, 3);
        image = paneFrame(mesh);
        expect(drawn(image, 33, 75), drawn(image, 95, 75), !indexed, indexed, name + ", range 0, 3");
    }

    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
