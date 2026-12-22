// VulkanHitVertexColor_test: a mesh coloured by its vertices
// (material.vertexColors, on a white material) against the same mesh with that
// colour on its material.
//
// Seen directly the two are the same mesh. So they are in a mirror, through a
// pane, inside a block of glass, over and under the sea's surface, and in the
// light they throw on what stands beside them. The ray hits behind all of
// these used to leave vertex colours out, and showed the mesh in its bare
// material colour: a dark post under a white mirror image of itself.
//
// Each view is drawn both ways and compared block by block.
//
// Plain exit-code program, the same shape as the other Vulkan tests here.
// Exits 42 (CTest "Skipped") without a Vulkan GPU that traces rays.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/CylinderGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 320, kH = 240, kBlock = 16;
    const Color kWood(51.f / 255.f, 41.f / 255.f, 31.f / 255.f);// (exact in the packed 8-bit colours)

    enum class Paint { Material,
                       Bytes,
                       Floats };

    // A mesh of kWood, which its material or its vertices carry.
    std::shared_ptr<Mesh> wooden(const std::shared_ptr<BufferGeometry>& g, Paint paint) {
        auto m = MeshStandardMaterial::create();
        m->roughness = 1.f;
        m->side = Side::Double;
        if (paint == Paint::Material) {
            m->color = kWood;
        } else {
            // A colour over 1 keeps the whole attribute in floats: eight times the colour, on a material of an eighth.
            const float k = paint == Paint::Bytes ? 1.f : 8.f;
            m->vertexColors = true;
            m->color = Color(1.f / k, 1.f / k, 1.f / k);
            std::vector<float> colors;
            for (int i = 0; i < g->getAttribute<float>("position")->count(); ++i) {
                colors.push_back(k * kWood.r);
                colors.push_back(k * kWood.g);
                colors.push_back(k * kWood.b);
            }
            g->setAttribute("color", FloatBufferAttribute::create(colors, 3));
        }
        return Mesh::create(g, m);
    }

    std::shared_ptr<Mesh> plain(const std::shared_ptr<BufferGeometry>& g, float roughness, float metalness) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(0.9f, 0.9f, 0.9f);
        m->roughness = roughness;
        m->metalness = metalness;
        return Mesh::create(g, m);
    }

    std::shared_ptr<Mesh> glass(const std::shared_ptr<BufferGeometry>& g, float thickness) {
        auto m = MeshPhysicalMaterial::create();
        m->color = Color(1.f, 1.f, 1.f);
        m->roughness = 0.f;
        m->transmission = 1.f;
        m->thickness = thickness;
        m->transparent = true;
        return Mesh::create(g, m);
    }

    void addSea(Scene& scene) {
        Ocean::Options o;
        o.size = 200.f;
        o.windSpeed = 1.f;// a light air: the mirror image hangs together
        scene.add(Ocean::create(o));
    }

    struct View {
        std::string name;
        bool murk;
        std::function<void(Scene&, PerspectiveCamera&, Paint)> build;
    };

    const std::vector<View>& views() {
        static const std::vector<View> all{
                {"the sea's underside", true,
                 [](Scene& scene, PerspectiveCamera& camera, Paint paint) {
                     addSea(scene);
                     auto post = wooden(CylinderGeometry::create(0.3f, 0.3f, 9.f, 32, 1), paint);
                     post->position.y = -3.f;// from 7.5 m down to 1.5 m over the water
                     scene.add(post);
                     camera.position.set(0.f, -3.f, 7.f);
                     camera.lookAt({0.f, -0.2f, 0.f});
                 }},
                {"the sea from over it", false,
                 [](Scene& scene, PerspectiveCamera& camera, Paint paint) {
                     addSea(scene);
                     auto post = wooden(CylinderGeometry::create(0.3f, 0.3f, 9.f, 32, 1), paint);
                     post->position.y = -3.f;
                     scene.add(post);
                     camera.position.set(0.f, 3.f, 6.f);
                     camera.lookAt({0.f, -0.2f, 0.f});
                 }},
                {"a mirror", false,
                 [](Scene& scene, PerspectiveCamera& camera, Paint paint) {
                     // (it stands behind the camera: only its mirror image is in the picture)
                     auto box = wooden(BoxGeometry::create(1.5f, 1.5f, 0.5f), paint);
                     box->position.set(0.f, 3.f, 6.f);
                     scene.add(box);
                     auto mirror = plain(PlaneGeometry::create(20.f, 20.f), 0.f, 1.f);
                     mirror->position.set(0.f, 3.f, -2.f);
                     scene.add(mirror);
                     camera.position.set(0.f, 3.f, 3.f);
                     camera.lookAt({0.f, 3.f, -2.f});
                 }},
                {"a pane", false,
                 [](Scene& scene, PerspectiveCamera& camera, Paint paint) {
                     auto box = wooden(BoxGeometry::create(1.5f, 1.5f, 0.5f), paint);
                     box->position.set(0.f, 3.f, -3.f);
                     scene.add(box);
                     auto pane = glass(PlaneGeometry::create(20.f, 20.f), 0.f);
                     pane->position.set(0.f, 3.f, 0.f);
                     scene.add(pane);
                     camera.position.set(0.f, 3.f, 3.f);
                     camera.lookAt({0.f, 3.f, -3.f});
                 }},
                {"a blended card in a block of glass", false,
                 [](Scene& scene, PerspectiveCamera& camera, Paint paint) {
                     auto card = wooden(PlaneGeometry::create(1.f, 1.f), paint);
                     card->material()->transparent = true;
                     card->position.set(0.f, 3.f, 0.f);
                     scene.add(card);
                     auto block = glass(BoxGeometry::create(2.f, 2.f, 1.f), 1.f);
                     block->position.set(0.f, 3.f, 0.f);
                     scene.add(block);
                     camera.position.set(0.f, 3.f, 3.f);
                     camera.lookAt({0.f, 3.f, 0.f});
                 }},
                {"the light it throws back", false,
                 [](Scene& scene, PerspectiveCamera& camera, Paint paint) {
                     // A white wall in the shade, over sunlit ground which is just out of the picture.
                     auto ground = wooden(PlaneGeometry::create(30.f, 30.f), paint);
                     ground->rotateX(-1.5707963f);
                     scene.add(ground);
                     auto wall = plain(BoxGeometry::create(12.f, 6.f, 0.5f), 1.f, 0.f);
                     wall->position.set(0.f, 3.f, 0.f);
                     scene.add(wall);
                     camera.position.set(0.f, 2.5f, 5.f);
                     camera.lookAt({0.f, 2.8f, 0.f});
                 }},
        };
        return all;
    }

    // Linear luminance, the mean of each block, row-major, top-down.
    std::vector<double> picture(VulkanRenderer& renderer, const View& view, Paint paint, const std::string& file) {
        Scene scene;
        auto env = vktest::constantEnv(0.45f, 0.55f, 0.75f);
        scene.environment = env;
        scene.background = env;
        auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 2.f);
        sun->position.set(5.f, 14.f, 4.f);
        scene.add(sun);
        PerspectiveCamera camera(45.f, float(kW) / float(kH), 0.05f, 200.f);
        view.build(scene, camera, paint);
        renderer.setUnderwaterMurk(view.murk ? 0.05f : 0.f, Color(0.02f, 0.11f, 0.12f));

        for (int i = 0; i < 40; ++i) {
            renderer.setSimTime(1.0);
            renderer.render(scene, camera);
        }
        const auto rgb = renderer.readRGBPixels();
        if (const char* dir = std::getenv("THREEPP_TEST_IMAGES"))
            vktest::writePpm(std::filesystem::path(dir) / ("hit_vertex_color_" + file + ".ppm"), rgb, kW, kH);
        std::vector<double> out(std::size_t(kW / kBlock) * (kH / kBlock));
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const auto* p = &rgb[(std::size_t(y) * kW + x) * 3];
                out[std::size_t(y / kBlock) * (kW / kBlock) + x / kBlock] +=
                        (0.2126 * vktest::srgbByteToLinear(p[0]) + 0.7152 * vktest::srgbByteToLinear(p[1]) +
                         0.0722 * vktest::srgbByteToLinear(p[2])) /
                        (kBlock * kBlock);
            }
        }
        return out;
    }

    int run() {

        auto vk = vktest::openHeadlessVulkan("HitVertexColor", kW, kH);
        if (!vk) return vktest::kSkipCode;
        auto& renderer = *vk.renderer;
        if (!renderer.rayTracingSupported()) {
            std::printf("[skip] no ray tracing\n");
            return vktest::kSkipCode;
        }
        vktest::pinNativeOutput(renderer);
        renderer.setFogWaterSurfaceY(0.f);

        int n = 0;
        for (const auto& view : views()) {
            const std::string file = std::to_string(n++);
            // Twice: the first one ends the last view's histories.
            picture(renderer, view, Paint::Material, file + "_material");
            const auto material = picture(renderer, view, Paint::Material, file + "_material");
            for (const Paint paint : {Paint::Bytes, Paint::Floats}) {
                const bool bytes = paint == Paint::Bytes;
                const auto vertices = picture(renderer, view, paint, file + (bytes ? "_bytes" : "_floats"));
                double worst = 0.0;
                std::size_t at = 0;
                for (std::size_t i = 0; i < material.size(); ++i) {
                    const double off = std::abs(vertices[i] - material[i]) / std::max(material[i], 0.02);
                    if (off > worst) worst = off, at = i;
                }
                char line[256];
                std::snprintf(line, sizeof line, "%s, %s: the worst block is %.1f %% off (%.4f, by its material %.4f)", view.name.c_str(),
                              bytes ? "8-bit colours" : "float colours", 100.0 * worst, vertices[at], material[at]);
                check(worst < 0.08, line);
            }
        }
        return vktest::failures == 0 ? 0 : 1;
    }

}// namespace

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        std::printf("[FAIL] %s\n", e.what());
        return 1;
    }
}
