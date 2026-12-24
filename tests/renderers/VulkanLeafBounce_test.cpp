// VulkanLeafBounce_test: the light a leaf (MaterialWithTranslucency) passes on,
// where a ray and not the camera meets the leaf.
//
// [1] A floor under a roof that is one large leaf, lit from above by the sun, by
//     a lamp and by a glowing panel. Everything on that floor came through the
//     roof, so it is black under an opaque one, and under the leaf it is as the
//     path tracer has it, in the leaf's colour.
// [2] A leaf lit from behind, in a mirror and through a pane, against the same
//     leaf seen directly.
// [3] Leaves on thin ground, as a terrain is, with sky under it too, beside a
//     wall. What they pass on is not the light on the other side of the ground.
// [4] A leaf under a bright sky, seen directly, with nothing behind it and with a
//     black wall there: the light from behind it is what is there, not the sky's.
// [5] What lets light through (a leaf, hair, skin), lit from behind and drawn from
//     clusters (setVirtualizedGeometry), against the same drawn the ordinary way:
//     its rays to the light do not run into itself.
//
// Plain exit-code program, the same shape as the other Vulkan tests here.
// Exits 42 (CTest "Skipped") without a Vulkan GPU that traces rays.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

using namespace threepp;
using vktest::check;

namespace {

    constexpr int kW = 320, kH = 240;

    struct Rgb {
        double r = 0, g = 0, b = 0;
        [[nodiscard]] double most() const { return std::max({r, g, b}); }
    };

    template<class Read>
    Rgb meanOf(int x0, int x1, int y0, int y1, const Read& read) {
        Rgb m;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const std::size_t at = (static_cast<std::size_t>(y) * kW + x) * 3;
                m.r += read(at), m.g += read(at + 1), m.b += read(at + 2);
            }
        }
        const double n = static_cast<double>(x1 - x0) * (y1 - y0);
        return {m.r / n, m.g / n, m.b / n};
    }

    // The middle of the picture, in linear light, after enough frames for the bounce light to settle.
    Rgb live(VulkanRenderer& renderer, Scene& scene, PerspectiveCamera& camera, int halfW, int halfH) {
        for (int i = 0; i < 96; ++i) renderer.render(scene, camera);
        const auto px = renderer.readRGBPixels();
        return meanOf(kW / 2 - halfW, kW / 2 + halfW, kH / 2 - halfH, kH / 2 + halfH,
                      [&](std::size_t i) { return vktest::srgbByteToLinear(px[i]); });
    }

    Rgb traced(VulkanRenderer& renderer, Scene& scene, PerspectiveCamera& camera, int halfW, int halfH) {
        VulkanRenderer::PathTraceParams p;
        p.samplesPerFrame = 8;
        p.maxBounces = 8;
        std::vector<float> px;
        int w = 0, h = 0;
        if (!renderer.pathTrace(scene, camera, 256, px, w, h, p) || w != kW || h != kH) return {};
        return meanOf(kW / 2 - halfW, kW / 2 + halfW, kH / 2 - halfH, kH / 2 + halfH, [&](std::size_t i) { return px[i]; });
    }

    std::shared_ptr<MeshStandardMaterial> leaf(float translucency) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(0.35f, 0.45f, 0.15f);
        m->roughness = 1.f;
        m->side = Side::Double;
        m->translucency = translucency;
        m->translucencyColor = Color(1.f, 0.9f, 0.5f);
        return m;
    }

    std::shared_ptr<MeshStandardMaterial> white(float roughness, float metalness) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(0.9f, 0.9f, 0.9f);
        m->roughness = roughness;
        m->metalness = metalness;
        return m;
    }

    enum class Lit { Sun,
                     Lamp,
                     Panel };

    void light(Scene& scene, Lit by) {
        if (by == Lit::Sun) {
            auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 3.f);
            sun->position.set(0.2f, 1.f, 0.1f);
            scene.add(sun);
        } else if (by == Lit::Lamp) {
            auto lamp = PointLight::create(Color(1.f, 1.f, 1.f), 20.f, 0.f, 2.f);
            lamp->position.set(0.f, 4.f, 0.f);
            scene.add(lamp);
        } else {
            auto m = MeshStandardMaterial::create();
            m->color = Color(0.f, 0.f, 0.f);
            m->emissive = Color(1.f, 1.f, 1.f);
            m->emissiveIntensity = 4.f;
            m->side = Side::Double;
            auto panel = Mesh::create(PlaneGeometry::create(3.f, 3.f), m);
            panel->rotateX(math::PI / 2.f);
            panel->position.y = 4.f;
            scene.add(panel);
        }
    }

    void print(const char* what, const Rgb& c) { std::printf("  %-22s (%.4f %.4f %.4f)\n", what, c.r, c.g, c.b); }

    void underARoof(VulkanRenderer& renderer, Lit by, const char* name) {
        std::printf("\n[1] a floor under a leaf, lit by %s\n", name);
        PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.05f, 100.f);
        camera.position.set(0.f, 1.2f, 1.6f);
        camera.lookAt({0.f, 0.f, 0.f});
        const auto floorUnder = [&](float translucency, bool trace) {
            Scene scene;
            auto black = vktest::constantEnv(0.f);
            scene.environment = black;
            scene.background = black;
            light(scene, by);
            auto roof = Mesh::create(PlaneGeometry::create(12.f, 12.f), leaf(translucency));
            roof->rotateX(-math::PI / 2.f);
            roof->position.y = 2.f;
            scene.add(roof);
            auto floor = Mesh::create(PlaneGeometry::create(6.f, 6.f), white(1.f, 0.f));
            floor->rotateX(-math::PI / 2.f);
            scene.add(floor);
            const Rgb c = live(renderer, scene, camera, 60, 40);
            return std::pair{c, trace ? traced(renderer, scene, camera, 60, 40) : Rgb{}};
        };
        floorUnder(0.f, false);// twice: the probes still hold a little of the scene before
        const Rgb dark = floorUnder(0.f, false).first;
        const auto [through, truth] = floorUnder(0.5f, true);
        print("opaque, live", dark);
        print("leaf, live", through);
        print("leaf, path traced", truth);
        check(dark.most() < 0.002, "an opaque roof lets nothing through");
        check(truth.g > 0.02, "the path tracer has light under the leaf");
        check(through.g > 0.7 * truth.g && through.g < 1.35 * truth.g, "and the bounce has as much of it (" + std::to_string(through.g / std::max(truth.g, 1e-6)) + ")");
        check(through.r > 0.7 * truth.r && through.r < 1.35 * truth.r, "in red too");
        check(through.g > 2. * through.b, "in the leaf's own colour");
    }

    void seenByARay(VulkanRenderer& renderer) {
        std::printf("\n[2] a leaf lit from behind: seen directly, in a mirror, through a pane\n");
        enum class How { Directly,
                         Mirror,
                         Pane };
        const auto look = [&](How how, float translucency) {
            Scene scene;
            auto black = vktest::constantEnv(0.f);
            scene.environment = black;
            scene.background = black;
            auto card = Mesh::create(PlaneGeometry::create(1.5f, 1.5f), leaf(translucency));
            auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 3.f);
            PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.05f, 100.f);
            if (how == How::Mirror) {
                // The card behind the camera, the sun behind the card, and the mirror 2 m ahead: 6 m to the card's image.
                card->position.set(0.f, 0.f, 2.f);
                sun->position.set(0.6f, 0.f, 1.f);
                auto mirror = Mesh::create(PlaneGeometry::create(20.f, 20.f), white(0.f, 1.f));
                mirror->material()->as<MeshStandardMaterial>()->color = Color(1.f, 1.f, 1.f);
                mirror->position.z = -2.f;
                scene.add(mirror);
                camera.position.set(0.f, 0.f, 0.f);
                camera.lookAt({0.f, 0.f, -1.f});
            } else {
                card->position.set(0.f, 0.f, -6.f);
                sun->position.set(0.6f, 0.f, -1.f);
                if (how == How::Pane) {
                    auto m = MeshPhysicalMaterial::create();
                    m->color = Color(1.f, 1.f, 1.f);
                    m->roughness = 0.f;
                    m->transmission = 1.f;
                    m->thickness = 0.f;
                    m->transparent = true;
                    auto pane = Mesh::create(PlaneGeometry::create(20.f, 20.f), m);
                    pane->position.z = -2.f;
                    scene.add(pane);
                }
                camera.lookAt({0.f, 0.f, -1.f});
            }
            scene.add(card);
            scene.add(sun);
            return live(renderer, scene, camera, 25, 20);
        };
        const Rgb direct = look(How::Directly, 0.5f), mirror = look(How::Mirror, 0.5f), pane = look(How::Pane, 0.5f), opaque = look(How::Mirror, 0.f);
        print("directly", direct);
        print("in a mirror", mirror);
        print("through a pane", pane);
        print("opaque, in a mirror", opaque);
        check(direct.g > 0.05, "it glows, seen directly");
        check(std::abs(mirror.g - direct.g) < 0.15 * direct.g, "the mirror shows it so");
        check(std::abs(pane.g - direct.g) < 0.20 * direct.g, "and the pane");
        check(opaque.most() < 0.002, "an opaque one is dark there");
    }

    void onTheGround(VulkanRenderer& renderer) {
        std::printf("\n[3] leaves on thin ground, beside a wall\n");
        const auto wallBeside = [&](float translucency) {
            Scene scene;
            auto sky = vktest::constantEnv(0.6f);
            scene.environment = sky;
            scene.background = sky;
            auto sun = DirectionalLight::create(Color(1.f, 1.f, 1.f), 3.f);
            sun->position.set(0.f, 1.f, -0.35f);
            scene.add(sun);
            auto dark = white(1.f, 0.f);
            dark->color = Color(0.1f, 0.1f, 0.1f);
            auto ground = Mesh::create(PlaneGeometry::create(12.f, 12.f), dark);
            ground->rotateX(-math::PI / 2.f);
            ground->position.y = -0.02f;
            scene.add(ground);
            auto leaves = Mesh::create(PlaneGeometry::create(12.f, 12.f), leaf(translucency));
            leaves->rotateX(-math::PI / 2.f);
            scene.add(leaves);
            auto wall = Mesh::create(BoxGeometry::create(6.f, 2.f, 0.3f), white(1.f, 0.f));
            wall->position.set(0.f, 1.f, -1.f);
            scene.add(wall);
            PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.05f, 100.f);
            camera.position.set(0.f, 1.f, 2.f);
            camera.lookAt({0.f, 1.f, -1.f});
            live(renderer, scene, camera, 60, 40);
            const Rgb c = live(renderer, scene, camera, 60, 40);
            return std::pair{c, traced(renderer, scene, camera, 60, 40)};
        };
        const auto [opaque, opaqueTruth] = wallBeside(0.f);
        const auto [lit, truth] = wallBeside(0.5f);
        print("opaque, live", opaque);
        print("opaque, path traced", opaqueTruth);
        print("leaves, live", lit);
        print("leaves, path traced", truth);
        // What the leaves add to the opaque ones' light. (Without leafSideOpen, leaf_side.glsl: more than twice as much.)
        const double adds = (lit.g - opaque.g) / (truth.g - opaqueTruth.g);
        check(adds > -0.25 && adds < 1.5, "no more light for their passing it on than the path tracer has (" + std::to_string(adds) + ")");
    }

    void whatIsBehind(VulkanRenderer& renderer, const char* how) {
        std::printf("\n[4] a leaf with the sky behind it, and with a wall there, %s\n", how);
        const auto leafBefore = [&](bool wall) {
            Scene scene;
            auto sky = vktest::constantEnv(0.8f);
            scene.environment = sky;
            scene.background = sky;
            scene.add(Mesh::create(PlaneGeometry::create(2.f, 2.f), leaf(0.5f)));
            if (wall) {
                auto black = white(1.f, 0.f);
                black->color = Color(0.f, 0.f, 0.f);
                auto behind = Mesh::create(BoxGeometry::create(8.f, 8.f, 0.2f), black);
                behind->position.z = -0.4f;
                scene.add(behind);
            }
            PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.05f, 100.f);
            camera.position.set(0.f, 0.f, 3.f);
            camera.lookAt({0.f, 0.f, 0.f});
            const Rgb c = live(renderer, scene, camera, 50, 40);
            return std::pair{c, traced(renderer, scene, camera, 50, 40)};
        };
        const auto [open, openTruth] = leafBefore(false);
        const auto [shut, shutTruth] = leafBefore(true);
        print("sky behind, live", open);
        print("sky behind, traced", openTruth);
        print("wall behind, live", shut);
        print("wall behind, traced", shutTruth);
        check(std::abs(open.g / openTruth.g - 1.) < 0.1, "the sky shines through it (" + std::to_string(open.g / openTruth.g) + ")");
        check(std::abs(shut.g / shutTruth.g - 1.) < 0.15, "and not through the wall (" + std::to_string(shut.g / shutTruth.g) + ")");
    }

    void fromClusters(VulkanRenderer& renderer) {
        std::printf("\n[5] lit from behind: drawn the ordinary way, and from clusters\n");
        renderer.setVirtualizedCacheDir("");
        const auto usual = renderer.virtualizedMinTriangles();
        renderer.setVirtualizedMinTriangles(256);
        enum class What { Leaf,
                          Hair,
                          Skin };
        const auto look = [&](What what, bool sun, bool clusters, float turned) {
            renderer.setVirtualizedGeometry(clusters);
            Scene scene;
            auto around = vktest::constantEnv(sun ? 0.f : 0.8f);
            scene.environment = around;
            scene.background = around;
            std::shared_ptr<BufferGeometry> shape = PlaneGeometry::create(2.f, 2.f, 24, 24);
            std::shared_ptr<Material> material = leaf(0.5f);
            if (what != What::Leaf) {
                auto m = MeshPhysicalMaterial::create();
                m->color = Color(0.6f, 0.4f, 0.3f);
                m->roughness = 0.6f;
                if (what == What::Hair) {
                    m->hair = 1.f;
                    m->translucency = 0.5f;
                    m->side = Side::Double;
                } else {
                    m->skin = 1.f;
                    shape = BoxGeometry::create(2.f, 2.f, 0.003f, 16, 16, 1);
                }
                material = m;
            }
            auto thing = Mesh::create(shape, material);
            thing->rotateY(turned);
            scene.add(thing);
            if (sun) {
                auto light = DirectionalLight::create(Color(1.f, 1.f, 1.f), 3.f);
                light->position.set(0.5f, 0.4f, -1.f);
                scene.add(light);
            }
            PerspectiveCamera camera(40.f, static_cast<float>(kW) / kH, 0.05f, 100.f);
            camera.position.set(0.f, 0.f, 3.f);
            camera.lookAt({0.f, 0.f, 0.f});
            renderer.render(scene, camera);
            if (clusters) renderer.waitForVirtualization();
            const Rgb c = live(renderer, scene, camera, 40, 40);
            check((renderer.virtualizedStats().meshesDrawn > 0) == clusters, clusters ? "drawn from clusters" : "drawn the ordinary way");
            return c;
        };
        const auto same = [&](What what, bool sun, float turned, const char* name) {
            const Rgb plain = look(what, sun, false, turned), cut = look(what, sun, true, turned);
            std::printf("  %s\n", name);
            print("the ordinary way", plain);
            print("from clusters", cut);
            check(plain.r > 0.01, "light comes through it");
            check(std::abs(cut.r / plain.r - 1.) < 0.05 && std::abs(cut.g / plain.g - 1.) < 0.05, std::string(name) + ": as much from clusters (" + std::to_string(cut.r / std::max(plain.r, 1e-6)) + ")");
        };
        same(What::Leaf, true, 0.f, "a leaf before the sun");
        same(What::Leaf, true, 0.7f, "a leaf turned half away");
        same(What::Leaf, false, 0.f, "a leaf under the sky");
        same(What::Hair, true, 0.f, "hair before the sun");
        same(What::Skin, true, 0.f, "an ear before the sun");
        renderer.setVirtualizedGeometry(true);
        renderer.setVirtualizedMinTriangles(usual);
    }

}// namespace

int main() {

    vktest::setEnv("THREEPP_SUPPRESS_AUDIT", "1");
    auto vulkan = vktest::openHeadlessVulkan("VulkanLeafBounce_test", kW, kH);
    if (!vulkan) return vktest::kSkipCode;
    auto& renderer = *vulkan.renderer;
    if (!renderer.rayTracingSupported()) {
        std::printf("[skip] this device traces no rays\n");
        return vktest::kSkipCode;
    }
    vktest::pinNativeOutput(renderer);
    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.f;

    try {
        underARoof(renderer, Lit::Sun, "the sun");
        underARoof(renderer, Lit::Lamp, "a lamp");
        underARoof(renderer, Lit::Panel, "a glowing panel");
        seenByARay(renderer);
        onTheGround(renderer);
        whatIsBehind(renderer, "as it is denoised here");
        fromClusters(renderer);
        renderer.setDlssRayReconstruction(false);
        whatIsBehind(renderer, "without Ray Reconstruction");
    } catch (const std::exception& e) {
        check(false, std::string("no exception: ") + e.what());
    }

    std::printf("\n%s (%d failed)\n", vktest::failures == 0 ? "PASSED" : "FAILED", vktest::failures);
    return vktest::failures == 0 ? 0 : 1;
}
