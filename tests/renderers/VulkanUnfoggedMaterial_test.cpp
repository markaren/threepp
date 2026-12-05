// VulkanUnfoggedMaterial_test: Material::fog = false keeps the air medium and
// the murk off a surface's own light, and an emissive map on an additive,
// transparent mesh is read per uv.
//
// Found on a film (2026-12-05): a big additive sphere round the camera, 3 km
// out, black colour, white emissive times a striped emissiveMap, was to be a
// textured sky layer. It came out as one flat tint over the sky, and the map
// was blamed. The map was read per uv all along (part 1 below: the additive
// sphere shows the same stripes as the opaque one). What flattened it was the
// scene's fog: scene.fog under an explicit setHeightFog stays in the medium as
// uniform air (sigma 0.0021 1/m there), and 3 km of it has an optical depth of
// 6.3, so the surface took the fog's own colour, and so did the sky it let
// through, which took the surface's camera-leg fog on top of its own. three.js
// has the answer for a sky layer, material.fog = false, and the Vulkan renderer
// ignored it:
//
//   part 2  under the film's fog the fogged layer is flat, the unfogged one
//           (additive and opaque, and an unlit MeshBasicMaterial) shows its map;
//   part 3  an unfogged additive layer that adds nothing leaves the sky what it
//           was (the sky it lets through is fogged as the sky beside it is),
//           where the fogged one turns it into haze. Limit: the test's own null
//           (the scene read back twice) with a wide margin.
//
// Plain exit-code program, not Catch2, the same shape as the other Vulkan tests
// here. Exits 42 (CTest "Skipped") when no Vulkan GPU is available.

#include "threepp/canvas/Canvas.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/Texture.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <vector>

using namespace threepp;
using vktest::kSkipCode;

namespace {

    constexpr int kW = 320, kH = 180;
    constexpr int kSettleFrames = 40;
    constexpr float kDomeRadius = 3000.f;

    // Red left half, blue right half, a white pair of columns every 16 texels (sRGB).
    std::shared_ptr<Texture> stripes() {
        constexpr int W = 256, H = 128;
        std::vector<unsigned char> data(static_cast<size_t>(W) * H * 4, 255);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                unsigned char* p = &data[(static_cast<size_t>(y) * W + x) * 4];
                const bool line = x % 16 < 2;
                p[0] = line ? 255 : (x < W / 2 ? 200 : 30);
                p[1] = line ? 255 : 30;
                p[2] = line ? 255 : (x < W / 2 ? 30 : 200);
            }
        }
        auto tex = Texture::create(Image{std::move(data), static_cast<unsigned>(W), static_cast<unsigned>(H), 0});
        tex->format = Format::RGBA;
        tex->colorSpace = ColorSpace::sRGB;
        tex->needsUpdate();
        return tex;
    }

    // An equirect sky with structure: a band of warm and cool lobes round the horizon (linear radiance).
    std::shared_ptr<Texture> lobedSky() {
        constexpr int W = 256, H = 128;
        std::vector<float> data(static_cast<size_t>(W) * H * 4, 1.f);
        for (int y = 0; y < H; ++y) {
            const float el = ((static_cast<float>(y) + 0.5f) / H - 0.5f) * 3.14159265f;
            const float base = 0.15f + 0.6f * (1.f - std::abs(el) / 1.5707963f);
            for (int x = 0; x < W; ++x) {
                const float az = (static_cast<float>(x) + 0.5f) / W * 6.2831853f;
                const float s = 0.5f + 0.5f * std::sin(az * 12.f) * std::cos(el * 6.f);
                float* p = &data[(static_cast<size_t>(y) * W + x) * 4];
                p[0] = base * (0.4f + 0.9f * s);
                p[1] = base * (0.5f + 0.4f * s);
                p[2] = base * (0.9f - 0.3f * s);
            }
        }
        auto tex = Texture::create(Image{std::move(data), static_cast<unsigned>(W), static_cast<unsigned>(H), 0});
        tex->format = Format::RGBA;
        tex->type = Type::Float;
        tex->colorSpace = ColorSpace::Linear;
        tex->mapping = Mapping::EquirectangularReflection;
        tex->needsUpdate();
        return tex;
    }

    // What a row of the upper third shows: pixels clearly red, clearly blue, white, and the spread of their luma.
    struct RowRead {
        int red = 0, blue = 0, white = 0;
        double lumaStd = 0.0;
    };
    RowRead readRow(const std::vector<unsigned char>& px, int y) {
        RowRead r;
        double sum = 0.0, sum2 = 0.0;
        for (int x = 0; x < kW; ++x) {
            const unsigned char* p = &px[(static_cast<size_t>(y) * kW + x) * 3];
            const int R = p[0], G = p[1], B = p[2];
            if (R > B + 40) ++r.red;
            if (B > R + 40) ++r.blue;
            if (std::min(R, std::min(G, B)) > 150) ++r.white;
            const double l = 0.2126 * R + 0.7152 * G + 0.0722 * B;
            sum += l;
            sum2 += l * l;
        }
        const double m = sum / kW;
        r.lumaStd = std::sqrt(std::max(sum2 / kW - m * m, 0.0));
        return r;
    }

    // Mean absolute difference, in 8-bit levels, over the upper third (the sky).
    double skyDiff(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
        double sum = 0.0;
        const size_t n = static_cast<size_t>(kW) * (kH / 3) * 3;
        for (size_t i = 0; i < n; ++i) sum += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        return sum / static_cast<double>(n);
    }

    enum class Kind { Opaque, Additive, Unlit };

    std::shared_ptr<Mesh> dome(Kind kind, bool fog, bool emits) {
        const auto geo = SphereGeometry::create(kDomeRadius, 96, 48);
        std::shared_ptr<Material> mat;
        if (kind == Kind::Unlit) {
            auto m = MeshBasicMaterial::create();
            m->map = stripes();
            mat = m;
        } else {
            auto m = MeshStandardMaterial::create();
            m->color = Color(0, 0, 0);
            m->emissive = emits ? Color(1, 1, 1) : Color(0, 0, 0);
            m->emissiveMap = stripes();
            m->emissiveIntensity = 1.f;
            if (kind == Kind::Additive) {
                m->transparent = true;
                m->blending = Blending::Additive;
                m->depthWrite = false;
            }
            mat = m;
        }
        mat->side = Side::Double;
        mat->fog = fog;
        auto mesh = Mesh::create(geo, mat);
        mesh->frustumCulled = false;
        return mesh;
    }

}// namespace

int main() {

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto gpu = vktest::openHeadlessVulkan("VulkanUnfoggedMaterial_test", kW, kH);
    if (!gpu) return kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;

    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);

    // Looking across the horizon at azimuth 0, where the sphere's u = 0.5 (the red/blue seam), tilted up 14 deg.
    PerspectiveCamera camera(50.f, static_cast<float>(kW) / kH, 0.05f, 6000.f);
    camera.position.set(0, 0, 0);
    camera.lookAt(Vector3{1.f, 0.25f, 0});
    camera.updateMatrixWorld();

    // Parts 1 and 2 under a dim sky, so an additive layer's own light is what the row shows; part 3 under a
    // bright one with structure, which a layer that lets it through must leave alone.
    const auto dim = vktest::constantEnv(0.02f);
    const auto lobed = lobedSky();
    Scene scene;
    const auto ground = Mesh::create(PlaneGeometry::create(400.f, 400.f), MeshStandardMaterial::create());
    ground->rotation.x = -3.14159265f / 2.f;
    ground->position.y = -2.f;
    scene.add(ground);
    auto sun = DirectionalLight::create(Color(1.f, 0.42f, 0.13f), 2.2f);
    sun->position.set(300.f, 30.f, 0.f);
    scene.add(sun);

    // The film's air: scene.fog exp2 0.0021 under an explicit height fog (0.0026 at -5 m, 22 m scale).
    VulkanRenderer::HeightFogSettings hf;
    hf.density = 0.0026f;
    hf.baseY = -5.f;
    hf.falloff = 22.f;
    hf.noiseAmount = 0.45f;

    const auto render = [&](const std::shared_ptr<Mesh>& layer, bool foggy, const std::shared_ptr<Texture>& sky) {
        scene.background = sky;
        scene.environment = sky;
        if (foggy) scene.fog = FogExp2(Color(0.24f, 0.25f, 0.28f), 0.0021f);
        else scene.fog.reset();
        renderer.setHeightFog(foggy ? std::optional(hf) : std::nullopt);
        if (layer) {
            scene.add(layer);
            renderer.setEmissiveCastsLight(*layer, false);
        }
        renderer.resetTemporalHistory();
        for (int i = 0; i < kSettleFrames; ++i) canvas.animateOnce([&] { renderer.render(scene, camera); });
        auto px = renderer.readRGBPixels();
        if (layer) scene.remove(*layer);
        return px;
    };

    const int row = kH / 6;// in the sky above the ground's horizon
    int failures = 0;
    const auto check = [&](const char* what, bool ok) {
        std::printf("  %s %s\n", ok ? "[ ok ]" : "[FAIL]", what);
        if (!ok) ++failures;
    };
    const auto shows = [&](const char* name, const RowRead& r) {
        std::printf("  %-38s red %3d  blue %3d  white %3d  luma std %6.1f\n", name, r.red, r.blue, r.white, r.lumaStd);
    };
    // The map's look along the row: both halves and several white line pairs, with a wide luma spread.
    const auto striped = [&](const RowRead& r) { return r.red > kW / 8 && r.blue > kW / 8 && r.white >= 6 && r.lumaStd > 40.0; };

    try {
        std::printf("part 1, no fog: an additive emissive map is read per uv, as an opaque one is\n");
        const auto opaque = render(dome(Kind::Opaque, true, true), false, dim);
        if (opaque.size() < static_cast<size_t>(kW) * kH * 3) {
            std::printf("readback too small: %zu\n", opaque.size());
            return 1;
        }
        const auto additive = render(dome(Kind::Additive, true, true), false, dim);
        const RowRead ro = readRow(opaque, row), ra = readRow(additive, row);
        shows("opaque", ro);
        shows("additive", ra);
        check("the opaque layer shows its map", striped(ro));
        check("the additive layer shows its map", striped(ra));

        std::printf("part 2, the film's fog over a layer 3 km out\n");
        const RowRead fa = readRow(render(dome(Kind::Additive, true, true), true, dim), row);
        const RowRead ua = readRow(render(dome(Kind::Additive, false, true), true, dim), row);
        const RowRead uo = readRow(render(dome(Kind::Opaque, false, true), true, dim), row);
        const RowRead uu = readRow(render(dome(Kind::Unlit, false, true), true, dim), row);
        shows("additive, fogged", fa);
        shows("additive, fog = false", ua);
        shows("opaque, fog = false", uo);
        shows("unlit basic, fog = false", uu);
        check("the fogged layer is the fog's flat colour", fa.red == 0 && fa.blue == 0 && fa.lumaStd < 10.0);
        check("the unfogged additive layer shows its map", striped(ua));
        check("the unfogged opaque layer shows its map", striped(uo));
        check("the unfogged unlit layer shows its map", striped(uu));

        std::printf("part 3, an unfogged additive layer that adds nothing leaves the fogged sky as it was\n");
        const auto bare = render(nullptr, true, lobed);
        const auto bare2 = render(nullptr, true, lobed);
        const double null = skyDiff(bare2, bare);
        const double dark = skyDiff(render(dome(Kind::Additive, false, false), true, lobed), bare);
        const double darkFogged = skyDiff(render(dome(Kind::Additive, true, false), true, lobed), bare);
        const double limit = std::max(4.0 * null, 1.5);
        std::printf("  sky against no layer: null %.3f, unfogged %.3f (limit %.3f), fogged %.3f\n", null, dark, limit,
                    darkFogged);
        check("the unfogged layer leaves the sky as it was", dark <= limit);
        check("a fogged one turns it into haze (so the test can tell)", darkFogged > 8.0 * limit);
    } catch (const std::exception& e) {
        std::printf("  FAIL: the renderer threw: %s\n", e.what());
        ++failures;
    }

    std::printf("unfogged material: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
