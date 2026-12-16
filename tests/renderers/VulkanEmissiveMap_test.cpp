// VulkanEmissiveMap_test: under an emissive map only what the map lights is a
// lamp. Each scene is a panel over a white floor, once with a map and once as
// geometry of the same lit shape without one, and the floor under them is lit
// alike, in the path tracer and in the frame:
//
//   [1] a panel whose map is white on its left half is a half-width panel;
//   [2] a 2 m panel whose map lights one 25 cm square is that square (the
//       map varies within its two triangles);
//   [3] the map follows its edits: repainted black, or slid onto its black half
//       by its uv transform, the panel lights nothing, and painted back it
//       lights as before;
//   [4] a panel whose uvs are packed to 16 bits (compressAttributes) lights the
//       floor as one with float uvs does.
//
// THREEPP_TEST_IMAGES=<dir>: the pictures are also written there as PPMs.
// Exit 42 (SKIP) without a Vulkan device with ray query.

#include "threepp/threepp.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 200, kH = 150;
    constexpr int kMap = 64;// texels a side

    using vktest::check;
    using vktest::constantEnv;
    using vktest::failures;

    // A kMap x kMap sRGB map, black but for the texels [x0, x1) x [y0, y1),
    // which are white. Row 0 is v = 0.
    std::shared_ptr<Texture> map(int x0, int x1, int y0, int y1) {
        std::vector<unsigned char> data(kMap * kMap * 4, 0);
        for (int y = 0; y < kMap; ++y)
            for (int x = 0; x < kMap; ++x) {
                unsigned char* p = &data[(y * kMap + x) * 4];
                p[0] = p[1] = p[2] = (x >= x0 && x < x1 && y >= y0 && y < y1) ? 255 : 0;
                p[3] = 255;
            }
        Image img{ImageData(std::move(data)), unsigned(kMap), unsigned(kMap)};
        auto  tex       = Texture::create(img);
        tex->format     = Format::RGBA;
        tex->colorSpace = ColorSpace::sRGB;
        tex->needsUpdate();
        return tex;
    }

    void repaint(Texture& tex, int x0, int x1, int y0, int y1) {
        auto& data = tex.image().data();
        for (int y = 0; y < kMap; ++y)
            for (int x = 0; x < kMap; ++x) {
                unsigned char* p = &data[(y * kMap + x) * 4];
                p[0] = p[1] = p[2] = (x >= x0 && x < x1 && y >= y0 && y < y1) ? 255 : 0;
            }
        tex.needsUpdate();
    }

    constexpr float kIntensity = 8.f;

    // A w x d panel at height y, its front face down: u runs along +x, v along +z.
    std::shared_ptr<Mesh> panel(float w, float d, float x, float y, float z, bool lit,
                                const std::shared_ptr<Texture>& emissiveMap = nullptr) {
        auto mat   = MeshStandardMaterial::create();
        mat->color = Color(0.f, 0.f, 0.f);
        if (lit) {
            mat->emissive          = Color(1.f, 1.f, 1.f);
            mat->emissiveIntensity = kIntensity;
            mat->emissiveMap       = emissiveMap;
        }
        auto m        = Mesh::create(PlaneGeometry::create(w, d), mat);
        m->rotation.x = math::PI / 2;// +z (the front) turned to -y
        m->position.set(x, y, z);
        return m;
    }

    std::shared_ptr<Scene> floorScene() {
        auto scene         = Scene::create();
        auto black         = constantEnv(0.f);
        scene->environment = black;
        scene->background  = black;
        auto mat           = MeshStandardMaterial::create();
        mat->color         = Color(0.8f, 0.8f, 0.8f);
        mat->roughness     = 1.f;
        auto floor         = Mesh::create(PlaneGeometry::create(8.f, 8.f), mat);
        floor->rotation.x  = -math::PI / 2;
        scene->add(floor);
        return scene;
    }

    // Linear luminance, row-major, top-down.
    using Picture = std::vector<double>;

    Picture traced(VulkanRenderer& renderer, Scene& scene, Camera& camera) {
        VulkanRenderer::PathTraceParams p;
        p.samplesPerFrame = 16;
        p.maxBounces      = 1;
        for (int i = 0; i < 2; ++i) renderer.render(scene, camera);
        std::vector<float> rgb;
        int                w = 0, h = 0;
        if (!renderer.pathTrace(scene, camera, 256, rgb, w, h, p) || w != kW || h != kH) {
            check(false, "a path trace");
            return Picture(std::size_t(kW) * kH, 0.0);
        }
        Picture out(std::size_t(kW) * kH);
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = 0.2126 * rgb[i * 3] + 0.7152 * rgb[i * 3 + 1] + 0.0722 * rgb[i * 3 + 2];
        }
        return out;
    }

    // The frame's picture, averaged over its last frames.
    Picture framed(VulkanRenderer& renderer, Scene& scene, Camera& camera) {
        for (int i = 0; i < 48; ++i) renderer.render(scene, camera);
        Picture out(std::size_t(kW) * kH, 0.0);
        constexpr int kAveraged = 8;
        for (int f = 0; f < kAveraged; ++f) {
            renderer.render(scene, camera);
            const auto px = renderer.readRGBPixels();
            if (px.size() != out.size() * 3) {
                check(false, "a readback");
                return out;
            }
            for (std::size_t i = 0; i < out.size(); ++i) {
                out[i] += (0.2126 * vktest::srgbByteToLinear(px[i * 3]) +
                           0.7152 * vktest::srgbByteToLinear(px[i * 3 + 1]) +
                           0.0722 * vktest::srgbByteToLinear(px[i * 3 + 2])) /
                          kAveraged;
            }
        }
        return out;
    }

    void save(const Picture& p, const std::string& name) {
        const char* dir = std::getenv("THREEPP_TEST_IMAGES");
        if (!dir || !*dir) return;
        std::vector<unsigned char> rgb(p.size() * 3);
        for (std::size_t i = 0; i < p.size(); ++i) {
            const double v = std::pow(std::clamp(p[i], 0.0, 1.0), 1.0 / 2.2);
            rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = static_cast<unsigned char>(v * 255.0 + 0.5);
        }
        vktest::writePpm(std::filesystem::path(dir) / (name + ".ppm"), rgb, kW, kH);
    }

    double mean(const Picture& p, int x0, int x1, int y0, int y1) {
        double s = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) s += p[std::size_t(y) * kW + x];
        return s / double((x1 - x0) * (y1 - y0));
    }

    // The floor: the lower half of the picture, whole and as six windows.
    double floorMean(const Picture& p) { return mean(p, 0, kW, kH / 2 + 5, kH); }

    double worstWindow(const Picture& a, const Picture& b) {
        double worst = 1.0;
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 3; ++i) {
                const int x0 = i * kW / 3, x1 = (i + 1) * kW / 3;
                const int y0 = kH / 2 + 5 + j * (kH / 2 - 5) / 2, y1 = kH / 2 + 5 + (j + 1) * (kH / 2 - 5) / 2;
                const double r = mean(a, x0, x1, y0, y1) / std::max(mean(b, x0, x1, y0, y1), 1e-9);
                if (std::abs(r - 1.0) > std::abs(worst - 1.0)) worst = r;
            }
        return worst;
    }

    void alike(const Picture& mapped, const Picture& shaped, const std::string& what) {
        const double whole = floorMean(mapped) / std::max(floorMean(shaped), 1e-9);
        const double worst = worstWindow(mapped, shaped);
        std::printf("  %s: floor %.4f against %.4f (%.3f), worst window %.3f\n", what.c_str(), floorMean(mapped),
                    floorMean(shaped), whole, worst);
        check(floorMean(shaped) > 0.002, what + ": the shaped panel lights the floor");
        check(std::abs(whole - 1.0) < 0.08, what + ": the mapped panel lights it as much");
        check(std::abs(worst - 1.0) < 0.2, what + ": and in the same places");
    }

}// namespace

int main() {
    std::printf("VulkanEmissiveMap_test\n");

    auto vk = vktest::openHeadlessVulkan("VulkanEmissiveMap_test", kW, kH);
    if (!vk) return vktest::kSkipCode;
    VulkanRenderer& renderer = *vk.renderer;
    if (!renderer.rayTracingSupported()) {
        std::printf("[skip] no ray query\n");
        return vktest::kSkipCode;
    }
    vktest::pinNativeOutput(renderer);
    renderer.setBloomIntensity(0.f);
    renderer.toneMapping         = ToneMapping::None;
    renderer.toneMappingExposure = 1.0f;

    auto camera = PerspectiveCamera::create(45, float(kW) / float(kH), 0.1f, 100.f);
    camera->position.set(0, 0.7f, 3.2f);
    camera->lookAt(0, 0.2f, 0);
    camera->updateMatrixWorld();

    const auto compare = [&](Scene& mapped, Scene& shaped, const std::string& name) {
        const auto a = traced(renderer, mapped, *camera);
        const auto b = traced(renderer, shaped, *camera);
        save(a, name + "_traced_mapped");
        save(b, name + "_traced_shaped");
        alike(a, b, name + ", path traced");
        const auto c = framed(renderer, mapped, *camera);
        const auto d = framed(renderer, shaped, *camera);
        save(c, name + "_frame_mapped");
        save(d, name + "_frame_shaped");
        alike(c, d, name + ", frame");
    };

    // ── 1. A map white on its left half ─────────────────────────────────────
    std::printf("\n[1] a panel lit on its left half is a half-width panel\n");
    auto halfMap = map(0, kMap / 2, 0, kMap);
    auto mapped  = floorScene();
    auto lamp    = panel(1.2f, 0.8f, 0.f, 1.f, 0.f, true, halfMap);
    mapped->add(lamp);
    auto shaped = floorScene();
    shaped->add(panel(0.6f, 0.8f, -0.3f, 1.f, 0.f, true));
    shaped->add(panel(0.6f, 0.8f, 0.3f, 1.f, 0.f, false));
    compare(*mapped, *shaped, "half");

    // ── 2. One lit square of a large panel ──────────────────────────────────
    // Texels [8, 16) of 64 in u and v of a 2 m panel: a 25 cm square centred
    // 62.5 cm left of and behind the panel's centre.
    std::printf("\n[2] a panel lit in one square is that square\n");
    {
        auto big = floorScene();
        big->add(panel(2.f, 2.f, 0.f, 1.f, 0.f, true, map(8, 16, 8, 16)));
        auto square = floorScene();
        square->add(panel(0.25f, 0.25f, -0.625f, 1.f, -0.625f, true));
        // The rest of the panel, a hair above the square so that it is not cut.
        square->add(panel(2.f, 2.f, 0.f, 1.001f, 0.f, false));
        compare(*big, *square, "square");
    }

    // ── 3. The map's edits ──────────────────────────────────────────────────
    std::printf("\n[3] the lamp follows its map's edits\n");
    {
        const double before = floorMean(framed(renderer, *mapped, *camera));
        repaint(*halfMap, 0, 0, 0, 0);
        const double black = floorMean(framed(renderer, *mapped, *camera));
        repaint(*halfMap, 0, kMap / 2, 0, kMap);
        const double again = floorMean(framed(renderer, *mapped, *camera));
        halfMap->repeat.set(0.5f, 1.f);
        halfMap->offset.set(0.5f, 0.f);
        const double slid = floorMean(framed(renderer, *mapped, *camera));
        halfMap->repeat.set(1.f, 1.f);
        halfMap->offset.set(0.f, 0.f);
        const double back = floorMean(framed(renderer, *mapped, *camera));
        std::printf("  floor: %.4f | painted black %.4f | painted back %.4f | slid onto black %.4f | back %.4f\n",
                    before, black, again, slid, back);
        // 56 frames after each edit, the temporal filters still settling: an
        // edit they are not told of is a third of the way there by then.
        check(before > 0.002, "the panel lights the floor");
        check(black < 0.15 * before, "painted black, it lights nothing");
        check(std::abs(again / before - 1.0) < 0.1, "painted back, it lights as before");
        check(slid < 0.15 * before, "its uv transform slid onto the black half, it lights nothing");
        check(std::abs(back / before - 1.0) < 0.1, "and slid back, as before");
    }

    // ── 4. Packed uvs ───────────────────────────────────────────────────────
    // The lit half is the one away from uv (0, 0): uvs that are not read would
    // put the whole panel on a black texel.
    std::printf("\n[4] packed uvs are read as float ones are\n");
    {
        auto rightHalf = map(kMap / 2, kMap, 0, kMap);
        auto floats    = floorScene();
        floats->add(panel(1.2f, 0.8f, 0.f, 1.f, 0.f, true, rightHalf));
        auto packed     = floorScene();
        auto packedLamp = panel(1.2f, 0.8f, 0.f, 1.f, 0.f, true, rightHalf);
        compressAttributes(*packedLamp->geometry());
        check(packedLamp->geometry()->getAttribute("uv")->type() != AttributeType::Float, "the uvs are packed");
        packed->add(packedLamp);
        compare(*packed, *floats, "packed");
    }

    if (failures) std::printf("\n%d check(s) failed\n", failures);
    return failures ? 1 : 0;
}
