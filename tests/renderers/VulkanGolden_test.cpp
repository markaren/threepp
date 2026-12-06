// VulkanGolden_test — golden-image regression net for the Vulkan deferred path.
//
// The Vulkan deferred renderer + denoiser is the most regression-prone code in
// the tree (see the long history of temporal-artifact fixes: ghosting, slow-pan
// smear, fireflies, albedo demod, ReSTIR feedback loops, …) and had ZERO
// automated coverage. This renders a few fixed, deterministic scenes that
// exercise those paths and compares each to a committed reference, so a fix can
// no longer silently rot three changes later. Past the first three, each scene
// pins one stage of the deferred shade (sun shadows, the lamp list, probe GI,
// the fog froxels, clouds, the ocean branch, shadow maps, MSAA dispatch B), so
// a change that moves a stage shows up in the scene that owns it. The last two
// pin displacementMap against a plane displaced on the CPU: displace_map must
// render what displace_reference does.
//
// Run standalone (it's a plain exit-code program, not Catch2):
//   VulkanGolden_test            compare to tests/renderers/golden/<name>.ppm;
//                                exit nonzero if any scene regresses
//   VulkanGolden_test --update   (re)write references — ONLY after an
//                                intentional, reviewed change to renderer output
//   --only <a,b,...>             render only those scenes, in that order
//   --dump <dir>                 write each compared render there as <scene>.ppm,
//                                for diffing a failure against its reference
// Or via CTest: `ctest -R VulkanGolden_test`. Exits 42 (→ CTest "Skipped") when
// no Vulkan device is available.
//
// Without ray tracing (a device without ray query, or THREEPP_VULKAN_NO_RT set)
// the renderer runs its raster path, whose pictures differ from the traced ones
// by design, so those references live apart in tests/renderers/golden_nort/
// under the same gates. The renderer's rayTracingSupported() picks the set.
//
// References are PPM (raw readRGBPixels bytes — no codec/flip/channel ambiguity,
// byte-exact round-trip). They are GPU/driver-sensitive: the tolerance is set
// well above same-GPU run-to-run noise (measured ≈61 dB / maxD≤1), so regenerate
// with --update if you move to different hardware. This is a local pre-push
// check, not a hard cross-hardware CI gate.

#include "threepp/threepp.hpp"

#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/renderers/vulkan/DisplacedNormals.hpp"
#include "threepp/renderers/vulkan/EdgeRefine.hpp"

#include "capture_util.hpp"// examples/libs (shared via target include dir)
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace threepp;
using vktest::kSkipCode;
namespace fs = std::filesystem;

namespace {

    constexpr int kW = 384, kH = 256;
    constexpr int kFrames = 200;     // static camera → TAA/denoiser/accumulator converge
    constexpr double kMinPsnr = 40.0;// PSNR gate (measured same-GPU floor ≈ 61 dB)
    constexpr int kMaxDelta = 32;    // default per-channel gate — catches firefly/hot-pixel
                                     // regressions PSNR can miss (glass/metal run-to-run maxD ≤ 10).
                                     // Overridable per scene (see GoldenScene::maxDelta): the
                                     // emissive-only room drives ReSTIR DI at its noisiest, with a
                                     // measured run-to-run per-channel floor of ~70 on a few pixels
                                     // (hot% ~0.03), so a tight maxD flakes there. Its aggregate
                                     // PSNR stays ~51 dB and is the real regression signal.
    // Every frame of every scene renders at this one simulation time. The
    // shade's time inputs (the water's drift, the ocean spectrum, the cloud
    // clock) otherwise follow a clock that keeps running across the scenes, so
    // a scene's picture would depend on its place in the list; a still clock
    // also leaves the TAA blend at its one-frame weight, as the stepped
    // headless clock did.
    constexpr double kSimTime = 10.0;

    // Raw-RGB PPM I/O — what readRGBPixels gives us, byte-exact both ways.
    using vktest::writePpm;
    using vktest::readPpm;

    struct GoldenScene {
        std::string name;
        std::function<void(Scene&, PerspectiveCamera&, const std::shared_ptr<Texture>&)> build;
        int maxDelta = kMaxDelta;// per-scene hot-pixel gate; default unless noisier
        // Renderer settings the scene needs beyond the harness's. Every scene
        // starts from the harness's settings, so one scene's switch never leaks
        // into the next.
        std::function<void(VulkanRenderer&)> setup;
        // Compare against another scene's reference (empty = its own); such a
        // scene never writes a reference of its own under --update.
        std::string reference;
        // A scene whose feature is not built yet: rendered and reported, but
        // neither a failure nor a missing reference until this is cleared.
        const char* pending = nullptr;
    };

    std::shared_ptr<MeshStandardMaterial> matte(const Color& c, float roughness = 0.9f) {
        return MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(c).roughness(roughness).metalness(0.f));
    }

    std::shared_ptr<Mesh> groundPlane(float size, const Color& c) {
        auto g = Mesh::create(PlaneGeometry::create(size, size), matte(c));
        g->rotation.x = -math::PI / 2.f;
        return g;
    }

    // The emissive scene's closed matte room (inner faces, floor at y = -1),
    // dark outside and with no environment light.
    void addClosedRoom(Scene& s) {
        s.background = Color(0.01f, 0.01f, 0.015f);
        s.environment = nullptr;
        auto room = matte(Color(0.55f, 0.55f, 0.55f));
        room->side = Side::Back;
        auto box = Mesh::create(BoxGeometry::create(6.f, 4.f, 6.f), room);
        box->position.set(0.f, 1.f, 0.f);
        s.add(box);
    }

    // A spot light aimed at `at`. The target is a child of the scene so that it
    // lives as long as the light and its world matrix is kept current.
    void addSpot(Scene& s, const Color& c, float intensity, const Vector3& from, const Vector3& at,
                 float angle, float penumbra) {
        auto target = Object3D::create();
        target->position.copy(at);
        s.add(target);
        auto spot = SpotLight::create(c, intensity, 0.f, angle, penumbra, 2.f);
        spot->position.copy(from);
        spot->setTarget(*target);
        // The lamps of these rooms cast shadows in both shadow modes: the rays
        // shadow every lamp, the maps only a lamp that asks (castShadow), so
        // without this the no-RT picture would light through the room's walls.
        spot->castShadow = true;
        s.add(spot);
    }

    // The lamps scene: the closed room, its emissive cube, a glossy sphere to
    // carry the lamps' highlights, four coloured point lamps and one spot.
    void buildLampRoom(Scene& s, PerspectiveCamera& cam) {
        addClosedRoom(s);
        auto em = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color(1.f, 0.9f, 0.7f)).roughness(0.5f).metalness(0.f));
        em->emissive = Color(1.f, 0.85f, 0.55f);
        em->emissiveIntensity = 3.f;
        auto cube = Mesh::create(BoxGeometry::create(0.6f, 0.6f, 0.6f), em);
        cube->position.set(-1.2f, -0.7f, -1.2f);
        s.add(cube);
        auto glossy = Mesh::create(SphereGeometry::create(0.7f, 64, 32),
                                   MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                                        .color(Color(0.8f, 0.8f, 0.8f))
                                                                        .roughness(0.2f)
                                                                        .metalness(0.f)));
        glossy->position.set(0.3f, -0.3f, -0.2f);
        s.add(glossy);

        const struct {
            Color c;
            Vector3 p;
        } lamps[4] = {{Color(1.f, 0.25f, 0.2f), Vector3(-2.2f, 2.2f, -2.2f)},
                      {Color(0.2f, 1.f, 0.3f), Vector3(2.2f, 2.2f, -2.2f)},
                      {Color(0.25f, 0.4f, 1.f), Vector3(-2.2f, 0.2f, 1.6f)},
                      {Color(1.f, 0.8f, 0.3f), Vector3(1.8f, 0.0f, 0.4f)}};
        for (const auto& l : lamps) {
            auto p = PointLight::create(l.c, 2.f, 4.f, 2.f);
            p->position.copy(l.p);
            p->castShadow = true;// as addSpot: a map only for a lamp that asks
            s.add(p);
        }
        // The spot sits in the far corner and points back toward the camera,
        // so the fog scene's beam scatters forward into the view.
        addSpot(s, Color(1.f, 0.95f, 0.85f), 80.f, Vector3(-2.6f, 2.8f, -2.6f), Vector3(0.9f, -1.f, 0.9f),
                0.3f, 0.25f);

        cam.position.set(2.0f, 1.5f, 2.4f);
        cam.lookAt(Vector3(-0.3f, 0.f, -0.6f));
    }

    // A sun over a ground plane with a box and a sphere casting onto it, under
    // the sky env. The sun is set soft so the penumbra is part of the picture.
    void buildSunYard(Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
        s.background = env;
        s.environment = env;
        s.add(groundPlane(30.f, Color(0.6f, 0.58f, 0.55f)));
        auto box = Mesh::create(BoxGeometry::create(1.f, 1.6f, 1.f), matte(Color(0.75f, 0.3f, 0.2f), 0.7f));
        box->position.set(-1.0f, 0.8f, 0.f);
        s.add(box);
        auto sph = Mesh::create(SphereGeometry::create(0.6f, 64, 32), matte(Color(0.2f, 0.4f, 0.75f), 0.5f));
        sph->position.set(1.1f, 0.9f, 0.6f);
        s.add(sph);
        auto sun = DirectionalLight::create(Color(1.f, 0.96f, 0.9f), 3.f);
        sun->position.set(-6.f, 7.f, -3.f);
        s.add(sun);
        cam.position.set(0.f, 3.2f, 6.f);
        cam.lookAt(Vector3(0.f, 0.3f, 0.f));
    }

    void sunShadowSetup(VulkanRenderer& r) {
        r.setSunAngularRadius(2.f);
    }

    // The displacement scenes' height field: a terrace along one side, a
    // raised disc and shallow ridges, symmetric about v = 0.5 so the texture's
    // row order cannot matter. One texel per vertex (the plane has
    // kDispTex - 1 segments a side) and nearest filtering, so the CPU
    // reference displaces each vertex by exactly the texel the GPU reads.
    constexpr int kDispTex = 256;
    constexpr float kDispSize = 4.f, kDispScale = 0.4f, kDispBias = -0.1f;

    float dispHeight(float u, float v) {
        auto smooth = [](float e0, float e1, float x) {
            const float t = std::clamp((x - e0) / (e1 - e0), 0.f, 1.f);
            return t * t * (3.f - 2.f * t);
        };
        const float terrace = 0.5f * (1.f - smooth(0.26f, 0.30f, u));
        const float r = std::hypot(u - 0.62f, v - 0.5f);
        const float disc = 1.f - smooth(0.14f, 0.17f, r);
        const float ridges = 0.12f * (0.5f + 0.5f * std::cos(2.f * math::PI * 6.f * (v - 0.5f)));
        return std::clamp(std::max(terrace, disc) + ridges * smooth(0.32f, 0.36f, u), 0.f, 1.f);
    }

    std::shared_ptr<DataTexture> dispTexture() {
        std::vector<unsigned char> px(kDispTex * kDispTex * 4);
        for (int j = 0; j < kDispTex; ++j) {
            for (int i = 0; i < kDispTex; ++i) {
                const float h = dispHeight((i + 0.5f) / kDispTex, (j + 0.5f) / kDispTex);
                const auto b = static_cast<unsigned char>(std::lround(h * 255.f));
                unsigned char* p = &px[(j * kDispTex + i) * 4];
                p[0] = p[1] = p[2] = b;
                p[3] = 255;
            }
        }
        auto tex = DataTexture::create(px, kDispTex, kDispTex);
        tex->format = Format::RGBA;
        tex->needsUpdate();
        return tex;
    }

    // A matte plane over the height field. The renderer shades a displaced mesh
    // with normals recomputed from its displaced triangles
    // (vulkan::displacedNormals, one implementation for both), so a relief has
    // a lit side and a dark side. `onCpu` displaces the vertices and recomputes
    // the normals here, which is the reference; otherwise the material's
    // displacementMap is set and the renderer must do both.
    std::shared_ptr<Mesh> displacedPlane(const std::shared_ptr<DataTexture>& tex, bool onCpu) {
        auto geom = PlaneGeometry::create(kDispSize, kDispSize, kDispTex - 1, kDispTex - 1);
        auto mat = matte(Color(0.62f, 0.6f, 0.56f), 0.85f);
        if (onCpu) {
            const auto& data = tex->image().data<unsigned char>();
            auto& pos = geom->getAttribute<float>("position")->array();
            const auto& uv = geom->getAttribute<float>("uv")->array();
            const std::vector<float> flat = pos;
            for (size_t k = 0; k < pos.size() / 3; ++k) {
                const int i = std::min(static_cast<int>(uv[k * 2] * kDispTex), kDispTex - 1);
                const int j = std::min(static_cast<int>(uv[k * 2 + 1] * kDispTex), kDispTex - 1);
                const float h = data[(j * kDispTex + i) * 4] / 255.f;
                pos[k * 3 + 2] += h * kDispScale + kDispBias;// object-space normal is +Z
            }
            auto& nrm = geom->getAttribute<float>("normal")->array();
            const auto& gi = geom->getIndex()->array();
            std::vector<float> shaded;
            vulkan::displacedNormals(flat.data(), pos.data(), nrm.data(), pos.size() / 3, gi.data(), gi.size(), shaded);
            nrm = shaded;
        } else {
            mat->displacementMap = tex;
            mat->displacementScale = kDispScale;
            mat->displacementBias = kDispBias;
        }
        auto m = Mesh::create(geom, mat);
        m->rotation.x = -math::PI / 2.f;
        return m;
    }

    // The coarse plane (two triangles) the renderer refines for displace_coarse
    // (VulkanRenderer::setDisplacementDetail(kCoarsePixelEdge, kCoarseMinEdge),
    // focus = the scene's camera), or, `onCpu`, the same refinement and
    // displacement done here with the renderer's own edge test
    // (vulkan::ScreenEdgeTest), at the golden's output height.
    constexpr float kCoarsePixelEdge = 1.f, kCoarseMinEdge = 0.01f;

    std::shared_ptr<Mesh> coarsePlane(const std::shared_ptr<DataTexture>& tex, const PerspectiveCamera& cam, bool onCpu) {
        auto geom = PlaneGeometry::create(kDispSize, kDispSize, 1, 1);
        auto mat = matte(Color(0.62f, 0.6f, 0.56f), 0.85f);
        auto m = Mesh::create(geom, mat);
        m->rotation.x = -math::PI / 2.f;
        if (!onCpu) {
            mat->displacementMap = tex;
            mat->displacementScale = kDispScale;
            mat->displacementBias = kDispBias;
            return m;
        }
        m->updateMatrixWorld();
        std::vector<vulkan::RefineAttribute> attrs;
        attrs.push_back({geom->getAttribute<float>("position")->array(), 3, false});
        attrs.push_back({geom->getAttribute<float>("normal")->array(), 3, true});
        attrs.push_back({geom->getAttribute<float>("uv")->array(), 2, false});
        const auto& gi = geom->getIndex()->array();
        std::vector<uint32_t> idx(gi.begin(), gi.end());
        // The renderer's edge test, filled as its focus capture fills it.
        vulkan::ScreenEdgeTest edge;
        std::copy(m->matrixWorld->elements.begin(), m->matrixWorld->elements.end(), edge.world.begin());
        std::copy(cam.matrixWorldInverse.elements.begin(), cam.matrixWorldInverse.elements.end(), edge.view.begin());
        edge.eye = {cam.position.x, cam.position.y, cam.position.z};
        edge.halfY = std::tan(0.5f * cam.getEffectiveFOV() * math::DEG2RAD);
        edge.halfX = edge.halfY * cam.aspect;
        edge.pixelAngle = 2.f * edge.halfY / static_cast<float>(kH);
        edge.pixelEdge = kCoarsePixelEdge;
        edge.minEdge = kCoarseMinEdge;
        edge.reach = std::max(std::abs(kDispBias), std::abs(kDispScale + kDispBias));
        vulkan::refineByEdges(idx, attrs, edge);
        const auto& data = tex->image().data<unsigned char>();
        auto& pos = attrs[0].data;
        const auto& uv = attrs[2].data;
        const std::vector<float> flat = pos;
        for (size_t k = 0; k < pos.size() / 3; ++k) {
            const int i = std::min(static_cast<int>(std::floor(uv[k * 2] * kDispTex)), kDispTex - 1);
            const int j = std::min(static_cast<int>(std::floor(uv[k * 2 + 1] * kDispTex)), kDispTex - 1);
            pos[k * 3 + 2] += data[(j * kDispTex + i) * 4] / 255.f * kDispScale + kDispBias;// normal +Z
        }
        std::vector<float> shaded;
        vulkan::displacedNormals(flat.data(), pos.data(), attrs[1].data.data(), pos.size() / 3, idx.data(), idx.size(), shaded);
        attrs[1].data = std::move(shaded);
        auto out = BufferGeometry::create();
        out->setAttribute("position", FloatBufferAttribute::create(std::move(attrs[0].data), 3));
        out->setAttribute("normal", FloatBufferAttribute::create(std::move(attrs[1].data), 3));
        out->setAttribute("uv", FloatBufferAttribute::create(std::move(attrs[2].data), 2));
        out->setIndex(std::vector<unsigned int>(idx.begin(), idx.end()));
        auto r = Mesh::create(out, mat);
        r->rotation.x = -math::PI / 2.f;
        return r;
    }

    // A low sun from -X across the plane, so the terrace's edge, the disc and
    // the ridges each throw a shadow, under the sky env for the AO and GI.
    void buildDisplaced(Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env, bool onCpu,
                        bool coarse = false) {
        s.background = env;
        s.environment = env;
        cam.position.set(1.6f, 2.4f, 4.0f);
        cam.lookAt(Vector3(0.f, 0.f, 0.f));
        cam.updateMatrixWorld();
        if (coarse) s.add(coarsePlane(dispTexture(), cam, onCpu));
        else s.add(displacedPlane(dispTexture(), onCpu));
        auto sun = DirectionalLight::create(Color(1.f, 0.94f, 0.85f), 3.f);
        sun->position.set(-6.f, 2.2f, -1.f);
        s.add(sun);
    }

}// namespace

int main(int argc, char** argv) {
    bool update = false;
    std::string only, dump;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--update") == 0) update = true;
        // Diagnostics: --only <a,b,...> runs those scenes in the order given;
        // --dump <dir> writes every compared render there as <scene>.ppm.
        if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump = argv[++i];
    }

    // Construction throws without a Vulkan device (or a display) — treat that as
    // a CTest skip rather than a failure.
    auto gpu = vktest::openHeadlessVulkan("VulkanGolden_test", kW, kH);
    if (!gpu) return kSkipCode;
    Canvas& canvas = *gpu.canvas;
    VulkanRenderer& renderer = *gpu.renderer;

    renderer.setDenoise(true);
    renderer.setRestirDIEnabled(true);
    renderer.setFireflyClamp(6.0f);
    renderer.setRenderScale(1.0f);// full-res readback, no upscale variance
    // Pin the golden gate to the plain TAA resolve — the one path every build
    // has. DLSS output shifts with every NGX model/DLL update (and across GPU
    // generations), and FSR is a compile-time option, so leaving either enabled
    // makes the references diverge between machines. Both are no-ops when the
    // feature isn't built in.
    renderer.setDlss(false);
    renderer.setFsr(false);
    // The references are the standard path's pictures. A mesh of virtualized_min_triangles or more draws from its
    // cluster cut instead, up to a pixel off its own triangles (by design, not the same picture): displace_reference's
    // plane of 130 000 triangles is one, and it is the ground truth displace_map is held to. The cluster path has its
    // own tests (python/tests/test_virtualized_geometry.py).
    renderer.setVirtualizedGeometry(false);
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = 1.0f;
    renderer.setClearColor(Color(0.f, 0.f, 0.f));

    // The harness's settings for everything a scene's setup may change, read
    // back rather than restated so the first three scenes keep rendering under
    // exactly the renderer's defaults.
    const uint32_t msaa0 = renderer.gbufferMsaa();
    const auto shadowMode0 = renderer.shadowMode();
    const bool probeGI0 = renderer.probeGI();
    const auto clouds0 = renderer.clouds();
    const auto heightFog0 = renderer.heightFog();
    const auto volumetrics0 = renderer.deferredVolumetrics();
    const float sunRadius0 = renderer.sunAngularRadius();
    const float dispPixelEdge0 = renderer.displacementPixelEdge();
    const float dispMinEdge0 = renderer.displacementMinEdge();
    auto resetSettings = [&] {
        renderer.setDisplacementDetail(dispPixelEdge0, dispMinEdge0);
        renderer.setGbufferMsaa(msaa0);
        renderer.setShadowMode(shadowMode0);
        renderer.setProbeGI(probeGI0);
        renderer.setClouds(clouds0);
        renderer.setHeightFog(heightFog0);
        renderer.setDeferredVolumetrics(volumetrics0.first, volumetrics0.second);
        renderer.setSunAngularRadius(sunRadius0);
    };

    RGBELoader rgbe;
    auto env = rgbe.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr");

    auto buildGlass = [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
        s.background = env;
        s.environment = env;
        const Color cols[3] = {Color(0.85f, 0.12f, 0.10f), Color(0.10f, 0.75f, 0.18f),
                               Color(0.12f, 0.28f, 0.88f)};
        for (int i = 0; i < 3; ++i) {
            auto m = MeshStandardMaterial::create(
                    MeshStandardMaterial::Params{}.color(cols[i]).roughness(0.6f).metalness(0.f));
            auto b = Mesh::create(BoxGeometry::create(1.1f, 1.1f, 0.3f), m);
            b->position.set((i - 1) * 1.4f, 0.f, -2.f);
            s.add(b);
        }
        auto glass = MeshPhysicalMaterial::create();
        glass->color = Color::white;
        glass->roughness = 0.04f;
        glass->metalness = 0.f;
        glass->transmission = 1.f;
        glass->setIor(1.5f);
        glass->thickness = 1.0f;
        auto sph = Mesh::create(SphereGeometry::create(1.0f, 64, 32), glass);
        s.add(sph);
        cam.position.set(0.f, 0.5f, 3.6f);
        cam.lookAt(Vector3(0.f, 0.f, -1.f));
    };

    auto addMetalSpheres = [](Scene& s) {
        const float rough[2] = {0.08f, 0.35f};
        for (int i = 0; i < 2; ++i) {
            auto m = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                          .color(Color(0.95f, 0.93f, 0.88f))
                                                          .metalness(1.f)
                                                          .roughness(rough[i]));
            auto sp = Mesh::create(SphereGeometry::create(0.9f, 64, 32), m);
            sp->position.set((i == 0 ? -1.1f : 1.1f), 0.f, 0.f);
            s.add(sp);
        }
    };

    // The scenes render one after another on one renderer; buildCurrent resets
    // its temporal state before each, so a scene's reference does not depend
    // on its place in this list. The floors in the comments are two runs of
    // the same binary against references it wrote, on one GPU, with and
    // without RT.
    const std::vector<GoldenScene> allScenes = {
            // Glass sphere over a colour triptych: refraction through a closed
            // dielectric + env reflection. The transmission/ordering path.
            {"glass", buildGlass},
            // Two metal spheres (smooth + glossy) under IBL: specular reflection,
            // Fresnel, and the GGX multiscatter energy-compensation path.
            {"metal", [&](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 s.background = env;
                 s.environment = env;
                 addMetalSpheres(s);
                 cam.position.set(0.f, 0.4f, 3.6f);
                 cam.lookAt(Vector3(0.f, 0.f, 0.f));
             }},
            // Emissive cube as the ONLY light in a matte room (env disabled):
            // the emissive-NEE / direct-lighting determinism repro.
            {"emissive", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>&) {
                 addClosedRoom(s);
                 auto em = MeshStandardMaterial::create(
                         MeshStandardMaterial::Params{}.color(Color(1.f, 0.9f, 0.7f)).roughness(0.5f).metalness(0.f));
                 em->emissive = Color(1.f, 0.85f, 0.55f);
                 em->emissiveIntensity = 6.f;
                 auto cube = Mesh::create(BoxGeometry::create(0.6f, 0.6f, 0.6f), em);
                 cube->position.set(0.f, 0.6f, 0.f);
                 s.add(cube);
                 cam.position.set(2.0f, 1.5f, 2.4f);
                 cam.lookAt(Vector3(0.f, 0.6f, 0.f));
             },
             /*maxDelta=*/96},// ReSTIR DI floor ~70 here; gate above it (PSNR is the real signal)
            // A soft sun over a yard: the sun's shadow rays, the angular-radius
            // jitter and the shadow-ratio channel that denoises them. Floor:
            // bit-exact with and without RT.
            {"sun_shadows", buildSunYard, kMaxDelta, sunShadowSetup},
            // The same yard with the sun's shadows from cascaded maps instead of
            // rays: the shadow-map permutation of the shade. Without RT this is
            // the same picture as sun_shadows, whose Auto mode runs maps there.
            // Floor: bit-exact with and without RT.
            {"shadow_maps", buildSunYard, kMaxDelta, [](VulkanRenderer& r) {
                 sunShadowSetup(r);
                 r.setShadowMode(VulkanRenderer::ShadowMode::ShadowMaps);
             }},
            // Four coloured point lamps and a spot in the closed room: the
            // clustered light list, ReSTIR DI choosing among several lamps and
            // the lamps' specular on a glossy sphere. Floor: bit-exact with and
            // without RT. The gate is emissive's all the same: a one-frame
            // perturbation upstream of the (then) ReSTIR reservoirs (the previous scene's
            // environment sun on the first frame, before the lights were packed
            // after the env refresh) moved the picture to 43 dB / maxD 35.
            {"lamps", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>&) {
                 buildLampRoom(s, cam);
             },
             /*maxDelta=*/96},
            // The lamp room filled with height fog and volumetric spot beams:
            // the froxel medium, the fog legs on direct light, the GI
            // recombine and the mirror ray through the fog. The spot faces the
            // camera so its beam scatters forward into the view. Floor:
            // bit-exact with and without RT; gated as lamps for the same reason.
            {"fog_froxels", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>&) {
                 buildLampRoom(s, cam);
             },
             /*maxDelta=*/96, [](VulkanRenderer& r) {
                 VulkanRenderer::HeightFogSettings hf;
                 hf.density = 0.2f;
                 hf.baseY = -1.f;
                 hf.falloff = 6.f;
                 hf.noiseAmount = 0.f;// a smooth profile, independent of the noise field
                 r.setHeightFog(hf);
                 r.setDeferredVolumetrics(0.3f, 0.6f);
             }},
            // A room open to the sky on one side and lit only through that
            // opening: the GI gather falls back to the probe grid for the
            // bounces the one-bounce gather cannot reach. Without RT there is no
            // probe grid (setProbeGI(true) is refused) and the room shows the
            // cosmetic ambient instead. Floor: bit-exact with and without RT.
            {"probe_gi", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 s.background = env;
                 s.environment = env;
                 auto wallMat = matte(Color(0.6f, 0.58f, 0.55f));
                 wallMat->side = Side::Double;
                 auto plane = [&](float w, float h, const Vector3& p, const Euler& rot) {
                     auto m = Mesh::create(PlaneGeometry::create(w, h), wallMat);
                     m->position.copy(p);
                     m->rotation.copy(rot);
                     s.add(m);
                 };
                 // Floor, ceiling, back and side walls; the +X wall is left out.
                 plane(6.f, 6.f, Vector3(0.f, -1.f, 0.f), Euler(-math::PI / 2.f, 0.f, 0.f));
                 plane(6.f, 6.f, Vector3(0.f, 3.f, 0.f), Euler(math::PI / 2.f, 0.f, 0.f));
                 plane(6.f, 4.f, Vector3(0.f, 1.f, -3.f), Euler(0.f, 0.f, 0.f));
                 plane(6.f, 4.f, Vector3(0.f, 1.f, 3.f), Euler(0.f, math::PI, 0.f));
                 plane(6.f, 4.f, Vector3(-3.f, 1.f, 0.f), Euler(0.f, math::PI / 2.f, 0.f));
                 auto block = Mesh::create(BoxGeometry::create(1.f, 1.2f, 1.f), matte(Color(0.7f, 0.35f, 0.25f)));
                 block->position.set(-1.2f, -0.4f, -0.8f);
                 s.add(block);
                 cam.position.set(-2.6f, 1.0f, 2.7f);
                 cam.lookAt(Vector3(1.0f, 0.7f, -1.5f));
             },
             kMaxDelta, [](VulkanRenderer& r) { r.setProbeGI(true); }},
            // The metal spheres on a ground plane under a cloud deck with the
            // sun low: the cloud march over the sky and its composite over the
            // ground and in the reflections. Wind and churn are stopped so the
            // deck holds still. Floor: bit-exact with and without RT.
            {"clouds", [&](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 s.background = env;
                 s.environment = env;
                 addMetalSpheres(s);
                 auto ground = groundPlane(400.f, Color(0.35f, 0.33f, 0.3f));
                 ground->position.y = -0.9f;
                 s.add(ground);
                 auto sun = DirectionalLight::create(Color(1.f, 0.85f, 0.65f), 3.f);
                 sun->position.set(-20.f, 4.f, -30.f);
                 s.add(sun);
                 cam.position.set(0.f, 0.2f, 4.2f);
                 cam.lookAt(Vector3(0.f, 1.2f, 0.f));
             },
             kMaxDelta, [](VulkanRenderer& r) {
                 VulkanRenderer::CloudSettings cs;
                 cs.coverage = 0.55f;
                 cs.bottomY = 600.f;
                 cs.topY = 1400.f;
                 cs.wind = Vector3(0.f, 0.f, 0.f);
                 cs.evolveSpeed = 0.f;
                 r.setClouds(cs);
             }},
            // An FFT ocean with a box floating in it under the sky env: the
            // water branch of the shade, its reflection and the fine-cascade
            // normal, with the wake samplers at their dummies. The one scene
            // that is not bit-exact run to run: floor 80 dB / maxD 2 with RT,
            // 92 dB / maxD 1 without.
            {"ocean", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 s.background = env;
                 s.environment = env;
                 Ocean::Options opts;
                 opts.size = 400.f;
                 s.add(Ocean::create(opts));
                 auto box = Mesh::create(BoxGeometry::create(2.f, 1.f, 2.f), matte(Color(0.8f, 0.45f, 0.15f), 0.6f));
                 box->position.set(0.f, 0.1f, 0.f);
                 s.add(box);
                 cam.position.set(0.f, 4.f, 10.f);
                 cam.lookAt(Vector3(0.f, 0.f, 0.f));
             }},
            // The glass scene with a 4x G-buffer: the per-sample edge shading of
            // dispatch B, its coverage accounting and per-sample ray origins.
            // Floor: bit-exact with and without RT.
            {"msaa4_glass", buildGlass, kMaxDelta, [](VulkanRenderer& r) { r.setGbufferMsaa(4); }},
            // A plane displaced on the CPU from a height texture (a terrace, a
            // disc, ridges) under a low sun: the ground truth for
            // displacementMap, since raster, shadow rays, AO and GI all see the
            // same displaced triangles.
            {"displace_reference", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 buildDisplaced(s, cam, env, /*onCpu=*/true);
             },
             kMaxDelta, sunShadowSetup},
            // The same flat plane with the height texture as its
            // displacementMap: it must match displace_reference, raster and
            // rays alike (plans/vulkan-displacement-maps.md).
            {"displace_map", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 buildDisplaced(s, cam, env, /*onCpu=*/false);
             },
             kMaxDelta, sunShadowSetup, "displace_reference"},
            // A two-triangle plane under the same map, refined and displaced by
            // the test the way the renderer does it (EdgeRefine, its edge test):
            // the reference for displace_coarse.
            {"displace_coarse_reference", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 buildDisplaced(s, cam, env, /*onCpu=*/true, /*coarse=*/true);
             },
             kMaxDelta, sunShadowSetup},
            // The same two triangles with the map, refined by the renderer around
            // this scene's camera (setDisplacementDetail + refineDisplacement).
            {"displace_coarse", [](Scene& s, PerspectiveCamera& cam, const std::shared_ptr<Texture>& env) {
                 buildDisplaced(s, cam, env, /*onCpu=*/false, /*coarse=*/true);
             },
             kMaxDelta, [](VulkanRenderer& r) {
                 sunShadowSetup(r);
                 r.setDisplacementDetail(kCoarsePixelEdge, kCoarseMinEdge);
                 r.refineDisplacement();
             },
             "displace_coarse_reference"},
    };
    std::vector<GoldenScene> scenes;
    if (only.empty()) {
        scenes = allScenes;
    } else {
        for (size_t a = 0; a < only.size();) {
            const size_t b = only.find(',', a);
            const std::string want = only.substr(a, b == std::string::npos ? std::string::npos : b - a);
            for (const auto& gs : allScenes)
                if (gs.name == want) scenes.push_back(gs);
            if (b == std::string::npos) break;
            a = b + 1;
        }
        if (scenes.empty()) {
            std::printf("--only: no scene named in '%s'\n", only.c_str());
            return 1;
        }
    }

    // Whatever turned ray tracing off (the device or THREEPP_VULKAN_NO_RT), the
    // renderer draws the raster path, whose references are golden_nort/.
    const bool noRt = !renderer.rayTracingSupported();
    const fs::path goldenDir = fs::path(PROJECT_FOLDER) / "tests" / "renderers" / (noRt ? "golden_nort" : "golden");

    size_t sceneIdx = 0;
    int frame = 0, failures = 0, missing = 0;
    std::unique_ptr<Scene> scene;
    std::unique_ptr<PerspectiveCamera> camera;

    auto buildCurrent = [&] {
        resetSettings();
        // Every scene starts from the same renderer state: the temporal
        // histories, the probe grid and the sample index that seeds every
        // stochastic pass are those of a fresh renderer, so a scene's picture
        // does not depend on what rendered before it and --only reproduces
        // the full run's reference.
        renderer.resetTemporalHistory();
        if (scenes[sceneIdx].setup) scenes[sceneIdx].setup(renderer);
        scene = std::make_unique<Scene>();
        camera = std::make_unique<PerspectiveCamera>(45.f, static_cast<float>(kW) / kH, 0.1f, 100.f);
        scenes[sceneIdx].build(*scene, *camera, env);
        camera->updateMatrixWorld();
    };

    auto finish = [&] {
        if (update)
            std::printf("updated %zu references in %s\n", scenes.size(), goldenDir.string().c_str());
        else
            std::printf("golden: %d/%zu failed, %d missing (gate: PSNR>=%.0f dB, maxD per-scene)\n",
                        failures, scenes.size(), missing, kMinPsnr);
        std::exit((update || (failures == 0 && missing == 0)) ? 0 : 1);
    };

    buildCurrent();// first scene

    // Render through canvas.animate — the proven Vulkan present path (the --shot
    // capture loop uses the same). A static camera over kFrames lets the
    // accumulator / denoiser / TAA converge before we read the pixels.
    canvas.animate([&] {
        renderer.setSimTime(kSimTime);
        renderer.render(*scene, *camera);
        if (++frame < kFrames) return;

        const std::vector<unsigned char> px = renderer.readRGBPixels();
        const auto& gs = scenes[sceneIdx];
        const bool ownRef = gs.reference.empty();
        const fs::path ref = goldenDir / ((ownRef ? gs.name : gs.reference) + ".ppm");
        if (update) {
            if (ownRef) {
                writePpm(ref, px, kW, kH);
                std::printf("[update] wrote %s (%dx%d)\n", ref.string().c_str(), kW, kH);
            } else {
                std::printf("[update] %s compares to %s, nothing written\n", gs.name.c_str(), gs.reference.c_str());
            }
        } else {
            if (!dump.empty()) writePpm(fs::path(dump) / (gs.name + ".ppm"), px, kW, kH);
            int rw = 0, rh = 0;
            const std::vector<unsigned char> golden = readPpm(ref, rw, rh);
            if (golden.empty() || rw != kW || rh != kH || golden.size() != px.size()) {
                std::printf("[%s] MISSING/!match reference %s - run --update\n",
                            gs.name.c_str(), ref.string().c_str());
                if (!gs.pending) ++missing;
            } else {
                const capture::DiffResult d = capture::imageDiff(px, golden);
                const bool pass = d.psnr >= kMinPsnr && d.maxD <= gs.maxDelta;
                std::printf("[%s] PSNR=%5.1f dB  maxD=%3d (<=%d)  hot=%6.3f%%  ->  %s\n",
                            gs.name.c_str(), d.psnr, d.maxD, gs.maxDelta, d.hotPct,
                            pass ? "PASS" : (gs.pending ? "PENDING" : "FAIL"));
                if (gs.pending) std::printf("[%s] pending: %s\n", gs.name.c_str(), gs.pending);
                else if (!pass) ++failures;
            }
        }

        frame = 0;
        if (++sceneIdx >= scenes.size()) finish();// prints summary + exits
        buildCurrent();
    });
    return 0;
}
