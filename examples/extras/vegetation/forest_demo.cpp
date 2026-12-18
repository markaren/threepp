// Procedural forest demo.
//
// Combines the two procedural generators:
//   - terrain::TerrainGenerator  → a rolling heightfield with a slope/altitude
//                                   splat albedo map.
//   - vegetation::TreeGenerator  → a handful of prototype trees (oak, spruce,
//                                   birch, pine), drawn with InstancedMesh.
//
// Trees stand where the ground would have them: spruce in the moist hollows,
// pine on the dry rises, birch round the glades and now and then an oak, in
// stands and groups with open ground between. Lit by an outdoor-sky HDR (IBL)
// and a shadow-casting sun, with distance fog for depth.

#include "renderer_factory.hpp"

#include "threepp/extras/imgui/RendererSettings.hpp"
#include "threepp/extras/terrain/RockGeometry.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/extras/vegetation/GrassField.hpp"
#include "threepp/extras/vegetation/GrassTiles.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/threepp.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    // One prototype tree: shared geometry + materials, instanced many times.
    struct TreeVariant {
        std::shared_ptr<BufferGeometry> trunkGeo;
        std::shared_ptr<BufferGeometry> leafGeo;
        std::shared_ptr<MeshStandardMaterial> barkMat;
        std::shared_ptr<MeshStandardMaterial> leafMat;
        // For a tree of needles or an oak, the meshes drawn close by: the two
        // above are then its stand form (vegetation::makeStand).
        std::shared_ptr<BufferGeometry> closeTrunkGeo, closeLeafGeo;
        // How large the species is planted, against the others.
        float size = 1.f;
    };

    // ── Grass ────────────────────────────────────────────────────────────
    // GL drives the blades with a GrassField (instanced GPU vertex-shader
    // wind — threepp/extras/vegetation/GrassField.hpp). Vulkan
    // bakes them into a merged GrassMesh (compute deform) built below.

    // Per-blade static placement data. On GL it drives the CPU tilt; on
    // Vulkan it's baked into the merged GrassMesh geometry below.
    struct Blade {
        Vector3 pos;
        Vector3 scale;
        Quaternion yaw;// base orientation about +Y
        float phase;   // wind phase offset
    };


    // Cutout threshold for every foliage card in the scene.
    //
    // 0.5 was cutting into the antialiased margin of the thin leaflets and
    // needles the atlases are now drawn from: with mipping, a distant card's
    // alpha averages down and whole leaves drop below the test, so a forest
    // visibly thins out with distance. 0.4 keeps the silhouette and still
    // punches cleanly.
    constexpr float kFoliageAlphaTest = 0.4f;

    // Foliage material shared by trees and shrubs.
    std::shared_ptr<MeshStandardMaterial> makeLeafMaterial(const std::shared_ptr<Texture>& map,
                                                           float alphaTest = kFoliageAlphaTest) {
        auto m = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.85f).metalness(0.f));
        m->map = map;
        m->alphaTest = alphaTest;
        m->side = Side::Double;
        m->vertexColors = true;
        // Thin-leaf subsurface: a canopy lit from behind glows rather than going
        // to silhouette. Vulkan-deferred only — GLRenderer ignores it — but it
        // costs nothing to set and it is most of what sells a backlit tree.
        m->translucency = 0.45f;
        m->translucencyColor = Color(0.55f, 0.85f, 0.30f);
        return m;
    }

    // `hue` shifts the whole variant's foliage toward yellow-green (<0) or deep
    // blue-green (>0). Real stands are never one colour: species, age, soil and
    // sun exposure spread the canopy over a wide band of greens, and a forest
    // built from a handful of identically-tinted clones reads as wallpaper no
    // matter how good the individual tree is.
    //
    // Done per VARIANT rather than per instance on purpose: InstancedMesh
    // supports setColorAt on GL but the Vulkan backend has no instanceColor
    // path, so per-instance tinting would silently do nothing on the backend
    // this scene is meant to show off.
    TreeVariant makeVariant(int preset, unsigned int seed, float hue = 0.f, float lift = 0.f) {
        vegetation::TreeParams tp;
        vegetation::applyPreset(preset, tp);
        tp.seed = seed;
        tp.leafColor = {std::clamp(tp.leafColor[0] * (1.f - hue * 0.55f) + lift, 0.f, 1.f),
                        std::clamp(tp.leafColor[1] * (1.f - hue * 0.16f) + lift, 0.f, 1.f),
                        std::clamp(tp.leafColor[2] * (1.f + hue * 0.75f) + lift * 0.6f, 0.f, 1.f)};

        vegetation::TreeGenerator gen(seed);
        gen.buildSkeleton(tp);

        TreeVariant v;
        // The presets grow all three about 10 m tall. In a wood the spruce
        // stands well above the birches.
        v.size = preset == 1 ? 1.3f : preset == 2 ? 0.85f : 1.f;
        // Every tree of the stand is drawn from one of these, so they are the
        // reduced form and not the full one (see TreeLod.hpp).
        const auto detail = vegetation::standDetail(tp);
        v.trunkGeo = gen.makeTrunkGeometry(tp, detail);
        v.leafGeo = gen.makeLeafGeometry(tp, detail);
        if (tp.leafStyle == vegetation::LeafStyle::Needle) {
            const auto close = vegetation::closeDetail(tp);
            v.closeTrunkGeo = gen.makeTrunkGeometry(tp, close);
            v.closeLeafGeo = gen.makeLeafGeometry(tp, close);
        } else if (preset == 0) {
            // The stand form keeps a third of the leaves, each grown to cover
            // for the rest, and on an oak that shows: near by it has them all.
            v.closeTrunkGeo = gen.makeTrunkGeometry(tp);
            v.closeLeafGeo = gen.makeLeafGeometry(tp);
        }

        auto bark = vegetation::makeBarkTextures(256, seed, tp.barkColor, tp.barkStyle);
        bark.first->repeat.set(3.f, 0.5f);
        bark.second->repeat.set(3.f, 0.5f);
        v.barkMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.92f).metalness(0.f));
        v.barkMat->map = bark.first;
        v.barkMat->normalMap = bark.second;
        v.barkMat->vertexColors = true;// twig darkening, baked per-vertex

        v.leafMat = makeLeafMaterial(vegetation::makeFoliageTexture(tp), vegetation::foliageAlphaTest(tp));
        return v;
    }

    // Bush/shrub: short or no trunk, wide dense low crown.
    TreeVariant makeShrubVariant(unsigned int seed) {
        vegetation::TreeParams tp;
        tp.seed = seed;
        tp.trunkHeight = 0.5f;
        tp.trunkRadius = 0.06f;
        tp.crownShape = vegetation::CrownShape::Hemisphere;
        tp.crownRadiusX = 1.4f;
        tp.crownRadiusZ = 1.4f;
        tp.crownHeight = 1.6f;
        tp.attractorCount = 350;
        tp.influenceDistance = 2.0f;
        tp.killDistance = 0.45f;
        tp.segmentLength = 0.22f;
        tp.maxIterations = 160;
        tp.randomness = 0.12f;
        tp.tropism = -0.02f;
        tp.radiusExponent = 2.0f;
        tp.minBranchRadius = 0.004f;
        tp.radialSegments = 5;
        tp.leafStyle = vegetation::LeafStyle::CrossQuad;
        tp.leafSize = 0.5f;
        tp.leafDensity = 0.95f;
        tp.leavesPerCluster = 5;
        tp.leafSpread = 0.35f;
        tp.leafClumping = 0.3f;
        tp.barkColor = {0.28f, 0.22f, 0.15f};
        tp.leafColor = {0.20f, 0.40f, 0.13f};

        vegetation::TreeGenerator gen(seed);
        gen.buildSkeleton(tp);
        TreeVariant v;
        v.trunkGeo = gen.makeTrunkGeometry(tp);
        v.leafGeo = gen.makeLeafGeometry(tp);
        auto bark = vegetation::makeBarkTextures(128, seed, tp.barkColor, tp.barkStyle);
        bark.first->repeat.set(2.f, 0.5f);
        bark.second->repeat.set(2.f, 0.5f);
        v.barkMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.92f).metalness(0.f));
        v.barkMat->map = bark.first;
        v.barkMat->normalMap = bark.second;
        v.leafMat = makeLeafMaterial(
                vegetation::makeLeafClusterTexture(256, seed, tp.leafColor, tp.leafShape,
                                                   8, tp.leafAtlasCells));
        return v;
    }

    // A crossed-quad card (two perpendicular upright quads, uv 0..1, rooted at
    // y=0) for textured billboards like flowers.
    std::shared_ptr<BufferGeometry> makeFlowerCard() {
        std::vector<float> pos, nrm, uv;
        std::vector<unsigned int> idx;
        const float hw = 0.5f;
        const Vector3 up{0.f, 1.f, 0.f};
        auto addQuad = [&](const Vector3& right, const Vector3& face) {
            const auto base = static_cast<unsigned int>(pos.size() / 3);
            Vector3 n;
            n.copy(face).multiplyScalar(0.4f).add(up).normalize();
            Vector3 c[4];
            c[0].set(0.f, 0.f, 0.f).addScaledVector(right, -hw);
            c[1].set(0.f, 0.f, 0.f).addScaledVector(right, hw);
            c[2].set(0.f, 1.f, 0.f).addScaledVector(right, hw);
            c[3].set(0.f, 1.f, 0.f).addScaledVector(right, -hw);
            const float us[4] = {0.f, 1.f, 1.f, 0.f};
            const float vs[4] = {0.f, 0.f, 1.f, 1.f};
            for (int i = 0; i < 4; ++i) {
                pos.push_back(c[i].x); pos.push_back(c[i].y); pos.push_back(c[i].z);
                nrm.push_back(n.x); nrm.push_back(n.y); nrm.push_back(n.z);
                uv.push_back(us[i]); uv.push_back(vs[i]);
            }
            idx.push_back(base); idx.push_back(base + 1); idx.push_back(base + 2);
            idx.push_back(base); idx.push_back(base + 2); idx.push_back(base + 3);
        };
        addQuad(Vector3(1.f, 0.f, 0.f), Vector3(0.f, 0.f, 1.f));
        addQuad(Vector3(0.f, 0.f, 1.f), Vector3(1.f, 0.f, 0.f));
        auto geo = BufferGeometry::create();
        geo->setIndex(idx);
        geo->setAttribute("position", FloatBufferAttribute::create(pos, 3));
        geo->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
        geo->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        return geo;
    }

    // Bake flower cards into ONE merged geometry for the Vulkan GrassMesh path
    // (same GPU-deform + BLAS-refit treatment as grass). Per-vertex heightFrac
    // = card-local y (0 base, 1 top) so the bloom sways and the stem stays put.
    // No vertex colour — flowers carry their colour in the alpha-cutout texture.
    std::shared_ptr<BufferGeometry> makeFlowerField(const std::vector<Blade>& blades) {
        struct V { Vector3 p; Vector3 n; float u, vv, hf; };
        std::vector<V> tmpl;
        std::vector<unsigned int> tidx;
        const float hw = 0.5f;
        const Vector3 up{0.f, 1.f, 0.f};
        auto addQuad = [&](const Vector3& right, const Vector3& face) {
            const auto base = static_cast<unsigned int>(tmpl.size());
            Vector3 n;
            n.copy(face).multiplyScalar(0.4f).add(up).normalize();
            Vector3 c[4] = {Vector3{0.f, 0.f, 0.f}, Vector3{0.f, 0.f, 0.f},
                            Vector3{0.f, 1.f, 0.f}, Vector3{0.f, 1.f, 0.f}};
            c[0].addScaledVector(right, -hw);
            c[1].addScaledVector(right, hw);
            c[2].addScaledVector(right, hw);
            c[3].addScaledVector(right, -hw);
            const float vs[4] = {0.f, 0.f, 1.f, 1.f};
            const float us[4] = {0.f, 1.f, 1.f, 0.f};
            for (int i = 0; i < 4; ++i) tmpl.push_back({c[i], n, us[i], vs[i], vs[i]});
            tidx.insert(tidx.end(), {base, base + 1u, base + 2u, base, base + 2u, base + 3u});
        };
        addQuad(Vector3{1.f, 0.f, 0.f}, Vector3{0.f, 0.f, 1.f});
        addQuad(Vector3{0.f, 0.f, 1.f}, Vector3{1.f, 0.f, 0.f});

        std::vector<float> pos, nrm, uv, hfrac;
        std::vector<unsigned int> idx;
        Matrix4 m;
        for (const auto& bl : blades) {
            const auto base = static_cast<unsigned int>(pos.size() / 3);
            m.compose(bl.pos, bl.yaw, bl.scale);
            for (const auto& tv : tmpl) {
                Vector3 p = tv.p;
                p.applyMatrix4(m);
                Vector3 n = tv.n;
                n.applyQuaternion(bl.yaw);
                n.normalize();
                pos.push_back(p.x); pos.push_back(p.y); pos.push_back(p.z);
                nrm.push_back(n.x); nrm.push_back(n.y); nrm.push_back(n.z);
                uv.push_back(tv.u); uv.push_back(tv.vv);
                hfrac.push_back(tv.hf);
            }
            for (unsigned int t : tidx) idx.push_back(base + t);
        }
        auto geo = BufferGeometry::create();
        geo->setIndex(idx);
        geo->setAttribute("position", FloatBufferAttribute::create(pos, 3));
        geo->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
        geo->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
        geo->setAttribute("heightFrac", FloatBufferAttribute::create(hfrac, 1));
        return geo;
    }


}// namespace

int main(int argc, char** argv) {

    // Headless capture: `forest_demo --shot out.png [--frames N] [--cam x y z]
    // [--target x y z]` renders for N frames (long enough for TAA/denoiser to
    // converge on the Vulkan path), writes one PNG next to the exe and exits.
    // Used for the visual verification of vegetation changes.
    std::string shotPath;
    int shotFrames = 240;
    int shotFrame = 0;
    float camArg[3] = {70.f, 38.f, 70.f};
    float tgtArg[3] = {0.f, 6.f, 0.f};
    std::optional<GraphicsAPI> api;// unset → interactive backend menu
    float fogScale = 1.f;
    // `--pathtrace N` (Vulkan, with --shot): after the shot, path-trace the
    // same view with N samples per pixel (VulkanRenderer::pathTraceToFile) and
    // write it next to the shot as <shot>.pt.png. `--ptclamp X` caps a
    // sample's luminance at X (fireflies; 0 = off).
    int   ptSamples = 0;
    float ptClamp   = 0.f;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fog") == 0 && i + 1 < argc) { fogScale = std::stof(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--pathtrace") == 0 && i + 1 < argc) { ptSamples = std::atoi(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--ptclamp") == 0 && i + 1 < argc) { ptClamp = std::stof(argv[++i]); continue; }
        if (std::strcmp(argv[i], "--shot") == 0 && i + 1 < argc) shotPath = argv[++i];
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) shotFrames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--cam") == 0 && i + 3 < argc) {
            for (float& c : camArg) c = std::stof(argv[++i]);
        } else if (std::strcmp(argv[i], "--target") == 0 && i + 3 < argc) {
            for (float& c : tgtArg) c = std::stof(argv[++i]);
        } else if (std::strcmp(argv[i], "--vulkan") == 0) api = GraphicsAPI::Vulkan;
        else if (std::strcmp(argv[i], "--gl") == 0) api = GraphicsAPI::OpenGL;
    }
    const bool capturing = !shotPath.empty();

    Canvas canvas("Procedural Forest", {{"vsync", !capturing}, {"aa", 4}, {"headless", capturing}});
    auto renderer = createRenderer(canvas, api);

    bool vulkanBackend = false;
#ifdef THREEPP_WITH_VULKAN
    auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get());
    if (vk) {
        vulkanBackend = true;
        // Deferred renderer: GPU cost (shade + denoise) scales with pixel count,
        // so render below native and TAA-upsample.
        vk->setRenderScale(0.8f);
    }
#endif

    // Grass wind path:
    //  - GL (raster): cheap GPU vertex-shader (ShaderMaterial on an
    //    InstancedMesh), so the blades are driven entirely on the GPU.
    //  - Vulkan: grass baked into a merged GrassMesh (GPU deform);
    //    no generic ShaderMaterial path.
    const bool shaderGrass = !vulkanBackend;

    renderer->setClearColor(Color(0.62f, 0.72f, 0.84f));
    renderer->toneMapping = ToneMapping::Neutral;
    renderer->toneMappingExposure = 1.0f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;

    Scene scene;

    // ── Lighting: sky HDR (IBL) + shadow-casting sun ─────────────────────
    RGBELoader hdrLoader;
    if (auto hdr = hdrLoader.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr")) {
        scene.background = hdr;
        scene.environment = hdr;
    }

    auto ambient = AmbientLight::create(Color::white, 0.25f);
    scene.add(ambient);

    auto sun = DirectionalLight::create(Color(1.0f, 0.97f, 0.90f), 2.8f);
    sun->position.set(60.f, 120.f, 80.f);
    sun->castShadow = true;
    {
        auto* cam = sun->shadow->camera->as<OrthographicCamera>();
        // Cover the full scatter radius (~worldSize*0.46 ≈ 120) so the forest
        // edge doesn't clip out of the shadow frustum; the 4096 map keeps it crisp.
        cam->left = cam->bottom = -125.f;
        cam->right = cam->top = 125.f;
        cam->nearPlane = 1.f;
        cam->farPlane = 400.f;
        sun->shadow->mapSize.set(4096, 4096);
        sun->shadow->bias = -0.0005f;
    }
    scene.add(sun);

    // ── Terrain ──────────────────────────────────────────────────────────
    terrain::TerrainParams terr;
    terr.seed = 20260615u;
    terr.worldSize = 260.f;
    terr.resolution = 220;
    terr.noiseType = terrain::NoiseType::fBm;// gentle rolling hills (no erosion → heightAt matches mesh)
    terr.featureScale = 110.f;
    terr.octaves = 6;
    terr.amplitude = 16.f;
    terr.warp = 0.3f;
    terr.heightExponent = 1.0f;
    terr.erosion = terrain::ErosionType::None;
    // Grassy meadow palette.
    terr.grassColor = {0.27f, 0.34f, 0.17f};
    terr.screeColor = {0.45f, 0.42f, 0.34f};
    terr.rockColor = {0.40f, 0.37f, 0.33f};
    terr.snowLine = 2.0f;// effectively no snow
    terr.turfSlope = 60.f;

    terrain::TerrainGenerator terrainGen(terr.seed);
    auto terrainMat = MeshStandardMaterial::create(
            MeshStandardMaterial::Params{}.color(Color::white).roughness(0.97f).metalness(0.f));
    auto terrainMesh = Mesh::create(terrainGen.createGeometry(terr, false), terrainMat);
    {
        auto tex = DataTexture::create(ImageData{terrainGen.bakeSplatColors(terr)},
                                       static_cast<unsigned int>(terrainGen.dim()),
                                       static_cast<unsigned int>(terrainGen.dim()));
        tex->colorSpace = ColorSpace::sRGB;
        tex->magFilter = Filter::Linear;
        tex->minFilter = Filter::Linear;
        terrainMat->map = tex;
    }
    terrainMesh->receiveShadow = true;
    scene.add(terrainMesh);

    // ── Tree prototypes ──────────────────────────────────────────────────
    std::vector<TreeVariant> variants;
    variants.push_back(makeVariant(0, 101u, -0.25f, 0.02f));// Oak, sunlit yellow-green
    // A spruce's needles carry their whole colour, already a dark blue-green:
    // the shift a broadleaf takes turns them teal.
    variants.push_back(makeVariant(1, 303u, 0.08f, -0.012f));// Spruce, dark
    variants.push_back(makeVariant(1, 505u, -0.06f));        // Spruce, lighter
    variants.push_back(makeVariant(2, 404u, -0.35f, 0.03f));// Birch, sunlit yellow-green
    variants.push_back(makeVariant(2, 606u, -0.10f));        // Birch, its own green
    variants.push_back(makeVariant(4, 8u));                // Pine of the wood: a long bare bole
    variants.push_back(makeVariant(4, 5u));                // Pine of the open: limbs low down

    // ── Where the trees stand ────────────────────────────────────────────
    // A wood is not a random scatter. The ground decides what grows where:
    // spruce in the moist hollows, pine on the dry ridges and high ground,
    // birch round the glades and in the wet, now and then an oak on a warm
    // low slope. A kind holds a patch of ground, its trees come in groups of
    // about one age, and young ones come up where a glade lets the light in.
    const std::vector<TreeVariant> shrubs{makeShrubVariant(11u), makeShrubVariant(22u)};
    const math::ImprovedNoise noise;
    const float plantHalf = terr.worldSize * 0.5f * 0.92f;
    float lowest = std::numeric_limits<float>::max(), highest = std::numeric_limits<float>::lowest();
    for (int i = 0; i <= 48; ++i) {
        for (int j = 0; j <= 48; ++j) {
            const float h = terrainGen.heightAt(plantHalf * (i / 24.f - 1.f), plantHalf * (j / 24.f - 1.f), terr);
            lowest = std::min(lowest, h);
            highest = std::max(highest, h);
        }
    }

    struct Site {
        float height;
        float ny;   // 1 on the flat
        float ridge;// above (+) or below (-) the ground around (m)
        float low;  // 1 in the lowest ground, 0 on the tops
        float warm; // how far the slope faces the sun
        float wet;  // above 0 a moist hollow, below it a dry rise
        float edge; // 1 at the rim of a glade, 0 deep in the wood
        bool glade;
    };
    const auto siteAt = [&](float x, float z, float field) {
        Site site{};
        site.height = terrainGen.heightAt(x, z, terr);
        const float hx = 0.5f * (terrainGen.heightAt(x + 1.f, z, terr) - terrainGen.heightAt(x - 1.f, z, terr));
        const float hz = 0.5f * (terrainGen.heightAt(x, z + 1.f, terr) - terrainGen.heightAt(x, z - 1.f, terr));
        const float len = std::sqrt(hx * hx + hz * hz + 1.f);
        site.ny = 1.f / len;
        site.warm = -(0.6f * hx + 0.8f * hz) / len;// toward the sun, +x +z
        float around = 0.f;
        for (int i = 0; i < 8; ++i) {
            const float a = 0.785398f * static_cast<float>(i);
            around += terrainGen.heightAt(x + 14.f * std::cos(a), z + 14.f * std::sin(a), terr);
        }
        site.ridge = site.height - around / 8.f;
        site.low = 1.f - std::clamp((site.height - lowest) / std::max(highest - lowest, 0.1f), 0.f, 1.f);
        site.wet = std::clamp(-0.3f * site.ridge + 0.7f * (site.low - 0.5f) + 0.9f * noise.noise(x / 60.f, z / 60.f, field + 3.f), -1.f, 1.f);
        const float open = noise.noise(x / 52.f, z / 52.f, field);
        site.glade = open < -0.14f;
        site.edge = std::clamp(1.f - (open + 0.14f) / 0.16f, 0.f, 1.f);
        return site;
    };

    // ── Plant the wood ───────────────────────────────────────────────────
    int treeCount = 0;
    std::vector<std::shared_ptr<Object3D>> forest;

    auto buildForest = [&](unsigned int scatterSeed, float spacing, float fillProb) {
        for (auto& m : forest) scene.remove(*m);
        forest.clear();
        treeCount = 0;

        std::mt19937 rng(scatterSeed);
        std::uniform_real_distribution<float> u01(0.f, 1.f);
        const float field = 0.37f + 5.13f * static_cast<float>(scatterSeed);// which stands this seed has
        const auto anywhere = [&] { return (u01(rng) - 0.5f) * 2.f * plantHalf; };

        // Collect per-variant instance transforms.
        std::vector<std::vector<Matrix4>> xforms(variants.size());
        std::vector<Vector2> trunkAt;
        const Vector3 up{0.f, 1.f, 0.f};
        const auto room = [&](float x, float z, float radius) {
            if (std::abs(x) > plantHalf || std::abs(z) > plantHalf) return false;
            return std::none_of(trunkAt.begin(), trunkAt.end(), [&](const Vector2& t) {
                return (t.x - x) * (t.x - x) + (t.y - z) * (t.y - z) < radius * radius;
            });
        };
        const auto stand = [&](size_t vi, float x, float z, float size) {
            Quaternion q;
            q.setFromAxisAngle(up, u01(rng) * 6.28318530718f);
            const float s = size * variants[vi].size;
            Matrix4 m;
            m.compose(Vector3(x, terrainGen.heightAt(x, z, terr) - 0.2f, z), q, Vector3(s, s, s));
            xforms[vi].push_back(m);
            trunkAt.emplace_back(x, z);
        };

        enum Kind { Oak, Spruce, Birch, Pine };
        const float closeness = spacing / 11.f;
        const int wanted = static_cast<int>(fillProb * 4.f * plantHalf * plantHalf / (spacing * spacing));
        int grown = 0, young = 0;
        for (int attempt = 0; attempt < wanted * 30 && grown < wanted; ++attempt) {
            const float x = anywhere(), z = anywhere();
            const Site site = siteAt(x, z, field);
            if (site.glade || site.ny < 0.86f) continue;// open ground, or too steep
            // Thick here, thin there.
            const float density = std::clamp(0.45f + 2.4f * noise.noise(x / 28.f, z / 28.f, field + 31.f), 0.04f, 1.f);
            if (u01(rng) > density) continue;

            // What holds this patch.
            const float spruce = std::exp(4.5f * (noise.noise(x / 55.f, z / 55.f, field + 7.f) + 0.35f * site.wet));
            const float pine = std::exp(4.5f * (noise.noise(x / 55.f, z / 55.f, field + 13.f) - 0.35f * site.wet));
            const float birch = std::exp(4.5f * noise.noise(x / 35.f, z / 35.f, field + 19.f)) *
                                (0.3f + 1.6f * site.edge + 0.8f * std::max(site.wet - 0.3f, 0.f));
            const float oak = 0.3f * std::clamp(8.f * site.warm, 0.f, 1.f) * std::clamp(3.f * (site.low - 0.45f), 0.f, 1.f);
            Kind kind;
            if (u01(rng) < oak) {
                kind = Oak;
            } else {
                const float pick = u01(rng) * (spruce + pine + birch);
                kind = pick < spruce ? Spruce : pick < spruce + pine ? Pine
                                                                     : Birch;
            }
            const float radius = closeness * (kind == Oak ? 11.f : kind == Pine ? 5.5f
                                                           : kind == Birch      ? 4.5f
                                                                                : 3.8f);
            if (!room(x, z, radius)) continue;

            // About one age to a patch; smaller toward the open and on poor rises.
            const float age = std::clamp(0.5f + 1.1f * noise.noise(x / 35.f, z / 35.f, field + 23.f), 0.f, 1.f);
            float size = (1.2f + 0.85f * age + 0.3f * (u01(rng) - 0.5f)) * (1.f - 0.2f * site.edge);
            if (kind == Pine) size *= 1.f - 0.25f * std::clamp(site.ridge / 3.f, 0.f, 1.f);
            // A pine with light round it keeps its low limbs.
            const bool open = site.edge > 0.3f || site.ridge > 1.2f || density < 0.3f;
            const auto variant = [&]() -> size_t {
                if (kind == Oak) return 0;
                if (kind == Pine) return open ? 6 : 5;
                return (kind == Spruce ? 1u : 3u) + (u01(rng) < 0.5f ? 1u : 0u);
            };
            stand(variant(), x, z, size);
            ++grown;
            if (kind == Oak) continue;

            const auto beside = [&](float nearest, float farthest, float clear, float scale) {
                const float a = u01(rng) * 6.28318530718f, d = nearest + (farthest - nearest) * u01(rng);
                const float bx = x + d * std::cos(a), bz = z + d * std::sin(a);
                if (!room(bx, bz, clear) || siteAt(bx, bz, field).ny < 0.86f) return false;
                stand(variant(), bx, bz, size * scale);
                return true;
            };
            // Company: birches in clumps of stems, the conifers in groups.
            if (u01(rng) < 0.45f) {
                for (int i = u01(rng) < 0.35f ? 2 : 1; i > 0; --i) {
                    const bool birches = kind == Birch;
                    if (beside(birches ? 1.3f : 2.5f, birches ? 2.6f : 5.f, birches ? 1.2f : 2.2f, 0.7f + 0.25f * u01(rng))) ++grown;
                }
            }
            // Young growth where a glade lets the light in.
            if (site.edge > 0.25f && young < wanted / 6 && u01(rng) < 0.6f) {
                for (int i = 2 + static_cast<int>(3.f * u01(rng)); i > 0; --i) {
                    if (beside(2.f, 7.f, 1.2f, 0.2f + 0.2f * u01(rng))) ++young;
                }
            }
        }

        // Build one trunk + one leaf InstancedMesh per variant.
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            const auto& xf = xforms[vi];
            if (xf.empty()) continue;
            treeCount += static_cast<int>(xf.size());

            const auto& v = variants[vi];
            if (v.closeLeafGeo) {
                auto group = vegetation::makeStand({{v.closeTrunkGeo, v.closeLeafGeo, v.barkMat, v.leafMat, 0.f},
                                                    {v.trunkGeo, v.leafGeo, v.barkMat, v.leafMat, vegetation::kStandFormFrom}},
                                                   xf);
                group->traverseType<InstancedMesh>([](InstancedMesh& m) { m.castShadow = m.receiveShadow = true; });
                scene.add(group);
                forest.push_back(group);
                continue;
            }

            auto trunks = InstancedMesh::create(variants[vi].trunkGeo, variants[vi].barkMat, xf.size());
            auto leaves = InstancedMesh::create(variants[vi].leafGeo, variants[vi].leafMat, xf.size());
            trunks->castShadow = true;
            trunks->receiveShadow = true;
            leaves->castShadow = true;
            for (size_t i = 0; i < xf.size(); ++i) {
                trunks->setMatrixAt(i, xf[i]);
                leaves->setMatrixAt(i, xf[i]);
            }
            trunks->instanceMatrix()->needsUpdate();
            leaves->instanceMatrix()->needsUpdate();
            scene.add(trunks);
            scene.add(leaves);
            forest.push_back(trunks);
            forest.push_back(leaves);
        }

        // Bushes in thickets, round the glades and in the wet.
        std::vector<std::vector<Matrix4>> bushes(shrubs.size());
        for (int attempt = 0, thickets = 0; attempt < 800 && thickets < 34; ++attempt) {
            const float x = anywhere(), z = anywhere();
            const Site site = siteAt(x, z, field);
            if (site.ny < 0.85f || (site.edge < 0.3f && site.wet < 0.45f)) continue;
            ++thickets;
            const size_t kind = u01(rng) < 0.5f ? 0 : 1;
            for (int i = 3 + static_cast<int>(5.f * u01(rng)); i > 0; --i) {
                const float bx = x + 6.f * (u01(rng) - 0.5f), bz = z + 6.f * (u01(rng) - 0.5f);
                const float s = 0.5f + u01(rng) * 0.8f;
                Quaternion q;
                q.setFromAxisAngle(up, u01(rng) * 6.28318530718f);
                Matrix4 m;
                m.compose(Vector3(bx, terrainGen.heightAt(bx, bz, terr) - 0.05f, bz), q, Vector3(s, s, s));
                bushes[kind].push_back(m);
            }
        }
        for (size_t vi = 0; vi < shrubs.size(); ++vi) {
            if (bushes[vi].empty()) continue;
            auto trunks = InstancedMesh::create(shrubs[vi].trunkGeo, shrubs[vi].barkMat, bushes[vi].size());
            auto leaves = InstancedMesh::create(shrubs[vi].leafGeo, shrubs[vi].leafMat, bushes[vi].size());
            trunks->castShadow = leaves->castShadow = true;
            trunks->receiveShadow = true;
            for (size_t i = 0; i < bushes[vi].size(); ++i) {
                trunks->setMatrixAt(i, bushes[vi][i]);
                leaves->setMatrixAt(i, bushes[vi][i]);
            }
            trunks->instanceMatrix()->needsUpdate();
            leaves->instanceMatrix()->needsUpdate();
            scene.add(trunks);
            scene.add(leaves);
            forest.push_back(trunks);
            forest.push_back(leaves);
        }
    };

    float spacing = 11.f;
    float fillProb = 0.75f;
    unsigned int scatterSeed = 1u;
    buildForest(scatterSeed, spacing, fillProb);

    // ── Distance fog (shared by the scene and the grass shader) ──────────
    //
    // These distances were tuned on GL's linear fog. The Vulkan deferred path
    // turns the same Fog into aerial perspective and reads far denser, so at
    // the default framing the forest washes out to flat blue-grey. `--fog N`
    // scales the near/far pair so a capture can push it back; N=1 keeps the
    // original look.
    const Color fogColor(0.66f, 0.75f, 0.86f);
    const float fogNear = terr.worldSize * 0.35f * fogScale;
    const float fogFar = terr.worldSize * 1.05f * fogScale;
    scene.fog = Fog(fogColor, fogNear, fogFar);

    // ── Swaying grass ────────────────────────────────────────────────────
    // GL: a dense GrassField (GPU vertex-shader wind, nearly free).
    // Vulkan: a merged GrassMesh (compute deform + one TLAS refit) → sparser.
    const int bladeCount = shaderGrass ? 90000 : (vulkanBackend ? 9000 : 30000);
    const float grassRadius = shaderGrass ? 70.f : (vulkanBackend ? 42.f : 58.f);
    const Vector3 windAxis = Vector3(0.6f, 0.f, -0.8f).normalize();// flower CPU-tilt axis ⟂ wind
    const Vector2 windDir2(0.8f, 0.6f);

    // Blade placements — filled once, then either instanced (GL) or baked
    // into a merged GrassMesh (Vulkan GPU deform).
    std::vector<Blade> blades(static_cast<size_t>(bladeCount));
    {
        std::mt19937 grng(7u);
        std::uniform_real_distribution<float> u01(0.f, 1.f);
        const Vector3 up{0.f, 1.f, 0.f};
        for (int i = 0; i < bladeCount; ++i) {
            const float ang = u01(grng) * 6.28318530718f;
            const float rr = std::sqrt(u01(grng)) * grassRadius;// uniform over disk
            const float x = std::cos(ang) * rr;
            const float z = std::sin(ang) * rr;
            const float h = terrainGen.heightAt(x, z, terr);
            const float s = 0.5f + u01(grng) * 0.5f;  // width scale
            const float hgt = 0.3f + u01(grng) * 0.4f;// height 0.3–0.7 world units

            Blade& bl = blades[static_cast<size_t>(i)];
            bl.pos.set(x, h - 0.05f, z);
            bl.scale.set(s, hgt, s);
            bl.yaw.setFromAxisAngle(up, u01(grng) * 6.28318530718f);
            bl.phase = u01(grng) * 6.28318530718f;
        }
    }

    // Vulkan: one GPU-wind GrassMesh (compute-deform + BLAS refit → one TLAS
    // instance). GL: a GrassField (instanced GPU vertex-shader wind).
    std::shared_ptr<GrassMesh> grassFieldVk;
    std::shared_ptr<GrassField> grass;
    if (vulkanBackend) {
        auto grassMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.97f).metalness(0.f));
        grassMat->vertexColors = true;
        grassMat->side = Side::Double;
        grassMat->envMapIntensity = 0.45f;
        // Bake into ONE merged geometry via the shared helper (GrassTiles.hpp),
        // with the palette this demo has always used (brighter than the fjord-
        // meadow default). One mesh → one BLAS → one TLAS instance.
        std::vector<vegetation::GrassBlade> vkBlades;
        vkBlades.reserve(blades.size());
        for (const auto& bl : blades) vkBlades.push_back({bl.pos, bl.scale, bl.yaw});
        vegetation::GrassBladeStyle bladeStyle;
        bladeStyle.bottomColor = {0.06f, 0.13f, 0.04f};
        bladeStyle.topColor = {0.20f, 0.34f, 0.11f};
        grassFieldVk = GrassMesh::create(vegetation::buildGrassGeometry(vkBlades, bladeStyle), grassMat);
        grassFieldVk->params.windDir = windDir2;
        grassFieldVk->params.windStrength = 0.18f;
        scene.add(grassFieldVk);
    } else {
        GrassField::Params gp;
        gp.windDir = windDir2;
        gp.windStrength = 0.18f;
        gp.topColor = {0.30f, 0.42f, 0.14f};
        gp.bottomColor = {0.08f, 0.16f, 0.05f};
        gp.sunColor = {0.55f, 0.55f, 0.50f};
        gp.ambient = {0.30f, 0.34f, 0.30f};
        gp.fogColor = {fogColor.r, fogColor.g, fogColor.b};
        gp.fogNear = fogNear;
        gp.fogFar = fogFar;
        grass = GrassField::create(static_cast<size_t>(bladeCount), gp);
        Matrix4 m;
        for (size_t i = 0; i < blades.size(); ++i) {
            m.compose(blades[i].pos, blades[i].yaw, blades[i].scale);
            grass->setMatrixAt(i, m);
        }
        grass->instanceMatrix()->needsUpdate();
        scene.add(grass);
    }

    const float groundHalf = terr.worldSize * 0.5f * 0.9f;

    // ── Wildflowers ──────────────────────────────────────────────────────
    // Vulkan: one GPU-wind GrassMesh per colour variant (compute-deform + BLAS
    // refit, like the grass) so they add no per-frame TLAS rebuild. GL:
    // instanced cards with the gentle CPU tilt in the animate loop.
    std::vector<std::shared_ptr<InstancedMesh>> flowerMeshes;// GL
    std::vector<std::vector<Blade>> flowerBlades;
    std::vector<std::shared_ptr<GrassMesh>> flowerFieldsVk;  // Vulkan
    {
        const int perVariant = shaderGrass ? 1100 : (vulkanBackend ? 800 : 900);
        const Vector3 up{0.f, 1.f, 0.f};
        for (int fv = 0; fv < 3; ++fv) {
            auto mat = MeshStandardMaterial::create(
                    MeshStandardMaterial::Params{}.color(Color::white).roughness(0.9f).metalness(0.f));
            mat->map = vegetation::makeFlowerTexture(128, static_cast<unsigned int>(1 + fv));
            mat->alphaTest = vegetation::kLeafAlphaTest;
            mat->side = Side::Double;
            mat->envMapIntensity = 0.6f;

            std::vector<Blade> fb(static_cast<size_t>(perVariant));
            std::mt19937 rng(static_cast<unsigned int>(200 + fv));
            std::uniform_real_distribution<float> u01(0.f, 1.f);
            for (int i = 0; i < perVariant; ++i) {
                const float ang = u01(rng) * 6.28318530718f;
                const float rr = std::sqrt(u01(rng)) * grassRadius;
                const float x = std::cos(ang) * rr, z = std::sin(ang) * rr;
                const float s = 0.25f + u01(rng) * 0.25f;
                Blade& bl = fb[static_cast<size_t>(i)];
                bl.pos.set(x, terrainGen.heightAt(x, z, terr) - 0.03f, z);
                bl.scale.set(s, s * (1.0f + u01(rng) * 0.6f), s);
                bl.yaw.setFromAxisAngle(up, u01(rng) * 6.28318530718f);
                bl.phase = u01(rng) * 6.28318530718f;
            }

            if (vulkanBackend) {
                auto ff = GrassMesh::create(makeFlowerField(fb), mat);
                ff->params.windDir = windDir2;
                ff->params.windStrength = 0.18f * 0.7f;// gentler than grass
                scene.add(ff);
                flowerFieldsVk.push_back(ff);
            } else {
                auto fm = InstancedMesh::create(makeFlowerCard(), mat, static_cast<size_t>(perVariant));
                Matrix4 m;
                for (size_t i = 0; i < fb.size(); ++i) {
                    m.compose(fb[i].pos, fb[i].yaw, fb[i].scale);
                    fm->setMatrixAt(i, m);
                }
                fm->instanceMatrix()->needsUpdate();
                scene.add(fm);
                flowerMeshes.push_back(fm);
            }
            flowerBlades.push_back(std::move(fb));
        }
    }

    // ── Rocks / boulders (instanced, flat-shaded) ────────────────────────
    {
        auto rockMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color(0.30f, 0.28f, 0.25f)).roughness(1.f).metalness(0.f));
        rockMat->flatShading = true;
        rockMat->envMapIntensity = 0.3f;// keep boulders grey stone, not white blobs
        std::vector<std::shared_ptr<BufferGeometry>> rgeos{terrain::makeRockGeometry(1u),
                                                           terrain::makeRockGeometry(2u),
                                                           terrain::makeRockGeometry(3u)};
        std::vector<std::vector<Matrix4>> xf(rgeos.size());
        std::mt19937 rng(99u);
        std::uniform_real_distribution<float> u01(0.f, 1.f);
        Quaternion q;
        Vector3 axis;
        Matrix4 m;
        for (int i = 0; i < 80; ++i) {
            const float x = (u01(rng) - 0.5f) * 2.f * groundHalf;
            const float z = (u01(rng) - 0.5f) * 2.f * groundHalf;
            const float sc = 0.4f + u01(rng) * 1.1f;
            axis.set(u01(rng) - 0.5f, u01(rng) - 0.5f, u01(rng) - 0.5f).normalize();
            q.setFromAxisAngle(axis, u01(rng) * 6.28318530718f);
            m.compose(Vector3(x, terrainGen.heightAt(x, z, terr) - sc * 0.25f, z), q,
                      Vector3(sc, sc * (0.75f + u01(rng) * 0.35f), sc));
            xf[static_cast<size_t>(u01(rng) * static_cast<float>(rgeos.size())) % rgeos.size()].push_back(m);
        }
        for (size_t gi = 0; gi < rgeos.size(); ++gi) {
            if (xf[gi].empty()) continue;
            auto rocks = InstancedMesh::create(rgeos[gi], rockMat, xf[gi].size());
            rocks->castShadow = true;
            rocks->receiveShadow = true;
            for (size_t i = 0; i < xf[gi].size(); ++i) rocks->setMatrixAt(i, xf[gi][i]);
            rocks->instanceMatrix()->needsUpdate();
            scene.add(rocks);
        }
    }

    // ── Camera ───────────────────────────────────────────────────────────
    PerspectiveCamera camera(55.f, canvas.aspect(), 0.1f, 1000.f);
    camera.position.set(camArg[0], camArg[1], camArg[2]);
    OrbitControls controls{camera, canvas};
    controls.target.set(tgtArg[0], tgtArg[1], tgtArg[2]);
    controls.update();

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    // ── UI ───────────────────────────────────────────────────────────────
    // Generic renderer settings (render scale, denoiser, frame timings, ...)
    // come from the shared panel; only the forest knobs live here.
    bool regen = false;
    float windStrength = 0.18f;
    float foliageUpdateMs = 0.f;// CPU cost of rewriting grass/flower matrices
    std::unique_ptr<RendererSettingsUi> ui;
    if (!capturing) ui = std::make_unique<RendererSettingsUi>(canvas, *renderer, [&] {
        ImGui::Text("trees: %d", treeCount);
        ImGui::Text("grass path: %s", shaderGrass ? "GPU shader" : "CPU tilt");
        ImGui::Text("foliage CPU update: %.3f ms", foliageUpdateMs);
        ImGui::Separator();
        ImGui::SliderFloat("Spacing", &spacing, 6.f, 24.f, "%.1f");
        ImGui::SliderFloat("Fill", &fillProb, 0.1f, 1.0f, "%.2f");
        if (ImGui::Button("Re-scatter", ImVec2(-1, 0))) {
            ++scatterSeed;
            regen = true;
        }
        ImGui::SeparatorText("Wind");
        ImGui::SliderFloat("Strength", &windStrength, 0.f, 0.5f, "%.2f");
    }, "Forest");

    Clock clock;
    float tElapsed = 0.f;
    Matrix4 m;
    Quaternion qLean, qOut;
    canvas.animate([&] {
        // Capture runs on a fixed dt so the wind state at frame N is identical
        // between two builds — otherwise an A/B pair differs by frame timing
        // alone and every blade moves between "before" and "after".
        const float dt = capturing ? (1.f / 60.f) : clock.getDelta();
        tElapsed += dt;
        controls.update();

        const auto tFoliage0 = std::chrono::high_resolution_clock::now();

        // Wind sway.
        if (vulkanBackend) {
            // Vulkan: GPU compute-deform GrassMesh — just hand it the clock;
            // the renderer runs grass_wind.comp + a one-instance BLAS refit.
            grassFieldVk->params.time = tElapsed;
            grassFieldVk->params.windStrength = windStrength;
        } else {
            // GL: advance the GrassField's GPU vertex-shader wind clock
            // (no per-frame CPU work).
            grass->setTime(tElapsed);
            grass->setWind(windStrength, windDir2);
        }

        // Wildflowers.
        if (vulkanBackend) {
            // GPU compute-deform GrassMesh per variant — just advance the clock.
            for (auto& ff : flowerFieldsVk) {
                ff->params.time = tElapsed;
                ff->params.windStrength = windStrength * 0.7f;
            }
        } else {
            // GL: gentle CPU tilt over the instanced cards.
            for (size_t v = 0; v < flowerMeshes.size(); ++v) {
                const auto& fb = flowerBlades[v];
                for (size_t i = 0; i < fb.size(); ++i) {
                    const Blade& bl = fb[i];
                    const float gust = std::sin(tElapsed * 1.5f + bl.phase) * 0.6f +
                                       std::sin(tElapsed * 3.3f + bl.phase * 2.1f) * 0.2f;
                    qLean.setFromAxisAngle(windAxis, gust * windStrength * 0.7f);
                    qOut.multiplyQuaternions(qLean, bl.yaw);
                    m.compose(bl.pos, qOut, bl.scale);
                    flowerMeshes[v]->setMatrixAt(i, m);
                }
                flowerMeshes[v]->instanceMatrix()->needsUpdate();
            }
        }

        {
            const auto tFoliage1 = std::chrono::high_resolution_clock::now();
            const float ms = std::chrono::duration<float, std::milli>(tFoliage1 - tFoliage0).count();
            foliageUpdateMs += (ms - foliageUpdateMs) * 0.1f;// smoothed
        }

        if (regen && !ImGui::IsAnyItemActive()) {
            buildForest(scatterSeed, spacing, fillProb);
            regen = false;
        }

        renderer->render(scene, camera);
        if (!capturing) {
            ui->render();
        } else if (++shotFrame >= shotFrames) {
            const std::filesystem::path out{shotPath};
            renderer->writeFramebuffer(out);
            std::cout << "wrote " << std::filesystem::absolute(out).string() << std::endl;
#ifdef THREEPP_WITH_VULKAN
            if (vk && ptSamples > 0) {
                // The same view, path traced, written through the frame's
                // own tone mapping next to the shot.
                std::filesystem::path ptOut = out;
                ptOut.replace_extension(".pt.png");
                vk->pathTraceToFile(scene, camera, ptOut, static_cast<uint32_t>(ptSamples), {.fireflyClamp = ptClamp});
                std::cout << "path traced " << ptSamples << " spp, wrote " << std::filesystem::absolute(ptOut).string() << std::endl;
            }
#endif
            std::exit(0);
        }
    });
}
