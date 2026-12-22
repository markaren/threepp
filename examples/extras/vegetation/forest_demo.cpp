// Procedural forest demo.
//
// Combines the two procedural generators:
//   - terrain::TerrainGenerator  → a rolling heightfield.
//   - vegetation::TreeGenerator  → a handful of prototype trees (oak, spruce,
//                                   birch, pine), drawn with InstancedMesh.
//
// Trees stand where the ground would have them: spruce in the moist hollows,
// pine on the dry rises, birch round the glades and now and then an oak, in
// stands and groups with open ground between. Lit by an outdoor-sky HDR (IBL)
// and a shadow-casting sun, with distance fog for depth.
//
// The ground is painted and planted by the same rules (forest_floor.hpp):
// litter and moss under the crowns, meadow and flowers in the open, heath on
// the dry rises, and clumps of grass, heather and fern round the camera.

#include "forest_floor.hpp"
#include "forest_mountains.hpp"
#include "renderer_factory.hpp"

#include "threepp/extras/terrain/RockGeometry.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/ImprovedNoise.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    // One prototype tree: shared geometry + materials, instanced many times.
    struct TreeVariant {
        // The tree by distance, the nearest first (vegetation::makeStand).
        std::vector<vegetation::TreeLevel> levels;
        Vector3 middle;       // of the crown, which the distance is taken to
        float cellSize = 20.f;// so many metres of trees change level together
        // How large the species is planted, against the others.
        float size = 1.f;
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

        // The scanned bark and leaves tree_demo wears; drawn in code where the
        // files are missing.
        constexpr const char* speciesNames[]{"oak", "spruce", "birch", "willow", "pine"};
        const auto skin = vegetation::loadTreeSkin(std::string(DATA_FOLDER) + "/textures/trees", speciesNames[preset], tp);
        auto bark = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.92f).metalness(0.f));
        bark->map = skin.bark;
        bark->normalMap = skin.barkNormal;
        bark->vertexColors = true;// twig darkening, baked per-vertex

        auto leaf = makeLeafMaterial(skin.leaf, vegetation::foliageAlphaTest(tp));
        leaf->normalMap = skin.leafNormal;

        const auto drawnFrom = [&](float distance, const vegetation::TreeDetail& detail) {
            v.levels.push_back({gen.makeTrunkGeometry(tp, detail), gen.makeLeafGeometry(tp, detail), bark, leaf, distance});
        };
        if (tp.leafStyle == vegetation::LeafStyle::Needle) {
            // Beside the camera every needle, half a million triangles and more:
            // for the few trees that near, so they are told apart in small cells.
            // The slivers that stand for needles farther off are as wide as the
            // leaves of a bamboo there. A pine goes over to them in two steps.
            v.cellSize = 10.f;
            drawnFrom(0.f, {0.f, 1.f, 0.8f, 0.12f});
            if (preset == 4) drawnFrom(14.f, {0.003f, 0.3f, 0.6f, 0.2f});
            drawnFrom(preset == 4 ? 28.f : 18.f, vegetation::closeDetail(tp));
        } else {
            // An oak near by has all of its leaves: the stand form keeps a third
            // of them, each grown to cover for the rest, and on an oak that shows.
            drawnFrom(0.f, preset == 0 ? vegetation::TreeDetail{} : vegetation::closeDetail(tp));
        }
        drawnFrom(vegetation::kStandFormFrom, vegetation::standDetail(tp));
        auto& crown = *v.levels.back().foliage;
        crown.computeBoundingBox();
        crown.boundingBox->getCenter(v.middle);
        return v;
    }

    // Bush/shrub: short or no trunk, wide dense low crown.
    vegetation::TreeLevel makeShrubVariant(unsigned int seed) {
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
        vegetation::TreeLevel v;
        v.trunk = gen.makeTrunkGeometry(tp);
        v.foliage = gen.makeLeafGeometry(tp);
        auto bark = vegetation::makeBarkTextures(128, seed, tp.barkColor, tp.barkStyle);
        bark.first->repeat.set(2.f, 0.5f);
        bark.second->repeat.set(2.f, 0.5f);
        v.trunkMaterial = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.92f).metalness(0.f));
        v.trunkMaterial->map = bark.first;
        v.trunkMaterial->normalMap = bark.second;
        v.foliageMaterial = makeLeafMaterial(
                vegetation::makeLeafClusterTexture(256, seed, tp.leafColor, tp.leafShape,
                                                   8, tp.leafAtlasCells));
        return v;
    }

    // Haze as VulkanRenderer draws it: air that thickens steadily from the
    // camera on, blended before the tone map. GLRenderer's own fog is clear up
    // to its near distance and is blended after it, so the same numbers leave a
    // wood this size in clear air. `color` is the haze as lit (GL has no sun in
    // its fog).
    void addHaze(Object3D& scene, const Color& color, float density) {
        std::set<Material*> seen;
        scene.traverseType<Mesh>([&](Mesh& mesh) {
            const auto material = mesh.material();
            if (!material || !material->fog || !seen.insert(material.get()).second) return;
            material->customUniforms["uHazeColor"] = Uniform(color);
            material->customUniforms["uHazeDensity"] = Uniform(density);
            material->customProgramCacheKey += "+haze";
            material->onBeforeCompile = [before = material->onBeforeCompile](Shader& s) {
                if (before) before(s);
                const auto replace = [&s](const std::string& what, const std::string& with) {
                    const auto at = s.fragmentShader.find(what);
                    if (at != std::string::npos) s.fragmentShader.replace(at, what.size(), with);
                };
                replace("#include <common>", "#include <common>\nuniform vec3 uHazeColor;\nuniform float uHazeDensity;");
                replace("#include <tonemapping_fragment>",
                        "gl_FragColor.rgb = mix(uHazeColor, gl_FragColor.rgb, exp(-uHazeDensity * length(vViewPosition)));\n"
                        "#include <tonemapping_fragment>");
            };
        });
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
    float tgtArg[3] = {0.f, 12.f, 0.f};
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

    terrain::TerrainGenerator terrainGen(terr.seed);
    auto terrainMat = MeshStandardMaterial::create(
            MeshStandardMaterial::Params{}.color(Color::white).roughness(0.97f).metalness(0.f));
    auto terrainMesh = Mesh::create(terrainGen.createGeometry(terr, false), terrainMat);
    forestfloor::addGrain(*terrainMat, !vulkanBackend);// the map itself is painted once the trees stand
    terrainMesh->receiveShadow = true;
    scene.add(terrainMesh);

    // The mountains round it take a few seconds of rivers: they wear down
    // meanwhile. `--fog N` thins the haze out by N.
    const float hazeDepth = std::max(terr.worldSize * 0.7f * fogScale, 1e-3f);// 63 % haze at this distance
    const Color hazeLit(0.275f, 0.420f, 0.645f);                              // what the wood fades into, on the screen
    forestmountains::Options range;
    range.ground = [&](float x, float z) { return terrainGen.heightAt(x, z, terr); };
    range.groundHalf = 0.5f * terr.worldSize;
    range.groundEdge = terr.resolution;
    range.toSun = sun->position;
    // Vulkan lights its haze, so it is brighter toward the sun; these are read off the screen
    // (an unlit colour stops at 1 there).
    range.haze = vulkanBackend ? Color(0.311f, 0.460f, 0.693f) : hazeLit;
    range.hazeTowardSun = vulkanBackend ? Color(0.555f, 0.765f, 1.f) : hazeLit;
    range.hazeDepth = hazeDepth;
    range.rock = std::string(DATA_FOLDER) + "/models/fjord/terrain/rock_albedo.webp";
    auto mountains = std::async(std::launch::async, [&range] { return forestmountains::bake(range); });

    // ── Tree prototypes ──────────────────────────────────────────────────
    std::vector<TreeVariant> variants;
    variants.push_back(makeVariant(0, 101u));// Oak, the green of its scanned leaves
    // A spruce's needles carry their whole colour, already a full green: the
    // shift a broadleaf takes turns them teal.
    variants.push_back(makeVariant(1, 303u, 0.f, -0.012f));  // Spruce, darker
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
    const std::vector<vegetation::TreeLevel> shrubs{makeShrubVariant(11u), makeShrubVariant(22u)};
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

    // What grows round the camera, on the ground as it is painted.
    auto floorPlants = std::make_shared<forestfloor::PlantCover>();
    scene.add(floorPlants);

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
        std::vector<forestfloor::Crown> crowns;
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
            // An oak shows its roots, so it stands on the ground and along it.
            const bool rooted = vi == 0;
            m.compose(Vector3(x, terrainGen.heightAt(x, z, terr) - (rooted ? 0.03f : 0.2f), z), q, Vector3(s, s, s));
            if (rooted) {
                vegetation::followSlope(m, 0.5f * (terrainGen.heightAt(x + 1.f, z, terr) - terrainGen.heightAt(x - 1.f, z, terr)),
                                        0.5f * (terrainGen.heightAt(x, z + 1.f, terr) - terrainGen.heightAt(x, z - 1.f, terr)));
            }
            xforms[vi].push_back(m);
            trunkAt.emplace_back(x, z);
            // How far each kind shades and litters the ground.
            const bool conifer = vi == 1 || vi == 2 || vi >= 5;
            crowns.push_back({x, z, s * (vi == 0 ? 6.5f : vi <= 2 ? 2.4f : vi <= 4 ? 3.6f : 3.f), conifer});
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

        for (size_t vi = 0; vi < variants.size(); ++vi) {
            if (xforms[vi].empty()) continue;
            treeCount += static_cast<int>(xforms[vi].size());
            const auto& v = variants[vi];
            auto trees = vegetation::makeStand(v.levels, xforms[vi], v.cellSize, v.middle);
            trees->traverseType<InstancedMesh>([](InstancedMesh& m) { m.castShadow = m.receiveShadow = true; });
            scene.add(trees);
            forest.push_back(trees);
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
                crowns.push_back({bx, bz, 1.4f * s, false});
            }
        }
        for (size_t vi = 0; vi < shrubs.size(); ++vi) {
            if (bushes[vi].empty()) continue;
            auto trunks = InstancedMesh::create(shrubs[vi].trunk, shrubs[vi].trunkMaterial, bushes[vi].size());
            auto leaves = InstancedMesh::create(shrubs[vi].foliage, shrubs[vi].foliageMaterial, bushes[vi].size());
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

        // The ground under it all, and what grows on it.
        const forestfloor::GroundMap ground(
                0.5f * terr.worldSize,
                [&](float x, float z) {
                    const Site site = siteAt(x, z, field);
                    return forestfloor::Ground{site.height, site.wet, site.glade ? 1.f : site.edge,
                                               std::clamp((0.9f - site.ny) / 0.2f, 0.f, 1.f)};
                },
                crowns);
        terrainMat->map = forestfloor::paintGround(ground, terr.worldSize);
        floorPlants->grow(ground);
    };

    float spacing = 11.f;
    float fillProb = 0.75f;
    unsigned int scatterSeed = 1u;
    buildForest(scatterSeed, spacing, fillProb);

    // The first frame that shows a mesh waits for it to reach the GPU, a tenth of
    // a second and more for a tree with all of its needles. So each is drawn once
    // while the demo starts, a speck in the ground.
    auto specks = Group::create();
    for (const auto& v : variants) {
        const Matrix4 speck = Matrix4().makeScale(1e-4f, 1e-4f, 1e-4f).setPosition(Vector3(0.f, terrainGen.heightAt(0.f, 0.f, terr) - 1.f, 0.f));
        for (auto level : v.levels) {
            level.distance = 0.f;
            specks->add(vegetation::makeStand({level}, {speck}));
        }
    }
    specks->traverseType<InstancedMesh>([](InstancedMesh& m) { m.frustumCulled = false; });
    scene.add(specks);

    const Vector2 windDir2(0.8f, 0.6f);
    const float groundHalf = terr.worldSize * 0.5f * 0.9f;

    // ── Rocks / boulders (instanced, flat-shaded) ────────────────────────
    {
        auto rockMat = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(1.f).metalness(0.f));
        rockMat->flatShading = true;
        rockMat->vertexColors = true;
        rockMat->envMapIntensity = 0.3f;// keep boulders grey stone, not white blobs
        std::vector<std::shared_ptr<BufferGeometry>> rgeos{terrain::makeRockGeometry(1u),
                                                           terrain::makeRockGeometry(2u),
                                                           terrain::makeRockGeometry(3u)};
        // Grey stone, pale with lichen in places, mossed where it faces up.
        for (size_t gi = 0; gi < rgeos.size(); ++gi) {
            const auto* at = rgeos[gi]->getAttribute<float>("position");
            const auto* way = rgeos[gi]->getAttribute<float>("normal");
            std::vector<float> colors;
            for (size_t i = 0; i < static_cast<size_t>(at->count()); ++i) {
                const float x = at->getX(i), y = at->getY(i), z = at->getZ(i);
                const float grain = forestfloor::noise(5.f * (x + z), 5.f * y, static_cast<int>(gi));
                const float lichen = forestfloor::ramp(0.6f, 0.75f, forestfloor::noise(2.3f * x + y, 2.3f * z, 7));
                const float moss = forestfloor::ramp(0.35f, 0.75f, way->getY(i) + 0.8f * (forestfloor::noise(1.7f * x, 1.7f * z + y, 9) - 0.5f));
                const float stone = 0.055f + 0.07f * grain;
                Vector3 c{stone, stone * 0.96f, stone * 0.88f};
                c.lerp({0.21f, 0.22f, 0.17f}, lichen).lerp({0.035f, 0.075f, 0.012f}, moss);
                colors.insert(colors.end(), {c.x, c.y, c.z});
            }
            rgeos[gi]->setAttribute("color", FloatBufferAttribute::create(colors, 3));
        }
        std::vector<std::vector<Matrix4>> xf(rgeos.size());
        std::mt19937 rng(99u);
        std::uniform_real_distribution<float> u01(0.f, 1.f);
        Quaternion q;
        Vector3 axis;
        Matrix4 m;
        for (int i = 0; i < 80; ++i) {
            const float x = (u01(rng) - 0.5f) * 2.f * groundHalf;
            const float z = (u01(rng) - 0.5f) * 2.f * groundHalf;
            const float sc = 0.3f + u01(rng) * u01(rng) * 1.3f;
            // Lying as it settled: turned any way, tipped a little.
            axis.set(u01(rng) - 0.5f, 3.f, u01(rng) - 0.5f).normalize();
            q.setFromAxisAngle(axis, u01(rng) * 6.28318530718f);
            m.compose(Vector3(x, terrainGen.heightAt(x, z, terr) - sc * 0.4f, z), q,
                      Vector3(sc, sc * (0.6f + u01(rng) * 0.3f), sc));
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

    // ── Haze, and the mountains beyond it ────────────────────────────────
    scene.add(forestmountains::build(range, mountains.get()));
    if (vulkanBackend) {
        scene.fog = FogExp2(Color(0.66f, 0.75f, 0.86f), 1.f / hazeDepth);
    } else {
        addHaze(scene, hazeLit, 1.f / hazeDepth);
    }

    // ── Camera ───────────────────────────────────────────────────────────
    PerspectiveCamera camera(55.f, canvas.aspect(), 0.1f, 6000.f);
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
    ui::Document ui(canvas);
    if (!capturing) {
        auto& panel = ui.add<ui::Panel>("Forest");
        panel.body().add<ui::Label>([&] { return "trees: " + std::to_string(treeCount); });
        panel.separator();
        panel.slider("Spacing", spacing, 6.f, 24.f);
        panel.slider("Fill", fillProb, 0.1f, 1.0f);
        panel.button("Re-scatter", [&] {
            ++scatterSeed;
            regen = true;
        });
        auto& wind = panel.section("Wind");
        wind.slider("Strength", windStrength, 0.f, 0.5f);
        panel.body().add<ui::RendererSettings>(*renderer);
    }

    Clock clock;
    float tElapsed = 0.f;
    canvas.animate([&] {
        // Capture runs on a fixed dt so the wind state at frame N is identical
        // between two builds — otherwise an A/B pair differs by frame timing
        // alone and every blade moves between "before" and "after".
        const float dt = capturing ? (1.f / 60.f) : clock.getDelta();
        tElapsed += dt;
        controls.update();

        // The wind through the grass, and the plants round the camera.
        scene.wind = {windDir2, windStrength / 0.18f, tElapsed};
        camera.updateMatrixWorld();
        Frustum view;
        view.setFromProjectionMatrix(Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
        floorPlants->update(camera.position, vulkanBackend ? nullptr : &view);

        if (regen && !ui.holdsPointer()) {
            buildForest(scatterSeed, spacing, fillProb);
            regen = false;
        }

        renderer->render(scene, camera);
        specks->visible = false;
        if (!capturing) {
            ui.render(*renderer);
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
