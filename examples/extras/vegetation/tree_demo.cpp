// Procedural tree generator demo.
//
// One tree, or a wood of them, with a live panel that grows it again when
// parameters change. Five species presets (oak, spruce, birch, willow, pine)
// plus full manual control. The tree is drawn at four levels of detail by
// distance (TreeLod.hpp); the panel can hold one.
//
//   tree_demo [--vulkan | --gl] [--preset 0..4] [--seed N] [--skins DIR | --painted]
//             [--forest N] [--level 0..3]
//
// Bark and leaves come from scans in threepp_data (textures/trees; another
// folder with --skins, see loadTreeSkin). --painted draws them in code.

#include "renderer_factory.hpp"

#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

int main(int argc, char** argv) {

    // Headless capture for A/B verification:
    //   tree_demo --shot out.png [--preset 0..4] [--seed N] [--frames N]
    //             [--cam x y z] [--target x y z]
    // Renders N frames (TAA/denoiser convergence on Vulkan), writes one PNG,
    // exits. Same camera + seed between two builds → a strict visual diff.
    // No window is shown.
    std::string shotPath;
    int shotFrames = 200;
    int shotFrame = 0;
    int shotPreset = 0;
    int shotSeed = -1;
    float aoArg = -1.f;// <0 → keep the preset's foliageOcclusion
    float envIntArg = -1.f;// <0 → leave leaf envMapIntensity at its default
    // Canopy-outline knobs, overridable for the same reason --ao is: a scene
    // (vulkan_fjord) overrides them per species, so reproducing what the SCENE
    // draws needs them on the command line, not just on the panel.
    float clumpArg = -1.f;  // <0 → keep the preset's leafClumping
    float densityArg = -1.f;// <0 → keep the preset's leafDensity
    // --stats: build the skeleton, print its shape, exit. A canopy defect that
    // is really a SKELETON defect (a node with 40 children is a thick branch
    // carrying 40 leaf clusters) is invisible in a render — you see the symptom,
    // not the fan-out that caused it.
    bool statsOnly = false;
    float camArg[3] = {9.f, 3.5f, 14.f};
    float tgtArg[3] = {0.f, 5.2f, 0.f};
    std::optional<GraphicsAPI> api;// unset → interactive backend menu
    std::string dumpTexPrefix;
    std::string skinFolder = std::string(DATA_FOLDER) + "/textures/trees";
    bool painted = false;// bark and leaves drawn in code, not from the scans
    int forest = 0;    // trees in the wood; 0 = the one tree
    int levelArg = -1; // <0 → by distance
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-tex") == 0 && i + 1 < argc) { dumpTexPrefix = argv[++i]; continue; }
        if (std::strcmp(argv[i], "--shot") == 0 && i + 1 < argc) shotPath = argv[++i];
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) shotFrames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--preset") == 0 && i + 1 < argc) shotPreset = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) shotSeed = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--skins") == 0 && i + 1 < argc) skinFolder = argv[++i];
        else if (std::strcmp(argv[i], "--painted") == 0) painted = true;
        else if (std::strcmp(argv[i], "--forest") == 0 && i + 1 < argc) forest = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--level") == 0 && i + 1 < argc) levelArg = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ao") == 0 && i + 1 < argc) aoArg = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--stats") == 0) statsOnly = true;
        else if (std::strcmp(argv[i], "--clump") == 0 && i + 1 < argc) clumpArg = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--density") == 0 && i + 1 < argc) densityArg = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--envint") == 0 && i + 1 < argc) envIntArg = std::stof(argv[++i]);
        else if (std::strcmp(argv[i], "--cam") == 0 && i + 3 < argc) {
            for (float& c : camArg) c = std::stof(argv[++i]);
        } else if (std::strcmp(argv[i], "--target") == 0 && i + 3 < argc) {
            for (float& c : tgtArg) c = std::stof(argv[++i]);
        } else if (std::strcmp(argv[i], "--vulkan") == 0) api = GraphicsAPI::Vulkan;
        else if (std::strcmp(argv[i], "--gl") == 0) api = GraphicsAPI::OpenGL;
    }
    const bool capturing = !shotPath.empty();

    if (statsOnly) {
        TreeParams sp;
        applyPreset(std::clamp(shotPreset, 0, kTreePresetCount - 1), sp);
        if (shotSeed >= 0) sp.seed = static_cast<unsigned int>(shotSeed);
        if (clumpArg >= 0.f) sp.leafClumping = clumpArg;
        if (densityArg >= 0.f) sp.leafDensity = densityArg;

        TreeGenerator g(sp.seed);
        g.buildSkeleton(sp);
        const auto& nodes = g.nodes();
        std::vector<int> hist(16, 0);
        size_t terminals = 0;
        int maxChildren = 0;
        for (const auto& n : nodes) {
            const auto c = n.children.size();
            hist[std::min<size_t>(c, hist.size() - 1)]++;
            maxChildren = std::max(maxChildren, static_cast<int>(c));
            if (n.children.empty()) ++terminals;
        }
        std::cout << "nodes=" << nodes.size() << " terminals=" << terminals
                  << " maxChildren=" << maxChildren << "\n";
        std::cout << "children histogram (count: nodes)\n";
        for (size_t c = 0; c < hist.size(); ++c) {
            if (hist[c]) std::cout << "  " << (c == hist.size() - 1 ? ">=" : "  ") << c
                                   << ": " << hist[c] << "\n";
        }
        // The fattest forks, with the radius the pipe model gave them: a leaf
        // clump sits on whichever of these the eye finds first.
        std::vector<size_t> idx(nodes.size());
        std::iota(idx.begin(), idx.end(), size_t{0});
        std::partial_sort(idx.begin(), idx.begin() + std::min<size_t>(8, idx.size()), idx.end(),
                [&](size_t a, size_t b) { return nodes[a].children.size() > nodes[b].children.size(); });
        std::cout << "fattest forks (children, radius, y):\n";
        for (size_t k = 0; k < std::min<size_t>(8, idx.size()); ++k) {
            const auto& n = nodes[idx[k]];
            std::cout << "  " << n.children.size() << "  r=" << n.radius
                      << "  y=" << n.position.y << "\n";
        }
        auto leaf = g.makeLeafGeometry(sp);
        const auto* pos = leaf->getAttribute<float>("position");
        std::cout << "leaf cards=" << (pos ? pos->count() / 4 : 0) << std::endl;
        return 0;
    }

    Canvas canvas("Procedural Tree Generator", {{"vsync", !capturing}, {"aa", 4}, {"headless", capturing}});
    auto renderer = createRenderer(canvas, api);
    renderer->setClearColor(Color(0.18f, 0.22f, 0.28f));
    renderer->toneMapping = ToneMapping::AgX;
    renderer->toneMappingExposure = 1.5f;
    renderer->shadowMap().enabled = true;
    renderer->shadowMap().type = ShadowMap::PFCSoft;

    Scene scene;

    // Image-based lighting from an outdoor sky HDR (drives ambient/IBL on
    // the MeshStandardMaterials) plus a shadow-casting key light = "sun".
    RGBELoader hdrLoader;
    if (auto hdr = hdrLoader.load(std::string(DATA_FOLDER) + "/textures/env/autumn_field_puresky_2k.hdr")) {
        scene.background = hdr;
        scene.environment = hdr;
    }

    auto sun = DirectionalLight::create(Color(1.0f, 0.95f, 0.86f), 7.f);
    sun->position.set(20.f, 40.f, 25.f);
    sun->castShadow = true;
    {
        auto* cam = sun->shadow->camera->as<OrthographicCamera>();
        const float reach = forest > 0 ? 45.f : 12.f;
        cam->left = cam->bottom = -reach;
        cam->right = cam->top = reach;
        cam->nearPlane = 1.f;
        cam->farPlane = 120.f;
        sun->shadow->mapSize.set(2048, 2048);
        sun->shadow->bias = -0.0004f;
    }
    scene.add(sun);

    // ── Procedural textures ──────────────────────────────────────────────
    TreeParams params;
    applyPreset(std::clamp(shotPreset, 0, kTreePresetCount - 1), params);// start with Oak
    if (shotSeed >= 0) params.seed = static_cast<unsigned int>(shotSeed);
    if (aoArg >= 0.f) params.foliageOcclusion = aoArg;
    if (clumpArg >= 0.f) params.leafClumping = clumpArg;
    if (densityArg >= 0.f) params.leafDensity = densityArg;

    constexpr const char* speciesNames[]{"oak", "spruce", "birch", "willow", "pine", "hazel", "grey_willow"};
    bool scanned = !painted;
    auto makeSkin = [&](int species, const TreeParams& p) {
        if (!scanned || species < 0 || species >= kTreePresetCount) return makeTreeSkin(p);
        return loadTreeSkin(skinFolder, speciesNames[species], p);
    };

    // `--dump-tex <prefix>` writes the generated leaf + bark atlases as raw
    // RGBA8 blobs (`<prefix>_<name>_<w>x<h>.rgba`) and exits. Inspecting the
    // atlas directly is the only way to tune a cutout texture — from the
    // rendered tree alone you cannot tell a bad silhouette from bad shading.
    if (!dumpTexPrefix.empty()) {
        auto dump = [&](const std::string& name, const std::shared_ptr<Texture>& t) {
            const auto& img = t->image();
            const auto& d = img.data<unsigned char>();
            const std::string path = dumpTexPrefix + "_" + name + "_" +
                                     std::to_string(img.width()) + "x" +
                                     std::to_string(img.height()) + ".rgba";
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(d.size()));
            std::cout << "wrote " << path << " (" << d.size() << " bytes)\n";
        };
        const auto skin = makeTreeSkin(params);
        dump("leaf", skin.leaf);
        dump("barkAlbedo", skin.bark);
        dump("barkNormal", skin.barkNormal);
        return 0;
    }

    // Ground plane (receives shadows).
    auto groundMat = MeshStandardMaterial::create(
            MeshStandardMaterial::Params{}
                    .color(Color(0.13f, 0.15f, 0.07f))
                    .roughness(1.0f)
                    .metalness(0.0f));
    auto ground = Mesh::create(PlaneGeometry::create(1000.f, 1000.f), groundMat);
    ground->rotation.x = -math::PI / 2.f;
    ground->position.y = 0.f;
    ground->receiveShadow = true;
    scene.add(ground);

    // ── The tree, or the wood ────────────────────────────────────────────
    int preset = std::clamp(shotPreset, 0, kTreePresetCount - 1);
    int species = preset;// whose skin: stays when the parameters are edited
    int heldLevel = levelArg;
    float translucency = -1.f;// <0 → the skin's
    std::vector<TreeLevel> levels;
    auto trees = Group::create();
    scene.add(trees);

    auto regenerate = [&] {
        trees->clear();
        levels = buildTreeLevels(params, makeSkin(species, params));
        for (auto& l : levels) {
            if (envIntArg >= 0.f) l.foliageMaterial->envMapIntensity = envIntArg;
            if (translucency >= 0.f) l.foliageMaterial->translucency = translucency;
        }
        trees->add(makeTree(levels));
        if (forest <= 0) return;

        // A mixed wood round the one tree: three individuals of each Nordic
        // species, every tree of the stand one of them, turned and scaled.
        std::vector<std::vector<TreeLevel>> kinds;
        for (const int s : {1, 4, 2, 0}) {
            for (unsigned int k = 0; k < 3; ++k) {
                TreeParams p;
                applyPreset(s, p);
                p.seed = params.seed + 101u * k;
                kinds.push_back(buildTreeLevels(p, makeSkin(s, p)));
            }
        }
        math::Rng rng(params.seed);
        std::vector<Vector2> taken{{0.f, 0.f}};
        const float radius = std::sqrt(static_cast<float>(forest) * 22.f / math::PI);
        for (int tries = 0; tries < forest * 60 && static_cast<int>(taken.size()) <= forest; ++tries) {
            const float a = rng.nextFloat(0.f, math::TWO_PI), d = radius * std::sqrt(rng.nextFloat());
            const Vector2 at(d * std::cos(a), d * std::sin(a));
            if (std::any_of(taken.begin(), taken.end(), [&](const Vector2& o) { return o.distanceTo(at) < 3.f; })) continue;
            taken.push_back(at);
            const float u = rng.nextFloat();
            const int kind = (u < 0.45f ? 0 : u < 0.75f ? 1 : u < 0.97f ? 2 : 3) * 3 + std::min(2, static_cast<int>(rng.nextFloat() * 3.f));
            auto tree = makeTree(kinds[static_cast<size_t>(kind)]);
            tree->position.set(at.x, 0.f, at.y);
            tree->rotation.y = rng.nextFloat(0.f, math::TWO_PI);
            tree->scale.setScalar(rng.nextFloat(0.75f, 1.35f));
            trees->add(tree);
        }
    };
    regenerate();

    // Hold every tree at one level, or let the distance choose.
    auto holdLevel = [&] {
        for (auto* child : trees->children) {
            auto* lod = child->as<LOD>();
            if (!lod) continue;
            lod->autoUpdate = heldLevel < 0;
            if (heldLevel < 0) continue;
            const auto& l = lod->getLevels();
            for (size_t i = 0; i < l.size(); ++i) l[i].object->visible = static_cast<int>(i) == std::min(heldLevel, 3);
        }
    };

    // Camera.
    PerspectiveCamera camera(50.f, canvas.aspect(), 0.1f, 1500.f);
    camera.position.set(camArg[0], camArg[1], camArg[2]);
    OrbitControls controls{camera, canvas};
    controls.target.set(tgtArg[0], tgtArg[1], tgtArg[2]);
    controls.update();

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    // ── State ────────────────────────────────────────────────────────────
    bool regenRequested = false;
    bool editing = false;// a drag, a text typed, a key held: the tree grows again after it

    auto markCustom = [&] {
        preset = kTreePresetCount;
        regenRequested = true;
    };

    // ── Panel ────────────────────────────────────────────────────────────
    // Generic renderer settings (tone map, shadows, ...) come from the shared
    // panel; the tree parameters are the app-specific widgets below.
    ui::Document ui(canvas);
    if (!capturing) {
        auto& panel = ui.add<ui::Panel>("Tree Configurator");
        panel.onEdit([&] { editing = true; }, [&] { editing = false; });
        // A row with a select that goes through functions.
        const auto choice = [](ui::Fields& into, const std::string& name, std::vector<std::string> options, ui::Binding<int> value) -> ui::Select& {
            auto control = std::make_shared<ui::Select>(std::move(options));
            control->bind(std::move(value));
            into.row(name, control);
            return *control;
        };
        // An enum of the parameters, as the index of a select.
        const auto index = []<class E>(E& e) {
            return ui::Binding<int>{[&e] { return static_cast<int>(e); }, [&e](const int& i) { e = static_cast<E>(i); }};
        };
        const auto color = [](std::array<float, 3>& c) {
            return ui::Binding<Color>{[&c] { return Color(c[0], c[1], c[2]); }, [&c](const Color& v) { c = {v.r, v.g, v.b}; }};
        };

        for (size_t i = 0; i < levels.size(); ++i) {
            panel.body().add<ui::Label>([&, i] {
                if (i >= levels.size()) return std::string();
                return "level " + std::to_string(i) + ": " + std::to_string(levels[i].triangles()) + " triangles, from " +
                       ui::format(levels[i].distance, 0) + " m";
            });
        }
        panel.slider("Hold level", heldLevel, -1, 3).setFormat([](double level) { return level < 0.0 ? std::string("by distance") : ui::format(level, 0); });
        panel.separator();

        // Preset.
        panel.select("Preset", preset, {"Oak", "Spruce", "Birch", "Willow", "Pine", "Hazel", "Grey willow", "Custom"}).onChange([&](int) {
            if (preset < kTreePresetCount) {
                species = preset;
                scanned = !painted;
                applyPreset(preset, params);
                regenRequested = true;
            }
        });

        // Seed.
        {
            auto seedRow = std::make_shared<ui::Element>();
            seedRow->setStyle("display: flex; align-items: center; gap: 8px");
            auto& seedField = seedRow->add<ui::NumberField>(params.seed, 1.0, 0);
            seedField.setStyle("flex: 1");
            seedField.setRange(0, std::numeric_limits<unsigned int>::max());
            seedField.bind(ui::Binding<double>{[&] { return static_cast<double>(params.seed); },
                                               [&](const double& v) { params.seed = static_cast<unsigned int>(std::max(v, 0.0)); }});
            seedField.onChange([&](double) { regenRequested = true; });
            seedRow->add<ui::Button>("Randomize", [&] {
                params.seed = std::random_device{}();
                regenRequested = true;
            });
            panel.row("Seed", seedRow);
        }

        auto& trunk = panel.section("Trunk");
        trunk.onChange(markCustom);
        trunk.slider("Trunk height", params.trunkHeight, 0.1f, 12.f);
        trunk.slider("Trunk radius", params.trunkRadius, 0.01f, 0.5f);

        auto& crown = panel.section("Crown");
        crown.onChange(markCustom);
        choice(crown, "Branching", {"Colonise", "Whorl", "Bush"}, index(params.branchingMode));
        choice(crown, "Shape", {"Sphere", "Ellipsoid", "Cone", "Hemisphere", "Cylinder", "Ovoid"}, index(params.crownShape));
        crown.slider("Radius X", params.crownRadiusX, 0.5f, 10.f);
        crown.slider("Radius Z", params.crownRadiusZ, 0.5f, 10.f);
        crown.slider("Height", params.crownHeight, 1.f, 15.f);
        crown.slider("Clumps", params.crownClumps, 0, 100);
        crown.slider("Clump height", params.clumpHeight, 0.2f, 1.2f);

        auto& limbs = panel.section("Limbs");
        limbs.onChange(markCustom);
        limbs.slider("Leader", params.leaderFraction, 0.f, 1.f);
        limbs.slider("Limb spacing", params.limbSpacing, 0.05f, 1.5f);
        limbs.slider("Limb pitch", params.limbPitch, -0.3f, 1.4f);
        limbs.slider("Limb rise", params.limbRise, -0.5f, 1.5f);
        limbs.slider("Limb sag", params.limbSag, -0.1f, 0.3f);
        limbs.slider("Dead limbs", params.deadLimbs, 0, 30);

        auto& colonisation = panel.section("Colonisation");
        colonisation.onChange(markCustom);
        colonisation.slider("Attractors", params.attractorCount, 100, 10000);
        colonisation.slider("Influence dist", params.influenceDistance, 1.f, 10.f);
        colonisation.slider("Kill dist", params.killDistance, 0.15f, 3.f);
        colonisation.slider("Segment length", params.segmentLength, 0.1f, 1.5f);
        colonisation.slider("Max iterations", params.maxIterations, 50, 500);
        colonisation.slider("Randomness", params.randomness, 0.f, 0.3f);
        colonisation.slider("Tropism", params.tropism, -0.2f, 0.4f);

        auto& geometry = panel.section("Branch geometry");
        geometry.onChange(markCustom);
        geometry.slider("Radius exp", params.radiusExponent, 1.5f, 4.f);
        geometry.slider("Min branch r", params.minBranchRadius, 0.001f, 0.02f);
        geometry.slider("Radial segs", params.radialSegments, 3, 12);

        auto& variation = panel.section("Trunk & bark variation");
        variation.onChange(markCustom);
        variation.slider("Lean", params.trunkLean, 0.f, 0.25f);
        variation.slider("Bend", params.trunkBend, 0.f, 3.f);
        variation.slider("Twist", params.trunkTwist, -1.5f, 1.5f);
        variation.slider("Bark bump", params.barkBumpAmp, 0.f, 0.3f);
        variation.slider("Bark lobes", params.barkBumpLobes, 2, 12);
        variation.slider("Root flare", params.rootFlareAsym, 0.f, 1.f);
        variation.slider("Roots", params.surfaceRoots, 0, 12);
        variation.slider("Root reach", params.rootReach, 2.5f, 8.f);

        auto& bush = panel.section("Bush (bush mode)");
        bush.onChange(markCustom);
        bush.slider("Stems", params.stems, 1, 40);
        bush.slider("Suckers", params.suckers, 0, 20);
        bush.slider("Stool radius", params.stoolRadius, 0.f, 1.f);
        bush.slider("Stem lean", params.stemLean, 0.f, 1.4f);
        bush.slider("Stem arch", params.stemArch, 0.f, 2.f);
        bush.slider("Twig spacing", params.twigSpacing, 0.04f, 0.4f);

        auto& conifer = panel.section("Conifer (whorl mode)");
        conifer.onChange(markCustom);
        conifer.slider("Whorl spacing", params.whorlSpacing, 0.3f, 1.5f);
        conifer.slider("Branches/whorl", params.branchesPerWhorl, 2, 10);
        conifer.slider("Whorl jitter", params.whorlJitter, 0.f, 1.f);
        conifer.slider("Branch droop", params.branchDroop, 0.f, 1.f);
        conifer.slider("Tip upturn", params.branchTipUpturn, 0.f, 1.f);
        conifer.slider("Crown profile", params.crownProfileExponent, 0.5f, 3.f);
        conifer.slider("Side twigs", params.sideTwigDensity, 0.f, 1.f);
        conifer.slider("Bare inner", params.bareInner, 0.f, 0.9f);

        auto& leaves = panel.section("Leaves");
        choice(leaves, "Leaf style", {"Quad", "Cluster", "CrossQuad", "Blob", "Frond", "Blade", "Leaf", "Needle"}, index(params.leafStyle))
                .onChange([&](int) {
                    preset = kTreePresetCount;
                    scanned = false;// a scan is laid out for its species' own style
                    regenRequested = true;
                });
        auto& leafRows = leaves.body().add<ui::Fields>("div");
        leafRows.setStyle("gap: 6px");
        leafRows.onChange(markCustom);
        leafRows.slider("Leaf size", params.leafSize, 0.02f, 1.0f);
        leafRows.slider("Leaf density", params.leafDensity, 0.f, 1.f);
        leafRows.slider("Clumping", params.leafClumping, 0.f, 0.9f);
        leafRows.slider("Per cluster", params.leavesPerCluster, 1, 24);
        leafRows.slider("Leaf spread", params.leafSpread, 0.f, 1.f);

        // Light through the leaf (live, no regen). Vulkan only.
        leaves.slider("Translucency", ui::Binding<float>{[&] { return levels[0].foliageMaterial->translucency; },
                                                         [&](const float& v) {
                                                             translucency = v;
                                                             for (auto& l : levels) l.foliageMaterial->translucency = translucency;
                                                         }},
                      0.f, 1.f);

        // A scan has its own colours; these are for what is drawn in code.
        auto& colors = panel.section("Colors");
        colors.body().add<ui::Checkbox>("Scanned bark and leaves").bind(scanned).onChange([&](bool) {
            if (scanned) {
                TreeParams own;
                applyPreset(species, own);
                params.leafStyle = own.leafStyle;
            }
            regenRequested = true;
        });
        for (auto [label, c] : {std::pair{"Bark", &params.barkColor}, std::pair{"Leaf", &params.leafColor}}) {
            auto control = std::make_shared<ui::ColorField>();
            control->bind(color(*c));
            control->onChange([&](const Color&) {
                preset = kTreePresetCount;
                scanned = false;
                regenRequested = true;
            });
            colors.row(label, control);
        }

        panel.button("Generate", [&] { regenRequested = true; });
        panel.body().add<ui::RendererSettings>(*renderer, scene);
    }

    // ── Render loop ──────────────────────────────────────────────────────
    canvas.animate([&] {
        controls.update();

        if (regenRequested && !editing) {
            regenerate();
            regenRequested = false;
        }

        holdLevel();
        renderer->render(scene, camera);
        if (!capturing) {
            // What the slider shows is what a tree grown again keeps.
            translucency = levels[0].foliageMaterial->translucency;
            ui.render(*renderer);
        } else if (++shotFrame >= shotFrames) {
            const std::filesystem::path out{shotPath};
            renderer->writeFramebuffer(out);
            std::cout << "wrote " << std::filesystem::absolute(out).string() << std::endl;
            std::exit(0);
        }
    });
}
