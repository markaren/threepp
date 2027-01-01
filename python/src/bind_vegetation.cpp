#include "bindings.hpp"

#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/extras/vegetation/WildPlants.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/textures/Texture.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace threepp_py {

    void init_vegetation(py::module_& m) {

        using namespace threepp;
        using namespace threepp::vegetation;

        py::enum_<CrownShape>(m, "CrownShape")
                .value("Sphere",     CrownShape::Sphere)
                .value("Ellipsoid",  CrownShape::Ellipsoid)
                .value("Cone",       CrownShape::Cone)
                .value("Hemisphere", CrownShape::Hemisphere)
                .value("Cylinder",   CrownShape::Cylinder)
                .value("Ovoid",      CrownShape::Ovoid)
                .export_values();

        py::enum_<LeafStyle>(m, "LeafStyle")
                .value("Quad",      LeafStyle::Quad)
                .value("Cluster",   LeafStyle::Cluster)
                .value("CrossQuad", LeafStyle::CrossQuad)
                .value("Blob",      LeafStyle::Blob)
                .value("Frond",     LeafStyle::Frond)
                .value("Blade",     LeafStyle::Blade)
                .value("Leaf",      LeafStyle::Leaf)
                .value("Needle",    LeafStyle::Needle)
                .export_values();

        py::enum_<LeafShape>(m, "LeafShape")
                .value("Ovate",      LeafShape::Ovate)
                .value("Lobed",      LeafShape::Lobed)
                .value("Serrate",    LeafShape::Serrate)
                .value("Lanceolate", LeafShape::Lanceolate)
                .export_values();

        py::enum_<BarkStyle>(m, "BarkStyle")
                .value("Furrowed", BarkStyle::Furrowed)
                .value("Plated",   BarkStyle::Plated)
                .value("Papery",   BarkStyle::Papery)
                .export_values();

        py::enum_<BranchingMode>(m, "BranchingMode")
                .value("Colonise", BranchingMode::Colonise)
                .value("Whorl",    BranchingMode::Whorl)
                .value("Bush",     BranchingMode::Bush)
                .export_values();

        py::class_<TreeParams>(m, "TreeParams")
                .def(py::init<>())
                .def_readwrite("seed",               &TreeParams::seed)
                .def_readwrite("trunk_height",       &TreeParams::trunkHeight)
                .def_readwrite("crown_base_spread",  &TreeParams::crownBaseSpread)
                .def_readwrite("trunk_radius",       &TreeParams::trunkRadius)
                .def_readwrite("crown_shape",        &TreeParams::crownShape)
                .def_readwrite("crown_radius_x",     &TreeParams::crownRadiusX)
                .def_readwrite("crown_radius_z",     &TreeParams::crownRadiusZ)
                .def_readwrite("crown_height",       &TreeParams::crownHeight)
                .def_readwrite("crown_clumps",       &TreeParams::crownClumps)
                .def_readwrite("leader_fraction",    &TreeParams::leaderFraction)
                .def_readwrite("limb_spacing",       &TreeParams::limbSpacing)
                .def_readwrite("limb_pitch",         &TreeParams::limbPitch)
                .def_readwrite("limb_rise",          &TreeParams::limbRise)
                .def_readwrite("limb_sag",           &TreeParams::limbSag)
                .def_readwrite("dead_limbs",         &TreeParams::deadLimbs)
                .def_readwrite("clump_height",       &TreeParams::clumpHeight)
                .def_readwrite("foot_height",        &TreeParams::footHeight)
                .def_readwrite("spray_width",        &TreeParams::sprayWidth)
                .def_readwrite("attractor_count",    &TreeParams::attractorCount)
                .def_readwrite("influence_distance", &TreeParams::influenceDistance)
                .def_readwrite("kill_distance",      &TreeParams::killDistance)
                .def_readwrite("segment_length",     &TreeParams::segmentLength)
                .def_readwrite("max_iterations",     &TreeParams::maxIterations)
                .def_readwrite("randomness",         &TreeParams::randomness)
                .def_readwrite("tropism",            &TreeParams::tropism)
                .def_readwrite("radius_exponent",    &TreeParams::radiusExponent)
                .def_readwrite("min_branch_radius",  &TreeParams::minBranchRadius)
                .def_readwrite("radial_segments",    &TreeParams::radialSegments)
                .def_readwrite("leaf_style",         &TreeParams::leafStyle)
                .def_readwrite("leaf_shape",         &TreeParams::leafShape)
                .def_readwrite("leaf_size",          &TreeParams::leafSize)
                .def_readwrite("leaf_density",       &TreeParams::leafDensity)
                .def_readwrite("leaves_per_cluster", &TreeParams::leavesPerCluster)
                .def_readwrite("leaf_spread",        &TreeParams::leafSpread)
                .def_readwrite("leaf_clumping",      &TreeParams::leafClumping)
                .def_readwrite("leaf_atlas_cells",   &TreeParams::leafAtlasCells)
                .def_readwrite("leaf_droop",         &TreeParams::leafDroop)
                .def_readwrite("pendant_length",     &TreeParams::pendantLength)
                .def_readwrite("pendant_density",    &TreeParams::pendantDensity)
                .def_readwrite("side_shoots",        &TreeParams::sideShoots)
                .def_readwrite("side_shoot_length",  &TreeParams::sideShootLength)
                .def_readwrite("leaf_spacing",       &TreeParams::leafSpacing)
                .def_readwrite("twig_shade",         &TreeParams::twigShade)
                .def_readwrite("bark_reach",         &TreeParams::barkReach)
                .def_readwrite("foliage_occlusion",  &TreeParams::foliageOcclusion)
                .def_readwrite("branching_mode",         &TreeParams::branchingMode)
                .def_readwrite("whorl_spacing",          &TreeParams::whorlSpacing)
                .def_readwrite("branches_per_whorl",     &TreeParams::branchesPerWhorl)
                .def_readwrite("whorl_jitter",           &TreeParams::whorlJitter)
                .def_readwrite("branch_droop",           &TreeParams::branchDroop)
                .def_readwrite("branch_tip_upturn",      &TreeParams::branchTipUpturn)
                .def_readwrite("crown_profile_exponent", &TreeParams::crownProfileExponent)
                .def_readwrite("side_twig_density",      &TreeParams::sideTwigDensity)
                .def_readwrite("branch_length",          &TreeParams::branchLength)
                .def_readwrite("bare_inner",             &TreeParams::bareInner)
                .def_readwrite("twig_spacing",           &TreeParams::twigSpacing)
                .def_readwrite("stems",                  &TreeParams::stems)
                .def_readwrite("suckers",                &TreeParams::suckers)
                .def_readwrite("stool_radius",           &TreeParams::stoolRadius)
                .def_readwrite("stem_lean",              &TreeParams::stemLean)
                .def_readwrite("stem_arch",              &TreeParams::stemArch)
                .def_readwrite("twig_hang",              &TreeParams::twigHang)
                .def_readwrite("shoot_spacing",          &TreeParams::shootSpacing)
                .def_readwrite("shoot_length",           &TreeParams::shootLength)
                .def_readwrite("needled_length",         &TreeParams::needledLength)
                .def_readwrite("needle_width",           &TreeParams::needleWidth)
                .def_readwrite("needle_density",         &TreeParams::needleDensity)
                .def_readwrite("needle_core",            &TreeParams::needleCore)
                .def_readwrite("needle_parting",         &TreeParams::needleParting)
                .def_readwrite("trunk_lean",             &TreeParams::trunkLean)
                .def_readwrite("trunk_bend",             &TreeParams::trunkBend)
                .def_readwrite("trunk_twist",            &TreeParams::trunkTwist)
                .def_readwrite("bark_bump_amp",          &TreeParams::barkBumpAmp)
                .def_readwrite("bark_bump_lobes",        &TreeParams::barkBumpLobes)
                .def_readwrite("bark_bump_amp2",         &TreeParams::barkBumpAmp2)
                .def_readwrite("bark_bump_lobes2",       &TreeParams::barkBumpLobes2)
                .def_readwrite("root_flare_asym",        &TreeParams::rootFlareAsym)
                .def_readwrite("surface_roots",          &TreeParams::surfaceRoots)
                .def_readwrite("root_reach",             &TreeParams::rootReach)
                .def_readwrite("root_girth",             &TreeParams::rootGirth)
                .def_readwrite("root_rise",              &TreeParams::rootRise)
                .def_readwrite("bark_style",             &TreeParams::barkStyle)
                .def_property("bark_color",
                        [](const TreeParams& p) {
                            return std::vector<float>(p.barkColor.begin(), p.barkColor.end());
                        },
                        [](TreeParams& p, const std::vector<float>& c) {
                            if (c.size() >= 3) p.barkColor = {c[0], c[1], c[2]};
                        })
                .def_property("upper_bark",
                        [](const TreeParams& p) {
                            return std::vector<float>(p.upperBark.begin(), p.upperBark.end());
                        },
                        [](TreeParams& p, const std::vector<float>& c) {
                            if (c.size() >= 3) p.upperBark = {c[0], c[1], c[2]};
                        })
                .def_property("foot_bark",
                        [](const TreeParams& p) {
                            return std::vector<float>(p.footBark.begin(), p.footBark.end());
                        },
                        [](TreeParams& p, const std::vector<float>& c) {
                            if (c.size() >= 3) p.footBark = {c[0], c[1], c[2]};
                        })
                .def_property("leaf_color",
                        [](const TreeParams& p) {
                            return std::vector<float>(p.leafColor.begin(), p.leafColor.end());
                        },
                        [](TreeParams& p, const std::vector<float>& c) {
                            if (c.size() >= 3) p.leafColor = {c[0], c[1], c[2]};
                        });

        py::class_<TreeGenerator>(m, "TreeGenerator")
                .def(py::init<unsigned int>(), py::arg("seed") = 1337u)
                .def("reseed", &TreeGenerator::reseed, py::arg("seed"))
                .def_property_readonly("seed",       &TreeGenerator::seed)
                .def_property_readonly("node_count", &TreeGenerator::nodeCount)
                .def("build_skeleton", [](TreeGenerator& self, const TreeParams& tp) {
                         py::gil_scoped_release release;
                         self.buildSkeleton(tp);
                     }, py::arg("params"))
                .def("make_trunk_geometry", [](TreeGenerator& self, const TreeParams& tp, float minRadius, float roundness) {
                         py::gil_scoped_release release;
                         TreeDetail detail;
                         detail.minRadius = minRadius;
                         detail.roundness = roundness;
                         return self.makeTrunkGeometry(tp, detail);
                     }, py::arg("params"), py::arg("min_radius") = 0.f, py::arg("roundness") = 1.f,
                     "The wood. min_radius leaves out branches thinner than that (m), roundness scales the sides "
                     "round a limb: a thinner copy of the same tree for a tree drawn many times or far away.")
                .def("make_leaf_geometry", [](TreeGenerator& self, const TreeParams& tp, float foliage) {
                         py::gil_scoped_release release;
                         TreeDetail detail;
                         detail.foliage = foliage;
                         return self.makeLeafGeometry(tp, detail);
                     }, py::arg("params"), py::arg("foliage") = 1.f,
                     "The foliage. foliage is the share of it that is kept, the kept leaves growing to cover for "
                     "the rest. A spruce (LeafStyle.Needle) is several hundred thousand triangles at 1. Below 1 it has "
                     "no needles: its twigs are strips (about a twentieth of the triangles), and at 0.25 or less a sliver each. "
                     "A forest draws 0.35 close by and 0.125 beyond some 50 m.")
                // Convenience: build skeleton then return trunk geometry in one call.
                .def("create_trunk_geometry", [](TreeGenerator& self, const TreeParams& tp) {
                         py::gil_scoped_release release;
                         return self.createTrunkGeometry(tp);
                     }, py::arg("params"))
                // Convenience: return leaf geometry (requires build_skeleton called first).
                .def("create_leaf_geometry", [](TreeGenerator& self, const TreeParams& tp) {
                         py::gil_scoped_release release;
                         return self.createLeafGeometry(tp);
                     }, py::arg("params"));

        m.def("apply_tree_preset", [](int preset, TreeParams& p) {
                  applyPreset(preset, p);
              }, py::arg("preset"), py::arg("params"),
              "Apply species preset: 0=Oak, 1=Norway spruce, 2=Silver birch, 3=Weeping willow, 4=Scots pine, and two bushes: 5=Hazel, 6=Grey willow.");

        // ── Levels of detail ─────────────────────────────────────────────
        m.def("make_tree",
              [](const TreeParams& params, const std::string& skinFolder, const std::string& skinName) {
                  std::vector<TreeLevel> levels;
                  {
                      py::gil_scoped_release release;
                      levels = buildTreeLevels(params, skinName.empty() ? makeTreeSkin(params)
                                                                        : loadTreeSkin(skinFolder, skinName, params));
                  }
                  py::list out;
                  for (const auto& l : levels) {
                      py::dict d;
                      d["trunk"] = l.trunk;
                      // Through material_to_py, never as a bare shared_ptr<Material> (see bind_loaders.cpp).
                      d["trunk_material"] = material_to_py(l.trunkMaterial);
                      d["foliage"] = l.foliage;
                      d["foliage_material"] = material_to_py(l.foliageMaterial);
                      d["distance"] = l.distance;
                      d["triangles"] = l.triangles();
                      out.append(d);
                  }
                  return out;
              },
              py::arg("params"), py::arg("skin_folder") = "", py::arg("skin_name") = "",
              "One tree at four levels of detail, nearest first: the full mesh, a reduced one, a baked "
              "impostor of a few hundred triangles and a coarser one of about a hundred. Each is a dict with trunk, trunk_material, "
              "foliage, foliage_material, distance (metres from which to draw it) and triangles. "
              "skin_folder and skin_name take the textures from <folder>/<name>_bark.png, _bark_n.png, "
              "_leaf.png and _leaf_n.png; without them they are drawn in code.");

        m.def("follow_slope",
              [](const Matrix4& place, float riseX, float riseZ, float most) {
                  Matrix4 out = place;
                  followSlope(out, riseX, riseZ, most);
                  return out;
              },
              py::arg("place"), py::arg("rise_x"), py::arg("rise_z"), py::arg("most") = 0.45f,
              "A tree's placement matrix laid on ground that rises by rise_x and rise_z for each metre along "
              "x and z: the trunk stays upright, and the roots follow the hill. A slope steeper than most is "
              "followed only that far.");

        m.def("make_foliage_texture",
              [](const TreeParams& params, unsigned int size) -> std::shared_ptr<Texture> {
                  py::gil_scoped_release release;
                  return makeFoliageTexture(params, size);
              },
              py::arg("params"), py::arg("size") = 256u,
              "The leaf map that matches params.leaf_style, shape, colour and atlas cells. Use it with "
              "mat.alpha_test = foliage_alpha_test(params). None for LeafStyle.Needle, whose needles are geometry "
              "with their colour in the vertices.");
        m.def("foliage_alpha_test", &foliageAlphaTest, py::arg("params"));

        // ── Procedural textures ──────────────────────────────────────────

        m.def("make_leaf_texture",
              [](unsigned int size, unsigned int seed, const std::vector<float>& color,
                 LeafShape shape, int leafletsPerTwig, int variants) -> std::shared_ptr<Texture> {
                  std::array<float, 3> c = {color.size() > 0 ? color[0] : 0.26f,
                                            color.size() > 1 ? color[1] : 0.45f,
                                            color.size() > 2 ? color[2] : 0.14f};
                  py::gil_scoped_release release;
                  return makeLeafClusterTexture(size, seed, c, shape, leafletsPerTwig, variants);
              },
              py::arg("size") = 256u, py::arg("seed") = 1337u,
              py::arg("base_color") = std::vector<float>{0.26f, 0.45f, 0.14f},
              py::arg("shape") = LeafShape::Ovate, py::arg("leaflets_per_twig") = 8,
              py::arg("variants") = 2,
              "RGBA leaf-sprig alpha-cutout DataTexture: a branchlet of small leaflets "
              "with the given blade outline. `variants` is the atlas grid side and must "
              "match TreeParams.leaf_atlas_cells. Use mat.alpha_test = 0.18: with a higher one a distant "
              "crown loses its leaves.");

        m.def("make_needle_frond_texture",
              [](unsigned int size, unsigned int seed, const std::vector<float>& color,
                 int variants) -> std::shared_ptr<Texture> {
                  std::array<float, 3> c = {color.size() > 0 ? color[0] : 0.11f,
                                            color.size() > 1 ? color[1] : 0.29f,
                                            color.size() > 2 ? color[2] : 0.10f};
                  py::gil_scoped_release release;
                  return makeNeedleFrondTexture(size, seed, c, variants);
              },
              py::arg("size") = 256u, py::arg("seed") = 1337u,
              py::arg("base_color") = std::vector<float>{0.11f, 0.29f, 0.10f},
              py::arg("variants") = 2,
              "RGBA conifer needle-frond alpha-cutout DataTexture. Pair with LeafStyle.Frond "
              "+ BranchingMode.Whorl. `variants` is the atlas grid side and must match "
              "TreeParams.leaf_atlas_cells. Use mat.alpha_test = 0.18: with a higher one a distant "
              "crown loses its needles.");

        m.def("make_bark_textures",
              [](unsigned int size, unsigned int seed, const std::vector<float>& color,
                 BarkStyle style) -> py::tuple {
                  std::array<float, 3> c = {color.size() > 0 ? color[0] : 0.34f,
                                            color.size() > 1 ? color[1] : 0.24f,
                                            color.size() > 2 ? color[2] : 0.16f};
                  std::shared_ptr<DataTexture> alb, nrm;
                  {
                      py::gil_scoped_release release;
                      std::tie(alb, nrm) = makeBarkTextures(size, seed, c, style);
                  }// GIL reacquired before constructing Python objects
                  std::shared_ptr<Texture> a = alb, n = nrm;
                  return py::make_tuple(a, n);
              },
              py::arg("size") = 512u, py::arg("seed") = 1337u,
              py::arg("base_color") = std::vector<float>{0.34f, 0.24f, 0.16f},
              py::arg("style") = BarkStyle::Furrowed,
              "Returns (albedo, normal) tiling bark Textures. `style` selects furrowed "
              "(oak), plated (conifer) or papery-with-lenticels (birch).");

        m.def("make_flower_texture",
              [](unsigned int size, unsigned int seed) -> std::shared_ptr<Texture> {
                  py::gil_scoped_release release;
                  return makeFlowerTexture(size, seed);
              },
              py::arg("size") = 128u, py::arg("seed") = 1337u,
              "RGBA wildflower alpha-cutout Texture. seed % 5 selects petal colour.");

        // ── Wild plants ──────────────────────────────────────────────────
        py::enum_<WildPlant>(m, "WildPlant")
                .value("Heather", WildPlant::Heather, "Ling in bloom: a dome of sprigs, 0.3 m.")
                .value("Fireweed", WildPlant::Fireweed, "Tall leafy stems under magenta spikes, to 1.4 m.")
                .value("Moss", WildPlant::Moss, "A cushion of small shoots, a few centimetres.")
                .value("Bracken", WildPlant::Bracken, "Arching fronds, to 1 m.")
                .value("Nettle", WildPlant::Nettle, "Upright stems with pairs of toothed leaves, to 1 m.")
                .value("CowParsley", WildPlant::CowParsley, "White umbels over ferny leaves, to 1.1 m.")
                .value("MeadowGrass", WildPlant::MeadowGrass, "Tall grass in ear, to 0.9 m.")
                .value("HairGrass", WildPlant::HairGrass, "Fine tufts under open panicles, 0.5 m.")
                .value("CottonGrass", WildPlant::CottonGrass, "White fluff on thin stems, 0.45 m.")
                .value("SedgeTussock", WildPlant::SedgeTussock, "A dense mound of arching blades, green over straw.")
                .value("Buttercup", WildPlant::Buttercup)
                .value("Daisy", WildPlant::Daisy, "The oxeye daisy, 0.45 m.")
                .value("Clover", WildPlant::Clover, "Red clover, 0.2 m.")
                .value("Cranesbill", WildPlant::Cranesbill, "The wood cranesbill, 0.45 m.")
                .value("Grass", WildPlant::Grass, "Plain grass: a patch of turf half a metre wide, 0.2 m.")
                .value("Bilberry", WildPlant::Bilberry, "A low bush of oval leaves, blue berries under them, 0.35 m.")
                .value("WoodFern", WildPlant::WoodFern, "The lady fern: a shuttlecock of finely cut fronds, 0.7 m.")
                .value("WoodSorrel", WildPlant::WoodSorrel, "A carpet of heart-shaped leaves in threes, 0.08 m.")
                .value("FeatherMoss", WildPlant::FeatherMoss, "A piece of the ragged carpet under spruces, 0.04 m: its shoots run into the next piece's.");
        m.attr("WILD_PLANT_LEVELS") = kWildPlantLevels;
        m.def("make_wild_plant", &makeWildPlant, py::arg("plant"), py::arg("seed"), py::arg("level") = 0,
              "A wild plant, its foot at the origin, the colours in the vertices: make a few and instance them with "
              "make_wild_plant_material(plant). level goes from 0, close up, to WILD_PLANT_LEVELS - 1, a few dozen triangles for "
              "far off: the same plant for the same seed, so one can take the other's place (GroundCover fades between them "
              "at the distances of wild_plant_distances()).");
        m.def("make_wild_plant_stand", &makeWildPlantStand, py::arg("plant"), py::arg("seed"), py::arg("plants"), py::arg("radius"),
              py::arg("level") = kWildPlantLevels - 1,
              "``plants`` of make_wild_plant() within ``radius`` metres of the origin, as one mesh, so that a wide field takes "
              "far fewer instances. Its plants are its own and none of the single ones: use it where a field is stands from the "
              "camera on, or begins too far off for one plant to be told from the next. Where stands take over from single "
              "plants, other plants in other places would show there. Merge the single ones instead, a tile of the ground at a "
              "time: make_wild_plant(plant, seed, WILD_PLANT_LEVELS - 1) for each, with its own seed, put in its place by "
              "BufferGeometry.apply_matrix4() and all joined by merge_buffer_geometries(). Give ground_cover.placements() the "
              "ground's slope and a stand lies along it. Let it cast shadows like the levels before it, or the field turns "
              "lighter where it begins. Turf (WildPlant.Grass) closes only when it is planted evenly, the patches and the "
              "stands each one to a cell of a grid, moved about in it.");
        m.def("wild_plant_flowers",
              [](WildPlant plant, int seed) {
                  std::vector<std::pair<Vector3, Vector3>> out;
                  for (const auto& f : wildPlantFlowers(plant, seed)) out.emplace_back(f.position, f.normal);
                  return out;
              },
              py::arg("plant"), py::arg("seed"),
              "Where the open flowers of make_wild_plant(plant, seed) are, as (position, up) in the plant's own frame: the meadow's "
              "plants and fireweed have them.");
        m.def("wild_plant_distances", &wildPlantDistances, py::arg("plant"),
              "Where levels 1, 2 and 3 take over, in metres, in a picture 1080 pixels and 50 degrees high.");
        m.def("make_wild_plant_material",
              [](WildPlant plant) { return material_to_py(makeWildPlantMaterial(plant)); }, py::arg("plant"),
              "What this plant of make_wild_plant(), or a stand of it, is drawn with. A broad leaf is one sheet and shown from both "
              "sides; a blade of grass has two faces of its own. With another plant's material, leaves can be missing from below.");

        // ── threepp/ground_cover.py ──────────────────────────────────────
        m.def("_ground_cover_fades",
              [](const py::array_t<float, py::array::c_style>& pos, const py::array_t<std::int64_t, py::array::c_style>& item,
                 py::array_t<std::uint8_t, py::array::c_style> shown, const py::array_t<std::int64_t, py::array::c_style>& first,
                 const py::array_t<float, py::array::c_style>& lines, const py::array_t<float, py::array::c_style>& points, int steps) {
                  const auto rows = item.size(), populations = lines.ndim() == 2 ? lines.shape(0) : 0;
                  if (pos.size() != 3 * rows || shown.size() != rows || first.size() != populations + 1 || lines.size() != 5 * populations ||
                      points.size() % 3 != 0 || first.at(0) != 0 || first.at(populations) != rows) throw py::value_error("the arrays do not match");
                  const float *p = pos.data(), *l = lines.data(), *eyes = points.data();
                  const std::int64_t *held = item.data(), *from = first.data();
                  std::uint8_t* code = shown.mutable_data();
                  const auto viewpoints = points.size() / 3;
                  std::vector<std::int64_t> changed;
                  {
                      py::gil_scoped_release release;
                      const auto full = static_cast<float>(steps);
                      for (py::ssize_t k = 0; k < populations; ++k, l += 5) {
                          for (std::int64_t i = from[k]; i < from[k + 1]; ++i) {
                              std::uint8_t now = 64;// the side that comes in, nothing of it yet: no plant, or one nearer than the level
                              if (held[i] >= 0) {
                                  float d = std::numeric_limits<float>::max();
                                  for (py::ssize_t e = 0; e < viewpoints; ++e) {
                                      const float x = p[3 * i] - eyes[3 * e], y = p[3 * i + 1] - eyes[3 * e + 1], z = p[3 * i + 2] - eyes[3 * e + 2];
                                      d = std::min(d, x * x + y * y + z * z);
                                  }
                                  d = std::sqrt(d);
                                  if (d <= l[4]) {// farther off it is not there at all
                                      // What the level before still draws here, rounded as it rounds it: the two make one picture.
                                      const auto before = static_cast<int>(std::nearbyint(std::clamp((l[2] - d) * l[3], 0.f, full)));
                                      const int own = before > 0 ? steps - before : static_cast<int>(std::nearbyint(std::clamp((l[0] - d) * l[1], 0.f, full)));
                                      now = static_cast<std::uint8_t>(own + (before > 0 ? 64 : 0));
                                  }
                              }
                              if (now != code[i]) {
                                  code[i] = now;
                                  changed.push_back(i);
                              }
                          }
                      }
                  }
                  return py::array_t<std::int64_t>(static_cast<py::ssize_t>(changed.size()), changed.data());
              },
              py::arg("pos").noconvert(), py::arg("item").noconvert(), py::arg("shown").noconvert(), py::arg("first").noconvert(),
              py::arg("lines").noconvert(), py::arg("points").noconvert(), py::arg("steps"),
              "GroundCover's: sets what each row shows and returns the rows that changed.");
    }

}// namespace threepp_py
