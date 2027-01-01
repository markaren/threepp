#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/editor/TreeConfig.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/math/Rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    TreeParams species(int preset, unsigned int seed = 1337u) {
        TreeParams p;
        applyPreset(preset, p);
        p.seed = seed;
        return p;
    }

    size_t triangles(const BufferGeometry& g) { return static_cast<size_t>(g.getIndex()->count()) / 3; }

    // Finite vertices, and no index past the last of them.
    void requireSound(const BufferGeometry& g) {
        REQUIRE(g.getIndex() != nullptr);
        const auto* position = g.getAttribute<float>("position");
        REQUIRE(position != nullptr);
        for (const char* name : {"position", "normal", "uv"}) {
            if (!g.hasAttribute(name)) {
                REQUIRE(std::string(name) == "uv");// needles have no map
                continue;
            }
            const auto& values = g.getAttribute<float>(name)->array();
            REQUIRE(std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }));
        }
        const auto& index = g.getIndex()->array();
        REQUIRE(static_cast<int>(*std::max_element(index.begin(), index.end())) < position->count());
    }

    // The trees a stand draws, by where each stands, with the levels that draw it. Its wood and its foliage are on the same rows.
    std::map<std::array<float, 3>, std::vector<size_t>> standing(const Stand& stand) {
        std::map<std::array<float, 3>, std::vector<size_t>> out;
        const auto& field = *stand.field();
        size_t next = 0;
        const InstancedMesh* wood = nullptr;
        for (const auto* child : field.children) {
            const auto* mesh = child->as<InstancedMesh>();
            const auto& rows = mesh->instanceMatrix()->array();
            if (next < field.meshes().size() && field.meshes()[next].get() == mesh) {
                wood = mesh;
                for (size_t k = 0; k < mesh->count(); ++k) {
                    if (mesh->visible && rows[16 * k] > 1e-3f) out[{rows[16 * k + 12], rows[16 * k + 13], rows[16 * k + 14]}].push_back(next);
                }
                ++next;
            } else {
                REQUIRE(rows == wood->instanceMatrix()->array());
            }
        }
        return out;
    }

}// namespace

TEST_CASE("every species grows a sound tree, the same one every time", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        TreeGenerator a(p.seed), b(p.seed);
        a.buildSkeleton(p);
        b.buildSkeleton(p);
        const auto trunk = a.makeTrunkGeometry(p), leaves = a.makeLeafGeometry(p);
        requireSound(*trunk);
        requireSound(*leaves);
        REQUIRE(trunk->getAttribute<float>("position")->array() == b.makeTrunkGeometry(p)->getAttribute<float>("position")->array());
        REQUIRE(leaves->getAttribute<float>("position")->array() == b.makeLeafGeometry(p)->getAttribute<float>("position")->array());

        TreeGenerator c(7u);
        c.buildSkeleton(species(preset, 7u));
        REQUIRE(c.makeTrunkGeometry(species(preset, 7u))->getAttribute<float>("position")->array() !=
                trunk->getAttribute<float>("position")->array());
    }
}

TEST_CASE("branches thin toward the tips and never carry a thicker one", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        TreeGenerator g(p.seed);
        g.buildSkeleton(p);
        for (const auto& n : g.nodes()) {
            if (n.terminal && !n.dead) REQUIRE(n.radius <= p.minBranchRadius * 1.001f);// a dead limb has broken off
            if (n.parent >= 0) REQUIRE(n.radius <= g.nodes()[static_cast<size_t>(n.parent)].radius * 1.001f);
        }
    }
}

TEST_CASE("the trunk runs to its tip however thin the branches left out", "[vegetation]") {
    const auto top = [](const std::shared_ptr<BufferGeometry>& g) {
        g->computeBoundingBox();
        return g->boundingBox->max().y;
    };
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        TreeGenerator g(p.seed);
        g.buildSkeleton(p);
        // Nothing but the trunk, and the trunk with the thickest limbs: a far level's.
        const float alone = top(g.makeTrunkGeometry(p, TreeDetail{1e6f}));
        const float distant = top(g.makeTrunkGeometry(p, TreeDetail{p.trunkRadius * 0.45f, 1.f, 0.2f, 0.35f}));
        const float full = top(g.makeTrunkGeometry(p));
        CAPTURE(preset, alone, distant, full);
        REQUIRE(distant >= alone - 0.05f * full);
        REQUIRE(alone > 0.5f * full);
        // A conifer has one leader, the top of the tree.
        if (preset == 1 || preset == 4) REQUIRE(distant > 0.95f * full);
    }
}

TEST_CASE("the levels of a tree are cheaper forms of the same tree", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const auto p = species(preset);
        const auto levels = buildTreeLevels(p, makeTreeSkin(p));
        REQUIRE(levels.size() == 4);
        REQUIRE(levels[0].distance == 0.f);
        REQUIRE(levels[1].distance > 0.f);
        REQUIRE(levels[2].distance > levels[1].distance);
        REQUIRE(levels[3].distance > levels[2].distance);
        // A birch, a spruce, a pine and a bush never have a picture.
        const bool geometry = foliageIsGeometry(p);
        for (size_t i = 0; i < levels.size(); ++i) {
            const auto& l = levels[i];
            requireSound(*l.trunk);
            requireSound(*l.foliage);
            if (geometry) {
                REQUIRE(!l.foliageMaterial->map);
                REQUIRE(l.foliageMaterial->alphaTest == 0.f);
            } else {
                REQUIRE(l.foliageMaterial->map);
            }
        }
        REQUIRE(triangles(*levels[1].foliage) < triangles(*levels[0].foliage) / 2);
        if (geometry) {
            REQUIRE(levels[2].triangles() < 20000);
            REQUIRE(levels[3].triangles() < levels[2].triangles() / 2);
        } else {
            // Roots show from there too, and have an allowance of their own.
            REQUIRE(levels[2].triangles() < (p.surfaceRoots > 0 ? 850 : 600));
            REQUIRE(levels[3].triangles() < levels[2].triangles() / 2);
        }

        // Each stands where the full one stands. The far level is cut into a few
        // large cards, whose empty corners reach farther out than the leaves.
        Box3 full = *levels[0].foliage->boundingBox;
        REQUIRE(full.min().y > -0.1f);// no leaves under the ground
        for (size_t i = 1; i < levels.size(); ++i) {
            const Box3& box = *levels[i].foliage->boundingBox;
            const float slack = (i == 3 ? 0.25f : 0.15f) * full.max().y;
            REQUIRE(box.min().distanceTo(full.min()) < slack);
            REQUIRE(box.max().distanceTo(full.max()) < slack);
        }
    }
}

TEST_CASE("a spruce's needles are geometry, and its thinner meshes are the same crown", "[vegetation]") {
    const auto p = species(1);
    REQUIRE(p.leafStyle == LeafStyle::Needle);
    REQUIRE(makeFoliageTexture(p) == nullptr);
    REQUIRE(foliageAlphaTest(p) == 0.f);

    TreeGenerator g(p.seed);
    g.buildSkeleton(p);
    const auto full = g.makeLeafGeometry(p);
    const auto reduced = g.makeLeafGeometry(p, TreeLodOptions{}.reduced);// the cores, and a share of the shoots
    const auto stand = g.makeLeafGeometry(p, standDetail(p));             // a sliver a twig
    for (const auto& mesh : {full, reduced, stand}) {
        requireSound(*mesh);
        REQUIRE(!mesh->hasAttribute("uv"));
        REQUIRE(mesh->hasAttribute("color"));// the needles' whole colour
    }
    REQUIRE(triangles(*full) > 200000);
    REQUIRE(triangles(*reduced) < triangles(*full) / 5);
    REQUIRE(triangles(*stand) < 20000);
    for (const auto& mesh : {reduced, stand}) {
        REQUIRE(mesh->boundingBox->min().distanceTo(full->boundingBox->min()) < 0.3f);
        REQUIRE(mesh->boundingBox->max().distanceTo(full->boundingBox->max()) < 0.3f);
    }

    // A shoot leaves its twig between two of the twig's nodes, and its wood is
    // inside its needles: none of it in the mesh.
    size_t shoots = 0;
    for (const auto& n : g.nodes()) {
        if (n.order < 3) continue;
        ++shoots;
        REQUIRE(n.sheathed);
        REQUIRE(n.along < 1.f);
    }
    REQUIRE(shoots > 5000);
    TreeParams rootless = p;
    rootless.surfaceRoots = 0;
    REQUIRE(triangles(*g.makeTrunkGeometry(rootless)) < 40000);
}

TEST_CASE("far off an old spruce costs what a young one does", "[vegetation]") {
    auto p = species(1);
    const auto young = buildTreeLevels(p, makeTreeSkin(p));
    p.crownHeight *= 2.f;
    p.crownRadiusX *= 1.6f;
    p.crownRadiusZ *= 1.6f;
    p.trunkRadius *= 2.f;
    p.shootSpacing *= 2.f;// its near mesh is not what is asked about
    p.needleDensity *= 0.25f;
    const auto old = buildTreeLevels(p, makeTreeSkin(p));
    for (const size_t i : {2, 3}) {
        CAPTURE(i, young[i].triangles(), old[i].triangles());
        REQUIRE(triangles(*old[i].foliage) < triangles(*young[i].foliage) * 2);
        // and stands as tall as it does near by
        REQUIRE(old[i].foliage->boundingBox->max().y > 0.97f * old[0].foliage->boundingBox->max().y);
    }
}

TEST_CASE("a birch's leaves are geometry, and far off an old tree costs what a young one does", "[vegetation]") {
    auto p = species(2);
    REQUIRE(p.leafStyle == LeafStyle::Leaf);
    REQUIRE(makeFoliageTexture(p) == nullptr);
    REQUIRE(foliageAlphaTest(p) == 0.f);

    TreeGenerator g(p.seed);
    g.buildSkeleton(p);
    const auto full = g.makeLeafGeometry(p);
    REQUIRE(!full->hasAttribute("uv"));
    REQUIRE(full->hasAttribute("color"));
    REQUIRE(triangles(*full) % TreeGenerator::leafTriangles(p.leafShape) == 0);
    REQUIRE(triangles(*full) > 200000);

    // A leaf hangs by its stalk, whose root is on wood that has leaves.
    const auto& at = full->getAttribute<float>("position")->array();
    const size_t stride = at.size() / 3 / (triangles(*full) / TreeGenerator::leafTriangles(p.leafShape));
    const auto nearest = [&](const Vector3& q) {
        float best = 1e9f;
        Vector3 along, off;
        for (const auto& n : g.nodes()) {
            if (n.parent < 0) continue;
            const auto& from = g.nodes()[static_cast<size_t>(n.parent)].position;
            along.subVectors(n.position, from);
            off.subVectors(q, from);
            off.addScaledVector(along, -std::clamp(off.dot(along) / std::max(along.lengthSq(), 1e-9f), 0.f, 1.f));
            best = std::min(best, off.length());
        }
        return best;
    };
    for (size_t leaf = 0; leaf < at.size() / 3 / stride; leaf += 997) {
        const size_t v = (leaf * stride + stride - 1) * 3;
        REQUIRE(nearest({at[v], at[v + 1], at[v + 2]}) < 0.003f);
    }

    const auto young = buildTreeLevels(p, makeTreeSkin(p));
    p.trunkHeight = 4.4f;
    p.crownHeight = 16.8f;
    p.crownRadiusX = p.crownRadiusZ = 4.3f;
    p.trunkRadius = 0.21f;
    p.attractorCount = 5200;
    p.crownClumps = 120;
    p.maxIterations = 420;
    const auto old = buildTreeLevels(p, makeTreeSkin(p));
    REQUIRE(old[0].triangles() > 2 * young[0].triangles());
    for (size_t i : {2, 3}) {
        REQUIRE(old[i].distance > 1.4f * young[i].distance);
        REQUIRE(old[i].triangles() < young[i].triangles() * 5 / 4);
    }
}

TEST_CASE("a pine keeps thin needles at every distance", "[vegetation]") {
    auto p = species(4);
    REQUIRE(foliageIsSlivers(p));
    REQUIRE(!foliageIsSlivers(species(1)));
    const auto young = buildTreeLevels(p, makeTreeSkin(p));

    // Wide pieces read as the leaves of a maple: none is much over a pixel and a
    // half where its level takes over (a view of 50 degrees, 1080 pixels high).
    for (size_t i = 1; i < young.size(); ++i) {
        const auto& mesh = *young[i].foliage;
        REQUIRE(!mesh.hasAttribute("uv"));
        const auto& at = mesh.getAttribute<float>("position")->array();
        double width = 0., length = 0.;
        size_t slivers = 0;
        for (size_t v = 0; v + 8 < at.size(); v += 9) {// the two corners of its foot, and its tip
            const Vector3 a{at[v], at[v + 1], at[v + 2]}, b{at[v + 3], at[v + 4], at[v + 5]}, tip{at[v + 6], at[v + 7], at[v + 8]};
            width += a.distanceTo(b);
            length += Vector3().addVectors(a, b).multiplyScalar(0.5f).distanceTo(tip);
            ++slivers;
        }
        REQUIRE(slivers == triangles(mesh));
        const double pixel = young[i].distance / 1158.;
        REQUIRE(width / static_cast<double>(slivers) < 1.9 * pixel);
        REQUIRE(length > 3. * width);
    }

    // A larger pine has more needles, and far off no more slivers.
    p.crownHeight *= 1.5f;
    p.crownRadiusX = p.crownRadiusZ = 1.4f * p.crownRadiusX;
    p.attractorCount *= 2;
    p.maxIterations = 420;
    const auto old = buildTreeLevels(p, makeTreeSkin(p));
    REQUIRE(old[0].triangles() > young[0].triangles() * 3 / 2);
    for (size_t i : {2, 3}) {
        REQUIRE(old[i].distance > 1.2f * young[i].distance);
        REQUIRE(old[i].triangles() < young[i].triangles() * 5 / 4);
    }
}

// One seed tells little: a slip that hits one branch in ten thousand still costs
// that tree its whole mesh, since a geometry with a NaN in it is not drawn.
TEST_CASE("no seed grows a branch without a finite radius and position", "[vegetation]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        const unsigned int seeds = preset == 1 ? 200u : 12u;// the spruce's builder sets its own radii
        for (unsigned int seed = 1u; seed <= seeds; ++seed) {
            const auto p = species(preset, seed);
            TreeGenerator g(seed);
            g.buildSkeleton(p);
            const bool sound = std::all_of(g.nodes().begin(), g.nodes().end(), [](const auto& n) {
                return std::isfinite(n.radius) && std::isfinite(n.position.x) && std::isfinite(n.position.y) && std::isfinite(n.position.z);
            });
            CAPTURE(preset, seed);
            REQUIRE(sound);
        }
    }
}

TEST_CASE("a stand can take its distances to the crown and not the foot", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const std::vector<TreeLevel> levels{{box, box, material, material, 0.f}, {box, box, material, material, 15.f}};
    const Matrix4 place = Matrix4().makeScale(2.f, 2.f, 2.f).setPosition(Vector3(5.f, 3.f, 5.f));
    const auto stand = makeStand(levels, {place}, 10.f, Vector3(0.f, 9.f, 0.f));

    // Beside the crown, eighteen metres over the foot: the near level.
    PerspectiveCamera camera;
    camera.position.set(9.f, 21.f, 5.f);
    camera.updateMatrixWorld();
    stand->updateMatrixWorld(true);
    stand->update(camera);
    const auto drawn = standing(*stand);
    REQUIRE(drawn.size() == 1);
    CHECK(drawn.begin()->second == std::vector<size_t>{0});
    // The tree itself stands where it was placed.
    CHECK(drawn.begin()->first == std::array<float, 3>{5.f, 3.f, 5.f});

    // As far from the crown as that is from the foot: the far one.
    camera.position.set(5.f, 40.f, 5.f);
    camera.updateMatrixWorld();
    stand->update(camera);
    CHECK(standing(*stand).begin()->second == std::vector<size_t>{1});
}

TEST_CASE("a stand draws every tree once, at the level its cell's distance asks for", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const std::vector<TreeLevel> levels{{box, box, material, material, 0.f}, {box, box, material, material, 30.f}, {box, box, material, material, 80.f}};
    std::vector<Matrix4> places;
    math::Rng rng(4u);
    for (int i = 0; i < 900; ++i) places.push_back(Matrix4().makeTranslation(rng.nextFloat(-200.f, 200.f), rng.nextFloat(0.f, 9.f), rng.nextFloat(-200.f, 200.f)));
    constexpr float cell = 20.f;
    const auto stand = makeStand(levels, places, cell);

    // The middle of the trees of each cell.
    std::map<std::pair<int, int>, std::vector<Vector3>> cells;
    const auto cellOf = [&](float x, float z) { return std::pair{static_cast<int>(std::floor(x / cell)), static_cast<int>(std::floor(z / cell))}; };
    for (const auto& m : places) cells[cellOf(m.elements[12], m.elements[14])].emplace_back(m.elements[12], m.elements[13], m.elements[14]);
    std::map<std::pair<int, int>, Vector3> middles;
    for (const auto& [key, feet] : cells) {
        Vector3 sum;
        for (const auto& p : feet) sum.add(p);
        middles[key] = sum / static_cast<float>(feet.size());
    }

    PerspectiveCamera camera;
    stand->updateMatrixWorld(true);
    for (int step = 0; step < 150; ++step) {
        // A walk, then leaps.
        if (step < 100) camera.position.set(-90.f + 1.7f * static_cast<float>(step), 3.f, 11.f);
        else camera.position.set(rng.nextFloat(-200.f, 200.f), 3.f, rng.nextFloat(-200.f, 200.f));
        camera.updateMatrixWorld();
        stand->update(camera);
        const auto drawn = standing(*stand);
        REQUIRE(drawn.size() == places.size());
        bool once = true, right = true;
        for (const auto& [at, at_] : drawn) {
            once = once && at_.size() == 1;
            const float d = middles.at(cellOf(at[0], at[2])).distanceTo(camera.position);
            // The nearest and the farthest level it may be at: between them it keeps the one it has.
            size_t nearest = 0, farthest = 0;
            for (size_t l = 1; l < levels.size(); ++l) {
                if (d > 1.02f * levels[l].distance + 0.4f) nearest = l;
                if (d > (1.f - kLodHysteresis) * levels[l].distance - 0.4f) farthest = l;
            }
            right = right && at_.front() >= nearest && at_.front() <= farthest;
        }
        INFO("step " << step);
        REQUIRE(once);
        REQUIRE(right);
    }
}

TEST_CASE("a stand is as few objects for a wood as for a few trees", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const std::vector<TreeLevel> levels{{box, box, material, material, 0.f}, {box, box, material, material, 30.f}, {box, box, material, material, 80.f}};
    for (const int side : {2, 60}) {
        std::vector<Matrix4> places;
        for (int i = 0; i < side * side; ++i) places.push_back(Matrix4().makeTranslation(7.f * static_cast<float>(i % side), 0.f, 7.f * static_cast<float>(i / side)));
        int objects = 0;
        makeStand(levels, places, 20.f)->traverse([&](Object3D&) { ++objects; });
        CHECK(objects == 8);// the stand, its field, and wood and foliage of three levels
    }
}

TEST_CASE("a stand can be planted anew and cloned, and stands under what it is added to", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const std::vector<TreeLevel> levels{{box, box, material, material, 0.f}, {box, nullptr, material, nullptr, 30.f}};
    const auto stand = makeStand(levels, {Matrix4(), Matrix4().makeTranslation(50.f, 0.f, 0.f), Matrix4().makeTranslation(0.f, 0.f, 90.f)});
    // Before anybody has looked at it all of it is there, in the farthest form.
    for (const auto& [at, at_] : standing(*stand)) CHECK(at_ == std::vector<size_t>{1});
    CHECK(standing(*stand).size() == 3);
    stand->traverseType<InstancedMesh>([](InstancedMesh& mesh) { mesh.castShadow = false; });

    auto fewer = stand->places();
    fewer.pop_back();
    stand->plant(fewer);
    CHECK(standing(*stand).size() == 2);
    const auto twin = stand->clone();
    REQUIRE(twin->as<Stand>() != nullptr);
    CHECK(twin->children.size() == 1);
    CHECK(standing(*twin->as<Stand>()).size() == 2);
    twin->traverseType<InstancedMesh>([](InstancedMesh& mesh) { CHECK_FALSE(mesh.castShadow); });
    stand->plant({});
    CHECK(stand->field() == nullptr);

    // At half the size and ten metres off: thirty metres are metres of the world.
    const auto parent = Group::create();
    parent->position.x = 10.f;
    parent->scale.set(0.5f, 0.5f, 0.5f);
    parent->add(twin);
    parent->updateMatrixWorld(true);
    PerspectiveCamera camera;
    const auto levelsFrom = [&](float x) {
        camera.position.set(x, 0.f, 0.f);
        camera.updateMatrixWorld();
        twin->as<Stand>()->update(camera);
        // It is drawn in the same frame, so it is where it belongs, new meshes or not.
        twin->traverseType<InstancedMesh>([&](InstancedMesh& mesh) { CHECK(mesh.matrixWorld->elements == twin->matrixWorld->elements); });
        const auto drawn = standing(*twin->as<Stand>());
        return std::pair{drawn.at({0.f, 0.f, 0.f}).front(), drawn.at({50.f, 0.f, 0.f}).front()};// at 10 and at 35 m
    };
    CHECK(levelsFrom(15.f) == std::pair<size_t, size_t>{0, 0});
    CHECK(levelsFrom(-15.f) == std::pair<size_t, size_t>{0, 1});
    CHECK(levelsFrom(60.f) == std::pair<size_t, size_t>{1, 0});
    // Through a lens that brings it four times nearer.
    camera.zoom = 4.f;
    CHECK(levelsFrom(60.f) == std::pair<size_t, size_t>{0, 0});
    // Zooming out and in again is no reason for new meshes.
    const auto field = twin->as<Stand>()->field();
    for (const float zoom : {3.f, 1.f, 0.2f, 1.f, 5.f}) {
        camera.zoom = zoom;
        levelsFrom(60.f);
    }
    CHECK(twin->as<Stand>()->field() == field);
    camera.zoom = 1.f;
    CHECK(levelsFrom(60.f) == std::pair<size_t, size_t>{1, 0});
}

TEST_CASE("the colors of a stand stay with their places", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const std::vector<TreeLevel> levels{{box, nullptr, material, nullptr, 0.f}, {box, nullptr, material, nullptr, 30.f}};
    std::vector<Matrix4> places;
    std::vector<Color> colors;
    for (int i = 0; i < 300; ++i) {
        places.push_back(Matrix4().makeTranslation(static_cast<float>(i), 0.f, 0.f));
        colors.emplace_back(static_cast<float>(i) / 300.f, 0.5f, 1.f);
    }
    const auto right = [](const Stand& stand, std::size_t all) {
        std::size_t seen = 0;
        for (const auto& mesh : stand.field()->meshes()) {
            REQUIRE(mesh->instanceColor() != nullptr);
            const auto& rows = mesh->instanceMatrix()->array();
            Color c;
            for (std::size_t k = 0; k < mesh->count(); ++k) {
                if (rows[16 * k] < 1e-3f) continue;
                mesh->getColorAt(k, c);
                CHECK(std::abs(c.r - rows[16 * k + 12] / 300.f) < 1e-5f);
                ++seen;
            }
        }
        CHECK(seen == all);
    };
    const auto stand = makeStand(levels, places, 10.f, {}, colors);
    PerspectiveCamera camera;
    for (const float x : {0.f, 90.f, 250.f, 20.f}) {
        camera.position.set(x, 0.f, 0.f);
        camera.updateMatrixWorld();
        stand->update(camera);
        right(*stand, 300);
    }
    const auto twin = stand->clone();
    right(*twin->as<Stand>(), 300);
    CHECK_THROWS_AS(makeStand(levels, places, 10.f, {}, {Color(1.f, 0.f, 0.f)}), std::invalid_argument);
    stand->plant({places[7], places[9]}, {colors[7], colors[9]});
    right(*stand, 2);
    stand->plant({places[7]});
    CHECK(stand->colors().empty());
}

TEST_CASE("a tree does not flip back and forth on a switching distance", "[vegetation]") {
    const auto material = MeshStandardMaterial::create();
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto tree = makeTree({{box, box, material, material, 0.f}, {box, box, material, material, 50.f}});
    tree->updateMatrixWorld(true);

    PerspectiveCamera camera;
    const auto levelAt = [&](float distance) {
        camera.position.set(distance, 0.f, 0.f);
        camera.updateMatrixWorld();
        tree->update(camera);
        return tree->getCurrentLevel();
    };
    REQUIRE(levelAt(10.f) == 0);
    REQUIRE(levelAt(49.f) == 0);
    REQUIRE(levelAt(51.f) == 1);
    REQUIRE(levelAt(48.f) == 1);// the far form holds down to 47.5 m
    REQUIRE(levelAt(47.f) == 0);
    REQUIRE(levelAt(49.f) == 0);
}

TEST_CASE("a tree's roots run out over the ground and end in it", "[vegetation]") {
    const int preset = GENERATE(0, 1, 2, 3, 4);// not the bushes
    for (const unsigned int seed : {3u, 5u, 8u, 1337u}) {
        CAPTURE(preset, seed);
        const auto p = species(preset, seed);
        REQUIRE(p.surfaceRoots > 0);
        TreeParams plain = p;
        plain.surfaceRoots = 0;
        TreeGenerator g(seed);
        g.buildSkeleton(p);
        const auto leaves = g.makeLeafGeometry(p);
        // The crown does not depend on them.
        REQUIRE(leaves->getAttribute<float>("position")->array() == g.makeLeafGeometry(plain)->getAttribute<float>("position")->array());

        // How far out the longest ridge of the trunk can end; from there on they lie on the ground.
        const float ridges = (1.f + 1.8f * (0.35f + p.rootFlareAsym) * p.rootGirth / 0.3f) * p.trunkRadius;
        size_t before = std::numeric_limits<size_t>::max();
        for (const float roundness : {1.f, 0.6f, 0.45f, 0.2f}) {
            const TreeDetail detail{p.trunkRadius * 0.45f, 1.f, roundness, 0.35f};
            const auto wood = g.makeTrunkGeometry(p, detail);
            const auto& at = wood->getAttribute<float>("position")->array();
            const auto& normal = wood->getAttribute<float>("normal")->array();
            float reach = 0.f, highest = 0.f, lowest = 0.f;
            for (size_t i = 0; i < at.size(); i += 3) {
                REQUIRE(std::isfinite(at[i] + at[i + 1] + at[i + 2] + normal[i] + normal[i + 1] + normal[i + 2]));
                if (at[i + 1] > 1.5f * p.trunkRadius) continue;
                const float out = std::hypot(at[i], at[i + 2]);
                if (at[i + 1] > 0.f) reach = std::max(reach, out);
                if (out > ridges) highest = std::max(highest, at[i + 1]);
                lowest = std::min(lowest, at[i + 1]);
            }
            if (roundness >= 0.3f) REQUIRE(reach > 0.62f * p.rootReach * p.trunkRadius);
            REQUIRE(reach < 1.78f * p.rootReach * p.trunkRadius);
            REQUIRE(highest < 0.6f * p.trunkRadius);
            REQUIRE(lowest < -0.4f * p.trunkRadius);
            // Cheaper with every step, and never a second tree's worth.
            const size_t roots = triangles(*wood) - triangles(*g.makeTrunkGeometry(plain, detail));
            REQUIRE(roots < before);
            if (roundness == 1.f) REQUIRE(roots < 13000);
            before = roots;
        }
        REQUIRE(before < 200);
    }
}

TEST_CASE("a trunk spreads into its roots", "[vegetation]") {
    const int preset = GENERATE(0, 1, 2, 3, 4);
    for (const unsigned int seed : {1337u, 3u, 8u}) {
        TreeParams p;
        applyPreset(preset, p);
        p.seed = seed;
        TreeGenerator g(p.seed);
        g.buildSkeleton(p);
        CAPTURE(preset, seed);
        // How wide it is over a stretch of height, in trunk radii.
        const auto width = [&](const TreeParams& params, float from, float to) {
            const auto wood = g.makeTrunkGeometry(params);
            const auto& at = wood->getAttribute<float>("position")->array();
            float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
            for (size_t i = 0; i < at.size(); i += 3) {
                if (at[i + 1] < from * p.trunkRadius || at[i + 1] > to * p.trunkRadius) continue;
                if (std::hypot(at[i], at[i + 2]) > 4.f * p.trunkRadius) continue;// a bough that hangs down
                x0 = std::min(x0, at[i]), x1 = std::max(x1, at[i]);
                z0 = std::min(z0, at[i + 2]), z1 = std::max(z1, at[i + 2]);
            }
            return 0.5f * (x1 - x0 + z1 - z0) / p.trunkRadius;
        };
        CHECK(width(p, 0.7f, 1.3f) > 2.8f);// 2 is a plain cylinder
        TreeParams higher = p;
        higher.rootRise = 1.5f * p.rootRise;
        CHECK(width(higher, 0.7f, 1.3f) > 1.05f * width(p, 0.7f, 1.3f));
    }
}

TEST_CASE("the foot of a leaning tree is level where its roots leave it", "[vegetation]") {
    for (const int preset : {0, 1, 2, 3, 4}) {
        for (const unsigned int seed : {3u, 8u}) {
            const auto p = species(preset, seed);
            TreeGenerator g(seed);
            g.buildSkeleton(p);
            const auto wood = g.makeTrunkGeometry(p);
            // Its last ring, under the ground, is all at one depth.
            const auto& at = wood->getAttribute<float>("position")->array();
            int level = 0;
            for (size_t i = 1; i < at.size(); i += 3) level += std::abs(at[i] + 0.9f * p.trunkRadius) < 1e-3f * p.trunkRadius;
            CAPTURE(preset, seed);
            REQUIRE(level > 60);
        }
    }
}

TEST_CASE("a birch is white, and its roots are not", "[vegetation]") {
    const auto p = species(2);
    TreeGenerator g(p.seed);
    g.buildSkeleton(p);
    const auto wood = g.makeTrunkGeometry(p);
    const auto& at = wood->getAttribute<float>("position")->array();
    const auto& colour = wood->getAttribute<float>("color")->array();
    float root = 0.f, stem = 0.f;
    for (size_t i = 0; i < at.size(); i += 3) {
        const float out = std::hypot(at[i], at[i + 2]);
        if (at[i + 1] < 0.5f * p.trunkRadius && out > 2.f * p.trunkRadius) root = std::max(root, colour[i + 1]);
        if (at[i + 1] > 1.f && at[i + 1] < 4.f && out < 3.f * p.trunkRadius) stem = std::max(stem, colour[i + 1]);
    }
    REQUIRE(root > 0.f);
    REQUIRE(root < 0.15f);
    REQUIRE(stem > 0.8f);
}

TEST_CASE("painted bark tiles without a seam, in the colour it is given", "[vegetation]") {
    const std::array<float, 3> base{0.40f, 0.32f, 0.26f};
    for (const auto style : {BarkStyle::Furrowed, BarkStyle::Plated, BarkStyle::Papery}) {
        constexpr int size = 256;
        const auto [albedo, normal] = makeBarkTextures(size, 7u, base, style);
        CAPTURE(static_cast<int>(style));
        for (const auto& map : {albedo, normal}) {
            const auto& px = map->image().data<unsigned char>();
            const auto step = [&](int x0, int y0, int x1, int y1) {
                return std::abs(static_cast<int>(px[static_cast<size_t>(4 * (y0 * size + x0))]) - static_cast<int>(px[static_cast<size_t>(4 * (y1 * size + x1))]));
            };
            // Across its edges it changes no more than inside.
            double seam = 0., inside = 0.;
            for (int i = 0; i < size; ++i) {
                seam += step(size - 1, i, 0, i) + step(i, size - 1, i, 0);
                for (int k = 1; k < size; ++k) inside += step(k - 1, i, k, i) + step(i, k - 1, i, k);
            }
            CHECK(inside > 0.);
            CHECK(seam < 2.5 * inside / (size - 1));
        }
        if (style == BarkStyle::Papery) continue;// its colour is the paper's, without the scars
        const auto& px = albedo->image().data<unsigned char>();
        for (size_t k = 0; k < 3; ++k) {
            double sum = 0.;
            for (size_t i = k; i < px.size(); i += 4) sum += px[i] / 255.;
            CHECK_THAT(sum / (size * size), Catch::Matchers::WithinAbs(0.85 * base[k], 0.02));
        }
    }
}

TEST_CASE("painted leaves are green to their tips and cover enough to be seen far off", "[vegetation]") {
    const std::array<float, 3> base{0.30f, 0.40f, 0.16f};
    for (const auto shape : {LeafShape::Ovate, LeafShape::Lobed, LeafShape::Serrate, LeafShape::Lanceolate}) {
        CAPTURE(static_cast<int>(shape));
        double sprigs = 0.;
        for (unsigned int seed = 1; seed <= 8; ++seed) {
            for (const bool sprig : {true, false}) {
                const auto map = sprig ? makeLeafClusterTexture(128, seed, base, shape) : makeBladeTexture(64, seed, base, shape);
                const auto& px = map->image().data<unsigned char>();
                size_t black = 0;
                double cover = 0.;
                for (size_t i = 0; i < px.size(); i += 4) {
                    cover += px[i + 3] / 255.;
                    black += px[i + 3] > 76 && px[i + 1] < 25;
                }
                CAPTURE(seed, sprig);
                CHECK(black == 0);
                if (sprig) sprigs += cover / static_cast<double>(px.size() / 4) / 8.;
            }
        }
        // Far off, a card is as opaque as the share of it that is leaf.
        CHECK(sprigs > 1.1 * kLeafAlphaTest);
    }
}

TEST_CASE("a tree laid on a slope keeps its trunk upright", "[vegetation]") {
    Quaternion turn;
    turn.setFromAxisAngle({0.f, 1.f, 0.f}, 0.7f);
    Matrix4 level;
    level.compose({4.f, 2.f, -3.f}, turn, {1.5f, 1.5f, 1.5f});
    Matrix4 place = level;
    followSlope(place, 0.2f, -0.1f);
    for (const Vector3& p : {Vector3{0.f, 0.f, 0.f}, Vector3{0.f, 9.f, 0.f}, Vector3{2.f, 0.5f, 0.f}, Vector3{-1.f, 3.f, 2.f}}) {
        Vector3 flat = p, laid = p;
        flat.applyMatrix4(level);
        laid.applyMatrix4(place);
        REQUIRE_THAT(laid.x, Catch::Matchers::WithinAbs(flat.x, 1e-4));
        REQUIRE_THAT(laid.z, Catch::Matchers::WithinAbs(flat.z, 1e-4));
        REQUIRE_THAT(laid.y, Catch::Matchers::WithinAbs(flat.y + 0.2f * (flat.x - 4.f) - 0.1f * (flat.z + 3.f), 1e-4));
    }
    // A cliff is followed only so far.
    Matrix4 cliff = level;
    followSlope(cliff, 3.f, 0.f, 0.45f);
    Vector3 out{0.f, 0.f, 0.f}, side{1.f, 0.f, 0.f};
    side.applyMatrix4(cliff).sub(out.applyMatrix4(cliff));
    REQUIRE_THAT(side.y / side.x, Catch::Matchers::WithinAbs(0.45, 1e-4));
}

TEST_CASE("a bush is many stems from one stool", "[vegetation]") {
    for (const int preset : {5, 6}) {
        for (const unsigned int seed : {1337u, 1u, 2u, 3u, 4u, 5u}) {
            const auto p = species(preset, seed);
            REQUIRE(p.branchingMode == BranchingMode::Bush);
            TreeGenerator g(p.seed);
            g.buildSkeleton(p);
            const auto& nodes = g.nodes();
            CAPTURE(preset, seed, nodes.size());
            REQUIRE(nodes[0].children.size() == static_cast<size_t>(p.stems + p.suckers));
            for (const int foot : nodes[0].children) {
                // Each has a foot of its own in the stool, or stands in its middle.
                const auto& at = nodes[static_cast<size_t>(foot)].position;
                CHECK(std::hypot(at.x, at.z) < p.stoolRadius * 1.1f + 0.1f);
            }
            float height = 0.f, lowest = 1.f, width = 0.f;
            for (const auto& n : nodes) {
                height = std::max(height, n.position.y);
                width = std::max(width, std::hypot(n.position.x, n.position.z));
                if (n.order > 0) lowest = std::min(lowest, n.position.y);
            }
            const float tall = p.trunkHeight + p.crownHeight;
            CHECK(height > 0.85f * tall);
            CHECK(height < 1.2f * tall);
            CHECK(width > 0.7f * p.crownRadiusX);
            CHECK(width < 1.35f * p.crownRadiusX);
            CHECK(lowest > 0.f);// no branch grows into the ground
        }
    }
}

TEST_CASE("the shape of a leaf is the shape of its mesh", "[vegetation]") {
    const auto width = [](LeafShape shape) {
        auto p = species(2);
        p.leafShape = shape;
        TreeGenerator g(p.seed);
        g.buildSkeleton(p);
        const auto leaves = g.makeLeafGeometry(p);
        requireSound(*leaves);
        REQUIRE(triangles(*leaves) % TreeGenerator::leafTriangles(shape) == 0);
        const auto& at = leaves->getAttribute<float>("position")->array();
        const auto& index = leaves->getIndex()->array();
        float area = 0.f;
        for (size_t i = 0; i < index.size(); i += 3) {
            Vector3 v[3], a, b;
            for (int k : {0, 1, 2}) v[k].set(at[3 * index[i + k]], at[3 * index[i + k] + 1], at[3 * index[i + k] + 2]);
            area += 0.5f * a.subVectors(v[1], v[0]).cross(b.subVectors(v[2], v[0])).length();
        }
        return area / static_cast<float>(triangles(*leaves) / TreeGenerator::leafTriangles(shape));
    };
    const float birch = width(LeafShape::Serrate);
    CHECK(width(LeafShape::Lanceolate) < 0.6f * birch);
    CHECK(width(LeafShape::Ovate) > 1.15f * birch);
}

TEST_CASE("a bush with nothing to go by is still a bush", "[vegetation]") {
    auto p = species(6);
    p.stems = 0;
    p.suckers = -3;
    p.stoolRadius = p.limbSpacing = p.twigSpacing = p.segmentLength = 0.f;
    p.crownRadiusX = p.crownRadiusZ = 0.f;
    p.crownHeight = 0.5f;
    TreeGenerator g(p.seed);
    g.buildSkeleton(p);
    REQUIRE(g.nodes()[0].children.size() == 1);
    REQUIRE(g.nodes().size() < 200000);
    requireSound(*g.makeTrunkGeometry(p));
    requireSound(*g.makeLeafGeometry(p));
}

TEST_CASE("the editor saves every tree parameter", "[vegetation][editor]") {
    for (int preset = 0; preset < kTreePresetCount; ++preset) {
        editor::TreeConfig config;
        config.params = species(preset, 99u);
        // Values of no species, for the ones that all of them leave as they are.
        config.params.stems += 2;
        config.params.suckers += 1;
        config.params.stoolRadius += 0.125f;
        config.params.stemLean += 0.25f;
        config.params.stemArch += 0.5f;
        const auto back = editor::TreeConfig::decode(config.encode());
        REQUIRE(back.has_value());
        REQUIRE(back->params == config.params);
    }
}

TEST_CASE("the trees of a stand cast and receive shadows", "[vegetation]") {
    const auto box = BoxGeometry::create(1.f, 1.f, 1.f);
    const auto material = MeshStandardMaterial::create();
    const std::vector<TreeLevel> levels{{box, box, material, material, 0.f}, {box, box, material, material, 15.f}};
    int meshes = 0;
    makeStand(levels, {Matrix4(), Matrix4().makeTranslation(50.f, 0.f, 0.f)})->traverseType<InstancedMesh>([&](InstancedMesh& mesh) {
        ++meshes;
        CHECK(mesh.castShadow);
        CHECK(mesh.receiveShadow);
    });
    REQUIRE(meshes == 4);// trunk and foliage at two levels
}

TEST_CASE("a tree without leaves changes level by the height of its wood", "[vegetation]") {
    const TreeLodOptions options;
    for (const int preset : {0, 2}) {// an oak's far levels are pictures, a birch's are meshes
        CAPTURE(preset);
        auto p = species(preset);
        p.leafDensity = 0.f;
        const auto levels = buildTreeLevels(p, makeTreeSkin(p), options);
        REQUIRE(levels.size() == 4);
        REQUIRE(levels[0].foliage->getIndex() == nullptr);
        const float height = levels[0].trunk->boundingBox->max().y;
        REQUIRE(height > 5.f);
        CHECK_THAT(levels[2].distance, Catch::Matchers::WithinRel(height * options.impostorFrom * (preset == 2 ? 0.73f : 1.f), 1e-4f));
        CHECK(levels[1].distance > 0.f);
        CHECK(levels[2].distance > levels[1].distance);
        CHECK(levels[3].distance > levels[2].distance);
    }
}

TEST_CASE("a tree's roots go by the seed of its parameters", "[vegetation]") {
    const auto trunk = [](unsigned int generatorSeed, const TreeParams& p) {
        TreeGenerator g(generatorSeed);
        g.buildSkeleton(p);
        return g.makeTrunkGeometry(p)->getAttribute<float>("position")->array();
    };
    const auto oak = species(0, 7u);
    REQUIRE(oak.surfaceRoots > 0);
    CHECK(trunk(7u, oak) == trunk(1337u, oak));
    CHECK(trunk(7u, oak) != trunk(7u, species(0, 8u)));
}
