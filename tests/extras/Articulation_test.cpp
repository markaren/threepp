// Articulation joint I/O order.
//
// jointPositions(), setDriveTargets() and setJointPositions() all speak add_link
// order. PhysX's articulation cache is laid out by its own link numbering, which
// agrees with add order on a single chain and not on a branched tree.
//
// Needs the PhysX SDK, so this target only exists where the SDK was found.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/physx/Articulation.hpp"
#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    // A fixed root with three limbs, added limb by limb. One limb carries a welded
    // link (no DOF) and a slider, so the joints are not all alike.
    struct Tree {
        std::vector<std::shared_ptr<Mesh>> meshes;// the world drives these
        std::unique_ptr<Articulation> art;
        std::vector<ArticulationLink> movers;// the links that carry a DOF, in add order

        explicit Tree(PhysxWorld& world)
            : art(std::make_unique<Articulation>(world, /*fixedBase*/ true,
                                                 /*solverPositionIters*/ 8,
                                                 /*disableSelfCollision*/ true)) {

            auto root = add(nullptr, {0, 0, 0}, "revolute");// the root has no joint

            auto a1 = add(&root, {1, 0, 0}, "revolute");
            add(&a1, {2, 0, 0}, "revolute");

            auto b1 = add(&root, {-1, 0, 0}, "revolute");
            auto weld = add(&b1, {-2, 0, 0}, "fixed");
            add(&weld, {-3, 0, 0}, "prismatic");

            auto c1 = add(&root, {0, 0, 1}, "revolute");
            add(&c1, {0, 0, 2}, "revolute");

            art->finalize();
        }

        ArticulationLink add(ArticulationLink* parent, const std::array<float, 3>& at, const std::string& type) {
            auto mesh = Mesh::create(BoxGeometry::create(0.2f, 0.2f, 0.2f), MeshBasicMaterial::create());
            mesh->position.set(at[0], at[1], at[2]);
            meshes.push_back(mesh);

            auto link = art->addLink(parent, *mesh, 1000.f, {1, 0, 0}, at,
                                     false, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, type, 0.f, nullptr);
            if (parent && type != "fixed") movers.push_back(link);
            return link;
        }
    };

}// namespace

TEST_CASE("setJointPositions takes add_link order on a branched tree") {

    PhysxWorld world;
    Tree tree(world);
    REQUIRE(tree.art->numDof() == 6);
    REQUIRE(tree.movers.size() == tree.art->numDof());

    // The tree has to be one PhysX renumbers, or the values would land right
    // whatever order they were written in.
    const auto order = tree.art->dofOrder();
    bool renumbered = false;
    for (std::size_t i = 0; i < order.size(); ++i) renumbered = renumbered || order[i] != static_cast<int>(i);
    REQUIRE(renumbered);

    const std::vector<float> pose{0.1f, -0.2f, 0.3f, 0.4f, -0.5f, 0.6f};
    tree.art->setJointPositions(pose.data(), pose.size());

    const auto read = tree.art->jointPositions();
    REQUIRE(read.size() == pose.size());
    for (std::size_t i = 0; i < pose.size(); ++i) {
        INFO("joint " << i);
        CHECK_THAT(read[i], WithinAbs(pose[i], 1e-5f));
        CHECK_THAT(tree.movers[i].jointPosition(), WithinAbs(pose[i], 1e-5f));
    }
}

TEST_CASE("A short setJointPositions fills the first joints in add_link order and zeroes the rest") {

    PhysxWorld world;
    Tree tree(world);

    const std::vector<float> full{0.1f, -0.2f, 0.3f, 0.4f, -0.5f, 0.6f};
    tree.art->setJointPositions(full.data(), full.size());

    const std::vector<float> head{0.7f, 0.8f, 0.9f};
    tree.art->setJointPositions(head.data(), head.size());

    const auto read = tree.art->jointPositions();
    for (std::size_t i = 0; i < read.size(); ++i) {
        INFO("joint " << i);
        CHECK_THAT(read[i], WithinAbs(i < head.size() ? head[i] : 0.f, 1e-5f));
    }
}
