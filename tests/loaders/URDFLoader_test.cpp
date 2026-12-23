#include <catch2/catch_test_macros.hpp>

#include "threepp/loaders/URDFLoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Euler.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Robot.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace threepp;

namespace {

    std::shared_ptr<Robot> parseUrdf(const std::string& urdf) {
        URDFLoader loader;
        return loader.parse(std::filesystem::temp_directory_path(), urdf);
    }

}// namespace

TEST_CASE("URDFLoader handles material without inline color") {

    // A named material reference has no <color> child. This previously indexed
    // out of bounds into the tokens of an empty rgba attribute.
    const std::string urdf = R"(
        <robot name="test">
          <link name="base">
            <visual>
              <geometry><box size="1 1 1"/></geometry>
              <material name="grey"/>
            </visual>
          </link>
        </robot>)";

    auto robot = parseUrdf(urdf);
    REQUIRE(robot);

    int meshes = 0;
    robot->traverseType<Mesh>([&meshes](Mesh&) { ++meshes; });
    CHECK(meshes > 0);
}

TEST_CASE("URDFLoader handles truncated and padded rgba values") {

    // Fewer than 4 components and runs of whitespace must not crash; the
    // malformed color falls back to the default material.
    const std::string urdf = R"(
        <robot name="test">
          <link name="base">
            <visual>
              <geometry><box size="1 1 1"/></geometry>
              <material name="bad"><color rgba="0.5 0.5"/></material>
            </visual>
            <visual>
              <geometry><box size="1 1 1"/></geometry>
              <material name="padded"><color rgba="1   0  0    1"/></material>
            </visual>
          </link>
        </robot>)";

    auto robot = parseUrdf(urdf);
    REQUIRE(robot);

    // The padded-but-valid color must still be applied.
    bool foundRed = false;
    robot->traverseType<Mesh>([&foundRed](Mesh& mesh) {
        if (const auto* mat = mesh.materialAs<MeshStandardMaterial>()) {
            if (mat->color.equals(Color(1.f, 0.f, 0.f))) foundRed = true;
        }
    });
    CHECK(foundRed);
}

TEST_CASE("URDFLoader loads a real robot with DAE visuals and STL collisions") {

    const auto path = std::filesystem::path(DATA_FOLDER) / "urdf" / "lbr_iiwa_14_r820.urdf";
    REQUIRE(std::filesystem::exists(path));

    URDFLoader loader;
    auto robot = loader.load(path);
    REQUIRE(robot);

    int meshes = 0;
    robot->traverseType<Mesh>([&meshes](Mesh&) { ++meshes; });
    CHECK(meshes > 0);

    // Seven revolute joints; the two fixed ones are not degrees of freedom.
    CHECK(robot->numDOF() == 7);
    CHECK(robot->getObjectByName("link_7") != nullptr);
}

TEST_CASE("parseArticulation turns a mesh collision into a convex hull") {

    // A <mesh> collision used to become its bounding box (a chair leg collided
    // as a solid slab). It now becomes a Hull carrying the mesh's vertices, so
    // the articulation builder can cook one convex hull instead.
    const auto dir = std::filesystem::temp_directory_path() / "threepp_urdf_hull";
    std::filesystem::create_directories(dir);

    {
        // A tetrahedron: 4 vertices, enough to cook a hull.
        std::ofstream obj(dir / "tetra.obj", std::ios::trunc);
        obj << "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
            << "f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n";
    }
    {
        std::ofstream urdf(dir / "robot.urdf", std::ios::trunc);
        urdf << R"(
        <robot name="test">
          <link name="base">
            <collision>
              <geometry><mesh filename="tetra.obj"/></geometry>
            </collision>
          </link>
        </robot>)";
    }

    URDFLoader loader;
    const auto desc = loader.parseArticulation(dir / "robot.urdf", false);
    REQUIRE(desc.links.size() == 1);

    using Shape = URDFArticulationDesc::Collision::Shape;
    const auto& coll = desc.links[0].collision;
    CHECK(coll.shape == Shape::Hull);
    // The mesh's vertices survive as flat x,y,z floats. The OBJ loader
    // de-indexes the four triangular faces (12 vertices, 36 floats); whatever
    // the exact count, it must be a non-empty multiple of 3 and enough to cook
    // a hull (>= 4 points).
    CHECK(coll.hullPoints.size() % 3 == 0);
    CHECK(coll.hullPoints.size() >= 12);

    std::filesystem::remove_all(dir);
}

TEST_CASE("parseArticulation warns when a link drops extra <collision> elements") {

    // One collider per link is the model (Link holds a single Collision), so a link
    // describing several <collision> volumes keeps only the first. The FR3's fingers are
    // four boxes each and the first is the mount block, not the pad, so the drop has to be
    // reported: the renderer's Robot path draws all four and the physics has one.
    const auto dir = std::filesystem::temp_directory_path() / "threepp_urdf_multicollision";
    std::filesystem::create_directories(dir);

    {
        std::ofstream urdf(dir / "robot.urdf", std::ios::trunc);
        urdf << R"(
        <robot name="test">
          <link name="finger">
            <collision><origin xyz="0 0.0185 0.011"/><geometry><box size="0.022 0.015 0.02"/></geometry></collision>
            <collision><origin xyz="0 0.0068 0.0022"/><geometry><box size="0.022 0.0088 0.0038"/></geometry></collision>
            <collision><origin xyz="0 0.00758 0.04525"/><geometry><box size="0.0175 0.0152 0.0185"/></geometry></collision>
          </link>
          <link name="quiet">
            <collision><geometry><sphere radius="0.05"/></geometry></collision>
          </link>
          <joint name="j" type="fixed">
            <parent link="finger"/><child link="quiet"/>
          </joint>
        </robot>)";
    }

    URDFLoader loader;
    const auto desc = loader.parseArticulation(dir / "robot.urdf", false);
    REQUIRE(desc.links.size() == 2);

    // The kept collider is the FIRST in document order, not a merge and not the last.
    using Shape = URDFArticulationDesc::Collision::Shape;
    const auto& finger = desc.links[0].collision;
    REQUIRE(finger.shape == Shape::Box);
    CHECK(std::abs(finger.halfExtents.x - 0.011f) < 1e-6f);
    CHECK(std::abs(finger.halfExtents.y - 0.0075f) < 1e-6f);
    CHECK(std::abs(finger.halfExtents.z - 0.010f) < 1e-6f);

    // Exactly one warning, naming the link and both counts, and it is not an error:
    // dropping the extras is a documented simplification, not a failed load.
    const auto& diagnostics = loader.diagnostics();
    const auto warnings = std::count_if(diagnostics.begin(), diagnostics.end(), [](const std::string& d) {
        return d.find("<collision>") != std::string::npos;
    });
    CHECK(warnings == 1);

    const auto it = std::find_if(diagnostics.begin(), diagnostics.end(), [](const std::string& d) {
        return d.find("<collision>") != std::string::npos;
    });
    REQUIRE(it != diagnostics.end());
    CHECK(it->find("'finger'") != std::string::npos);
    CHECK(it->find("3 <collision>") != std::string::npos);
    CHECK(it->find("ignores 2") != std::string::npos);

    // The single-collision link must stay silent, and the load must still succeed.
    CHECK(it->find("quiet") == std::string::npos);
    CHECK(loader.lastError().empty());

    std::filesystem::remove_all(dir);
}

TEST_CASE("parseArticulation warns about extra <visual> elements only when building visuals") {

    // <visual> collapses to one per link the same way <collision> does, so it gets the same
    // report — but only when the caller actually asked for visuals. parseArticulation(path,
    // false) builds no visual subtree at all, so naming the ones it "ignored" would be noise.
    const auto dir = std::filesystem::temp_directory_path() / "threepp_urdf_multivisual";
    std::filesystem::create_directories(dir);

    {
        std::ofstream urdf(dir / "robot.urdf", std::ios::trunc);
        urdf << R"(
        <robot name="test">
          <link name="body">
            <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
            <visual><origin xyz="0 0 0.2"/><geometry><sphere radius="0.05"/></geometry></visual>
            <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
          </link>
        </robot>)";
    }

    const auto visualWarnings = [](const URDFLoader& loader) {
        const auto& diagnostics = loader.diagnostics();
        return std::count_if(diagnostics.begin(), diagnostics.end(), [](const std::string& d) {
            return d.find("<visual>") != std::string::npos;
        });
    };

    {
        URDFLoader loader;
        const auto desc = loader.parseArticulation(dir / "robot.urdf", true);
        REQUIRE(desc.links.size() == 1);
        CHECK(visualWarnings(loader) == 1);

        const auto& diagnostics = loader.diagnostics();
        const auto it = std::find_if(diagnostics.begin(), diagnostics.end(), [](const std::string& d) {
            return d.find("<visual>") != std::string::npos;
        });
        REQUIRE(it != diagnostics.end());
        CHECK(it->find("'body'") != std::string::npos);
        CHECK(it->find("2 <visual>") != std::string::npos);
        CHECK(it->find("ignores 1") != std::string::npos);

        // The single <collision> on the same link stays quiet, and this is a warning, not an error.
        CHECK(std::none_of(diagnostics.begin(), diagnostics.end(), [](const std::string& d) {
            return d.find("<collision>") != std::string::npos;
        }));
        CHECK(loader.lastError().empty());
    }
    {
        URDFLoader loader;
        const auto desc = loader.parseArticulation(dir / "robot.urdf", false);
        REQUIRE(desc.links.size() == 1);
        CHECK(desc.links[0].visual == nullptr);
        CHECK(visualWarnings(loader) == 0);
        CHECK(loader.lastError().empty());
    }

    std::filesystem::remove_all(dir);
}

TEST_CASE("parseArticulation reports the FR3's dropped finger colliders") {

    // The case the warning exists for. Upstream franka_description gives each finger four
    // <collision> boxes; the first in document order is the proximal mount block (spanning
    // y 11..26 mm), while the box that reaches the grasp plane is a later one. Keeping only
    // the first is the documented one-collider-per-link model, but a grasp built on it fails
    // silently, so the drop must be reported for both fingers.
    const auto path = std::filesystem::path(DATA_FOLDER) / "urdf" / "franka" / "fr3.urdf";
    REQUIRE(std::filesystem::exists(path));

    URDFLoader loader;
    const auto desc = loader.parseArticulation(path, false);
    REQUIRE(!desc.links.empty());
    CHECK(loader.lastError().empty());

    const auto& diagnostics = loader.diagnostics();
    const auto mentions = [&diagnostics](const std::string& link) {
        return std::any_of(diagnostics.begin(), diagnostics.end(), [&link](const std::string& d) {
            return d.find("<collision>") != std::string::npos && d.find("'" + link + "'") != std::string::npos;
        });
    };
    CHECK(mentions("fr3_leftfinger"));
    CHECK(mentions("fr3_rightfinger"));

    // Those two links are the only ones upstream gives multiple <collision> boxes, and no FR3
    // link has more than one <visual> — so the whole 26-link robot must produce exactly two
    // lines. A warning that fires on ordinary links is one nobody reads.
    CHECK(diagnostics.size() == 2);

    // Four boxes each, so three are ignored.
    const auto it = std::find_if(diagnostics.begin(), diagnostics.end(), [](const std::string& d) {
        return d.find("'fr3_leftfinger'") != std::string::npos;
    });
    REQUIRE(it != diagnostics.end());
    CHECK(it->find("4 <collision>") != std::string::npos);
    CHECK(it->find("ignores 3") != std::string::npos);

    // And the collider actually kept is the first box: half-extents 11 x 7.5 x 10 mm.
    using Shape = URDFArticulationDesc::Collision::Shape;
    const auto finger = std::find_if(desc.links.begin(), desc.links.end(), [](const URDFArticulationDesc::Link& l) {
        return l.name == "fr3_leftfinger";
    });
    REQUIRE(finger != desc.links.end());
    REQUIRE(finger->collision.shape == Shape::Box);
    CHECK(std::abs(finger->collision.halfExtents.y - 0.0075f) < 1e-6f);
}

TEST_CASE("URDFLoader shares mesh resources between visual and collision") {

    // The same mesh referenced from <visual> and <collision> should be loaded
    // once and cloned: distinct Mesh instances, shared BufferGeometry.
    const auto dir = std::filesystem::temp_directory_path() / "threepp_urdf_share";
    std::filesystem::create_directories(dir);

    {
        std::ofstream obj(dir / "tri.obj", std::ios::trunc);
        obj << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    }
    {
        std::ofstream urdf(dir / "robot.urdf", std::ios::trunc);
        urdf << R"(
        <robot name="test">
          <link name="base">
            <visual>
              <geometry><mesh filename="tri.obj"/></geometry>
            </visual>
            <collision>
              <geometry><mesh filename="tri.obj"/></geometry>
            </collision>
          </link>
        </robot>)";
    }

    URDFLoader loader;
    auto robot = loader.load(dir / "robot.urdf");
    REQUIRE(robot);

    std::vector<Mesh*> meshes;
    std::unordered_map<BufferGeometry*, int> geometryUses;
    robot->traverseType<Mesh>([&](Mesh& mesh) {
        meshes.push_back(&mesh);
        if (mesh.geometry()) geometryUses[mesh.geometry().get()] += 1;
    });

    // Two distinct Mesh objects (visual + collision wireframe)...
    REQUIRE(meshes.size() == 2);
    CHECK(meshes[0] != meshes[1]);
    // ...backed by ONE shared BufferGeometry.
    REQUIRE(geometryUses.size() == 1);
    CHECK(geometryUses.begin()->second == 2);

    std::filesystem::remove_all(dir);
}

TEST_CASE("scaleArticulationDesc reads a millimetre URDF as metres") {

    // The claim in one assertion: the SAME robot drawn in millimetres, scaled by
    // 0.001, is the robot drawn in metres. Written as two files rather than as a
    // list of expected numbers so the test states the property instead of
    // restating the implementation.
    const auto dir = std::filesystem::temp_directory_path() / "threepp_urdf_units";
    std::filesystem::create_directories(dir);

    // A shape per collision kind, a revolute and a prismatic joint, an offset
    // origin on both the joint and the collider, and a mass — one of everything
    // the scaling has an opinion about.
    const auto write = [&dir](const char* name, float u) {
        std::ofstream urdf(dir / name, std::ios::trunc);
        urdf << "<robot name=\"units\">\n"
             << "  <link name=\"base\">\n"
             << "    <collision><origin xyz=\"" << 0.5f * u << " 0 " << 0.25f * u << "\"/>\n"
             << "      <geometry><box size=\"" << 0.4f * u << " " << 0.2f * u << " " << 0.1f * u << "\"/></geometry>\n"
             << "    </collision>\n"
             << "    <inertial><mass value=\"2.5\"/></inertial>\n"
             << "  </link>\n"
             << "  <link name=\"arm\">\n"
             << "    <collision><geometry><cylinder radius=\"" << 0.05f * u << "\" length=\"" << 0.6f * u << "\"/></geometry></collision>\n"
             << "  </link>\n"
             << "  <link name=\"slide\">\n"
             << "    <collision><geometry><sphere radius=\"" << 0.03f * u << "\"/></geometry></collision>\n"
             << "  </link>\n"
             << "  <joint name=\"shoulder\" type=\"revolute\">\n"
             << "    <parent link=\"base\"/><child link=\"arm\"/>\n"
             << "    <origin xyz=\"0 0 " << 0.3f * u << "\"/><axis xyz=\"0 0 1\"/>\n"
             << "    <limit lower=\"-1.5\" upper=\"1.5\"/>\n"
             << "  </joint>\n"
             << "  <joint name=\"rail\" type=\"prismatic\">\n"
             << "    <parent link=\"arm\"/><child link=\"slide\"/>\n"
             << "    <origin xyz=\"0 " << 0.1f * u << " 0\"/><axis xyz=\"1 0 0\"/>\n"
             << "    <limit lower=\"0\" upper=\"" << 0.8f * u << "\"/>\n"
             << "  </joint>\n"
             << "</robot>\n";
    };
    write("metres.urdf", 1.f);
    write("millimetres.urdf", 1000.f);

    URDFLoader loader;
    const auto metres = loader.parseArticulation(dir / "metres.urdf", false);
    auto millimetres = loader.parseArticulation(dir / "millimetres.urdf", false);
    REQUIRE(metres.links.size() == 3);
    REQUIRE(millimetres.links.size() == metres.links.size());

    scaleArticulationDesc(millimetres, 0.001f);

    const auto close = [](float a, float b) { return std::abs(a - b) < 1e-4f; };

    for (std::size_t i = 0; i < metres.links.size(); ++i) {

        const auto& m = metres.links[i];
        const auto& s = millimetres.links[i];
        INFO("link " << m.name);

        CHECK(s.name == m.name);
        CHECK(s.collision.shape == m.collision.shape);
        CHECK(close(s.collision.halfExtents.x, m.collision.halfExtents.x));
        CHECK(close(s.collision.halfExtents.y, m.collision.halfExtents.y));
        CHECK(close(s.collision.halfExtents.z, m.collision.halfExtents.z));
        CHECK(close(s.collision.radius, m.collision.radius));
        CHECK(close(s.collision.halfHeight, m.collision.halfHeight));

        for (int e = 0; e < 16; ++e) {
            INFO("jointOrigin element " << e);
            CHECK(close(s.jointOrigin.elements[e], m.jointOrigin.elements[e]));
            INFO("collision origin element " << e);
            CHECK(close(s.collision.origin.elements[e], m.collision.origin.elements[e]));
        }

        // Limits: the prismatic one is a distance and scales, the revolute one is
        // an angle and must not.
        REQUIRE(s.range.has_value() == m.range.has_value());
        if (m.range) {
            CHECK(close(s.range->min, m.range->min));
            CHECK(close(s.range->max, m.range->max));
        }

        // Mass is kilograms in both files, so it is the ONE length-free number
        // here that the scale must leave alone.
        CHECK(s.hasMass == m.hasMass);
        CHECK(close(s.mass, m.mass));

        // A direction, not a length.
        CHECK(close(s.jointAxis.x, m.jointAxis.x));
        CHECK(close(s.jointAxis.y, m.jointAxis.y));
        CHECK(close(s.jointAxis.z, m.jointAxis.z));
    }

    // The revolute limit really was carried through unscaled (it would read
    // -0.0015..0.0015 if the scale had been applied blindly to every range).
    const auto arm = std::find_if(millimetres.links.begin(), millimetres.links.end(),
                                  [](const auto& l) { return l.name == "arm"; });
    REQUIRE(arm != millimetres.links.end());
    REQUIRE(arm->range.has_value());
    CHECK(close(arm->range->max, 1.5f));

    std::filesystem::remove_all(dir);
}

TEST_CASE("scaleArticulationDesc leaves a unit or invalid scale alone") {

    const std::string urdf = R"(
        <robot name="test">
          <link name="base">
            <collision><geometry><box size="1 2 3"/></geometry></collision>
          </link>
        </robot>)";

    const auto dir = std::filesystem::temp_directory_path() / "threepp_urdf_units_noop";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "robot.urdf", std::ios::trunc);
        out << urdf;
    }

    URDFLoader loader;
    auto desc = loader.parseArticulation(dir / "robot.urdf", false);
    REQUIRE(desc.links.size() == 1);
    const auto before = desc.links[0].collision.halfExtents;

    scaleArticulationDesc(desc, 1.f);
    CHECK(desc.links[0].collision.halfExtents.x == before.x);

    // A zero or negative scale would collapse or mirror the robot; refuse both
    // rather than build something inside out.
    scaleArticulationDesc(desc, 0.f);
    CHECK(desc.links[0].collision.halfExtents.x == before.x);
    scaleArticulationDesc(desc, -2.f);
    CHECK(desc.links[0].collision.halfExtents.x == before.x);

    std::filesystem::remove_all(dir);
}

namespace {

    std::filesystem::path writeUrdf(const std::string& dirName, const std::string& urdf) {
        const auto dir = std::filesystem::temp_directory_path() / dirName;
        std::filesystem::create_directories(dir);
        std::ofstream out(dir / "robot.urdf", std::ios::trunc);
        out << urdf;
        return dir / "robot.urdf";
    }

    std::string fixedJoint(const std::string& name, const std::string& parent, const std::string& child) {
        return "<joint name=\"" + name + "\" type=\"fixed\"><parent link=\"" + parent + "\"/><child link=\"" + child + "\"/></joint>";
    }

}// namespace

// The walk down the links has no memory of where it has been: a joint cycle
// reachable from the root sent it round the cycle for ever, one more entry in the
// description every time round.
TEST_CASE("parseArticulation returns an error for joints that do not form a tree") {

    URDFLoader loader;

    SECTION("a joint cycle below the root") {
        const auto path = writeUrdf("threepp_urdf_cycle",
                                    "<robot name=\"loop\"><link name=\"base\"/><link name=\"a\"/><link name=\"b\"/>" +
                                            fixedJoint("j1", "base", "a") + fixedJoint("j2", "a", "b") + fixedJoint("j3", "b", "a") +
                                            "</robot>");
        const auto desc = loader.parseArticulation(path, false);
        CHECK(desc.links.empty());
        CHECK_FALSE(loader.lastError().empty());
        CHECK(loader.lastError().find("'a'") != std::string::npos);
        // the diagnostics say the same
        CHECK_FALSE(loader.diagnostics().empty());
        std::filesystem::remove_all(path.parent_path());
    }

    SECTION("a joint from a link to itself") {
        const auto path = writeUrdf("threepp_urdf_self_cycle",
                                    "<robot name=\"loop\"><link name=\"base\"/><link name=\"a\"/>" +
                                            fixedJoint("j1", "base", "a") + fixedJoint("j2", "a", "a") + "</robot>");
        const auto desc = loader.parseArticulation(path, false);
        CHECK(desc.links.empty());
        CHECK_FALSE(loader.lastError().empty());
        std::filesystem::remove_all(path.parent_path());
    }

    SECTION("a link with two parent joints") {
        const auto path = writeUrdf("threepp_urdf_two_parents",
                                    "<robot name=\"diamond\"><link name=\"base\"/><link name=\"x\"/><link name=\"y\"/><link name=\"z\"/>" +
                                            fixedJoint("j1", "base", "x") + fixedJoint("j2", "base", "y") +
                                            fixedJoint("j3", "x", "z") + fixedJoint("j4", "y", "z") + "</robot>");
        const auto desc = loader.parseArticulation(path, false);
        CHECK(desc.links.empty());
        CHECK(loader.lastError().find("'z'") != std::string::npos);
        std::filesystem::remove_all(path.parent_path());
    }

    SECTION("a tree with branches still comes out whole, root first") {
        const auto path = writeUrdf("threepp_urdf_branches",
                                    "<robot name=\"tree\"><link name=\"base\"/><link name=\"x\"/><link name=\"y\"/><link name=\"z\"/>" +
                                            fixedJoint("j1", "base", "x") + fixedJoint("j2", "base", "y") +
                                            fixedJoint("j3", "x", "z") + "</robot>");
        const auto desc = loader.parseArticulation(path, false);
        REQUIRE(desc.links.size() == 4);
        CHECK(loader.lastError().empty());
        CHECK(desc.links[0].name == "base");
        CHECK(desc.links[0].parent == -1);
        for (size_t i = 1; i < desc.links.size(); ++i) {
            CHECK(desc.links[i].parent >= 0);
            CHECK(desc.links[i].parent < static_cast<int>(i));
        }
        std::filesystem::remove_all(path.parent_path());
    }
}

TEST_CASE("URDFLoader::parse returns for joints that form a cycle") {

    // The robot a plain load builds hangs its joints under links with addRef, which
    // refuses an attachment that would make the hierarchy a loop. It has no walk of
    // its own that could go round one.
    const std::string urdf =
            "<robot name=\"loop\"><link name=\"base\"/><link name=\"a\"/><link name=\"b\"/>" +
            fixedJoint("j1", "base", "a") + fixedJoint("j2", "a", "b") + fixedJoint("j3", "b", "a") + "</robot>";

    std::shared_ptr<Robot> robot;
    REQUIRE_NOTHROW(robot = parseUrdf(urdf));
    REQUIRE(robot);

    // and what it built can be walked: the hierarchy has no loop
    int nodes = 0;
    robot->traverse([&nodes](Object3D&) { ++nodes; });
    CHECK(nodes > 0);
    CHECK(nodes < 100);
}

// applyRotation kept its Euler and its Quaternion in function statics, so two
// threads loading a joint origin at once wrote into the same two objects.
TEST_CASE("URDF loads on different threads do not share their rotation scratch") {

    constexpr int kJoints = 60;
    constexpr int kThreads = 4;
    constexpr int kLoads = 40;

    const auto urdfFor = [](float roll, float pitch, float yaw) {
        const auto angles = std::to_string(roll) + " " + std::to_string(pitch) + " " + std::to_string(yaw);
        std::string urdf = "<robot name=\"chain\"><link name=\"l0\"/>";
        for (int i = 0; i < kJoints; ++i) {
            const auto from = "l" + std::to_string(i), to = "l" + std::to_string(i + 1);
            urdf += "<link name=\"" + to + "\"/><joint name=\"j" + std::to_string(i) + "\" type=\"fixed\">"
                    "<origin xyz=\"0 0 0\" rpy=\"" + angles + "\"/><parent link=\"" + from + "\"/><child link=\"" + to + "\"/></joint>";
        }
        return urdf + "</robot>";
    };

    std::atomic<int> wrong{0};
    std::atomic<int> missing{0};

    const auto work = [&](int thread) {
        const float roll = 0.1f + 0.3f * static_cast<float>(thread);
        const float pitch = 0.2f - 0.1f * static_cast<float>(thread);
        const float yaw = 0.5f + 0.2f * static_cast<float>(thread);

        Quaternion expected;
        expected.setFromEuler(Euler(roll, pitch, yaw, Euler::RotationOrders::ZYX));
        const auto urdf = urdfFor(roll, pitch, yaw);

        for (int load = 0; load < kLoads; ++load) {
            URDFLoader loader;
            const auto robot = loader.parse(std::filesystem::temp_directory_path(), urdf);
            if (!robot || robot->jointNodes().size() != kJoints) {
                ++missing;
                continue;
            }
            for (const auto& joint : robot->jointNodes()) {
                const auto& q = joint->quaternion;
                for (unsigned c = 0; c < 4; ++c) {
                    if (std::abs(q[c] - expected[c]) > 1e-5f) {
                        ++wrong;
                        break;
                    }
                }
            }
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) threads.emplace_back(work, t);
    for (auto& thread : threads) thread.join();

    CHECK(missing == 0);
    CHECK(wrong == 0);
}

TEST_CASE("URDFLoader multiplies a mesh's scale with the unit of its file") {

    // Two triangles of 100 cm, drawn at the mesh element's scale: seen and collided with.
    const auto dir = std::filesystem::temp_directory_path() / "threepp_urdf_unit";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "tri.dae", std::ios::trunc) << R"(<?xml version="1.0"?>
<COLLADA version="1.4.1">
  <asset><unit name="centimeter" meter="0.01"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries><geometry id="tri"><mesh>
    <source id="pos">
      <float_array id="pos-array" count="12">0 0 0  100 0 0  0 100 0  0 0 100</float_array>
      <technique_common><accessor source="#pos-array" count="4" stride="3"/></technique_common>
    </source>
    <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
    <triangles count="2"><input semantic="VERTEX" source="#verts" offset="0"/><p>0 1 2 0 1 3</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="scene"><node id="a"><instance_geometry url="#tri"/></node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>)";

    // Two links name the same file, which is read once.
    const auto geometry = [](const std::string& scale) {
        const std::string mesh = "<geometry><mesh filename=\"tri.dae\"" + scale + "/></geometry>";
        return "<visual>" + mesh + "</visual><collision>" + mesh + "</collision>";
    };
    std::ofstream(dir / "robot.urdf", std::ios::trunc)
            << "<robot name=\"test\"><link name=\"plain\">" << geometry("") << "</link>"
            << "<link name=\"scaled\">" << geometry(" scale=\"2 3 1\"") << "</link>"
            << "<joint name=\"j\" type=\"fixed\"><parent link=\"plain\"/><child link=\"scaled\"/></joint></robot>";

    URDFLoader loader;
    const auto robot = loader.load(dir / "robot.urdf");
    const auto desc = loader.parseArticulation(dir / "robot.urdf", false);
    std::filesystem::remove_all(dir);

    // The largest x and y of the link's own meshes, in metres.
    const auto close = [](float value, float wanted) { return std::abs(value - wanted) < 1e-5f; };
    REQUIRE(robot);
    robot->updateMatrixWorld(true);
    std::vector<Vector2> seen;
    robot->traverseType<Mesh>([&](Mesh& mesh) {
        Vector2 most;
        const auto* position = mesh.geometry()->getAttribute<float>("position");
        for (int i = 0; i < position->count(); ++i) {
            const auto p = Vector3(position->getX(i), position->getY(i), position->getZ(i)).applyMatrix4(*mesh.matrixWorld);
            most.set(std::max(most.x, p.x), std::max(most.y, p.y));
        }
        seen.push_back(most);
    });
    REQUIRE(seen.size() == 4);// a visual and a collision mesh for each link
    CHECK(std::ranges::count_if(seen, [&](const Vector2& s) { return close(s.x, 1) && close(s.y, 1); }) == 2);
    CHECK(std::ranges::count_if(seen, [&](const Vector2& s) { return close(s.x, 2) && close(s.y, 3); }) == 2);

    REQUIRE(desc.links.size() == 2);
    for (const auto& link : desc.links) {
        INFO(link.name);
        const auto& points = link.collision.hullPoints;
        REQUIRE(points.size() == 12);
        Vector2 most;
        for (size_t i = 0; i < points.size(); i += 3) most.set(std::max(most.x, points[i]), std::max(most.y, points[i + 1]));
        CHECK(close(most.x, link.name == "scaled" ? 2.f : 1.f));
        CHECK(close(most.y, link.name == "scaled" ? 3.f : 1.f));
    }
}
