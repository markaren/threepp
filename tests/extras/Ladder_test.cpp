#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using threepp::industrial::ColliderBox;
using threepp::industrial::Ladder;
using Catch::Matchers::WithinAbs;
using Kind = Ladder::Kind;

namespace {

    Vector3 row(const std::vector<float>& from, unsigned int i) {

        return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]};
    }

    template<class F>
    void eachMesh(const Ladder& ladder, F&& f) {

        for (const auto* child : ladder.children) {
            if (const auto* mesh = dynamic_cast<const Mesh*>(child)) f(*mesh);
        }
    }

    // Triangles whose winding disagrees with their vertices' normals, and normals not of unit length.
    std::size_t badTriangles(const BufferGeometry& g) {

        const auto& p = g.getAttribute<float>("position")->array();
        const auto& n = g.getAttribute<float>("normal")->array();
        const auto& index = g.getIndex()->array();
        std::size_t bad = 0;
        for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
            const auto a = row(p, index[i]);
            Vector3 face;
            face.crossVectors(row(p, index[i + 1]).sub(a), row(p, index[i + 2]).sub(a));
            auto sum = row(n, index[i]);
            sum.add(row(n, index[i + 1])).add(row(n, index[i + 2]));
            if ((face.length() > 1e-12f && face.dot(sum) <= 0.f) || std::abs(row(n, index[i]).length() - 1.f) > 1e-3f) ++bad;
        }
        return bad;
    }

    float outside(const Vector3& point, const std::vector<ColliderBox>& boxes) {

        float least = 1e9f;
        for (const auto& box : boxes) {
            Vector3 p = point;
            p.sub(box.center).applyQuaternion(Quaternion(-box.rotation.x, -box.rotation.y, -box.rotation.z, box.rotation.w));
            const float x = std::max(std::abs(p.x) - box.size.x * 0.5f, 0.f);
            const float y = std::max(std::abs(p.y) - box.size.y * 0.5f, 0.f);
            const float z = std::max(std::abs(p.z) - box.size.z * 0.5f, 0.f);
            least = std::min(least, std::sqrt(x * x + y * y + z * z));
        }
        return least;
    }

    std::vector<Ladder::Params> several() {

        std::vector<Ladder::Params> out;
        for (const auto kind : {Kind::Steel, Kind::Aluminium, Kind::Timber}) {
            Ladder::Params p;
            p.kind = kind;
            out.push_back(p);
            p.height = 5.f;
            p.lean = 12.f;
            p.cage = true;
            out.push_back(p);
            out.push_back(Ladder::Params::leaning(3.3f, kind));
        }
        return out;
    }

}// namespace

TEST_CASE("the rungs are evenly spaced, and the last one is level with the landing") {

    for (const auto& p : several()) {
        const auto ladder = Ladder::create(p);
        const auto& rungs = ladder->rungs();
        REQUIRE(rungs.size() >= 8);
        CHECK_THAT(ladder->spacing(), WithinAbs(p.pitch, 0.02));
        for (std::size_t i = 1; i < rungs.size(); ++i) CHECK_THAT(rungs[i].distanceTo(rungs[i - 1]), WithinAbs(ladder->spacing(), 1e-4));
        // the first step up is as high as the others
        CHECK_THAT(rungs[0].y + ladder->rungRadius(), WithinAbs(rungs[1].y - rungs[0].y, 1e-4));
        if (p.rails) CHECK_THAT(rungs.back().y + ladder->rungRadius(), WithinAbs(p.height, 1e-4));
        else CHECK(rungs.back().y < p.height - 0.2f);
        const float top = rungs.back().y - rungs.front().y;
        CHECK_THAT(rungs.front().z - rungs.back().z, WithinAbs(top * std::tan(p.lean * math::DEG2RAD), 1e-3));// away from the climber
    }
}

TEST_CASE("a ladder's meshes are sound, stand on the floor and end where they should") {

    for (const auto& p : several()) {
        INFO("kind " << static_cast<int>(p.kind) << " height " << p.height << " rails " << p.rails);
        const auto ladder = Ladder::create(p);
        float low = 1e9f, high = -1e9f;
        std::size_t vertices = 0;
        eachMesh(*ladder, [&](const Mesh& mesh) {
            CHECK(badTriangles(*mesh.geometry()) == 0);
            const auto& at = mesh.geometry()->getAttribute<float>("position")->array();
            vertices += at.size() / 3;
            for (std::size_t i = 0; i < at.size(); i += 3) {
                low = std::min(low, at[i + 1]);
                high = std::max(high, at[i + 1]);
            }
        });
        CHECK_THAT(low, WithinAbs(0., 0.02));
        const float top = p.rails ? p.height + Ladder::railHeight + Ladder::railRadius : p.height;
        CHECK(high > top - 0.04f);
        // the hoops of a cage are square to a ladder that leans, so they rise away from it
        CHECK(high < top + 0.04f + (p.cage ? 0.8f * std::sin(p.lean * math::DEG2RAD) : 0.f));
        CHECK(vertices > 500);
        CHECK(vertices < 60000);
    }
}

TEST_CASE("the same params give the same ladder") {

    Ladder::Params p;
    p.cage = true;
    const auto a = Ladder::create(p), b = Ladder::create(p);
    CHECK(a->params() == b->params());
    REQUIRE(a->children.size() == b->children.size());
    std::vector<const Mesh*> meshes;
    eachMesh(*b, [&](const Mesh& m) { meshes.push_back(&m); });
    std::size_t i = 0;
    eachMesh(*a, [&](const Mesh& m) {
        CHECK(m.geometry()->getAttribute<float>("position")->array() == meshes[i++]->geometry()->getAttribute<float>("position")->array());
    });
}

TEST_CASE("the colliders cover the ladder and leave its middle free") {

    for (const auto& p : several()) {
        INFO("kind " << static_cast<int>(p.kind) << " height " << p.height << " rails " << p.rails);
        const auto ladder = Ladder::create(p);
        const auto boxes = ladder->colliders();
        float most = 0.f;
        eachMesh(*ladder, [&](const Mesh& mesh) {
            if (mesh.name == "fittings") return;// brackets, and the bends of the handrails
            const auto& at = mesh.geometry()->getAttribute<float>("position")->array();
            for (unsigned int i = 0; i < at.size() / 3; i += 5) {
                const auto v = row(at, i);
                if (std::abs(v.x) < 0.5f * p.width && v.z < 0.05f) most = std::max(most, outside(v, boxes));
            }
        });
        CHECK(most < 0.03f);
        // where the climber's body goes
        const auto& rungs = ladder->rungs();
        for (const auto& r : rungs) CHECK(outside(r + Vector3(0.f, 0.f, 0.4f), boxes) > 0.15f);
    }
}
