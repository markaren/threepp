#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>

using namespace threepp;
using namespace threepp::industrial;
using Catch::Matchers::WithinAbs;

namespace {

    Vector3 row(const std::vector<float>& from, unsigned int i) {

        return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]};
    }

    // Triangles with an area whose winding disagrees with their vertices' normals, and normals that
    // are not of unit length.
    std::size_t badTriangles(const BufferGeometry& g) {

        const auto& p = g.getAttribute<float>("position")->array();
        const auto& n = g.getAttribute<float>("normal")->array();
        const auto& index = g.getIndex()->array();
        std::size_t bad = 0;
        for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
            const auto a = row(p, index[i]);
            auto ab = row(p, index[i + 1]), ac = row(p, index[i + 2]);
            ab.sub(a);
            ac.sub(a);
            Vector3 face;
            face.crossVectors(ab, ac);
            auto sum = row(n, index[i]);
            sum.add(row(n, index[i + 1])).add(row(n, index[i + 2]));
            const bool turned = face.length() > 1e-12f && face.dot(sum) <= 0.f;
            const bool scaled = std::abs(row(n, index[i]).length() - 1.f) > 1e-3f;
            if (turned || scaled) ++bad;
        }
        return bad;
    }

    std::map<std::string, std::size_t> instances(const PalletRack& rack) {

        std::map<std::string, std::size_t> out;
        for (const auto* child : rack.children) {
            if (const auto* mesh = dynamic_cast<const InstancedMesh*>(child)) out[mesh->name] += mesh->count();
        }
        return out;
    }

    // How far a point is outside the nearest of the boxes, 0 inside one.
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

    // The farthest that a vertex of an instanced mesh is outside the boxes.
    float farthest(const InstancedMesh& mesh, const std::vector<ColliderBox>& boxes) {

        float most = 0.f;
        const auto& p = mesh.geometry()->getAttribute<float>("position")->array();
        for (std::size_t i = 0; i < mesh.count(); ++i) {
            Matrix4 m;
            mesh.getMatrixAt(i, m);
            for (unsigned int k = 0; k < p.size() / 3; k += 7) most = std::max(most, outside(row(p, k).applyMatrix4(m), boxes));
        }
        return most;
    }

    float mass(const std::vector<ColliderBox>& boxes) {

        float sum = 0.f;
        for (const auto& b : boxes) sum += b.density * b.size.x * b.size.y * b.size.z;
        return sum;
    }

}// namespace

TEST_CASE("A pallet has the size of an EUR pallet") {

    for (const std::uint64_t seed : {0, 1, 2}) {
        const auto g = makePalletGeometry(seed);
        Vector3 size;
        g->boundingBox->getSize(size);
        // Its boards lie up to a few millimetres out of place, never up or down.
        CHECK_THAT(size.x, WithinAbs(kPalletLength, 0.012));
        CHECK_THAT(size.y, WithinAbs(kPalletHeight, 1e-5));
        CHECK_THAT(size.z, WithinAbs(kPalletWidth, 0.012));
        CHECK_THAT(g->boundingBox->min().y, WithinAbs(0., 1e-5));
        CHECK(badTriangles(*g) == 0);
    }
}

TEST_CASE("Goods stay on their pallet and under the height given") {

    for (const auto kind : {LoadKind::Cartons, LoadKind::Crates, LoadKind::Sacks, LoadKind::EmptyPallets}) {
        for (std::uint64_t seed = 0; seed < 12; ++seed) {
            INFO("kind " << static_cast<int>(kind) << " seed " << seed);
            const auto g = makeLoadGeometry(kind, 1.2f, seed);
            REQUIRE(g);
            const auto& box = *g->boundingBox;
            CHECK(box.min().y > -0.02f);
            CHECK(box.max().y <= 1.2f + 1e-3f);
            CHECK(box.max().y > 0.1f);
            CHECK(std::max(box.max().x, -box.min().x) < kPalletLength * 0.5f + 0.04f);
            CHECK(std::max(box.max().z, -box.min().z) < kPalletWidth * 0.5f + 0.04f);
            CHECK(badTriangles(*g) == 0);
        }
        CHECK_FALSE(makeLoadGeometry(kind, 0.05f, 1));
    }
    CHECK_FALSE(makeLoadGeometry(LoadKind::None, 1.2f, 1));
}

TEST_CASE("The same seed gives the same goods, another seed others") {

    const auto positions = [](std::uint64_t seed) {
        return makeLoadGeometry(LoadKind::Cartons, 1.2f, seed)->getAttribute<float>("position")->array();
    };
    CHECK(positions(3) == positions(3));
    CHECK(positions(3) != positions(4));
}

TEST_CASE("A rack has a frame more than bays and a pair of beams per level") {

    PalletRack::Params p;
    p.bays = 4;
    p.levels = 3;
    p.fill = 1.f;
    const auto rack = PalletRack::create(p);
    auto count = instances(*rack);
    CHECK(count["uprights"] == 10);
    CHECK(count["bracing"] == 5);
    CHECK(count["guards"] == 5);
    CHECK(count["beams"] == 24);
    CHECK(count["labels"] == 36);
    CHECK(count["pallets"] == 48);// three to a bay, on the floor and on three levels
    CHECK(count["loads"] == 48);
    CHECK(rack->places().size() == 48);
    CHECK_THAT(rack->length(), WithinAbs(4 * 2.8 + 0.1, 1e-4));

    for (const auto* child : rack->children) {
        const auto* mesh = dynamic_cast<const InstancedMesh*>(child);
        REQUIRE(mesh);
        INFO(mesh->name);
        CHECK(badTriangles(*mesh->geometry()) == 0);
    }
}

TEST_CASE("Pallets stand clear of each other, of the uprights and of the beams above") {

    PalletRack::Params p;
    p.bays = 3;
    p.fill = 1.f;
    for (std::uint64_t seed = 1; seed < 6; ++seed) {
        p.seed = seed;
        const auto rack = PalletRack::create(p);
        const auto& places = rack->places();
        for (std::size_t i = 0; i < places.size(); ++i) {
            const auto& a = places[i];
            CHECK_THAT(a.position.y, WithinAbs(a.level * p.levelHeight, 1e-5));
            CHECK(a.position.y + kPalletHeight + a.loadHeight < (a.level + 1) * p.levelHeight - 0.11f);
            // Half its width along the aisle, and what its turn adds.
            const float half = kPalletWidth * 0.5f * std::abs(std::sin(a.yaw)) + kPalletLength * 0.5f * std::abs(std::cos(a.yaw));
            const float middle = (static_cast<float>(a.bay) - 1.f) * (p.bayWidth + 0.1f);
            CHECK(a.position.x - half > middle - p.bayWidth * 0.5f);
            CHECK(a.position.x + half < middle + p.bayWidth * 0.5f);
            if (a.column > 0) CHECK(a.position.x - places[i - 1].position.x > 2 * half);
        }
    }
}

TEST_CASE("Fill, floor and guards can be left out") {

    PalletRack::Params p;
    p.fill = 0.f;
    p.guards = false;
    p.floorPallets = false;
    const auto rack = PalletRack::create(p);
    auto count = instances(*rack);
    CHECK(count["pallets"] == 0);
    CHECK(count["loads"] == 0);
    CHECK(count["guards"] == 0);
    CHECK(rack->places().size() == 18);
    CHECK(std::none_of(rack->places().begin(), rack->places().end(), [](const auto& a) { return a.occupied || a.level == 0; }));
    CHECK(PalletRack::palletsPerBay(1.8f) == 2);
    CHECK(PalletRack::palletsPerBay(3.6f) == 4);
}

TEST_CASE("A pallet's colliders hold its boards and its goods, and leave the fork openings free") {

    const auto pallet = palletColliders();
    CHECK_THAT(mass(pallet), WithinAbs(25., 0.05));
    // The middle of each opening, from the short side and from the long one.
    for (const float s : {-1.f, 1.f}) {
        for (const float along : {-0.6f, -0.3f, 0.f, 0.3f, 0.6f}) CHECK(outside({along, 0.061f, s * 0.186f}, pallet) > 0.03f);
        for (const float across : {-0.4f, -0.2f, 0.f, 0.2f, 0.4f}) CHECK(outside({s * 0.264f, 0.061f, across}, pallet) > 0.03f);
    }

    for (const auto kind : {LoadKind::None, LoadKind::Cartons, LoadKind::Crates, LoadKind::Sacks, LoadKind::EmptyPallets}) {
        for (std::uint64_t seed = 0; seed < 12; ++seed) {
            INFO("kind " << static_cast<int>(kind) << " seed " << seed);
            const auto boxes = palletColliders(kind, 1.2f, seed);
            CHECK((boxes.size() > pallet.size()) == (kind != LoadKind::None));
            const auto group = createPallet(kind, 1.2f, seed);
            float most = 0.f, top = 0.f, boxTop = 0.f;
            for (const auto* child : group->children) {
                const auto& p = child->geometry()->getAttribute<float>("position")->array();
                for (unsigned int k = 0; k < p.size() / 3; ++k) {
                    const auto v = row(p, k).add(child->position);
                    most = std::max(most, outside(v, boxes));
                    top = std::max(top, v.y);
                }
            }
            for (const auto& box : boxes) boxTop = std::max(boxTop, box.center.y + box.size.y * 0.5f);
            CHECK(most < 0.04f);
            CHECK_THAT(boxTop, WithinAbs(top, 0.02));
        }
    }
}

TEST_CASE("A rack's colliders hold its steel, and its places the pallets on them") {

    PalletRack::Params p;
    p.bays = 3;
    const auto rack = PalletRack::create(p);
    const auto steel = rack->colliders();
    for (const auto* child : rack->children) {
        const auto* mesh = dynamic_cast<const InstancedMesh*>(child);
        INFO(mesh->name);
        if (mesh->name == "pallets" || mesh->name == "loads") continue;
        // The foot plates' edges and the beams' connectors stand out from the boxes.
        CHECK(farthest(*mesh, steel) < (mesh->name == "feet" ? 0.05f : 0.02f));
    }
    // The steel stops at the uprights: a pallet's place is clear of it.
    for (const auto& place : rack->places()) CHECK(outside(Vector3(place.position).add({0, 0.4f, 0}), steel) > 0.2f);

    std::vector<int> drawn(rack->places().size());
    REQUIRE_FALSE(rack->stock().empty());
    for (const auto& stock : rack->stock()) {
        const auto* mesh = dynamic_cast<const InstancedMesh*>(rack->children.at(stock.child));
        REQUIRE(mesh);
        REQUIRE(mesh->count() == stock.places.size());
        for (std::size_t i = 0; i < stock.places.size(); ++i) {
            const auto& place = rack->places().at(stock.places[i]);
            ++drawn[stock.places[i]];
            Matrix4 m, turn;
            mesh->getMatrixAt(i, m);
            Matrix4 expected;
            expected.makeTranslation(place.position.x, place.position.y, place.position.z).multiply(turn.makeRotationY(place.yaw));
            for (unsigned int k = 0; k < 16; ++k) CHECK_THAT(m[k], WithinAbs(expected[k], 1e-5));
            const auto& v = mesh->geometry()->getAttribute<float>("position")->array();
            float most = 0.f;
            for (unsigned int k = 0; k < v.size() / 3; k += 5) most = std::max(most, outside(row(v, k), place.colliders));
            CHECK(most < 0.04f);
        }
    }
    for (std::size_t i = 0; i < drawn.size(); ++i) {
        const auto& place = rack->places()[i];
        CHECK(drawn[i] == (place.occupied ? 1 : 0) + (place.load == LoadKind::None ? 0 : 1));
        CHECK(place.colliders.empty() == !place.occupied);
    }
}

TEST_CASE("A rack of several runs has each of them where it was put") {

    PalletRack::Params p;
    p.levels = 2;
    p.clearance = 0.15f;
    p.labels = false;
    p.runs = {{0.f, 0.f, 0.f, 2}, {5.f, 3.f, -0.5f * math::PI, 3}};
    const auto rack = PalletRack::create(p);
    CHECK(rack->runs() == p.runs);
    REQUIRE(rack->places().size() == (2 + 3) * 3 * 3);
    CHECK_FALSE(instances(*rack).contains("labels"));

    // The second is as one alone would be, moved there.
    auto single = p;
    single.runs.clear();
    single.bays = 3;
    const auto alone = PalletRack::create(single);
    REQUIRE(alone->runs().size() == 1);
    Matrix4 stand;
    stand.makeRotationY(-0.5f * math::PI).setPosition(5.f, 0.f, 3.f);
    const auto steel = rack->colliders(), one = alone->colliders();
    REQUIRE(steel.size() > one.size());
    for (std::size_t i = 0; i < one.size(); ++i) {
        const auto& box = steel[steel.size() - one.size() + i];
        CHECK(box.center.distanceTo(Vector3(one[i].center).applyMatrix4(stand)) < 1e-4f);
        CHECK(box.size.distanceTo(one[i].size) < 1e-5f);
    }
    std::size_t next = 0;
    for (const auto& place : rack->places()) {
        if (place.run == 0) continue;
        const auto& like = alone->places().at(next++);
        CHECK(place.bay == like.bay);
        CHECK(place.level == like.level);
        CHECK(place.column == like.column);
        CHECK(place.position.distanceTo(Vector3(like.position).applyMatrix4(stand)) < 0.06f);// as crooked as they are put down
    }
    CHECK(next == alone->places().size());

    // The goods leave the room asked for under the beam above.
    for (const auto& place : rack->places()) CHECK(place.loadHeight <= p.levelHeight - 0.11f - kPalletHeight - p.clearance + 1e-3f);
}
