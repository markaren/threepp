#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/utils/BVH.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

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

    // How many rays, from above and from all sides, find a hole in `far` that `near` has not: they get 3 cm farther there than
    // anywhere within 12 mm of them in the other, a pixel at 12 m. A slit of some millimetres does not count.
    int holes(const BufferGeometry& near, const BufferGeometry& far) {

        BVH detailed, simple;
        detailed.build(near);
        simple.build(far);
        const auto middle = near.boundingBox->getCenter();
        const float half = 0.5f * near.boundingBox->getSize().length();
        int found = 0;
        for (const Vector3& way : {Vector3(1, 0, 0), Vector3(-1, 0, 0), Vector3(0, 0, 1), Vector3(0, 0, -1), Vector3(0, -1, 0.01f),
                                   Vector3(1, -0.6f, 0.7f), Vector3(-0.8f, -0.5f, 1), Vector3(0.9f, -0.4f, -1), Vector3(-1, -0.7f, -0.6f)}) {
            const auto ahead = Vector3(way).normalize();
            Vector3 right, up;
            right.crossVectors(ahead, Vector3(0, 1, 0)).normalize();
            up.crossVectors(right, ahead);
            const auto depth = [&](const BVH& in, float u, float v) {
                const auto hit = in.raycast(Ray(middle + right * u + up * v - ahead * (2.f * half), ahead), 4.f * half);
                return hit ? hit->distance : 4.f * half;
            };
            constexpr int n = 80;
            for (int k = 0; k < n * n; ++k) {
                const float u = (2.f * (static_cast<float>(k % n) + 0.5f) / n - 1.f) * half, v = (2.f * (static_cast<float>(k / n) + 0.5f) / n - 1.f) * half;
                float least = depth(simple, u, v), most = depth(detailed, u, v);
                for (int i = 0; i < 8 && least > most + 0.03f; ++i) {
                    const float c = std::cos(0.25f * math::PI * static_cast<float>(i)), s = std::sin(0.25f * math::PI * static_cast<float>(i));
                    least = std::min(least, depth(simple, u + 0.004f * c, v + 0.004f * s));
                    most = std::max(most, depth(detailed, u + 0.012f * c, v + 0.012f * s));
                }
                if (least > most + 0.03f) ++found;
            }
        }
        return found;
    }

    // The instanced meshes of a child of a rack, the one that is drawn close to first.
    std::vector<const InstancedMesh*> levels(const Object3D& child) {

        const auto* lod = child.as<LOD>();
        if (!lod) return {child.as<InstancedMesh>()};
        std::vector<const InstancedMesh*> out;
        for (const auto& level : lod->getLevels()) out.push_back(level.object->as<InstancedMesh>());
        return out;
    }

    std::map<std::string, std::size_t> instances(const PalletRack& rack) {

        std::map<std::string, std::size_t> out;
        for (const auto* child : rack.children) out[child->name] += levels(*child).at(0)->count();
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

TEST_CASE("The label on a pallet's cartons stays on them when they come loose") {

    // How large it is, by its place in the picture of the packaging, and whether it looks away from the carton it is on.
    const auto labels = [](const BufferGeometry& g, const Box3* carton) {
        const auto &p = g.getAttribute<float>("position")->array(), &uv = g.getAttribute<float>("uv")->array();
        const auto& index = g.getIndex()->array();
        const auto in = [&](unsigned int i) { return uv[2 * i] > 1792.f / 2048.f && uv[2 * i + 1] < 1.f - 768.f / 2048.f && uv[2 * i + 1] > 1.f - 1136.f / 2048.f; };
        float area = 0.f;
        for (std::size_t t = 0; t < index.size(); t += 3) {
            if (!in(index[t]) || !in(index[t + 1]) || !in(index[t + 2])) continue;
            const Vector3 a = row(p, index[t]);
            Vector3 n;
            n.crossVectors(row(p, index[t + 1]) - a, row(p, index[t + 2]) - a);
            area += 0.5f * n.length();
            if (!carton) continue;
            n.normalize();
            const auto off = a - carton->getCenter(), half = carton->getSize() * 0.5f;
            CHECK_THAT(std::abs(n.x) > 0.5f ? off.x * n.x - half.x : off.z * n.z - half.z, WithinAbs(0., 0.004));
        }
        return area;
    };
    int found = 0, kept = 0, torn = 0;
    for (std::uint64_t seed = 0; seed < 60; ++seed) {
        INFO("seed " << seed);
        const auto pieces = makeLoadPieces(LoadKind::Cartons, 1.2f, seed);
        if (pieces.empty()) continue;
        const float whole = labels(*makeLoadGeometry(LoadKind::Cartons, 1.2f, seed), nullptr);
        float area = 0.f;
        int on = 0;
        for (const auto& piece : pieces) {
            const float is = labels(*piece.geometry, &*piece.geometry->boundingBox);
            area += is;
            on += is > 0.f;
        }
        CHECK(area < 1.02f * whole + 1e-6f);
        found += whole > 0.f;
        kept += area > 0.97f * whole && whole > 0.f;
        torn += on > 2;
    }
    CHECK(found > 15);
    // Not where the cartons behind it have been taken from the top layer.
    CHECK(kept > 0.8f * static_cast<float>(found));
    CHECK(torn > 5);
}

TEST_CASE("A load in pieces looks the same as in one, and each piece has all of its sides") {

    int strapped = 0, stacks = 0;
    for (const auto kind : {LoadKind::Cartons, LoadKind::Crates, LoadKind::Sacks, LoadKind::EmptyPallets}) {
        for (std::uint64_t seed = 0; seed < 12; ++seed) {
            INFO("kind " << static_cast<int>(kind) << ", seed " << seed);
            std::vector<ColliderBox> boxes;
            const auto load = makeLoadGeometry(kind, 1.2f, seed, &boxes);
            const auto pieces = makeLoadPieces(kind, 1.2f, seed);
            if (pieces.empty()) {
                CHECK(kind == LoadKind::Cartons);
                ++strapped;
                continue;
            }
            ++stacks;
            BufferGeometry all;
            std::vector<float> positions;
            std::vector<unsigned int> index;
            float weight = 0.f, whole = 0.f, below = 0.f;
            std::set<const BufferGeometry*> own;
            for (const auto& box : boxes) whole += box.density * box.size.x * box.size.y * box.size.z;
            for (const auto& piece : pieces) {
                own.insert(piece.geometry.get());
                CHECK(badTriangles(*piece.geometry) == 0);
                // From below, so that each finds what it stands on.
                CHECK(piece.position.y >= below);
                below = std::max(below, piece.position.y);
                const auto& drawn = *piece.geometry->boundingBox;
                Box3 solid;
                for (const auto& box : piece.colliders) {
                    weight += box.density * box.size.x * box.size.y * box.size.z;
                    solid.expandByPoint(box.center - box.size * 0.5f);
                    solid.expandByPoint(box.center + box.size * 0.5f);
                }
                // A sack gives way at its rims.
                CHECK(solid.min().distanceTo(drawn.min()) < (kind == LoadKind::Sacks ? 0.075f : 0.03f));
                CHECK(solid.max().distanceTo(drawn.max()) < (kind == LoadKind::Sacks ? 0.075f : 0.03f));
                // Closed: a ray at its middle from any side ends on the piece, before its far side.
                BVH bvh;
                bvh.build(*piece.geometry);
                const auto middle = drawn.getCenter();
                for (const Vector3& way : {Vector3(1, 0, 0), Vector3(-1, 0, 0), Vector3(0, 0, 1), Vector3(0, 0, -1), Vector3(0, 1, 0), Vector3(0, -1, 0)}) {
                    // Between a pallet's boards, and into an open crate, it goes on.
                    if (kind == LoadKind::EmptyPallets || (kind == LoadKind::Crates && way.y < 0)) continue;
                    const auto hit = bvh.raycast(Ray(middle - way * 2.f + Vector3(0.01f, 0.f, 0.013f), way), 4.f);
                    REQUIRE(hit);
                    CHECK(hit->distance < 2.f);
                }

                Matrix4 at;
                at.makeRotationY(piece.yaw).setPosition(piece.position);
                const auto first = static_cast<unsigned int>(positions.size() / 3);
                const auto& p = piece.geometry->getAttribute<float>("position")->array();
                for (unsigned int i = 0; i < p.size() / 3; ++i) {
                    const auto v = row(p, i).applyMatrix4(at);
                    positions.insert(positions.end(), {v.x, v.y, v.z});
                }
                for (const auto i : piece.geometry->getIndex()->array()) index.push_back(first + i);
            }
            CHECK(own.size() == pieces.size());
            CHECK_THAT(weight / whole, WithinAbs(1., 0.06));
            all.setAttribute("position", FloatBufferAttribute::create(positions, 3));
            all.setIndex(index);
            all.computeBoundingBox();
            if (seed < 4) {
                // Of 57600 rays, some go between the stacks and the sacks, where the load in one is filled with dark.
                CHECK(holes(*load, all) <= (kind == LoadKind::Sacks ? 300 : kind == LoadKind::Crates ? 10 : 0));
                CHECK_THAT(all.boundingBox->max().y, WithinAbs(load->boundingBox->max().y, 0.005));
            }
        }
    }
    CHECK(strapped > 0);
    CHECK(stacks > 40);
    CHECK(makeLoadPieces(LoadKind::None, 1.2f).empty());
    CHECK(makeLoadPieces(LoadKind::Cartons, 0.05f).empty());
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
        INFO(child->name);
        const auto forms = levels(*child);
        REQUIRE(forms.size() == (child->name == "feet" ? 1 : 2));
        for (const auto* mesh : forms) {
            REQUIRE(mesh);
            CHECK(mesh->count() == forms[0]->count());
            CHECK(badTriangles(*mesh->geometry()) == 0);
        }
    }
}

TEST_CASE("From afar a rack has fewer triangles in the same places") {

    const auto extent = [](const BufferGeometry& g) { return std::pair(g.boundingBox->min(), g.boundingBox->max()); };
    const auto triangles = [](const BufferGeometry& g) { return g.getIndex()->count() / 3; };
    const auto compare = [&](const BufferGeometry& near, const BufferGeometry& far, float off) {
        CHECK(triangles(far) * 3 < triangles(near) * (triangles(near) > 200 ? 1.1f : 3.f));
        CHECK(badTriangles(far) == 0);
        const auto [low, high] = extent(near);
        const auto [farLow, farHigh] = extent(far);
        CHECK(low.distanceTo(farLow) < off);
        CHECK(high.distanceTo(farHigh) < off);
    };
    for (const auto kind : {LoadKind::Cartons, LoadKind::Crates, LoadKind::Sacks, LoadKind::EmptyPallets}) {
        for (std::uint64_t seed = 0; seed < 12; ++seed) {
            INFO("kind " << static_cast<int>(kind) << " seed " << seed);
            const auto near = makeLoadGeometry(kind, 1.2f, seed), far = makeLoadGeometry(kind, 1.2f, seed, nullptr, true);
            compare(*near, *far, 0.01f);
            if (seed < 5) CHECK(holes(*near, *far) == 0);
        }
    }

    PalletRack::Params p;
    p.runs = {{0.f, 0.f, 0.f, 6}, {30.f, 5.f, 0.5f, 6}};
    const auto rack = PalletRack::create(p);
    rack->position.set(3.f, 0.f, -2.f);
    rack->updateMatrixWorld(true);
    PerspectiveCamera camera;
    math::Rng rng(3);
    std::size_t seen = 0;
    std::map<const Object3D*, bool> before;
    for (int k = 0; k < 200; ++k) {
        camera.position.set(rng.nextFloat(-25.f, 55.f), rng.nextFloat(0.5f, 8.f), rng.nextFloat(-25.f, 25.f));
        camera.updateMatrixWorld(true);
        for (auto* child : rack->children) {
            auto* lod = child->as<LOD>();
            if (!lod) continue;
            INFO(child->name);
            lod->update(camera);
            const auto forms = levels(*child);
            const bool far = lod->getCurrentLevel() == 1;
            CHECK(forms[0]->visible != far);
            CHECK(forms[1]->visible == far);
            // Always the same mesh: a renderer keeps what it has drawn once.
            CHECK(child->children.at(0)->visible);
            if (k == 0 || far != before[child]) compare(*forms[0]->geometry(), *forms[1]->geometry(), 0.012f);
            if (k == 0) CHECK(holes(*forms[0]->geometry(), *forms[1]->geometry()) == 0);
            before[child] = far;
            // The nearest that an instance's box comes.
            float nearest = 1e9f;
            for (std::size_t i = 0; i < forms[0]->count(); ++i) {
                Matrix4 m, other;
                forms[0]->getMatrixAt(i, m);
                forms[1]->getMatrixAt(i, other);
                CHECK(m.elements == other.elements);
                m.premultiply(*rack->matrixWorld);
                nearest = std::min(nearest, Box3(*forms[0]->geometry()->boundingBox).applyMatrix4(m).distanceToPoint(camera.position));
            }
            const float from = child->name == "uprights" ? 20.f : 12.f;
            if (far) ++seen;
            if (far) CHECK(nearest > 0.91f * from);
            // Another run's distance does not count, nor its own origin's.
            if (nearest > from + 8.f) CHECK(far);
        }
    }
    CHECK(seen > 500);

    // A copy goes by the origin and is no nearer for it. It has both levels right, also of what was far away.
    camera.position.set(0.f, 2.f, 200.f);
    camera.updateMatrixWorld(true);
    for (auto* child : rack->children) {
        if (auto* lod = child->as<LOD>()) lod->update(camera);
    }
    const auto copy = rack->clone();
    copy->updateMatrixWorld(true);
    for (auto* each : copy->children) {
        const auto* lod = each->as<LOD>();
        if (!lod) continue;
        INFO(each->name);
        REQUIRE(lod->getLevels().size() == 2);
        CHECK(lod->getLevels()[0].distance == 0.f);
        CHECK(levels(*each).at(1)->visible);
        compare(*levels(*each).at(0)->geometry(), *levels(*each).at(1)->geometry(), 0.012f);
        float reach = 0.f;
        const auto* near = levels(*each).at(0);
        for (std::size_t i = 0; i < near->count(); ++i) {
            Matrix4 m;
            near->getMatrixAt(i, m);
            const auto box = Box3(*near->geometry()->boundingBox).applyMatrix4(m);
            for (const auto& corner : {box.min(), box.max()}) reach = std::max(reach, corner.length());
        }
        CHECK(lod->getLevels()[1].distance > reach + 11.f);
    }

    // One that is moved is moved in both, and is what the distance is measured to. So is one that is taken away.
    auto& child = *rack->children.at(rack->stock().front().child);
    auto& mesh = *child.children.at(0)->as<InstancedMesh>();
    mesh.setMatrixAt(0, Matrix4().makeTranslation(0.f, 0.f, 90.f));
    mesh.instanceMatrix()->needsUpdate();
    camera.position.set(3.f, 1.f, 91.f);
    camera.updateMatrixWorld(true);
    child.as<LOD>()->update(camera);
    CHECK(child.as<LOD>()->getCurrentLevel() == 0);
    for (const auto* level : levels(child)) {
        Matrix4 follows;
        level->getMatrixAt(0, follows);
        CHECK(follows[14] == 90.f);
    }
    mesh.setMatrixAt(0, Matrix4().makeTranslation(0.f, 0.f, 0.f));
    mesh.instanceMatrix()->needsUpdate();
    mesh.setCount(1);
    child.as<LOD>()->update(camera);
    CHECK(child.as<LOD>()->getCurrentLevel() == 1);
    for (const auto* level : levels(child)) CHECK(level->count() == 1);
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
        INFO(child->name);
        if (child->name == "pallets" || child->name == "loads") continue;
        // The foot plates' edges and the beams' connectors stand out from the boxes.
        for (const auto* mesh : levels(*child)) CHECK(farthest(*mesh, steel) < (child->name == "feet" ? 0.05f : 0.02f));
    }
    // The steel stops at the uprights: a pallet's place is clear of it.
    for (const auto& place : rack->places()) CHECK(outside(Vector3(place.position).add({0, 0.4f, 0}), steel) > 0.2f);

    std::vector<int> drawn(rack->places().size());
    REQUIRE_FALSE(rack->stock().empty());
    for (const auto& stock : rack->stock()) {
        const auto* mesh = levels(*rack->children.at(stock.child)).at(0);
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
