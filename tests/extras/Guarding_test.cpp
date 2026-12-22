// Safety fences and guard rails.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/GuardRail.hpp"
#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/extras/industrial/SafetyFence.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

using namespace threepp;
using threepp::industrial::ColliderBox;
using threepp::industrial::GuardRail;
using threepp::industrial::Ladder;
using threepp::industrial::SafetyFence;
using Catch::Matchers::WithinAbs;
using Way = SafetyFence::Opening;

namespace {

    Vector3 row(const std::vector<float>& from, unsigned int i) {

        return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]};
    }

    // Every triangle of the object's meshes as seen from close by, with the name of its mesh.
    void eachTriangle(Object3D& object, const std::function<void(const std::string&, const Vector3&, const Vector3&, const Vector3&)>& f) {

        object.updateMatrixWorld(true);
        object.traverse([&](Object3D& child) {
            const auto* mesh = dynamic_cast<const Mesh*>(&child);
            if (!mesh || mesh->name == "wires from afar") return;
            const auto* many = dynamic_cast<const InstancedMesh*>(mesh);
            const auto& p = mesh->geometry()->getAttribute<float>("position")->array();
            const auto& index = mesh->geometry()->getIndex()->array();
            for (std::size_t k = 0; k < (many ? many->count() : 1); ++k) {
                Matrix4 m;
                if (many) many->getMatrixAt(k, m);
                m.premultiply(*mesh->matrixWorld);
                for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                    f(mesh->name, row(p, index[i]).applyMatrix4(m), row(p, index[i + 1]).applyMatrix4(m), row(p, index[i + 2]).applyMatrix4(m));
                }
            }
        });
    }

    // Triangles whose winding disagrees with their vertices' normals, normals not of unit length, and
    // numbers that are none.
    std::size_t badTriangles(Object3D& object) {

        std::size_t bad = 0;
        object.traverseType<Mesh>([&](Mesh& each) {
            const auto* mesh = &each;
            const auto& p = mesh->geometry()->getAttribute<float>("position")->array();
            const auto& n = mesh->geometry()->getAttribute<float>("normal")->array();
            const auto& index = mesh->geometry()->getIndex()->array();
            for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                const auto a = row(p, index[i]);
                Vector3 face;
                face.crossVectors(row(p, index[i + 1]).sub(a), row(p, index[i + 2]).sub(a));
                auto sum = row(n, index[i]);
                sum.add(row(n, index[i + 1])).add(row(n, index[i + 2]));
                const bool sound = std::isfinite(face.length()) && std::abs(row(n, index[i]).length() - 1.f) < 1e-3f;
                if (!sound || (face.length() > 1e-10f && face.dot(sum) <= 0.f)) ++bad;
            }
        });
        return bad;
    }

    Box3 bounds(Object3D& object) {

        Box3 out;
        out.makeEmpty();
        eachTriangle(object, [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
            for (const auto& v : {a, b, c}) out.expandByPoint(v);
        });
        return out;
    }

    // Whether any part goes through a box.
    int inside(Object3D& object, const Box3& box) {

        int n = 0;
        eachTriangle(object, [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
            Box3 t;
            t.makeEmpty();
            for (const auto& v : {a, b, c}) t.expandByPoint(v);
            if (t.intersectsBox(box)) ++n;
        });
        return n;
    }

    std::vector<SafetyFence::Params> fences() {

        std::vector<SafetyFence::Params> out(1);
        auto cell = SafetyFence::Params::cell(6.8f, 4.5f);
        cell.openings = {Way{Way::Kind::Gap, 1, 0.9f, 1.f, 1.35f}, Way{Way::Kind::DoubleDoor, 1, 3.05f, 1.8f, 0.f, 0.6f},
                         Way{Way::Kind::SlidingDoor, 2, 2.f, 1.8f, 0.f, 0.5f}, Way{Way::Kind::Door, 3, 1.4f, 0.9f, 0.f, 1.f, true}};
        for (const auto infill : {SafetyFence::Infill::Mesh, SafetyFence::Infill::Clear, SafetyFence::Infill::Sheet}) {
            cell.infill = infill;
            out.push_back(cell);
        }
        SafetyFence::Params bent;
        bent.path = {{0.f, 0.f}, {3.f, 0.f}, {5.f, 1.5f}, {5.5f, 5.f}};
        bent.height = 1.4f;
        out.push_back(bent);
        return out;
    }

    std::vector<GuardRail::Params> rails() {

        std::vector<GuardRail::Params> out(1);
        GuardRail::Params deck;
        deck.path = {{3.f, -2.f}, {3.f, 0.f}, {0.f, 0.f}, {0.f, -2.f}};
        deck.openings = {{1, 0.8f, 1.1f, true, 0.5f}, {1, 2.3f, GuardRail::ladderOpening}};
        out.push_back(deck);
        deck.closed = true;
        out.push_back(deck);
        deck.openings.clear();
        out.push_back(deck);
        for (const int beams : {1, 2}) {
            auto barrier = GuardRail::Params::barrier(beams);
            barrier.path = {{0.f, 0.f}, {5.f, 0.f}, {5.f, -3.f}, {7.f, -5.f}};
            barrier.openings = {{0, 2.5f, 1.2f}};
            out.push_back(barrier);
        }
        return out;
    }

}// namespace

TEST_CASE("fences and rails are sound, stand on the floor and are as high as they say") {

    for (const auto& p : fences()) {
        const auto fence = SafetyFence::create(p);
        CHECK(badTriangles(*fence) == 0);
        const auto box = bounds(*fence);
        CHECK_THAT(box.min().y, WithinAbs(0., 1e-3));
        CHECK_THAT(box.max().y, WithinAbs(p.height, 0.02));
    }
    for (const auto& p : rails()) {
        const auto rail = GuardRail::create(p);
        CHECK(badTriangles(*rail) == 0);
        const auto box = bounds(*rail);
        CHECK_THAT(box.min().y, WithinAbs(0., 1e-3));
        CHECK_THAT(box.max().y, WithinAbs(p.height, 0.025));
    }
}

TEST_CASE("a fence's posts are at its corners, beside its openings and no farther apart than asked") {

    for (const auto& p : fences()) {
        const auto fence = SafetyFence::create(p);
        const auto& posts = fence->posts();
        const auto has = [&](const Vector2& at) {
            return std::any_of(posts.begin(), posts.end(), [&](const Vector2& v) { return v.distanceTo(at) < 1e-3f; });
        };
        for (const auto& c : p.path) CHECK(has(c));
        for (std::size_t i = 0; i < posts.size(); ++i) {
            for (std::size_t j = i + 1; j < posts.size(); ++j) CHECK(posts[i].distanceTo(posts[j]) > 0.2f);
        }
        for (const auto& o : fence->params().openings) {
            const auto &a = p.path[static_cast<std::size_t>(o.side)], &b = p.path[(static_cast<std::size_t>(o.side) + 1) % p.path.size()];
            const float length = a.distanceTo(b);
            for (const float s : {-1.f, 1.f}) {
                const float t = (o.at + s * 0.5f * (o.width + 0.06f)) / length;
                CHECK(has({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}));
            }
        }
    }
    SafetyFence::Params p;
    p.path = {{0.f, 0.f}, {7.f, 0.f}};
    CHECK(SafetyFence::create(p)->posts().size() == 6);// five bays of 1.4 m
}

TEST_CASE("openings go where there is room for them") {

    SafetyFence::Params p;
    p.path = {{0.f, 0.f}, {4.f, 0.f}};
    // off the end, over another one, on a side that is not there
    p.openings = {Way{Way::Kind::Door, 0, 9.f, 1.f}, Way{Way::Kind::Gap, 0, 1.f, 1.f}, Way{Way::Kind::Gap, 0, 1.2f, 1.f}, Way{Way::Kind::Door, 3, 1.f, 1.f}};
    const auto placed = SafetyFence::openings(p);
    REQUIRE(placed.size() == 3);
    float before = 0.f;
    for (const auto& o : placed) {
        CHECK(o.at - 0.5f * (o.width + 0.06f) >= before - 1e-4f);
        before = o.at + 0.5f * (o.width + 0.06f);
    }
    CHECK(before <= 4.f + 1e-4f);
    p.openings = placed;
    CHECK(SafetyFence::openings(p) == placed);

    p.openings = {Way{Way::Kind::Door, 0, 2.f, 5.f}};
    CHECK(SafetyFence::openings(p).empty());
}

TEST_CASE("one can walk through an open door, and not through a shut one") {

    for (const auto kind : {Way::Kind::Door, Way::Kind::DoubleDoor, Way::Kind::SlidingDoor, Way::Kind::Gap}) {
        for (const bool flipped : {false, true}) {
            SafetyFence::Params p;
            p.path = {{0.f, 0.f}, {6.f, 0.f}};
            p.openings = {Way{kind, 0, 3.f, 1.2f, 0.f, 1.f, flipped}};
            const Box3 way({3.f - 0.5f, 0.02f, -0.3f}, {3.f + 0.5f, 1.95f, 0.3f});
            INFO("kind " << static_cast<int>(kind) << " flipped " << flipped);
            CHECK(inside(*SafetyFence::create(p), way) == 0);
            p.openings[0].open = 0.f;
            if (kind != Way::Kind::Gap) CHECK(inside(*SafetyFence::create(p), way) > 0);
        }
    }
}

TEST_CASE("a hand does not fit through a fence's mesh") {

    SafetyFence::Params p;
    p.path = {{0.f, 0.f}, {3.f, 0.f}};
    const auto fence = SafetyFence::create(p);
    // a ball of 6 cm, anywhere from the panels' lower edge up
    for (float x = 0.05f; x < 2.95f; x += 0.21f) {
        for (float y = 0.16f; y < 2.1f; y += 0.27f) {
            CHECK(inside(*fence, Box3({x - 0.03f, y - 0.03f, -0.05f}, {x + 0.03f, y + 0.03f, 0.05f})) > 0);
        }
    }
}

TEST_CASE("from afar a fence's mesh is a picture of itself, in the same place") {

    const auto cell = fences()[1];
    const auto fence = SafetyFence::create(cell);
    fence->updateMatrixWorld(true);
    int nets = 0;
    fence->traverseType<LOD>([&](LOD& lod) {
        ++nets;
        REQUIRE(lod.getLevels().size() == 2);
        Box3 near, far;
        near.setFromObject(*lod.getLevels()[0].object);
        far.setFromObject(*lod.getLevels()[1].object);
        // the wires' ends reach 6 mm into the frame
        CHECK(near.min().distanceTo(far.min()) < 0.02f);
        CHECK(near.max().distanceTo(far.max()) < 0.02f);
    });
    CHECK(nets > 10);

    // the other panels have no wires
    REQUIRE(fences()[2].infill == SafetyFence::Infill::Clear);
    int others = 0;
    SafetyFence::create(fences()[2])->traverseType<LOD>([&](LOD&) { ++others; });
    CHECK(others == 0);
}

TEST_CASE("a handrail meets a ladder's") {

    // the ladder leads up to the edge that the rail stands 6 cm in from
    GuardRail::Params p;
    p.path = {{2.f, -0.06f}, {-2.f, -0.06f}};
    p.openings = {{0, 2.f, GuardRail::ladderOpening}};
    const auto rail = GuardRail::create(p);
    Ladder::Params l;
    const auto ladder = Ladder::create(l);
    // where the ladder's own rails are, seen from the landing
    const float out = Ladder::railOffset + Ladder::railRadius;
    CHECK(inside(*rail, Box3({-out, 0.02f, -0.8f}, {out, 1.2f, 0.4f})) == 0);
    // and no gap beside them that one could fall through
    CHECK(inside(*rail, Box3({out, 0.5f, -0.2f}, {out + 0.11f, 1.f, 0.1f})) > 0);
    CHECK_THAT(p.height, WithinAbs(Ladder::railHeight, 1e-6));
}

namespace {

    // The point in the box's own frame, from its middle.
    Vector3 within(const ColliderBox& box, const Vector3& at) {

        Quaternion back = box.rotation;
        back.conjugate();
        return Vector3(at).sub(box.center).applyQuaternion(back);
    }

    float distance(const ColliderBox& box, const Vector3& at) {

        const auto p = within(box, at);
        float sum = 0.f;
        for (int k = 0; k < 3; ++k) {
            const float d = std::max(std::abs(p[k]) - 0.5f * box.size[k], 0.f);
            sum += d * d;
        }
        return std::sqrt(sum);
    }

    // Whether a point of a grid 5 cm apart through `way` is in one of them.
    bool blocked(const std::vector<ColliderBox>& boxes, const Box3& way) {

        for (float x = way.min().x; x <= way.max().x; x += 0.05f) {
            for (float y = way.min().y; y <= way.max().y; y += 0.05f) {
                for (float z = way.min().z; z <= way.max().z; z += 0.01f) {
                    for (const auto& box : boxes) {
                        if (distance(box, {x, y, z}) == 0.f) return true;
                    }
                }
            }
        }
        return false;
    }

    // Everything drawn lies in or right at a box, but what stands out from a post or a leaf, and every
    // box's corners are at something drawn.
    void checkColliders(Object3D& object, const std::vector<ColliderBox>& boxes) {

        REQUIRE_FALSE(boxes.empty());
        std::vector<Vector3> drawn;
        eachTriangle(object, [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
            for (const auto& v : {a, b, c, (a + b) * 0.5f, (b + c) * 0.5f, (c + a) * 0.5f}) drawn.push_back(v);
        });
        float off = 0.f;
        for (const auto& v : drawn) {
            float least = 1e9f;
            for (const auto& box : boxes) least = std::min(least, distance(box, v));
            off = std::max(off, v.y < 0.05f ? 0.f : least);// a foot plate
        }
        CHECK(off < 0.09f);// a door's grip, a switch

        float lost = 0.f;
        for (const auto& box : boxes) {
            CHECK(std::min({box.size.x, box.size.y, box.size.z}) > 0.f);
            CHECK_THAT(box.rotation.length(), WithinAbs(1., 1e-4));
            for (int k = 0; k < 8; ++k) {
                auto corner = Vector3(k & 1 ? 0.5f : -0.5f, k & 2 ? 0.5f : -0.5f, k & 4 ? 0.5f : -0.5f).multiply(box.size);
                corner.applyQuaternion(box.rotation).add(box.center);
                float least = 1e9f;
                for (const auto& v : drawn) least = std::min(least, v.distanceTo(corner));
                lost = std::max(lost, least);
            }
        }
        CHECK(lost < 0.08f);// at a handrail's bends
    }

}// namespace

TEST_CASE("a fence's and a rail's colliders are where they are drawn") {

    int number = 0;
    for (const auto& p : fences()) {
        INFO("fence " << number++);
        const auto fence = SafetyFence::create(p);
        checkColliders(*fence, fence->colliders());
        CHECK(SafetyFence::colliders(p).size() == fence->colliders().size());
    }
    number = 0;
    for (const auto& p : rails()) {
        INFO("rail " << number++);
        const auto rail = GuardRail::create(p);
        checkColliders(*rail, rail->colliders());
        CHECK(GuardRail::colliders(p).size() == rail->colliders().size());
    }
}

TEST_CASE("colliders leave open what is open") {

    for (const bool flipped : {false, true}) {
        INFO("flipped " << flipped);
        for (const auto kind : {Way::Kind::Door, Way::Kind::DoubleDoor, Way::Kind::SlidingDoor, Way::Kind::Gap}) {
            INFO("kind " << static_cast<int>(kind));
            SafetyFence::Params p;
            p.path = {{0.f, 0.f}, {6.f, 0.f}};
            p.openings = {Way{kind, 0, 3.f, 1.2f, 0.f, 1.f, flipped}};
            const Box3 way({2.5f, 0.02f, -0.3f}, {3.5f, 1.95f, 0.3f});
            CHECK_FALSE(blocked(SafetyFence::colliders(p), way));
            p.openings[0].open = 0.f;
            if (kind == Way::Kind::Gap) p.openings[0].height = 1.3f;
            CHECK(blocked(SafetyFence::colliders(p), way));
            if (kind == Way::Kind::Gap) CHECK_FALSE(blocked(SafetyFence::colliders(p), Box3(way.min(), {3.5f, 1.25f, 0.3f})));
        }

        GuardRail::Params r;
        r.path = {{0.f, 0.f}, {5.f, 0.f}};
        r.openings = {{0, 2.5f, 1.f, true, 1.f, flipped}};
        const Box3 way({2.1f, 0.02f, -0.3f}, {2.9f, 1.95f, 0.3f});
        CHECK_FALSE(blocked(GuardRail::colliders(r), way));
        r.openings[0].open = 0.f;
        CHECK(blocked(GuardRail::colliders(r), way));
        r.openings[0].gate = false;
        CHECK_FALSE(blocked(GuardRail::colliders(r), way));
        auto barrier = GuardRail::Params::barrier();
        barrier.path = r.path;
        CHECK(blocked(GuardRail::colliders(barrier), way));
        barrier.openings = {{0, 2.5f, 1.f}};
        CHECK_FALSE(blocked(GuardRail::colliders(barrier), way));
    }

    // a hand's width from the ladder's own rails on both sides
    GuardRail::Params p;
    p.path = {{2.f, -0.06f}, {-2.f, -0.06f}};
    p.openings = {{0, 2.f, GuardRail::ladderOpening}};
    const float out = Ladder::railOffset + Ladder::railRadius;
    CHECK_FALSE(blocked(GuardRail::colliders(p), Box3({-out, 0.02f, -0.8f}, {out, 1.2f, 0.4f})));
}

TEST_CASE("the same parameters give the same fence and rail") {

    const auto same = [](Object3D& a, Object3D& b) {
        std::vector<Vector3> all;
        eachTriangle(a, [&](const std::string&, const Vector3& x, const Vector3& y, const Vector3& z) { all.insert(all.end(), {x, y, z}); });
        std::size_t i = 0;
        bool ok = true;
        eachTriangle(b, [&](const std::string&, const Vector3& x, const Vector3& y, const Vector3& z) {
            ok = ok && i + 2 < all.size() && all[i] == x && all[i + 1] == y && all[i + 2] == z;
            i += 3;
        });
        return ok && i == all.size() && i > 0;
    };
    const auto f = fences()[1];
    CHECK(same(*SafetyFence::create(f), *SafetyFence::create(f)));
    const auto r = rails()[1];
    CHECK(same(*GuardRail::create(r), *GuardRail::create(r)));
}
