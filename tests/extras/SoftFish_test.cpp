// Generated fish as soft bodies: what they are made of, and that they land, flop and go limp.

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/SoftFish.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Triangle.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Approx;

namespace {

    SoftFishParams few(int count) {

        SoftFishParams p;
        p.count = count;
        p.textureSize = 64;
        p.level = 2;
        return p;
    }

    void run(SoftFish& f, float seconds) {

        for (int i = 0; i < static_cast<int>(std::lround(seconds * 60.f)); ++i) f.update(1.f / 60.f), f.body()->solve();
    }

    std::shared_ptr<SoftFish> onFloor(const SoftFishParams& p) {

        auto f = SoftFish::create(p);
        f->body()->colliders.emplace_back();
        return f;
    }

    // Fish that lie at rest where they are put.
    std::shared_ptr<SoftFish> makeStill(const SoftFishParams& p) {

        auto f = SoftFish::create(p);
        f->body()->gravity = {};
        f->setLife(0, 0.f);
        f->place(0, Matrix4());
        run(*f, 1.f / 60.f);
        return f;
    }

    // The vertices of a fish as drawn.
    std::vector<Vector3> skin(const SoftFish& f, int fish) {

        const auto& g = *f.body()->geometry();
        const auto* p = g.getAttribute<float>("position");
        const auto* part = g.getAttribute<float>("part");
        std::vector<Vector3> out;
        for (int i = 0; i < p->count(); ++i) {
            if (static_cast<int>(part->getX(i)) == fish) out.emplace_back(p->getX(i), p->getY(i), p->getZ(i));
        }
        return out;
    }

    struct Inside {
        int count = 0;
        float deepest = 0.f;// under the skin
    };

    // Which of the points are inside a fish as drawn: how often its skin winds round each.
    Inside inside(const std::vector<Vector3>& points, const SoftFish& f, int fish) {

        const auto& g = *f.body()->geometry();
        const auto* p = g.getAttribute<float>("position");
        const auto* part = g.getAttribute<float>("part");
        const auto& index = g.getIndex()->array();
        const auto at = [&](std::size_t i) { return Vector3(p->getX(index[i]), p->getY(index[i]), p->getZ(index[i])); };
        Vector3 lo(1e9f, 1e9f, 1e9f), hi(-1e9f, -1e9f, -1e9f);
        for (const auto& v : skin(f, fish)) lo.min(v), hi.max(v);
        Inside in;
        for (const auto& q : points) {
            if (q.x < lo.x || q.y < lo.y || q.z < lo.z || q.x > hi.x || q.y > hi.y || q.z > hi.z) continue;
            float turns = 0.f;
            for (std::size_t i = 0; i < index.size(); i += 3) {
                if (static_cast<int>(part->getX(index[i])) != fish) continue;
                const Vector3 a = at(i) - q, b = at(i + 1) - q, c = at(i + 2) - q;
                Vector3 bc;
                bc.crossVectors(b, c);
                const float la = a.length(), lb = b.length(), lc = c.length();
                turns += std::atan2(a.dot(bc), la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb) / (2.f * math::PI);
            }
            if (std::abs(turns) <= 0.5f) continue;
            float depth = 1e9f;
            for (std::size_t i = 0; i < index.size(); i += 3) {
                if (static_cast<int>(part->getX(index[i])) != fish) continue;
                Vector3 nearest;
                Triangle(at(i), at(i + 1), at(i + 2)).closestPointToPoint(q, nearest);
                depth = std::min(depth, nearest.distanceTo(q));
            }
            ++in.count, in.deepest = std::max(in.deepest, depth);
        }
        return in;
    }

    float extent(const std::vector<Vector3>& points, int axis) {

        float lo = 1e9f, hi = -1e9f;
        for (const auto& p : points) lo = std::min(lo, p[axis]), hi = std::max(hi, p[axis]);
        return hi - lo;
    }

    // On its side, the snout along +z.
    Matrix4 lying(float x, float y, float z) { return Matrix4().makeRotationZ(math::PI / 2).setPosition(x, y, z); }

}// namespace

TEST_CASE("they are fish of all three species, each with its own size and its own piece of the textures") {

    const auto f = SoftFish::create(few(12));
    REQUIRE(f->count() == 12);
    REQUIRE(f->body()->partCount() == 12);
    REQUIRE(f->params().kinds.size() == 9);
    int of[3]{};
    for (int i = 0; i < 12; ++i) {
        const auto& one = f->fish(i);
        ++of[static_cast<int>(one.species)];
        CHECK(one.length > 0.6f * usualLength(one.species));
        CHECK(one.length < 1.5f * usualLength(one.species));
        CHECK(one.mass > 0.05f);
        CHECK(one.life == 1.f);
        CHECK_FALSE(one.placed);
    }
    CHECK((of[0] == 4 && of[1] == 4 && of[2] == 4));
    CHECK(f->fish(0).length != f->fish(9).length);// of one kind

    const auto material = std::dynamic_pointer_cast<MeshPhysicalMaterial>(f->body()->material());
    REQUIRE(material);
    REQUIRE(material->map->image().width() == 3 * 64);
    REQUIRE(material->map->image().height() == 3 * 64);
    CHECK(material->aoMap);
    CHECK(material->aoMap == material->roughnessMap);
    // The texel under a vertex of the fifth fish is the one its own fish has there.
    auto alone = f->params().kinds[4];
    const auto one = makeFish(alone);
    const auto& mine = one.material->map->image().data<unsigned char>();
    const auto& all = material->map->image().data<unsigned char>();
    const auto* uv = f->body()->geometry()->getAttribute<float>("uv");
    const auto* part = f->body()->geometry()->getAttribute<float>("part");
    const auto* own = one.levels[2]->getAttribute<float>("uv");
    int first = 0, wrong = 0;
    while (part->getX(first) != 4.f) ++first;
    const auto texel = [](const std::vector<unsigned char>& t, int size, float u, float v) {
        const int x = std::clamp(static_cast<int>(u * static_cast<float>(size)), 0, size - 1), y = std::clamp(static_cast<int>(v * static_cast<float>(size)), 0, size - 1);
        return t[static_cast<std::size_t>(4 * (y * size + x))];
    };
    for (int i = 0; i < own->count(); ++i) {
        const float u = uv->getX(first + i), v = uv->getY(first + i);
        CHECK((u > 0.333f && u < 0.667f && v > 0.333f && v < 0.667f));
        // a vertex on the line between two texels may fall to either
        const float fu = own->getX(i) * 64.f, fv = own->getY(i) * 64.f;
        if (std::abs(fu - std::round(fu)) < 0.02f || std::abs(fv - std::round(fv)) < 0.02f) continue;
        wrong += texel(all, 192, u, v) != texel(mine, 64, own->getX(i), own->getY(i));
    }
    CHECK(wrong == 0);
}

TEST_CASE("one is not there until it is put somewhere, and then where it was put") {

    auto f = SoftFish::create(few(2));
    f->body()->gravity.set(0.f, 0.f, 0.f);
    run(*f, 0.1f);
    CHECK(extent(skin(*f, 0), 2) < 1e-4f);
    CHECK(extent(skin(*f, 1), 2) < 1e-4f);
    f->setLife(1, 0.f);
    f->place(1, Matrix4().makeTranslation(3.f, 2.f, 1.f), {0.f, 1.2f, 0.f});
    run(*f, 0.5f);
    CHECK(extent(skin(*f, 0), 2) < 1e-4f);
    CHECK(extent(skin(*f, 1), 2) == Approx(f->fish(1).length).epsilon(0.01));
    const auto c = f->body()->center(1);
    CHECK(c.x == Approx(3.f).margin(0.005));
    CHECK(c.y == Approx(2.6f).margin(0.03));
    CHECK(c.z - 1.f == Approx(f->fish(1).center.z).margin(0.003));
    CHECK(f->fish(1).center.z > 0.f);// the heavy end is the head's
    CHECK(f->fish(1).center.z < 0.15f * f->fish(1).length);
}

TEST_CASE("a live one flops, tires, and lies still") {

    auto p = few(3);
    p.stamina = 4.f;
    auto f = onFloor(p);
    for (int i = 0; i < 3; ++i) f->place(i, lying(0.8f * static_cast<float>(i), 0.12f, 0.f));
    f->setLife(2, 0.f);
    float high[3]{}, bent[3]{}, later[3]{};
    for (int k = 0; k < 9 * 60; ++k) {
        run(*f, 1.f / 60.f);
        for (int i = 0; i < 3; ++i) {
            const float t = extent(skin(*f, i), 1);
            if (k > 30) (k < 180 ? bent : later)[i] = std::max((k < 180 ? bent : later)[i], t);
            if (k > 30) high[i] = std::max(high[i], f->body()->center(i).y);
        }
        const auto c = f->body()->center();
        REQUIRE(std::isfinite(c.x + c.y + c.z));
    }
    const float thick = extent(skin(*f, 2), 1);// of the one that never moved
    INFO("tallest " << bent[0] << ", " << bent[1] << ", limp " << bent[2] << "; highest " << high[0] << ", " << high[1] << ", limp " << high[2]);
    CHECK(bent[0] > 1.5f * thick);
    CHECK(bent[2] < 1.1f * thick);
    CHECK(high[0] > high[2] + 0.02f);
    // spent
    for (int i = 0; i < 3; ++i) {
        CHECK(f->fish(i).life == 0.f);
        CHECK(f->body()->muscles[static_cast<std::size_t>(i)].curvature == 0.f);
        CHECK(f->body()->muscles[static_cast<std::size_t>(i)].stiffness == 0.f);
    }
    const auto before = f->body()->nodes();
    run(*f, 0.5f);
    float moved = 0.f;
    for (std::size_t i = 0; i < before.size(); ++i) moved = std::max(moved, before[i].distanceTo(f->body()->nodes()[i]));
    CHECK(moved < 0.01f);
}

TEST_CASE("a limp one hangs over a bar, bent in the body and not in the head, and does not swing for long") {

    auto p = few(1);
    auto f = SoftFish::create(p);
    SoftMesh::Collider bar;
    bar.shape = SoftMesh::Collider::Shape::Capsule;
    bar.a.set(-1.f, 0.f, 0.f);
    bar.b.set(1.f, 0.f, 0.f);
    bar.radius = 0.03f;
    bar.friction = 1.f;
    f->body()->colliders.push_back(bar);
    f->setLife(0, 0.f);
    const float length = f->fish(0).length;
    f->place(0, lying(0.f, 0.03f + 0.09f * length, -f->fish(0).center.z));// where it balances
    const auto rest = skin(*makeStill(p), 0);
    run(*f, 1.5f);
    INFO("length " << length << ", from top to bottom " << extent(skin(*f, 0), 1) << ", across " << extent(skin(*f, 0), 2));
    CHECK(f->body()->center(0).y > -0.35f * length);// on it still
    CHECK(extent(skin(*f, 0), 1) > 0.33f * length);
    CHECK(extent(skin(*f, 0), 2) < 0.9f * length);

    // How far a piece of it is from its shape at rest: the change of the distances between its points, over its length.
    const auto now = skin(*f, 0);
    const auto strain = [&](float from, float to) {
        std::vector<std::size_t> piece;
        for (std::size_t i = 0; i < rest.size(); i += 2) {
            if (rest[i].z > from * length && rest[i].z < to * length) piece.push_back(i);
        }
        REQUIRE(piece.size() > 20);
        float worst = 0.f;
        for (const auto a : piece)
            for (const auto b : piece) worst = std::max(worst, std::abs(now[a].distanceTo(now[b]) - rest[a].distanceTo(rest[b])));
        return worst / ((to - from) * length);
    };
    const float head = strain(0.30f, 0.52f), body = strain(-0.14f, 0.08f);
    INFO("the head is off its shape by " << head << ", the middle of the body by " << body);
    CHECK(head < 0.05f);
    CHECK(body > 2.f * head);
    const auto before = f->body()->nodes();
    run(*f, 0.25f);
    float moved = 0.f;
    for (std::size_t i = 0; i < before.size(); ++i) moved = std::max(moved, before[i].distanceTo(f->body()->nodes()[i]));
    CHECK(moved < 0.02f);
}

TEST_CASE("the mouth of one does not go into the side of another") {

    const auto f = onFloor(few(2));
    for (int i = 0; i < 2; ++i) f->setLife(i, 0.f);
    const float long0 = f->fish(0).length, long1 = f->fish(1).length;
    f->place(0, lying(0.f, 0.09f * long0, 0.f));
    // Across it, with the snout a hand from its flank, sliding that way.
    f->place(1, Matrix4().makeRotationY(math::PI / 2).multiply(Matrix4().makeRotationZ(math::PI / 2)).setPosition(-0.5f * long1 - 0.2f * long0, 0.09f * long1, 0.05f * long0), {1.5f, 0.f, 0.f});
    float nearest = 1.f;
    float worst = 0.f;
    int all = 0;
    for (int k = 0; k < 24; ++k) {
        run(*f, 0.05f);
        const auto one = skin(*f, 1), other = skin(*f, 0);
        std::vector<Vector3> head;
        for (std::size_t i = 0; i < one.size(); ++i) {
            if (one[i].x > f->body()->center(1).x + 0.2f * long1) head.push_back(one[i]);
        }
        for (const auto& a : head)
            for (const auto& b : other) nearest = std::min(nearest, a.distanceTo(b));
        all = static_cast<int>(head.size());
        worst = std::max({worst, inside(head, *f, 0).deepest, inside(other, *f, 1).deepest});
    }
    INFO(1000.f * nearest << " mm apart at the nearest, " << 1000.f * worst << " mm inside at the worst, of the " << all << " points of its head");
    CHECK(nearest < 0.02f);
    REQUIRE(all > 50);
    // They meet by the balls that fill them, and those keep to the skin of the two within an eighth of a cell.
    CHECK(worst < std::max(long0, long1) / static_cast<float>(8 * SoftFishParams::usualFlesh().cells));
}

TEST_CASE("they lie on one another in a tub, and the same tub twice is the same to the bit") {

    const auto pour = [] {
        auto p = few(8);
        p.stamina = 1.f;
        auto f = onFloor(p);
        for (float s : {-1.f, 1.f}) {
            SoftMesh::Collider wall;
            wall.a.set(0.3f * s, 0.f, 0.f), wall.b.set(-s, 0.f, 0.f);
            f->body()->colliders.push_back(wall);
            wall.a.set(0.f, 0.f, 0.4f * s), wall.b.set(0.f, 0.f, -s);
            f->body()->colliders.push_back(wall);
        }
        for (int i = 0; i < 8; ++i) f->place(i, lying(i % 2 ? 0.08f : -0.08f, 0.2f + 0.16f * static_cast<float>(i), 0.f));
        run(*f, 3.5f);
        return f;
    };
    const auto one = pour(), two = pour();
    float low = 1e9f, high = -1e9f, farthest = 0.f;
    int out = 0, in = 0, all = 0;
    for (int i = 0; i < 8; ++i) {
        const auto c = one->body()->center(i);
        low = std::min(low, c.y), high = std::max(high, c.y);
        for (const auto& v : skin(*one, i)) {
            const float d = std::max({std::abs(v.x) - 0.3f, std::abs(v.z) - 0.4f, -v.y});
            farthest = std::max(farthest, d);
            out += d > 0.01f, ++all;
        }
        for (int k = 0; k < 8; ++k) in += k == i ? 0 : inside(skin(*one, i), *one, k).count;
    }
    INFO("from " << low << " to " << high << ", " << farthest << " through the sides, " << out << " of " << all << " vertices more than a centimetre, " << in << " in another fish");
    CHECK(low > 0.01f);
    CHECK(high > 0.04f);// not all of them on the bottom
    CHECK(high > 2.f * low);
    CHECK(high < 0.45f);
    CHECK(farthest < 0.05f);// a fin's edge
    CHECK(out < all / 50);
    CHECK(in < all / 25);
    const auto &a = one->body()->nodes(), &b = two->body()->nodes();
    REQUIRE(a.size() == b.size());
    CHECK(std::equal(a.begin(), a.end(), b.begin(), [](const Vector3& p, const Vector3& q) { return p.x == q.x && p.y == q.y && p.z == q.z; }));
}
