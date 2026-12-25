#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/FactoryHall.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/lights/RectAreaLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::industrial;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using Opening = FactoryHall::Opening;
using Kind = Opening::Kind;
using Wall = FactoryHall::Side;

namespace {

    const Mesh& part(const FactoryHall& hall, const std::string& name) {

        for (const auto* child : hall.children) {
            if (child->name == name) return dynamic_cast<const Mesh&>(*child);
        }
        throw std::runtime_error("no " + name);
    }

    bool has(const FactoryHall& hall, const std::string& name) {

        return std::any_of(hall.children.begin(), hall.children.end(), [&](const Object3D* c) { return c->name == name; });
    }

    Vector3 row(const std::vector<float>& from, unsigned int i) { return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]}; }

    // Triangles that face away from their vertices' normals, normals that are not of unit length, and
    // coordinates that are not numbers.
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
            const bool turned = face.length() > 1e-9f && face.dot(sum) <= 0.f;
            const bool scaled = !(std::abs(row(n, index[i]).length() - 1.f) < 1e-3f);
            if (turned || scaled || !std::isfinite(a.x + a.y + a.z)) ++bad;
        }
        return bad;
    }

    float area(const BufferGeometry& g) {

        const auto& p = g.getAttribute<float>("position")->array();
        const auto& index = g.getIndex()->array();
        double sum = 0;
        for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
            const auto a = row(p, index[i]);
            auto ab = row(p, index[i + 1]), ac = row(p, index[i + 2]);
            Vector3 face;
            face.crossVectors(ab.sub(a), ac.sub(a));
            sum += 0.5 * face.length();
        }
        return static_cast<float>(sum);
    }

    // The hall's triangles in its own frame, to send rays at. Glass counts from both sides.
    struct Soup {
        std::vector<Vector3> corners;

        // Without the layer inside the shell, or with it from both sides.
        explicit Soup(const FactoryHall& hall, bool insulation = false) {
            for (const auto* child : hall.children) {
                const auto* mesh = dynamic_cast<const Mesh*>(child);
                if (!mesh || (!insulation && mesh->name == "insulation")) continue;
                const auto* many = dynamic_cast<const InstancedMesh*>(mesh);
                const auto g = mesh->geometry();
                const auto& p = g->getAttribute<float>("position")->array();
                const bool both = mesh->material()->side == Side::Double || mesh->name == "insulation";
                for (std::size_t k = 0; k < (many ? many->count() : 1); ++k) {
                    Matrix4 m;
                    if (many) many->getMatrixAt(k, m);
                    const auto& index = g->getIndex()->array();
                    for (const auto i : index) corners.push_back(row(p, i).applyMatrix4(m));
                    if (!both) continue;
                    for (auto i = index.rbegin(); i != index.rend(); ++i) corners.push_back(row(p, *i).applyMatrix4(m));
                }
            }
        }

        // Distance to the first triangle that is hit from its front, or a negative number.
        [[nodiscard]] float hit(const Vector3& from, const Vector3& dir) const {
            float best = -1.f;
            for (std::size_t i = 0; i + 2 < corners.size(); i += 3) {
                Vector3 e1 = corners[i + 1], e2 = corners[i + 2], s = from, p, q;
                e1.sub(corners[i]);
                e2.sub(corners[i]);
                p.crossVectors(dir, e2);
                const float det = e1.dot(p);
                if (det < 1e-9f) continue;
                s.sub(corners[i]);
                const float u = s.dot(p) / det;
                if (u < 0.f || u > 1.f) continue;
                q.crossVectors(s, e1);
                const float v = dir.dot(q) / det;
                if (v < 0.f || u + v > 1.f) continue;
                const float t = e2.dot(q) / det;
                if (t > 1e-4f && (best < 0.f || t < best)) best = t;
            }
            return best;
        }
    };

    FactoryHall::Params with(int bays, float bay, float span, float height, float pitch) {

        FactoryHall::Params p;
        p.bays = bays;
        p.bayLength = bay;
        p.span = span;
        p.clearHeight = height;
        p.roofPitch = pitch;
        return p;
    }

    const FactoryHall::Params shapes[] = {FactoryHall::Params{}, with(1, 5.f, 8.f, 3.5f, 0.35f), with(4, 8.f, 31.f, 9.f, 0.05f), with(3, 6.f, 14.f, 5.f, 0.f)};

}// namespace

TEST_CASE("Every part of a hall is sound, and the hall has the size it says") {

    for (const auto& params : shapes) {
        const auto hall = FactoryHall::create(params);
        Box3 box;
        for (const auto* child : hall->children) {
            const auto& mesh = dynamic_cast<const Mesh&>(*child);
            INFO(mesh.name);
            CHECK(badTriangles(*mesh.geometry()) == 0);
            if (dynamic_cast<const InstancedMesh*>(child)) continue;
            box.expandByPoint(mesh.geometry()->boundingBox->min());
            box.expandByPoint(mesh.geometry()->boundingBox->max());
        }
        CHECK_THAT(box.max().y, WithinAbs(hall->ridgeHeight(), 0.15));
        // The roof and its gutters reach past the walls.
        CHECK(box.max().x > hall->outerLength() * 0.5f);
        CHECK(box.max().x < hall->outerLength() * 0.5f + 0.5f);
        CHECK(box.max().z > hall->outerWidth() * 0.5f);
        CHECK(box.max().z < hall->outerWidth() * 0.5f + 0.6f);
        CHECK_THAT(box.min().x, WithinAbs(-box.max().x, 0.02));
        CHECK_THAT(box.min().z, WithinAbs(-box.max().z, 0.02));
        CHECK(hall->innerWidth() == params.span);
    }
}

TEST_CASE("Nothing hangs below the clear height but lamps and what belongs to the gates") {

    const auto hall = FactoryHall::create();
    const auto& truss = part(*hall, "trusses");
    CHECK(truss.geometry()->boundingBox->min().y >= hall->params().clearHeight - 0.07f);// the end plates
    for (const auto& lamp : hall->lamps()) {
        CHECK(lamp.y < hall->params().clearHeight);
        CHECK(lamp.y > hall->params().clearHeight - 0.25f);
    }
}

TEST_CASE("The floor covers the hall once, markings and thresholds included") {

    for (const auto& params : shapes) {
        const auto hall = FactoryHall::create(params);
        float expected = hall->innerLength() * hall->innerWidth();
        const float wall = (hall->outerWidth() - hall->innerWidth()) * 0.5f;
        for (const auto& o : hall->openings()) {
            if (o.kind != Kind::Window) expected += o.width * wall;
        }
        const float marked = has(*hall, "floor markings") ? area(*part(*hall, "floor markings").geometry()) : 0.f;
        CHECK_THAT(area(*part(*hall, "floor").geometry()) + marked, WithinRel(expected, 1e-3f));
        CHECK(part(*hall, "floor").geometry()->boundingBox->max().y == 0.f);
        CHECK(part(*hall, "floor").geometry()->boundingBox->min().y == 0.f);
    }
}

TEST_CASE("Openings stand clear of the steel and of each other") {

    for (const auto& params : shapes) {
        const auto hall = FactoryHall::create(params);
        const auto& all = hall->openings();
        CHECK(std::count_if(all.begin(), all.end(), [](const Opening& o) { return o.kind == Kind::Gate; }) >= 2);
        for (std::size_t i = 0; i < all.size(); ++i) {
            const auto& a = all[i];
            CHECK(a.sill + a.height < params.clearHeight);
            if (a.side == Wall::Front || a.side == Wall::Back) {
                for (int k = 0; k <= params.bays; ++k) {
                    const float column = (static_cast<float>(k) - 0.5f * static_cast<float>(params.bays)) * params.bayLength;
                    CHECK(std::abs(a.at - column) >= a.width * 0.5f + 0.15f);
                }
            } else {
                CHECK(std::abs(a.at) + a.width * 0.5f < params.span * 0.5f);
            }
            for (std::size_t j = i + 1; j < all.size(); ++j) {
                const auto& b = all[j];
                if (a.side != b.side) continue;
                const bool beside = std::abs(a.at - b.at) >= (a.width + b.width) * 0.5f;
                const bool above = a.sill >= b.sill + b.height || b.sill >= a.sill + a.height;
                CHECK((beside || above));
            }
        }
    }
}

TEST_CASE("Openings of one's own are built where they were asked for, if there is room") {

    FactoryHall::Params params;
    params.standard = false;
    params.openings = {{Kind::Door, Wall::Back, 3.f, 1.f, 2.1f, 0.f, 0.f},
                       {Kind::Gate, Wall::Left, -3.f, 3.f, 3.f, 0.f, 0.5f},
                       {Kind::Window, Wall::Front, 0.f, 2.f, 1.f, 1.f, 0.f},  // on a column
                       {Kind::Window, Wall::Right, 0.f, 30.f, 1.f, 1.f, 0.f}};// wider than any gap
    const auto hall = FactoryHall::create(params);
    REQUIRE(hall->openings().size() == 3);
    CHECK(hall->openings()[0].kind == Kind::Gate);
    CHECK(hall->openings()[0].at == -3.f);
    CHECK(hall->openings()[1].at == 3.f);
    CHECK_THAT(std::abs(hall->openings()[2].at), WithinAbs(1.25, 0.02));

    params.openings.clear();
    const auto bare = FactoryHall::create(params);
    CHECK(bare->openings().empty());
    CHECK(!has(*bare, "gates"));
    CHECK(!has(*bare, "glass"));
}

TEST_CASE("A shut hall lets no ray out, and one with a gate open does") {

    auto params = with(2, 5.f, 9.f, 4.f, 0.15f);
    const auto escaped = [&](const FactoryHall& hall) {
        const Soup soup(hall);
        const math::Rng seeds(5);
        int out = 0;
        const float x = hall.innerLength() * 0.5f, z = hall.innerWidth() * 0.5f;
        for (int i = 0; i < 400; ++i) {
            auto rng = seeds.fork(static_cast<std::uint64_t>(i));
            const Vector3 from(rng.nextFloat(-0.5f, 0.5f) * x, rng.nextFloat(1.f, 3.f), rng.nextFloat(-0.5f, 0.5f) * z);
            Vector3 dir(rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian());
            dir.normalize();
            const float t = soup.hit(from, dir);
            Vector3 at = from;
            at.addScaledVector(dir, t);
            // The first front face has to be the hall's own inside, not something beyond a gap.
            const bool inside = std::abs(at.x) < x + 0.2f && std::abs(at.z) < z + 0.2f && at.y > -0.01f && at.y < hall.ridgeHeight();
            if (t < 0.f || !inside) {
                ++out;
                UNSCOPED_INFO("from " << from << " towards " << dir << (t < 0.f ? ", nothing" : ", first at ") << (t < 0.f ? from : at));
            }
        }
        return out;
    };
    CHECK(escaped(*FactoryHall::create(params)) == 0);
    params.gateOpen = 1.f;
    CHECK(escaped(*FactoryHall::create(params)) > 5);
}

TEST_CASE("The layer inside the shell is there, and never seen") {

    auto params = with(2, 5.f, 9.f, 4.f, 0.15f);
    const auto hall = FactoryHall::create(params);
    REQUIRE(part(*hall, "insulation").castShadow);
    const Soup seen(*hall), all(*hall, true);
    CHECK(all.corners.size() > seen.corners.size());

    const math::Rng seeds(8);
    int shows = 0;
    for (int i = 0; i < 600; ++i) {
        auto rng = seeds.fork(static_cast<std::uint64_t>(i));
        // From within, and from around towards the hall.
        Vector3 from(rng.nextFloat(-4.f, 4.f), rng.nextFloat(1.f, 3.f), rng.nextFloat(-3.f, 3.f));
        Vector3 dir(rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian());
        dir.normalize();
        if (i % 2) {
            const Vector3 at = from;
            from.addScaledVector(Vector3(dir.x, std::abs(dir.y), dir.z), 25.f);
            dir.subVectors(at, from).normalize();
        }
        if (seen.hit(from, dir) != all.hit(from, dir)) {
            ++shows;
            UNSCOPED_INFO("from " << from << " towards " << dir);
        }
    }
    CHECK(shows == 0);
}

TEST_CASE("The lights that stand in for the lamps are as strong as the lamps") {

    const auto hall = FactoryHall::create();
    hall->setLampIntensity(50.f);
    hall->setDaylight(2.f);
    const auto& lamps = part(*hall, "lamps");
    const auto count = dynamic_cast<const InstancedMesh&>(lamps).count();
    CHECK(count == hall->lamps().size());
    CHECK(count == 36);
    CHECK(lamps.material()->as<MeshStandardMaterial>()->emissiveIntensity == 50.f);

    const float expected = 50.f * area(*lamps.geometry()) * static_cast<float>(count) + 2.f * area(*part(*hall, "rooflights").geometry());
    float shining = 0.f;
    int areas = 0;
    hall->createLights()->traverseType<RectAreaLight>([&](RectAreaLight& l) {
        shining += l.intensity * l.width * l.height;
        CHECK(!l.mesh()->visible);
        ++areas;
    });
    CHECK(areas == 4);
    CHECK_THAT(shining, WithinRel(expected, 1e-3f));

    // Only what is thrown back, where the lamps themselves light the hall.
    const auto bounced = hall->createLights(false);
    REQUIRE(bounced->children.size() == 1);
    CHECK(bounced->children.front()->is<HemisphereLight>());
}

TEST_CASE("The same parameters give the same hall") {

    FactoryHall::Params params;
    params.bays = 2;
    const auto a = FactoryHall::create(params), b = FactoryHall::create(params);
    REQUIRE(a->children.size() == b->children.size());
    for (std::size_t i = 0; i < a->children.size(); ++i) {
        const auto &ga = *dynamic_cast<const Mesh&>(*a->children[i]).geometry(), &gb = *dynamic_cast<const Mesh&>(*b->children[i]).geometry();
        CHECK(ga.getAttribute<float>("position")->array() == gb.getAttribute<float>("position")->array());
        CHECK(ga.getAttribute<float>("color")->array() == gb.getAttribute<float>("color")->array());
    }
    const auto pixels = [](const FactoryHall& hall) {
        return part(hall, "floor").material()->as<MeshStandardMaterial>()->map->image().data<unsigned char>();
    };
    CHECK(pixels(*a) == pixels(*b));
    params.seed = 2;
    CHECK(pixels(*a) != pixels(*FactoryHall::create(params)));
}

namespace {

    // Distance along a ray to the first of the boxes, or a negative number. Zero from inside of one.
    // `slant` is how much of the ray's direction goes into the face that it meets.
    float hitBoxes(const std::vector<ColliderBox>& boxes, const Vector3& from, const Vector3& dir, float& slant) {

        float best = -1.f;
        for (const auto& box : boxes) {
            Quaternion back = box.rotation;
            back.conjugate();
            Vector3 o = from, d = dir;
            o.sub(box.center).applyQuaternion(back);
            d.applyQuaternion(back);
            float in = 0.f, out = 1e9f, into = 1.f;
            for (int k = 0; k < 3; ++k) {
                const float half = box.size[k] * 0.5f;
                if (std::abs(d[k]) < 1e-9f) {
                    if (std::abs(o[k]) > half) out = -1.f;
                    continue;
                }
                const float a = (-half - o[k]) / d[k], b = (half - o[k]) / d[k];
                if (std::min(a, b) > in) {
                    in = std::min(a, b);
                    into = std::abs(d[k]);
                }
                out = std::min(out, std::max(a, b));
            }
            if (in <= out && (best < 0.f || in < best)) {
                best = in;
                slant = into;
            }
        }
        return best;
    }

}// namespace

TEST_CASE("A hall's colliders are where the hall is drawn") {

    auto halfOpen = with(3, 6.f, 16.f, 5.f, 0.15f);
    halfOpen.gateOpen = 0.5f;
    std::vector<FactoryHall::Params> all(std::begin(shapes), std::end(shapes));
    all.push_back(halfOpen);
    int number = 0;
    for (const auto& params : all) {
        const auto hall = FactoryHall::create(params);
        INFO("hall " << number++);
        CHECK(FactoryHall::openings(params) == hall->openings());
        const auto boxes = hall->colliders();
        for (const auto& box : boxes) {
            CHECK(std::min({box.size.x, box.size.y, box.size.z}) > 0.f);
            CHECK_THAT(box.rotation.length(), WithinAbs(1.0, 1e-4));
        }

        const Soup soup(*hall);
        math::Rng rng(5);
        int rays = 0, close = 0, nearby = 0, lost = 0;
        while (rays < 400) {
            const Vector3 from(rng.nextFloat(-0.49f, 0.49f) * hall->innerLength(), rng.nextFloat(0.05f, params.clearHeight - 0.8f), rng.nextFloat(-0.46f, 0.46f) * hall->innerWidth());
            Vector3 dir(rng.nextFloat(-1.f, 1.f), rng.nextFloat(-1.f, 1.f), rng.nextFloat(-1.f, 1.f));
            if (dir.length() < 0.1f || dir.length() > 1.f) continue;
            dir.normalize();
            float slant = 1.f;
            const float box = hitBoxes(boxes, from, dir, slant);
            if (box == 0.f) continue;
            const float drawn = soup.hit(from, dir);
            ++rays;
            // Across the face, not along the ray. Rooflights lie 0.3 above the deck that the boxes go
            // on through; what else is left out is no thicker than a hanger.
            const float off = std::abs(box - drawn) * slant;
            if (off < 0.12f) ++close;
            if (off < 0.32f) ++nearby;
            if ((box < 0.f) != (drawn < 0.f)) ++lost;
        }
        INFO(boxes.size() << " boxes, close " << close << ", nearby " << nearby << ", lost " << lost);
        CHECK(lost == 0);
        CHECK(close >= 360);
        CHECK(nearby >= 392);
    }
}

TEST_CASE("Columns inside stand under every truss, clear of the lamps, and let the trusses be shallower") {

    auto params = with(3, 6.f, 30.f, 7.f, 0.04f);
    const float open = FactoryHall::create(params)->ridgeHeight();
    params.innerColumns = {6.f, -5.f, -14.9f};// the last is too near to the wall
    const auto hall = FactoryHall::create(params);
    CHECK(hall->params().innerColumns == std::vector<float>{-5.f, 6.f});
    CHECK(hall->ridgeHeight() < open);

    const auto places = FactoryHall::innerColumns(params);
    REQUIRE(places.size() == 2 * 4);
    const auto& columns = dynamic_cast<const InstancedMesh&>(part(*hall, "inner columns"));
    CHECK(columns.count() == places.size());
    CHECK_THAT(columns.geometry()->boundingBox->max().y, WithinAbs(params.clearHeight, 0.01));
    const Soup soup(*hall);
    for (const auto& c : places) {
        const float way = c.x > 0.f ? 1.f : -1.f;// as the gables' posts are on the other side
        CHECK_THAT(soup.hit({c.x - way, 2.f, c.z}, {way, 0.f, 0.f}), WithinAbs(1.f - 0.125f, 2e-3));
        for (const auto& lamp : hall->lamps()) CHECK(std::hypot(lamp.x - c.x, lamp.z - c.z) > 0.3f);
    }
}

TEST_CASE("A raised hall stands on a foundation, and a pit in its floor is open to the outside where it reaches it") {

    auto params = with(3, 6.f, 14.f, 5.f, 0.05f);
    params.raised = 1.2f;
    params.standard = false;
    params.openings = {{Kind::Gate, Wall::Back, 0.f, 3.f, 3.f, 0.f, 1.f}, {Kind::Gate, Wall::Front, 0.f, 3.f, 3.f, 0.f, 1.f}};
    constexpr float out = 7.f + FactoryHall::wallThickness, deep = FactoryHall::pitDepth;
    params.pits = {{-1.f, 1.f, -out, -5.f}, {3.f, 4.f, 1.f, 2.f}};
    const auto hall = FactoryHall::create(params);
    for (const auto* child : hall->children) CHECK(badTriangles(*dynamic_cast<const Mesh&>(*child).geometry()) == 0);

    const Soup soup(*hall);
    const Vector3 down(0.f, -1.f, 0.f), in(0.f, 0.f, 1.f);
    CHECK_THAT(soup.hit({0.f, 1.f, -4.5f}, down), WithinAbs(1., 1e-3));
    CHECK_THAT(soup.hit({1.5f, 1.f, -6.f}, down), WithinAbs(1., 1e-3));
    CHECK_THAT(soup.hit({0.f, 1.f, -6.f}, down), WithinAbs(1. + deep, 1e-3));
    CHECK_THAT(soup.hit({3.5f, 1.f, 1.5f}, down), WithinAbs(1. + deep, 1e-3));
    // From the ground outside: to the pit's far end, and against the foundation beside it, under it and under a gate without one.
    CHECK_THAT(soup.hit({0.f, -0.3f, -out - 2.f}, in), WithinAbs(out + 2. - 5., 1e-3));
    CHECK_THAT(soup.hit({1.3f, -0.3f, -out - 2.f}, in), WithinAbs(2., 0.03));
    CHECK_THAT(soup.hit({0.f, -1.f, -out - 2.f}, in), WithinAbs(2., 0.03));
    CHECK_THAT(soup.hit({0.f, -0.3f, out + 2.f}, {0.f, 0.f, -1.f}), WithinAbs(2., 0.03));

    const auto boxes = hall->colliders();
    const auto solid = [&](const Vector3& at) {
        return std::any_of(boxes.begin(), boxes.end(), [&](const ColliderBox& b) {
            Quaternion back = b.rotation;
            Vector3 p = at;
            p.sub(b.center).applyQuaternion(back.invert());
            return std::abs(p.x) < b.size.x * 0.5f && std::abs(p.y) < b.size.y * 0.5f && std::abs(p.z) < b.size.z * 0.5f;
        });
    };
    // A pit's sides are solid down to its bottom.
    for (const float z : {-out + 0.05f, -6.f, -5.1f}) {
        CHECK_FALSE(solid({0.f, -0.3f, z}));
        CHECK(solid({0.f, -deep - 0.1f, z}));
        for (const float y : {-0.1f, -deep + 0.05f}) CHECK((solid({-1.05f, y, z}) && solid({1.05f, y, z})));
    }
    CHECK_FALSE(solid({3.5f, -0.3f, 1.5f}));
    for (const auto& [x, z] : {std::pair{2.95f, 1.5f}, std::pair{4.05f, 1.5f}, std::pair{3.5f, 0.95f}, std::pair{3.5f, 2.05f}}) CHECK(solid({x, -deep + 0.05f, z}));
    CHECK(solid({1.3f, -1.f, -7.08f}));
    CHECK(solid({0.f, -1.f, 7.08f}));
}
