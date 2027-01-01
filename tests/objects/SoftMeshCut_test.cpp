// Cutting a SoftMesh, on the CPU: a blade moves through a block, and what it leaves is closed, whole and smooth. The
// GPU solver is held to this one in tests/renderers/VulkanSoftMesh_test.cpp.

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/SoftMesh.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>

using namespace threepp;
using Catch::Approx;

namespace {

    constexpr float kTick = 1.f / 60.f;
    constexpr float kBlock = 0.12f * 0.06f * 0.06f;// m^3

    // 12 x 6 x 6 cm on a floor, cells of 1 cm.
    std::shared_ptr<SoftMesh> block(bool cuttable = true) {
        SoftMesh::Params p;
        p.cells         = 12;
        p.youngsModulus = 3e4f;
        p.viscosity     = 0.004f;
        p.maxSubstep    = 1.f / 960.f;
        if (cuttable) p.inside = MeshStandardMaterial::create();
        auto g = BoxGeometry::create(0.12f, 0.06f, 0.06f, 30, 15, 15);
        g->translate(0.f, 0.03f, 0.f);
        auto               m = SoftMesh::create(g, MeshStandardMaterial::create(), p);
        SoftMesh::Collider floor;
        floor.shape = SoftMesh::Collider::Shape::Plane;
        floor.a.set(0.f, 0.f, 0.f);
        floor.b.set(0.f, 1.f, 0.f);
        m->colliders.push_back(floor);
        return m;
    }

    // Its edge along z at (x, y), leaning to the right by `lean`.
    Matrix4 knife(float x, float y, float lean = 0.f) { return Matrix4().makeRotationZ(-lean).setPosition(x, y, 0.f); }

    int hold(SoftMesh& m, const Matrix4& at) {
        SoftMesh::Blade b;
        b.frame = m.addFrame(at);
        m.blades.push_back(b);
        return b.frame;
    }

    // From one place to another in so many frames.
    void stroke(SoftMesh& m, int frame, const std::array<float, 3>& from, const std::array<float, 3>& to, int frames) {
        for (int i = 1; i <= frames; ++i) {
            const float t = float(i) / float(frames), s = t * t * (3.f - 2.f * t);
            m.setFrame(frame, knife(from[0] + (to[0] - from[0]) * s, from[1] + (to[1] - from[1]) * s, from[2] + (to[2] - from[2]) * s));
            m.step(kTick);
            m.solve();
        }
    }

    struct Drawn {
        std::size_t inside = 0;  // triangles on cut faces
        std::size_t open   = 0;  // edges with nothing on the other side
        double      volume = 0;  // that the surface holds
        float       longest = 0; // edge
        float       rough  = 0;  // the steepest angle between a cut triangle and the blade, in degrees
    };

    Drawn drawn(const SoftMesh& m, const Vector3& square = {1.f, 0.f, 0.f}) {
        Drawn                                                          d;
        std::map<std::array<long, 3>, int>                             places;
        std::map<std::pair<int, int>, int>                             edges;
        for (const Mesh* mesh : {static_cast<const Mesh*>(&m), static_cast<const Mesh*>(m.inside().get())}) {
            const auto* p     = mesh->geometry()->getAttribute<float>("position");
            const auto& index = mesh->geometry()->getIndex()->array();
            const auto  n     = std::min<std::size_t>(index.size(), static_cast<std::size_t>(mesh->geometry()->drawRange.count));
            for (std::size_t i = 0; i + 2 < n; i += 3) {
                Vector3 v[3];
                int     id[3];
                for (int k = 0; k < 3; ++k) {
                    p->setFromBufferAttribute(v[k], index[i + k]);
                    id[k] = places.try_emplace({std::lround(v[k].x * 4e6), std::lround(v[k].y * 4e6), std::lround(v[k].z * 4e6)}, static_cast<int>(places.size())).first->second;
                }
                const Vector3 n3 = Vector3().crossVectors(Vector3(v[1]).sub(v[0]), Vector3(v[2]).sub(v[0]));
                d.volume += v[0].dot(Vector3().crossVectors(v[1], v[2])) / 6.0;
                for (int k = 0; k < 3; ++k) {
                    const int a = id[k], b = id[(k + 1) % 3];
                    d.longest = std::max(d.longest, v[k].distanceTo(v[(k + 1) % 3]));
                    if (a != b) edges[std::minmax(a, b)] += a < b ? 1 : -1;
                }
                if (mesh == &m) continue;
                ++d.inside;
                if (n3.length() > 4e-7f) d.rough = std::max(d.rough, std::acos(std::min(1.f, std::abs(n3.dot(square)) / n3.length())) * 57.2958f);
            }
        }
        for (const auto& [e, n] : edges) d.open += n != 0;
        return d;
    }

    // Each part weighs what it did, together and by its surface.
    void holds(const SoftMesh& m) {
        float all = 0.f;
        for (int p = 0; p < m.partCount(); ++p) all += m.volume(p);
        CHECK(all == Approx(kBlock).epsilon(1e-4));
        const auto d = drawn(m);
        CHECK(d.open == 0);
        CHECK(d.volume == Approx(kBlock).epsilon(0.04));// squeezed by its own weight
        CHECK(d.longest < 0.011f);                      // nothing strung from piece to piece
    }

}// namespace

TEST_CASE("a slanted cut makes two pieces with smooth faces") {

    auto        m    = block();
    const float lean = 0.4f;
    const auto  at   = [&](float s) { return std::array<float, 3>{s * std::sin(lean), 0.03f + s * std::cos(lean), lean}; };// s along the blade
    const int   k    = hold(*m, knife(at(0.06f)[0], at(0.06f)[1], lean));
    CHECK(m->partCount() == 1);
    CHECK(m->volume() == Approx(kBlock).epsilon(1e-4));
    CHECK(drawn(*m).inside == 0);

    stroke(*m, k, at(0.06f), at(-0.0323f), 40);
    REQUIRE(m->partCount() == 2);
    holds(*m);
    CHECK(m->volume(0) == Approx(m->volume(1)).epsilon(0.06));// it went through the middle; a piece weighs what its samples do

    // Drawn out again and pushed aside, they part; the floor holds both.
    stroke(*m, k, at(-0.0323f), at(0.07f), 30);
    const auto d = drawn(*m, Vector3(std::cos(lean), -std::sin(lean), 0.f));
    CHECK(d.inside > 200);
    CHECK(d.rough < 12.f);// no stairs: those of the cells would be at 23 and 67 degrees
    m->place(Matrix4().makeTranslation(m->center(1).x > m->center(0).x ? 0.1f : -0.1f, 0.f, 0.f), 1);
    for (int i = 0; i < 20; ++i) m->step(kTick), m->solve();
    holds(*m);
    CHECK(m->center(0).distanceTo(m->center(1)) > 0.08f);
    for (const auto& n : m->nodes()) CHECK(n.y > -0.006f);// the cage is wider than the body by up to half a cell
}

TEST_CASE("a cut part of the way leaves one piece, and another goes on from it") {

    auto      m = block();
    const int k = hold(*m, knife(0.f, 0.09f));
    stroke(*m, k, {0.f, 0.09f, 0.f}, {0.f, 0.03f, 0.f}, 30);
    CHECK(m->partCount() == 1);
    CHECK(drawn(*m).inside > 50);
    holds(*m);
    stroke(*m, k, {0.f, 0.03f, 0.f}, {0.f, 0.09f, 0.f}, 30);
    CHECK(m->partCount() == 1);
    holds(*m);
    const auto before = drawn(*m).inside;
    stroke(*m, k, {0.f, 0.09f, 0.f}, {0.f, 0.033f, 0.f}, 30);
    CHECK(drawn(*m).inside == before);// back in the slit it cuts nothing: no film is peeled off its side
    stroke(*m, k, {0.f, 0.033f, 0.f}, {0.f, -0.001f, 0.f}, 30);
    CHECK(m->partCount() == 2);
    CHECK(drawn(*m).inside < 3 * before);
    holds(*m);
}

TEST_CASE("pieces are cut again, and rest on one another") {

    auto      m = block();
    const int k = hold(*m, knife(0.05f, 0.09f, 0.5f));
    stroke(*m, k, {0.032f, 0.09f, 0.5f}, {-0.0163f, 0.0003f, 0.5f}, 40);
    REQUIRE(m->partCount() == 2);
    stroke(*m, k, {-0.0163f, 0.0003f, 0.5f}, {0.032f, 0.09f, 0.5f}, 20);
    stroke(*m, k, {0.032f, 0.09f, 0.5f}, {-0.032f, 0.09f, -0.5f}, 20);
    stroke(*m, k, {-0.032f, 0.09f, -0.5f}, {0.0163f, 0.0003f, -0.5f}, 40);
    REQUIRE(m->partCount() == 4);
    holds(*m);
    stroke(*m, k, {0.0163f, 0.0003f, -0.5f}, {-0.032f, 0.09f, -0.5f}, 20);
    for (int i = 0; i < 30; ++i) m->step(kTick), m->solve();
    holds(*m);
    // The wedge on top still lies on those below.
    std::array<float, 4> up{};
    for (int p = 0; p < 4; ++p) up[p] = m->center(p).y;
    std::sort(up.begin(), up.end());
    CHECK(up[0] > 0.005f);
    CHECK(up[3] > up[0] + 0.02f);
}

TEST_CASE("a skin of a few large triangles rests and is cut as well") {

    SoftMesh::Params p;
    p.cells         = 12;
    p.youngsModulus = 3e4f;
    p.maxSubstep    = 1.f / 960.f;
    p.inside        = MeshStandardMaterial::create();
    auto g = BoxGeometry::create(0.12f, 0.06f, 0.06f);// 12 of them
    g->translate(0.f, 0.03f, 0.f);
    auto               m = SoftMesh::create(g, MeshStandardMaterial::create(), p);
    SoftMesh::Collider floor;
    floor.shape = SoftMesh::Collider::Shape::Plane;
    floor.b.set(0.f, 1.f, 0.f);
    m->colliders.push_back(floor);
    const int k = hold(*m, knife(0.01f, 0.09f, 0.2f));
    stroke(*m, k, {0.02f, 0.09f, 0.2f}, {0.002f, -0.001f, 0.2f}, 40);
    REQUIRE(m->partCount() == 2);
    holds(*m);
    for (const auto& n : m->nodes()) CHECK(n.y > -0.006f);
}

TEST_CASE("a blade pushes a slice aside, and does not cut it or tip it over") {

    const float      grip = GENERATE(0.45f, 0.8f);
    SoftMesh::Params p;
    p.cells         = 7;
    p.youngsModulus = 3e4f;
    p.poissonRatio  = 0.3f;
    p.density       = 450.f;
    p.viscosity     = 0.004f;
    p.maxSubstep    = 1.f / 1920.f;
    p.inside        = MeshStandardMaterial::create();
    auto g = BoxGeometry::create(0.048f, 0.08f, 0.1f);
    g->translate(0.f, 0.04f, 0.f);
    auto               m = SoftMesh::create(g, MeshStandardMaterial::create(), p);
    SoftMesh::Collider floor;
    floor.shape    = SoftMesh::Collider::Shape::Plane;
    floor.friction = grip;
    floor.b.set(0.f, 1.f, 0.f);
    m->colliders.push_back(floor);
    SoftMesh::Blade b;// half as high as the slice
    b.a.set(0.f, 0.f, -0.13f);
    b.b.set(0.f, 0.f, 0.13f);
    b.height = 0.042f;
    b.frame  = m->addFrame(knife(-0.0255f, 0.0002f));
    m->blades.push_back(b);
    for (int i = 0; i < 20; ++i) m->step(kTick), m->solve();
    const float high = m->center().y;
    stroke(*m, b.frame, {-0.0255f, 0.0002f, 0.f}, {0.0305f, 0.0002f, 0.f}, 54);
    CHECK(m->partCount() == 1);
    CHECK(drawn(*m).inside == 0);
    CHECK(m->center().x == Approx(0.056f).margin(0.004f));
    CHECK(m->center().y == Approx(high).margin(0.002f));// on its side it would be 16 mm lower
}

TEST_CASE("the same strokes cut the same, to the bit, and a copy can be cut by itself") {

    auto       a = block(), b = block();
    const int  ka = hold(*a, knife(0.01f, 0.09f)), kb = hold(*b, knife(0.01f, 0.09f));
    stroke(*a, ka, {0.01f, 0.09f, 0.f}, {0.01f, 0.02f, 0.f}, 30);
    stroke(*b, kb, {0.01f, 0.09f, 0.f}, {0.01f, 0.02f, 0.f}, 30);
    REQUIRE(a->nodeCount() == b->nodeCount());
    bool same = true;
    for (std::size_t i = 0; i < a->nodes().size(); ++i) same = same && a->nodes()[i].equals(b->nodes()[i]);
    CHECK(same);

    auto c = std::dynamic_pointer_cast<SoftMesh>(a->clone());
    REQUIRE(c);
    REQUIRE(c->inside());
    CHECK(c->inside() != a->inside());
    stroke(*c, ka, {0.01f, 0.02f, 0.f}, {0.01f, 0.0003f, 0.f}, 20);
    CHECK(c->partCount() == 2);
    CHECK(a->partCount() == 1);
    holds(*c);
    holds(*a);
}

TEST_CASE("what cannot be cut says so, and a blade far away costs no new cage") {

    auto plain = block(false);
    CHECK_FALSE(plain->inside());
    hold(*plain, knife(0.f, 0.2f));
    CHECK_THROWS(plain->step(kTick));

    SoftMesh::Params p;
    p.inside = MeshStandardMaterial::create();
    p.hollow = true;
    CHECK_THROWS(SoftMesh::create(BoxGeometry::create(0.1f, 0.1f, 0.1f), MeshStandardMaterial::create(), p));

    auto       m = block();
    const int  k = hold(*m, knife(0.f, 0.5f));
    const auto nodes = m->nodeCount();
    stroke(*m, k, {0.f, 0.5f, 0.f}, {0.05f, 0.3f, 0.f}, 10);
    CHECK(m->nodeCount() == nodes);
    CHECK(drawn(*m).inside == 0);
}
