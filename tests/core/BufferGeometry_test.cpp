
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/AttributeView.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <cstdint>
#include <memory>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    // Three vertices; every normal +Z, every tangent +X with handedness +1.
    std::shared_ptr<BufferGeometry> makeTriangle() {

        auto geometry = BufferGeometry::create();

        geometry->setAttribute("position", FloatBufferAttribute::create(
                                                   std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0}, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(
                                                 std::vector<float>{0, 0, 1, 0, 0, 1, 0, 0, 1}, 3));
        geometry->setAttribute("tangent", FloatBufferAttribute::create(
                                                  std::vector<float>{1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1}, 4));

        return geometry;
    }

    // The same triangle after compressAttributes: normal and tangent are Int16.
    std::shared_ptr<BufferGeometry> makeCompressedTriangle() {

        auto geometry = makeTriangle();

        REQUIRE(compressAttributes(*geometry) > 0);
        REQUIRE(geometry->getAttribute("normal")->type() == AttributeType::Int16);
        REQUIRE(geometry->getAttribute("tangent")->type() == AttributeType::Int16);

        return geometry;
    }

    // Two morph targets of the triangle, as deltas.
    std::shared_ptr<BufferGeometry> makeMorphingTriangle() {

        auto geometry = makeTriangle();

        auto* targets = geometry->getOrCreateMorphAttribute("position");
        targets->emplace_back(FloatBufferAttribute::create(std::vector<float>{0, 0, 1, 0, 0, 1, 0, 0, 1}, 3));
        targets->emplace_back(FloatBufferAttribute::create(std::vector<float>{0, 0, 2, 0, 0, 2, 0, 0, 2}, 3));
        geometry->morphTargetsRelative = true;

        return geometry;
    }

}// namespace

// ---------------------------------------------------------------------------
// applyMatrix4 on narrow attributes
// ---------------------------------------------------------------------------

TEST_CASE("rotating a geometry turns the normals and tangents compressAttributes narrowed") {

    auto geometry = makeCompressedTriangle();

    // A quarter turn about Y takes +Z to +X and +X to -Z.
    geometry->rotateY(math::PI / 2);

    const FloatAttributeView normal(geometry->getAttribute("normal"));
    const FloatAttributeView tangent(geometry->getAttribute("tangent"));
    REQUIRE(normal.count() == 3);
    REQUIRE(tangent.count() == 3);

    for (int v = 0; v < 3; ++v) {

        CHECK_THAT(normal[v * 3 + 0], WithinAbs(1.f, 1e-3f));
        CHECK_THAT(normal[v * 3 + 1], WithinAbs(0.f, 1e-3f));
        CHECK_THAT(normal[v * 3 + 2], WithinAbs(0.f, 1e-3f));

        CHECK_THAT(tangent[v * 4 + 0], WithinAbs(0.f, 1e-3f));
        CHECK_THAT(tangent[v * 4 + 1], WithinAbs(0.f, 1e-3f));
        CHECK_THAT(tangent[v * 4 + 2], WithinAbs(-1.f, 1e-3f));
        CHECK_THAT(tangent[v * 4 + 3], WithinAbs(1.f, 1e-3f));// handedness is not a direction
    }

    // The positions went through the same turn: (1, 0, 0) -> (0, 0, -1).
    const auto* position = geometry->getAttribute<float>("position");
    REQUIRE(position != nullptr);
    CHECK_THAT(position->getX(1), WithinAbs(0.f, 1e-5f));
    CHECK_THAT(position->getZ(1), WithinAbs(-1.f, 1e-5f));
}

TEST_CASE("translate and center work on a geometry whose normals are narrowed") {

    auto geometry = makeCompressedTriangle();

    geometry->translate(1.f, 2.f, 3.f);

    const FloatAttributeView position(geometry->getAttribute("position"));
    CHECK_THAT(position[3], WithinAbs(2.f, 1e-5f));// vertex 1, x
    CHECK_THAT(position[4], WithinAbs(2.f, 1e-5f));// vertex 1, y
    CHECK_THAT(position[5], WithinAbs(3.f, 1e-5f));// vertex 1, z

    // A translation leaves directions alone.
    const FloatAttributeView normal(geometry->getAttribute("normal"));
    CHECK_THAT(normal[2], WithinAbs(1.f, 1e-3f));

    geometry->center();

    REQUIRE(geometry->boundingBox.has_value());
    Vector3 middle;
    geometry->boundingBox->getCenter(middle);
    CHECK_THAT(middle.x, WithinAbs(0.f, 1e-5f));
    CHECK_THAT(middle.y, WithinAbs(0.f, 1e-5f));
    CHECK_THAT(middle.z, WithinAbs(0.f, 1e-5f));
}

TEST_CASE("a narrow position survives a transform") {

    auto geometry = BufferGeometry::create();

    // unorm16 positions in [0, 1]
    geometry->setAttribute("position", Uint16BufferAttribute::create(
                                               std::vector<std::uint16_t>{0, 0, 0, 65535, 0, 0, 0, 65535, 0}, 3, true));

    geometry->translate(1.f, 0.f, 0.f);

    const FloatAttributeView position(geometry->getAttribute("position"));
    REQUIRE(position.count() == 3);
    CHECK_THAT(position[0], WithinAbs(1.f, 1e-4f));
    CHECK_THAT(position[3], WithinAbs(2.f, 1e-4f));
    CHECK_THAT(position[7], WithinAbs(1.f, 1e-4f));
}

// applyMatrix4 centres the new sphere on the box it has just computed instead
// of building that box a second time; the result must not change.
TEST_CASE("a transform leaves the bounding sphere computeBoundingSphere gives") {

    for (auto geometry : {makeTriangle(), makeMorphingTriangle()}) {

        geometry->rotateX(0.7f);
        geometry->translate(0.25f, -1.5f, 3.f);

        REQUIRE(geometry->boundingSphere.has_value());
        const Sphere sphere = *geometry->boundingSphere;

        geometry->computeBoundingSphere();
        CHECK(sphere.center == geometry->boundingSphere->center);
        CHECK(sphere.radius == geometry->boundingSphere->radius);
    }
}

TEST_CASE("computeVertexNormals averages shared vertices and keeps soup corners flat") {

    // A bent quad: two triangles sharing the edge 1-2.
    auto indexed = BufferGeometry::create();
    indexed->setAttribute("position", FloatBufferAttribute::create(
                                              std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1}, 3));
    indexed->setIndex(std::vector<unsigned int>{0, 1, 2, 2, 1, 3});
    indexed->computeVertexNormals();

    const auto* n = indexed->getAttribute<float>("normal");
    REQUIRE(n);
    REQUIRE(n->count() == 4);
    // Vertex 0 is only in the flat first triangle.
    CHECK_THAT(n->getZ(0), WithinAbs(1.f, 1e-6f));
    // Vertices 1 and 2 average both faces, so they lean towards the bend.
    CHECK(n->getZ(1) < 1.f);
    CHECK_THAT(n->getX(1) * n->getX(1) + n->getY(1) * n->getY(1) + n->getZ(1) * n->getZ(1), WithinAbs(1.f, 1e-5f));

    // The triangle soup gives each corner its own face normal.
    auto soup = indexed->toNonIndexed();
    soup->deleteAttribute("normal");
    soup->computeVertexNormals();
    const auto* s = soup->getAttribute<float>("normal");
    REQUIRE(s);
    REQUIRE(s->count() == 6);
    CHECK_THAT(s->getZ(0), WithinAbs(1.f, 1e-6f));
    CHECK_THAT(s->getZ(2), WithinAbs(1.f, 1e-6f));
    CHECK(s->getX(3) == s->getX(5));
    CHECK(s->getZ(3) == s->getZ(5));
}

TEST_CASE("computeVertexNormals follows a geometry that is rebuilt with another vertex count") {

    // A square of cells by cells in the xy plane.
    const auto build = [](BufferGeometry& geometry, unsigned int cells, bool indexed) {
        std::vector<float> corners;
        std::vector<unsigned int> index;
        const unsigned int row = cells + 1;
        for (unsigned int y = 0; y < row; ++y) {
            for (unsigned int x = 0; x < row; ++x) {
                corners.insert(corners.end(), {static_cast<float>(x), static_cast<float>(y), 0.f});
            }
        }
        for (unsigned int y = 0; y < cells; ++y) {
            for (unsigned int x = 0; x < cells; ++x) {
                const unsigned int a = y * row + x;
                index.insert(index.end(), {a, a + 1, a + row + 1, a, a + row + 1, a + row});
            }
        }
        if (indexed) {
            geometry.setAttribute("position", FloatBufferAttribute::create(corners, 3));
            geometry.setIndex(index);
            return;
        }
        std::vector<float> soup;
        for (const auto i : index) soup.insert(soup.end(), {corners[i * 3], corners[i * 3 + 1], corners[i * 3 + 2]});
        geometry.setAttribute("position", FloatBufferAttribute::create(soup, 3));
    };

    for (const bool indexed : {true, false}) {

        INFO((indexed ? "indexed" : "not indexed"));
        auto geometry = BufferGeometry::create();

        // more vertices, then fewer
        for (const unsigned int cells : {2u, 40u, 3u}) {

            INFO(cells << " cells a side");
            build(*geometry, cells, indexed);
            geometry->computeVertexNormals();

            const auto* position = geometry->getAttribute<float>("position");
            const auto* normal = geometry->getAttribute<float>("normal");
            REQUIRE(normal->count() >= position->count());

            int wrong = 0;
            for (int i = 0; i < position->count(); ++i) {
                if (normal->getX(i) != 0.f || normal->getY(i) != 0.f || normal->getZ(i) != 1.f) ++wrong;
            }
            CHECK(wrong == 0);
        }
    }
}

TEST_CASE("normalizeNormals on a geometry without normals does nothing") {

    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0}, 3));

    geometry->normalizeNormals();

    CHECK_FALSE(geometry->hasAttribute("normal"));
}

// ---------------------------------------------------------------------------
// copy and clone
// ---------------------------------------------------------------------------

TEST_CASE("clone keeps the morph targets") {

    auto source = makeMorphingTriangle();

    auto clone = source->clone();

    CHECK(clone->morphTargetsRelative);

    const auto* targets = clone->getMorphAttribute("position");
    REQUIRE(targets != nullptr);
    REQUIRE(targets->size() == 2);

    // the same values, in attributes of its own
    const auto* original = source->getMorphAttribute("position");
    REQUIRE(original != nullptr);
    CHECK((*targets)[0] != (*original)[0]);

    const FloatAttributeView first((*targets)[0].get());
    const FloatAttributeView second((*targets)[1].get());
    CHECK(first[2] == 1.f);
    CHECK(second[2] == 2.f);

    (*targets)[0]->typed<float>()->setZ(0, 9.f);
    CHECK((*original)[0]->typed<float>()->getZ(0) == 1.f);
}

TEST_CASE("copy replaces the morph targets the destination had") {

    auto destination = makeMorphingTriangle();
    destination->getOrCreateMorphAttribute("normal")->emplace_back(
            FloatBufferAttribute::create(std::vector<float>{0, 0, 1, 0, 0, 1, 0, 0, 1}, 3));

    SECTION("a source without morph targets") {

        auto source = makeTriangle();

        destination->copy(*source);

        CHECK(destination->getMorphAttributes().empty());
        CHECK_FALSE(destination->morphTargetsRelative);
    }

    SECTION("a source with fewer morph targets") {

        auto source = makeTriangle();
        source->getOrCreateMorphAttribute("position")->emplace_back(
                FloatBufferAttribute::create(std::vector<float>{0, 1, 0, 0, 1, 0, 0, 1, 0}, 3));

        destination->copy(*source);

        const auto* targets = destination->getMorphAttribute("position");
        REQUIRE(targets != nullptr);
        CHECK(targets->size() == 1);
        CHECK(destination->getMorphAttribute("normal") == nullptr);
        CHECK_FALSE(destination->morphTargetsRelative);
    }
}

TEST_CASE("copy tells a renderer that the morph targets changed") {

    auto destination = makeMorphingTriangle();
    const auto version = destination->attributesVersion();

    // nothing to copy over its attributes or its morph targets
    destination->copy(*BufferGeometry::create());

    CHECK(destination->attributesVersion() != version);
    CHECK(destination->getMorphAttributes().empty());
}

// ---------------------------------------------------------------------------
// toNonIndexed
// ---------------------------------------------------------------------------

TEST_CASE("toNonIndexed keeps narrow attributes narrow") {

    auto geometry = BufferGeometry::create();

    geometry->setAttribute("position", FloatBufferAttribute::create(
                                               std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0}, 3));
    geometry->setAttribute("normal", Int16BufferAttribute::create(
                                             std::vector<std::int16_t>{0, 0, 32767, 32767, 0, 0, 0, 32767, 0, 0, 0, -32767}, 3, true));
    geometry->setAttribute("uv", Uint16BufferAttribute::create(
                                         std::vector<std::uint16_t>{0, 0, 65535, 0, 65535, 65535, 0, 65535}, 2, true));
    geometry->setAttribute("color", Uint8BufferAttribute::create(
                                            std::vector<std::uint8_t>{255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255}, 3, true));
    geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 0, 2, 3});

    std::shared_ptr<BufferGeometry> flat;
    REQUIRE_NOTHROW(flat = geometry->toNonIndexed());
    REQUIRE(flat != nullptr);

    CHECK_FALSE(flat->hasIndex());

    // the vertices come out in index order: 0, 1, 2, 0, 2, 3
    const auto* position = flat->getAttribute<float>("position");
    REQUIRE(position != nullptr);
    CHECK(position->count() == 6);
    CHECK(position->array() == std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0});

    const auto* normal = flat->getAttribute<std::int16_t>("normal");
    REQUIRE(normal != nullptr);
    CHECK(normal->normalized());
    CHECK(normal->count() == 6);
    CHECK(normal->array() == std::vector<std::int16_t>{0, 0, 32767, 32767, 0, 0, 0, 32767, 0, 0, 0, 32767, 0, 32767, 0, 0, 0, -32767});

    const auto* uv = flat->getAttribute<std::uint16_t>("uv");
    REQUIRE(uv != nullptr);
    CHECK(uv->normalized());
    CHECK(uv->array() == std::vector<std::uint16_t>{0, 0, 65535, 0, 65535, 65535, 0, 0, 65535, 65535, 0, 65535});

    const auto* color = flat->getAttribute<std::uint8_t>("color");
    REQUIRE(color != nullptr);
    CHECK(color->normalized());
    CHECK(color->array() == std::vector<std::uint8_t>{255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255});
}

TEST_CASE("toNonIndexed keeps narrow morph targets") {

    auto geometry = BufferGeometry::create();

    geometry->setAttribute("position", FloatBufferAttribute::create(
                                               std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0}, 3));
    geometry->getOrCreateMorphAttribute("normal")->emplace_back(
            Int16BufferAttribute::create(std::vector<std::int16_t>{0, 0, 32767, 0, 32767, 0, 32767, 0, 0}, 3, true));
    geometry->morphTargetsRelative = true;
    geometry->setIndex(std::vector<unsigned int>{2, 1, 0});

    std::shared_ptr<BufferGeometry> flat;
    REQUIRE_NOTHROW(flat = geometry->toNonIndexed());
    REQUIRE(flat != nullptr);

    CHECK(flat->morphTargetsRelative);

    const auto* targets = flat->getMorphAttribute("normal");
    REQUIRE(targets != nullptr);
    REQUIRE(targets->size() == 1);

    const auto* target = (*targets)[0]->typed<std::int16_t>();
    REQUIRE(target != nullptr);
    CHECK(target->array() == std::vector<std::int16_t>{32767, 0, 0, 0, 32767, 0, 0, 0, 32767});
}
