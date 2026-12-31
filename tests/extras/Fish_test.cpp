#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/Fish.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/SoftMesh.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Matchers::WithinRel;

namespace {

    constexpr FishSpecies kinds[] = {FishSpecies::Saithe, FishSpecies::Cod, FishSpecies::Mackerel};

    FishParams small(FishSpecies species, std::uint64_t seed = 0) {

        FishParams p;
        p.species = species;
        p.seed = seed;
        p.textureSize = 64;
        return p;
    }

    const std::vector<float>& floats(const BufferGeometry& g, const char* name) { return g.getAttribute<float>(name)->array(); }

    Vector3 row(const std::vector<float>& from, unsigned int i) { return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]}; }

}// namespace

TEST_CASE("The same parameters give the same fish, another seed another") {

    for (const auto kind : kinds) {
        const auto a = makeFish(small(kind, 4)), b = makeFish(small(kind, 4)), c = makeFish(small(kind, 5));
        CHECK(floats(*a.levels[0], "position") == floats(*b.levels[0], "position"));
        CHECK(a.material->map->image().data<unsigned char>() == b.material->map->image().data<unsigned char>());
        CHECK(floats(*a.levels[0], "position") != floats(*c.levels[0], "position"));
        CHECK(a.material->map->image().data<unsigned char>() != c.material->map->image().data<unsigned char>());
    }
}

TEST_CASE("A fish is as long as asked for, with its snout along +z") {

    for (const auto kind : kinds) {
        auto p = small(kind);
        CHECK_THAT(makeFish(p).length, WithinRel(usualLength(kind), 1e-5f));
        p.length = 0.5f;
        const auto fish = makeFish(p);
        CHECK_THAT(fish.max.z - fish.min.z, WithinRel(0.5f, 0.02f));
        CHECK_THAT(fish.max.z, WithinRel(0.25f, 0.01f));
        // deeper than it is wide, and far longer than either
        CHECK(fish.max.y - fish.min.y > 0.15f * p.length);
        CHECK(fish.max.y - fish.min.y < 0.45f * p.length);
    }
}

TEST_CASE("Every triangle faces the way its normals point, on every level") {

    for (const float mouth : {0.f, 0.5f, 1.f})
    for (const auto kind : kinds) {
        CAPTURE(mouth, static_cast<int>(kind));
        auto params = small(kind, 2);
        params.mouth = mouth;
        const auto fish = makeFish(params);
        REQUIRE(fish.levels.size() == 4);
        std::size_t before = 0;
        for (const auto& g : fish.levels) {
            const auto &p = floats(*g, "position"), &n = floats(*g, "normal");
            const auto& index = g->getIndex()->array();
            std::size_t turned = 0, notUnit = 0, bad = 0;
            for (const float f : p) bad += std::isfinite(f) ? 0 : 1;
            for (std::size_t i = 0; i < n.size() / 3; ++i) notUnit += std::abs(row(n, static_cast<unsigned int>(i)).length() - 1.f) < 1e-3f ? 0 : 1;
            for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                const Vector3 a = row(p, index[i]);
                Vector3 face;
                face.crossVectors(row(p, index[i + 1]) - a, row(p, index[i + 2]) - a);
                if (face.length() < 1e-10f) continue;// a few microns across: rounding turns it either way
                turned += face.dot(row(n, index[i]) + row(n, index[i + 1]) + row(n, index[i + 2])) < 0.f ? 1 : 0;
            }
            CHECK(turned == 0);
            CHECK(bad == 0);
            CHECK(notUnit == 0);
            if (before > 0) CHECK(index.size() < 2 * before / 3);
            before = index.size();
        }
    }
}

TEST_CASE("The skin points outward and holds the weight that is said") {

    for (const auto kind : kinds) {
        const auto fish = makeFish(small(kind));
        const auto& p = floats(*fish.levels[0], "position");
        const auto& index = fish.levels[0]->getIndex()->array();
        double volume = 0.0;
        for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
            Vector3 c;
            c.crossVectors(row(p, index[i + 1]), row(p, index[i + 2]));
            volume += row(p, index[i]).dot(c) / 6.0;
        }
        // the fins and the eyes are little beside the body
        CHECK_THAT(static_cast<float>(1050.0 * volume), WithinRel(fish.mass, 0.06f));
        // Fulton's condition factor, 100 g/cm3: about 1 for these
        const float cm = 100.f * fish.length, k = 100.f * 1000.f * fish.mass / (cm * cm * cm);
        CHECK(k > 0.7f);
        CHECK(k < 1.2f);
    }
}

TEST_CASE("A well fed fish weighs more, and no longer") {

    for (const auto kind : kinds) {
        auto p = small(kind);
        const auto lean = makeFish(p);
        p.condition = 1.2f;
        const auto fat = makeFish(p);
        CHECK(fat.mass > 1.1f * lean.mass);
        CHECK(fat.mass < 1.25f * lean.mass);
        CHECK_THAT(fat.max.z - fat.min.z, WithinRel(lean.max.z - lean.min.z, 0.005f));
    }
}

TEST_CASE("A fish can be filled with flesh and dropped") {

    const auto fish = makeFish(small(FishSpecies::Cod));
    auto soft = SoftMesh::create(fish.levels[1], fish.material);
    REQUIRE(soft->tetCount() > 0);
    const float before = soft->center().y;
    soft->place(Matrix4().makeTranslation(0.f, 1.f, 0.f));
    soft->step(0.f);
    for (int i = 0; i < 6; ++i) {
        soft->step(1.f / 60.f);
        soft->solve();
    }
    CHECK(soft->center().y < before + 1.f);
    CHECK(soft->center().y > before + 0.8f);
}

TEST_CASE("The mouth opens, and only the head moves") {

    for (const auto kind : kinds) {
        CAPTURE(static_cast<int>(kind));
        auto p = small(kind);
        p.length = 1.f;
        const auto shut = makeFish(p);
        p.mouth = 1.f;
        const auto wide = makeFish(p);
        for (std::size_t level = 0; level < shut.levels.size(); ++level) {
            const auto &a = floats(*shut.levels[level], "position"), &b = floats(*wide.levels[level], "position");
            REQUIRE(a.size() == b.size());
            CHECK(shut.levels[level]->getIndex()->array() == wide.levels[level]->getIndex()->array());
            float down = 0.f, behind = 0.f;
            for (unsigned int i = 0; i < a.size() / 3; ++i) {
                const Vector3 from = row(a, i), moved = row(b, i) - from;
                if (from.z > 0.45f) down = std::max(down, -moved.y);
                if (from.z < 0.25f) behind = std::max(behind, moved.length());
            }
            // the jaw is some seven hundredths of the fish long and swings about 40 degrees
            CHECK(down > 0.03f);
            CHECK(behind == 0.f);
        }
        CHECK(wide.mass == shut.mass);
    }
}

TEST_CASE("The morph target opens the mouth the rest of the way") {

    auto p = small(FishSpecies::Cod);
    CHECK(makeFish(p).levels[0]->getMorphAttributes().empty());
    p.mouth = 1.f;
    const auto wide = makeFish(p);
    p.mouth = 0.3f;
    p.mouthMorph = true;
    const auto fish = makeFish(p);
    CHECK(fish.material->morphTargets);
    REQUIRE(fish.levels[0]->morphTargetsRelative);
    const auto& from = floats(*fish.levels[0], "position");
    const auto& to = floats(*wide.levels[0], "position");
    const auto& way = std::dynamic_pointer_cast<FloatBufferAttribute>(fish.levels[0]->getOrCreateMorphAttribute("position")->at(0))->array();
    REQUIRE(way.size() == from.size());
    float off = 0.f;
    for (std::size_t i = 0; i < way.size(); ++i) off = std::max(off, std::abs(from[i] + way[i] - to[i]));
    CHECK(off < 1e-6f);
}

TEST_CASE("A gaping fish can be filled too") {

    for (const auto kind : kinds) {
        auto p = small(kind);
        const auto shut = SoftMesh::create(makeFish(p).levels[1], nullptr)->tetCount();
        p.mouth = 1.f;
        const auto wide = SoftMesh::create(makeFish(p).levels[1], nullptr)->tetCount();
        CHECK(wide > shut * 3 / 4);
        CHECK(wide < shut * 5 / 4);
    }
}

TEST_CASE("One cannot look through a fish between its lips and its palate") {

    for (const auto kind : kinds) {
        for (const float mouth : {0.3f, 1.f}) {
            auto p = small(kind);
            p.mouth = mouth;
            const auto fish = makeFish(p);
            for (const auto& g : fish.levels) {
                const auto &at = floats(*g, "position"), &uv = floats(*g, "uv");
                const auto& index = g->getIndex()->array();
                using Place = std::array<long, 3>;
                const auto place = [&](unsigned int i) { return Place{std::lround(2e5f * at[3 * i]), std::lround(2e5f * at[3 * i + 1]), std::lround(2e5f * at[3 * i + 2])}; };
                std::map<std::pair<Place, Place>, int> sides;// how often an edge is there, less how often the other way round
                std::map<std::pair<Place, Place>, float> skin;
                for (std::size_t t = 0; t < index.size(); t += 3) {
                    for (std::size_t e = 0; e < 3; ++e) {
                        const auto i = index[t + e], j = index[t + (e + 1) % 3];
                        if (place(i) == place(j)) continue;
                        ++sides[{place(i), place(j)}], --sides[{place(j), place(i)}];
                        // of the skin, in front of the corner of the mouth
                        if (uv[2 * i + 1] < 0.625f && uv[2 * j + 1] < 0.625f && at[3 * i + 2] > 0.415f * fish.length) skin[{place(i), place(j)}] = (row(at, i) - row(at, j)).length();
                    }
                }
                float open = 0.f;
                for (const auto& [edge, length] : skin) open += sides[edge] > 0 ? length : 0.f;
                CHECK(open < (kind == FishSpecies::Cod ? 0.04f : 0.002f) * fish.length);// a cod has a barbel stuck into its chin
            }
        }
    }
}

TEST_CASE("No fish is heavy to draw, and each head has its shade in the maps") {

    for (const auto kind : kinds) {
        auto p = small(kind);
        p.textureSize = 256;
        const auto fish = makeFish(p);
        CHECK(fish.levels[0]->getIndex()->count() < 3 * 10000);
        const auto& m = *fish.material;
        REQUIRE(m.aoMap);
        CHECK(m.aoMap == m.roughnessMap);
        const auto& texels = m.aoMap->image().data<unsigned char>();
        std::size_t dark = 0;
        for (std::size_t i = 0; i < texels.size(); i += 4) dark += texels[i] < 128 ? 1 : 0;
        CHECK(dark > texels.size() / 4 / 200);// along the lips, in the nostrils, under the gill cover, in the throat
        CHECK(dark < texels.size() / 4 / 4);
    }
}
