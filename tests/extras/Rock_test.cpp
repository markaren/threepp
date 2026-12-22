#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/vegetation/Undergrowth.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;
using Catch::Matchers::WithinAbs;

namespace {

    constexpr RockShape shapes[] = {RockShape::Boulder, RockShape::Block, RockShape::Slab, RockShape::Cobble, RockShape::Outcrop};

    RockParams small(RockShape shape, std::uint64_t seed) {

        RockParams p;
        p.shape = shape;
        p.seed = seed;
        p.textureSize = 64;
        return p;
    }

    Vector3 row(const std::vector<float>& from, unsigned int i) {

        return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]};
    }

    // What the texture's texels look like on the surface, over the triangles above the ground.
    struct Stretch {
        float typical = 0.f;// long side over short, half the area is under it
        float most = 0.f;   // and 99 % of it
    };
    Stretch stretch(const BufferGeometry& g) {

        const auto& p = g.getAttribute<float>("position")->array();
        const auto& uv = g.getAttribute<float>("uv")->array();
        const auto& index = g.getIndex()->array();
        std::vector<std::pair<float, float>> sides;// ratio, area
        float all = 0.f;
        for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
            const auto a = row(p, index[i]);
            auto e1 = row(p, index[i + 1]), e2 = row(p, index[i + 2]);
            if (a.y < 0.f) continue;
            e1.sub(a);
            e2.sub(a);
            const float u0 = uv[index[i] * 2], v0 = uv[index[i] * 2 + 1];
            const float u1 = uv[index[i + 1] * 2] - u0, v1 = uv[index[i + 1] * 2 + 1] - v0;
            const float u2 = uv[index[i + 2] * 2] - u0, v2 = uv[index[i + 2] * 2 + 1] - v0;
            const float det = u1 * v2 - u2 * v1;
            Vector3 du, dv, n;
            du.addScaledVector(e1, v2 / det).addScaledVector(e2, -v1 / det);
            dv.addScaledVector(e1, -u2 / det).addScaledVector(e2, u1 / det);
            // The singular values of the map from the texture to the surface.
            const float e = du.dot(du), f = du.dot(dv), h = dv.dot(dv);
            const float mean = 0.5f * (e + h), off = std::sqrt(0.25f * (e - h) * (e - h) + f * f);
            const float area = 0.5f * n.crossVectors(e1, e2).length();
            sides.emplace_back(std::sqrt((mean + off) / std::max(mean - off, 1e-12f)), area);
            all += area;
        }
        std::sort(sides.begin(), sides.end());
        Stretch out;
        float sum = 0.f;
        for (const auto& [ratio, area] : sides) {
            sum += area;
            if (sum <= 0.5f * all) out.typical = ratio;
            if (sum <= 0.99f * all) out.most = ratio;
        }
        return out;
    }

    std::array<float, 3> meanColour(const Rock& rock) {

        const auto& px = rock.material->map->image().data<unsigned char>();
        std::array<float, 3> sum{};
        for (std::size_t i = 0; i < px.size(); i += 4) {
            for (int c = 0; c < 3; ++c) sum[c] += px[i + c];
        }
        for (auto& c : sum) c /= static_cast<float>(px.size() / 4);
        return sum;
    }

    // The share of the texture that is clearly green.
    float green(const Rock& rock) {

        const auto& px = rock.material->map->image().data<unsigned char>();
        std::size_t n = 0;
        for (std::size_t i = 0; i < px.size(); i += 4) n += px[i + 1] > px[i] && px[i + 1] > px[i + 2] + 30;
        return static_cast<float>(n) / static_cast<float>(px.size() / 4);
    }

}// namespace

TEST_CASE("a rock is the same every time") {

    const auto a = makeRock(small(RockShape::Block, 7)), b = makeRock(small(RockShape::Block, 7)), c = makeRock(small(RockShape::Block, 8));
    REQUIRE(a.levels.size() == 6);
    for (std::size_t i = 0; i < a.levels.size(); ++i) {
        CHECK(a.levels[i]->getAttribute<float>("position")->array() == b.levels[i]->getAttribute<float>("position")->array());
    }
    CHECK(a.material->map->image().data<unsigned char>() == b.material->map->image().data<unsigned char>());
    CHECK(a.material->normalMap->image().data<unsigned char>() == b.material->normalMap->image().data<unsigned char>());
    CHECK(a.levels[0]->getAttribute<float>("position")->array() != c.levels[0]->getAttribute<float>("position")->array());
}

TEST_CASE("a rock has the size asked for and stands in the ground") {

    for (const auto shape : shapes) {
        for (std::uint64_t seed = 0; seed < 6; ++seed) {
            auto p = small(shape, seed);
            p.size = shape == RockShape::Cobble ? 0.2f : 1.f + static_cast<float>(seed);
            const auto rock = makeRock(p);
            INFO("shape " << static_cast<int>(shape) << " seed " << seed);
            const float longest = std::max(rock.max.x - rock.min.x, rock.max.z - rock.min.z);
            CHECK_THAT(longest, WithinAbs(p.size, 0.06f * p.size));
            CHECK_THAT(rock.min.x + rock.max.x, WithinAbs(0.f, 0.06f * p.size));
            CHECK_THAT(rock.min.z + rock.max.z, WithinAbs(0.f, 0.06f * p.size));
            CHECK(rock.min.y < -0.02f * p.size);
            CHECK(rock.max.y > 0.05f * p.size);
        }
    }
}

TEST_CASE("a rock is closed, faces outwards and keeps its shape from level to level") {

    for (const auto shape : shapes) {
        INFO("shape " << static_cast<int>(shape));
        const auto rock = makeRock(small(shape, 3));
        const std::size_t triangles[] = {294912, 73728, 18432, 4608, 1152, 288};
        REQUIRE(rock.levels.size() == 6);
        float finest = 0.f;
        for (std::size_t l = 0; l < rock.levels.size(); ++l) {
            INFO("level " << l);
            const auto& p = rock.levels[l]->getAttribute<float>("position")->array();
            const auto& n = rock.levels[l]->getAttribute<float>("normal")->array();
            const auto& index = rock.levels[l]->getIndex()->array();
            REQUIRE(index.size() == 3 * triangles[l]);
            CHECK(std::all_of(p.begin(), p.end(), [](float v) { return std::isfinite(v); }));
            float volume = 0.f;
            for (std::size_t i = 0; i < index.size(); i += 3) {
                Vector3 c;
                c.crossVectors(row(p, index[i + 1]), row(p, index[i + 2]));
                volume += row(p, index[i]).dot(c) / 6.f;
            }
            CHECK(volume > 0.f);
            if (l == 0) finest = volume;
            CHECK_THAT(volume, WithinAbs(finest, (l == 5 ? 0.12f : 0.05f) * finest));

            std::size_t bad = 0;
            for (std::size_t i = 0; i < n.size() / 3; ++i) bad += std::abs(row(n, static_cast<unsigned int>(i)).length() - 1.f) > 1e-3f;
            CHECK(bad == 0);

            // The square's edges fold in their middles onto themselves: no gap along the seams.
            const int side = static_cast<int>(std::lround(std::sqrt(static_cast<float>(p.size() / 3)))) - 1;
            float gap = 0.f, turn = 1.f;
            for (int i = 0; i <= side; ++i) {
                const auto at = [&](int x, int y) { return static_cast<unsigned int>(y * (side + 1) + x); };
                const std::pair<unsigned int, unsigned int> seams[] = {
                        {at(i, 0), at(side - i, 0)}, {at(i, side), at(side - i, side)}, {at(0, i), at(0, side - i)}, {at(side, i), at(side, side - i)}};
                for (const auto& [a, b] : seams) {
                    gap = std::max(gap, row(p, a).distanceTo(row(p, b)));
                    turn = std::min(turn, row(n, a).dot(row(n, b)));
                }
            }
            CHECK(gap < 2e-3f);
            CHECK(turn > 0.98f);
        }
    }
}

TEST_CASE("a rock's texture is not stretched") {

    for (const auto shape : shapes) {
        for (std::uint64_t seed = 0; seed < 12; ++seed) {
            auto p = small(shape, seed);
            p.size = 0.9f;
            const auto s = stretch(*makeRock(p).levels[2]);
            INFO("shape " << static_cast<int>(shape) << " seed " << seed << ": " << s.typical << " " << s.most);
            CHECK(s.typical < 1.8f);
            // A slab's steps are thin and face away from its middle.
            CHECK(s.most < (shape == RockShape::Slab ? 5.f : 2.4f));
        }
    }
}

TEST_CASE("a rock's looks and stones differ") {

    const auto look = [](RockLook l) {
        auto p = small(RockShape::Boulder, 2);
        return makeRock(p.dress(l));
    };
    CHECK(green(look(RockLook::Broken)) == 0.f);
    CHECK(green(look(RockLook::Weathered)) < 0.01f);
    CHECK(green(look(RockLook::Mossy)) > 0.15f);
    const auto broken = meanColour(look(RockLook::Broken)), weathered = meanColour(look(RockLook::Weathered));
    CHECK(broken[1] > weathered[1] + 15.f);                    // clean stone is paler
    CHECK(weathered[0] - weathered[2] > broken[0] - broken[2]);// an old skin browner

    RockParams p;
    p.size = 3.f;
    p.stone = Stone::Granite;
    p.dress(RockLook::Mossy);
    CHECK(p.size == 3.f);
    CHECK(p.stone == Stone::Granite);

    const auto stone = [](Stone s) {
        auto q = small(RockShape::Block, 2);
        q.stone = s;
        return meanColour(makeRock(q.dress(RockLook::Broken)));
    };
    const auto gneiss = stone(Stone::Gneiss), granite = stone(Stone::Granite), basalt = stone(Stone::Basalt), sandstone = stone(Stone::Sandstone);
    CHECK(basalt[1] < gneiss[1] - 20.f);
    CHECK(basalt[1] < granite[1] - 20.f);
    CHECK(sandstone[0] - sandstone[2] > granite[0] - granite[2] + 20.f);
}

TEST_CASE("a rock's finest triangles are small whatever its size") {

    for (const float size : {0.2f, 0.49f, 0.6f, 0.99f, 1.f, 2.f, 6.f}) {
        auto p = small(RockShape::Boulder, 4);
        p.size = size;
        const auto rock = makeRock(p);
        const auto& position = rock.levels[0]->getAttribute<float>("position")->array();
        const auto& index = rock.levels[0]->getIndex()->array();
        std::vector<float> sides;
        for (std::size_t i = 0; i < index.size(); i += 3) sides.push_back(row(position, index[i]).distanceTo(row(position, index[i + 1])));
        std::nth_element(sides.begin(), sides.begin() + static_cast<std::ptrdiff_t>(sides.size() / 2), sides.end());
        INFO("size " << size);
        CHECK(sides[sides.size() / 2] < (size > 2.f ? 0.04f : 0.012f));
        CHECK(rock.levels.back()->getIndex()->count() == 3 * 288);
    }
}

TEST_CASE("createRock puts the levels under a LOD node") {

    const auto rock = makeRock(small(RockShape::Slab, 1));
    CHECK(rock.density == densityOf(Stone::Gneiss));
    const auto lod = createRock(rock);
    const auto& levels = lod->getLevels();
    REQUIRE(levels.size() == 6);
    CHECK(levels[0].distance == 0.f);
    const Material* material = nullptr;
    for (std::size_t i = 0; i < levels.size(); ++i) {
        if (i > 0) CHECK(levels[i].distance > levels[i - 1].distance);
        const auto* mesh = levels[i].object->as<Mesh>();
        REQUIRE(mesh);
        CHECK(mesh->geometry() == rock.levels[i]);
        CHECK(mesh->castShadow);
        if (i > 0) CHECK(mesh->material().get() == material);
        material = mesh->material().get();
    }
}

TEST_CASE("undergrowth stands on its foot, a tuft of its own for every seed") {

    const std::pair<const char*, std::shared_ptr<BufferGeometry> (*)(int)> kinds[] = {
            {"grass", [](int s) { return vegetation::makeGrassTuft(s); }},
            {"dry grass", [](int s) { return vegetation::makeGrassTuft(s, true); }},
            {"bilberry", [](int s) { return vegetation::makeBilberry(s); }},
            {"fern", [](int s) { return vegetation::makeFern(s); }},
            {"flowers", [](int s) { return vegetation::makeFlowers(s, {0.8f, 0.6f, 0.02f}); }}};
    for (const auto& [name, make] : kinds) {
        INFO(name);
        const auto a = make(1), b = make(2);
        CHECK(a->getAttribute<float>("position")->array() == make(1)->getAttribute<float>("position")->array());
        CHECK(a->getAttribute<float>("position")->array() != b->getAttribute<float>("position")->array());
        a->computeBoundingBox();
        CHECK(a->boundingBox->min().y > -0.05f);
        CHECK(a->boundingBox->max().y > 0.12f);
        CHECK(a->boundingBox->max().y < 0.7f);
        CHECK(a->hasAttribute("color"));
    }
}
