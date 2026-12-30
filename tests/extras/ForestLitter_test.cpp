#include <catch2/catch_test_macros.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/BarkRelief.hpp"
#include "threepp/extras/vegetation/DeadWood.hpp"
#include "threepp/extras/vegetation/ForestLitter.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeGenerator.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    Vector3 at(const std::vector<float>& a, unsigned int i) { return {a[3 * i], a[3 * i + 1], a[3 * i + 2]}; }

    size_t triangles(const BufferGeometry& g) { return g.getIndex()->count() / 3; }

    // Finite, normals of length one that agree with the winding, colours and maps' coordinates in range.
    void checkSound(const BufferGeometry& g) {
        const auto& position = g.getAttribute<float>("position")->array();
        const auto& normal = g.getAttribute<float>("normal")->array();
        const auto& color = g.getAttribute<float>("color")->array();
        const auto& index = g.getIndex()->array();
        bool good = !index.empty() && position.size() == normal.size() && position.size() == color.size();
        for (unsigned int i = 0; good && i < position.size() / 3; ++i) {
            good = std::isfinite(at(position, i).lengthSq()) && std::abs(at(normal, i).length() - 1.f) < 1e-3f && at(color, i).x > 0.f;
        }
        REQUIRE(good);
        float with = 0.f, against = 0.f;
        for (size_t t = 0; t + 2 < index.size(); t += 3) {
            const Vector3 a = at(position, index[t]);
            const Vector3 n = Vector3().crossVectors(at(position, index[t + 1]) - a, at(position, index[t + 2]) - a);
            const float d = n.dot(at(normal, index[t]) + at(normal, index[t + 1]) + at(normal, index[t + 2]));
            (d >= 0.f ? with : against) += std::abs(d);
        }
        CHECK(against < 0.02f * with);
    }

    float area(const BufferGeometry& g) {
        const auto& position = g.getAttribute<float>("position")->array();
        const auto& index = g.getIndex()->array();
        float sum = 0.f;
        for (size_t t = 0; t + 2 < index.size(); t += 3) {
            const Vector3 a = at(position, index[t]);
            sum += 0.5f * Vector3().crossVectors(at(position, index[t + 1]) - a, at(position, index[t + 2]) - a).length();
        }
        return sum;
    }

}// namespace

TEST_CASE("a piece of litter lies on the ground, about its size, one of its own for every seed") {

    for (const auto kind : litterKinds) {
        const Vector2 size = litterSize(kind);
        for (int level = 0; level < kLitterLevels; ++level) {
            for (int seed = 0; seed < 9; ++seed) {
                INFO("kind " << static_cast<int>(kind) << ", level " << level << ", seed " << seed);
                const auto g = makeLitter(kind, seed, level);
                checkSound(*g);
                CHECK(g->getAttribute<float>("position")->array() == makeLitter(kind, seed, level)->getAttribute<float>("position")->array());
                CHECK(g->getAttribute<float>("position")->array() != makeLitter(kind, seed + 1, level)->getAttribute<float>("position")->array());
                g->computeBoundingBox();
                const Vector3 low = g->boundingBox->min(), high = g->boundingBox->max();
                CHECK(low.y > -0.012f);
                CHECK(low.y < 0.012f);
                CHECK(high.y < size.x);
                const float across = std::max(high.x - low.x, high.z - low.z);
                CHECK(across > 0.45f * size.x);
                CHECK(across < 2.4f * size.x);
            }
        }
    }
}

TEST_CASE("the levels of a piece of litter are one piece, each lighter than the last") {

    for (const auto kind : litterKinds) {
        for (int seed = 0; seed < 9; ++seed) {
            const auto near = makeLitter(kind, seed, 0);
            size_t before = triangles(*near);
            CHECK(before < 9000);
            for (int level = 1; level < kLitterLevels; ++level) {
                const auto g = makeLitter(kind, seed, level);
                INFO("kind " << static_cast<int>(kind) << ", level " << level << ", seed " << seed);
                CHECK(triangles(*g) < before);
                before = triangles(*g);
                // A leaf does not shrink as it gets coarser.
                if (isLeaf(kind)) CHECK(area(*g) > 0.70f * area(*near));
                if (isLeaf(kind)) CHECK(area(*g) < 1.15f * area(*near));
            }
            CHECK(before < 330);
        }
    }
}

TEST_CASE("a fallen leaf shows from both sides, and its maps hold every one of its points") {

    for (const auto kind : litterKinds) {
        if (!isLeaf(kind)) continue;
        for (int seed = 0; seed < 8; ++seed) {
            const auto g = makeLitter(kind, seed, 1);
            const auto& uv = g->getAttribute<float>("uv")->array();
            size_t upper = 0, lower = 0;
            for (size_t i = 0; i < uv.size(); i += 2) {
                REQUIRE((uv[i] >= 0.f && uv[i] <= 1.f && uv[i + 1] >= 0.f && uv[i + 1] <= 1.f));
                ++(uv[i + 1] < 0.5f ? upper : lower);
            }
            CHECK(lower > 0);
            CHECK(upper >= lower);// the stalk's besides
        }
        const auto material = makeLitterMaterial(kind, 256);
        CHECK(material->side == Side::Front);
        REQUIRE(material->map);
        REQUIRE(material->normalMap);
        CHECK(material->translucency > 0.f);
    }
}

TEST_CASE("litter goes from bright to dark with age") {

    const auto light = [](const Color& c) { return c.r + c.g + c.b; };
    for (const auto kind : litterKinds) {
        CHECK(light(litterColor(kind, 0.f, 0.5f)) > light(litterColor(kind, 1.f, 0.5f)));
        for (const float age : {-1.f, 0.f, 0.33f, 0.7f, 1.f, 3.f}) {
            for (const float chance : {0.f, 0.4f, 1.f}) {
                const Color c = litterColor(kind, age, chance);
                CHECK((c.r > 0.f && c.g > 0.f && c.b > 0.f && c.r <= 1.4f && c.g <= 1.4f && c.b <= 1.4f));
            }
        }
    }
}

TEST_CASE("what falls on a bed comes to rest on what lies there") {

    LitterBed bed({-1.f, -1.f}, {1.f, 1.f}, [](float x, float) { return 0.2f * x; });
    CHECK(std::abs(bed.height(0.5f, 0.f) - 0.1f) < 1e-4f);
    CHECK(bed.depth(0.f, 0.f) == 0.f);

    LitterBed::Piece piece;
    piece.size = {0.1f, 0.07f};
    piece.loft = 0.005f;
    const auto first = bed.drop(piece), second = bed.drop(piece);
    REQUIRE(first);
    REQUIRE(second);
    // Along the slope, and the second on top of the first.
    Vector3 up{0.f, 1.f, 0.f};
    up.transformDirection(*first);
    CHECK(std::abs(up.x / up.y + 0.2f) < 0.02f);
    CHECK(second->elements[13] > first->elements[13] + 0.002f);
    CHECK(bed.depth(0.f, 0.f) > 0.008f);
    CHECK(bed.depth(0.3f, 0.3f) == 0.f);

    piece.x = 5.f;
    CHECK_FALSE(bed.drop(piece));
    LitterBed cliff({-1.f, -1.f}, {1.f, 1.f}, [](float x, float) { return 3.f * x; });
    piece.x = 0.f;
    CHECK_FALSE(cliff.drop(piece));
}

TEST_CASE("a bed's height grows evenly under steady litter") {

    LitterBed bed({-0.6f, -0.6f}, {0.6f, 0.6f}, [](float, float) { return 0.f; });
    math::Rng r(4u);
    for (int i = 0; i < 1500; ++i) {
        LitterBed::Piece piece;
        piece.x = r.nextFloat(-0.55f, 0.55f), piece.z = r.nextFloat(-0.55f, 0.55f), piece.yaw = r.nextFloat(0.f, 6.28f);
        if (const auto at = bed.drop(piece)) REQUIRE(std::isfinite(at->elements[13]));
    }
    // Some six layers: a few centimetres, no towers, and hardly a bare spot (thrown anyhow, one in five hundred stays bare).
    float sum = 0.f, high = 0.f;
    int all = 0, bare = 0;
    for (float x = -0.4f; x <= 0.4f; x += 0.02f) {
        for (float z = -0.4f; z <= 0.4f; z += 0.02f) {
            sum += bed.depth(x, z);
            ++all;
            bare += bed.depth(x, z) < 0.001f;
            high = std::max(high, bed.depth(x, z));
        }
    }
    CHECK(bare < all / 50);
    CHECK(sum / static_cast<float>(all) > 0.012f);
    CHECK(high < 0.08f);
}

TEST_CASE("what is settled on a bed carries what falls after it") {

    LitterBed bed({-1.f, -1.f}, {1.f, 1.f}, [](float, float) { return 0.f; });
    LogParams p;
    p.length = 1.f;
    p.radius = 0.1f;
    p.stubs = 0;
    const auto log = makeFallenLog(p);
    bed.settle(*log.levels[1], Matrix4());
    CHECK(bed.height(0.f, 0.f) > 0.12f);
    CHECK(bed.height(0.f, 0.f) < 0.26f);
    CHECK(bed.height(0.f, 0.6f) == 0.f);
    CHECK(bed.depth(0.f, 0.f) == 0.f);// it is not litter
}

TEST_CASE("a fallen log is sound, lies on the ground, and is the same one every time") {

    for (unsigned int seed = 1; seed < 5; ++seed) {
        LogParams p;
        p.seed = seed;
        p.length = 1.5f;
        p.textureSize = 128;
        const auto log = makeFallenLog(p), again = makeFallenLog(p);
        REQUIRE(log.levels.size() == 4);
        size_t before = 0;
        for (size_t l = 0; l < log.levels.size(); ++l) {
            INFO("seed " << seed << ", level " << l);
            checkSound(*log.levels[l]);
            CHECK(log.levels[l]->getAttribute<float>("position")->array() == again.levels[l]->getAttribute<float>("position")->array());
            if (l > 0) CHECK(triangles(*log.levels[l]) < before);
            before = triangles(*log.levels[l]);
            log.levels[l]->computeBoundingBox();
            CHECK(std::abs(log.levels[l]->boundingBox->min().y) < 0.40f * p.radius);// it bends, and a ridge of its bark sinks in
            CHECK(log.levels[l]->boundingBox->max().y > 1.2f * p.radius);
        }
        checkSound(*log.splinters);
        CHECK(log.material->map);
        CHECK(log.material->normalMap);
    }
}

TEST_CASE("autumn turns the leaves of a birch, and leaves a spruce alone") {

    TreeParams green, turned, spruce, same;
    applyPreset(2, green);
    applyPreset(2, turned);
    applyAutumn(2, turned, 0.5f);
    CHECK(turned.leafColor[0] > turned.leafColor[1]);
    CHECK(green.leafColor[0] < green.leafColor[1]);
    CHECK(turned.leafDensity < green.leafDensity);
    CHECK(turned.leafDensity > 0.7f * green.leafDensity);
    applyPreset(1, spruce);
    applyPreset(1, same);
    applyAutumn(1, spruce, 1.f);
    CHECK(spruce.leafColor == same.leafColor);
    CHECK(spruce.leafDensity == same.leafDensity);
}

TEST_CASE("a picture of the litter is covered with leaves and repeats") {

    const auto ground = makeLitterGround({{Litter::OakLeaf, 1.f, 0.f, 0.3f}, {Litter::Needles, 0.2f}}, 3, 0.5f, 256, 4.f);
    REQUIRE(ground.color);
    REQUIRE(ground.normal);
    CHECK(ground.size == 0.5f);
    const auto& c = ground.color->image().data<unsigned char>();
    REQUIRE(c.size() == 4u * 256 * 256);
    CHECK(c == makeLitterGround({{Litter::OakLeaf, 1.f, 0.f, 0.3f}, {Litter::Needles, 0.2f}}, 3, 0.5f, 256, 4.f).color->image().data<unsigned char>());
    size_t lit = 0;
    for (size_t i = 0; i < c.size(); i += 4) lit += c[i] > 80;
    CHECK(lit > 256u * 256 / 2);
}

TEST_CASE("no piece of litter changes level close to the eye") {

    for (const auto kind : litterKinds) {
        const auto d = litterDistances(kind);
        CHECK(d[0] >= 4.f);
        // Each holds over more than the camera moves before the field looks again (ScatterField::update: 0.4 m at most).
        CHECK(d[1] >= d[0] + 1.f);
        CHECK(d[2] >= d[1] + 1.f);
    }
}

TEST_CASE("a field draws every copy once, at the level its distance calls for") {

    math::Rng r(9u);
    std::vector<ScatterField::Place> places;
    for (int i = 0; i < 3000; ++i) {
        auto& p = places.emplace_back();
        p.at.setPosition(Vector3{r.nextFloat(-5.f, 5.f), 0.f, r.nextFloat(-5.f, 5.f)});
        p.color.setRGB(static_cast<float>(i) / 3000.f, 0.f, 0.f);
    }
    const auto material = makeLitterMaterial(Litter::Cone);
    ScatterField field({{makeLitter(Litter::Cone, 1, 1), 0.f}, {makeLitter(Litter::Cone, 1, 2), 1.f}, {makeLitter(Litter::Cone, 1, 3), 3.f}}, material, places, 6.f);
    // Along a path, and by leaps.
    for (int step = 0; step < 120; ++step) {
        const Vector3 camera = step < 80 ? Vector3{-10.f + 0.25f * static_cast<float>(step), 0.4f, 0.5f} : Vector3{r.nextFloat(-9.f, 9.f), 0.4f, r.nextFloat(-9.f, 9.f)};
        field.update(camera);
        std::vector<int> times(places.size(), 0);
        bool right = true;
        for (size_t l = 0; l < 3; ++l) {
            auto& mesh = *field.meshes()[l];
            size_t drawn = 0;
            for (size_t k = 0; k < mesh.count(); ++k) {
                Matrix4 m;
                mesh.getMatrixAt(k, m);
                if (m.elements[0] < 1e-3f) continue;// waiting for its copy
                ++drawn;
                Color c;
                mesh.getColorAt(k, c);
                const auto i = static_cast<size_t>(std::lround(c.r * 3000.f));
                ++times[i];
                const float d = camera.distanceTo({m.elements[12], m.elements[13], m.elements[14]});
                const float from = l == 0 ? 0.f : l == 1 ? 1.f : 3.f, to = l == 0 ? 1.f : l == 1 ? 3.f : 6.f;
                right = right && m.elements == places[i].at.elements && d >= from - 1e-4f && d <= to * 1.07f;
            }
            right = right && drawn == field.drawn(l);
        }
        for (size_t i = 0; i < places.size(); ++i) {
            const auto& e = places[i].at.elements;
            const float d = camera.distanceTo({e[12], e[13], e[14]});
            right = right && (d < 6.f ? times[i] == 1 : d > 6.4f ? times[i] == 0 : times[i] <= 1);
        }
        INFO("step " << step);
        REQUIRE(right);
    }
}

TEST_CASE("a copy of a field that waits is nothing at any scale of its place") {

    // The Vulkan renderer makes no draw for a row whose axes are all shorter than 1e-8.
    std::vector<ScatterField::Place> places(3);
    const float scales[]{0.5f, 20.f, 100.f};
    for (size_t i = 0; i < 3; ++i) {
        places[i].at.makeScale(scales[i], scales[i], scales[i]);
        places[i].at.setPosition(Vector3{static_cast<float>(i), 0.f, 0.f});
    }
    ScatterField field({{makeLitter(Litter::Cone, 1, 1), 0.f}}, makeLitterMaterial(Litter::Cone), places, 6.f);
    field.update({500.f, 0.f, 0.f});
    REQUIRE(field.drawn(0) == 0);
    for (size_t k = 0; k < field.meshes()[0]->count(); ++k) {
        Matrix4 m;
        field.meshes()[0]->getMatrixAt(k, m);
        CHECK(m.getMaxScaleOnAxis() < 1e-8f);
    }
}

TEST_CASE("copies of a field that move are still drawn once each, where they are now") {

    math::Rng r(4u);
    std::vector<ScatterField::Place> places(900);
    const auto anywhere = [&](float half) { return Vector3{r.nextFloat(-half, half), 0.f, r.nextFloat(-half, half)}; };
    for (size_t i = 0; i < places.size(); ++i) {
        places[i].at.setPosition(anywhere(5.f));
        places[i].color.setRGB(static_cast<float>(i) / 900.f, 0.f, 0.f);
    }
    ScatterField field({{makeLitter(Litter::Cone, 1, 1), 0.f}, {makeLitter(Litter::Cone, 1, 2), 1.f}, {makeLitter(Litter::Cone, 1, 3), 3.f}}, makeLitterMaterial(Litter::Cone), places, 6.f);
    Vector3 camera{0.f, 0.4f, 0.f};
    for (int step = 0; step < 80; ++step) {
        // The camera stands still half of the time; at the end all of them gather in one spot.
        if (step % 2) camera = {r.nextFloat(-4.f, 4.f), 0.4f, r.nextFloat(-4.f, 4.f)};
        for (int k = 0; k < (step < 60 ? 40 : 300); ++k) {
            const auto i = static_cast<size_t>(r.nextInt(0, 899));
            Matrix4 at;
            at.setPosition(step < 60 ? anywhere(7.f) : anywhere(0.4f));
            field.move(i, at, k % 3 == 0);
        }
        field.update(camera);
        std::vector<int> times(places.size(), 0);
        bool right = true;
        for (size_t l = 0; l < 3; ++l) {
            auto& mesh = *field.meshes()[l];
            for (size_t k = 0; k < mesh.count(); ++k) {
                Matrix4 m;
                mesh.getMatrixAt(k, m);
                if (m.elements[0] < 1e-3f) continue;// waiting for its copy
                Color c;
                mesh.getColorAt(k, c);
                const auto i = static_cast<size_t>(std::lround(c.r * 900.f));
                ++times[i];
                right = right && m.elements == field.places()[i].at.elements;
            }
        }
        for (size_t i = 0; i < places.size(); ++i) {
            const auto& e = field.places()[i].at.elements;
            const float d = camera.distanceTo({e[12], e[13], e[14]});
            right = right && (d < 6.f ? times[i] == 1 : d > 6.4f ? times[i] == 0 : times[i] <= 1);
        }
        INFO("step " << step);
        REQUIRE(right);
    }
    field.paint(7, Color(0.f, 1.f, 0.f));
    int green = 0;
    for (size_t l = 0; l < 3; ++l) {
        for (size_t k = 0; k < field.meshes()[l]->count(); ++k) {
            Matrix4 m;
            field.meshes()[l]->getMatrixAt(k, m);
            Color c;
            field.meshes()[l]->getColorAt(k, c);
            green += c.g > 0.5f && m.elements[0] > 1e-3f;
        }
    }
    CHECK(green == 1);
}

TEST_CASE("copies blown together from all over a wide field are drawn at the level their distance calls for") {

    math::Rng r(9u);
    std::vector<ScatterField::Place> places(20000);
    for (size_t i = 0; i < places.size(); ++i) {
        places[i].at.setPosition(Vector3{r.nextFloat(-60.f, 60.f), 0.f, r.nextFloat(-60.f, 60.f)});
        places[i].color.setRGB(static_cast<float>(i) / 20000.f, 0.f, 0.f);
    }
    ScatterField field({{makeLitter(Litter::Cone, 1, 1), 0.f}, {makeLitter(Litter::Cone, 1, 2), 3.f}, {makeLitter(Litter::Cone, 1, 3), 6.f}}, makeLitterMaterial(Litter::Cone), places);
    REQUIRE(field.meshes()[0]->count() < places.size() / 10);
    Vector3 camera{0.f, 0.4f, 0.f};
    for (int step = 0; step < 60; ++step) {
        // Six a step, from anywhere, to within a metre or so of where the camera is on its way.
        for (int k = 0; k < 6; ++k) {
            Matrix4 at;
            at.setPosition(camera + Vector3{r.nextFloat(-1.2f, 1.2f), -0.4f, r.nextFloat(-1.2f, 1.2f)});
            field.move(static_cast<size_t>(r.nextInt(0, 19999)), at, true);
        }
        camera.x += 0.02f;
        field.update(camera);
        std::vector<int> times(places.size(), 0), level(places.size(), -1);
        for (size_t l = 0; l < 3; ++l) {
            const auto& mesh = *field.meshes()[l];
            const auto& m = field.meshes()[l]->instanceMatrix()->array();
            for (size_t k = 0; k < mesh.count(); ++k) {
                if (m[16 * k] < 1e-3f) continue;// waiting for its copy
                Color c;
                mesh.getColorAt(k, c);
                const auto i = static_cast<size_t>(std::lround(c.r * 20000.f));
                ++times[i];
                level[i] = static_cast<int>(l);
            }
        }
        bool once = true, right = true;
        for (size_t i = 0; i < places.size(); ++i) {
            const auto& e = field.places()[i].at.elements;
            once = once && times[i] == 1;
            right = right && (camera.distanceTo({e[12], e[13], e[14]}) > 2.5f || level[i] == 0);
        }
        INFO("step " << step);
        REQUIRE(once);
        REQUIRE(right);
    }
}

TEST_CASE("a copy that comes back to a full level has its row there while its tile is in use") {

    math::Rng r(9u);
    std::vector<ScatterField::Place> places(20000);
    for (size_t i = 0; i < places.size(); ++i) {
        places[i].at.setPosition(Vector3{r.nextFloat(-60.f, 60.f), 0.f, r.nextFloat(-60.f, 60.f)});
        places[i].color.setRGB(static_cast<float>(i) / 20000.f, 0.f, 0.f);
    }
    ScatterField field({{makeLitter(Litter::Cone, 1, 1), 0.f}, {makeLitter(Litter::Cone, 1, 2), 3.f}, {makeLitter(Litter::Cone, 1, 3), 6.f}}, makeLitterMaterial(Litter::Cone), places);
    const Vector3 camera{0.f, 0.4f, 0.f};
    field.update(camera);
    const auto isAt = [&](size_t i) {
        const auto& e = field.places()[i].at.elements;
        return Vector3{e[12], e[13], e[14]};
    };
    const auto put = [&](size_t i, const Vector3& to) {
        Matrix4 at;
        at.setPosition(to);
        field.move(i, at, true);
        field.update(camera);
    };
    const auto nearest = [&](size_t i) {
        const auto& mesh = *field.meshes()[0];
        const auto& m = field.meshes()[0]->instanceMatrix()->array();
        for (size_t k = 0; k < mesh.count(); ++k) {
            Color c;
            mesh.getColorAt(k, c);
            if (m[16 * k] > 1e-3f && static_cast<size_t>(std::lround(c.r * 20000.f)) == i) return true;
        }
        return false;
    };
    std::vector<size_t> close, distant;
    for (size_t i = 0; i < places.size(); ++i) {
        if (camera.distanceTo(isAt(i)) < 2.5f) close.push_back(i);
        else if (camera.distanceTo(isAt(i)) > 30.f) distant.push_back(i);
    }
    REQUIRE(close.size() > 10);
    // Copies from far off fill the nearest level, until one finds no room there.
    size_t filled = 0;
    do put(distant[filled], {r.nextFloat(-1.f, 1.f), 0.f, r.nextFloat(-1.f, 1.f)});
    while (nearest(distant[filled]) && ++filled < distant.size());
    REQUIRE(filled < distant.size());
    for (const size_t i : close) {
        const Vector3 was = isAt(i);
        put(i, {was.x, was.y, was.z + 40.f});
        put(i, {-was.x, was.y, -was.z});// on the camera's other side, as near to it
        INFO("copy " << i << ", with " << filled << " others from far off");
        CHECK(nearest(i));
    }
}

TEST_CASE("a copy that changes level leaves the rows where they are") {

    // A field small enough for every level to have a row for each copy, and one far wider than its near levels reach.
    for (const float half : {4.f, 60.f}) {
        math::Rng r(12u);
        std::vector<ScatterField::Place> places(half < 10.f ? 2000 : 20000);
        for (auto& p : places) p.at.setPosition(Vector3{r.nextFloat(-half, half), 0.f, r.nextFloat(-half, half)});
        ScatterField field({{makeLitter(Litter::Cone, 1, 1), 0.f}, {makeLitter(Litter::Cone, 1, 2), 3.f}, {makeLitter(Litter::Cone, 1, 3), 6.f}}, makeLitterMaterial(Litter::Cone), places);
        std::vector<std::vector<Vector3>> at(3);
        size_t changed = 0, went = 0;
        for (int step = 0; step < 200; ++step) {
            field.update({-0.8f * half + 0.05f * static_cast<float>(step), 0.4f, 0.1f * half});
            for (size_t l = 0; l < 3; ++l) {
                auto& mesh = *field.meshes()[l];
                const auto& m = mesh.instanceMatrix()->array();
                const bool first = at[l].empty();
                at[l].resize(2 * mesh.count());
                for (size_t k = 0; k < mesh.count(); ++k) {
                    const Vector3 now{m[16 * k + 12], m[16 * k + 13], m[16 * k + 14]}, size{m[16 * k], 0.f, 0.f};
                    if (!first) {
                        went += at[l][2 * k].distanceTo(now) > 0.f;
                        changed += at[l][2 * k + 1].distanceTo(size) > 0.f;
                    }
                    at[l][2 * k] = now;
                    at[l][2 * k + 1] = size;
                }
            }
        }
        INFO(half << " m to each side: " << changed << " rows changed, " << went << " went elsewhere");
        REQUIRE(changed > 500);
        if (half < 10.f) CHECK(went == 0);
        else CHECK(field.meshes()[0]->count() < places.size() / 10);
        CHECK(went <= changed);
    }
}

TEST_CASE("for a renderer that draws a mesh up to its count the copies in use come first") {

    math::Rng r(2u);
    std::vector<ScatterField::Place> places(1500);
    for (auto& p : places) p.at.setPosition(Vector3{r.nextFloat(-6.f, 6.f), 0.f, r.nextFloat(-6.f, 6.f)});
    ScatterField field({{makeLitter(Litter::Cone, 1, 1), 0.f}, {makeLitter(Litter::Cone, 1, 2), 2.f}, {makeLitter(Litter::Cone, 1, 3), 5.f}}, makeLitterMaterial(Litter::Cone), places);
    for (int step = 0; step < 90; ++step) {
        const bool compact = step < 30 || step >= 60;// and back and forth between the two
        field.update({r.nextFloat(-6.f, 6.f), 0.4f, r.nextFloat(-6.f, 6.f)}, compact);
        size_t all = 0;
        bool right = true;
        for (size_t l = 0; l < 3; ++l) {
            auto& mesh = *field.meshes()[l];
            size_t drawn = 0;
            for (size_t k = 0; k < mesh.count(); ++k) {
                Matrix4 m;
                mesh.getMatrixAt(k, m);
                drawn += m.elements[0] > 1e-3f;
            }
            right = right && drawn == field.drawn(l) && (!compact || mesh.count() == drawn) && mesh.visible == (!compact || drawn > 0);
            all += drawn;
        }
        INFO("step " << step);
        REQUIRE(right);
        REQUIRE(all == places.size());
    }
}

TEST_CASE("bark's relief repeats, is about as deep as it says, and lies about its mean") {

    for (const auto style : {BarkStyle::Furrowed, BarkStyle::Plated, BarkStyle::Papery}) {
        const BarkRelief bark(7u, style);
        float low = 1.f, high = -1.f;
        double sum = 0.;
        for (int i = 0; i < 200; ++i) {
            for (int j = 0; j < 200; ++j) {
                const float u = static_cast<float>(i) / 200.f, v = static_cast<float>(j) / 200.f, h = bark.at(u, v);
                REQUIRE(std::abs(h - bark.at(u + 1.f, v - 2.f)) < 1e-4f);
                low = std::min(low, h);
                high = std::max(high, h);
                sum += h;
            }
        }
        CHECK(high - low < 1.05f * bark.depth());
        CHECK(high - low > 0.7f * bark.depth());
        CHECK(std::abs(sum / 40000.) < 0.05 * bark.depth());
    }
}

TEST_CASE("a carved bole is the trunk with its bark standing out, without a gap") {

    TreeParams p;
    applyPreset(0, p);
    p.seed = 101u;
    TreeGenerator generator(p.seed);
    generator.buildSkeleton(p);
    const auto trunk = generator.makeTrunkGeometry(p);
    const BarkRelief bark(p.seed, p.barkStyle, 0.02f);
    const auto carved = bark.carve(*trunk, 0.02f, 2.f);
    checkSound(*carved);
    CHECK(triangles(*carved) > 2 * triangles(*trunk));

    // Cut into cells and not into needles.
    double shortest = 0., longest = 0.;
    size_t near = 0;
    {
        TreeDetail even;
        even.evenTo = 2.f;
        const auto bole = bark.carve(*generator.makeTrunkGeometry(p, even), 0.02f, 2.f);
        checkSound(*bole);
        const auto& position = bole->getAttribute<float>("position")->array();
        const auto& index = bole->getIndex()->array();
        for (size_t t = 0; t < index.size(); t += 3) {
            const Vector3 a = at(position, index[t]), b = at(position, index[t + 1]), c = at(position, index[t + 2]);
            if (std::max({a.y, b.y, c.y}) > 1.8f || std::max({std::hypot(a.x, a.z), std::hypot(b.x, b.z)}) > 1.5f * p.trunkRadius) continue;
            const std::array<float, 3> sides{a.distanceTo(b), b.distanceTo(c), c.distanceTo(a)};
            shortest += *std::min_element(sides.begin(), sides.end());
            longest += *std::max_element(sides.begin(), sides.end());
            ++near;
        }
    }
    REQUIRE(near > 1000);
    CHECK(shortest > 0.4 * longest);
    CHECK(longest / static_cast<double>(near) < 0.03);

    // Two flat sheets that meet at x = 1 along a seam, with vertices of their own there and maps a whole tile apart: only the
    // rim of the two may be open.
    auto sheet = BufferGeometry::create();
    sheet->setIndex(std::vector<unsigned int>{0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7});
    sheet->setAttribute("position", FloatBufferAttribute::create({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f, 1.3f, 0.f, 0.f, 1.3f, 1.f, 0.f, 1.f, 1.f, 0.f}, 3));
    std::vector<float> up;
    for (int i = 0; i < 8; ++i) up.insert(up.end(), {0.f, 0.f, 1.f});
    sheet->setAttribute("normal", FloatBufferAttribute::create(up, 3));
    sheet->setAttribute("uv", FloatBufferAttribute::create({0.f, 0.f, 2.f, 0.f, 2.f, 1.f, 0.f, 1.f, 3.f, 0.f, 3.6f, 0.f, 3.6f, 1.f, 3.f, 1.f}, 2));
    const auto cut = bark.carve(*sheet, 0.05f, 0.6f, {1.f, 1.f});
    checkSound(*cut);
    using Place = std::array<long long, 3>;
    std::map<std::pair<Place, Place>, int> edges;
    const auto& index = cut->getIndex()->array();
    const auto& position = cut->getAttribute<float>("position")->array();
    const auto placeOf = [&](unsigned int i) {
        const Vector3 v = at(position, i);
        return Place{std::llround(v.x * 1e5), std::llround(v.y * 1e5), std::llround(v.z * 1e5)};
    };
    for (size_t t = 0; t < index.size(); t += 3) {
        for (size_t k = 0; k < 3; ++k) {
            const auto a = placeOf(index[t + k]), b = placeOf(index[t + (k + 1) % 3]);
            ++edges[{std::min(a, b), std::max(a, b)}];
        }
    }
    bool closed = true, flat = true;
    float deepest = 0.f;
    for (const auto& [e, times] : edges) {
        const auto on = [&](size_t axis, long long line) { return std::abs(e.first[axis] - line) < 3 && std::abs(e.second[axis] - line) < 3; };
        closed = closed && times == (on(0, 0) || on(0, 130000) || on(1, 0) || on(1, 100000) ? 1 : 2);
        deepest = std::max(deepest, static_cast<float>(std::llabs(e.first[2])) * 1e-5f);
        flat = flat && (e.first[1] <= 60000 || e.first[2] == 0);
    }
    CHECK(closed);
    CHECK(flat);
    CHECK(deepest > 0.2f * bark.depth());
    CHECK(deepest < bark.depth());
}
