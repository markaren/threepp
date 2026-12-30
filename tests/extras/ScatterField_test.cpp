// ScatterField where its levels fade into each other, draws only what is in view, and holds very many copies. How it hands
// rows on, moves copies and keeps its rows in place is in ForestLitter_test.

#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Frustum.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    std::shared_ptr<BufferGeometry> thing() { return BoxGeometry::create(0.2f, 0.2f, 0.2f); }

    std::vector<ScatterField::Place> strewn(size_t n, float half, unsigned int seed) {
        math::Rng r(seed);
        std::vector<ScatterField::Place> places(n);
        for (auto& p : places) p.at.setPosition(Vector3{r.nextFloat(-half, half), 0.f, r.nextFloat(-half, half)});
        return places;
    }

    Vector3 footOf(const ScatterField::Place& p) { return {p.at.elements[12], p.at.elements[13], p.at.elements[14]}; }

    struct Drawn {
        size_t level;
        float share;
        bool coming;
    };

    // Every copy that shows, by where it stands, with the rows that draw it.
    std::map<std::pair<float, float>, std::vector<Drawn>> drawnBy(const ScatterField& field) {
        std::map<std::pair<float, float>, std::vector<Drawn>> out;
        for (size_t l = 0; l < field.meshes().size(); ++l) {
            const auto& mesh = *field.meshes()[l];
            const auto& m = mesh.instanceMatrix()->array();
            for (size_t k = 0; mesh.visible && k < mesh.count(); ++k) {
                if (m[16 * k] < 1e-3f || mesh.getFadeAt(k) <= 0.f) continue;// waiting for its copy, or not there yet
                out[{m[16 * k + 12], m[16 * k + 14]}].push_back({l, mesh.getFadeAt(k), mesh.getFadeComplementAt(k)});
            }
        }
        return out;
    }

    float way(float from, float to, float x) { return std::clamp((x - from) / (to - from), 0.f, 1.f); }

}// namespace

TEST_CASE("where a field's levels fade, two of them share a copy and leave no pixel out") {

    const auto places = strewn(4000, 15.f, 5u);
    ScatterField field({{thing(), 0.f}, {thing(), 2.f, 3.f}, {thing(), 5.f, 7.f}}, MeshStandardMaterial::create(), places, 12.f, 4.f);
    math::Rng r(6u);
    for (int step = 0; step < 160; ++step) {
        // Along a path, by leaps, and back and forth between the two renderers.
        const bool compact = step >= 80 && step % 20 < 10;
        const Vector3 camera = step < 100 ? Vector3{-9.f + 0.11f * static_cast<float>(step), 0.4f, 0.5f} : Vector3{r.nextFloat(-12.f, 12.f), 0.4f, r.nextFloat(-12.f, 12.f)};
        field.update(camera, compact);
        const auto drawn = drawnBy(field);
        bool right = true;
        size_t shared = 0;
        for (const auto& p : places) {
            const float d = camera.distanceTo(footOf(p));
            const float second = way(2.f, 3.f, d), third = way(5.f, 7.f, d), gone = way(8.f, 12.f, d);
            const float whole[]{1.f - second, d < 3.f ? second : 1.f - third, d < 7.f ? third : 1.f - gone};
            const auto it = drawn.find({p.at.elements[12], p.at.elements[14]});
            float share[]{0.f, 0.f, 0.f};
            if (it != drawn.end()) {
                for (const auto& row : it->second) {
                    right = right && share[row.level] == 0.f;// one row to a level
                    share[row.level] = row.share;
                    // The one that comes draws the pixels the other leaves.
                    right = right && row.coming == (d < (row.level == 0 ? 0.f : row.level == 1 ? 3.f : 7.f));
                }
                if (it->second.size() == 2) {
                    ++shared;
                    right = right && share[0] + share[1] + share[2] == 1.f;
                }
            }
            for (int l = 0; l < 3; ++l) right = right && std::abs(share[l] - whole[l]) < 0.51f / 32.f;
        }
        INFO("step " << step);
        REQUIRE(right);
        CHECK(shared > 50);
    }
}

TEST_CASE("copies that another field draws as one go as that one comes") {

    // Patches of nine, two metres apart.
    std::vector<ScatterField::Place> singles, patches;
    std::vector<Vector3> ends;
    for (int j = -8; j <= 8; ++j) {
        for (int i = -8; i <= 8; ++i) {
            const Vector3 middle{2.f * static_cast<float>(i), 0.f, 2.f * static_cast<float>(j)};
            patches.emplace_back().at.setPosition(middle);
            for (int k = 0; k < 9; ++k) {
                singles.emplace_back().at.setPosition(middle + Vector3{0.6f * static_cast<float>(k % 3 - 1) + 0.01f, 0.f, 0.6f * static_cast<float>(k / 3 - 1)});
                ends.push_back(middle);
            }
        }
    }
    const auto material = MeshStandardMaterial::create();
    ScatterField near({{thing(), 0.f}, {thing(), 1.5f, 2.5f}}, material, singles, 9.f, 3.f, ends), far({{thing(), 6.f, 9.f}}, material, patches);
    for (int step = 0; step < 90; ++step) {
        const Vector3 camera{-6.f + 0.13f * static_cast<float>(step), 1.f, 0.3f};
        near.update(camera);
        far.update(camera);
        const auto a = drawnBy(near), b = drawnBy(far);
        const auto shareOf = [](const auto& drawn, const Vector3& at) {
            const auto it = drawn.find({at.x, at.z});
            float all = 0.f;
            if (it != drawn.end()) {
                for (const auto& row : it->second) all += row.share;
            }
            return all;
        };
        bool right = true;
        for (size_t i = 0; i < singles.size(); ++i) right = right && std::abs(shareOf(a, footOf(singles[i])) + shareOf(b, ends[i]) - 1.f) < 1e-6f;
        INFO("step " << step);
        REQUIRE(right);
    }
    CHECK_THROWS_AS(ScatterField({{thing(), 0.f}}, material, singles, 9.f, 3.f, {Vector3{}}), std::invalid_argument);
}

TEST_CASE("for a renderer that draws every row, a field holds what is in view and all of that") {

    const auto places = strewn(6000, 30.f, 8u);
    for (const bool soft : {false, true}) {
        ScatterField field({{thing(), 0.f}, {thing(), 4.f, soft ? 6.f : 0.f}}, MeshStandardMaterial::create(), places, 25.f, soft ? 5.f : 0.f);
        PerspectiveCamera camera(50.f, 1.5f, 0.1f, 100.f);
        for (int step = 0; step < 120; ++step) {
            // It walks and turns, then only turns, then stands still.
            camera.position.set(0.05f * static_cast<float>(std::min(step, 60)), 1.6f, 0.f);
            const float turn = 0.12f * static_cast<float>(std::min(step, 100));
            camera.lookAt(camera.position + Vector3{std::cos(turn), -0.1f, std::sin(turn)});
            camera.updateMatrixWorld();
            Frustum view;
            view.setFromProjectionMatrix(Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
            field.update(camera.position, true, &view);
            const auto drawn = drawnBy(field);
            bool all = true;
            for (const auto& p : places) {
                if (camera.position.distanceTo(footOf(p)) > 19.f || !view.intersectsSphere(Sphere(footOf(p), 0.17f))) continue;
                all = all && drawn.contains({p.at.elements[12], p.at.elements[14]});
            }
            INFO("step " << step << (soft ? ", fading" : ""));
            REQUIRE(all);
            // Some 3000 are in range; a sixth of the way round is in view, and tiles lie across its edge.
            CHECK(field.drawn(0) + field.drawn(1) < 1700);
            // Standing still it goes over the tiles, and none of the copies.
            if (step > 101) CHECK(field.looked() < places.size() / 10);
        }
        // Without a view, those behind the camera too.
        field.update(camera.position, true);
        CHECK(drawnBy(field).size() > 2300);
    }
}

TEST_CASE("groups hold the rows in use and no other, and reach round what stands on them") {

    math::Rng r(21u);
    const auto places = strewn(3000, 60.f, 9u);
    // Copies of a square of ten metres go by its middle.
    std::vector<Vector3> points;
    for (const auto& p : places) {
        const Vector3 foot = footOf(p);
        points.emplace_back(10.f * std::floor(foot.x / 10.f) + 5.f, 0.f, 10.f * std::floor(foot.z / 10.f) + 5.f);
    }
    const auto material = MeshStandardMaterial::create();
    const auto tall = BoxGeometry::create(0.5f, 6.f, 0.5f);
    ScatterField field({{thing(), 0.f, 0.f, nullptr, {{tall, nullptr}}}, {thing(), 20.f, 0.f, nullptr, {{tall, nullptr}}}}, material, places, 45.f, 0.f, {}, points);
    field.keepGroups();
    for (int step = 0; step < 80; ++step) {
        const Vector3 camera = step < 50 ? Vector3{-20.f + 0.7f * static_cast<float>(step), 2.f, 3.f} : Vector3{r.nextFloat(-60.f, 60.f), 2.f, r.nextFloat(-60.f, 60.f)};
        field.update(camera);
        size_t rows = 0, groups = 0, shown = 0;
        bool right = true;
        for (const auto& mesh : field.meshes()) {
            const auto& m = mesh->instanceMatrix()->array();
            for (size_t k = 0; k < mesh->count(); ++k) shown += m[16 * k] > 1e-3f;
            REQUIRE(mesh->rowGroups.has_value());
            std::uint32_t end = 0;
            for (const auto& g : *mesh->rowGroups) {
                right = right && g.first >= end && g.count > 0 && g.count <= 4;
                end = g.first + g.count;
                for (std::uint32_t k = g.first; k < end; ++k) {
                    const Vector3 foot{m[16 * k + 12], m[16 * k + 13], m[16 * k + 14]};
                    right = right && m[16 * k] > 1e-3f && g.sphere.distanceToPoint(foot + Vector3{0.f, 3.f, 0.f}) <= 1e-3f && g.sphere.distanceToPoint(foot - Vector3{0.f, 3.f, 0.f}) <= 1e-3f;
                }
                rows += g.count, ++groups;
            }
        }
        INFO("step " << step);
        REQUIRE(right);
        REQUIRE(rows == shown);
        REQUIRE(rows == field.drawn(0) + field.drawn(1));
        CHECK(groups < rows / 2);
        // The copies of a square are at one level, all of them.
        const auto drawn = drawnBy(field);
        std::map<std::pair<float, float>, int> levelOf;
        for (size_t i = 0; i < places.size(); ++i) {
            const auto it = drawn.find({places[i].at.elements[12], places[i].at.elements[14]});
            const int level = it == drawn.end() ? -1 : static_cast<int>(it->second.front().level);
            right = right && levelOf.try_emplace({points[i].x, points[i].z}, level).first->second == level;
        }
        REQUIRE(right);
    }
    CHECK_THROWS_AS(ScatterField({{thing(), 0.f}}, material, places, 9.f, 0.f, {}, {Vector3{}}), std::invalid_argument);
}

TEST_CASE("a field at half its reach draws as one made for half the distances, on the meshes it had") {

    math::Rng r(5u);
    const auto places = strewn(4000, 60.f, 3u);
    const auto material = MeshStandardMaterial::create();
    ScatterField field({{thing(), 0.f}, {thing(), 16.f}, {thing(), 40.f}}, material, places, 70.f);
    ScatterField half({{thing(), 0.f}, {thing(), 8.f}, {thing(), 20.f}}, material, places, 35.f);
    const auto meshes = field.meshes();
    for (int step = 0; step < 40; ++step) {
        // From far off each time: what a copy was at before has no say.
        const Vector3 camera{r.nextFloat(-60.f, 60.f), 2.f, r.nextFloat(-60.f, 60.f)};
        for (auto* f : {&field, &half}) f->update({900.f, 0.f, 0.f});
        if (step % 2 == 0) field.setReach(1.f), field.update(camera), field.update({900.f, 0.f, 0.f});
        field.setReach(0.5f);
        field.update(camera);
        half.update(camera);
        const auto a = drawnBy(field), b = drawnBy(half);
        REQUIRE(a.size() == b.size());
        REQUIRE(std::ranges::equal(a, b, [](const auto& x, const auto& y) { return x.first == y.first && x.second.size() == 1 && x.second.front().level == y.second.front().level; }));
    }
    // It does so where the camera stands, too.
    field.setReach(1.f);
    const size_t drawn = field.drawn(0) + field.drawn(1) + field.drawn(2);
    field.update(Vector3{});
    field.setReach(0.1f);
    field.update(Vector3{});
    CHECK(field.drawn(0) + field.drawn(1) + field.drawn(2) < drawn);
    CHECK(field.meshes() == meshes);
}

TEST_CASE("the first copy of a plain field that is painted leaves the others their colour") {

    ScatterField field({{thing(), 0.f}}, MeshStandardMaterial::create(), strewn(200, 4.f, 3u));
    field.update({0.f, 1.f, 0.f});
    auto& mesh = *field.meshes()[0];
    CHECK(mesh.instanceColor() == nullptr);
    field.paint(17, Color(0.f, 1.f, 0.f));
    REQUIRE(mesh.instanceColor() != nullptr);
    int green = 0, white = 0;
    for (size_t k = 0; k < mesh.count(); ++k) {
        Color c;
        mesh.getColorAt(k, c);
        green += c == Color(0.f, 1.f, 0.f), white += c == Color(1.f, 1.f, 1.f);
    }
    CHECK(green == 1);
    CHECK(white == 199);
}

TEST_CASE("what a field costs goes by the copies near the camera, not by how many there are") {

    // As dense a growth on a hundred and thirty metres of ground and on six hundred and thirty, with the same walk through both.
    constexpr size_t few = 16000, many = 25 * few;
    for (const bool soft : {false, true}) {
        const auto grown = [&](size_t n) {
            return ScatterField({{thing(), 0.f}, {thing(), 4.f, soft ? 6.f : 0.f}, {thing(), 12.f, soft ? 16.f : 0.f}}, MeshStandardMaterial::create(),
                                strewn(n, 0.5f * std::sqrt(static_cast<float>(n)), 11u), 40.f, soft ? 10.f : 0.f);
        };
        for (const bool compact : {false, true}) {
            size_t looked[2]{};
            double took[2]{1e9, 1e9};
            ScatterField fields[2]{grown(few), grown(many)};
            // The shortest of several walks each, in turns: what else the computer does then hardly counts.
            for (int round = 0; round < 6; ++round) {
                for (int k = 0; k < 2; ++k) {
                    fields[k].update({-10.f, 1.7f, 0.f}, compact);
                    looked[k] = 0;
                    const auto from = std::chrono::steady_clock::now();
                    for (int step = 1; step <= 300; ++step) {
                        fields[k].update({-10.f + 0.067f * static_cast<float>(step), 1.7f, 0.01f * static_cast<float>(step)}, compact);
                        looked[k] += fields[k].looked();
                    }
                    took[k] = std::min(took[k], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count());
                }
            }
            INFO((soft ? "fading" : "at once") << (compact ? ", compact" : "") << ": " << looked[0] / 300 << " and " << looked[1] / 300 << " looked at a frame, " << took[0] << " and " << took[1] << " ms for 300 frames");
            CHECK(looked[1] < looked[0] + looked[0] / 2);
            // Twenty-five times as many: where every copy is gone over it takes some twenty times as long.
            CHECK(took[1] < 4. * took[0]);
        }
    }
}
