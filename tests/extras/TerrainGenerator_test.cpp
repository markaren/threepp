// TerrainGenerator::displaceTo sets every vertex's height on the thread pool.
// With no field built each height is the procedural one, which heightAt returns
// for a single point: the two must agree at every vertex, however the pool cuts
// the range into chunks.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/terrain/TerrainGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::terrain;

TEST_CASE("displaceTo gives every vertex the height heightAt gives its point") {

    TerrainParams tp;
    TerrainGenerator gen(tp.seed);

    // Whole triangles (displaceTo recomputes the normals), and a count that no
    // chunk size divides evenly. The points lie scattered over the terrain.
    const int n = 3 * 6661;
    std::vector<float> positions(static_cast<size_t>(n) * 3);
    for (int i = 0; i < n; ++i) {
        const float u = static_cast<float>(i % 173) / 172.f - 0.5f;
        const float v = static_cast<float>(i / 173) / static_cast<float>(n / 173) - 0.5f;
        positions[i * 3 + 0] = u * tp.worldSize * 0.9f;
        positions[i * 3 + 1] = 12345.f;// every vertex is overwritten, or the check below sees it
        positions[i * 3 + 2] = v * tp.worldSize * 0.9f;
    }

    auto geo = BufferGeometry::create();
    geo->setAttribute("position", FloatBufferAttribute::create(std::move(positions), 3));

    gen.displaceTo(*geo, tp);

    const auto& a = geo->getAttribute<float>("position")->array();
    float lo = 1e30f, hi = -1e30f;
    int wrong = 0;
    for (int i = 0; i < n; ++i) {
        const float want = gen.heightAt(a[i * 3 + 0], a[i * 3 + 2], tp);
        if (std::abs(a[i * 3 + 1] - want) > 1e-3f) ++wrong;
        lo = std::min(lo, a[i * 3 + 1]);
        hi = std::max(hi, a[i * 3 + 1]);
    }
    CHECK(wrong == 0);
    CHECK(hi - lo > 1.f);// a relief, not one constant
}

namespace {

    std::vector<float> eroded(int preset, int resolution) {
        TerrainParams tp;
        tp.resolution = resolution;
        applyPreset(preset, tp);
        TerrainGenerator gen(tp.seed);
        gen.buildField(tp);
        gen.erode(tp);
        return gen.getField();
    }

}// namespace

TEST_CASE("erosion makes the same landscape at every resolution") {

    const auto coarse = eroded(0, 256);
    const auto fine = eroded(0, 512);
    REQUIRE(coarse.size() == 257u * 257u);
    REQUIRE(fine.size() == 513u * 513u);

    double difference = 0, relief = 0;
    for (int z = 0; z < 257; ++z) {
        for (int x = 0; x < 257; ++x) {
            const float a = coarse[static_cast<size_t>(z) * 257 + x];
            difference += std::abs(a - fine[static_cast<size_t>(z) * 2 * 513 + x * 2]);
            relief += a;
        }
    }
    // the finer grid adds gullies; it does not move the mountains
    CHECK(difference < 0.15 * relief);
    CHECK(eroded(0, 256) == coarse);// and the same one every time
}

TEST_CASE("every preset keeps its relief through erosion") {

    for (int preset = 0; preset < 4; ++preset) {
        INFO("preset " << preset);
        TerrainParams tp;
        tp.resolution = 128;
        applyPreset(preset, tp);
        TerrainGenerator gen(tp.seed);
        gen.buildField(tp);
        const float before = *std::max_element(gen.getField().begin(), gen.getField().end());
        gen.erode(tp);
        const float after = *std::max_element(gen.getField().begin(), gen.getField().end());
        // carving with nothing to rebuild it once flattened the volcano
        CHECK(after > 0.6f * before);
        CHECK(after < 1.4f * before);
    }
}

TEST_CASE("trees stand below the forest line only") {

    TerrainParams tp;
    tp.resolution = 256;
    applyPreset(0, tp);
    TerrainGenerator gen(tp.seed);
    gen.buildField(tp);
    gen.erode(tp);

    const auto density = gen.forestDensity(tp);
    const auto& field = gen.getField();
    REQUIRE(density.size() == field.size());
    int stands = 0, high = 0;
    for (size_t i = 0; i < field.size(); ++i) {
        if (density[i] > 0.5f) ++stands;
        if (density[i] > 0.f && field[i] > tp.forestLine + 0.1f) ++high;
    }
    CHECK(stands > 1000);
    CHECK(high == 0);
}
