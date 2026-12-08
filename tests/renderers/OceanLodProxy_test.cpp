// water::lod::rtPatch: the triangles the rays see of one ocean patch. Its border must be the drawn patch's border,
// every line of it, whatever the step inside: the levels meet without cracks only along all of those lines, so a
// traced border that skips one leaves a sliver beside a finer neighbour that a ray goes through. CPU only.

#include <catch2/catch_test_macros.hpp>

#include "threepp/renderers/vulkan/water/OceanLod.hpp"

#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

using namespace threepp::water::lod;

namespace {

    using Edge = std::pair<uint32_t, uint32_t>;// from, to, as a triangle winds it

    // The drawn patch's border: its unit edges, wound as the cell (a, b, c, d) runs.
    std::set<Edge> drawnBorder(uint32_t base) {
        const auto at = [base](uint32_t col, uint32_t row) { return base + row * kSide + col; };
        std::set<Edge> edges;
        for (uint32_t k = 0; k < kCells; ++k) {
            edges.insert({at(0, k), at(0, k + 1)});
            edges.insert({at(k, kCells), at(k + 1, kCells)});
            edges.insert({at(kCells, k + 1), at(kCells, k)});
            edges.insert({at(k + 1, 0), at(k, 0)});
        }
        return edges;
    }

}// namespace

TEST_CASE("the traced ocean patch has the drawn patch's border") {
    const uint32_t base = 7u * kPatchVertices;
    for (const uint32_t step : {1u, kRtStride}) {
        CAPTURE(step);
        std::vector<uint32_t> idx;
        rtPatch(base, step, idx);
        REQUIRE(idx.size() == size_t(rtPatchTriangles(step)) * 3u);

        std::set<Edge> open;// edges without their other side
        uint32_t twiceArea = 0;
        for (size_t t = 0; t < idx.size(); t += 3) {
            int col[3], row[3];
            for (int v = 0; v < 3; ++v) {
                REQUIRE(idx[t + v] >= base);
                REQUIRE(idx[t + v] < base + kPatchVertices);
                col[v] = int((idx[t + v] - base) % kSide);
                row[v] = int((idx[t + v] - base) / kSide);
            }
            // Wound one way everywhere, none degenerate.
            const int cross = (row[1] - row[0]) * (col[2] - col[0]) - (col[1] - col[0]) * (row[2] - row[0]);
            REQUIRE(cross > 0);
            twiceArea += uint32_t(cross);
            for (int v = 0; v < 3; ++v) {
                const Edge e{idx[t + v], idx[t + (v + 1) % 3]};
                if (open.erase({e.second, e.first}) == 0) REQUIRE(open.insert(e).second);
            }
        }
        CHECK(twiceArea == 2u * kCells * kCells);// covers the patch once
        CHECK(open == drawnBorder(base));        // no hole inside, every line on the rim
    }
    CHECK(rtTriangles(kRtFineSlots + 3u) == kRtFineSlots * rtPatchTriangles(1u) + 3u * rtPatchTriangles(kRtStride));
}
