// water::lod::rtPatch: the triangles the rays see of one ocean patch. Its border must be the drawn patch's border,
// every line of it, whatever the step inside: the levels meet without cracks only along all of those lines, so a
// traced border that skips one leaves a sliver beside a finer neighbour that a ray goes through.
// water::lod::select: the patches of a frame, against the quadtree written out plainly. CPU only.

#include <catch2/catch_test_macros.hpp>

#include "threepp/renderers/vulkan/water/OceanLod.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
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

    // The least, over the eye and the hulls, of the distance to the box [x, x + w] x [z, z + w] over the reach of a level
    // of spacing s (water_displace.comp's lodNorm, of a box).
    float levelDistance(const View& v, float x, float z, float w, float s) {
        const float cx = std::clamp(v.eyeX, x, x + w) - v.eyeX;
        const float cz = std::clamp(v.eyeZ, z, z + w) - v.eyeZ;
        float n = std::sqrt(cx * cx + cz * cz + v.height * v.height) / (kCameraK * s);
        for (uint32_t f = 0; f < v.focusCount; ++f) {
            const Focus& fo = v.foci[f];
            if (s < fo.minSpacing * 0.999f) continue;
            const float fx = std::clamp(fo.x, x, x + w) - fo.x;
            const float fz = std::clamp(fo.z, z, z + w) - fo.z;
            n = std::min(n, std::max(std::sqrt(fx * fx + fz * fz) - fo.radius, 0.f) / (kFocusK * s));
        }
        return n;
    }

    // The quadtree under `v`, with nothing left out and nothing remembered.
    void plainTree(const View& v, float x, float z, float s, std::vector<Patch>& out) {
        const float w = float(kCells) * s;
        if (v.halfX > 0.f && v.halfZ > 0.f &&
            (x > v.centerX + v.halfX || x + w < v.centerX - v.halfX || z > v.centerZ + v.halfZ || z + w < v.centerZ - v.halfZ)) return;
        const float c = 0.5f * s;
        if (c < v.finest * 0.999f || !(levelDistance(v, x, z, w, c) < 1.f)) {
            out.push_back({x, z, s});
            return;
        }
        for (int k = 0; k < 4; ++k) plainTree(v, x + (k & 1 ? 0.5f * w : 0.f), z + (k & 2 ? 0.5f * w : 0.f), c, out);
    }

    std::vector<Patch> plainSelection(View v, uint32_t slots) {
        for (std::vector<Patch> out;; v.finest *= 2.f) {
            out.clear();
            const Root top = root(v);
            plainTree(v, top.x, top.z, top.spacing, out);
            if (out.size() <= slots) return out;
        }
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

TEST_CASE("the ocean's patches are the quadtree's") {
    std::mt19937 rng(11);
    const auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };
    std::vector<Patch> patches;
    size_t cut = 0;
    for (int k = 0; k < 400; ++k) {
        CAPTURE(k);
        std::vector<Focus> foci(rng() % (kMaxFoci + 1u));
        for (Focus& f : foci) f = {uni(-900.f, 900.f), uni(-900.f, 900.f), uni(0.f, 60.f), std::exp2(std::floor(uni(-4.f, 3.f)))};
        View v;
        v.eyeX = uni(-900.f, 900.f) + (k % 7 == 0 ? kHorizonSpacing : 0.f);
        v.eyeZ = uni(-900.f, 900.f);
        v.height = std::exp(uni(0.f, 6.f));
        v.finest = std::exp2(std::floor(uni(-4.f, 1.f)));
        v.foci = foci.data();
        v.focusCount = uint32_t(foci.size());
        if (k % 3 == 0) v.halfX = uni(20.f, 2000.f), v.halfZ = uni(20.f, 2000.f), v.centerX = uni(-300.f, 300.f), v.centerZ = uni(-300.f, 300.f);
        const uint32_t slots = k % 4 == 3 ? 500u : 3072u;

        const Root top = select(v, slots, patches);
        const std::vector<Patch> plain = plainSelection(v, slots);
        cut += plain.size() <= slots && plainSelection(v, ~0u).size() > slots ? 1u : 0u;
        REQUIRE(patches.size() == plain.size());
        for (size_t i = 0; i < plain.size(); ++i) {
            REQUIRE(patches[i].x == plain[i].x);
            REQUIRE(patches[i].z == plain[i].z);
            REQUIRE(patches[i].spacing == plain[i].spacing);
            if (i > 0u) REQUIRE(patches[i].at > patches[i - 1u].at);// rising: a frame's patches are matched with the last's in one pass
            Patch placed = patches[i];
            REQUIRE(placeUnder(top, placed));
            REQUIRE(placed.at == patches[i].at);
        }
    }
    CHECK(cut > 20u);// the finest level had to go in some of them
}

TEST_CASE("an ocean patch is known again under the next root") {
    View v;
    v.eyeX = kHorizonSpacing - 1.f;
    v.height = 4.f;
    std::vector<Patch> before, after;
    const Root was = select(v, 3072u, before);
    v.eyeX = kHorizonSpacing + 1.f;
    const Root is = select(v, 3072u, after);
    REQUIRE(!(was == is));
    size_t same = 0;
    for (Patch p : before) {
        if (!placeUnder(is, p)) continue;
        const auto it = std::lower_bound(after.begin(), after.end(), p.at, [](const Patch& q, uint64_t at) { return q.at < at; });
        if (it == after.end() || it->at != p.at || it->spacing != p.spacing) continue;
        CHECK(it->x == p.x);
        CHECK(it->z == p.z);
        ++same;
    }
    CHECK(same > before.size() / 2u);// all but the far ones and a rim
    Patch outside{is.x - 1024.f, is.z, 16.f};
    CHECK(!placeUnder(is, outside));
}

TEST_CASE("the nearest of some points") {
    std::mt19937 rng(5);
    for (size_t n = 1; n < 70; ++n) {
        PlanePoints points;
        for (size_t i = 0; i < n; ++i) points.add(float(rng() % 9u), float(rng() % 9u));// few places: many as near
        for (int k = 0; k < 20; ++k) {
            const float x = float(rng() % 10u), z = float(rng() % 10u);
            size_t want = 0;
            const auto d = [&](size_t i) { return (points.x[i] - x) * (points.x[i] - x) + (points.z[i] - z) * (points.z[i] - z); };
            for (size_t i = 1; i < n; ++i)
                if (d(i) < d(want)) want = i;
            REQUIRE(points.nearest(x, z) == want);
        }
    }
}
