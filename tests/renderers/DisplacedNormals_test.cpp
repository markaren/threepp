// DisplacedNormals: the shading normals of a displaced mesh must follow the displaced surface, stay smooth where the
// mesh was smooth (also across the copies a uv seam or an unindexed mesh makes), stay hard where it was hard, come out
// facing the way the mesh's own normals face whatever its winding, and leave a flat mesh as it was. CPU only.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/renderers/vulkan/DisplacedNormals.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

using namespace threepp::vulkan;
using Catch::Matchers::WithinAbs;

namespace {

    // An n x n grid of quads in y = 0 (normal +y), counter-clockwise seen from +y, indexed.
    struct Grid {
        int n;
        std::vector<float> pos, nrm;
        std::vector<std::uint32_t> idx;
    };

    Grid flatGrid(int n, float size) {
        Grid g;
        g.n = n;
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                g.pos.insert(g.pos.end(), {(i / float(n) - 0.5f) * size, 0.f, (j / float(n) - 0.5f) * size});
                g.nrm.insert(g.nrm.end(), {0.f, 1.f, 0.f});
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const auto a = static_cast<std::uint32_t>(j * (n + 1) + i), b = a + 1, c = a + n + 1, d = c + 1;
                for (const auto v : {a, c, b, b, c, d}) g.idx.push_back(v);
            }
        }
        return g;
    }

    float dome(float x, float z) {
        return 0.2f * std::exp(-(x * x + z * z) / (2.f * 0.15f * 0.15f));
    }

}// namespace

TEST_CASE("a flat mesh keeps its normals", "[displacednormals]") {
    const Grid g = flatGrid(8, 1.f);
    std::vector<float> out;
    displacedNormals(g.pos.data(), g.pos.data(), g.nrm.data(), g.pos.size() / 3, g.idx.data(), g.idx.size(), out);
    REQUIRE(out.size() == g.nrm.size());
    for (std::size_t v = 0; v < out.size() / 3; ++v) {
        CHECK_THAT(out[3 * v + 0], WithinAbs(0.0, 1e-6));
        CHECK_THAT(out[3 * v + 1], WithinAbs(1.0, 1e-6));
        CHECK_THAT(out[3 * v + 2], WithinAbs(0.0, 1e-6));
    }
}

TEST_CASE("a dome's normals lean away from its crest like the analytic surface", "[displacednormals]") {
    Grid g = flatGrid(64, 1.f);
    std::vector<float> disp = g.pos;
    for (std::size_t v = 0; v < disp.size() / 3; ++v) disp[3 * v + 1] += dome(disp[3 * v], disp[3 * v + 2]);
    std::vector<float> out;
    displacedNormals(g.pos.data(), disp.data(), g.nrm.data(), disp.size() / 3, g.idx.data(), g.idx.size(), out);
    int checked = 0;
    for (std::size_t v = 0; v < disp.size() / 3; ++v) {
        const float x = g.pos[3 * v], z = g.pos[3 * v + 2];
        if (std::abs(x) > 0.45f || std::abs(z) > 0.45f) continue;// the rim has one-sided stencils
        // y = h(x, z): n = (-dh/dx, 1, -dh/dz) normalised
        const float h = dome(x, z);
        const float dx = -x / (0.15f * 0.15f) * h, dz = -z / (0.15f * 0.15f) * h;
        const float len = std::sqrt(dx * dx + 1.f + dz * dz);
        CHECK_THAT(out[3 * v + 0], WithinAbs(-dx / len, 0.03));
        CHECK_THAT(out[3 * v + 1], WithinAbs(1.f / len, 0.03));
        CHECK_THAT(out[3 * v + 2], WithinAbs(-dz / len, 0.03));
        ++checked;
    }
    REQUIRE(checked > 1000);
    // And they are not the flat plane's: the lit-side normal of the dome tips toward -x there.
    const std::size_t probe = static_cast<std::size_t>(32 * 65 + 32 - 6);// left of the crest, on the row z = 0
    CHECK(out[3 * probe + 0] < -0.1f);
}

TEST_CASE("an unindexed mesh smooths across its duplicated vertices", "[displacednormals]") {
    // Two triangles, six vertices, the shared edge duplicated: the displaced normals at the duplicates must agree.
    const std::vector<float> flat = {0, 0, 0, 1, 0, 0, 1, 0, 1,  0, 0, 0, 1, 0, 1, 0, 0, 1};
    std::vector<float> nrm;
    for (int i = 0; i < 6; ++i) nrm.insert(nrm.end(), {0.f, 1.f, 0.f});
    std::vector<float> disp = flat;
    disp[3 * 2 + 1] = 0.3f;// the corner (1, 0, 1), both copies
    disp[3 * 4 + 1] = 0.3f;
    std::vector<float> out;
    displacedNormals(flat.data(), disp.data(), nrm.data(), 6, nullptr, 0, out);
    // vertex 0 and vertex 3 are the same corner: same normal; vertices 2 and 4 are the same corner: same normal
    for (int a = 0; a < 3; ++a) {
        CHECK_THAT(out[3 * 0 + a], WithinAbs(out[3 * 3 + a], 1e-6));
        CHECK_THAT(out[3 * 2 + a], WithinAbs(out[3 * 4 + a], 1e-6));
    }
}

TEST_CASE("a hard edge stays hard", "[displacednormals]") {
    // Two quads meeting at a right angle along x axis, the edge vertices duplicated with each side's own normal.
    // Floor (y = 0, normal +y) and wall (z = 0, normal +z): the copies must not be averaged.
    std::vector<float> pos = {0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1,        // floor
                              0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};       // wall
    std::vector<float> nrm = {0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0,
                              0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    const std::vector<std::uint32_t> idx = {0, 2, 1, 1, 2, 3,  4, 5, 6, 5, 7, 6};
    std::vector<float> out;
    displacedNormals(pos.data(), pos.data(), nrm.data(), 8, idx.data(), idx.size(), out);
    CHECK_THAT(out[3 * 0 + 1], WithinAbs(1.0, 1e-6));// floor edge vertex: still +y
    CHECK_THAT(out[3 * 4 + 2], WithinAbs(1.0, 1e-6));// wall edge vertex: still +z
}

TEST_CASE("the result faces the way the mesh's own normals face, whatever the winding", "[displacednormals]") {
    Grid g = flatGrid(4, 1.f);
    for (std::size_t t = 0; t + 2 < g.idx.size(); t += 3) std::swap(g.idx[t + 1], g.idx[t + 2]);// clockwise now
    std::vector<float> disp = g.pos;
    for (std::size_t v = 0; v < disp.size() / 3; ++v) disp[3 * v + 1] += dome(disp[3 * v], disp[3 * v + 2]);
    std::vector<float> out;
    displacedNormals(g.pos.data(), disp.data(), g.nrm.data(), disp.size() / 3, g.idx.data(), g.idx.size(), out);
    for (std::size_t v = 0; v < disp.size() / 3; ++v) CHECK(out[3 * v + 1] > 0.5f);
}

TEST_CASE("degenerate triangles leave the original normal", "[displacednormals]") {
    const std::vector<float> pos = {0, 0, 0, 1, 0, 0, 2, 0, 0};// collinear: zero area
    const std::vector<float> nrm = {0, 0, 1, 0, 0, 1, 0, 0, 1};
    const std::vector<std::uint32_t> idx = {0, 1, 2};
    std::vector<float> out;
    displacedNormals(pos.data(), pos.data(), nrm.data(), 3, idx.data(), idx.size(), out);
    for (int v = 0; v < 3; ++v) CHECK_THAT(out[3 * v + 2], WithinAbs(1.0, 1e-6));
}
