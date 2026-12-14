// DisplacedMesh::sampleHeight against an analytic Gerstner wave written into
// the CPU cascade fields. The rendered surface point with rest position q sits
// at q + D(q), so the height over a world XZ is H(q) for the q whose displaced
// image is that XZ. sampleHeight used to return H(worldXZ), off by the local
// chop displacement. CPU only: no renderer or GPU involved.

#include <catch2/catch_test_macros.hpp>

#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/renderers/vulkan/shaders/vulkan_shared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <vector>

using namespace threepp;

namespace {

    constexpr uint32_t kDim = 64;
    constexpr float kTile = 64.f;          // 1 m texels
    constexpr double kWavelength = 32.0;   // 32 texels per wavelength
    constexpr double kK = 2.0 * std::numbers::pi / kWavelength;

    // Response of the uniform cubic B-spline (cascades 0 and 1 are B-spline
    // filtered, not interpolated) to a sampled sinusoid of this frequency.
    // The alias terms are below a micrometre at 32 texels per wavelength.
    double bsplineGain() {
        const double x = std::numbers::pi / kWavelength;
        return std::pow(std::sin(x) / x, 4.0);
    }

    // Gerstner wave along the cascade's domain x: height A cos(kx),
    // horizontal displacement -A sin(kx). Stored unnormalized (x tileSize),
    // as the IFFT writes it.
    void fillGerstner(DisplacedMesh::CascadeField& cf, double amplitude) {
        cf.dim = kDim;
        cf.tileSize = kTile;
        cf.data.assign(size_t(kDim) * kDim * 2, 0.f);
        cf.disp.assign(size_t(kDim) * kDim * 2, 0.f);
        for (uint32_t z = 0; z < kDim; ++z) {
            for (uint32_t x = 0; x < kDim; ++x) {
                const double px = (double(x) + 0.5) / kDim * kTile;
                const size_t idx = (size_t(z) * kDim + x) * 2;
                cf.data[idx] = float(amplitude * std::cos(kK * px) * kTile);
                cf.disp[idx] = float(-amplitude * std::sin(kK * px) * kTile);
            }
        }
    }

    // Exact height over domain coordinate x: solve q - c a sin(kq) = x by
    // bisection (monotone while c a k < 1), then a cos(kq).
    double gerstnerHeightAt(double x, double a, double choppiness) {
        const double ca = choppiness * a;
        double lo = x - ca - 1.0;
        double hi = x + ca + 1.0;
        for (int i = 0; i < 200; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (mid - ca * std::sin(kK * mid) < x) lo = mid;
            else hi = mid;
        }
        return a * std::cos(kK * 0.5 * (lo + hi));
    }

    std::shared_ptr<DisplacedMesh> makeMesh() {
        return DisplacedMesh::create(PlaneGeometry::create(1, 1),
                                     MeshBasicMaterial::create());
    }

    // The shore's table as the renderer reads it back (ocean_shore_depth.glsl),
    // for a bed that rises along x from 6 m down at x = 0 to dry land at
    // x = 60, with a surf of wavenumber 0.2 running up it. hs: the sea's
    // significant height in each cascade.
    std::vector<float> beachTable(float hs0, float hs1, float hs2) {
        constexpr uint32_t res = 64, n = 32;
        constexpr float kSide = 64.f, kK0 = 0.2f;
        const auto word = [](uint32_t u) {
            float f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        const size_t depths = 20, bend = depths + 2u * res * res, surf = bend + 12u + 9u * n * n;
        std::vector<float> v(surf + 4u + 3u * n * n, 0.f);
        const float far[4] = {0.f, -32.f, kSide / res, 1.f};// window 1 alone is live
        std::copy(far, far + 4, v.begin() + 4);
        v[8] = hs0, v[9] = hs1, v[10] = hs2;
        v[16] = word(res), v[17] = word(n);
        v[18] = 1.f, v[19] = 2.f;// the surf's clocks
        for (uint32_t j = 0; j < res; ++j)
            for (uint32_t i = 0; i < res; ++i)
                v[depths + res * res + j * res + i] = std::max(6.f - 0.1f * (float(i) + 0.5f), 0.f);
        const float table[4] = {0.f, -32.f, kSide / n, 1.f};
        std::copy(table, table + 4, v.begin() + std::ptrdiff_t(bend + 4u));
        v[surf] = kK0;
        for (uint32_t j = 0; j < n; ++j)
            for (uint32_t i = 0; i < n; ++i)
                v[surf + 4u + n * n + j * n + i] = 2.f * (float(i) + 0.5f);
        return v;
    }

}// namespace

TEST_CASE("sampleHeight without choppiness is the height field at the query") {
    auto mesh = makeMesh();
    mesh->params.cwm = false;// the Choppy Wave Model always draws choppiness 1
    mesh->params.choppiness = 0.f;
    mesh->params.waveScale = 1.f;
    const double a = 3.0;
    fillGerstner(mesh->heightFields[0], a);
    const double gain = bsplineGain();

    double maxErr = 0.0;
    for (double x = -50.0; x <= 50.0; x += 0.37) {
        const double expected = a * gain * std::cos(kK * x);
        maxErr = std::max(maxErr, std::abs(mesh->sampleHeight(float(x), 7.f) - expected));
    }
    CHECK(maxErr < 1e-3);
}

TEST_CASE("sampleHeight inverts the horizontal displacement") {
    auto mesh = makeMesh();
    const double choppiness = 1.0;
    const double waveScale = 1.5;
    mesh->params.choppiness = float(choppiness);
    mesh->params.waveScale = float(waveScale);
    const double a = 3.0;// c a k = 0.59: steep, but no fold
    fillGerstner(mesh->heightFields[0], a);
    const double aEff = a * bsplineGain();

    double maxErr = 0.0;
    double maxUninverted = 0.0;
    for (double x = -50.0; x <= 50.0; x += 0.37) {
        const double expected = waveScale * gerstnerHeightAt(x, aEff, choppiness);
        maxErr = std::max(maxErr, std::abs(mesh->sampleHeight(float(x), -3.f) - expected));
        maxUninverted = std::max(maxUninverted,
                                 std::abs(waveScale * aEff * std::cos(kK * x) - expected));
    }
    CHECK(maxErr < 5e-3);
    // The height at the query's own rest position is far off on this sea, so
    // the check above cannot pass without the inversion.
    CHECK(maxUninverted > 1.0);
}

TEST_CASE("sampleHeight inverts cascade 1 in its rotated domain") {
    auto mesh = makeMesh();
    const double choppiness = 0.8;
    mesh->params.cwm = false;// the Choppy Wave Model always draws choppiness 1
    mesh->params.choppiness = float(choppiness);
    mesh->params.waveScale = 1.f;
    const double a = 2.5;
    fillGerstner(mesh->heightFields[1], a);
    const double aEff = a * bsplineGain();

    // World -> cascade-1 domain, as oceanC1Domain(). In the domain the wave
    // is the plain Gerstner wave, so the exact height depends only on the
    // domain x of the query.
    const double c = kOceanCascade1RotCos;
    const double s = kOceanCascade1RotSin;

    double maxErr = 0.0;
    for (double wx = -40.0; wx <= 40.0; wx += 1.3) {
        for (double wz = -40.0; wz <= 40.0; wz += 1.7) {
            const double domainX = c * wx - s * wz;
            const double expected = gerstnerHeightAt(domainX, aEff, choppiness);
            maxErr = std::max(maxErr, std::abs(mesh->sampleHeight(float(wx), float(wz)) - expected));
            // Only cascade 1 holds data, so selecting it alone is the same query.
            CHECK(mesh->sampleHeight(float(wx), float(wz), 0b010u) ==
                  mesh->sampleHeight(float(wx), float(wz)));
        }
    }
    CHECK(maxErr < 5e-3);
    // Masking cascade 1 out leaves no field at all.
    CHECK(mesh->sampleHeight(3.f, 4.f, 0b101u) == 0.f);
}

TEST_CASE("sampleHeights is sampleHeight at every point, bit for bit") {
    auto mesh = makeMesh();
    mesh->params.choppiness = 0.9f;
    mesh->params.waveScale = 1.3f;
    fillGerstner(mesh->heightFields[0], 2.0);
    fillGerstner(mesh->heightFields[1], 1.5);
    fillGerstner(mesh->heightFields[2], 0.4);

    // Enough points that the pool shares them out over its threads.
    std::vector<float> x, z;
    for (int i = 0; i < 4000; ++i) {
        x.push_back(-70.f + 0.0371f * float(i));
        z.push_back(40.f * std::sin(0.013f * float(i)));
    }
    for (const uint32_t mask : {0b111u, 0b011u, 0b100u}) {
        std::vector<float> batched(x.size(), -1.f);
        mesh->sampleHeights(x.data(), z.data(), batched.data(), x.size(), mask);
        int differ = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            if (batched[i] != mesh->sampleHeight(x[i], z[i], mask)) ++differ;
        }
        INFO("mask " << mask);
        CHECK(differ == 0);
    }
    // No points: nothing written, nothing read.
    mesh->sampleHeights(nullptr, nullptr, nullptr, 0);
}

TEST_CASE("sampleDisplacements follows the water sampleHeight finds where it went") {
    auto mesh = makeMesh();
    mesh->params.choppiness = 0.6f;
    fillGerstner(mesh->heightFields[0], 1.2);

    std::vector<float> x, z;
    for (int i = 0; i < 600; ++i) {
        x.push_back(-60.f + 0.2f * float(i));
        z.push_back(25.f * std::sin(0.05f * float(i)));
    }
    std::vector<float> d(3 * x.size(), -1.f);
    mesh->sampleDisplacements(x.data(), z.data(), d.data(), x.size());

    // The water at rest at q is drawn at q + D(q): looked up there, it is the same water, at the same height.
    float worst = 0.f, most = 0.f;
    for (size_t i = 0; i < x.size(); ++i) {
        most  = std::max(most, std::hypot(d[3 * i], d[3 * i + 2]));
        worst = std::max(worst, std::abs(mesh->sampleHeight(x[i] + d[3 * i], z[i] + d[3 * i + 2]) - d[3 * i + 1]));
    }
    CHECK(most > 0.3f);// it does go somewhere
    CHECK(worst < 5e-3f);

    // No choppiness: the water only goes up and down.
    mesh->params.cwm = false;// the Choppy Wave Model always draws choppiness 1
    mesh->params.choppiness = 0.f;
    mesh->sampleDisplacements(x.data(), z.data(), d.data(), x.size());
    int moved = 0;
    for (size_t i = 0; i < x.size(); ++i) moved += d[3 * i] != 0.f || d[3 * i + 2] != 0.f;
    CHECK(moved == 0);
    CHECK(d[1] == mesh->sampleHeight(x[0], z[0]));
}

TEST_CASE("the surf is as high as the wave climate lets the sea be") {
    // A climate of g everywhere and a sea of height H make the surf of a sea of height gH and no climate.
    const float g = 0.4f;
    auto sheltered = makeMesh(), small = makeMesh(), open = makeMesh();
    sheltered->shoreDepth.data = open->shoreDepth.data = beachTable(0.8f, 0.5f, 0.2f);
    small->shoreDepth.data = beachTable(g * 0.8f, g * 0.5f, g * 0.2f);
    sheltered->setWaveClimate(std::vector<float>(2 * 2 * 4, g), 2, 2, -100.f, -100.f, 300.f, 300.f);

    float worst = 0.f, most = 0.f, apart = 0.f;
    for (float x = 6.f; x < 60.f; x += 0.31f) {
        for (float z = -20.f; z < 20.f; z += 3.7f) {
            const float h = sheltered->sampleHeight(x, z);
            worst = std::max(worst, std::abs(h - small->sampleHeight(x, z)));
            most  = std::max(most, std::abs(h));
            apart = std::max(apart, std::abs(h - open->sampleHeight(x, z)));
        }
    }
    CHECK(most > 0.05f);// there is a surf
    CHECK(worst < 1e-4f);
    CHECK(apart > 0.05f);// ... and the open sea's is another

    // No waves let in: still water.
    sheltered->setWaveClimate(std::vector<float>(2 * 2 * 4, 0.f), 2, 2, -100.f, -100.f, 300.f, 300.f);
    CHECK(sheltered->sampleHeight(45.f, 0.f) == 0.f);
}
