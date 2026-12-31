// Textures for a mesh out of a more detailed shape: held against formulas, against looking at every triangle for every
// texel, and against what a renderer reads at a place and makes of it.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Bake.hpp"
#include "threepp/extras/geometry/Unwrap.hpp"
#include "threepp/geometries/geometries.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    using Geometry = std::shared_ptr<BufferGeometry>;

    struct Triangle3 {
        std::array<Vector3, 3> p, n;
        std::array<Vector2, 3> uv;
    };

    std::vector<Triangle3> trianglesOf(const BufferGeometry& g) {
        const auto *p = g.getAttribute<float>("position"), *n = g.getAttribute<float>("normal"), *uv = g.getAttribute<float>("uv");
        std::vector<unsigned int> index;
        if (g.hasIndex()) index = g.getIndex()->array();
        else
            for (int i = 0; i < p->count(); ++i) index.push_back(static_cast<unsigned int>(i));
        std::vector<Triangle3> out(index.size() / 3);
        for (std::size_t i = 0; i < index.size(); ++i) {
            const auto v = index[i];
            out[i / 3].p[i % 3].set(p->getX(v), p->getY(v), p->getZ(v));
            out[i / 3].n[i % 3].set(n->getX(v), n->getY(v), n->getZ(v));
            out[i / 3].uv[i % 3].set(uv->getX(v), uv->getY(v));
        }
        return out;
    }

    template<class T>
    T mixed(const std::array<T, 3>& of, float b, float c) {
        return of[0] * (1.f - b - c) + of[1] * b + of[2] * c;
    }

    Vector3 cross(const Vector3& a, const Vector3& b) {
        Vector3 c;
        c.crossVectors(a, b);
        return c;
    }
    Vector3 unit(Vector3 v) { return v.normalize(); }
    float degrees(const Vector3& a, const Vector3& b) { return math::radToDeg(std::atan2(cross(a, b).length(), a.dot(b))); }

    // Places all over the surface: fn(triangle, b, c).
    template<class Fn>
    void scattered(const std::vector<Triangle3>& on, int count, const Fn& fn) {
        std::mt19937 random(7);
        std::uniform_real_distribution<float> any(0.f, 1.f);
        for (int i = 0; i < count; ++i) {
            const auto& t = on[static_cast<std::size_t>(i) % on.size()];
            float b = any(random), c = any(random);
            if (b + c > 1.f) b = 1.f - b, c = 1.f - c;
            fn(t, b, c);
        }
    }

    // What a renderer reads there.
    Vector3 look(const std::vector<Vector3>& picture, int size, const Vector2& uv) {
        const float x = uv.x * static_cast<float>(size) - 0.5f, y = uv.y * static_cast<float>(size) - 0.5f, left = std::floor(x), low = std::floor(y);
        const auto at = [&](float column, float row) {
            const auto c = std::clamp(static_cast<int>(column), 0, size - 1), r = std::clamp(static_cast<int>(row), 0, size - 1);
            return picture[static_cast<std::size_t>(r * size + c)];
        };
        const float a = x - left, b = y - low;
        return (at(left, low) * (1.f - a) + at(left + 1, low) * a) * (1.f - b) + (at(left, low + 1) * (1.f - a) + at(left + 1, low + 1) * a) * b;
    }

    Geometry flat(const BufferGeometry& g, int size, float margin = 4.f) {
        UnwrapOptions o;
        o.size = size, o.margin = margin;
        return unwrap(g, o).geometry;
    }

    // A ball with bumps.
    float bumpy(const Vector3& p) {
        return 0.8f * (p.length() - 1.f - 0.02f * std::sin(9.f * p.x) * std::sin(9.f * p.y + 1.f) * std::sin(9.f * p.z + 2.f));
    }
    const Box3 kRoom({-1.2f, -1.2f, -1.2f}, {1.2f, 1.2f, 1.2f});

    const unsigned char* pixels(const Texture& t) { return t.image().data<unsigned char>().data(); }

}// namespace

TEST_CASE("What a renderer looks up at a place on the surface is of that place") {

    const auto strip = PlaneGeometry::create(4.f, 0.004f, 200, 1);// narrower than a texel
    for (const Geometry& shape : {Geometry(IcosahedronGeometry::create(1.f, 5)), Geometry(TorusKnotGeometry::create(1.f, 0.3f, 90, 10)), Geometry(BoxGeometry::create(1.f, 2.f, 0.1f)), Geometry(strip)}) {
        const int size = 300;
        const auto light = flat(*shape, size);
        const Bake bake(*light, size);
        const auto picture = bake.picture(bake.positions());
        REQUIRE(picture.size() == static_cast<std::size_t>(size * size));
        float worst = 0.f;
        double all = 0.;
        const int count = 40'000;
        scattered(trianglesOf(*light), count, [&](const Triangle3& t, float b, float c) {
            const float off = look(picture, size, mixed(t.uv, b, c)).distanceTo(mixed(t.p, b, c)) / bake.texelSize();
            worst = std::max(worst, off), all += off;
        });
        INFO("worst " << worst << " texels, " << all / count << " on average");
        CHECK(worst < 1.5f);
        CHECK(all / count < 0.12);
    }
}

TEST_CASE("Every texel gets the nearest place there is") {

    const int size = 90;
    const auto light = flat(*TorusKnotGeometry::create(1.f, 0.3f, 40, 6), size, 3.f);
    const Bake bake(*light, size);
    const auto all = trianglesOf(*light);

    // How far each texel is from the surface on the sheet.
    const auto middle = [&](std::size_t i) { return Vector2(static_cast<float>(i % size) + 0.5f, static_cast<float>(i / size) + 0.5f); };
    const auto far = [&](const Vector2& p, const Triangle3& t) {
        std::array<Vector2, 3> q{t.uv[0] * static_cast<float>(size), t.uv[1] * static_cast<float>(size), t.uv[2] * static_cast<float>(size)};
        float least = std::numeric_limits<float>::infinity();
        int left = 0, right = 0;
        for (std::size_t k = 0; k < 3; ++k) {
            const Vector2 side = q[(k + 1) % 3] - q[k], from = p - q[k];
            const float turn = side.x * from.y - side.y * from.x;
            left += turn >= 0.f, right += turn <= 0.f;
            const float u = std::clamp(from.dot(side) / std::max(side.dot(side), 1e-20f), 0.f, 1.f);
            least = std::min(least, (from - side * u).length());
        }
        return left == 3 || right == 3 ? 0.f : least;
    };
    std::vector<float> off(static_cast<std::size_t>(size * size), std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < off.size(); ++i)
        for (const auto& t : all) off[i] = std::min(off[i], far(middle(i), t));

    const auto& texels = bake.texels();
    const auto& spots = bake.spots();
    REQUIRE(texels.size() == spots.size());
    REQUIRE(std::is_sorted(texels.begin(), texels.end()));
    std::vector<bool> shown(off.size());
    int wrong = 0;
    for (std::size_t i = 0; i < texels.size(); ++i) {
        shown[texels[i]] = true;
        const Vector2 on = mixed(all[spots[i].triangle].uv, spots[i].b, spots[i].c) * static_cast<float>(size);
        wrong += std::abs(on.distanceTo(middle(texels[i])) - off[texels[i]]) > 1e-3f;
    }
    CHECK(wrong == 0);
    int missed = 0;
    for (std::size_t i = 0; i < off.size(); ++i) missed += shown[i] != (off[i] < std::sqrt(2.f)) && std::abs(off[i] - std::sqrt(2.f)) > 1e-3f;
    CHECK(missed == 0);

    int farther = 0;
    for (std::size_t i = 0; i < off.size(); ++i) {
        const auto apart = [&](unsigned int texel) {
            const int x = static_cast<int>(i % size) - static_cast<int>(texel % size), y = static_cast<int>(i / size) - static_cast<int>(texel / size);
            return x * x + y * y;
        };
        int least = std::numeric_limits<int>::max();
        for (const auto texel : texels) least = std::min(least, apart(texel));
        farther += apart(texels[bake.nearest()[i]]) != least;
    }
    CHECK(farther == 0);
}

TEST_CASE("A renderer gets the normals back out of a normal map") {

    const int size = 512;
    const auto light = flat(*IcosahedronGeometry::create(1.f, 6), size);
    SECTION("whose pictures stand upright") {}
    SECTION("whose pictures stand mirrored") {
        auto& uv = light->getAttribute<float>("uv")->array();
        for (std::size_t i = 0; i < uv.size(); i += 2) uv[i] = 1.f - uv[i];
    }
    const Bake bake(*light, size);
    const auto wanted = [](const Vector3& p) { return unit(p + Vector3(std::sin(7.f * p.y), std::sin(5.f * p.z), std::sin(6.f * p.x)) * 0.4f); };
    auto normals = bake.positions();
    for (auto& n : normals) n = wanted(n);
    const auto map = bake.normalMap(normals);
    REQUIRE(map->colorSpace == ColorSpace::Linear);
    std::vector<Vector3> read(static_cast<std::size_t>(size * size));
    for (std::size_t i = 0; i < read.size(); ++i)
        for (std::size_t k = 0; k < 3; ++k) read[i][k] = static_cast<float>(pixels(*map)[4 * i + k]) / 255.f * 2.f - 1.f;

    std::vector<float> off;
    scattered(trianglesOf(*light), 40'000, [&](const Triangle3& t, float b, float c) {
        const Vector3 n = unit(mixed(t.n, b, c)), in = look(read, size, mixed(t.uv, b, c));
        const Vector2 d1 = t.uv[1] - t.uv[0], d2 = t.uv[2] - t.uv[0];
        const Vector3 du = ((t.p[1] - t.p[0]) * d2.y - (t.p[2] - t.p[0]) * d1.y) * (1.f / (d1.x * d2.y - d1.y * d2.x));
        const Vector3 dv = ((t.p[2] - t.p[0]) * d1.x - (t.p[1] - t.p[0]) * d2.x) * (1.f / (d1.x * d2.y - d1.y * d2.x));
        const Vector3 along = unit(du - n * du.dot(n)), side = cross(n, along), other = side * (side.dot(dv) < 0.f ? -1.f : 1.f);
        off.push_back(degrees(along * in.x + other * in.y + n * in.z, wanted(mixed(t.p, b, c))));
    });
    std::sort(off.begin(), off.end());
    INFO("half below " << off[off.size() / 2] << " degrees, 99 % below " << off[off.size() * 99 / 100] << ", worst " << off.back());
    CHECK(off[off.size() / 2] < 0.2f);
    CHECK(off[off.size() * 99 / 100] < 1.f);
    CHECK(off.back() < 9.f);// beside another triangle, whose axes lie differently

    // Its own normals are the ones it has without a map.
    const auto same = bake.normalMap(bake.normals());
    int turned = 0;
    for (std::size_t i = 0; i < read.size(); ++i) turned += std::abs(pixels(*same)[4 * i] - 128) > 1 || std::abs(pixels(*same)[4 * i + 1] - 128) > 1 || pixels(*same)[4 * i + 2] < 254;
    CHECK(turned == 0);
}

TEST_CASE("A detailed shape is found from a light one, as a mesh and as a function") {

    const int size = 256;
    const auto light = flat(*IcosahedronGeometry::create(1.f, 4), size);
    const Bake bake(*light, size);
    const auto detailed = sdf::mesh(bumpy, kRoom, 0.02f).geometry();
    const auto onMesh = bake.onto(*detailed, 0.1f), onSolid = bake.onto(bumpy, 0.1f);
    const auto at = bake.positions(), up = bake.normals();
    REQUIRE(onMesh.positions.size() == bake.texels().size());
    REQUIRE(onSolid.positions.size() == bake.texels().size());
    CHECK(std::count(onMesh.found.begin(), onMesh.found.end(), 1) == static_cast<std::ptrdiff_t>(at.size()));
    CHECK(std::count(onSolid.found.begin(), onSolid.found.end(), 1) == static_cast<std::ptrdiff_t>(at.size()));
    float beside = 0.f, off = 0.f, apart = 0.f, turned = 0.f;
    const float h = 1e-3f;
    for (std::size_t i = 0; i < at.size(); ++i) {
        const Vector3 p = onSolid.positions[i];
        beside = std::max({beside, cross(p - at[i], up[i]).length(), cross(onMesh.positions[i] - at[i], up[i]).length()});
        off = std::max(off, std::abs(bumpy(p)));
        apart = std::max(apart, p.distanceTo(onMesh.positions[i]));
        const Vector3 slope(bumpy(p + Vector3(h, 0.f, 0.f)) - bumpy(p - Vector3(h, 0.f, 0.f)), bumpy(p + Vector3(0.f, h, 0.f)) - bumpy(p - Vector3(0.f, h, 0.f)), bumpy(p + Vector3(0.f, 0.f, h)) - bumpy(p - Vector3(0.f, 0.f, h)));
        turned = std::max({turned, degrees(slope, onSolid.normals[i]), degrees(slope, onMesh.normals[i])});
    }
    CHECK(beside < 1e-3f);
    CHECK(off < 0.02f * bake.texelSize());
    CHECK(apart < 1e-3f);
    CHECK(turned < 1.f);

    // What the detailed mesh knows at its vertices.
    const auto again = onMesh.interpolate(*detailed->getAttribute<float>("position"));
    REQUIRE(again.size() == 3 * at.size());
    float moved = 0.f;
    for (std::size_t i = 0; i < at.size(); ++i) moved = std::max(moved, Vector3(again[3 * i], again[3 * i + 1], again[3 * i + 2]).distanceTo(onMesh.positions[i]));
    CHECK(moved < 1e-5f);
    CHECK(onSolid.spots.empty());
    CHECK_THROWS_AS(onSolid.interpolate(*detailed->getAttribute<float>("position")), std::invalid_argument);
}

TEST_CASE("Each texel is as wide as its own piece has them, and sees what is that large") {

    // Two sheets, one of them with four times as many texels to a length.
    const auto sheet = PlaneGeometry::create(1.f, 1.f, 8, 8);
    std::vector<float> at;
    std::vector<unsigned int> index;
    UnwrapOptions o;
    o.size = 512;
    for (const float more : {1.f, 4.f}) {
        const auto first = static_cast<unsigned int>(o.detail.size());
        const auto& p = sheet->getAttribute<float>("position")->array();
        for (std::size_t i = 0; i < p.size(); i += 3) at.insert(at.end(), {p[i] + more, p[i + 1], 0.f}), o.detail.push_back(more);
        for (const auto i : sheet->getIndex()->array()) index.push_back(first + i);
    }
    const auto both = BufferGeometry::create();
    both->setAttribute("position", FloatBufferAttribute::create(at, 3));
    both->setAttribute("normal", FloatBufferAttribute::create([&] {
                           std::vector<float> up;
                           for (std::size_t i = 0; i < o.detail.size(); ++i) up.insert(up.end(), {0.f, 0.f, 1.f});
                           return up;
                       }(),
                                                              3));
    both->setIndex(index);
    const auto laid = unwrap(*both, o);
    const Bake bake(*laid.geometry, o.size);
    const auto wide = bake.texelSizes();
    const auto on = bake.positions();
    REQUIRE(wide.size() == on.size());
    const auto fine = [&](std::size_t i) { return on[i].x > 2.5f; };
    float off = 0.f;
    for (std::size_t i = 0; i < on.size(); ++i) off = std::max(off, std::abs(wide[i] * laid.density * (fine(i) ? 4.f : 1.f) - 1.f));
    CHECK(off < 1e-3f);

    // Waves as long as a texel of the first sheet is wide: too small to be seen there, and there to be seen on the other.
    const float texel = 1.f / laid.density, high = 0.05f * texel;
    const auto seen = bake.onto([&](const Vector3& p) { return p.z - high * std::sin(2.f * math::PI * p.x / texel); }, 0.5f * texel);
    float most[2]{};
    for (std::size_t i = 0; i < on.size(); ++i) {
        REQUIRE(seen.found[i]);
        most[fine(i)] = std::max(most[fine(i)], degrees(seen.normals[i], {0.f, 0.f, 1.f}));
    }
    CHECK(most[0] < 1.f);
    CHECK(most[1] > 8.f);
}

TEST_CASE("A thin plate finds its own side, however far it reaches") {

    const int size = 200;
    const auto light = flat(*BoxGeometry::create(1.f, 1.f, 0.02f), size);
    const Bake bake(*light, size);
    const auto plate = [](const Vector3& p) { return sdf::box(p, {}, {0.5f, 0.5f, 0.01f}); };
    const auto at = bake.positions();
    for (const auto& on : {bake.onto(*light, 0.3f), bake.onto(plate, 0.3f)}) {
        float moved = 0.f;
        for (std::size_t i = 0; i < at.size(); ++i) moved = std::max(moved, on.found[i] ? on.positions[i].distanceTo(at[i]) : 1.f);
        CHECK(moved < 1e-4f);
    }
}

TEST_CASE("What isn't there isn't found") {

    const Bake bake(*PlaneGeometry::create(2.f, 2.f), 64);
    auto detailed = PlaneGeometry::create(1.f, 1.f);
    detailed->translate(0.f, 0.f, 0.1f);
    const auto on = bake.onto(*detailed, 0.2f);
    const auto at = bake.positions();
    int wrong = 0;
    for (std::size_t i = 0; i < at.size(); ++i) {
        const Vector3 near(std::clamp(at[i].x, -0.5f, 0.5f), std::clamp(at[i].y, -0.5f, 0.5f), 0.1f);
        const float far = near.distanceTo(at[i]);
        if (std::abs(far - 0.2f) < 1e-3f) continue;
        wrong += on.found[i] != (far < 0.2f) || on.positions[i].distanceTo(near) > 1e-4f || on.normals[i].distanceTo({0.f, 0.f, 1.f}) > 1e-5f;
    }
    CHECK(wrong == 0);

    const auto ball = [](const Vector3& p) { return sdf::sphere(p, {0.f, 0.f, 0.1f}, 0.5f); };
    const auto onBall = bake.onto(ball, 0.7f);
    wrong = 0;
    for (std::size_t i = 0; i < at.size(); ++i) {
        const float r = std::hypot(at[i].x, at[i].y);
        if (std::abs(r - 0.5f) < 0.02f) continue;
        const Vector3 there(at[i].x, at[i].y, r < 0.5f ? 0.1f + std::sqrt(0.25f - r * r) : 0.f);
        wrong += onBall.found[i] != (r < 0.5f) || onBall.positions[i].distanceTo(there) > 1e-3f;
    }
    CHECK(wrong == 0);
}

TEST_CASE("Heights turn the normals as their slope does") {

    // On a plane.
    const int size = 200;
    const Bake plane(*PlaneGeometry::create(2.f, 2.f), size);
    const auto at = plane.positions();
    std::vector<float> heights;
    for (const auto& p : at) heights.push_back(0.05f * std::sin(6.f * p.x) * std::cos(4.f * p.y));
    auto normals = plane.relief(heights, at, plane.normals());
    float turned = 0.f;
    for (std::size_t i = 0; i < at.size(); ++i) {
        const Vector3 p = at[i];
        turned = std::max(turned, degrees(normals[i], {-0.3f * std::cos(6.f * p.x) * std::cos(4.f * p.y), 0.2f * std::sin(6.f * p.x) * std::sin(4.f * p.y), 1.f}));
    }
    CHECK(turned < 0.6f);

    // Along the grooves of a pipe, whose uv is cut into pieces that lie anyhow.
    const auto pipe = flat(*CylinderGeometry::create(1.f, 1.f, 3.f, 256, 8, true), 1024);
    const Bake bake(*pipe, 1024);
    const auto on = bake.positions(), up = bake.normals();
    heights.clear();
    for (const auto& p : on) heights.push_back(0.02f * std::cos(10.f * std::atan2(p.x, p.z)));
    normals = bake.relief(heights, on, up);
    turned = 0.f;
    for (std::size_t i = 0; i < on.size(); ++i) {
        const float a = std::atan2(on[i].x, on[i].z);
        turned = std::max(turned, degrees(normals[i], up[i] + Vector3(std::cos(a), 0.f, -std::sin(a)) * (0.2f * std::sin(10.f * a))));
    }
    CHECK(turned < 1.5f);

    const auto same = bake.relief(std::vector<float>(on.size(), 3.f), on, up);
    turned = 0.f;
    for (std::size_t i = 0; i < on.size(); ++i) turned = std::max(turned, degrees(same[i], up[i]));
    CHECK(turned < 0.1f);
}

TEST_CASE("Heights stand out from the detailed shape, however it lies to the light one") {

    // Hills as steep as 45 degrees over a plane, with ripples on them.
    const Bake bake(*PlaneGeometry::create(2.f, 2.f), 512);
    const auto hill = [](float x, float y) { return Vector3(x, y, 0.25f * std::sin(4.f * x) * std::cos(4.f * y)); };
    const auto facing = [&](float x, float y) { return unit({-std::cos(4.f * x) * std::cos(4.f * y), std::sin(4.f * x) * std::sin(4.f * y), 1.f}); };
    const auto ripple = [](float x, float y) { return 0.003f * std::sin(25.f * (x + y)); };
    const auto rippled = [&](float x, float y) { return hill(x, y) + facing(x, y) * ripple(x, y); };
    std::vector<Vector3> on, up;
    std::vector<float> heights;
    for (const auto& p : bake.positions()) on.push_back(hill(p.x, p.y)), up.push_back(facing(p.x, p.y)), heights.push_back(ripple(p.x, p.y));
    const auto normals = bake.relief(heights, on, up);
    float turned = 0.f, steep = 0.f;
    for (std::size_t i = 0; i < on.size(); ++i) {
        const float x = on[i].x, y = on[i].y, h = 2e-3f;
        const Vector3 wanted = cross(rippled(x + h, y) - rippled(x - h, y), rippled(x, y + h) - rippled(x, y - h));
        turned = std::max(turned, degrees(normals[i], wanted));
        steep = std::max(steep, up[i].angleTo({0.f, 0.f, 1.f}));
    }
    CHECK(math::radToDeg(steep) > 44.f);
    CHECK(turned < 0.5f);
}

TEST_CASE("Values are stored the way a texture is read") {

    const Bake bake(*PlaneGeometry::create(1.f, 1.f), 8);
    const std::size_t n = bake.texels().size();
    REQUIRE(n == 64);
    const auto all = [&](std::vector<float> of) {
        std::vector<float> out;
        for (std::size_t i = 0; i < n; ++i) out.insert(out.end(), of.begin(), of.end());
        return out;
    };
    using Pixel = std::array<int, 4>;
    const auto last = [](const Texture& t) { const auto* p = pixels(t) + 4 * 63; return Pixel{p[0], p[1], p[2], p[3]}; };
    CHECK(last(*bake.texture(all({0.5f, 0.25f, 0.f}), 3, false)) == Pixel{128, 64, 0, 255});
    CHECK(last(*bake.texture(all({0.5f, 0.25f, 0.002f}), 3, true)) == Pixel{188, 137, 7, 255});
    CHECK(last(*bake.texture(all({0.5f, 0.25f, 0.f, 0.5f}), 4, true)) == Pixel{188, 137, 0, 128});
    CHECK(last(*bake.texture(all({0.5f}), 1, false)) == Pixel{128, 128, 128, 255});
    CHECK(last(*bake.texture(all({-1.f, 7.f, std::numeric_limits<float>::quiet_NaN()}), 3, false)) == Pixel{0, 255, 0, 255});
    CHECK(last(*bake.texture(std::vector<Color>(n, Color(0.5f, 0.25f, 0.f)))) == Pixel{188, 137, 0, 255});
    CHECK(last(*bake.texture(std::vector<unsigned char>(n, 77), 1, true)) == Pixel{77, 77, 77, 255});

    const auto t = bake.texture(all({0.5f, 0.5f, 0.5f}), 3, true);
    CHECK(t->colorSpace == ColorSpace::sRGB);
    CHECK(t->generateMipmaps);
    CHECK(t->minFilter == Filter::LinearMipmapLinear);
    CHECK(t->magFilter == Filter::Linear);
    CHECK(t->image().width() == 8u);
    CHECK(t->image().height() == 8u);

    // The first row is v = 0.
    const auto at = bake.positions();
    CHECK_THAT(at.front().y, WithinAbs(-0.4375f, 1e-5f));
    CHECK_THAT(at.front().x, WithinAbs(-0.4375f, 1e-5f));
    CHECK_THAT(at.back().y, WithinAbs(0.4375f, 1e-5f));
}

TEST_CASE("What can't be baked is refused") {

    const auto plane = PlaneGeometry::create(1.f, 1.f);
    CHECK_THROWS_AS(Bake(*plane, 0), std::invalid_argument);
    CHECK_THROWS_AS(Bake(BufferGeometry(), 16), std::invalid_argument);
    const auto bare = BufferGeometry::create();
    bare->setAttribute("position", FloatBufferAttribute::create({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f}, 3));
    CHECK_THROWS_AS(Bake(*bare, 16), std::invalid_argument);
    bare->setAttribute("uv", FloatBufferAttribute::create({3.f, 3.f, 4.f, 3.f, 3.f, 4.f}, 2));
    CHECK_THROWS_AS(Bake(*bare, 16), std::invalid_argument);// all of it outside
    bare->setAttribute("uv", FloatBufferAttribute::create({0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}, 2));
    CHECK_THROWS_AS(Bake(*bare, 16), std::invalid_argument);// a point
    bare->setAttribute("uv", FloatBufferAttribute::create({0.f, 0.f, 1.f, 0.f, 0.f, 1.f}, 2));
    const Bake bake(*bare, 16);// without normals, which it then has from its triangles
    CHECK(bake.normals().front().distanceTo({0.f, 0.f, 1.f}) < 1e-6f);
    CHECK_THROWS_AS(bake.onto(*plane, 0.f), std::invalid_argument);
    CHECK_THROWS_AS(bake.onto(BufferGeometry(), 1.f), std::invalid_argument);
    CHECK_THROWS_AS(bake.onto(bumpy, -1.f), std::invalid_argument);
    CHECK_THROWS_AS(bake.normalMap(std::vector<Vector3>(3)), std::invalid_argument);
    CHECK_THROWS_AS(bake.picture(std::vector<int>(3)), std::invalid_argument);
    CHECK_THROWS_AS(bake.relief(std::vector<float>(3), bake.positions(), bake.normals()), std::invalid_argument);
    CHECK_THROWS_AS(bake.relief(std::vector<float>(bake.texels().size()), {}, bake.normals()), std::invalid_argument);
    CHECK_THROWS_AS(bake.texture(std::vector<float>(2 * bake.texels().size()), 2, false), std::invalid_argument);
    CHECK_THROWS_AS(bake.texture(std::vector<float>(5), 3, false), std::invalid_argument);
    CHECK_THROWS_AS(bake.interpolate(std::vector<float>(5), 3), std::invalid_argument);

    // Nothing there: every texel keeps its own.
    const auto on = bake.onto([](const Vector3&) { return std::numeric_limits<float>::quiet_NaN(); }, 1.f);
    CHECK(std::count(on.found.begin(), on.found.end(), 1) == 0);
    CHECK(on.positions == bake.positions());
}
