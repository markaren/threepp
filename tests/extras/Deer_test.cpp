#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/Deer.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <vector>

using namespace threepp;
using namespace threepp::fauna;
using Catch::Matchers::WithinAbs;

namespace {

    const std::vector<float>& floats(const BufferGeometry& g, const char* name) { return g.getAttribute<float>(name)->array(); }
    Vector3 row(const std::vector<float>& from, size_t i) { return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]}; }

    // One takes seconds to make, so the tests share them, with small pictures.
    std::shared_ptr<const DeerBody> bodyOf(DeerKind kind) {
        static std::map<DeerKind, std::shared_ptr<const DeerBody>> made;
        auto& body = made[kind];
        if (!body) body = std::make_shared<const DeerBody>(makeDeer({.kind = kind, .texture = 256}));
        return body;
    }

    float hills(const Vector3& p) { return p.y - 0.35f * std::sin(0.21f * p.x + 0.4f) * std::cos(0.19f * p.z); }

    // For how much of the time so many hooves are down, and which, once it goes at that speed.
    struct Support {
        std::array<float, 5> down{};
        float oneSide = 0.f, crosswise = 0.f, stride = 0.f;
    };
    Support supportAt(DeerKind kind, float speed) {
        Deer d(bodyOf(kind));
        d.go({{0.f, 0.f, 400.f}}, speed);
        for (int f = 0; f < 240 * 5; ++f) d.update(1.f / 240.f);
        Support s;
        int lands = 0;
        bool before = true;
        constexpr int kFrames = 240 * 12;
        for (int f = 0; f < kFrames; ++f) {
            d.update(1.f / 240.f);
            std::array<bool, 4> on{};
            int n = 0;
            for (int k = 0; k < 4; ++k) on[static_cast<size_t>(k)] = d.planted(k), n += d.planted(k) ? 1 : 0;
            s.down[static_cast<size_t>(n)] += 1.f / kFrames;
            if (n == 2 && ((on[0] && on[2]) || (on[1] && on[3]))) s.oneSide += 1.f / kFrames;
            if (n == 2 && ((on[0] && on[3]) || (on[1] && on[2]))) s.crosswise += 1.f / kFrames;
            if (on[2] && !before) ++lands;
            before = on[2];
        }
        s.stride = static_cast<float>(kFrames) / 240.f / static_cast<float>(lands);
        return s;
    }

    // How much skin is folded (cm2) at the worst of a second or so, in the part of it that is `inside` (cm, on a stag of the usual
    // size). Two triangles that meet there are folded when they stand 60 degrees sharper against each other than at rest. A
    // crease is a whole row of them; some small ones are not to be seen under the fur.
    float creased(const std::shared_ptr<const DeerBody>& body, const std::function<bool(const Vector3&)>& inside, const std::function<void(Deer&)>& does) {
        const auto& g = *body->levels[0].skin;
        const float cm = body->height / 122.f;
        const auto &p = floats(g, "position"), &w = floats(g, "skinWeight"), &b = floats(g, "skinIndex");
        const auto& index = g.getIndex()->array();
        std::map<std::array<int, 3>, unsigned int> places;// one vertex for each place, over the seams of the picture
        const auto whole = [&](unsigned int i) {
            const Vector3 v = row(p, i) * (100.f / cm);
            return places.try_emplace({static_cast<int>(std::lround(v.x)), static_cast<int>(std::lround(v.y)), static_cast<int>(std::lround(v.z))}, i).first->second;
        };
        std::vector<std::array<unsigned int, 3>> faces;
        std::map<std::pair<unsigned int, unsigned int>, std::vector<size_t>> edges;
        for (size_t t = 0; t + 2 < index.size(); t += 3) {
            const std::array<unsigned int, 3> f{whole(index[t]), whole(index[t + 1]), whole(index[t + 2])};
            if (!inside((row(p, f[0]) + row(p, f[1]) + row(p, f[2])) * (1.f / (3.f * cm)))) continue;
            for (size_t k = 0; k < 3; ++k) edges[std::minmax(f[k], f[(k + 1) % 3])].push_back(faces.size());
            faces.push_back(f);
        }
        REQUIRE(faces.size() > 100);
        const auto normals = [&](const auto& at) {
            std::vector<Vector3> n;// as long as the triangle is large
            for (const auto& f : faces) {
                const Vector3 a = at(f[0]);
                n.push_back(Vector3().crossVectors(at(f[1]) - a, at(f[2]) - a) * 0.5f);
            }
            return n;
        };
        const auto between = [](const Vector3& a, const Vector3& c) { return a.angleTo(c) * 180.f / 3.14159265f; };
        const auto rest = normals([&](unsigned int i) { return row(p, i); });
        Deer d(body);
        does(d);
        for (int f = 0; f < 60 * 4; ++f) d.update(1.f / 60.f);
        float most = 0.f;
        for (int f = 0; f < 36; ++f) {
            d.update(1.f / 30.f);
            const auto now = normals([&](unsigned int i) {
                Vector3 to;
                for (size_t k = 4 * i; k < 4 * i + 4; ++k) {
                    const auto bone = static_cast<size_t>(b[k]);
                    if (w[k] > 0.f) to += (d.children[bone]->position + (row(p, i) - body->rig.rest[bone]).applyQuaternion(d.children[bone]->quaternion)) * w[k];
                }
                return to;
            });
            float folded = 0.f;
            for (const auto& [edge, on] : edges) {
                if (on.size() != 2 || between(now[on[0]], now[on[1]]) - between(rest[on[0]], rest[on[1]]) < 60.f) continue;
                folded += std::min(rest[on[0]].length(), rest[on[1]].length()) / (cm * cm);
            }
            most = std::max(most, folded);
        }
        return most;
    }

}// namespace

TEST_CASE("The same parameters give the same deer, another seed another") {

    DeerParams p{.kind = DeerKind::Hind, .texture = 128};
    const auto a = makeDeer(p), b = makeDeer(p);
    p.seed = 3;
    const auto c = makeDeer(p);
    for (size_t l = 0; l < a.levels.size(); ++l) {
        CHECK(floats(*a.levels[l].skin, "position") == floats(*b.levels[l].skin, "position"));
        CHECK(floats(*a.levels[l].skin, "position") != floats(*c.levels[l].skin, "position"));
        CHECK((a.levels[l].fur != nullptr) == (l < 3));
        if (a.levels[l].fur) CHECK(floats(*a.levels[l].fur, "position") == floats(*b.levels[l].fur, "position"));
    }
    CHECK(a.skin->map->image().data<unsigned char>() == b.skin->map->image().data<unsigned char>());
}

TEST_CASE("Its levels change no nearer than 4 m") {

    for (const auto kind : {DeerKind::Stag, DeerKind::Calf}) {
        Deer deer(bodyOf(kind));
        const auto& levels = deer.levels().getLevels();
        REQUIRE(levels.size() == 4);
        CHECK(levels[1].distance > 3.99f);
    }
}

TEST_CASE("Every part is whole: finite, faced the way its normals point, held by bones") {

    for (const auto kind : {DeerKind::Stag, DeerKind::Hind, DeerKind::Calf}) {
        const auto body = bodyOf(kind);
        size_t before = 0;
        for (const auto& level : body->levels) {
            size_t triangles = 0;
            for (const auto& g : {level.skin, level.fur, level.eyes}) {
                if (!g) continue;
                const auto &p = floats(*g, "position"), &n = floats(*g, "normal"), &w = floats(*g, "skinWeight"), &b = floats(*g, "skinIndex"), &uv = floats(*g, "uv");
                const auto& index = g->getIndex()->array();
                triangles += index.size() / 3;
                size_t bad = 0, loose = 0, over = 0;
                float turned = 0.f, surface = 0.f;
                for (const float f : p) bad += !std::isfinite(f);
                for (const float f : uv) bad += !std::isfinite(f) || f < 0.f || f > 1.f;
                for (size_t i = 0; i < n.size() / 3; ++i) bad += std::abs(row(n, i).length() - 1.f) > 1e-3f;
                for (size_t i = 0; i < w.size(); i += 4) loose += std::abs(w[i] + w[i + 1] + w[i + 2] + w[i + 3] - 1.f) > 1e-3f;
                for (const float f : b) loose += f < 0.f || f >= static_cast<float>(DeerRig::count);
                for (size_t i = 0; i < index.size(); i += 3) {
                    const Vector3 a = row(p, index[i]);
                    Vector3 face;
                    face.crossVectors(row(p, index[i + 1]) - a, row(p, index[i + 2]) - a);
                    surface += face.length();
                    if (face.dot(row(n, index[i]) + row(n, index[i + 1]) + row(n, index[i + 2])) < -1e-12f) turned += face.length(), ++over;
                }
                CHECK(bad == 0);
                CHECK(loose == 0);
                CHECK((turned < 0.02f * surface || static_cast<double>(over) < 0.02 * static_cast<double>(index.size() / 3)));
            }
            if (before > 0) CHECK(triangles < before);
            before = triangles;
        }
        CHECK(body->skin->map);
        CHECK(body->skin->normalMap);
    }
    // GL holds 64 bones.
    CHECK(DeerRig::count <= 64);
}

TEST_CASE("It is as large as asked for, and its head as long as a red deer's") {

    for (const auto kind : {DeerKind::Stag, DeerKind::Hind, DeerKind::Calf}) {
        const auto body = bodyOf(kind);
        const auto& skin = floats(*body->levels[0].skin, "position");
        const auto& rest = body->rig.rest;
        float low = 1e9f, withers = 0.f, left = 0.f, right = 0.f, nose = -1e9f;
        for (size_t i = 0; i < skin.size(); i += 3) {
            low = std::min(low, skin[i + 1]), left = std::max(left, skin[i]), right = std::min(right, skin[i]);
            if (std::abs(skin[i]) < 0.03f && std::abs(skin[i + 2] - rest[DeerRig::BladeLeft].z) < 0.03f) withers = std::max(withers, skin[i + 1]);
            if (std::abs(skin[i]) < 0.03f) nose = std::max(nose, skin[i + 2]);
        }
        CHECK_THAT(low, WithinAbs(0.f, 0.005f));
        CHECK_THAT(withers, WithinAbs(body->height, 0.04f * body->height));
        // both sides alike
        CHECK_THAT(left + right, WithinAbs(0.f, 0.01f));
        // adult skulls are 0.42 m long in stags and 0.37 in hinds (Mystkowska, 1966)
        if (kind != DeerKind::Calf) CHECK_THAT((body->rig.muzzle - rest[DeerRig::Head]).length(), WithinAbs(kind == DeerKind::Stag ? 0.39f : 0.35f, 0.03f));
    }
}

TEST_CASE("A hoof that carries it stays where it is, on the ground") {

    struct Course {
        std::function<float(const Vector3&)> solid;
        std::vector<Vector3> way;
        float speed;
    };
    const auto flat = [](const Vector3& p) { return p.y; };
    const std::vector<Course> courses{{flat, {{0.f, 0.f, 6.f}, {2.f, 0.f, 3.f}, {0.f, 0.f, 0.f}}, 1.2f}, {hills, {{4.f, 0.f, 14.f}, {-6.f, 0.f, 10.f}}, 3.4f}, {hills, {{0.f, 0.f, 45.f}, {12.f, 0.f, 60.f}}, 10.f}};
    for (const auto kind : {DeerKind::Stag, DeerKind::Calf}) {
        for (const auto& c : courses) {
            Deer d(bodyOf(kind), c.solid, 4);
            d.act(Deer::Act::Graze, 2.f).go(c.way, c.speed).act(Deer::Act::Watch, 0.5f);
            std::array<Vector3, 4> at;
            std::array<bool, 4> down{};
            float slid = 0.f, off = 0.f, sunk = 0.f, missed = 0.f;
            int deepest = 0;
            for (int f = 0; f < 60 * 60 && d.busy(); ++f) {
                d.update(1.f / 60.f);
                for (int k = 0; k < 4; ++k) {
                    const auto i = static_cast<size_t>(k);
                    const bool now = d.planted(k);
                    if (now && down[i]) slid = std::max(slid, (d.sole(k) - at[i]).length());
                    if (now) off = std::max(off, std::abs(c.solid(d.sole(k))));
                    down[i] = now, at[i] = d.sole(k);
                    // the leg reaches the hoof it stands on, which may tip over its toe
                    const auto hoof = static_cast<size_t>(k < 2 ? DeerRig::HoofLeft + 6 * k : DeerRig::HindHoofLeft + 5 * (k - 2));
                    const float ahead = 0.045f * d.body().height / 1.22f;
                    const Object3D& bone = *d.children[hoof];
                    const Vector3 toe = bone.position + (d.body().rig.soles[i] + Vector3(0.f, 0.f, ahead) - d.body().rig.rest[hoof]).applyQuaternion(bone.quaternion);
                    if (now) missed = std::max(missed, std::abs((toe - d.sole(k)).length() - ahead));
                }
                for (int j = 0; j < DeerRig::count; ++j) {
                    const float s = c.solid(d.joint(static_cast<DeerRig::Joint>(j)));
                    if (s < sunk) sunk = s, deepest = j;
                }
            }
            CAPTURE(deepest, c.speed);
            CHECK_FALSE(d.busy());
            CHECK(slid < 1e-5f);
            CHECK(off < 0.003f);
            CHECK(sunk > -0.005f);
            CHECK(missed < 0.035f);
            Vector3 middle;
            for (int k = 0; k < 4; ++k) middle += d.sole(k) * 0.25f;
            CHECK(std::hypot(middle.x - c.way.back().x, middle.z - c.way.back().z) < 0.3f);
        }
    }
}

TEST_CASE("Its gaits are those counted on films of deer") {

    // Dagg, 1967. Red deer at a walk: three hooves down for 70 % of the time, two of one side for 10, two crosswise for 20, and
    // never all four; one stride in 1.06 to 1.88 s.
    const auto walk = supportAt(DeerKind::Hind, 1.1f);
    CHECK_THAT(walk.down[3], WithinAbs(0.70f, 0.08f));
    CHECK_THAT(walk.oneSide, WithinAbs(0.10f, 0.05f));
    CHECK_THAT(walk.crosswise, WithinAbs(0.20f, 0.05f));
    CHECK(walk.down[4] < 0.03f);
    CHECK(walk.down[0] + walk.down[1] < 0.01f);
    CHECK((walk.stride > 1.06f && walk.stride < 1.88f));
    // A trot: two crosswise for most of it, with little flight or none.
    const auto trot = supportAt(DeerKind::Hind, 3.2f);
    CHECK(trot.crosswise > 0.75f);
    CHECK(trot.oneSide < 0.01f);
    CHECK(trot.down[0] < 0.12f);
    CHECK((trot.stride > 0.45f && trot.stride < 0.8f));
    // A canter: hardly off the ground, and its hind legs carry for long.
    const auto canter = supportAt(DeerKind::Hind, 6.2f);
    CHECK(canter.down[0] < 0.15f);
    CHECK((canter.stride > 0.4f && canter.stride < 0.6f));
    // A gallop: off the ground once in a stride, and mostly on one hoof or two.
    const auto gallop = supportAt(DeerKind::Hind, 10.f);
    CHECK((gallop.down[0] > 0.03f && gallop.down[0] < 0.25f));
    CHECK(gallop.down[1] + gallop.down[2] > 0.6f);
    CHECK(gallop.down[4] < 0.01f);
    CHECK((gallop.stride > 0.3f && gallop.stride < 0.5f));
}

TEST_CASE("It does each thing for as long as it was told, then the next") {

    Deer d(bodyOf(DeerKind::Hind));
    const float stood = d.joint(DeerRig::Head).y;
    d.act(Deer::Act::Graze, 4.f).act(Deer::Act::Watch, 2.f).go({{0.f, 0.f, 3.f}}, 1.2f);
    float low = 1e9f, high = 0.f, left = 0.f;
    for (; left < 20.f && d.speed() < 0.4f; left += 1.f / 60.f) {
        d.update(1.f / 60.f);
        // its muzzle at the grass, and up again
        if (left < 4.f) low = std::min(low, d.joint(DeerRig::Head).y);
        else high = std::max(high, d.joint(DeerRig::Head).y);
    }
    CHECK(low < 0.4f * stood);
    CHECK(high > stood);
    CHECK((left > 5.9f && left < 6.9f));
    while (d.busy() && left < 40.f) d.update(1.f / 60.f), left += 1.f / 60.f;
    CHECK_FALSE(d.busy());
}

TEST_CASE("Its belly stays with its ribs when a leg moves") {

    // Every point of the skin along the belly, as all its bones hold it and as those of the trunk alone would.
    for (const auto kind : {DeerKind::Hind, DeerKind::Stag}) {
        const auto body = bodyOf(kind);
        const float cm = body->height / 122.f;
        const auto &p = floats(*body->levels[1].skin, "position"), &w = floats(*body->levels[1].skin, "skinWeight"), &b = floats(*body->levels[1].skin, "skinIndex");
        for (const bool runs : {false, true}) {
            Deer d(body);
            if (runs) d.go({{0.f, 0.f, 200.f}}, 6.2f);
            else d.act(Deer::Act::Graze, 60.f);
            float moved = 0.f, near = 0.f;// the belly, and what of it is next to the knee
            size_t looked = 0;
            for (int f = 0; f < 30 * (runs ? 6 : 25); ++f) {
                d.update(1.f / 30.f);
                for (size_t i = 0; i < p.size() / 3; ++i) {
                    const Vector3 v = row(p, i);
                    if (v.y < 52.f * cm || v.y > 78.f * cm || v.z < -9.f * cm || v.z > 18.f * cm) continue;// between knee and elbow
                    ++looked;
                    Vector3 all, trunk;
                    float held = 0.f;
                    for (size_t k = 4 * i; k < 4 * i + 4; ++k) {
                        const auto bone = static_cast<size_t>(b[k]);
                        const Vector3 at = (d.children[bone]->position + (v - body->rig.rest[bone]).applyQuaternion(d.children[bone]->quaternion)) * w[k];
                        all += at;
                        if (bone <= DeerRig::Chest) trunk += at, held += w[k];
                    }
                    const float off = held > 0.05f ? (all - trunk * (1.f / held)).length() : 1.f;
                    // On its way a loose fold of skin goes with the knee, so that it has no crease; standing it does not.
                    float& most = runs && v.z < 2.f * cm ? near : moved;
                    most = std::max(most, off);
                }
            }
            CAPTURE(runs);
            CHECK(looked > 1000);
            CHECK(moved < 0.02f * body->height);
            CHECK(near < 0.06f * body->height);
        }
    }
}

TEST_CASE("Its tail moves by itself, and the rump stays with the hips") {

    using R = DeerRig;
    for (const auto kind : {DeerKind::Hind, DeerKind::Stag, DeerKind::Calf}) {
        const auto body = bodyOf(kind);
        const float cm = body->height / 122.f;
        const auto& rest = body->rig.rest;
        const Vector3 root = rest[R::Tail], way = (rest[R::TailTip] - root).normalize();
        for (const bool flees : {false, true}) {// its tail hangs, and it is up
            Deer d(body);
            if (flees) d.go({{0.f, 0.f, 200.f}}, 10.f);
            else d.act(Deer::Act::Stand, 60.f);
            float rump = 0.f, coat = 0.f, tail = 0.f;// how far any point of them is from where it would be if the tail were as stiff as the hips (cm)
            for (int f = 0; f < 60 * 6; ++f) {
                d.update(1.f / 60.f);
                if (f % 60 != 59) continue;
                const auto by = [&](size_t bone, const Vector3& v) { return d.children[bone]->position + (v - rest[bone]).applyQuaternion(d.children[bone]->quaternion); };
                for (const auto& g : {body->levels[0].skin, body->levels[1].skin, body->levels[0].fur}) {
                    const bool fur = g == body->levels[0].fur;
                    const auto &p = floats(*g, "position"), &w = floats(*g, "skinWeight"), &b = floats(*g, "skinIndex");
                    for (size_t i = 0; i < p.size() / 3; ++i) {
                        const Vector3 v = row(p, i);
                        Vector3 off;
                        for (size_t k = 4 * i; k < 4 * i + 4; ++k) {
                            const auto bone = static_cast<size_t>(b[k]);
                            if ((bone == R::Tail || bone == R::TailTip) && w[k] > 0.f) off += (by(bone, v) - by(R::Pelvis, v)) * w[k];
                        }
                        const float away = ((v - root) - way * std::clamp((v - root).dot(way), 0.f, 22.f * cm)).length() / cm, moved = off.length() / cm;
                        if (fur) coat = away > 14.f ? std::max(coat, moved) : coat;// the hairs of the tail are up to so long
                        else if (away > 6.f) rump = std::max(rump, moved);
                        else tail = std::max(tail, moved);
                    }
                }
            }
            CAPTURE(kind, flees);
            CHECK(rump < 0.5f);
            CHECK(coat < 0.5f);
            if (!flees) CHECK(tail > 10.f);
            CHECK((d.joint(R::TailTip).y < d.joint(R::Tail).y - 5.f * cm) == !flees);
        }
    }
}

TEST_CASE("The skin before its thigh does not crease when the leg comes forward") {

    for (const auto kind : {DeerKind::Hind, DeerKind::Stag, DeerKind::Calf}) {
        const auto body = bodyOf(kind);
        const float l = body->rig.rest[DeerRig::Pelvis].z / (-42.f * body->height / 122.f);
        for (const float speed : {1.2f, 3.4f, 6.2f, 11.f}) {
            const float folded = creased(body, [&](const Vector3& v) { return v.x > 6.f && v.y > 82.f && v.y < 102.f && v.z > -31.f * l && v.z < 2.f * l; }, [&](Deer& d) { d.go({{0.f, 0.f, 400.f}}, speed); });
            CAPTURE(kind, speed);
            CHECK(folded < 15.f);
        }
    }
}

TEST_CASE("The skin behind its elbow and under its neck does not crease") {

    for (const auto kind : {DeerKind::Hind, DeerKind::Stag, DeerKind::Calf}) {
        const auto body = bodyOf(kind);
        for (const float speed : {1.2f, 3.4f, 6.2f, 11.f}) {
            const float folded = creased(body, [](const Vector3& v) { return v.x > 4.f && v.y > 66.f && v.y < 100.f && v.z > 5.f && v.z < 38.f; }, [&](Deer& d) { d.go({{0.f, 0.f, 400.f}}, speed); });
            CAPTURE(kind, speed, folded);
            CHECK(folded < 38.f);
        }
        const float folded = creased(body, [](const Vector3& v) { return v.y > 80.f && v.y < 125.f && v.z > 44.f && v.z < 72.f; }, [](Deer& d) { d.act(Deer::Act::Graze, 100.f); });
        CAPTURE(kind, folded);// the stag has the thickest neck
        CHECK(folded < (kind == DeerKind::Stag ? 70.f : 30.f));
    }
}

TEST_CASE("Its hind legs bend no further than such legs do") {

    using R = DeerRig;
    for (const float speed : {0.f, 1.2f, 3.4f, 6.2f, 11.f}) {
        Deer d(bodyOf(DeerKind::Hind));
        if (speed > 0.f) d.go({{0.f, 0.f, 400.f}}, speed);
        else d.act(Deer::Act::Graze, 100.f);
        float stifle = 180.f, hock = 180.f;
        for (int f = 0; f < 60 * 8; ++f) {
            d.update(1.f / 60.f);
            const auto at = [&](R::Joint a, R::Joint b, R::Joint c) { return (d.joint(a) - d.joint(b)).angleTo(d.joint(c) - d.joint(b)) * 180.f / 3.14159265f; };
            stifle = std::min({stifle, at(R::ThighLeft, R::GaskinLeft, R::HockLeft), at(R::ThighRight, R::GaskinRight, R::HockRight)});
            hock = std::min({hock, at(R::GaskinLeft, R::HockLeft, R::HindPasternLeft), at(R::GaskinRight, R::HockRight, R::HindPasternRight)});
        }
        CAPTURE(speed);
        CHECK(stifle > 55.f);
        CHECK(hock > 40.f);
    }
}

TEST_CASE("Its front legs bend no further than such legs do") {

    // A horse's elbow shuts to 53 degrees as it swims, and its wrist to 31 by hand (doi 10.3389/fvets.2021.752375).
    using R = DeerRig;
    for (const float speed : {0.f, 1.2f, 3.4f, 6.2f, 11.f}) {
        Deer d(bodyOf(DeerKind::Hind));
        if (speed > 0.f) d.go({{0.f, 0.f, 400.f}}, speed);
        else d.act(Deer::Act::Graze, 100.f);
        float elbow = 180.f, wrist = 180.f;
        for (int f = 0; f < 60 * 8; ++f) {
            d.update(1.f / 60.f);
            const auto at = [&](R::Joint a, R::Joint b, R::Joint c) { return (d.joint(a) - d.joint(b)).angleTo(d.joint(c) - d.joint(b)) * 180.f / 3.14159265f; };
            elbow = std::min({elbow, at(R::ArmLeft, R::ForearmLeft, R::ShinLeft), at(R::ArmRight, R::ForearmRight, R::ShinRight)});
            wrist = std::min({wrist, at(R::ForearmLeft, R::ShinLeft, R::PasternLeft), at(R::ForearmRight, R::ShinRight, R::PasternRight)});
        }
        CAPTURE(speed);
        CHECK(elbow > 53.f);
        CHECK(wrist > 45.f);
    }
}

TEST_CASE("Its bones keep their lengths") {

    Deer d(bodyOf(DeerKind::Stag));
    d.act(Deer::Act::Roar, 4.f).go({{0.f, 0.f, 4.f}}, 1.2f).act(Deer::Act::Graze, 3.f).go({{0.f, 0.f, 40.f}}, 10.f);
    using R = DeerRig;
    const auto& rest = d.body().rig.rest;
    const std::vector<std::pair<int, int>> bones{{R::Pelvis, R::Loin}, {R::Loin, R::Back}, {R::Back, R::Chest}, {R::NeckLow, R::NeckMid}, {R::NeckTop, R::Head}, {R::Head, R::EarLeft}, {R::Head, R::LidRight}, {R::BladeLeft, R::ArmLeft}, {R::ArmLeft, R::ForearmLeft}, {R::ForearmLeft, R::ShinLeft}, {R::ShinRight, R::PasternRight}, {R::ThighRight, R::GaskinRight}, {R::GaskinRight, R::HockRight}, {R::HockLeft, R::HindPasternLeft}, {R::Tail, R::TailTip}};
    float stretched = 0.f;
    int which = 0;
    while (d.busy()) {
        d.update(1.f / 60.f);
        for (size_t i = 0; i < bones.size(); ++i) {
            const auto [a, b] = bones[i];
            const float now = (d.joint(static_cast<R::Joint>(a)) - d.joint(static_cast<R::Joint>(b))).length(), was = (rest[static_cast<size_t>(a)] - rest[static_cast<size_t>(b)]).length();
            if (std::abs(now - was) / was > stretched) stretched = std::abs(now - was) / was, which = static_cast<int>(i);
        }
    }
    CAPTURE(which);
    CHECK(stretched < 0.02f);
}

TEST_CASE("It moves alike at any rate of frames, and stays finite") {

    const auto run = [](float dt) {
        Deer d(bodyOf(DeerKind::Hind));
        d.act(Deer::Act::Graze, 1.f).go({{0.f, 0.f, 8.f}}, 1.3f).act(Deer::Act::Stand, 1.f);
        for (float t = 0.f; t < 10.f; t += dt) d.update(dt);
        return d.joint(DeerRig::Chest);
    };
    const Vector3 a = run(1.f / 30.f), b = run(1.f / 144.f);
    CHECK(std::isfinite(a.x + a.y + a.z));
    CHECK((a - b).length() < 0.15f);
    Deer d(bodyOf(DeerKind::Hind));
    d.go({{3.f, 0.f, 30.f}}, 9.f);
    d.update(5.f);// a hitch
    const Vector3 c = d.joint(DeerRig::Head);
    CHECK(std::isfinite(c.x + c.y + c.z));
}

TEST_CASE("Many share one body, and none does what another does at once") {

    const auto body = bodyOf(DeerKind::Hind);
    Deer a(body, {}, 1), b(body, {}, 2);
    CHECK(&a.body() == &b.body());
    float apart = 0.f;
    for (int f = 0; f < 600; ++f) {
        a.update(1.f / 60.f), b.update(1.f / 60.f);
        apart = std::max(apart, (a.joint(DeerRig::EarLeft) - b.joint(DeerRig::EarLeft)).length());
    }
    CHECK(apart > 0.02f);
}
