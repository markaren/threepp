#include <catch2/catch_test_macros.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/fauna/School.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace threepp;
using namespace threepp::fauna;

namespace {

    SchoolParams small(FishSpecies species, int count) {

        SchoolParams p;
        p.fish.species = species;
        p.fish.textureSize = 32;
        p.count = count;
        p.kinds = 2;
        p.closeUps = 4;
        return p;
    }

    bool finite(const Vector3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

    constexpr FishSpecies kAll[]{FishSpecies::Saithe, FishSpecies::Cod, FishSpecies::Mackerel};

}// namespace

TEST_CASE("The same parameters and steps give the same school") {

    const auto p = small(FishSpecies::Saithe, 40);
    School a(p), b(p);
    auto other = p;
    other.fish.seed = 5;
    School c(other);
    for (int i = 0; i < 200; ++i) {
        const float dt = i % 3 ? 1.f / 60.f : 1.f / 25.f;
        a.update(dt), b.update(dt), c.update(dt);
    }
    bool same = true, differs = false;
    for (int i = 0; i < a.count(); ++i) {
        same = same && a.swimmer(i).position == b.swimmer(i).position && a.swimmer(i).beat == b.swimmer(i).beat;
        differs = differs || a.swimmer(i).position.distanceTo(c.swimmer(i).position) > 0.1f;
    }
    CHECK(same);
    CHECK(differs);
}

TEST_CASE("They keep to their water, together, and out of each other and of what is solid") {

    for (const auto species : kAll) {

        auto p = small(species, 60);
        p.center.set(0.f, -3.f, 0.f);
        p.reach.set(5.f, 1.5f, 5.f);
        School school(p);
        // a sloping bottom and a post in the middle of their way
        const auto distance = [](const Vector3& at) {
            return std::min(at.y + 5.f - 0.15f * at.x, std::hypot(at.x - 1.f, at.z) - 0.4f);
        };
        school.setSolids(distance);

        float nearest = 1e9f, out = 0.f, highest = -1e9f, clear = 1e9f, order = 0.f, crowd = 0.f;
        float slowest = 1e9f, fastest = 0.f;
        bool sound = true;
        int looks = 0;
        for (int i = 0; i < 60 * 30; ++i) {
            school.update(1.f / 30.f);
            if (i < 150 || i % 10) continue;
            ++looks;
            Vector3 way;
            for (int k = 0; k < school.count(); ++k) {
                const auto& s = school.swimmer(k);
                sound = sound && finite(s.position) && finite(s.heading) && std::abs(s.heading.length() - 1.f) < 1e-3f;
                way += s.heading;
                const Vector3 q = s.position - p.center;
                out = std::max(out, Vector3(q.x / p.reach.x, q.y / p.reach.y, q.z / p.reach.z).length());
                highest = std::max(highest, s.position.y + 0.1f * s.length);
                clear = std::min(clear, distance(s.position) / s.length);
                slowest = std::min(slowest, s.speed / s.length), fastest = std::max(fastest, s.speed / s.length);
                float least = 1e9f;
                for (int j = 0; j < school.count(); ++j) {
                    if (j != k) least = std::min(least, s.position.distanceTo(school.swimmer(j).position) / s.length);
                }
                nearest = std::min(nearest, least);
                crowd += least / static_cast<float>(school.count());
            }
            order += way.length() / static_cast<float>(school.count());
        }
        order /= static_cast<float>(looks), crowd /= static_cast<float>(looks);
        CAPTURE(static_cast<int>(species), nearest, crowd, order, out, highest, clear, slowest, fastest);
        CHECK(sound);
        CHECK(nearest > 0.14f);// a body is 0.11 to 0.13 wide
        CHECK(crowd > 0.8f * p.spacing);
        CHECK(crowd < 1.25f * p.spacing);
        CHECK(order > 0.6f);
        CHECK(out < 1.8f);
        CHECK(highest <= 0.f);
        CHECK(clear > 0.08f);
        CHECK(slowest > 0.1f);
        CHECK(fastest < 5.f);
    }
}

TEST_CASE("An alarm sends them away from it") {

    School school(small(FishSpecies::Saithe, 40));
    Vector3 from;
    for (int i = 0; i < school.count(); ++i) from += school.swimmer(i).position * (1.f / 40.f);
    const auto spread = [&] {
        float sum = 0.f;
        for (int i = 0; i < school.count(); ++i) sum += school.swimmer(i).position.distanceTo(from) / 40.f;
        return sum;
    };
    const float before = spread();
    school.frighten(from, 10.f);
    float fastest = 0.f;
    for (int i = 0; i < 30; ++i) {
        school.update(1.f / 30.f);
        for (int k = 0; k < school.count(); ++k) fastest = std::max(fastest, school.swimmer(k).speed / school.swimmer(k).length);
    }
    CAPTURE(before, spread(), fastest);
    CHECK(spread() > before + 0.8f);
    CHECK(fastest > 3.f);
    for (int i = 0; i < 600; ++i) school.update(1.f / 30.f);
    for (int k = 0; k < school.count(); ++k) CHECK(school.swimmer(k).fear < 0.05f);
}

TEST_CASE("A body bends without growing, and its tail beats from side to side") {

    for (const auto species : kAll) {

        auto p = small(species, 6);
        School school(p);
        float left = 0.f, right = 0.f, worst = 0.f;
        for (int i = 0; i < 300; ++i) {
            school.update(1.f / 60.f);
            const auto place = [&](int b) { return Vector3().setFromMatrixPosition(school.bone(2, b)); };
            const auto& s = school.swimmer(2);
            float along = 0.f;
            for (int b = 1; b < FishRig::spine; ++b) along += place(b).distanceTo(place(b - 1));
            worst = std::max(worst, std::abs(along / s.length - 0.71f));// from the first joint to the last
            const Vector3 toLeft = Vector3(s.heading.z, 0.f, -s.heading.x);
            const float off = (place(FishRig::spine - 1) - s.position).dot(toLeft) / s.length;
            left = std::max(left, off), right = std::min(right, off);
        }
        CAPTURE(static_cast<int>(species), left, right, worst);
        CHECK(worst < 0.002f);
        CHECK(left > 0.02f);
        CHECK(right < -0.02f);
        CHECK(left - right < 0.8f);
    }
}

TEST_CASE("The meshes draw every fish once, as long as it is") {

    auto p = small(FishSpecies::Mackerel, 12);
    School school(p);
    auto camera = Object3D::create();
    school.update(1.f / 60.f);
    int drawn = 0;
    for (const auto& child : school.children) {
        auto* mesh = child->as<SkinnedMesh>();
        REQUIRE(mesh);
        mesh->updateMatrixWorld(true);
        const auto vertices = mesh->geometry()->getAttribute<float>("position")->count();
        const auto copies = mesh->skeleton->bones.size() / FishRig::count;
        const auto each = static_cast<std::size_t>(vertices) / copies;
        for (std::size_t c = 0; c < copies; ++c) {
            Vector3 least(1e9f, 1e9f, 1e9f), most(-1e9f, -1e9f, -1e9f), v;
            for (std::size_t i = 0; i < each; ++i) {
                mesh->boneTransform(c * each + i, v);
                least.min(v), most.max(v);
            }
            const float length = (most - least).length();
            if (length < 1e-4f) continue;// a copy with no fish
            ++drawn;
            const Vector3 middle = (most + least) * 0.5f;
            float off = 1e9f, own = 0.f;
            for (int k = 0; k < school.count(); ++k) {
                if (const float d = school.swimmer(k).position.distanceTo(middle); d < off) off = d, own = school.swimmer(k).length;
            }
            CAPTURE(c, length, own, off);
            CHECK(off < 0.12f * own);
            CHECK(length > 0.85f * own);
            CHECK(length < 1.12f * own);
        }
    }
    CHECK(drawn == school.count());
}

TEST_CASE("On its bones a fish opens its mouth as far as the one made gaping") {

    for (const auto species : kAll) {

        FishParams p;
        p.species = species;
        p.textureSize = 32;
        p.mouth = 1.f;
        const auto gaping = makeFish(p);
        p.rig = true;
        const auto fish = makeFish(p);
        for (std::size_t l = 0; l < fish.levels.size(); ++l) {
            const auto& g = *fish.levels[l];
            const auto position = g.getAttribute<float>("position"), index = g.getAttribute<float>("skinIndex"), weight = g.getAttribute<float>("skinWeight");
            const auto open = gaping.levels[l]->getAttribute<float>("position");
            REQUIRE(index);
            REQUIRE(weight);
            REQUIRE(position->count() == open->count());
            float worst = 0.f, sum = 0.f;
            int wrong = 0;
            for (int i = 0; i < position->count(); ++i) {
                const Vector3 at(position->getX(i), position->getY(i), position->getZ(i));
                Vector3 to;
                float whole = 0.f;
                for (int k = 0; k < 4; ++k) {
                    const float w = weight->array()[4 * i + k];
                    const int b = static_cast<int>(index->array()[4 * i + k]);
                    wrong += b < 0 || b >= FishRig::count || w < -1e-6f;
                    whole += w;
                    const float by = b == FishRig::jaw ? fish.rig.gape : b == FishRig::snout ? FishRig::lift * fish.rig.gape : 0.f;
                    const Vector3 r = fish.rig.rest[static_cast<std::size_t>(b)], d = at - r;
                    to += (r + Vector3(d.x, d.y * std::cos(by) - d.z * std::sin(by), d.y * std::sin(by) + d.z * std::cos(by))) * w;
                }
                sum = std::max(sum, std::abs(whole - 1.f));
                worst = std::max(worst, to.distanceTo(Vector3(open->getX(i), open->getY(i), open->getZ(i))) / fish.length);
            }
            CAPTURE(static_cast<int>(species), l, worst, sum);
            CHECK(wrong == 0);
            CHECK(sum < 1e-5f);
            CHECK(worst < 0.004f);
        }
    }
}
