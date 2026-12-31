// The playground of the character_controller example: stairs, ramps, ledges, tunnels, fences, walls to
// climb and uneven ground, all plain boxes, and two ladders.

#ifndef THREEPP_EXAMPLE_CHARACTER_COURSE_HPP
#define THREEPP_EXAMPLE_CHARACTER_COURSE_HPP

#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/threepp.hpp"

#include <cmath>
#include <random>
#include <utility>
#include <vector>

struct CharacterCourse {
    std::shared_ptr<threepp::Group> scene;
    std::vector<std::shared_ptr<threepp::industrial::Ladder>> ladders;
};

inline CharacterCourse createCharacterCourse() {

    using namespace threepp;

    auto course = Group::create();
    course->name = "Course";

    const auto material = [](unsigned int color) {
        return MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(color).roughness(0.9f));
    };
    const auto floor = material(0x8d949b), wood = material(0xc9b08a), stone = material(0xa7a9ac), dark = material(0x5b6670);
    const auto unit = BoxGeometry::create(1, 1, 1);

    // A box with its middle at (x, z) and its bottom at y.
    const auto box = [&](const std::shared_ptr<Material>& m, float x, float y, float z, float w, float h, float d) {
        auto mesh = Mesh::create(unit, m);
        mesh->position.set(x, y + 0.5f * h, z);
        mesh->scale.set(w, h, d);
        mesh->castShadow = mesh->receiveShadow = true;
        course->add(mesh);
        return mesh;
    };
    // A slab that climbs towards +Z from (x, 0, z) over `run` metres.
    const auto ramp = [&](const std::shared_ptr<Material>& m, float x, float z, float w, float run, float degrees, float direction = 1.f) {
        const float a = degrees * math::DEG2RAD, length = run / std::cos(a), thick = 0.12f;
        auto mesh = Mesh::create(unit, m);
        mesh->scale.set(w, thick, length);
        mesh->rotation.x = -a * direction;
        mesh->position.set(x, 0.5f * run * std::tan(a) - 0.5f * thick / std::cos(a), z + 0.5f * run * direction);
        mesh->castShadow = mesh->receiveShadow = true;
        course->add(mesh);
    };

    box(floor, 0.f, -0.5f, 0.f, 400.f, 0.5f, 400.f);// to the far plane: no edge in sight

    // Stairs up to a landing, and down the other side.
    constexpr int kSteps = 8;
    for (int i = 0; i < kSteps; ++i) {
        const float h = 0.165f * static_cast<float>(i + 1), z = 4.15f + 0.30f * static_cast<float>(i);
        box(wood, 0.f, 0.f, z, 2.4f, h, 0.30f);
        box(wood, 0.f, 0.f, 13.15f - 0.30f * static_cast<float>(i), 2.4f, h, 0.30f);
    }
    box(wood, 0.f, 0.f, 8.65f, 2.4f, 0.165f * kSteps, 4.5f);

    // Steeper ones, two storeys high.
    for (int i = 0; i < 12; ++i) {
        box(stone, 4.f, 0.f, 4.1f + 0.26f * static_cast<float>(i), 2.f, 0.20f * static_cast<float>(i + 1), 0.26f);
    }
    box(stone, 4.f, 0.f, 8.6f, 2.f, 2.4f, 3.f);

    // Ramps: 10, 20 and 30 degrees, and one too steep to climb.
    ramp(dark, -4.f, 4.f, 2.f, 5.f, 10.f);
    ramp(dark, -6.5f, 4.f, 2.f, 4.f, 20.f);
    ramp(dark, -9.f, 4.f, 2.f, 3.4f, 30.f);
    ramp(stone, -11.5f, 4.f, 2.f, 1.7f, 55.f);
    box(dark, -7.75f, 0.f, 10.2f, 9.5f, 0.88f, 2.4f);
    box(dark, -6.5f, 0.f, 8.5f, 2.f, 1.456f, 1.f);
    box(dark, -9.f, 0.f, 8.2f, 2.f, 1.963f, 1.6f);

    // Ledges: a kerb, a bench, a wall to jump on.
    box(stone, 8.f, 0.f, 4.5f, 2.f, 0.20f, 1.2f);
    box(stone, 8.f, 0.f, 6.5f, 2.f, 0.50f, 1.2f);
    box(stone, 8.f, 0.f, 8.5f, 2.f, 0.78f, 1.2f);

    // A bench, for kBenchPlace below.
    box(wood, 2.6f, 0.40f, 0.3f, 0.45f, 0.06f, 1.7f);
    for (const float z : {-0.35f, 0.95f}) box(dark, 2.6f, 0.f, z, 0.36f, 0.40f, 0.08f);

    // A tunnel that has to be crouched through.
    box(wood, 6.35f, 0.f, -5.f, 0.2f, 1.5f, 4.f);
    box(wood, 8.15f, 0.f, -5.f, 0.2f, 1.5f, 4.f);
    box(wood, 7.25f, 1.5f, -5.f, 2.f, 0.15f, 4.f);

    // One to crawl through.
    box(wood, 10.2f, 0.f, -5.f, 0.2f, 0.82f, 3.f);
    box(wood, 11.8f, 0.f, -5.f, 0.2f, 0.82f, 3.f);
    box(wood, 11.f, 0.82f, -5.f, 1.8f, 0.10f, 3.f);

    // Fences to go over with a hand on the top rail.
    for (const auto& [z, height] : {std::pair{-3.6f, 0.95f}, std::pair{-7.2f, 1.15f}}) {
        for (const float y : {0.38f * height, height - 0.09f}) box(wood, 2.2f, y, z, 3.6f, 0.09f, 0.04f);
        for (int i = 0; i < 4; ++i) box(dark, 0.5f + 1.133f * static_cast<float>(i), 0.f, z + 0.05f, 0.09f, height - 0.02f, 0.06f);
    }

    // Blocks to climb onto: as high as the chest, the chin, and an arm stretched up.
    box(stone, 0.8f, 0.f, -12.5f, 2.2f, 1.f, 3.f);
    box(stone, 3.2f, 0.f, -12.5f, 2.2f, 1.5f, 3.f);
    box(stone, 5.6f, 0.f, -12.5f, 2.2f, 2.1f, 3.f);

    // Uneven ground.
    std::mt19937 random(7);
    std::uniform_real_distribution<float> one(0.f, 1.f);
    for (int i = 0; i < 9; ++i) {
        for (int k = 0; k < 9; ++k) {
            auto tile = box(stone, -6.f + 0.55f * static_cast<float>(i), -0.2f, -8.f + 0.55f * static_cast<float>(k),
                            0.55f, 0.22f + 0.20f * one(random), 0.55f);
            tile->rotation.set(0.22f * (one(random) - 0.5f), 0.5f * (one(random) - 0.5f), 0.22f * (one(random) - 0.5f));
        }
    }

    // A platform with a ladder up to it, and a loose one leaning on its side.
    box(stone, -3.f, 0.f, -11.4f, 3.f, 3.f, 3.f);
    industrial::Ladder::Params fixed;
    fixed.height = 3.f;
    fixed.color = 0xe0a818;
    fixed.painted = true;
    auto up = industrial::Ladder::create(fixed);
    up->position.set(-3.6f, 0.f, -9.9f + fixed.standoff);
    const auto loose = industrial::Ladder::Params::leaning(3.2f);
    auto against = industrial::Ladder::create(loose);
    against->position.set(-1.5f + 3.f * std::tan(loose.lean * math::DEG2RAD) + 0.06f, 0.f, -11.4f);
    against->rotation.y = math::PI / 2;
    for (const auto& ladder : {up, against}) course->add(ladder);

    return {course, {up, against}};
}

// Where to stand, and which way to face, to sit down on the bench.
inline const threepp::Vector3 kBenchPlace{2.08f, 0.f, 0.3f};
inline constexpr float kBenchYaw = -threepp::math::PI / 2;

#endif//THREEPP_EXAMPLE_CHARACTER_COURSE_HPP
