
#include "threepp/extras/fauna/Butterfly.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::fauna;

namespace {

    constexpr float kPi = 3.14159265358979f;

    // Span, beats a second, metres a second, share of gliding; basks, quivers.
    constexpr ButterflyTraits kTraits[]{
            {"peacock", 0.054f, 10.f, 1.5f, 0.30f, true, false},
            {"small tortoiseshell", 0.046f, 11.f, 1.7f, 0.22f, true, false},
            {"red admiral", 0.055f, 9.5f, 2.0f, 0.30f, true, false},
            {"swallowtail", 0.077f, 6.5f, 1.8f, 0.45f, true, true},
            {"brimstone", 0.056f, 10.f, 1.6f, 0.08f, false, false},
            {"large white", 0.057f, 9.5f, 1.3f, 0.05f, true, false},
            {"common blue", 0.033f, 13.f, 1.0f, 0.04f, true, false}};

    constexpr float kTop = 1.45f, kBottom = -0.70f;// of the stroke, over the flat (rad)

}// namespace

const ButterflyTraits& fauna::butterflyTraits(ButterflySpecies species) {

    return kTraits[static_cast<size_t>(species)];
}

ButterflyPose fauna::butterflyBeat(ButterflySpecies, float phase, float glide) {

    const float a = 2.f * kPi * (phase - std::floor(phase));
    const float middle = 0.5f * (kTop + kBottom), swing = 0.5f * (kTop - kBottom);
    ButterflyPose beat;
    beat.raise = middle + swing * std::cos(a);
    // The hind wings follow a little behind the fore.
    beat.hindRaise = middle + 0.95f * swing * std::cos(a - 2.f * kPi * 0.04f);
    // Forward on the way down, back on the way up, the leading edge leading both.
    beat.sweep = 0.10f + 0.22f * std::sin(a);
    beat.hindSweep = 0.06f * std::sin(a);
    beat.twist = 0.35f * std::sin(a);
    beat.legs = 0.f;

    const float held = std::clamp(glide, 0.f, 1.f);
    const auto to = [&](float& value, float still) { value += (still - value) * held; };
    to(beat.raise, 0.28f);
    to(beat.hindRaise, 0.24f);
    to(beat.sweep, 0.12f);
    to(beat.hindSweep, 0.f);
    to(beat.twist, 0.f);
    return beat;
}

struct Butterfly::Impl {

    ButterflySpecies species;
    std::shared_ptr<const ButterflyBody> body;
    std::array<std::shared_ptr<Mesh>, ButterflyBody::count> meshes;

    explicit Impl(ButterflySpecies species): species(species), body(butterflyBody(species)) {}
};

Butterfly::Butterfly(ButterflySpecies species): pimpl_(std::make_unique<Impl>(species)) {

    const auto& body = *pimpl_->body;
    for (int i = 0; i < ButterflyBody::count; ++i) {
        auto mesh = Mesh::create(body.geometry[i], body.material[i]);
        mesh->castShadow = true;
        mesh->receiveShadow = true;
        pimpl_->meshes[i] = mesh;
        add(mesh);
    }
    pose({});
}

Butterfly::~Butterfly() = default;

std::shared_ptr<Butterfly> Butterfly::create(ButterflySpecies species) {

    return std::make_shared<Butterfly>(species);
}

const std::string& Butterfly::type() const {

    static const std::string name = "Butterfly";
    return name;
}

void Butterfly::pose(const ButterflyPose& pose) {

    const auto at = pimpl_->body->place(pose);
    for (int i = 0; i < ButterflyBody::count; ++i) {
        auto& mesh = *pimpl_->meshes[i];
        at[i].decompose(mesh.position, mesh.quaternion, mesh.scale);
    }
}

ButterflySpecies Butterfly::species() const {

    return pimpl_->species;
}

const ButterflyBody& Butterfly::body() const {

    return *pimpl_->body;
}
