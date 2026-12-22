
#include "threepp/extras/editor/PalletRackConfig.hpp"

#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/objects/Group.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    // A colour as the six digits its picker shows.
    std::string hex(const Color& colour) {

        char text[8];
        std::snprintf(text, sizeof(text), "%06x", static_cast<unsigned>(colour.getHex()) & 0xffffffu);
        return text;
    }

    Color toColor(std::string_view text, const Color& fallback) {

        if (text.size() != 6 || text.find_first_not_of("0123456789abcdefABCDEF") != std::string_view::npos) return fallback;
        return Color(static_cast<unsigned>(std::stoul(std::string(text), nullptr, 16)));
    }

}// namespace

std::string PalletRackConfig::encode() const {

    using codec::number;
    const auto flag = [](bool on) { return on ? "1" : "0"; };
    return "bays=" + std::to_string(bays) + ";levels=" + std::to_string(levels) +
           ";bayWidth=" + number(bayWidth) + ";depth=" + number(depth) +
           ";levelHeight=" + number(levelHeight) + ";headroom=" + number(headroom) +
           ";floorPallets=" + flag(floorPallets) + ";guards=" + flag(guards) +
           ";fill=" + number(fill) + ";seed=" + std::to_string(seed) +
           ";uprightColor=" + hex(uprightColor) + ";beamColor=" + hex(beamColor) + ";guardColor=" + hex(guardColor) +
           ";colliders=" + flag(colliders) + ";loosePallets=" + flag(loosePallets) + ";friction=" + number(friction);
}

std::optional<PalletRackConfig> PalletRackConfig::decode(const std::string& text) {

    PalletRackConfig c;
    codec::parsePairs(text, [&](std::string_view key, std::string_view value) {
        if (key == "bays") c.bays = codec::toInt(value, c.bays);
        else if (key == "levels") c.levels = codec::toInt(value, c.levels);
        else if (key == "bayWidth") c.bayWidth = codec::toFloat(value, c.bayWidth);
        else if (key == "depth") c.depth = codec::toFloat(value, c.depth);
        else if (key == "levelHeight") c.levelHeight = codec::toFloat(value, c.levelHeight);
        else if (key == "headroom") c.headroom = codec::toFloat(value, c.headroom);
        else if (key == "floorPallets") c.floorPallets = codec::toBool(value, c.floorPallets);
        else if (key == "guards") c.guards = codec::toBool(value, c.guards);
        else if (key == "fill") c.fill = codec::toFloat(value, c.fill);
        else if (key == "seed") c.seed = codec::toInt(value, c.seed);
        else if (key == "uprightColor") c.uprightColor = toColor(value, c.uprightColor);
        else if (key == "beamColor") c.beamColor = toColor(value, c.beamColor);
        else if (key == "guardColor") c.guardColor = toColor(value, c.guardColor);
        else if (key == "colliders") c.colliders = codec::toBool(value, c.colliders);
        else if (key == "loosePallets") c.loosePallets = codec::toBool(value, c.loosePallets);
        else if (key == "friction") c.friction = codec::toFloat(value, c.friction);
    });
    return c;
}

std::optional<PalletRackConfig> PalletRackConfig::read(const Object3D& object) {

    return codec::readEntry<PalletRackConfig>(object, userDataKey);
}

void PalletRackConfig::write(Object3D& object) const {

    object.userData[userDataKey] = encode();
}

void PalletRackConfig::erase(Object3D& object) {

    object.userData.erase(userDataKey);
}

bool PalletRackConfig::isRack(const Object3D& object) {

    return codec::hasEntry(object, userDataKey);
}

bool PalletRackConfig::isDerived(const Object3D& object) {

    return object.userData.contains(derivedKey);
}

Object3D* PalletRackConfig::derivedGroup(const Object3D& rack) {

    const auto found = std::find_if(rack.children.begin(), rack.children.end(), [](const Object3D* child) { return isDerived(*child); });
    return found == rack.children.end() ? nullptr : *found;
}

const Object3D* PalletRackConfig::rackOf(const Object3D& object) {

    if (isRack(object)) return &object;
    for (const Object3D* o = &object; o; o = o->parent) {
        if (isDerived(*o)) return o->parent && isRack(*o->parent) ? o->parent : nullptr;
    }
    return nullptr;
}

std::shared_ptr<industrial::PalletRack> PalletRackConfig::build() const {

    industrial::PalletRack::Params p;
    // A document can hold any number; these are the inspector's limits.
    p.bays = std::clamp(bays, 1, 60);
    p.levels = std::clamp(levels, 1, 15);
    p.bayWidth = std::clamp(bayWidth, 0.95f, 6.f);
    p.depth = std::clamp(depth, 0.6f, 2.f);
    p.levelHeight = std::clamp(levelHeight, 0.5f, 5.f);
    p.headroom = std::clamp(headroom, 0.05f, 3.f);
    p.floorPallets = floorPallets;
    p.guards = guards;
    p.fill = std::clamp(fill, 0.f, 1.f);
    p.seed = static_cast<std::uint64_t>(std::max(seed, 0));
    p.uprightColor = uprightColor;
    p.beamColor = beamColor;
    p.guardColor = guardColor;
    return industrial::PalletRack::create(p);
}

void PalletRackConfig::syncDerived(Object3D& rack) const {

    auto* group = derivedGroup(rack);
    // One generated group, also in a document edited by hand.
    for (auto* child : std::vector(rack.children)) {
        if (child != group && isDerived(*child)) child->removeFromParent();
    }
    if (!group) {
        auto made = Group::create();
        made->name = "Rack Parts";
        made->userData[derivedKey] = std::string("1");
        rack.add(made);
        group = made.get();
    }
    for (auto* child : std::vector(group->children)) {
        const auto geometry = child->geometry();
        child->removeFromParent();
        if (geometry) geometry->dispose();
    }
    const auto built = build();
    for (auto* child : std::vector(built->children)) group->add(child->shared_from_this());
}
