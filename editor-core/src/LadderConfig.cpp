
#include "threepp/extras/editor/LadderConfig.hpp"

#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/objects/Group.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace threepp;
using namespace threepp::editor;
using industrial::Ladder;

namespace {

    const char* tokenOf(Ladder::Kind kind) {

        switch (kind) {
            case Ladder::Kind::Aluminium: return "aluminium";
            case Ladder::Kind::Timber: return "timber";
            default: return "steel";
        }
    }

    Ladder::Kind toKind(std::string_view text, Ladder::Kind fallback) {

        for (const auto kind : {Ladder::Kind::Steel, Ladder::Kind::Aluminium, Ladder::Kind::Timber}) {
            if (text == tokenOf(kind)) return kind;
        }
        return fallback;
    }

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

std::string LadderConfig::encode() const {

    using codec::number;
    const auto flag = [](bool on) { return on ? "1" : "0"; };
    return std::string("kind=") + tokenOf(kind) + ";height=" + number(height) + ";width=" + number(width) +
           ";pitch=" + number(pitch) + ";lean=" + number(lean) + ";standoff=" + number(standoff) +
           ";rails=" + flag(rails) + ";cage=" + flag(cage) +
           ";color=" + hex(color) + ";painted=" + flag(painted) + ";seed=" + std::to_string(seed) +
           ";colliders=" + flag(colliders) + ";friction=" + number(friction);
}

std::optional<LadderConfig> LadderConfig::decode(const std::string& text) {

    LadderConfig c;
    codec::parsePairs(text, [&](std::string_view key, std::string_view value) {
        if (key == "kind") c.kind = toKind(value, c.kind);
        else if (key == "height") c.height = codec::toFloat(value, c.height);
        else if (key == "width") c.width = codec::toFloat(value, c.width);
        else if (key == "pitch") c.pitch = codec::toFloat(value, c.pitch);
        else if (key == "lean") c.lean = codec::toFloat(value, c.lean);
        else if (key == "standoff") c.standoff = codec::toFloat(value, c.standoff);
        else if (key == "rails") c.rails = codec::toBool(value, c.rails);
        else if (key == "cage") c.cage = codec::toBool(value, c.cage);
        else if (key == "color") c.color = toColor(value, c.color);
        else if (key == "painted") c.painted = codec::toBool(value, c.painted);
        else if (key == "seed") c.seed = codec::toInt(value, c.seed);
        else if (key == "colliders") c.colliders = codec::toBool(value, c.colliders);
        else if (key == "friction") c.friction = codec::toFloat(value, c.friction);
    });
    return c;
}

std::optional<LadderConfig> LadderConfig::read(const Object3D& object) {

    return codec::readEntry<LadderConfig>(object, userDataKey);
}

void LadderConfig::write(Object3D& object) const {

    object.userData[userDataKey] = encode();
}

void LadderConfig::erase(Object3D& object) {

    object.userData.erase(userDataKey);
}

bool LadderConfig::isLadder(const Object3D& object) {

    return codec::hasEntry(object, userDataKey);
}

bool LadderConfig::isDerived(const Object3D& object) {

    return object.userData.contains(derivedKey);
}

Object3D* LadderConfig::derivedGroup(const Object3D& ladder) {

    const auto found = std::find_if(ladder.children.begin(), ladder.children.end(), [](const Object3D* child) { return isDerived(*child); });
    return found == ladder.children.end() ? nullptr : *found;
}

const Object3D* LadderConfig::ladderOf(const Object3D& object) {

    if (isLadder(object)) return &object;
    for (const Object3D* o = &object; o; o = o->parent) {
        if (isDerived(*o)) return o->parent && isLadder(*o->parent) ? o->parent : nullptr;
    }
    return nullptr;
}

std::shared_ptr<Ladder> LadderConfig::build() const {

    Ladder::Params p;
    p.kind = kind;
    // A document can hold any number; these are the inspector's limits.
    p.height = std::clamp(height, 0.6f, 40.f);
    p.width = std::clamp(width, 0.25f, 0.6f);
    p.pitch = std::clamp(pitch, 0.15f, 0.45f);
    p.lean = std::clamp(lean, 0.f, 30.f);
    p.standoff = std::clamp(standoff, 0.f, 1.f);
    p.rails = rails;
    p.cage = cage;
    p.color = color;
    p.painted = painted;
    p.seed = static_cast<std::uint64_t>(std::max(seed, 0));
    return Ladder::create(p);
}

void LadderConfig::syncDerived(Object3D& ladder) const {

    auto* group = derivedGroup(ladder);
    // One generated group, also in a document edited by hand.
    for (auto* child : std::vector(ladder.children)) {
        if (child != group && isDerived(*child)) child->removeFromParent();
    }
    if (!group) {
        auto made = Group::create();
        made->name = "Ladder Parts";
        made->userData[derivedKey] = std::string("1");
        ladder.add(made);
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
