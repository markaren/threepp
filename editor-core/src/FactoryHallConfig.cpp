
#include "threepp/extras/editor/FactoryHallConfig.hpp"

#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/core/Object3D.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <string_view>
#include <utility>

using namespace threepp;
using namespace threepp::editor;

namespace {

    using Opening = FactoryHallConfig::Opening;
    using Side = industrial::FactoryHall::Side;
    using Lights = FactoryHallConfig::Lights;

    constexpr const char* kLightsName = "FactoryHallLights";

    constexpr std::array<const char*, 3> kKinds{"gate", "door", "window"};
    constexpr std::array<const char*, 4> kSides{"front", "back", "right", "left"};
    constexpr std::array<const char*, 3> kLights{"none", "bounced", "all"};

    template<class Enum, std::size_t N>
    Enum toEnum(std::string_view text, const std::array<const char*, N>& names, Enum fallback) {

        for (std::size_t i = 0; i < N; ++i) {
            if (text == names[i]) return static_cast<Enum>(i);
        }
        return fallback;
    }

    template<class T>
    using Fields = std::initializer_list<std::pair<std::string_view, T*>>;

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

    std::vector<std::string_view> split(std::string_view text, char mark) {

        std::vector<std::string_view> out;
        while (!text.empty()) {
            const auto end = text.find(mark);
            out.push_back(text.substr(0, end));
            if (end == std::string_view::npos) break;
            text.remove_prefix(end + 1);
        }
        return out;
    }

    // kind:side:at:width:height:sill:open, with commas between the openings.
    std::string encodeOpenings(const std::vector<Opening>& openings) {

        std::string out;
        for (const auto& o : openings) {
            if (!out.empty()) out += ',';
            out += kKinds[static_cast<std::size_t>(o.kind)];
            out += std::string(":") + kSides[static_cast<std::size_t>(o.side)];
            for (const float v : {o.at, o.width, o.height, o.sill, o.open}) out += ":" + codec::number(v);
        }
        return out;
    }

    std::vector<Opening> decodeOpenings(std::string_view text) {

        std::vector<Opening> out;
        for (const auto item : split(text, ',')) {
            const auto fields = split(item, ':');
            if (fields.size() < 2 || out.size() == FactoryHallConfig::maxOpenings) continue;
            Opening o;
            o.kind = toEnum(fields[0], kKinds, o.kind);
            o.side = toEnum(fields[1], kSides, o.side);
            std::size_t i = 2;
            for (float* v : {&o.at, &o.width, &o.height, &o.sill, &o.open}) {
                if (i < fields.size()) *v = codec::toFloat(fields[i], *v);
                ++i;
            }
            out.push_back(o);
        }
        return out;
    }

}// namespace

std::string FactoryHallConfig::encode() const {

    using codec::number;
    const auto flag = [](bool on) { return on ? "1" : "0"; };
    std::string out = "bays=" + std::to_string(bays) + ";bayLength=" + number(bayLength) + ";span=" + number(span) +
                      ";clearHeight=" + number(clearHeight) + ";roofPitch=" + number(roofPitch) + ";standard=" + flag(standard);
    if (!openings.empty()) out += ";openings=" + encodeOpenings(openings);
    return out + ";gateWidth=" + number(gateWidth) + ";gateHeight=" + number(gateHeight) + ";gateOpen=" + number(gateOpen) +
           ";docks=" + std::to_string(docks) + ";windows=" + flag(windows) + ";rooflights=" + flag(rooflights) +
           ";lampRows=" + std::to_string(lampRows) + ";lampsPerBay=" + std::to_string(lampsPerBay) +
           ";lampIntensity=" + number(lampIntensity) + ";daylight=" + number(daylight) + ";aisleWidth=" + number(aisleWidth) +
           ";steelColor=" + hex(steelColor) + ";wallColor=" + hex(wallColor) + ";outsideColor=" + hex(outsideColor) +
           ";gateColor=" + hex(gateColor) + ";doorColor=" + hex(doorColor) + ";paintColor=" + hex(paintColor) +
           ";seed=" + std::to_string(seed) + ";lights=" + kLights[static_cast<std::size_t>(lights)] +
           ";colliders=" + flag(colliders) + ";friction=" + number(friction);
}

std::optional<FactoryHallConfig> FactoryHallConfig::decode(const std::string& text) {

    FactoryHallConfig c;
    codec::parsePairs(text, [&](std::string_view key, std::string_view value) {
        for (const auto& [name, field] : Fields<int>{{"bays", &c.bays}, {"docks", &c.docks}, {"lampRows", &c.lampRows}, {"lampsPerBay", &c.lampsPerBay}, {"seed", &c.seed}}) {
            if (key == name) *field = codec::toInt(value, *field);
        }
        for (const auto& [name, field] : Fields<float>{{"bayLength", &c.bayLength}, {"span", &c.span}, {"clearHeight", &c.clearHeight}, {"roofPitch", &c.roofPitch}, {"gateWidth", &c.gateWidth}, {"gateHeight", &c.gateHeight}, {"gateOpen", &c.gateOpen}, {"lampIntensity", &c.lampIntensity}, {"daylight", &c.daylight}, {"aisleWidth", &c.aisleWidth}, {"friction", &c.friction}}) {
            if (key == name) *field = codec::toFloat(value, *field);
        }
        for (const auto& [name, field] : Fields<bool>{{"standard", &c.standard}, {"windows", &c.windows}, {"rooflights", &c.rooflights}, {"colliders", &c.colliders}}) {
            if (key == name) *field = codec::toBool(value, *field);
        }
        for (const auto& [name, field] : Fields<Color>{{"steelColor", &c.steelColor}, {"wallColor", &c.wallColor}, {"outsideColor", &c.outsideColor}, {"gateColor", &c.gateColor}, {"doorColor", &c.doorColor}, {"paintColor", &c.paintColor}}) {
            if (key == name) *field = toColor(value, *field);
        }
        if (key == "openings") c.openings = decodeOpenings(value);
        if (key == "lights") c.lights = toEnum(value, kLights, c.lights);
    });
    return c;
}

std::optional<FactoryHallConfig> FactoryHallConfig::read(const Object3D& object) {

    return codec::readEntry<FactoryHallConfig>(object, userDataKey);
}

void FactoryHallConfig::write(Object3D& object) const {

    object.userData[userDataKey] = encode();
}

void FactoryHallConfig::erase(Object3D& object) {

    object.userData.erase(userDataKey);
}

bool FactoryHallConfig::isHall(const Object3D& object) {

    return codec::hasEntry(object, userDataKey);
}

bool FactoryHallConfig::isDerived(const Object3D& object) {

    return object.userData.contains(derivedKey);
}

Object3D* FactoryHallConfig::derivedGroup(const Object3D& hall) {

    const auto found = std::find_if(hall.children.begin(), hall.children.end(), [](const Object3D* child) { return isDerived(*child); });
    return found == hall.children.end() ? nullptr : *found;
}

const Object3D* FactoryHallConfig::hallOf(const Object3D& object) {

    if (isHall(object)) return &object;
    for (const Object3D* o = &object; o; o = o->parent) {
        if (isDerived(*o)) return o->parent && isHall(*o->parent) ? o->parent : nullptr;
    }
    return nullptr;
}

FactoryHallConfig::Params FactoryHallConfig::params() const {

    Params p;
    // A document can hold any number; these are the inspector's limits.
    p.bays = std::clamp(bays, 1, 30);
    p.bayLength = std::clamp(bayLength, 2.f, 12.f);
    p.span = std::clamp(span, 6.f, 60.f);
    p.clearHeight = std::clamp(clearHeight, 3.f, 20.f);
    p.roofPitch = std::clamp(roofPitch, 0.f, 0.5f);
    p.standard = standard;
    if (!standard) {
        p.openings = openings;
        for (auto& o : p.openings) {
            o.at = std::clamp(o.at, -200.f, 200.f);
            o.width = std::clamp(o.width, 0.4f, 12.f);
            o.height = std::clamp(o.height, 0.3f, 20.f);
            o.sill = std::clamp(o.sill, 0.f, 20.f);
            o.open = std::clamp(o.open, 0.f, 1.f);
        }
    }
    p.gateWidth = std::clamp(gateWidth, 0.f, 12.f);
    p.gateHeight = std::clamp(gateHeight, 1.f, 20.f);
    p.gateOpen = std::clamp(gateOpen, 0.f, 1.f);
    p.docks = std::clamp(docks, 0, 30);
    p.windows = windows;
    p.rooflights = rooflights;
    p.lampRows = std::clamp(lampRows, 0, 12);
    p.lampsPerBay = std::clamp(lampsPerBay, 0, 8);
    p.lampIntensity = std::clamp(lampIntensity, 0.f, 10000.f);
    p.daylight = std::clamp(daylight, 0.f, 10000.f);
    p.aisleWidth = std::clamp(aisleWidth, 0.f, 60.f);
    p.steelColor = steelColor;
    p.wallColor = wallColor;
    p.outsideColor = outsideColor;
    p.gateColor = gateColor;
    p.doorColor = doorColor;
    p.paintColor = paintColor;
    p.seed = static_cast<std::uint64_t>(std::max(seed, 0));
    return p;
}

bool FactoryHallConfig::sameBuilding(const FactoryHallConfig& other) const {

    auto a = params(), b = other.params();
    a.lampIntensity = b.lampIntensity;
    a.daylight = b.daylight;
    return a == b;
}

void FactoryHallConfig::syncDerived(Object3D& hall) const {

    auto* group = derivedGroup(hall);
    // One generated group, also in a document edited by hand.
    for (auto* child : std::vector(hall.children)) {
        if (child != group && isDerived(*child)) child->removeFromParent();
    }
    if (!group) {
        auto made = Group::create();
        made->name = "Hall Parts";
        made->userData[derivedKey] = std::string("1");
        hall.add(made);
        group = made.get();
    }
    // The old geometries may be a duplicate's too, so they are let go of and not disposed.
    for (auto* child : std::vector(group->children)) child->removeFromParent();

    const auto built = industrial::FactoryHall::create(params());
    for (auto* child : std::vector(built->children)) group->add(child->shared_from_this());
    syncLight(hall);
}

void FactoryHallConfig::syncLight(Object3D& hall) const {

    auto* group = derivedGroup(hall);
    if (!group) return;
    const auto p = params();
    for (auto* child : std::vector(group->children)) {
        if (child->name == kLightsName) child->removeFromParent();
        const bool lamps = child->name == "lamps";
        auto* mesh = lamps || child->name == "rooflights" ? child->as<Mesh>() : nullptr;
        const auto material = mesh ? std::dynamic_pointer_cast<MeshStandardMaterial>(mesh->material()) : nullptr;
        const float radiance = lamps ? p.lampIntensity : p.daylight;
        if (!material || material->emissiveIntensity == radiance) continue;
        // The material may be a duplicate's too.
        const auto own = std::dynamic_pointer_cast<MeshStandardMaterial>(material->clone());
        own->emissiveIntensity = radiance;
        mesh->setMaterial(own);
    }
    if (lights == Lights::None) return;
    const auto made = industrial::FactoryHall::createLights(p, lights == Lights::All);
    made->name = kLightsName;
    group->add(made);
}
