
#include "threepp/extras/editor/RockConfig.hpp"

#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <vector>

using namespace threepp;
using namespace threepp::editor;
using terrain::RockShape;
using terrain::Stone;

namespace {

    template<class E>
    struct Token {
        const char* text;
        E value;
    };

    constexpr Token<RockShape> kShapes[]{
            {"boulder", RockShape::Boulder},
            {"block", RockShape::Block},
            {"slab", RockShape::Slab},
            {"cobble", RockShape::Cobble},
            {"outcrop", RockShape::Outcrop}};

    constexpr Token<Stone> kStones[]{
            {"gneiss", Stone::Gneiss},
            {"granite", Stone::Granite},
            {"basalt", Stone::Basalt},
            {"sandstone", Stone::Sandstone}};

    template<class E, std::size_t N>
    E tokenTo(std::string_view text, const Token<E> (&table)[N], E fallback) {

        const auto found = std::ranges::find_if(table, [&](const auto& t) { return text == t.text; });
        return found == std::end(table) ? fallback : found->value;
    }

    template<class E, std::size_t N>
    const char* tokenOf(E value, const Token<E> (&table)[N]) {

        const auto found = std::ranges::find(table, value, &Token<E>::value);
        return found == std::end(table) ? table[0].text : found->text;
    }

}// namespace

std::string RockConfig::encode() const {

    using codec::number;
    const auto flag = [](bool on) { return on ? "1" : "0"; };
    return std::string("shape=") + tokenOf(shape, kShapes) + ";stone=" + tokenOf(stone, kStones) +
           ";seed=" + std::to_string(seed) + ";size=" + number(size) +
           ";wear=" + number(wear) + ";weathering=" + number(weathering) + ";coarseness=" + number(coarseness) +
           ";moss=" + number(moss) + ";lichen=" + number(lichen) + ";textureSize=" + std::to_string(textureSize) +
           ";loose=" + flag(loose) + ";colliders=" + flag(colliders) + ";friction=" + number(friction);
}

std::optional<RockConfig> RockConfig::decode(const std::string& text) {

    RockConfig c;
    codec::parsePairs(text, [&](std::string_view key, std::string_view value) {
        if (key == "shape") c.shape = tokenTo(value, kShapes, c.shape);
        else if (key == "stone") c.stone = tokenTo(value, kStones, c.stone);
        else if (key == "seed") c.seed = codec::toInt(value, c.seed);
        else if (key == "size") c.size = codec::toFloat(value, c.size);
        else if (key == "wear") c.wear = codec::toFloat(value, c.wear);
        else if (key == "weathering") c.weathering = codec::toFloat(value, c.weathering);
        else if (key == "coarseness") c.coarseness = codec::toFloat(value, c.coarseness);
        else if (key == "moss") c.moss = codec::toFloat(value, c.moss);
        else if (key == "lichen") c.lichen = codec::toFloat(value, c.lichen);
        else if (key == "textureSize") c.textureSize = codec::toInt(value, c.textureSize);
        else if (key == "loose") c.loose = codec::toBool(value, c.loose);
        else if (key == "colliders") c.colliders = codec::toBool(value, c.colliders);
        else if (key == "friction") c.friction = codec::toFloat(value, c.friction);
    });
    return c;
}

std::optional<RockConfig> RockConfig::read(const Object3D& object) {

    return codec::readEntry<RockConfig>(object, userDataKey);
}

void RockConfig::write(Object3D& object) const {

    object.userData[userDataKey] = encode();
}

void RockConfig::erase(Object3D& object) {

    object.userData.erase(userDataKey);
}

bool RockConfig::isRock(const Object3D& object) {

    return codec::hasEntry(object, userDataKey);
}

bool RockConfig::isDerived(const Object3D& object) {

    return object.userData.contains(derivedKey);
}

LOD* RockConfig::derived(const Object3D& rock) {

    for (auto* child : rock.children) {
        if (!isDerived(*child)) continue;
        if (auto* lod = child->as<LOD>()) return lod;
    }
    return nullptr;
}

const Object3D* RockConfig::rockOf(const Object3D& object) {

    if (isRock(object)) return &object;
    for (const Object3D* o = &object; o; o = o->parent) {
        if (isDerived(*o)) return o->parent && isRock(*o->parent) ? o->parent : nullptr;
    }
    return nullptr;
}

terrain::RockParams RockConfig::params() const {

    terrain::RockParams p;
    p.shape = shape;
    p.stone = stone;
    p.seed = static_cast<std::uint64_t>(std::max(seed, 0));
    // A document can hold any number; these are the inspector's limits.
    p.size = std::clamp(size, 0.05f, 20.f);
    p.wear = std::clamp(wear, 0.f, 1.f);
    p.weathering = std::clamp(weathering, 0.f, 1.f);
    p.coarseness = std::clamp(coarseness, 0.f, 1.f);
    p.moss = std::clamp(moss, 0.f, 1.f);
    p.lichen = std::clamp(lichen, 0.f, 1.f);
    p.textureSize = std::clamp(textureSize, 64, 4096);
    return p;
}

float RockConfig::density() const {

    return terrain::densityOf(stone);
}

void RockConfig::syncDerived(Object3D& rock) const {

    auto* node = derived(rock);
    // One generated node, also in a document edited by hand.
    for (auto* child : std::vector(rock.children)) {
        if (child != node && isDerived(*child)) child->removeFromParent();
    }
    if (!node) {
        auto made = LOD::create();
        made->name = "Rock Mesh";
        made->userData[derivedKey] = std::string("1");
        rock.add(made);
        node = made.get();
    }
    // The old geometries may be a duplicate's too, so they are let go of and not disposed.
    for (auto* child : std::vector(node->children)) node->remove(*child);

    const auto built = terrain::createRock(params());
    for (const auto& level : std::vector(built->getLevels())) {
        node->addLevel(level.object->shared_from_this(), level.distance, level.hysteresis);
    }
    place(rock);
}

void RockConfig::place(Object3D& rock) const {

    auto* node = derived(rock);
    if (!node) return;
    node->position.y = 0.f;
    if (!loose || node->getLevels().empty()) return;
    const auto geometry = node->getLevels().front().object->geometry();
    if (!geometry) return;
    if (!geometry->boundingBox) geometry->computeBoundingBox();
    node->position.y = -geometry->boundingBox->min().y;
}

RockConfig& RockConfig::dress(terrain::RockLook look) {

    const auto dressed = terrain::RockParams{}.dress(look);
    wear = dressed.wear;
    weathering = dressed.weathering;
    coarseness = dressed.coarseness;
    moss = dressed.moss;
    lichen = dressed.lichen;
    return *this;
}
