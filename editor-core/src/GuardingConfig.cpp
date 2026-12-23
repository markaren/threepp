
#include "threepp/extras/editor/GuardingConfig.hpp"

#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/core/Object3D.hpp"
#include "threepp/objects/Group.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <string_view>
#include <utility>

using namespace threepp;
using namespace threepp::editor;
using industrial::GuardRail;
using industrial::SafetyFence;
using terrain::Fence;

namespace {

    // The orders are those of the enums.
    constexpr std::array<const char*, 3> kInfills{"mesh", "clear", "sheet"};
    constexpr std::array<const char*, 4> kWays{"door", "doubleDoor", "slidingDoor", "gap"};
    constexpr std::array<const char*, 2> kRails{"handrail", "barrier"};
    constexpr std::array<const char*, 6> kStyles{"picket", "board", "ranch", "roundpole", "iron", "chainLink"};
    constexpr std::array<const char*, 3> kTops{"pointed", "round", "flat"};

    template<class Enum, std::size_t N>
    Enum toEnum(std::string_view text, const std::array<const char*, N>& names, Enum fallback) {

        const auto at = std::ranges::find(names, text);
        return at == names.end() ? fallback : static_cast<Enum>(at - names.begin());
    }

    template<class Enum, std::size_t N>
    const char* nameOf(Enum value, const std::array<const char*, N>& names) {

        return names[std::min(static_cast<std::size_t>(value), N - 1)];
    }

    const char* flag(bool on) { return on ? "1" : "0"; }

    // x:z, with commas between the corners.
    std::string encodePath(const std::vector<Vector2>& path) {

        std::string out;
        for (const auto& corner : path) {
            if (!out.empty()) out += ',';
            out += codec::number(corner.x) + ":" + codec::number(corner.y);
        }
        return out;
    }

    // A corner that cannot be read is left out. Fewer than two are no line.
    std::vector<Vector2> decodePath(std::string_view text, const std::vector<Vector2>& fallback, std::size_t most) {

        std::vector<Vector2> out;
        for (const auto item : codec::split(text, ',')) {
            const auto fields = codec::split(item, ':');
            if (fields.size() < 2 || out.size() == most) continue;
            const float x = codec::toFloat(fields[0], NAN), z = codec::toFloat(fields[1], NAN);
            if (std::isfinite(x) && std::isfinite(z)) out.emplace_back(x, z);
        }
        return out.size() < 2 ? fallback : out;
    }

    // What the configs clamp alike.
    template<class Params>
    void bound(Params& p, float farthest) {

        for (auto& corner : p.path) {
            corner.x = std::clamp(corner.x, -farthest, farthest);
            corner.y = std::clamp(corner.y, -farthest, farthest);
        }
        for (auto& o : openingsOf(p)) {
            o.at = std::clamp(o.at, 0.f, 4.f * farthest);
            o.width = std::clamp(o.width, 0.3f, 12.f);
            o.open = std::clamp(o.open, 0.f, 1.f);
        }
    }

    // A line is not divided into more than some thousand parts in all.
    template<class Params>
    void widen(Params& p, float Params::* pitch) {

        float length = 0.f;
        for (std::size_t i = 0; i < p.path.size(); ++i) length += p.path[i].distanceTo(p.path[(i + 1) % p.path.size()]);
        p.*pitch = std::max(p.*pitch, length * 1e-3f);
    }

}// namespace

// ------------------------------------------------------------------ in common

template<class Config, class Generator>
std::optional<Config> GuardingConfig<Config, Generator>::read(const Object3D& object) {

    return codec::readEntry<Config>(object, Config::userDataKey);
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::write(Object3D& object) const {

    object.userData[Config::userDataKey] = static_cast<const Config*>(this)->encode();
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::erase(Object3D& object) {

    object.userData.erase(Config::userDataKey);
}

template<class Config, class Generator>
bool GuardingConfig<Config, Generator>::is(const Object3D& object) {

    return codec::hasEntry(object, Config::userDataKey);
}

template<class Config, class Generator>
Object3D* GuardingConfig<Config, Generator>::derivedGroup(const Object3D& owner) {

    const auto found = std::ranges::find_if(owner.children, [](const Object3D* child) { return child->userData.contains(Config::derivedKey); });
    return found == owner.children.end() ? nullptr : *found;
}

template<class Config, class Generator>
const Object3D* GuardingConfig<Config, Generator>::ownerOf(const Object3D& object) {

    if (is(object)) return &object;
    for (const Object3D* o = &object; o; o = o->parent) {
        if (o->userData.contains(Config::derivedKey)) return o->parent && is(*o->parent) ? o->parent : nullptr;
    }
    return nullptr;
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::syncDerived(Object3D& owner) const {

    auto* group = derivedGroup(owner);
    // One generated group, also in a document edited by hand.
    for (auto* child : std::vector(owner.children)) {
        if (child != group && child->userData.contains(Config::derivedKey)) child->removeFromParent();
    }
    if (!group) {
        auto made = Group::create();
        made->name = "Generated Parts";
        made->userData[Config::derivedKey] = std::string("1");
        owner.add(made);
        group = made.get();
    }
    // Made while the old one is there: they share textures that take longer to make than the rest, and that
    // nothing else may hold.
    const auto built = Generator::create(static_cast<const Config*>(this)->params());
    // The old geometries may be a duplicate's too, so they are let go of and not disposed.
    for (auto* child : std::vector(group->children)) child->removeFromParent();
    for (auto* child : std::vector(built->children)) group->add(child->shared_from_this());
}

template<class Config, class Generator>
auto GuardingConfig<Config, Generator>::built() const -> std::vector<Opening> {

    const auto p = static_cast<const Config*>(this)->params();
    if constexpr (requires { Generator::gates(p); }) return Generator::gates(p);
    else return Generator::openings(p);
}

template<class Config, class Generator>
std::size_t GuardingConfig<Config, Generator>::sideCount() const {

    const std::size_t n = this->path.size();
    return this->closed && n > 2 ? n : std::max<std::size_t>(n, 1) - 1;
}

template<class Config, class Generator>
float GuardingConfig<Config, Generator>::sideLength(std::size_t side) const {

    return side < sideCount() ? this->path[side].distanceTo(this->path[(side + 1) % this->path.size()]) : 0.f;
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::addCorner() {

    auto& path = this->path;
    if (path.size() < 2 || path.size() >= maxCorners) return;
    if (this->closed && path.size() > 2) {
        splitSide(sideCount() - 1);
        return;
    }
    const auto &a = path[path.size() - 2], &b = path.back();
    const float length = std::max(a.distanceTo(b), 1e-3f), by = 2.f;
    path.emplace_back(b.x + (b.y - a.y) / length * by, b.y - (b.x - a.x) / length * by);
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::splitSide(std::size_t side) {

    auto& path = this->path;
    if (side >= sideCount() || path.size() >= maxCorners) return;
    const float half = 0.5f * sideLength(side);
    const auto &a = path[side], &b = path[(side + 1) % path.size()];
    const Vector2 middle(0.5f * (a.x + b.x), 0.5f * (a.y + b.y));
    path.insert(path.begin() + static_cast<std::ptrdiff_t>(side) + 1, middle);
    for (auto& o : openingsOf(*this)) {
        if (o.side == static_cast<int>(side) && o.at > half) {
            ++o.side;
            o.at -= half;
        } else if (o.side > static_cast<int>(side)) {
            ++o.side;
        }
    }
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::removeCorner(std::size_t corner) {

    auto& path = this->path;
    const std::size_t n = path.size();
    if (corner >= n || n < 3) return;
    const bool ring = this->closed;
    const int i = static_cast<int>(corner), count = static_cast<int>(n);
    if (!ring && (corner == 0 || corner + 1 == n)) {
        // the end side goes, and what was in it
        const int gone = corner == 0 ? 0 : count - 2;
        std::erase_if(openingsOf(*this), [&](const Opening& o) { return o.side == gone; });
        if (corner == 0) {
            for (auto& o : openingsOf(*this)) --o.side;
        }
        path.erase(path.begin() + i);
        return;
    }
    // the sides before and after it become one
    const int before = (i + count - 1) % count;
    const float first = sideLength(static_cast<std::size_t>(before)), both = first + sideLength(corner);
    const float now = path[static_cast<std::size_t>(before)].distanceTo(path[(corner + 1) % n]);
    const float share = both > 0.f ? now / both : 0.f;
    for (auto& o : openingsOf(*this)) {
        if (o.side == i) {
            o.side = before;
            o.at = (first + o.at) * share;
        } else if (o.side == before) {
            o.at *= share;
        }
        if (o.side > i) --o.side;
    }
    path.erase(path.begin() + i);
    if (path.size() < 3) this->closed = false;
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::moveCorner(std::size_t corner, const Vector2& to) {

    if (corner >= this->path.size()) return;
    const float was = sideLength(corner);
    this->path[corner].set(std::clamp(to.x, -farthest, farthest), std::clamp(to.y, -farthest, farthest));
    const float longer = sideLength(corner) - was;
    for (auto& o : openingsOf(*this)) {
        if (o.side == static_cast<int>(corner)) o.at += longer;
    }
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::turnRound() {

    const int n = static_cast<int>(this->path.size());
    for (auto& o : openingsOf(*this)) {
        if (o.side < 0 || o.side >= static_cast<int>(sideCount())) continue;
        o.at = sideLength(static_cast<std::size_t>(o.side)) - o.at;
        o.side = (2 * n - 2 - o.side) % n;
        o.flipped = !o.flipped;// hinged on the same post
    }
    std::ranges::reverse(this->path);
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::makeRectangle() {

    auto& path = this->path;
    if (path.empty()) return;
    Vector2 low = path.front(), high = low;
    for (const auto& c : path) {
        low.set(std::min(low.x, c.x), std::min(low.y, c.y));
        high.set(std::max(high.x, c.x), std::max(high.y, c.y));
    }
    if (high.x - low.x < 0.5f) low.x = high.x - 3.f;
    if (high.y - low.y < 0.5f) low.y = high.y - 3.f;
    path = {{low.x, high.y}, {high.x, high.y}, {high.x, low.y}, {low.x, low.y}};
    this->closed = true;
}

template<class Config, class Generator>
std::optional<Vector2> GuardingConfig<Config, Generator>::rectangle() const {

    const auto& p = this->path;
    if (!this->closed || p.size() != 4) return std::nullopt;
    constexpr float same = 1e-3f;
    const auto alike = [](float a, float b) { return std::abs(a - b) < same; };
    const bool alongX = alike(p[0].y, p[1].y) && alike(p[1].x, p[2].x) && alike(p[2].y, p[3].y) && alike(p[3].x, p[0].x);
    const bool alongZ = alike(p[0].x, p[1].x) && alike(p[1].y, p[2].y) && alike(p[2].x, p[3].x) && alike(p[3].y, p[0].y);
    if (!alongX && !alongZ) return std::nullopt;
    const Vector2 size(std::abs(p[2].x - p[0].x), std::abs(p[2].y - p[0].y));
    if (size.x < 0.05f || size.y < 0.05f) return std::nullopt;
    return size;
}

template<class Config, class Generator>
void GuardingConfig<Config, Generator>::resizeRectangle(const Vector2& size) {

    const auto was = rectangle();
    if (!was || size.x < 0.05f || size.y < 0.05f) return;
    std::array<float, 4> lengths{};
    for (std::size_t i = 0; i < 4; ++i) lengths[i] = sideLength(i);
    const Vector2 middle(0.5f * (this->path[0].x + this->path[2].x), 0.5f * (this->path[0].y + this->path[2].y));
    for (auto& c : this->path) {
        c.set(middle.x + (c.x > middle.x ? 0.5f : -0.5f) * size.x, middle.y + (c.y > middle.y ? 0.5f : -0.5f) * size.y);
    }
    for (auto& o : openingsOf(*this)) {
        if (o.side < 0 || o.side > 3) continue;
        const auto side = static_cast<std::size_t>(o.side);
        o.at *= sideLength(side) / lengths[side];
    }
}

template struct threepp::editor::GuardingConfig<SafetyFenceConfig, SafetyFence>;
template struct threepp::editor::GuardingConfig<GuardRailConfig, GuardRail>;
template struct threepp::editor::GuardingConfig<FenceConfig, Fence>;

// --------------------------------------------------------------- safety fence

std::string SafetyFenceConfig::encode() const {

    using codec::number;
    std::string out = "path=" + encodePath(path) + ";closed=" + flag(closed) + ";height=" + number(height) +
                      ";panelWidth=" + number(panelWidth) + ";infill=" + nameOf(infill, kInfills);
    // kind:side:at:width:height:open:flipped, with commas between the openings.
    std::string all;
    for (const auto& o : openings) {
        if (!all.empty()) all += ',';
        all += std::string(nameOf(o.kind, kWays)) + ":" + std::to_string(o.side) + ":" + number(o.at) + ":" + number(o.width) + ":" +
               number(o.height) + ":" + number(o.open) + ":" + flag(o.flipped);
    }
    if (!all.empty()) out += ";openings=" + all;
    return out + ";postColor=" + codec::hex(postColor) + ";panelColor=" + codec::hex(panelColor) + ";sheetColor=" + codec::hex(sheetColor) +
           ";colliders=" + flag(colliders) + ";friction=" + number(friction);
}

std::optional<SafetyFenceConfig> SafetyFenceConfig::decode(const std::string& text) {

    SafetyFenceConfig c;
    codec::parsePairs(text, [&](std::string_view key, std::string_view value) {
        if (key == "path") c.path = decodePath(value, c.path, maxCorners);
        else if (key == "closed") c.closed = codec::toBool(value, c.closed);
        else if (key == "height") c.height = codec::toFloat(value, c.height);
        else if (key == "panelWidth") c.panelWidth = codec::toFloat(value, c.panelWidth);
        else if (key == "infill") c.infill = toEnum(value, kInfills, c.infill);
        else if (key == "postColor") c.postColor = codec::toColor(value, c.postColor);
        else if (key == "panelColor") c.panelColor = codec::toColor(value, c.panelColor);
        else if (key == "sheetColor") c.sheetColor = codec::toColor(value, c.sheetColor);
        else if (key == "colliders") c.colliders = codec::toBool(value, c.colliders);
        else if (key == "friction") c.friction = codec::toFloat(value, c.friction);
        else if (key == "openings") {
            c.openings.clear();
            for (const auto item : codec::split(value, ',')) {
                auto fields = codec::split(item, ':');
                if (fields.size() < 3 || c.openings.size() == maxOpenings) continue;
                fields.resize(7);
                Opening o;
                o.kind = toEnum(fields[0], kWays, o.kind);
                o.side = codec::toInt(fields[1], o.side);
                o.at = codec::toFloat(fields[2], o.at);
                o.width = codec::toFloat(fields[3], o.width);
                o.height = codec::toFloat(fields[4], o.height);
                o.open = codec::toFloat(fields[5], o.open);
                o.flipped = codec::toBool(fields[6], o.flipped);
                c.openings.push_back(o);
            }
        }
    });
    return c;
}

SafetyFenceConfig::Params SafetyFenceConfig::params() const {

    // A document can hold any number; these are the inspector's limits.
    Params p = *this;
    p.height = std::clamp(p.height, 1.f, 4.f);
    p.panelWidth = std::clamp(p.panelWidth, 0.4f, 3.f);
    for (auto& o : p.openings) o.height = std::clamp(o.height, 0.f, 4.f);
    bound(p, farthest);
    widen(p, &Params::panelWidth);
    return p;
}

// ----------------------------------------------------------------------- rail

std::string GuardRailConfig::encode() const {

    using codec::number;
    std::string out = std::string("kind=") + nameOf(kind, kRails) + ";path=" + encodePath(path) + ";closed=" + flag(closed) +
                      ";height=" + number(height) + ";spacing=" + number(spacing) + ";toeBoard=" + flag(toeBoard);
    // side:at:width:gate:open:flipped, with commas between the openings.
    std::string all;
    for (const auto& o : openings) {
        if (!all.empty()) all += ',';
        all += std::to_string(o.side) + ":" + number(o.at) + ":" + number(o.width) + ":" + flag(o.gate) + ":" + number(o.open) + ":" + flag(o.flipped);
    }
    if (!all.empty()) out += ";openings=" + all;
    return out + ";color=" + codec::hex(color) + ";painted=" + flag(painted) + ";colliders=" + flag(colliders) + ";friction=" + number(friction);
}

std::optional<GuardRailConfig> GuardRailConfig::decode(const std::string& text) {

    GuardRailConfig c;
    codec::parsePairs(text, [&](std::string_view key, std::string_view value) {
        if (key == "kind") c.kind = toEnum(value, kRails, c.kind);
        else if (key == "path") c.path = decodePath(value, c.path, maxCorners);
        else if (key == "closed") c.closed = codec::toBool(value, c.closed);
        else if (key == "height") c.height = codec::toFloat(value, c.height);
        else if (key == "spacing") c.spacing = codec::toFloat(value, c.spacing);
        else if (key == "toeBoard") c.toeBoard = codec::toBool(value, c.toeBoard);
        else if (key == "color") c.color = codec::toColor(value, c.color);
        else if (key == "painted") c.painted = codec::toBool(value, c.painted);
        else if (key == "colliders") c.colliders = codec::toBool(value, c.colliders);
        else if (key == "friction") c.friction = codec::toFloat(value, c.friction);
        else if (key == "openings") {
            c.openings.clear();
            for (const auto item : codec::split(value, ',')) {
                auto fields = codec::split(item, ':');
                if (fields.size() < 2 || c.openings.size() == maxOpenings) continue;
                fields.resize(6);
                Opening o;
                o.side = codec::toInt(fields[0], o.side);
                o.at = codec::toFloat(fields[1], o.at);
                o.width = codec::toFloat(fields[2], o.width);
                o.gate = codec::toBool(fields[3], o.gate);
                o.open = codec::toFloat(fields[4], o.open);
                o.flipped = codec::toBool(fields[5], o.flipped);
                c.openings.push_back(o);
            }
        }
    });
    return c;
}

GuardRailConfig::Params GuardRailConfig::params() const {

    // A document can hold any number; these are the inspector's limits.
    Params p = *this;
    p.height = std::clamp(p.height, 0.4f, 1.5f);
    p.spacing = std::clamp(p.spacing, 0.5f, 4.f);
    bound(p, farthest);
    widen(p, &Params::spacing);
    return p;
}

// ---------------------------------------------------------------------- fence

std::string FenceConfig::encode() const {

    using codec::number;
    std::string out = std::string("style=") + nameOf(style, kStyles) + ";path=" + encodePath(path) + ";closed=" + flag(closed) +
                      ";height=" + number(height) + ";postSpacing=" + number(postSpacing) + ";top=" + nameOf(top, kTops);
    // side:at:width:twoLeaves:open:flipped, with commas between the gates.
    std::string all;
    for (const auto& g : gates) {
        if (!all.empty()) all += ',';
        all += std::to_string(g.side) + ":" + number(g.at) + ":" + number(g.width) + ":" + flag(g.twoLeaves) + ":" + number(g.open) + ":" + flag(g.flipped);
    }
    if (!all.empty()) out += ";gates=" + all;
    return out + ";painted=" + flag(painted) + ";color=" + codec::hex(color) + ";weathering=" + number(weathering) + ";seed=" + std::to_string(seed) +
           ";colliders=" + flag(colliders) + ";friction=" + number(friction);
}

std::optional<FenceConfig> FenceConfig::decode(const std::string& text) {

    FenceConfig c;
    codec::parsePairs(text, [&](std::string_view key, std::string_view value) {
        if (key == "style") c.style = toEnum(value, kStyles, c.style);
        else if (key == "path") c.path = decodePath(value, c.path, maxCorners);
        else if (key == "closed") c.closed = codec::toBool(value, c.closed);
        else if (key == "height") c.height = codec::toFloat(value, c.height);
        else if (key == "postSpacing") c.postSpacing = codec::toFloat(value, c.postSpacing);
        else if (key == "top") c.top = toEnum(value, kTops, c.top);
        else if (key == "painted") c.painted = codec::toBool(value, c.painted);
        else if (key == "color") c.color = codec::toColor(value, c.color);
        else if (key == "weathering") c.weathering = codec::toFloat(value, c.weathering);
        else if (key == "seed") std::from_chars(value.data(), value.data() + value.size(), c.seed);
        else if (key == "colliders") c.colliders = codec::toBool(value, c.colliders);
        else if (key == "friction") c.friction = codec::toFloat(value, c.friction);
        else if (key == "gates") {
            c.gates.clear();
            for (const auto item : codec::split(value, ',')) {
                auto fields = codec::split(item, ':');
                if (fields.size() < 2 || c.gates.size() == maxOpenings) continue;
                fields.resize(6);
                Opening g;
                g.side = codec::toInt(fields[0], g.side);
                g.at = codec::toFloat(fields[1], g.at);
                g.width = codec::toFloat(fields[2], g.width);
                g.twoLeaves = codec::toBool(fields[3], g.twoLeaves);
                g.open = codec::toFloat(fields[4], g.open);
                g.flipped = codec::toBool(fields[5], g.flipped);
                c.gates.push_back(g);
            }
        }
    });
    return c;
}

FenceConfig::Params FenceConfig::params() const {

    // A document can hold any number; these are the inspector's limits.
    Params p = *this;
    p.height = std::clamp(p.height, 0.6f, 3.f);
    p.postSpacing = std::clamp(p.postSpacing, 0.6f, 4.f);
    p.weathering = std::clamp(p.weathering, 0.f, 1.f);
    bound(p, farthest);
    // A side is far shorter than the longest, so there is always one left.
    float length = 0.f;
    for (std::size_t i = 1; i < p.path.size() + (p.closed ? 1 : 0); ++i) {
        length += p.path[i - 1].distanceTo(p.path[i % p.path.size()]);
        if (length <= longest) continue;
        p.closed = false;
        p.path.resize(i);
        break;
    }
    return p;
}

void FenceConfig::restyle(Fence::Style to) {

    const auto usual = Params::of(to);
    style = to;
    height = usual.height;
    postSpacing = usual.postSpacing;
    painted = usual.painted;
    color = usual.color;
    weathering = usual.weathering;
}

void FenceConfig::refinish(bool paint) {

    using Style = Fence::Style;
    const bool steel = style == Style::Iron || style == Style::ChainLink;
    painted = paint;
    // The style's own colour, or one of the same material that usually has that finish.
    const auto usual = Params::of(style);
    color = usual.painted == paint ? usual.color : Params::of(steel ? (paint ? Style::Iron : Style::ChainLink) : (paint ? Style::Picket : Style::Ranch)).color;
}
