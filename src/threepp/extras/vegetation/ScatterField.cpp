#include "threepp/extras/vegetation/ScatterField.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/math/Frustum.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    // A copy goes back to the finer level this much nearer than it left it.
    constexpr float kHysteresis = 0.06f;

    // Places in a tile, rows in a page: what the Vulkan renderer culls at a time. A level has rows to spare that way, for copies
    // that are moved together.
    constexpr std::uint32_t kTile = 64u;
    // Where levels fade, or the distances go by points, a part of that: such a field is of things that stay where they grew,
    // often far apart, and there a tile of 64 is wider than the near levels reach.
    constexpr std::uint32_t kSparseTile = 16u;
    constexpr std::uint32_t kGroup = 4u;// rows in a group (ScatterField::keepGroups)
    constexpr size_t kWide = 64;// tiles that are found to be out of range at once
    constexpr std::uint32_t kNone = ~0u;
    constexpr std::uint32_t kStrays = kNone - 1u;// a page's holder: the copies that have gone far from their tiles

    // What a tile is settled at, besides a level.
    constexpr std::int32_t kNobody = -1;// none of it is drawn
    constexpr std::int32_t kMixed = -2; // its copies are at several levels, or part of the way between two

    // How far `x` is on the way between two distances. In 32nds, so that a camera standing nearly still sends nothing.
    float passed(float from, float to, float x) {
        if (!(to > from)) return x < from ? 0.f : 1.f;
        return static_cast<float>(static_cast<int>(32.f * std::clamp((x - from) / (to - from), 0.f, 1.f) + 0.5f)) / 32.f;
    }

    // Puts places that lie together next to each other: what there is is parted across its longer side, at a whole tile, and
    // each part likewise, down to the single place.
    void sortTogether(const std::vector<Vector3>& foot, std::uint32_t* first, size_t n, size_t tile) {
        if (n < 2) return;
        Vector3 low = foot[first[0]], high = low;
        for (size_t i = 1; i < n; ++i) {
            low.min(foot[first[i]]);
            high.max(foot[first[i]]);
        }
        const bool alongX = high.x - low.x > high.z - low.z;
        const size_t half = n > tile ? (n / tile + 1) / 2 * tile : n / 2;
        std::nth_element(first, first + half, first + n, [&](std::uint32_t a, std::uint32_t b) {
            const float p = alongX ? foot[a].x : foot[a].z, q = alongX ? foot[b].x : foot[b].z;
            return p != q ? p < q : a < b;
        });
        sortTogether(foot, first, half, tile);
        sortTogether(foot, first + half, n - half, tile);
    }

    // A copy that is not drawn: where it stands, and nothing of it. The Vulkan renderer makes no draw for such a row, and as it
    // has not moved, the tree the rays go through is as good as before. (The renderer takes a row for put away under a scale of
    // 1e-8: a copy scaled up by ten or more has to shrink by as much more.)
    Matrix4 away(const Matrix4& at) {
        Matrix4 m = at;
        const float nothing = 1e-9f / std::max(1.f, at.getMaxScaleOnAxis());
        for (const int k : {0, 1, 2, 4, 5, 6, 8, 9, 10}) m.elements[static_cast<size_t>(k)] *= nothing;
        return m;
    }

    Vector3 footOf(const ScatterField::Place& p) { return {p.at.elements[12], p.at.elements[13], p.at.elements[14]}; }

    // The most tiles any one point has within `to` of the farthest place in them, or a few more: over a grid of cells, those that
    // are so near to some point of the cell. No point outside of where the tiles lie has more.
    size_t mostWithin(const std::vector<Vector3>& middle, const std::vector<float>& radius, float to) {
        Vector3 low = middle.front(), high = middle.front();
        for (const Vector3& p : middle) {
            low.min(p);
            high.max(p);
        }
        const float wide = std::max({high.x - low.x, high.z - low.z, 1e-3f});
        if (to >= 1.5f * wide) return middle.size();
        const float cell = std::max(to / 8.f, wide / 256.f);
        const int nx = static_cast<int>((high.x - low.x) / cell) + 1, nz = static_cast<int>((high.z - low.z) / cell) + 1;
        // Of each row of cells: where a tile's reach begins and ends.
        std::vector<int> change(static_cast<size_t>(nx + 1) * nz, 0);
        for (size_t t = 0; t < middle.size(); ++t) {
            const float x = (middle[t].x - low.x) / cell, z = (middle[t].z - low.z) / cell, r = (to + radius[t]) / cell;
            for (int j = std::max(static_cast<int>(z - r), 0); j < nz && static_cast<float>(j) <= z + r; ++j) {
                const float dz = std::max({static_cast<float>(j) - z, z - static_cast<float>(j + 1), 0.f});
                const float across = std::sqrt(std::max(r * r - dz * dz, 0.f));
                const int first = std::max(static_cast<int>(x - across), 0), last = std::min(static_cast<int>(x + across), nx - 1);
                if (first > last) continue;
                ++change[static_cast<size_t>(j) * (nx + 1) + first];
                --change[static_cast<size_t>(j) * (nx + 1) + last + 1];
            }
        }
        int most = 0;
        for (int j = 0; j < nz; ++j) {
            int held = 0;
            for (int i = 0; i < nx; ++i) most = std::max(most, held += change[static_cast<size_t>(j) * (nx + 1) + i]);
        }
        return static_cast<size_t>(most);
    }

}// namespace

ScatterField::ScatterField(const std::vector<Level>& levels, const std::shared_ptr<Material>& material, std::vector<Place> places,
                           float farthest, float thins, std::vector<Vector3> ends, std::vector<Vector3> points)
    : places_(std::move(places)), order_(places_.size()), rank_(places_.size()), on_(places_.size()), isGone_(places_.size(), 0u), how_(places_.size(), 0u),
      farthest_(farthest), thins_(std::clamp(thins, 0.f, farthest)), pointed_(!points.empty()) {

    if (!ends.empty() && ends.size() != places_.size()) throw std::invalid_argument("ScatterField: `ends` must hold one point to a place");
    if (pointed_ && points.size() != places_.size()) throw std::invalid_argument("ScatterField: `points` must hold one point to a place");
    if (places_.empty() || levels.empty()) return;

    held_.resize(levels.size());
    for (size_t l = 0; l < levels.size(); ++l) {
        held_[l].from = std::max(levels[l].from, 0.f);
        held_[l].full = std::max(levels[l].full, held_[l].from);
        if (l + 1 < levels.size()) held_[l].full = std::max(std::min(held_[l].full, levels[l + 1].from), held_[l].from);
        fades_ = fades_ || held_[l].full > held_[l].from;
    }
    fades_ = fades_ || thins_ > 0.f;
    const bool sparse = fades_ || pointed_;
    tile_ = sparse ? kSparseTile : kTile;

    turn_ = static_cast<std::uint32_t>(std::abs(places_.front().at.elements[12]) * 1e5f) ^ static_cast<std::uint32_t>(std::abs(places_.front().at.elements[14]) * 1e6f);
    std::vector<Vector3> feet = std::move(points);
    for (const Place& p : places_) {
        if (!pointed_) feet.push_back(footOf(p));
        largest_ = std::max(largest_, p.at.getMaxScaleOnAxis());
        colored_ = colored_ || !(p.color == Color(1.f, 1.f, 1.f));
    }
    std::iota(order_.begin(), order_.end(), 0u);
    sortTogether(feet, order_.data(), order_.size(), tile_);
    for (size_t i = 0; i < order_.size(); ++i) {
        rank_[order_[i]] = static_cast<std::uint32_t>(i);
        foot_.push_back(feet[order_[i]]);
        if (!ends.empty()) ends_.push_back(ends[order_[i]]);
    }

    for (size_t first = 0; first < order_.size(); first += tile_) {
        const size_t last = std::min<size_t>(first + tile_, order_.size());
        Vector3 low = foot_[first], high = low;
        const auto each = [&](const auto& what) {
            for (size_t i = first; i < last; ++i) {
                what(foot_[i]);
                if (!ends_.empty()) what(ends_[i]);
                if (pointed_) what(footOf(placeOf(i)));
            }
        };
        each([&](const Vector3& p) { low.min(p), high.max(p); });
        const Vector3 middle = (low + high) * 0.5f;
        float radius = 0.f;
        each([&](const Vector3& p) { radius = std::max(radius, middle.distanceTo(p)); });
        middle_.push_back(middle);
        radius_.push_back(radius + 1e-3f);
        reach_ = std::max(reach_, radius_.back());
    }
    for (size_t first = 0; first < middle_.size(); first += kWide) {
        const size_t last = std::min(first + kWide, middle_.size());
        Vector3 low = middle_[first], high = low;
        for (size_t t = first; t < last; ++t) low.min(middle_[t]), high.max(middle_[t]);
        const Vector3 middle = (low + high) * 0.5f;
        float radius = 0.f;
        for (size_t t = first; t < last; ++t) radius = std::max(radius, middle.distanceTo(middle_[t]) + radius_[t]);
        wideMiddle_.push_back(middle);
        wideRadius_.push_back(radius);
    }
    live_.assign(middle_.size(), 0u);
    settled_.assign(middle_.size(), kNobody);
    still_.assign(middle_.size(), kMixed);
    inView_.assign(middle_.size(), 1u);

    pace();

    for (size_t l = 0; l < levels.size(); ++l) {
        // A page for every tile the level can reach into from anywhere.
        const float to = std::min(l + 1 < levels.size() ? held_[l + 1].full : farthest_, farthest_) * (fades_ ? 1.f : 1.f + kHysteresis) + 2.f * ahead_;
        // Of a dense field, for as wide a stretch around as the widest tile and a quarter more: room for copies that are
        // moved together.
        const size_t pages = std::max<size_t>(sparse ? mostWithin(middle_, radius_, to) : mostWithin(middle_, std::vector<float>(middle_.size(), reach_), to + 0.25f * (to + reach_)), 1);
        const size_t rows = std::min(pages * tile_, places_.size());
        const auto draw = [&](const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& own) {
            auto mesh = InstancedMesh::create(geometry, own ? own : material, rows);
            mesh->castShadow = true;
            mesh->receiveShadow = true;
            mesh->frustumCulled = false;// its rows change
            add(mesh);
            return mesh;
        };
        meshes_.push_back(draw(levels[l].geometry, levels[l].material));
        auto& with = with_.emplace_back();
        for (const Part& part : levels[l].with) with.push_back(draw(part.geometry, part.material));
        if (fades_) {
            held_[l].share.assign(rows, 0.f);
            held_[l].coming = std::make_unique<bool[]>(rows);
        }
    }
    lay(false);
    send();
}

// How far the camera may go before the field looks again.
void ScatterField::pace() {

    const float first = held_.front().from > 0.f ? held_.front().from : held_.size() > 1 ? held_[1].from : farthest_ - thins_;
    stride_ = 0.075f * std::min(first, 5.f);
    if (fades_) {
        // A copy has its row a little before it shows and a little after, so the steps may be longer; but it is never to need
        // three rows, and the ones that do not show cost a renderer their triangles.
        stride_ *= 2.f;
        for (size_t l = 1; l + 1 < held_.size(); ++l) stride_ = std::min(stride_, std::max(held_[l + 1].from - held_[l].full, 0.f) / 8.1f);
        ahead_ = 2.f * stride_;
    }
}

void ScatterField::setReach(float share) {

    share = std::min(share, 1.f);
    if (meshes_.empty() || share == share_) return;
    const float times = share / share_;
    share_ = share;
    for (Held& h : held_) h.from *= times, h.full *= times;
    farthest_ *= times;
    thins_ *= times;
    pace();
    eye_.set(1e30f, 0.f, 0.f);// it looks at the next update, wherever that is from
    seen_ = eye_;
}

void ScatterField::keepGroups() {

    groups_ = true;
    if (!compact_) for (size_t l = 0; l < held_.size(); ++l) group(l);
}

// Every row back to where it starts from, with no copy drawn.
void ScatterField::lay(bool compact) {

    compact_ = compact;
    std::fill(on_.begin(), on_.end(), std::array<Spot, 2>{});
    std::fill(live_.begin(), live_.end(), 0u);
    std::fill(settled_.begin(), settled_.end(), kNobody);
    std::fill(still_.begin(), still_.end(), kMixed);
    std::fill(inView_.begin(), inView_.end(), std::uint8_t{1});
    near_.clear();
    seen_.set(1e30f, 0.f, 0.f);
    eye_ = seen_;
    for (size_t l = 0; l < held_.size(); ++l) {
        Held& h = held_[l];
        const auto rows = static_cast<size_t>(meshes_[l]->instanceMatrix()->count());
        const auto pages = static_cast<std::uint32_t>((rows + tile_ - 1) / tile_);
        for (const auto& mesh : with_[l]) mesh->setCount(rows), mesh->visible = true;
        meshes_[l]->setCount(rows);
        meshes_[l]->visible = true;
        h.drawn = 0;
        h.lo = h.movedLo = h.shareLo = rows;
        h.hi = h.movedHi = h.shareHi = 0;
        h.of.clear();
        h.page.assign(middle_.size(), kNone);
        h.holder.assign(pages, kNone);
        h.busy.assign(pages, 0u);
        h.since.assign(pages, 0u);
        h.loose.clear();
        for (std::uint32_t p = 0; p < pages; ++p) give(l, p, p);
        if (fades_) {
            meshes_[l]->setFades(0, rows, h.share.data(), h.coming.get());
            for (const auto& mesh : with_[l]) mesh->setFades(0, rows, h.share.data(), h.coming.get());
        }
    }
}

// A page changes hands: its rows go to where the tile's places are.
void ScatterField::give(size_t level, std::uint32_t page, std::uint32_t tile) {

    Held& h = held_[level];
    if (h.holder[page] != kNone) h.page[h.holder[page]] = kNone;
    h.holder[page] = tile;
    h.page[tile] = page;
    const size_t first = static_cast<size_t>(page) * tile_, last = std::min<size_t>(first + tile_, meshes_[level]->instanceMatrix()->count());
    for (size_t row = first; row < last; ++row) {
        // The last tile may not be full: its last place stands for the ones it lacks.
        const Place& p = placeOf(std::min(static_cast<size_t>(tile) * tile_ + row - first, order_.size() - 1));
        write(level, row, away(p.at));
        color(level, row, p.color);
    }
}

// The page that has been out of use the longest.
std::uint32_t ScatterField::idlePage(const Held& h) {

    std::uint32_t best = kNone;
    for (std::uint32_t p = 0; p < h.busy.size(); ++p) {
        if (h.busy[p] == 0u && (best == kNone || h.since[p] < h.since[best])) best = p;
    }
    return best;
}

// Whether a copy lies too far from its tile to have a page of the level's by it. Where there is one for every tile it has a row
// of its own, wherever it lies; and where its tile has one that is in use, a row there that nothing else can take.
bool ScatterField::astray(const Held& h, size_t place) const {

    const std::uint32_t page = h.page[place / tile_];
    return h.holder.size() < h.page.size() && (page == kNone || h.busy[page] == 0u) && foot_[place].distanceTo(middle_[place / tile_]) > reach_;
}

bool ScatterField::room(int level, size_t place) const {

    const auto l = static_cast<size_t>(level);
    const Held& h = held_[l];
    if (compact_) return h.of.size() < static_cast<size_t>(meshes_[l]->instanceMatrix()->count());
    return (astray(h, place) ? !h.loose.empty() : h.page[place / tile_] != kNone) || idlePage(h) != kNone;
}

const std::vector<ScatterField::Place>& ScatterField::places() const { return places_; }

const std::vector<std::shared_ptr<InstancedMesh>>& ScatterField::meshes() const { return meshes_; }

size_t ScatterField::drawn(size_t level) const { return level < held_.size() ? held_[level].drawn : 0; }

size_t ScatterField::looked() const { return looked_; }

// The row a place has at a level, if any.
ScatterField::Spot* ScatterField::spot(size_t place, int level) {

    for (Spot& s : on_[place]) {
        if (s.level == level) return &s;
    }
    return nullptr;
}

void ScatterField::write(size_t level, size_t row, const Matrix4& at) {

    Held& h = held_[level];
    meshes_[level]->setMatrixAt(row, at);
    h.lo = std::min(h.lo, row);
    h.hi = std::max(h.hi, row + 1);
}

void ScatterField::color(size_t level, size_t row, const Color& color) {

    if (!colored_) return;
    const float rgb[3]{color.r, color.g, color.b};
    meshes_[level]->setColors(row, 1, rgb);
    for (const auto& mesh : with_[level]) mesh->setColors(row, 1, rgb);
}

void ScatterField::show(size_t level, size_t row, float share, bool coming) {

    Held& h = held_[level];
    if (h.share[row] == share && h.coming[row] == coming) return;
    h.share[row] = share;
    h.coming[row] = coming;
    h.shareLo = std::min(h.shareLo, row);
    h.shareHi = std::max(h.shareHi, row + 1);
}

void ScatterField::move(size_t place, const Matrix4& at, bool placed) {

    const std::uint32_t i = rank_[place], tile = i / tile_;
    const Vector3 was = footOf(places_[place]);
    places_[place].at = at;
    largest_ = std::max(largest_, at.getMaxScaleOnAxis());
    foot_[i] = pointed_ ? foot_[i] + footOf(places_[place]) - was : footOf(places_[place]);
    settled_[tile] = still_[tile] = kMixed;
    if (!isGone_[i] && foot_[i].distanceTo(middle_[tile]) > radius_[tile]) {
        isGone_[i] = 1;
        gone_.push_back(i);
    }
    if (!how_[i]) moved_.push_back(i);
    how_[i] = std::max<std::uint8_t>(how_[i], placed ? 2 : 1);
}

void ScatterField::paint(size_t place, const Color& color) {

    places_[place].color = color;
    if (!colored_) {
        colored_ = true;
        traverseType<InstancedMesh>([](InstancedMesh& mesh) {
            const auto rows = static_cast<size_t>(mesh.instanceMatrix()->count());
            mesh.setColors(0, rows, std::vector<float>(3 * rows, 1.f).data());
        });
    }
    const std::uint32_t i = rank_[place];
    for (const Spot& s : on_[i]) {
        if (s.level >= 0) this->color(static_cast<size_t>(s.level), s.row, color);
    }
    if (compact_) return;
    // On the rows that wait for it at the other levels too.
    for (size_t l = 0; l < held_.size(); ++l) {
        const std::uint32_t page = held_[l].page[i / tile_];
        if (page != kNone) this->color(l, static_cast<size_t>(page) * tile_ + i % tile_, color);
    }
}

// The levels a place is to have a row at, seen from here.
ScatterField::Levels ScatterField::levelsAt(size_t place, const Vector3& camera) const {

    const float d = camera.distanceTo(foot_[place]);
    const int last = static_cast<int>(held_.size()) - 1;
    const auto& on = on_[place];
    if (!fades_) {
        const int was = on[0].level;
        int now = last;
        while (now > 0 && d < held_[static_cast<size_t>(now)].from * (was >= 0 && was < now ? 1.f + kHysteresis : 1.f)) --now;
        return {d < held_.front().from || d > farthest_ * (was < 0 ? 1.f : 1.f + kHysteresis) ? -1 : now, -1};
    }
    const float end = ends_.empty() ? d : camera.distanceTo(ends_[place]);
    Levels out{-1, -1};
    size_t n = 0;
    for (int l = 0; l <= last && n < out.size(); ++l) {
        const Held& h = held_[static_cast<size_t>(l)];
        const float more = (on[0].level == l || on[1].level == l ? 2.f : 1.f) * ahead_;// one that has a row there keeps it longer
        const bool come = h.from <= 0.f || d > h.from - more;
        const bool left = l < last ? d >= held_[static_cast<size_t>(l) + 1].full + more : end >= farthest_ + more;
        if (come && !left) out[n++] = l;
    }
    return out;
}

// The one level every place of a tile is drawn at from here, with `more` metres to spare to where any other shows; kNobody if none
// is; or kMixed. With 2 * ahead_ no other has a row there, whichever had before, nor until the camera has gone ahead_.
int ScatterField::levelOfAll(size_t tile, const Vector3& camera, float more) const {

    const float d = camera.distanceTo(middle_[tile]), nearest = d - radius_[tile], farthest = d + radius_[tile];
    const float wider = fades_ ? 1.f : 1.f + kHysteresis;
    if (nearest > farthest_ * wider + more || farthest < held_.front().from - more) return kNobody;
    for (size_t l = 0; l < held_.size(); ++l) {
        const bool here = held_[l].full <= 0.f || nearest > held_[l].full * wider + more;
        const float until = l + 1 < held_.size() ? held_[l + 1].from : farthest_ - thins_;
        if (here && farthest < until - more) return static_cast<int>(l);
    }
    return kMixed;
}

bool ScatterField::visible(const Vector3& at, float radius, const Frustum* view) const {

    return !view || view->intersectsSphere(Sphere(at, radius + tall_ * largest_));
}

// The tiles from which anything may be drawn until it looks again, and those that still have a row.
void ScatterField::findNear(const Vector3& camera) {

    const float to = farthest_ * (fades_ ? 1.f : 1.f + kHysteresis) + 3.f * ahead_;
    const auto inRange = [&](size_t tile) { return camera.distanceTo(middle_[tile]) <= to + radius_[tile]; };
    std::vector<std::uint32_t> before;
    before.swap(near_);
    for (size_t w = 0; w < wideMiddle_.size(); ++w) {
        ++looked_;
        if (camera.distanceTo(wideMiddle_[w]) > to + wideRadius_[w]) continue;
        const size_t last = std::min((w + 1) * kWide, middle_.size());
        for (size_t t = w * kWide; t < last; ++t) {
            ++looked_;
            if (inRange(t)) near_.push_back(static_cast<std::uint32_t>(t));
        }
    }
    for (const std::uint32_t t : before) {
        if (live_[t] > 0u && !inRange(t)) near_.push_back(t);
    }
}

// How much of a copy each of its rows draws.
void ScatterField::fade(size_t place, const Vector3& camera) {

    ++looked_;
    const auto& on = on_[place];
    if (on[0].level < 0 && on[1].level < 0) return;
    const float d = camera.distanceTo(foot_[place]);
    for (const Spot& s : on) {
        if (s.level < 0) continue;
        const auto l = static_cast<size_t>(s.level);
        const Held& h = held_[l];
        const bool last = l + 1 == held_.size();
        const float end = last && !ends_.empty() ? camera.distanceTo(ends_[place]) : d;
        const float from = last ? farthest_ - thins_ : held_[l + 1].from, to = last ? farthest_ : held_[l + 1].full;
        // One that found no room where it belongs is drawn whole where it is.
        const bool lost = d < h.from - 4.f * ahead_ || end > to + 4.f * ahead_;
        const bool coming = !lost && d < h.full;
        show(l, s.row, coming ? passed(h.from, h.full, d) : lost || end <= from ? 1.f : 1.f - passed(from, to, end), coming);
    }
}

void ScatterField::leave(size_t place, Spot& spot) {

    const auto level = static_cast<size_t>(spot.level);
    const std::uint32_t row = spot.row;
    Held& h = held_[level];
    spot.level = -1;
    --live_[place / tile_];
    --h.drawn;
    if (!compact_) {
        write(level, row, away(placeOf(place).at));
        const std::uint32_t page = row / tile_;
        const bool strays = h.holder[page] == kStrays;
        if (strays) h.loose.push_back(row);
        if (--h.busy[page] == 0u) {
            h.since[page] = ++clock_;
            if (strays) {// for any tile again
                std::erase_if(h.loose, [&](std::uint32_t r) { return r / tile_ == page; });
                h.holder[page] = kNone;
            }
        }
        return;
    }
    // The last row in use moves into the one it leaves.
    const std::uint32_t other = h.of.back();
    h.of.pop_back();
    if (other == place) return;
    h.of[row] = other;
    this->spot(other, static_cast<int>(level))->row = row;
    write(level, row, placeOf(other).at);
    color(level, row, placeOf(other).color);
    if (fades_) show(level, row, h.share[h.of.size()], h.coming[h.of.size()]);
}

void ScatterField::enter(size_t place, int level) {

    // Copies that have gathered in one spot can be more than a level has room for: such a one is drawn at the next with room.
    const int levels = static_cast<int>(held_.size()), wanted = level;
    const auto takes = [&](int l) { return room(l, place) && !spot(place, l); };
    for (int off = 1; !takes(level) && off < levels; ++off) {
        if (wanted + off < levels) level = wanted + off;
        if (!takes(level) && wanted - off >= 0) level = wanted - off;
    }
    if (!takes(level)) return;
    const auto l = static_cast<size_t>(level);
    Held& h = held_[l];
    Spot& at = *spot(place, -1);
    if (compact_) {
        at.row = static_cast<std::uint32_t>(h.of.size());
        h.of.push_back(static_cast<std::uint32_t>(place));
        color(l, at.row, placeOf(place).color);
    } else if (astray(h, place)) {
        if (h.loose.empty()) {
            const std::uint32_t page = idlePage(h);
            if (h.holder[page] != kNone) h.page[h.holder[page]] = kNone;
            h.holder[page] = kStrays;
            for (std::uint32_t row = std::min<std::uint32_t>((page + 1) * tile_, static_cast<std::uint32_t>(meshes_[l]->instanceMatrix()->count())); row > page * tile_;) h.loose.push_back(--row);
        }
        at.row = h.loose.back();
        h.loose.pop_back();
        ++h.busy[at.row / tile_];
        color(l, at.row, placeOf(place).color);
    } else {
        const std::uint32_t tile = place / tile_;
        if (h.page[tile] == kNone) give(l, idlePage(h), tile);
        ++h.busy[h.page[tile]];
        at.row = h.page[tile] * tile_ + place % tile_;
    }
    ++h.drawn;
    ++live_[place / tile_];
    at.level = level;
    write(l, at.row, placeOf(place).at);
}

void ScatterField::update(const Vector3& camera, bool compact, const Frustum* view) {

    looked_ = 0;
    if (meshes_.empty()) return;
    if (!compact) view = nullptr;
    if (compact != compact_) lay(compact);
    const bool went = !(camera == eye_), turns = view || viewed_;
    if (!went && !turns && moved_.empty()) return;
    const bool looks = went && camera.distanceTo(seen_) >= step_;
    eye_ = camera;
    viewed_ = view != nullptr;
    if (view && tall_ == 0.f) {
        traverseType<InstancedMesh>([&](InstancedMesh& mesh) {
            const auto& g = mesh.geometry();
            if (!g->boundingSphere) g->computeBoundingSphere();
            tall_ = std::max(tall_, g->boundingSphere->center.length() + g->boundingSphere->radius);
        });
    }
    if (looks) {
        seen_ = camera;
        // A twentieth of the way to the first change, more or less for each field: a mesh whose rows change hands costs a renderer
        // the same for one row as for all, and a wood has a hundred such fields, which are not all to change on one frame.
        turn_ = turn_ * 1664525u + 1013904223u;
        step_ = stride_ * (1.f + 2.f * static_cast<float>(turn_ >> 8) / 16777216.f) / 3.f;
        findNear(camera);
    }

    struct Change {
        std::uint32_t place;
        Levels to;
    };
    std::vector<Change> changes;
    const auto look = [&](std::uint32_t place, bool shown) {
        ++looked_;
        const Levels to = shown ? levelsAt(place, camera) : Levels{-1, -1};
        const int a = on_[place][0].level, b = on_[place][1].level;
        if ((to[0] != a || to[1] != b) && (to[0] != b || to[1] != a)) changes.push_back({place, to});
    };
    // The tiles that are gone into, each with the level all of it will be at.
    std::vector<std::pair<std::uint32_t, std::int32_t>> open;
    const auto inside = [&](std::uint32_t tile, const auto& what) {
        const size_t last = std::min<size_t>((static_cast<size_t>(tile) + 1) * tile_, order_.size());
        for (size_t i = static_cast<size_t>(tile) * tile_; i < last; ++i) {
            if (!isGone_[i]) what(static_cast<std::uint32_t>(i));
        }
    };
    for (const std::uint32_t t : near_) {
        ++looked_;
        const bool shown = visible(middle_[t], radius_[t], view), turned = shown != (inView_[t] != 0);
        inView_[t] = shown;
        if (!looks && !turned) {
            if (!fades_ || !went || !shown || settled_[t] != kMixed) continue;
            // Between two bands, and so the last time too.
            if (still_[t] != kMixed && still_[t] == levelOfAll(t, camera, 0.f)) continue;
            open.emplace_back(t, kMixed);
            continue;
        }
        const std::int32_t now = shown ? levelOfAll(t, camera, 2.f * ahead_) : kNobody;
        if (now != kMixed && now == settled_[t]) continue;
        settled_[t] = kMixed;
        open.emplace_back(t, now);
        inside(t, [&](std::uint32_t place) { look(place, shown); });
    }
    if (looks || turns) {
        for (const std::uint32_t place : gone_) look(place, visible(foot_[place], 0.f, view));
    }

    // All that leave their level first, so that no level holds more than it has room for.
    const auto stays = [](const Levels& to, int level) { return level < 0 || to[0] == level || to[1] == level; };
    for (const Change& c : changes) {
        for (Spot& s : on_[c.place]) {
            if (!stays(c.to, s.level)) leave(c.place, s);
        }
    }
    const auto come = [&](std::uint32_t place, const Levels& to) {
        for (const int l : to) {
            if (l >= 0 && !spot(place, l)) enter(place, l);
        }
    };
    for (const Change& c : changes) come(c.place, c.to);

    for (const std::uint32_t i : moved_) {
        ++looked_;
        const std::uint32_t t = i / tile_;
        const bool shown = isGone_[i] ? visible(foot_[i], 0.f, view) : visible(middle_[t], radius_[t], view);
        const Levels to = shown ? levelsAt(i, camera) : Levels{-1, -1};
        for (Spot& s : on_[i]) {
            if (s.level < 0) continue;
            if (!stays(to, s.level)) {
                leave(i, s);
                continue;
            }
            Held& h = held_[static_cast<size_t>(s.level)];
            const size_t row = s.row;
            meshes_[static_cast<size_t>(s.level)]->setMatrixAt(row, placeOf(i).at);
            if (how_[i] == 2) {
                h.lo = std::min(h.lo, row);
                h.hi = std::max(h.hi, row + 1);
            } else {
                h.movedLo = std::min(h.movedLo, row);
                h.movedHi = std::max(h.movedHi, row + 1);
            }
        }
        come(i, to);
        how_[i] = 0;
    }

    if (fades_) {
        for (const auto& [t, now] : open) {
            inside(t, [&](std::uint32_t place) { fade(place, camera); });
            still_[t] = levelOfAll(t, camera, 0.f);
        }
        for (const std::uint32_t place : gone_) fade(place, camera);
        for (const std::uint32_t place : moved_) fade(place, camera);
    }
    moved_.clear();
    for (const auto& [t, now] : open) {
        if (now == kMixed) continue;
        bool all = true;
        inside(t, [&, level = now](std::uint32_t place) {
            const int a = on_[place][0].level, b = on_[place][1].level;
            all = all && std::max(a, b) == level && std::min(a, b) == -1;
        });
        if (all) settled_[t] = now;
    }

    send();
}

// What has been written goes to the renderers, and to the other parts of each level.
void ScatterField::send() {

    for (size_t l = 0; l < held_.size(); ++l) {
        Held& h = held_[l];
        const bool changed = h.lo < h.hi || h.movedLo < h.movedHi;
        const auto rows = [&](size_t lo, size_t hi, bool placed) {
            if (lo >= hi) return;
            meshes_[l]->markMatrixRows(lo, hi - lo, placed);
            for (const auto& mesh : with_[l]) mesh->setMatrices(lo, hi - lo, meshes_[l]->instanceMatrix()->array().data() + 16 * lo, placed);
        };
        rows(h.lo, h.hi, true);
        rows(h.movedLo, h.movedHi, false);
        if (h.shareLo < h.shareHi) {
            meshes_[l]->setFades(h.shareLo, h.shareHi - h.shareLo, h.share.data() + h.shareLo, h.coming.get() + h.shareLo);
            for (const auto& mesh : with_[l]) mesh->setFades(h.shareLo, h.shareHi - h.shareLo, h.share.data() + h.shareLo, h.coming.get() + h.shareLo);
        }
        h.lo = h.movedLo = h.shareLo = meshes_[l]->instanceMatrix()->count();
        h.hi = h.movedHi = h.shareHi = 0;
        if (compact_) {
            meshes_[l]->setCount(h.drawn);
            meshes_[l]->visible = h.drawn > 0;
            for (const auto& mesh : with_[l]) mesh->setCount(h.drawn), mesh->visible = h.drawn > 0;
            meshes_[l]->rowGroups.reset();
            for (const auto& mesh : with_[l]) mesh->rowGroups.reset();
        } else if (groups_ && changed) {
            group(l);
        }
    }
}

// The rows of a level that are in use, a few to a group: by fours along each page, where they lie together, and by what is
// between them that is not in use.
void ScatterField::group(size_t level) {

    Held& h = held_[level];
    if (h.reach.radius < 0.f) {
        const auto take = [&](const InstancedMesh& mesh) {
            const auto g = mesh.geometry();
            if (!g->boundingSphere) g->computeBoundingSphere();
            h.reach.union_(*g->boundingSphere);
        };
        take(*meshes_[level]);
        for (const auto& mesh : with_[level]) take(*mesh);
    }
    std::vector<InstancedMesh::RowGroup> groups;
    const auto put = [&](std::uint32_t row, std::uint32_t place) {
        Sphere s = h.reach;
        s.applyMatrix4(placeOf(place).at);
        if (groups.empty() || groups.back().first + groups.back().count != row || row % kGroup == 0u) groups.push_back({row, 0u, Sphere().makeEmpty()});
        ++groups.back().count;
        groups.back().sphere.union_(s);
    };
    for (std::uint32_t page = 0; page < h.holder.size(); ++page) {
        if (h.busy[page] == 0u || h.holder[page] == kStrays) continue;
        const std::uint32_t first = h.holder[page] * tile_;
        for (std::uint32_t k = 0; k < tile_ && first + k < on_.size(); ++k) {
            const Spot* s = spot(first + k, static_cast<int>(level));
            if (s && s->row == page * tile_ + k) put(s->row, first + k);
        }
    }
    for (const std::uint32_t place : gone_) {
        const Spot* s = spot(place, static_cast<int>(level));
        if (s && h.holder[s->row / tile_] == kStrays) put(s->row, place);
    }
    for (const auto& mesh : with_[level]) mesh->rowGroups = groups;
    meshes_[level]->rowGroups = std::move(groups);
}
