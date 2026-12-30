#include "threepp/extras/vegetation/ScatterField.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    // A copy goes back to the finer level this much nearer than it left it.
    constexpr float kHysteresis = 0.06f;

    // Places in a tile, rows in a page: what the Vulkan renderer culls at a time.
    constexpr std::uint32_t kTile = 64u;
    constexpr std::uint32_t kNone = ~0u;
    constexpr std::uint32_t kStrays = kNone - 1u;// a page's holder: the copies that have gone far from their tiles

    // Puts places that lie together next to each other: what there is is parted across its longer side, at a whole tile, and
    // each part likewise, down to the single place.
    void sortTogether(const std::vector<Vector3>& foot, std::uint32_t* first, size_t n) {
        if (n < 2) return;
        Vector3 low = foot[first[0]], high = low;
        for (size_t i = 1; i < n; ++i) {
            low.min(foot[first[i]]);
            high.max(foot[first[i]]);
        }
        const bool alongX = high.x - low.x > high.z - low.z;
        const size_t half = n > kTile ? (n / kTile + 1) / 2 * kTile : n / 2;
        std::nth_element(first, first + half, first + n, [&](std::uint32_t a, std::uint32_t b) {
            const float p = alongX ? foot[a].x : foot[a].z, q = alongX ? foot[b].x : foot[b].z;
            return p != q ? p < q : a < b;
        });
        sortTogether(foot, first, half);
        sortTogether(foot, first + half, n - half);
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

    // The most of the places any circle of this radius holds, or a few more: over a grid of cells, those the circle can reach
    // from the cell its middle is in.
    size_t mostWithin(const std::vector<Vector3>& foot, float radius) {
        Vector3 low = foot.front(), high = foot.front();
        for (const Vector3& p : foot) {
            low.min(p);
            high.max(p);
        }
        const float wide = std::max({high.x - low.x, high.z - low.z, 1e-3f});
        if (radius >= 1.5f * wide) return foot.size();
        const float cell = std::max(radius / 6.f, wide / 256.f);
        const int nx = static_cast<int>((high.x - low.x) / cell) + 1, nz = static_cast<int>((high.z - low.z) / cell) + 1, k = static_cast<int>(std::ceil(radius / cell)) + 1;
        std::vector<std::uint32_t> held(static_cast<size_t>(nx) * nz, 0u);
        for (const Vector3& p : foot) {
            const int i = std::min(static_cast<int>((p.x - low.x) / cell), nx - 1), j = std::min(static_cast<int>((p.z - low.z) / cell), nz - 1);
            ++held[static_cast<size_t>(j) * nx + i];
        }
        size_t most = 0;
        for (int cj = -k; cj < nz + k; ++cj) {
            for (int ci = -k; ci < nx + k; ++ci) {
                size_t sum = 0;
                for (int j = std::max(cj - k, 0); j <= std::min(cj + k, nz - 1); ++j) {
                    // How far the row reaches to either side.
                    const float dz = static_cast<float>(std::max(std::abs(j - cj) - 1, 0)) * cell;
                    if (dz > radius) continue;
                    const int across = std::min(k, static_cast<int>(std::ceil(std::sqrt(radius * radius - dz * dz) / cell)) + 1);
                    for (int i = std::max(ci - across, 0); i <= std::min(ci + across, nx - 1); ++i) sum += held[static_cast<size_t>(j) * nx + i];
                }
                most = std::max(most, sum);
            }
        }
        return std::min(most, foot.size());
    }

}// namespace

ScatterField::ScatterField(const std::vector<Level>& levels, const std::shared_ptr<Material>& material, std::vector<Place> places, float farthest)
    : places_(std::move(places)), level_(places_.size(), -1), row_(places_.size(), 0u), how_(places_.size(), 0u), farthest_(farthest) {

    if (places_.empty() || levels.empty()) return;
    turn_ = static_cast<std::uint32_t>(std::abs(places_.front().at.elements[12]) * 1e5f) ^ static_cast<std::uint32_t>(std::abs(places_.front().at.elements[14]) * 1e6f);
    for (const Place& p : places_) foot_.emplace_back(p.at.elements[12], p.at.elements[13], p.at.elements[14]);
    order_.resize(places_.size());
    std::iota(order_.begin(), order_.end(), 0u);
    sortTogether(foot_, order_.data(), order_.size());
    rank_.resize(places_.size());
    for (size_t i = 0; i < order_.size(); ++i) rank_[order_[i]] = static_cast<std::uint32_t>(i);
    for (size_t first = 0; first < order_.size(); first += kTile) {
        const size_t last = std::min<size_t>(first + kTile, order_.size());
        Vector3 low = foot_[order_[first]], high = low;
        for (size_t i = first; i < last; ++i) {
            low.min(foot_[order_[i]]);
            high.max(foot_[order_[i]]);
        }
        middle_.push_back((low + high) * 0.5f);
        reach_ = std::max(reach_, 0.5f * low.distanceTo(high));
    }
    for (size_t l = 0; l < levels.size(); ++l) {
        // A page for every tile the level can reach into from anywhere.
        const float to = std::min(l + 1 < levels.size() ? levels[l + 1].from : farthest, farthest) * (1.f + kHysteresis);
        const size_t pages = std::max<size_t>(mostWithin(middle_, to + reach_), 1);
        auto mesh = InstancedMesh::create(levels[l].geometry, material, std::min(pages * kTile, places_.size()));
        mesh->castShadow = true;
        mesh->receiveShadow = true;
        mesh->frustumCulled = false;// its rows change
        add(mesh);
        meshes_.push_back(mesh);
        held_.emplace_back().from = l == 0 ? 0.f : levels[l].from;
    }
    lay(false);
}

// Every row back to where it starts from, with no copy drawn.
void ScatterField::lay(bool compact) {

    compact_ = compact;
    std::fill(level_.begin(), level_.end(), -1);
    seen_.set(1e30f, 0.f, 0.f);
    for (size_t l = 0; l < held_.size(); ++l) {
        Held& h = held_[l];
        const auto rows = static_cast<size_t>(meshes_[l]->instanceMatrix()->count());
        const auto pages = static_cast<std::uint32_t>((rows + kTile - 1) / kTile);
        meshes_[l]->setCount(rows);
        meshes_[l]->visible = true;
        h.drawn = 0;
        h.lo = h.movedLo = rows;
        h.hi = h.movedHi = 0;
        h.of.clear();
        h.page.assign((places_.size() + kTile - 1) / kTile, kNone);
        h.holder.assign(pages, kNone);
        h.busy.assign(pages, 0u);
        h.since.assign(pages, 0u);
        h.loose.clear();
        for (std::uint32_t p = 0; p < pages; ++p) give(l, p, p);
    }
}

// A page changes hands: its rows go to where the tile's places are.
void ScatterField::give(size_t level, std::uint32_t page, std::uint32_t tile) {

    Held& h = held_[level];
    if (h.holder[page] != kNone) h.page[h.holder[page]] = kNone;
    h.holder[page] = tile;
    h.page[tile] = page;
    const size_t first = static_cast<size_t>(page) * kTile, last = std::min<size_t>(first + kTile, meshes_[level]->instanceMatrix()->count());
    for (size_t row = first; row < last; ++row) {
        // The last tile may not be full: its last place stands for the ones it lacks.
        const Place& p = places_[order_[std::min(static_cast<size_t>(tile) * kTile + row - first, order_.size() - 1)]];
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

    const std::uint32_t tile = rank_[place] / kTile, page = h.page[tile];
    return h.holder.size() < h.page.size() && (page == kNone || h.busy[page] == 0u) && foot_[place].distanceTo(middle_[tile]) > reach_ + 1e-3f;
}

bool ScatterField::room(int level, size_t place) const {

    const auto l = static_cast<size_t>(level);
    const Held& h = held_[l];
    if (compact_) return h.of.size() < static_cast<size_t>(meshes_[l]->instanceMatrix()->count());
    return (astray(h, place) ? !h.loose.empty() : h.page[rank_[place] / kTile] != kNone) || idlePage(h) != kNone;
}

const std::vector<ScatterField::Place>& ScatterField::places() const { return places_; }

const std::vector<std::shared_ptr<InstancedMesh>>& ScatterField::meshes() const { return meshes_; }

size_t ScatterField::drawn(size_t level) const { return level < held_.size() ? held_[level].drawn : 0; }

void ScatterField::write(size_t level, size_t row, const Matrix4& at) {

    Held& h = held_[level];
    meshes_[level]->setMatrixAt(row, at);
    h.lo = std::min(h.lo, row);
    h.hi = std::max(h.hi, row + 1);
}

void ScatterField::color(size_t level, size_t row, const Color& color) {

    const float rgb[3]{color.r, color.g, color.b};
    meshes_[level]->setColors(row, 1, rgb);
}

void ScatterField::move(size_t place, const Matrix4& at, bool placed) {

    places_[place].at = at;
    foot_[place].set(at.elements[12], at.elements[13], at.elements[14]);
    if (!how_[place]) moved_.push_back(static_cast<std::uint32_t>(place));
    how_[place] = std::max<std::uint8_t>(how_[place], placed ? 2 : 1);
}

void ScatterField::paint(size_t place, const Color& color) {

    places_[place].color = color;
    if (compact_) {
        if (level_[place] >= 0) this->color(static_cast<size_t>(level_[place]), row_[place], color);
        return;
    }
    if (level_[place] >= 0) this->color(static_cast<size_t>(level_[place]), row_[place], color);
    // On the rows that wait for it at the other levels too.
    for (size_t l = 0; l < held_.size(); ++l) {
        const std::uint32_t page = held_[l].page[rank_[place] / kTile];
        if (page != kNone) this->color(l, static_cast<size_t>(page) * kTile + rank_[place] % kTile, color);
    }
}

int ScatterField::levelAt(size_t place, const Vector3& camera) const {

    const float d = camera.distanceTo(foot_[place]);
    const int was = level_[place];
    int now = static_cast<int>(held_.size()) - 1;
    while (now > 0 && d < held_[static_cast<size_t>(now)].from * (was >= 0 && was < now ? 1.f + kHysteresis : 1.f)) --now;
    return d > farthest_ * (was < 0 ? 1.f : 1.f + kHysteresis) ? -1 : now;
}

void ScatterField::leave(size_t place) {

    if (level_[place] < 0) return;
    const auto was = static_cast<size_t>(level_[place]);
    const std::uint32_t row = row_[place];
    Held& h = held_[was];
    level_[place] = -1;
    --h.drawn;
    if (!compact_) {
        write(was, row, away(places_[place].at));
        const std::uint32_t page = row / kTile;
        const bool strays = h.holder[page] == kStrays;
        if (strays) h.loose.push_back(row);
        if (--h.busy[page] == 0u) {
            h.since[page] = ++clock_;
            if (strays) {// for any tile again
                std::erase_if(h.loose, [&](std::uint32_t r) { return r / kTile == page; });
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
    row_[other] = row;
    write(was, row, places_[other].at);
    color(was, row, places_[other].color);
}

void ScatterField::enter(size_t place, int level) {

    // Copies that have gathered in one spot can be more than a level has room for: such a one is drawn at the next with room.
    const int levels = static_cast<int>(held_.size()), wanted = level;
    for (int off = 1; !room(level, place) && off < levels; ++off) {
        if (wanted + off < levels) level = wanted + off;
        if (!room(level, place) && wanted - off >= 0) level = wanted - off;
    }
    if (!room(level, place)) return;
    const auto l = static_cast<size_t>(level);
    Held& h = held_[l];
    if (compact_) {
        row_[place] = static_cast<std::uint32_t>(h.of.size());
        h.of.push_back(static_cast<std::uint32_t>(place));
        color(l, row_[place], places_[place].color);
    } else if (astray(h, place)) {
        if (h.loose.empty()) {
            const std::uint32_t page = idlePage(h);
            if (h.holder[page] != kNone) h.page[h.holder[page]] = kNone;
            h.holder[page] = kStrays;
            for (std::uint32_t row = std::min<std::uint32_t>((page + 1) * kTile, static_cast<std::uint32_t>(meshes_[l]->instanceMatrix()->count())); row > page * kTile;) h.loose.push_back(--row);
        }
        row_[place] = h.loose.back();
        h.loose.pop_back();
        ++h.busy[row_[place] / kTile];
        color(l, row_[place], places_[place].color);
    } else {
        const std::uint32_t tile = rank_[place] / kTile;
        if (h.page[tile] == kNone) give(l, idlePage(h), tile);
        ++h.busy[h.page[tile]];
        row_[place] = h.page[tile] * kTile + rank_[place] % kTile;
    }
    ++h.drawn;
    level_[place] = level;
    write(l, row_[place], places_[place].at);
}

void ScatterField::update(const Vector3& camera, bool compact) {

    if (meshes_.empty()) return;
    if (compact != compact_) lay(compact);
    const bool looks = camera.distanceTo(seen_) >= step_;
    if (!looks && moved_.empty()) return;
    if (looks) {
        seen_ = camera;
        // A twentieth of the way to the first change, more or less for each field: a mesh whose rows change hands costs a renderer
        // the same for one row as for all, and a wood has a hundred such fields, which are not all to change on one frame.
        turn_ = turn_ * 1664525u + 1013904223u;
        step_ = std::min(held_.size() > 1 ? held_[1].from : farthest_, 5.f) * (0.025f + 0.05f * static_cast<float>(turn_ >> 8) / 16777216.f);
        // All that leave their level first, so that no level holds more than it has room for.
        std::vector<std::pair<std::uint32_t, int>> comes;
        for (size_t i = 0; i < places_.size(); ++i) {
            const int now = levelAt(i, camera);
            if (now == level_[i]) continue;
            leave(i);
            if (now >= 0) comes.emplace_back(static_cast<std::uint32_t>(i), now);
        }
        for (const auto& [i, now] : comes) enter(i, now);
    }
    for (const std::uint32_t i : moved_) {
        const int was = level_[i], now = levelAt(i, camera);
        if (now != was) {
            leave(i);
            if (now >= 0) enter(i, now);
        } else if (was >= 0) {
            Held& h = held_[static_cast<size_t>(was)];
            const size_t row = row_[i];
            meshes_[static_cast<size_t>(was)]->setMatrixAt(row, places_[i].at);
            if (how_[i] == 2) {
                h.lo = std::min(h.lo, row);
                h.hi = std::max(h.hi, row + 1);
            } else {
                h.movedLo = std::min(h.movedLo, row);
                h.movedHi = std::max(h.movedHi, row + 1);
            }
        }
        how_[i] = 0;
    }
    moved_.clear();
    for (size_t l = 0; l < held_.size(); ++l) {
        Held& h = held_[l];
        if (h.lo < h.hi) meshes_[l]->markMatrixRows(h.lo, h.hi - h.lo, true);
        if (h.movedLo < h.movedHi) meshes_[l]->markMatrixRows(h.movedLo, h.movedHi - h.movedLo);
        h.lo = h.movedLo = meshes_[l]->instanceMatrix()->count();
        h.hi = h.movedHi = 0;
        if (compact) {
            meshes_[l]->setCount(h.drawn);
            meshes_[l]->visible = h.drawn > 0;
        }
    }
}
