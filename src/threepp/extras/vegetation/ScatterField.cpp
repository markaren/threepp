#include "threepp/extras/vegetation/ScatterField.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace threepp;
using namespace threepp::vegetation;

namespace {

    // A copy goes back to the finer level this much nearer than it left it.
    constexpr float kHysteresis = 0.06f;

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
    // Out of sight: a speck in the ground, small enough to be no triangle at all.
    parked_.compose(foot_.front(), Quaternion(), {1e-6f, 1e-6f, 1e-6f});
    for (size_t l = 0; l < levels.size(); ++l) {
        const float to = std::min(l + 1 < levels.size() ? levels[l + 1].from : farthest, farthest) * (1.f + kHysteresis);
        const size_t most = std::max<size_t>(mostWithin(foot_, to), 1);
        auto mesh = InstancedMesh::create(levels[l].geometry, material, most);
        std::vector<float> white(3 * most, 1.f);
        for (size_t r = 0; r < most; ++r) mesh->setMatrixAt(r, parked_);
        mesh->setColors(0, most, white.data());
        mesh->castShadow = true;
        mesh->receiveShadow = true;
        mesh->frustumCulled = false;// its rows change
        add(mesh);
        meshes_.push_back(mesh);
        held_.push_back({l == 0 ? 0.f : levels[l].from, {}, most, 0, most, 0});
    }
}

const std::vector<ScatterField::Place>& ScatterField::places() const { return places_; }

const std::vector<std::shared_ptr<InstancedMesh>>& ScatterField::meshes() const { return meshes_; }

size_t ScatterField::drawn(size_t level) const { return level < held_.size() ? held_[level].of.size() : 0; }

void ScatterField::write(size_t level, size_t row, const Matrix4& at, const Color& color) {

    Held& h = held_[level];
    InstancedMesh& mesh = *meshes_[level];
    mesh.setMatrixAt(row, at);
    const float rgb[3]{color.r, color.g, color.b};
    mesh.setColors(row, 1, rgb);
    h.lo = std::min(h.lo, row);
    h.hi = std::max(h.hi, row + 1);
}

void ScatterField::move(size_t place, const Matrix4& at, bool placed) {

    places_[place].at = at;
    foot_[place].set(at.elements[12], at.elements[13], at.elements[14]);
    if (!how_[place]) moved_.push_back(static_cast<std::uint32_t>(place));
    how_[place] = std::max<std::uint8_t>(how_[place], placed ? 2 : 1);
}

void ScatterField::paint(size_t place, const Color& color) {

    places_[place].color = color;
    if (level_[place] < 0) return;
    const float rgb[3]{color.r, color.g, color.b};
    meshes_[static_cast<size_t>(level_[place])]->setColors(row_[place], 1, rgb);
}

int ScatterField::levelAt(size_t place, const Vector3& camera) const {

    const float d = camera.distanceTo(foot_[place]);
    const int was = level_[place];
    int now = static_cast<int>(held_.size()) - 1;
    while (now > 0 && d < held_[static_cast<size_t>(now)].from * (was >= 0 && was < now ? 1.f + kHysteresis : 1.f)) --now;
    return d > farthest_ * (was < 0 ? 1.f : 1.f + kHysteresis) ? -1 : now;
}

// The last row in use moves into the one it leaves.
void ScatterField::leave(size_t place) {

    const int was = level_[place];
    if (was < 0) return;
    Held& h = held_[static_cast<size_t>(was)];
    const std::uint32_t row = row_[place], last = static_cast<std::uint32_t>(h.of.size() - 1), other = h.of[last];
    if (row != last) {
        h.of[row] = other;
        row_[other] = row;
        write(static_cast<size_t>(was), row, places_[other].at, places_[other].color);
    }
    h.of.pop_back();
    write(static_cast<size_t>(was), last, parked_, places_[place].color);
    level_[place] = -1;
}

void ScatterField::enter(size_t place, int level) {

    // Copies that have gathered in one spot can be more than a level has room for: such a one is drawn at the next with room.
    const auto full = [&](int l) { return held_[static_cast<size_t>(l)].of.size() >= static_cast<size_t>(meshes_[static_cast<size_t>(l)]->instanceMatrix()->count()); };
    const int levels = static_cast<int>(held_.size()), wanted = level;
    for (int off = 1; full(level) && off < levels; ++off) {
        if (wanted + off < levels) level = wanted + off;
        if (full(level) && wanted - off >= 0) level = wanted - off;
    }
    if (full(level)) return;
    const auto l = static_cast<size_t>(level);
    Held& h = held_[l];
    const size_t row = h.of.size();
    h.of.push_back(static_cast<std::uint32_t>(place));
    row_[place] = static_cast<std::uint32_t>(row);
    level_[place] = level;
    write(l, row, places_[place].at, places_[place].color);
}

void ScatterField::update(const Vector3& camera, bool compact) {

    if (meshes_.empty()) return;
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
            meshes_[l]->setCount(h.of.size());
            meshes_[l]->visible = !h.of.empty();
        }
    }
}
