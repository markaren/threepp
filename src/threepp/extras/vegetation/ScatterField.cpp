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
    : places_(std::move(places)), level_(places_.size(), -1), row_(places_.size(), 0u), farthest_(farthest) {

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
        held_.push_back({l == 0 ? 0.f : levels[l].from, {}, most, 0});
    }
}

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

void ScatterField::update(const Vector3& camera, bool compact) {

    if (meshes_.empty() || camera.distanceTo(seen_) < step_) return;
    seen_ = camera;
    // A twentieth of the way to the first change, more or less for each field: a mesh whose rows change costs a renderer the same
    // for one row as for all, and a wood has a hundred such fields, which are not all to change on one frame.
    turn_ = turn_ * 1664525u + 1013904223u;
    step_ = std::min(held_.size() > 1 ? held_[1].from : farthest_, 5.f) * (0.025f + 0.05f * static_cast<float>(turn_ >> 8) / 16777216.f);
    const int levels = static_cast<int>(held_.size());
    // All that leave their level first, so that no level holds more than it has room for.
    std::vector<std::pair<std::uint32_t, int>> comes;
    for (size_t i = 0; i < places_.size(); ++i) {
        const float d = camera.distanceTo(foot_[i]);
        const int was = level_[i];
        int now = levels - 1;
        while (now > 0 && d < held_[static_cast<size_t>(now)].from * (was >= 0 && was < now ? 1.f + kHysteresis : 1.f)) --now;
        if (d > farthest_ * (was < 0 ? 1.f : 1.f + kHysteresis)) now = -1;
        if (now == was) continue;
        if (was >= 0) {
            // The last row in use moves into the one it leaves.
            Held& h = held_[static_cast<size_t>(was)];
            const std::uint32_t row = row_[i], last = static_cast<std::uint32_t>(h.of.size() - 1), moved = h.of[last];
            if (row != last) {
                h.of[row] = moved;
                row_[moved] = row;
                write(static_cast<size_t>(was), row, places_[moved].at, places_[moved].color);
            }
            h.of.pop_back();
            write(static_cast<size_t>(was), last, parked_, places_[i].color);
        }
        level_[i] = -1;
        if (now >= 0) comes.emplace_back(static_cast<std::uint32_t>(i), now);
    }
    for (const auto& [i, now] : comes) {
        const auto l = static_cast<size_t>(now);
        Held& h = held_[l];
        const size_t row = h.of.size();
        if (row >= meshes_[l]->count() && row >= static_cast<size_t>(meshes_[l]->instanceMatrix()->count())) continue;// it comes when there is room
        h.of.push_back(i);
        row_[i] = static_cast<std::uint32_t>(row);
        level_[i] = now;
        write(l, row, places_[i].at, places_[i].color);
    }
    for (size_t l = 0; l < held_.size(); ++l) {
        Held& h = held_[l];
        if (h.lo < h.hi) meshes_[l]->markMatrixRows(h.lo, h.hi - h.lo, true);
        h.lo = meshes_[l]->instanceMatrix()->count();
        h.hi = 0;
        if (compact) {
            meshes_[l]->setCount(h.of.size());
            meshes_[l]->visible = !h.of.empty();
        }
    }
}
