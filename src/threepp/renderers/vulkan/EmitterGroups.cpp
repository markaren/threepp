#include "EmitterGroups.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace threepp::vulkan;

namespace {

    // The mean of |M w| over the directions w, M symmetric (xx yy zz xy xz yz): the 26 points of Lebedev's rule of the seventh
    // degree, half of them, as w and -w give the same.
    float meanOf(const float (&m)[6]) {
        constexpr float e = 0.70710678f, c = 0.57735027f;
        constexpr float way[13][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {e, e, 0}, {e, -e, 0}, {e, 0, e}, {e, 0, -e}, {0, e, e}, {0, e, -e}, {c, c, c}, {c, c, -c}, {c, -c, c}, {-c, c, c}};
        float mean = 0.f;
        for (int i = 0; i < 13; ++i) {
            const auto& w = way[i];
            const float x = m[0] * w[0] + m[3] * w[1] + m[4] * w[2];
            const float y = m[3] * w[0] + m[1] * w[1] + m[5] * w[2];
            const float z = m[4] * w[0] + m[5] * w[1] + m[2] * w[2];
            mean += (i < 3 ? 2.f / 21.f : i < 9 ? 8.f / 105.f : 9.f / 140.f) * std::sqrt(x * x + y * y + z * z);
        }
        return mean;
    }

    // Lamps [first, last) as one.
    EmitterLamp sumOf(const std::vector<EmitterLamp>& lamps, std::size_t first, std::size_t last) {

        float power = 0.f, area = 0.f, gate = 0.f, shown = 0.f, at[3]{}, le[3]{}, turned[3]{}, m[6]{};
        for (std::size_t i = first; i < last; ++i) {
            const auto& r = lamps[i].record;
            const auto& f = lamps[i].facing;
            const float y = f[11];// the luminance of its radiance
            power += r[11];
            area += r[10];
            gate += r[15];
            shown += y * lamps[i].shown;
            for (int k = 0; k < 3; ++k) {
                at[k] += r[11] * r[k];
                le[k] += r[10] * r[12 + k];
                turned[k] += y * f[4 + k];
                m[k] += y * f[8 + k];
                m[3 + k] += y * f[12 + k];
            }
        }
        const float lum = power / area;
        float       radius = 0.f, reach[3]{};
        for (int k = 0; k < 3; ++k) at[k] /= power;
        for (std::size_t i = first; i < last; ++i) {
            const auto& r = lamps[i].record;
            float       d2 = 0.f;
            for (int k = 0; k < 3; ++k) {
                const float d = std::abs(r[k] - at[k]);
                d2 += d * d;
                reach[k] = std::max(reach[k], d + r[3]);
            }
            radius = std::max(radius, std::sqrt(d2) + r[3]);
        }
        // |M w| of a sum is less than the sum of theirs where they do not face one way: as much in the mean.
        const float mean  = meanOf(m);
        const float scale = mean > 0.f ? shown / (mean * lum) : 0.f;

        EmitterLamp sum;
        sum.shown  = shown / lum;
        sum.record = {at[0], at[1], at[2], radius, reach[0], reach[1], reach[2], 0.f, 0.f, 0.f, area, power, le[0] / area, le[1] / area, le[2] / area, gate};
        sum.facing = {at[0], at[1], at[2], radius, turned[0] / lum, turned[1] / lum, turned[2] / lum, 0.f,
                      scale * m[0], scale * m[1], scale * m[2], lum, scale * m[3], scale * m[4], scale * m[5], 0.f};
        return sum;
    }

    void group(std::vector<EmitterLamp>& lamps, std::size_t first, std::size_t last, std::vector<EmitterLamp>& nodes) {

        if (last - first == 1) {
            nodes.push_back(lamps[first]);
            return;
        }
        const std::size_t at = nodes.size();
        nodes.push_back(sumOf(lamps, first, last));

        // In two halves along the longest side of the box round their middles; of those side by side by the next longest.
        float lo[3], side[3];
        for (int k = 0; k < 3; ++k) {
            float hi = std::numeric_limits<float>::lowest();
            lo[k]    = std::numeric_limits<float>::max();
            for (std::size_t i = first; i < last; ++i) {
                lo[k] = std::min(lo[k], lamps[i].record[k]);
                hi    = std::max(hi, lamps[i].record[k]);
            }
            side[k] = hi - lo[k];
        }
        int axis[3] = {0, 1, 2};
        std::sort(axis, axis + 3, [&](int a, int b) { return side[a] > side[b]; });
        const float same = 1e-4f * side[axis[0]];
        const auto  middle = first + (last - first) / 2;
        std::nth_element(lamps.begin() + static_cast<std::ptrdiff_t>(first), lamps.begin() + static_cast<std::ptrdiff_t>(middle),
                         lamps.begin() + static_cast<std::ptrdiff_t>(last), [&](const EmitterLamp& a, const EmitterLamp& b) {
                             for (const int k : axis) {
                                 // (by steps, for the order to be one)
                                 const auto step = [&](const EmitterLamp& l) { return same > 0.f ? std::floor((l.record[k] - lo[k]) / same) : 0.f; };
                                 if (const float x = step(a), y = step(b); x != y) return x < y;
                             }
                             return false;
                         });
        group(lamps, first, middle, nodes);
        group(lamps, middle, last, nodes);
        nodes[at].record[8] = static_cast<float>(nodes.size());
    }

}// namespace

std::size_t threepp::vulkan::emitterGroups(std::vector<EmitterLamp>& lamps, std::vector<float>& out) {

    if (lamps.empty() || lamps.size() > kEmitterGroupsMost) return 0;

    std::vector<EmitterLamp> nodes;
    nodes.reserve(2 * lamps.size());
    group(lamps, 0, lamps.size(), nodes);

    out.reserve(out.size() + 32 * nodes.size());
    for (const auto& n : nodes) out.insert(out.end(), n.record.begin(), n.record.end());
    for (const auto& n : nodes) out.insert(out.end(), n.facing.begin(), n.facing.end());
    return nodes.size();
}
