#include "EmitterGroups.hpp"

#include "EmitterTexture.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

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

    // Sorts lamps [first, last) in two halves along the longest side of the box round their middles, those side by side by the next
    // longest. Returns where the second half starts.
    std::size_t halve(std::vector<EmitterLamp>& lamps, std::size_t first, std::size_t last) {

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
        return middle;
    }

    // Lamps [first, last) as a group of four, the halves of the halves. (Of two at a time half of what the walk looks at would be
    // groups that it goes into.)
    void group(std::vector<EmitterLamp>& lamps, std::size_t first, std::size_t last, std::vector<EmitterLamp>& nodes) {

        if (last - first == 1) {
            nodes.push_back(lamps[first]);
            return;
        }
        const std::size_t at = nodes.size();
        nodes.push_back(sumOf(lamps, first, last));
        const std::size_t middle = halve(lamps, first, last);
        for (const auto& [from, to] : {std::pair{first, middle}, std::pair{middle, last}}) {
            if (to - from == 1) {
                nodes.push_back(lamps[from]);
            } else {
                const std::size_t quarter = halve(lamps, from, to);
                group(lamps, from, quarter, nodes);
                group(lamps, quarter, to, nodes);
            }
        }
        nodes[at].record[8] = static_cast<float>(nodes.size());
    }

    struct Box {
        float lo[3], hi[3];

        Box() {
            std::fill(lo, lo + 3, std::numeric_limits<float>::max());
            std::fill(hi, hi + 3, std::numeric_limits<float>::lowest());
        }
        // The corners of a triangle of the list.
        void add(const float* t) {
            for (int c = 0; c < 12; c += 4) {
                for (int k = 0; k < 3; ++k) {
                    lo[k] = std::min(lo[k], t[c + k]);
                    hi[k] = std::max(hi[k], t[c + k]);
                }
            }
        }
        // Its diagonal, squared.
        [[nodiscard]] float across() const {
            float d2 = 0.f;
            for (int k = 0; k < 3; ++k) d2 += (hi[k] - lo[k]) * (hi[k] - lo[k]);
            return d2;
        }
    };

    // How much work a lamp of n triangles is in a box of this diagonal: they are all summed as far off as so many times its size.
    float work(std::size_t n, const Box& box) { return static_cast<float>(n) * box.across(); }

    // Triangles [first, last), which lie side by side, in halves of a strip as long as that is half the work.
    void cut(std::span<const float> list, std::size_t first, std::size_t last, std::vector<std::uint32_t>& ends) {

        const std::size_t  n = last - first;
        std::vector<float> behind(n);// the work of [i, last)
        Box                back, front;
        for (std::size_t i = last; i-- > first;) {
            back.add(&list[16 * i]);
            behind[i - first] = work(last - i, back);
        }
        float       least = std::numeric_limits<float>::max();
        std::size_t at    = first;
        for (std::size_t i = first + 1; i < last; ++i) {
            front.add(&list[16 * (i - 1)]);
            const float both = work(i - first, front) + behind[i - first];
            if (both < least) {
                least = both;
                at    = i;
            }
        }
        if (n > 8 && least < 0.5f * behind[0]) {
            cut(list, first, at, ends);
            cut(list, at, last, ends);
        } else {
            ends.push_back(static_cast<std::uint32_t>(last));
        }
    }

}// namespace

EmitterLamp threepp::vulkan::emitterLamp(std::span<const float> list, std::size_t first, float before) {

    Box   box;
    float area = 0.f, power = 0.f, normal[3]{}, faces[6]{}, m[6];// (EmitterBlock)
    for (std::size_t t = 0; t < list.size(); t += 16) {
        const float* r = &list[t];
        const float  e[3] = {r[4] - r[0], r[5] - r[1], r[6] - r[2]}, f[3] = {r[8] - r[0], r[9] - r[1], r[10] - r[2]};
        const float  c[3] = {e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]}, q = 0.25f / r[3];
        for (int k = 0; k < 3; ++k) {
            normal[k] += 0.5f * c[k];
            faces[k] += q * c[k] * c[k];
        }
        faces[3] += q * c[0] * c[1];
        faces[4] += q * c[0] * c[2];
        faces[5] += q * c[1] * c[2];
        area += r[3];
        power += r[11];
        box.add(r);
    }
    emitterFacing(faces, area, m);
    // As buildAndUploadEmissiveTris has it: from the back its normals the other way, from both sides twice |M w| and no term by them.
    // (3: of a mesh that is no sheet, whose triangles are seen from their front alone.)
    const auto  sides = static_cast<std::uint32_t>(list[15]) & 3u;
    const bool  both  = sides == 0u;
    const float net   = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
    const float half  = both ? 0.f : 0.5f, r = list[12], g = list[13], b = list[14], radius = 0.5f * std::sqrt(box.across());
    for (float& n : normal) n = sides == 2u ? -n : n;
    for (float& v : m) v *= both ? 1.f + net / area : 1.f;

    EmitterLamp lamp;
    const float at[3] = {0.5f * (box.lo[0] + box.hi[0]), 0.5f * (box.lo[1] + box.hi[1]), 0.5f * (box.lo[2] + box.hi[2])};
    lamp.record = {at[0], at[1], at[2], radius, normal[0], normal[1], normal[2], before, static_cast<float>(first), static_cast<float>(list.size() / 16),
                   area, power, r, g, b, std::max({r, g, b}) * area};
    lamp.facing = {at[0], at[1], at[2], radius, half * normal[0], half * normal[1], half * normal[2], 0.f,
                   m[0], m[1], m[2], 0.2126f * r + 0.7152f * g + 0.0722f * b, m[3], m[4], m[5], 0.f};
    lamp.shown  = 0.25f * (area + (both ? net : 0.f));
    return lamp;
}

std::vector<std::uint32_t> threepp::vulkan::emitterRuns(std::span<const float> list) {

    constexpr std::size_t kMost  = 1024;// (of a larger mesh a walk every frame would show in the frame's time)
    constexpr float       kApart = 6.f; // The next triangle of a strip is up to 4 times the work, one behind a gap as wide as what is before it 6.
    const std::size_t     count  = list.size() / 16;
    if (count > kMost) return {static_cast<std::uint32_t>(count)};
    std::vector<std::uint32_t> ends;
    if (count == 0) return ends;
    std::size_t first = 0;
    Box         run;
    run.add(list.data());
    for (std::size_t i = 1; i < count; ++i) {
        Box one, both = run;
        one.add(&list[16 * i]);
        both.add(&list[16 * i]);
        if (work(i + 1 - first, both) > kApart * (work(i - first, run) + work(1, one))) {
            cut(list, first, i, ends);
            first = i;
            run   = one;
        } else {
            run = both;
        }
    }
    cut(list, first, count, ends);
    return ends;
}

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
