// EmitterGroups: the glowing surfaces of a list too long to weigh one by one at every point, in groups of groups. To a
// point far from it a group is one lamp, the sum of its own. CPU only, no Vulkan; fast_glow.glsl walks what is made here.
#ifndef THREEPP_VULKAN_EMITTERGROUPS_HPP
#define THREEPP_VULKAN_EMITTERGROUPS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace threepp::vulkan {

    // A lamp by its two records in the light table (buildAndUploadEmissiveTris, `lights` and `facing`), and the mean of |M w|
    // over the directions w, M the second one's matrix.
    struct EmitterLamp {
        std::array<float, 16> record{}, facing{};
        float                 shown = 0.f;
    };

    // The lamp of the triangles `list` (16 floats each, as the light table's list has them), all of one radiance and shining from the same
    // sides: number `first` and on of the whole list, `before` its running power up to them.
    EmitterLamp emitterLamp(std::span<const float> list, std::size_t first, float before);

    // A mesh can be lamps that lie apart, like all the roof lights of a hall. As one lamp it is as large as the hall, and near every point
    // in it. Its triangles, `list` again, in runs that are each in one place: where each run ends. One: it is one lamp.
    std::vector<std::uint32_t> emitterRuns(std::span<const float> list);

    // More than so many are left as they are: a list without groups is sampled by power.
    constexpr std::size_t kEmitterGroupsMost = 4096;

    // Appends the groups of `lamps`, and these in them, to `out`: first the records of them all, then the second ones, each a
    // lamp's or the same of a group. What follows a group is in it, up to the number that its v2.x says; its v2.y, a lamp's
    // triangles, is 0. In v1.xyz it has how far it reaches from its middle along each axis (its second record has the sum of
    // its lamps' normals, as a lamp's). The middle is that of its power. Returns how many there are; the lamps change places.
    std::size_t emitterGroups(std::vector<EmitterLamp>& lamps, std::vector<float>& out);

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_EMITTERGROUPS_HPP
