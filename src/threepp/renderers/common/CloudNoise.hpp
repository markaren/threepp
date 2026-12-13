// The cloud layer's noise, baked into two tiling volumes (VulkanRenderer::setClouds; cloud_layer.glsl reads them).
//
// A march asks for the field tens of times a pixel, and each answer was 32 to 113 hashes. Read from a volume it is four
// taps, and the volume's mips are the field's mean over the distance one sample stands for, so what is too fine for a
// far sample fades out of it instead of being drawn at random.
//
// Pure CPU, the same bytes on every machine: the clouds' reference images do not depend on who baked the noise.

#ifndef THREEPP_RENDERERS_COMMON_CLOUDNOISE_HPP
#define THREEPP_RENDERERS_COMMON_CLOUDNOISE_HPP

#include <cstdint>
#include <vector>

namespace threepp {

    struct CloudNoise {

        // Texels along each edge of mip 0 of both volumes, and their mip levels: down to 4 texels, where every octave
        // has long met its mean.
        static constexpr int kSize      = 128;
        static constexpr int kMipLevels = 6;

        // Cells of the coarsest octave along the tile's edge.
        static constexpr int kShapeCells  = 16;
        static constexpr int kDetailCells = 8;

        // Two half floats a texel, x fastest. r: value noise of kShapeCells plus half as much at twice the frequency,
        // over its largest sum, 0..1. g: one octave of kShapeCells, independent of r.
        std::vector<std::vector<std::uint8_t>> shape;

        // One byte a texel: inverted Worley noise, 1 at a feature point, 0 a cell away: kDetailCells, twice and four
        // times as many, weighted 0.625, 0.25 and 0.125.
        std::vector<std::vector<std::uint8_t>> detail;

        static CloudNoise bake();
    };

}// namespace threepp

#endif// THREEPP_RENDERERS_COMMON_CLOUDNOISE_HPP
