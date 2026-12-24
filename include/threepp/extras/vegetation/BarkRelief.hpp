// The bark of makeBarkTextures() as relief: how high its ridges stand over its furrows, in metres, for a mesh close enough to the
// camera that a normal map alone looks flat. The mesh and the maps come from one height field, so a furrow in the one is a furrow
// in the other.

#ifndef THREEPP_EXTRAS_VEGETATION_BARKRELIEF_HPP
#define THREEPP_EXTRAS_VEGETATION_BARKRELIEF_HPP

#include "threepp/extras/vegetation/TreeTextures.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;

    namespace vegetation {

        class BarkRelief {

        public:
            // Of the bark makeBarkTextures() draws for this seed and style, without what is finer than `cell` metres.
            BarkRelief(unsigned int seed, BarkStyle style, float cell = 0.006f);

            // At a point of the tile, u round the trunk and v up it, 1 a whole tile; it repeats. 0 on average.
            [[nodiscard]] float at(float u, float v) const;

            // From the lowest furrow to the highest ridge, about: 3.4 cm on an old oak, 1.2 on a spruce, 0.6 on a birch.
            [[nodiscard]] float depth() const { return depth_; }

            // `wood`, whose uvs times `repeat` are tiles, cut into triangles of `cell` metres up to the height `top` and moved
            // out and in by the relief; above that it is as it was. share: how much of the relief a place has, 0 .. 1; where it is
            // none the triangles stay large.
            [[nodiscard]] std::shared_ptr<BufferGeometry> carve(const BufferGeometry& wood, float cell, float top, const Vector2& repeat = {kBarkRepeatU, kBarkRepeatV},
                                                                const std::function<float(const Vector3&)>& share = {}) const;

        private:
            int nu_, nv_;
            float depth_;
            std::vector<float> height_;
        };

    }// namespace vegetation

}// namespace threepp

#endif//THREEPP_EXTRAS_VEGETATION_BARKRELIEF_HPP
