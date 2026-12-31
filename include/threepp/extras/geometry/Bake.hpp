// Textures for a mesh with a uv: what a detailed shape looks like, kept as pictures on a light one, which then looks like
// it with a fraction of its triangles.
//
//   const auto light = unwrap(*simplifyGeometry(*sculpt, 0.05f));
//   const Bake bake(*light.geometry, 2048);
//   const auto on = bake.onto(*sculpt, 0.01f);// the place on the sculpt that each texel stands for
//   material->normalMap = bake.normalMap(on.normals);
//   material->map = bake.texture(on.interpolate(*sculpt->getAttribute<float>("color")), 3, true);
//
// The sculpt can be a function as well, such as those of Sdf.hpp, and colours need not come from anywhere: positions()
// says where on the surface each texel lies, and the rest can be worked out from that.
//
// Whatever there is one of for each texel goes by the same order, that of texels().

#ifndef THREEPP_BAKE_HPP
#define THREEPP_BAKE_HPP

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class DataTexture;

    class Bake {

        struct Mesh;

    public:
        // On a picture with `size` texels to a side. Throws std::invalid_argument for a geometry without a uv, or with
        // nothing of it between 0 and 1. It is copied: changing it afterwards changes nothing here.
        //
        // Every texel that the surface shows any of has a place on it: its middle, or what is nearest to that on the edge
        // of a piece. Where two places share a texel it has that of the first triangle.
        Bake(const BufferGeometry& geometry, int size);

        // A place on a triangle, by how much of its second and third corner is in it. The rest is of the first.
        struct Spot {
            unsigned int triangle;
            float b, c;
        };

        // Where on a shape each texel lies.
        struct Places {
            std::vector<Vector3> positions, normals;// normals of unit length
            // Whether the shape was there. If not, this is the nearest place on a mesh, or the texel's own; and its own normal.
            std::vector<unsigned char> found;
            std::vector<Spot> spots;// on a mesh; none for a function

            // What each has of something that the vertices of the mesh have.
            [[nodiscard]] std::vector<float> interpolate(const FloatBufferAttribute& values) const;
            [[nodiscard]] std::vector<float> interpolate(std::span<const float> values, int channels) const;

        private:
            friend class Bake;
            std::shared_ptr<const Mesh> mesh_;
        };

        [[nodiscard]] int size() const { return size_; }

        // The texels with a place on the surface, in order: column + size * row. The first row is v = 0.
        [[nodiscard]] const std::vector<unsigned int>& texels() const { return texels_; }
        [[nodiscard]] const std::vector<Spot>& spots() const { return spots_; }

        // How wide a texel is on the surface, taken over all of it; and how wide each of the texels() is.
        [[nodiscard]] float texelSize() const { return texelSize_; }
        [[nodiscard]] std::vector<float> texelSizes() const;

        // On the surface itself.
        [[nodiscard]] std::vector<Vector3> positions() const;
        [[nodiscard]] std::vector<Vector3> normals() const;
        [[nodiscard]] std::vector<float> interpolate(const FloatBufferAttribute& values) const;
        [[nodiscard]] std::vector<float> interpolate(std::span<const float> values, int channels) const;

        // On a more detailed shape: what one sees of it looking straight at the texel from `reach` in front of it, and as
        // far behind. That is how far apart the two may be; what lies farther off isn't found, and with more than is needed
        // some of it may be of a neighbour, as where two fingers lie side by side.
        [[nodiscard]] Places onto(const BufferGeometry& detailed, float reach) const;
        // The normals of a function are its slope over a texel.
        [[nodiscard]] Places onto(const sdf::Distances& distance, float reach, std::size_t batch = 400'000) const;
        template<class Distance>
            requires std::is_invocable_r_v<float, const Distance&, const Vector3&>
        [[nodiscard]] Places onto(const Distance& distance, float reach) const {
            return onto(sdf::inBatches(std::cref(distance)), reach);
        }

        // The normals of a surface that stands out by so much at each texel: from this one with its own positions() and
        // normals(), or from a detailed shape with those of onto().
        [[nodiscard]] std::vector<Vector3> relief(std::span<const float> heights, std::span<const Vector3> positions, std::span<const Vector3> normals) const;

        // A normalMap for the surface to face the way `normals` do.
        [[nodiscard]] std::shared_ptr<DataTexture> normalMap(std::span<const Vector3> normals) const;

        // A texture out of 1, 3 or 4 values for each texel, from 0 to 1; a single one is a grey. `srgb` is for linear
        // colours that are to be stored as sRGB, as in a map or an emissiveMap.
        [[nodiscard]] std::shared_ptr<DataTexture> texture(std::span<const float> values, int channels, bool srgb) const;
        [[nodiscard]] std::shared_ptr<DataTexture> texture(std::span<const Color> colors) const;
        // Out of bytes, which stay as they are.
        [[nodiscard]] std::shared_ptr<DataTexture> texture(std::span<const unsigned char> values, int channels, bool srgb) const;

        // The whole picture, row by row, out of one value for each texel. All that the surface shows nothing of, between
        // its pieces and round them, has the value of the texel nearest to it.
        template<class T>
        [[nodiscard]] std::vector<T> picture(std::span<const T> values) const {
            check(values.size(), "values");
            std::vector<T> out(nearest_.size());
            rows([&](std::size_t from, std::size_t to) {
                for (std::size_t i = from; i < to; ++i) out[i] = values[nearest_[i]];
            });
            return out;
        }
        template<class T>
        [[nodiscard]] std::vector<T> picture(const std::vector<T>& values) const { return picture(std::span<const T>(values)); }

        // Which of the texels() that is, for all of the picture.
        [[nodiscard]] const std::vector<unsigned int>& nearest() const { return nearest_; }

    private:
        std::shared_ptr<const Mesh> mesh_;
        std::vector<float> uv_;
        int size_;
        float texelSize_ = 0.f;
        std::vector<unsigned int> texels_, nearest_;
        std::vector<Spot> spots_;

        void draw();
        void fill();
        [[nodiscard]] float texelOf(unsigned int triangle) const;
        void check(std::size_t count, const char* what) const;
        void rows(const std::function<void(std::size_t from, std::size_t to)>& fn) const;
    };

}// namespace threepp

#endif//THREEPP_BAKE_HPP
