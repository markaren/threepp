// EmitterTexture: what an emissive map leaves of a mesh's glow. The emitter list
// (buildAndUploadEmissiveTris) lights the scene from triangles of one radiance
// each. Under a map a triangle carries the mean of the texels it covers, one
// that covers only dark texels is left out, and one the map varies across is cut
// into pieces with their own means. CPU only, no Vulkan.
#ifndef THREEPP_VULKAN_EMITTERTEXTURE_HPP
#define THREEPP_VULKAN_EMITTERTEXTURE_HPP

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace threepp {
    class BufferGeometry;
    class Texture;
}// namespace threepp

namespace threepp::vulkan {

    // One emitter triangle: a triangle of the geometry, or a piece of one.
    struct EmitterPiece {
        std::uint32_t tri;       // the geometry's triangle
        float         bary[3][2];// its corners: the weights of the triangle's second and third corner
        float         uv[3][2];  // their uv as the geometry has it, before the map's transform
        float         mean[3];   // mean linear texel of the map over the piece
    };

    class EmitterPieceCache {
    public:
        // The pieces of `geometry` under `map`, whose uv transform (a column-major
        // mat3, as the material record holds it) is `uvTransform`. nullptr when
        // the map's pixels cannot be read here (a render target, half floats): the
        // mesh then emits its constant over every triangle. Valid until endWalk.
        const std::vector<EmitterPiece>* pieces(const std::shared_ptr<Texture>& map, BufferGeometry& geometry,
                                                const float (&uvTransform)[9]);

        // Ends one walk of the emitters. What no recent walk asked for is dropped.
        void endWalk();

        // A map the last walk cut pieces from has been edited or freed since.
        [[nodiscard]] bool stale() const;

        // One level of a map's mip chain, linear RGB.
        struct Level {
            int                w = 0, h = 0;
            std::vector<float> rgb;
        };

    private:
        struct Texels {
            std::vector<Level> levels;// empty: unreadable
            bool               clamp = false;
        };
        struct Entry {
            std::weak_ptr<Texture>    map;
            unsigned int              mapVersion    = 0;
            unsigned int              uvRevision    = 0;
            unsigned int              indexRevision = 0;
            std::array<float, 9>      uvTransform{};
            std::vector<EmitterPiece> pieces;
            bool                      readable = false;
            std::uint32_t             walk     = 0;// the last walk that asked for it
        };
        // texture id, uv attribute id, index attribute id
        using Key = std::tuple<unsigned int, std::uint64_t, std::uint64_t>;

        std::map<Key, Entry> entries_;
        std::uint32_t        walk_ = 1;
        // Read once per walk: several meshes may share a map.
        std::unordered_map<unsigned int, Texels> walkTexels_;
        // Maps that were edited after they were first cut: a screen or a redrawn
        // DataTexture, measured coarsely because it is measured often.
        std::unordered_set<unsigned int> live_;
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_EMITTERTEXTURE_HPP
