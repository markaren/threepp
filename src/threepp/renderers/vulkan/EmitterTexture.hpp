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
#include <span>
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

    // What a map lights of a mesh.
    struct EmitterPieces {
        std::vector<EmitterPiece> all;
        // The same light as at most kEmitterParts larger triangles, for who takes the lamp as a whole from close by
        // (fast_glow.glsl). Empty where `all` are no more than that, or the mesh's own lit triangles are more.
        std::vector<EmitterPiece> few;
    };
    constexpr std::size_t kEmitterParts = 32;// emissive_lights.glsl's kEmWhole

    // The emitter list's memory of one walk (buildAndUploadEmissiveTris): what
    // each emissive instance's records were made from, so that the next walk
    // copies the records of an instance whose inputs are all the same instead of
    // transforming its triangles again. A playing video then costs its own
    // screen, not every emitter in the scene.
    struct EmitterKey {
        std::uint32_t         entry = 0;
        std::array<float, 16> world{};
        std::array<float, 3>  radiance{};// emissive x emissiveIntensity
        float                 sides = 0.f, dim = 0.f;
        std::uint64_t         position = 0, index = 0, uv = 0;// attribute ids, 0: none
        std::uint32_t         positionRevision = 0, indexRevision = 0, uvRevision = 0;
        bool                  mapped = false;// the records are the map's pieces
        std::uint32_t         map = 0, mapVersion = 0;
        std::array<float, 9>  uvTransform{};

        bool operator==(const EmitterKey&) const = default;
    };

    // A record a map lights: which one, its corners' uv and its entry, for the
    // path tracer's emitter NEE.
    struct EmitterMappedTri {
        std::uint32_t tri;
        float         uv[6];
        float         entry;
    };

    // One instance's records in a walk, and what its light-table row is made of.
    struct EmitterBlock {
        EmitterKey    key;
        std::uint32_t record = 0, records = 0;    // the walk's triangle records
        std::uint32_t mapped = 0, mappedCount = 0;// its EmitterMappedTri rows
        float         area = 0.f, normal[3]{}, boxMin[3]{}, boxMax[3]{};
        float         leArea[3]{}, gateArea = 0.f;// radiance by area, under a map
        // Which way it shines: sums over its triangles of A n and of A n n^T (xx yy zz xy xz yz), A the
        // triangle's area or, under a map, its power. A lamp bright along the strip that looks at the
        // floor lights the floor, not the wall beside it.
        float         shines[3]{}, faces[6]{};
        bool          ball = false;// emitterBall
        // Its runs of records that lie apart (emitterRuns), once a long list has asked for them.
        std::vector<std::uint32_t> runs;
    };

    // The area a mesh shows toward the unit direction w is
    //     sum A max(n.w, 0) = 0.5 sum A |n.w| + 0.5 S.w,  S = sum A n.
    // |M w| stands for the first term, with M = 0.5 sum A n n^T (`faces` is the sum):
    // the same for a flat card, short of it for a closed shape. Returns M (xx yy zz xy
    // xz yz) scaled so that the mean of |M w| over the directions is right, area / 4.
    void emitterFacing(const float (&faces)[6], float area, float (&m)[6]);

    // Whether an instance's records (16 floats each: the corners at 0, 4 and 8, the sides it
    // shines from at 15) are a ball that shines outward: every corner as far from the middle of
    // its box as the others, to 2 %, and nearly the area of a ball that large.
    [[nodiscard]] bool emitterBall(std::span<const float> records, const EmitterBlock& block);

    class EmitterPieceCache {
    public:
        // The pieces of `geometry` under `map`, whose uv transform (a column-major
        // mat3, as the material record holds it) is `uvTransform`. nullptr when
        // the map's pixels cannot be read here (a render target, half floats): the
        // mesh then emits its constant over every triangle. Valid until endWalk.
        const EmitterPieces* pieces(const std::shared_ptr<Texture>& map, BufferGeometry& geometry,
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
            EmitterPieces             pieces;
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
