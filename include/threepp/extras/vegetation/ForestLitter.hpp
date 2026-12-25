// What lies on the floor of a wood: fallen leaves, needles, twigs, cones, flakes of bark and crumbs of all of it, each a small
// mesh made from a seed, and the bed they fall on, where every piece comes to rest on those before it.
//
// Sizes are in metres. A piece lies on its back at the origin, its length along x and its lowest points at y = 0. It has four
// levels of detail, as the wild plants have (WildPlants.hpp), and two faces where it is thin, so its material is single-sided.
//
// A leaf has its outline in the mesh and its veins, spots and small relief in maps that all leaves of a kind share. Those maps
// are pale: the colour is the instance's, from litterColor(). The other kinds carry their colours in the vertices, and an
// instance's own colour multiplies them.

#ifndef THREEPP_EXTRAS_VEGETATION_FORESTLITTER_HPP
#define THREEPP_EXTRAS_VEGETATION_FORESTLITTER_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace threepp {

    class BufferGeometry;
    class DataTexture;
    class MeshPhysicalMaterial;

}// namespace threepp

namespace threepp::vegetation {

    enum class Litter {
        OakLeaf,  // lobed, 0.10 m
        BirchLeaf,// a toothed rhomb on a thin stalk, 0.05 m
        HazelLeaf,// broad and round, 0.09 m
        AspenLeaf,// nearly a disc with blunt teeth, on a long stalk, 0.055 m
        Cone,     // a spruce's, 0.11 m
        Twig,     // crooked, broken off at both ends, 0.22 m
        BarkFlake,// 0.05 m
        Needles,  // some dozens of a spruce's brown needles strewn over a hand's breadth
        Crumbs    // a pinch of mould: bits of leaf, bark and soil of a few millimetres, 0.06 m
    };

    inline constexpr std::array<Litter, 9> litterKinds{
            Litter::OakLeaf, Litter::BirchLeaf, Litter::HazelLeaf, Litter::AspenLeaf, Litter::Cone,
            Litter::Twig, Litter::BarkFlake, Litter::Needles, Litter::Crumbs};

    inline constexpr int kLitterLevels = 4;

    [[nodiscard]] bool isLeaf(Litter kind);

    // Length and width of a piece of ordinary size (m).
    [[nodiscard]] Vector2 litterSize(Litter kind);

    // level: 0 close up .. 3 far off, the same piece for the same seed. A kind of leaf has eight outlines; how it has curled up
    // in drying is every seed's own.
    [[nodiscard]] std::shared_ptr<BufferGeometry> makeLitter(Litter kind, int seed, int level = 0);

    // Where levels 1, 2 and 3 take over, in metres, in a picture 1080 pixels and 50 degrees high.
    [[nodiscard]] std::array<float, 3> litterDistances(Litter kind);

    // For all pieces of a kind. textureSize: of a leaf's maps, for eight leaves with both their faces.
    [[nodiscard]] std::shared_ptr<MeshPhysicalMaterial> makeLitterMaterial(Litter kind, unsigned int textureSize = 2048);

    // A piece's own colour, linear, for InstancedMesh::setColorAt. age: 0 down today, the leaf still yellow .. 1 a year on the
    // ground, grey-brown. chance: 0 .. 1, which of its fellows of that age it is.
    [[nodiscard]] Color litterColor(Litter kind, float age, float chance);

    // Leaves as they lie on the ground, as a picture: for the floor where it is too far off for a mesh to every leaf, and for what
    // shows between those near by. The leaves are the outlines and colours of makeLitter()'s. The tile repeats.
    struct LitterShare {
        Litter kind;
        float share;                       // of the ground they cover, against the others'
        float youngest = 0.f, oldest = 1.f;// litterColor()'s age
    };
    struct LitterGround {
        std::shared_ptr<DataTexture> color, normal;
        float size;// metres a side
    };
    // depth: how many leaves lie over a point, on average. Kinds that are no leaf are left out, but for Litter::Needles.
    [[nodiscard]] LitterGround makeLitterGround(const std::vector<LitterShare>& of, unsigned int seed, float size = 2.f, unsigned int textureSize = 2048, float depth = 3.f);

    // Ground that things fall on. It knows how high they lie, over a rectangle, in cells of about a centimetre.
    class LitterBed {

    public:
        // `ground`: its height at (x, z).
        LitterBed(const Vector2& min, const Vector2& max, const std::function<float(float, float)>& ground, float cell = 0.01f);

        // Something that is there already, a log or a rock: what falls on it comes to rest on top. Of a tree only its foot
        // counts: what of the geometry is no higher than `below`.
        void settle(const BufferGeometry& geometry, const Matrix4& at, float below = 1e9f);

        struct Piece {
            float x = 0.f, z = 0.f;
            float yaw = 0.f, scale = 1.f;
            Vector2 size{0.1f, 0.07f};// length and width, before `scale`
            float loft = 0.004f;      // how much higher the bed is for it
            float steepest = 0.75f;   // radians: where it would lie steeper it slides off
            float prop = 0.f;         // radians: how far it has come to stand up, one side of its length on the ground, the other held by what lies beside it
        };
        // The piece lands: tilted as what is under it carries it, and what falls next lies over it. None when it slid off, or
        // fell beside the bed.
        std::optional<Matrix4> drop(const Piece& piece);

        // A piece that has come to rest at `at` by itself, or one that lay there and is taken away: the bed rises or sinks by it.
        // `size` and `loft` as in Piece, before the scale that `at` holds.
        void lay(const Matrix4& at, const Vector2& size, float loft);
        void take(const Matrix4& at, const Vector2& size, float loft);

        // Beyond the bed that of the ground.
        [[nodiscard]] float height(float x, float z) const;
        [[nodiscard]] Vector3 normal(float x, float z) const;

        // Its corners.
        [[nodiscard]] const Vector2& low() const { return min_; }
        [[nodiscard]] Vector2 high() const { return {min_.x + static_cast<float>(nx_ - 1) * cell_, min_.y + static_cast<float>(nz_ - 1) * cell_}; }

        // How deep the litter lies on what was there before it.
        [[nodiscard]] float depth(float x, float z) const;

    private:
        Vector2 min_;
        float cell_;
        int nx_, nz_;
        std::vector<float> top_, bare_;
        std::function<float(float, float)> ground_;

        template<class F>
        void under(const Matrix4& at, const Vector2& size, F&& each);
        [[nodiscard]] float sample(const std::vector<float>& of, float x, float z) const;
    };

}// namespace threepp::vegetation

#endif//THREEPP_EXTRAS_VEGETATION_FORESTLITTER_HPP
