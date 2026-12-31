// Feathers: their pictures, the cards that carry them, and charts on which the small ones are laid out as colour and relief.

#ifndef THREEPP_FAUNA_EAGLE_FEATHERS_HPP
#define THREEPP_FAUNA_EAGLE_FEATHERS_HPP

#include "Tools.hpp"

#include <array>
#include <functional>
#include <memory>
#include <vector>

namespace threepp {
    class DataTexture;
}

namespace threepp::fauna::eagle {

    enum class Feather {
        Primary,
        Secondary,
        Tail,
        Covert,
        Contour,
        ContourDark,
        Hackle,
        Fluff,
        count
    };

    // What a card belongs to, for the perched and the flying bird to be matched by.
    enum class Tract {
        None,
        Secondaries,
        Tertials,
        Greater,
        Median,
        Lesser,
        Leading,
        Scapulars,
        Hand,
        Under,
        Flank,
        Sheet,
        Primaries
    };

    // A grid of vertices: `rows` along the feather from the quill, each `columns` across it.
    struct Sheet {
        int rows = 0, columns = 0;
        std::vector<Vector3> at, facing, colour;
        std::vector<Vector2> uv;
        bool turned = false;// its triangles run the other way round
        Tract tract = Tract::None;
        int number = 0;// of the primary

        [[nodiscard]] Vector3 root() const;// the middle of its first row
        [[nodiscard]] std::vector<unsigned int> triangles() const;
        void greyer(float amount);
    };

    // The normals follow from the places, on the side of `outward`.
    Sheet sheetOf(int rows, int columns, std::vector<Vector3> at, std::vector<Vector2> uv, const std::vector<Vector3>& outward, const Vector3& colour);

    struct CardShape {
        float camber = 0.28f;
        int columns = 5;
        float roll = 0.f;
    };
    // One feather along `spine`, its upper side toward `facing`, `half` as wide on either side of it.
    Sheet card(const std::vector<Vector3>& spine, const std::vector<Vector3>& facing, const std::vector<float>& half, Feather kind, const Vector3& colour, const CardShape& shape);
    Vector2 middleOf(Feather kind);// a place in the pictures where that one is whole

    // The pictures of all kinds, side by side, the quill in the first row. The colour comes from the card; they only shade it.
    class Pictures {
    public:
        explicit Pictures(std::uint64_t seed);

        // Colour (3), alpha and height.
        using Texel = std::array<float, 5>;
        struct Picture {
            int rows, columns;
            std::vector<Texel> texels;
        };
        // No finer than so many rows along the feather need.
        [[nodiscard]] const Picture& of(Feather kind, float rows) const;
        [[nodiscard]] std::shared_ptr<DataTexture> colour() const;
        [[nodiscard]] std::shared_ptr<DataTexture> normals() const;

    private:
        std::array<std::vector<Picture>, static_cast<std::size_t>(Feather::count)> levels_;
    };

    // A picture of colour and height with the way the feathers point running down it. Across, it is an angle round the bird, or a
    // plain length. In millimetres.
    class Chart {
    public:
        Chart(const Pictures& pictures, float from, float to, float step, const Vector3& base, const std::function<float(float)>& radius);
        Chart(const Pictures& pictures, float from, float to, float left, float right, float step, const Vector3& base);

        // One feather with its quill there; `yaw` turns it toward larger `across`.
        void lay(float down, float across, float length, float width, float yaw, Feather kind, const Vector3& colour, float rise);

        struct Rows {
            std::vector<Feather> kinds;
            float start, stop;// the rows are laid from `stop` back to `start`, each over the one behind it
            std::function<Vector2(float down)> spacing, size;// down and across; length and width
            std::function<Vector3(float down, float across)> colour;
            float rise = 0.03f, spread = 0.2f, pale = 0.f;
            std::function<float(float down, float across)> turn;
        };
        void fill(Dice& dice, const Rows& rows);

        struct Look {
            Vector3 colour;
            float height;
        };
        [[nodiscard]] Look at(float down, float across) const;

    private:
        const Pictures* pictures_;
        float from_, left_, step_, unit_;
        bool round_;
        int columns_;
        std::vector<float> radius_;
        std::vector<std::array<float, 4>> texels_;
    };

}// namespace threepp::fauna::eagle

#endif//THREEPP_FAUNA_EAGLE_FEATHERS_HPP
