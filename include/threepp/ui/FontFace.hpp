// Text for the UI: a font's outlines ready to rasterize, the atlas its glyphs
// are cut into at the size they are shown, and line breaking.
//
// threepp::Font::rasterize makes an image of a whole string, which suits a label
// that seldom changes. Here every glyph is rasterized once per size and reused,
// so a figure that changes each frame costs nothing but its quads.

#ifndef THREEPP_UI_FONTFACE_HPP
#define THREEPP_UI_FONTFACE_HPP

#include "threepp/extras/core/Font.hpp"
#include "threepp/math/Vector2.hpp"

#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace threepp::ui {

    class FontFace {

    public:
        explicit FontFace(const Font& font);

        // Roboto, built into the library.
        static std::shared_ptr<FontFace> defaultRegular();
        static std::shared_ptr<FontFace> defaultBold();
        // JetBrains Mono, as well: `font-family: monospace`.
        static std::shared_ptr<FontFace> defaultMono();

        // All in UI units for text of `size`.
        [[nodiscard]] float ascent(float size) const { return ascent_ * size; }
        [[nodiscard]] float descent(float size) const { return descent_ * size; }// positive, below the baseline
        [[nodiscard]] float advance(char32_t c, float size) const;
        [[nodiscard]] float width(std::string_view text, float size, float letterSpacing = 0.f) const;

        // A glyph's outline as closed polygons, in ems, y up.
        struct Outline {
            float advance{};
            float xMin{}, yMin{}, xMax{}, yMax{};
            std::vector<std::vector<Vector2>> contours;
        };
        // Falls back to '?' for a character the font does not have.
        [[nodiscard]] const Outline& outline(char32_t c) const;

        // Tops of a flat lower-case and upper-case letter, in ems. Small text
        // is stretched by a fraction of a pixel to land them on pixel rows.
        [[nodiscard]] float xHeight() const { return xHeight_; }
        [[nodiscard]] float capHeight() const { return capHeight_; }

        [[nodiscard]] unsigned int id() const { return id_; }

    private:
        Font font_;
        unsigned int id_;
        float ascent_{}, descent_{};
        float xHeight_{}, capHeight_{};
        mutable std::unordered_map<char32_t, Outline> outlines_;
    };

    // Coverage of every glyph drawn so far, one byte per texel.
    class GlyphAtlas {

    public:
        struct Glyph {
            int x{}, y{}, w{}, h{};// texels; w = 0 for a blank
            int left{}, top{};     // pixels from the pen position to the bitmap's corner, y down
        };

        // `pixelSize` is the em in pixels, `phase` the quarter pixel (0..3) the
        // pen stands at along the line. `turned` is a quarter turn to the left, for
        // a line that reads upwards.
        const Glyph& glyph(const FontFace& face, char32_t c, float pixelSize, int phase, bool turned = false);

        [[nodiscard]] int width() const { return width_; }
        [[nodiscard]] int height() const { return height_; }
        [[nodiscard]] const std::vector<unsigned char>& pixels() const { return pixels_; }
        // Goes up when texels are added.
        [[nodiscard]] unsigned int version() const { return version_; }
        // Goes up when the atlas was full and started over: texels handed out
        // before are void, and a list using them has to be painted again.
        [[nodiscard]] unsigned int generation() const { return generation_; }

    private:
        struct Key {
            unsigned int face;
            char32_t c;
            int size;// 1/8 pixel
            int phase;// 4 and up: turned
            bool operator==(const Key&) const = default;
        };
        struct KeyHash {
            size_t operator()(const Key& k) const;
        };

        int width_{1024}, height_{0};
        int penX_{1}, penY_{1}, shelf_{0};
        unsigned int version_{0};
        unsigned int generation_{0};
        std::vector<unsigned char> pixels_;
        std::unordered_map<Key, Glyph, KeyHash> glyphs_;

        std::pair<int, int> place(int w, int h);
    };

    // Text broken into lines no wider than `maxWidth` (infinite: only at '\n').
    struct TextLine {
        size_t begin{}, end{};// bytes of the text
        float width{};
    };
    [[nodiscard]] std::vector<TextLine> breakLines(std::string_view text, const FontFace& face, float size,
                                                   float letterSpacing, float maxWidth);
    // Width of the widest unbreakable word.
    [[nodiscard]] float widestWord(std::string_view text, const FontFace& face, float size, float letterSpacing);

    // Reads the code point at `pos` and moves `pos` past it. A malformed byte
    // reads as U+FFFD and is skipped alone.
    char32_t nextCodePoint(std::string_view text, size_t& pos);

}// namespace threepp::ui

#endif//THREEPP_UI_FONTFACE_HPP
