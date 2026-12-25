// What cartons, sacks and crates have on them: print, tape, labels, dents and wear, all in one picture with its relief and
// its gloss, so that goods of every kind share one material. The picture multiplies the colour of what it is on, which is
// in the vertices: bare board, cloth or plastic is near white in it.

#ifndef THREEPP_INDUSTRIAL_PACKAGING_HPP
#define THREEPP_INDUSTRIAL_PACKAGING_HPP

#include "threepp/math/Vector2.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace threepp {

    class Material;

}// namespace threepp

namespace threepp::industrial::build {

    // Code 128, set B: the widths of bars and spaces in turn, from the first bar, of a text of printable ASCII with
    // start, check and stop. Empty for any other text.
    std::vector<int> code128(const std::string& text);

    struct Packaging {
        // Texels along each side.
        static constexpr int kSize = 2048;

        // A rectangle of the picture, v upwards.
        struct Piece {
            float u0 = 0.f, u1 = 0.f, v0 = 0.f, v1 = 0.f;

            [[nodiscard]] Vector2 at(float s, float t) const { return {u0 + (u1 - u0) * s, v0 + (v1 - v0) * t}; }
            [[nodiscard]] Piece part(float s0, float s1, float t0, float t1) const {
                const auto a = at(s0, t0), b = at(s1, t1);
                return {a.x, b.x, a.y, b.y};
            }
        };

        // From texels, y from the top, a texel inside its edges.
        static constexpr Piece piece(int x, int y, int w, int h) {
            constexpr auto n = static_cast<float>(kSize);
            return {(static_cast<float>(x) + 1.f) / n, (static_cast<float>(x + w) - 1.f) / n, 1.f - (static_cast<float>(y + h) - 1.f) / n, 1.f - (static_cast<float>(y) + 1.f) / n};
        }

        static constexpr int kPrints = 6, kTops = 4, kLabels = 4, kPalletLabels = 2, kSacks = 3;

        // A carton's long side and its end, 0.6 and 0.4 by 0.4 m, with the same print. The tape comes down on the ends.
        static constexpr Piece side(int print) { return piece(print % 2 * 896, print / 2 * 384, 512, 384); }
        static constexpr Piece end(int print) { return piece(print % 2 * 896 + 512, print / 2 * 384, 384, 384); }
        // Its top, 0.6 x 0.4 m: the flaps meet along u.
        static constexpr Piece top(int kind) { return piece(kind * 512, 1152, 512, 384); }
        // 0.15 x 0.105 m, and 0.21 x 0.148 m for a whole pallet.
        static constexpr Piece label(int kind) { return piece(1792, kind * 192, 256, 192); }
        static constexpr Piece palletLabel(int kind) { return piece(1792, 768 + kind * 184, 256, 184); }
        // From seam to seam and down to the middle of its sides, 0.66 x 0.46 m.
        static constexpr Piece sack(int kind) { return piece(kind * 512, 1536, 512, 356); }
        // Plastic is kPlastic in it (as sRGB has it), so scratches and dust can be paler.
        static constexpr float kPlastic = 0.8f;
        static constexpr Piece crate() { return piece(1536, 1536, 512, 272); }// a side, 0.6 x 0.32 m
        static constexpr Piece lid() { return piece(1536, 1808, 360, 240); }
        static constexpr Piece card(int kind) { return piece(1896, 1808 + kind * 100, 152, 100); }// in a crate's holder
        static constexpr Piece edge() { return piece(0, 1896, 512, 16); }                         // of board, worn, along u
        static constexpr Piece strap() { return piece(0, 1916, 512, 24); }
        static constexpr Piece protector() { return piece(0, 1944, 512, 40); }
        static constexpr Piece board() { return piece(512, 1896, 256, 152); }// bare
        static constexpr Piece plain() { return piece(2008, 2012, 36, 32); } // white, flat and matte
    };

    // All with one picture, which is made for the first that asks and lives as long as one of the materials does.
    std::shared_ptr<Material> makePackagingMaterial(const char* name);

}// namespace threepp::industrial::build

#endif//THREEPP_INDUSTRIAL_PACKAGING_HPP
