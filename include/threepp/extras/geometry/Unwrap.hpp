// Lays the surface of any mesh out flat, so that a picture can be put on it.
//
//   const auto flat = unwrap(*geometry);
//   Mesh::create(flat.geometry, material);  // has a uv now, and its vertices doubled along the seams
//
// The surface is cut into few pieces, each of which lies flat without being stretched more than asked for. Seams run
// through folds rather than over ridges where there is a choice. No two places share a spot on the sheet, no piece is
// mirrored, and all have the same number of texels to a unit of length, unless there is to be more detail in some.
//
// So one that is far longer than the others, such as a strap, is cut across: it would make the picture coarser for all of
// them. That can only be done between its triangles, and thinGeometry() leaves a straight strap with triangles as long as it
// is. One that is about all there is stays whole.

#ifndef THREEPP_UNWRAP_HPP
#define THREEPP_UNWRAP_HPP

#include <memory>
#include <vector>

namespace threepp {

    class BufferGeometry;

    struct UnwrapOptions {
        // How much longer or shorter a length on the sheet may be than on the surface, for all but a twentieth of a piece.
        // Less stretch is more pieces.
        float stretch = 1.3f;
        // Texels along the sheet, and how many of them stay free between two pieces.
        int size = 2048;
        float margin = 4.f;
        // One number per triangle, if given: a seam runs wherever two that differ meet.
        std::vector<int> parts;
        // One number above 0 per vertex, if given: so many times as many texels to a unit of length. A piece has one scale for
        // all of it, so a seam runs where two of them meet that differ by about a half or more.
        std::vector<float> detail;
    };

    struct Unwrapped {
        // The same triangles in the same order, with an index and a uv. Every other attribute is as it was.
        std::shared_ptr<BufferGeometry> geometry;
        std::vector<int> pieces;           // of each triangle
        std::vector<unsigned int> vertices;// which of the old ones each vertex was
        int count = 0;                     // of pieces
        float density = 0.f;               // texels to a unit of length, where the detail is 1
        float used = 0.f;                  // the share of the sheet that is covered
    };

    // Throws std::invalid_argument if there is nothing to unwrap, the options make no sense or the sheet is too small for
    // that many pieces.
    [[nodiscard]] Unwrapped unwrap(const BufferGeometry& geometry, const UnwrapOptions& options = {});

}// namespace threepp

#endif//THREEPP_UNWRAP_HPP
