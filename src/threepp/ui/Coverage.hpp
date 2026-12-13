// How much of each pixel a filled polygon covers: what letters and SVG pictures
// are cut from.

#ifndef THREEPP_UI_COVERAGE_HPP
#define THREEPP_UI_COVERAGE_HPP

#include "threepp/math/Vector2.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace threepp::ui {

    // Exact area coverage of a polygon: each edge adds the area to its right in
    // the pixels it crosses, and a running sum along the row turns that into
    // coverage (the method of font-rs and stb_truetype 2).
    class Coverage {

    public:
        Coverage(int w, int h): w_(w), h_(h), stride_(w + 2), cells_(static_cast<size_t>(stride_) * h, 0.f) {}

        void edge(Vector2 a, Vector2 b) {

            if (a.y == b.y) return;
            float dir = 1.f;
            if (a.y > b.y) {
                std::swap(a, b);
                dir = -1.f;
            }
            const float slope = (b.x - a.x) / (b.y - a.y);
            float x = a.x;
            if (a.y < 0.f) x -= a.y * slope;
            const int last = std::min(h_, static_cast<int>(std::ceil(b.y)));
            for (int row = std::max(0, static_cast<int>(a.y)); row < last; ++row) {
                float* cells = cells_.data() + static_cast<size_t>(row) * stride_;
                const float dy = std::min(static_cast<float>(row + 1), b.y) - std::max(static_cast<float>(row), a.y);
                const float next = x + slope * dy;
                const float d = dy * dir;
                const float x0 = std::clamp(std::min(x, next), 0.f, static_cast<float>(w_));
                const float x1 = std::clamp(std::max(x, next), 0.f, static_cast<float>(w_));
                const float floor0 = std::floor(x0);
                const int i0 = static_cast<int>(floor0);
                const float ceil1 = std::ceil(x1);
                const int i1 = static_cast<int>(ceil1);
                if (i1 <= i0 + 1) {
                    const float mid = 0.5f * (x0 + x1) - floor0;
                    cells[i0] += d - d * mid;
                    cells[i0 + 1] += d * mid;
                } else {
                    const float s = 1.f / (x1 - x0);
                    const float f0 = x0 - floor0;
                    const float a0 = 0.5f * s * (1.f - f0) * (1.f - f0);
                    const float f1 = x1 - ceil1 + 1.f;
                    const float am = 0.5f * s * f1 * f1;
                    cells[i0] += d * a0;
                    if (i1 == i0 + 2) {
                        cells[i0 + 1] += d * (1.f - a0 - am);
                    } else {
                        const float a1 = s * (1.5f - f0);
                        cells[i0 + 1] += d * (a1 - a0);
                        for (int i = i0 + 2; i < i1 - 1; ++i) cells[i] += d * s;
                        const float a2 = a1 + static_cast<float>(i1 - i0 - 3) * s;
                        cells[i1 - 1] += d * (1.f - a2 - am);
                    }
                    cells[i1] += d * am;
                }
                x = next;
            }
        }

        // Hands every pixel with something in it to take(column, row, 0..1). Where
        // the polygons overlap they count once, or with `evenOdd` every other time.
        template<class Take>
        void each(bool evenOdd, Take&& take) const {
            for (int row = 0; row < h_; ++row) {
                float sum = 0.f;
                for (int col = 0; col < w_; ++col) {
                    sum += cells_[static_cast<size_t>(row) * stride_ + col];
                    float covered = std::abs(sum);
                    if (evenOdd) {
                        covered = std::fmod(covered, 2.f);
                        if (covered > 1.f) covered = 2.f - covered;
                    }
                    if (covered > 0.f) take(col, row, std::min(covered, 1.f));
                }
            }
        }

    private:
        int w_, h_, stride_;
        std::vector<float> cells_;
    };

}// namespace threepp::ui

#endif//THREEPP_UI_COVERAGE_HPP
