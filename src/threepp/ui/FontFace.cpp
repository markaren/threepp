
#include "threepp/ui/FontFace.hpp"

#include "threepp/loaders/FontLoader.hpp"
#include "threepp/ui/EmbeddedUiFonts.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr int kAtlasMaxHeight = 4096;

    std::shared_ptr<FontFace> builtIn(const char* name, const unsigned char* data, size_t size) {
        auto font = FontLoader().load(std::vector<unsigned char>(data, data + size));
        if (!font) throw std::runtime_error("ui: the built-in font cannot be read");
        font->familyName = name;
        return std::make_shared<FontFace>(*font);
    }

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

        void write(unsigned char* out, int outStride) const {
            for (int row = 0; row < h_; ++row) {
                float sum = 0.f;
                for (int col = 0; col < w_; ++col) {
                    sum += cells_[static_cast<size_t>(row) * stride_ + col];
                    out[static_cast<size_t>(row) * outStride + col] = static_cast<unsigned char>(std::lround(std::min(std::abs(sum), 1.f) * 255.f));
                }
            }
        }

    private:
        int w_, h_, stride_;
        std::vector<float> cells_;
    };

    // Moves the tops of small letters onto pixel rows. `y` is in pixels above
    // the baseline. Round letters overshoot the flat ones by a little, which at
    // this size only blurs them, so the overshoot is taken away too.
    struct RowFit {

        float xHeight, cap, fitX, fitCap, overshoot;

        RowFit(const FontFace& face, float pixelSize) {
            xHeight = face.xHeight() * pixelSize;
            cap = face.capHeight() * pixelSize;
            const bool small = pixelSize < 40.f && xHeight > 2.f && cap > xHeight + 0.05f * pixelSize;
            fitX = small ? std::round(xHeight) : xHeight;
            fitCap = small ? std::max(fitX + 1.f, std::round(cap)) : cap;
            overshoot = small ? 0.02f * pixelSize : 0.f;
        }

        [[nodiscard]] float operator()(float y) const {
            if (overshoot <= 0.f) return y;
            if (y < -overshoot) return y + overshoot;
            if (y <= 0.f) return 0.f;
            if (y < xHeight) return y * fitX / xHeight;
            const float from = xHeight + overshoot;
            if (y <= from) return fitX;
            if (y < cap) return fitX + (y - from) * (fitCap - fitX) / (cap - from);
            if (y <= cap + overshoot) return fitCap;
            return fitCap + (y - cap - overshoot);
        }
    };

}// namespace

// ---- FontFace ----------------------------------------------------------------

FontFace::FontFace(const Font& font): font_(font) {

    static unsigned int next = 0;
    id_ = ++next;

    if (font_.resolution <= 0) throw std::invalid_argument("ui::FontFace: the font has no resolution");
    const auto em = static_cast<float>(font_.resolution);
    if (font_.ascender > font_.descender) {
        ascent_ = static_cast<float>(font_.ascender) / em;
        descent_ = -static_cast<float>(font_.descender) / em;
    } else {
        ascent_ = font_.boundingBox.yMax / em;
        descent_ = -font_.boundingBox.yMin / em;
    }
    xHeight_ = outline(U'x').yMax;
    capHeight_ = outline(U'H').yMax;
}

std::shared_ptr<FontFace> FontFace::defaultRegular() {
    static const auto face = builtIn("Roboto", embedded::kRobotoRegular, embedded::kRobotoRegularSize);
    return face;
}

std::shared_ptr<FontFace> FontFace::defaultBold() {
    static const auto face = builtIn("Roboto Bold", embedded::kRobotoBold, embedded::kRobotoBoldSize);
    return face;
}

float FontFace::advance(char32_t c, float size) const { return outline(c).advance * size; }

float FontFace::width(std::string_view text, float size, float letterSpacing) const {
    float w = 0.f;
    for (size_t pos = 0; pos < text.size();) w += advance(nextCodePoint(text, pos), size) + letterSpacing;
    return w;
}

const FontFace::Outline& FontFace::outline(char32_t c) const {

    if (const auto it = outlines_.find(c); it != outlines_.end()) return it->second;

    Outline out;
    if (const auto* glyph = font_.glyphOrFallback(c)) {

        const float k = 1.f / static_cast<float>(font_.resolution);
        out.advance = static_cast<float>(glyph->ha) * k;

        // The outline is a list of words, an operation and then its points, with
        // a curve's end point ahead of its control points (see FontLoader).
        const auto& o = glyph->o;
        size_t i = 0;
        const auto point = [&] {
            const float x = utils::parseFloat(o[i]) * k;
            const float y = utils::parseFloat(o[i + 1]) * k;
            i += 2;
            return Vector2(x, y);
        };
        constexpr int kSteps = 8;
        while (i < o.size()) {
            const char op = o[i].empty() ? ' ' : o[i][0];
            ++i;
            if (op == 'm' && i + 1 < o.size()) {
                out.contours.emplace_back().push_back(point());
            } else if (op == 'l' && i + 1 < o.size()) {
                const Vector2 p = point();
                if (!out.contours.empty()) out.contours.back().push_back(p);
            } else if (op == 'q' && i + 3 < o.size()) {
                const Vector2 end = point();
                const Vector2 c1 = point();
                if (out.contours.empty()) continue;
                const Vector2 from = out.contours.back().back();
                for (int s = 1; s <= kSteps; ++s) {
                    const float t = static_cast<float>(s) / kSteps, u = 1.f - t;
                    out.contours.back().emplace_back(u * u * from.x + 2.f * u * t * c1.x + t * t * end.x,
                                                     u * u * from.y + 2.f * u * t * c1.y + t * t * end.y);
                }
            } else if (op == 'b' && i + 5 < o.size()) {
                const Vector2 end = point();
                const Vector2 c1 = point();
                const Vector2 c2 = point();
                if (out.contours.empty()) continue;
                const Vector2 from = out.contours.back().back();
                for (int s = 1; s <= kSteps; ++s) {
                    const float t = static_cast<float>(s) / kSteps, u = 1.f - t;
                    const float b0 = u * u * u, b1 = 3.f * u * u * t, b2 = 3.f * u * t * t, b3 = t * t * t;
                    out.contours.back().emplace_back(b0 * from.x + b1 * c1.x + b2 * c2.x + b3 * end.x,
                                                     b0 * from.y + b1 * c1.y + b2 * c2.y + b3 * end.y);
                }
            }
        }

        if (!out.contours.empty()) {
            out.xMin = out.yMin = std::numeric_limits<float>::max();
            out.xMax = out.yMax = std::numeric_limits<float>::lowest();
            for (const auto& contour : out.contours) {
                for (const auto& p : contour) {
                    out.xMin = std::min(out.xMin, p.x);
                    out.xMax = std::max(out.xMax, p.x);
                    out.yMin = std::min(out.yMin, p.y);
                    out.yMax = std::max(out.yMax, p.y);
                }
            }
        }
    }
    return outlines_.emplace(c, std::move(out)).first->second;
}

// ---- GlyphAtlas ----------------------------------------------------------------

size_t GlyphAtlas::KeyHash::operator()(const Key& k) const {
    size_t h = k.face;
    h = h * 1000003u + static_cast<size_t>(k.c);
    h = h * 1000003u + static_cast<size_t>(k.size);
    return h * 8u + static_cast<size_t>(k.phase);
}

std::pair<int, int> GlyphAtlas::place(int w, int h) {

    if (penX_ + w + 1 > width_) {
        penX_ = 1;
        penY_ += shelf_ + 1;
        shelf_ = 0;
    }
    if (penY_ + h + 1 > height_) {
        int grown = std::max(256, height_);
        while (penY_ + h + 1 > grown) grown *= 2;
        if (grown > kAtlasMaxHeight) {
            // Full: start over. What is on screen is painted again and comes
            // back; sizes no longer shown do not.
            glyphs_.clear();
            std::ranges::fill(pixels_, static_cast<unsigned char>(0));
            penX_ = penY_ = 1;
            shelf_ = 0;
            ++generation_;
        } else {
            height_ = grown;
            pixels_.resize(static_cast<size_t>(width_) * height_, 0);
        }
    }
    const std::pair at{penX_, penY_};
    penX_ += w + 1;
    shelf_ = std::max(shelf_, h);
    return at;
}

const GlyphAtlas::Glyph& GlyphAtlas::glyph(const FontFace& face, char32_t c, float pixelSize, int phase, bool turned) {

    const int size = static_cast<int>(std::lround(pixelSize * 8.f));
    const Key key{face.id(), c, size, phase + (turned ? 4 : 0)};
    if (const auto it = glyphs_.find(key); it != glyphs_.end()) return it->second;

    const auto& outline = face.outline(c);
    const float em = static_cast<float>(size) / 8.f;

    Glyph g;
    if (!outline.contours.empty()) {

        const RowFit fit(face, em);
        const float shift = static_cast<float>(phase) * 0.25f;
        // From the pen, in pixels, y up.
        const auto shown = [&](float x, float y) {
            const float along = x * em + shift, above = fit(y * em);
            return turned ? Vector2(-above, along) : Vector2(along, above);
        };
        const Vector2 a = shown(outline.xMin, outline.yMin), b = shown(outline.xMax, outline.yMax);
        g.left = static_cast<int>(std::floor(std::min(a.x, b.x)));
        g.top = -static_cast<int>(std::ceil(b.y));
        g.w = std::min(width_ - 2, static_cast<int>(std::ceil(std::max(a.x, b.x))) - g.left);
        g.h = std::min(kAtlasMaxHeight / 2, -static_cast<int>(std::floor(a.y)) - g.top);

        if (g.w > 0 && g.h > 0) {
            Coverage coverage(g.w, g.h);
            for (const auto& contour : outline.contours) {
                const auto at = [&](const Vector2& p) {
                    const Vector2 q = shown(p.x, p.y);
                    return Vector2(q.x - static_cast<float>(g.left), -q.y - static_cast<float>(g.top));
                };
                for (size_t i = 0; i < contour.size(); ++i) coverage.edge(at(contour[i]), at(contour[(i + 1) % contour.size()]));
            }
            const auto [x, y] = place(g.w, g.h);
            g.x = x;
            g.y = y;
            coverage.write(pixels_.data() + static_cast<size_t>(y) * width_ + x, width_);
            ++version_;
        } else {
            g.w = g.h = 0;
        }
    }
    return glyphs_.emplace(key, g).first->second;
}

// ---- Lines -----------------------------------------------------------------------

char32_t threepp::ui::nextCodePoint(std::string_view text, size_t& pos) {

    const auto byte = [&](size_t i) { return static_cast<unsigned char>(text[i]); };
    const unsigned char lead = byte(pos);
    if (lead < 0x80) {
        ++pos;
        return lead;
    }
    const size_t extra = lead >= 0xC0 && lead < 0xE0 ? 1 : lead >= 0xE0 && lead < 0xF0 ? 2
                                                   : lead >= 0xF0 && lead < 0xF8       ? 3
                                                                                       : 0;
    if (extra == 0 || pos + extra >= text.size()) {
        ++pos;
        return 0xFFFD;
    }
    char32_t c = lead & (0x3Fu >> extra);
    for (size_t i = 1; i <= extra; ++i) {
        if ((byte(pos + i) & 0xC0) != 0x80) {
            ++pos;
            return 0xFFFD;
        }
        c = c << 6 | (byte(pos + i) & 0x3Fu);
    }
    pos += extra + 1;
    return c;
}

std::vector<TextLine> threepp::ui::breakLines(std::string_view text, const FontFace& face, float size, float letterSpacing,
                                              float maxWidth) {

    std::vector<TextLine> lines;
    size_t begin = 0;    // of the line
    size_t breakEnd = 0; // where the line would end if broken at the last space
    size_t breakNext = 0;// and where the next one would begin
    float width = 0.f, widthAtBreak = 0.f;
    bool hasBreak = false;
    // A width measured as a sum of advances comes back a rounding error wider.
    const float limit = maxWidth + 0.01f;

    for (size_t pos = 0; pos < text.size();) {
        const size_t at = pos;
        const char32_t c = nextCodePoint(text, pos);
        if (c == U'\n') {
            lines.push_back({begin, at, width});
            begin = pos;
            width = 0.f;
            hasBreak = false;
            continue;
        }
        const float advance = face.advance(c, size) + letterSpacing;
        if (c == U' ') {
            breakEnd = at;
            breakNext = pos;
            widthAtBreak = width;
            hasBreak = true;
        } else if (width + advance > limit && at > begin) {
            if (hasBreak) {
                lines.push_back({begin, breakEnd, widthAtBreak});
                begin = pos = breakNext;
            } else {
                lines.push_back({begin, at, width});// a word wider than the line
                begin = pos = at;
            }
            width = 0.f;
            hasBreak = false;
            continue;
        }
        width += advance;
    }
    lines.push_back({begin, text.size(), width});
    return lines;
}

float threepp::ui::widestWord(std::string_view text, const FontFace& face, float size, float letterSpacing) {

    float widest = 0.f, word = 0.f;
    for (size_t pos = 0; pos < text.size();) {
        const char32_t c = nextCodePoint(text, pos);
        if (c == U' ' || c == U'\n') {
            word = 0.f;
            continue;
        }
        word += face.advance(c, size) + letterSpacing;
        widest = std::max(widest, word);
    }
    return widest;
}
