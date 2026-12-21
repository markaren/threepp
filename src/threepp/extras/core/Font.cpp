
#include "threepp/extras/core/Font.hpp"
#include "threepp/extras/core/Shape.hpp"
#include "threepp/extras/core/ShapePath.hpp"
#include "threepp/math/Box2.hpp"
#include "threepp/utils/Log.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <set>
#include <utility>

using namespace threepp;

namespace {

    constinit log::Category kLog{"core.font"};

    // Once per font and character: a label may be drawn anew every frame.
    void warnMissing(const Font& font, char32_t c) {
        static std::mutex mutex;
        static std::set<std::pair<std::string, char32_t>> warned;
        const std::lock_guard lock(mutex);
        if (!warned.emplace(font.familyName, c).second) return;
        constexpr char digits[] = "0123456789ABCDEF";
        std::string code;
        for (int shift = c > 0xFFFF ? 20 : 12; shift >= 0; shift -= 4) code += digits[(c >> shift) & 0xF];
        THREEPP_LOG(kLog, Warn) << "the font " << font.familyName << " has no glyph for U+" << code
                                << ", drawn as '?'; FontLoader::load() takes a .ttf that has it";
    }

    struct FontPath {

        float offsetX{};
        ShapePath path;
    };

    FontPath createPath(char32_t c, float scale, float offsetX, float offsetY, const Font& data) {

        const auto* found = data.glyphOrFallback(c);
        if (!found) return {};
        const auto& glyph = *found;

        ShapePath path;

        float x, y, cpx, cpy, cpx1, cpy1, cpx2, cpy2;

        if (!glyph.o.empty()) {

            const auto& outline = glyph.o;

            for (unsigned i = 0, l = outline.size(); i < l;) {

                const auto& action = outline[i++];

                if (action == "m") {// moveTo
                    x = utils::parseFloat(outline[i++]) * scale + offsetX;
                    y = utils::parseFloat(outline[i++]) * scale + offsetY;

                    path.moveTo(x, y);
                } else if (action == "l") {// lineTo

                    x = utils::parseFloat(outline[i++]) * scale + offsetX;
                    y = utils::parseFloat(outline[i++]) * scale + offsetY;

                    path.lineTo(x, y);

                } else if (action == "q") {// quadraticCurveTo

                    cpx = utils::parseFloat(outline[i++]) * scale + offsetX;
                    cpy = utils::parseFloat(outline[i++]) * scale + offsetY;
                    cpx1 = utils::parseFloat(outline[i++]) * scale + offsetX;
                    cpy1 = utils::parseFloat(outline[i++]) * scale + offsetY;

                    path.quadraticCurveTo(cpx1, cpy1, cpx, cpy);

                } else if (action == "b") {// bezierCurveTo

                    cpx = utils::parseFloat(outline[i++]) * scale + offsetX;
                    cpy = utils::parseFloat(outline[i++]) * scale + offsetY;
                    cpx1 = utils::parseFloat(outline[i++]) * scale + offsetX;
                    cpy1 = utils::parseFloat(outline[i++]) * scale + offsetY;
                    cpx2 = utils::parseFloat(outline[i++]) * scale + offsetX;
                    cpy2 = utils::parseFloat(outline[i++]) * scale + offsetY;

                    path.bezierCurveTo(cpx1, cpy1, cpx2, cpy2, cpx, cpy);
                }
            }
        }

        return FontPath{static_cast<float>(glyph.ha) * scale, path};
    }

    // How far a '\n' moves the next line down, in font units: the bounding box and
    // the underline, which is how three.js lays out a typeface.json. A font that has
    // no bounding box (one read from a TTF) moves by its line height instead.
    float lineAdvance(const Font& font) {

        const auto box = font.boundingBox.yMax - font.boundingBox.yMin + static_cast<float>(font.underlineThickness);
        return box > 0.f ? box : static_cast<float>(font.lineHeight);
    }

    std::vector<ShapePath> createPaths(const std::string& text, float size, const Font& data) {

        const auto scale = size / static_cast<float>(data.resolution);
        const auto line_height = lineAdvance(data) * scale;

        std::vector<ShapePath> paths;

        float offsetX = 0, offsetY = 0;

        for (const auto c : utils::decodeUtf8(text)) {

            if (c == U'\n') {

                offsetX = 0;
                offsetY -= line_height;

            } else {

                const auto ret = createPath(c, scale, offsetX, offsetY, data);
                offsetX += ret.offsetX;
                paths.emplace_back(ret.path);
            }
        }

        return paths;
    }

    // A contour that runs the other way round is taken for a hole. One that lies outside
    // every outline of its glyph is a part of it, as the letter under the accent of U+03CE.
    void freeParts(std::vector<Shape>& shapes) {

        if (std::ranges::all_of(shapes, [](const Shape& shape) { return shape.holes.empty(); })) return;

        std::vector<Box2> outlines;
        for (const auto& shape : shapes) outlines.push_back(Box2().setFromPoints(shape.getPoints()));

        std::vector<Shape> parts;
        for (auto& shape : shapes) {
            std::erase_if(shape.holes, [&](const std::shared_ptr<Path>& hole) {
                const auto box = Box2().setFromPoints(hole->getPoints());
                if (std::ranges::any_of(outlines, [&](const Box2& outline) { return outline.containsBox(box); })) return false;
                parts.emplace_back().curves = hole->curves;
                return true;
            });
        }
        shapes.insert(shapes.end(), parts.begin(), parts.end());
    }

}// namespace

const Font::Glyph* Font::glyphOrFallback(char32_t c) const {

    if (const auto it = glyphs.find(c); it != glyphs.end()) return &it->second;
    warnMissing(*this, c);
    const auto it = glyphs.find(U'?');
    return it != glyphs.end() ? &it->second : nullptr;
}

float Font::advance(const std::string& text, float size) const {

    if (resolution <= 0) return 0.f;
    const auto scale = size / static_cast<float>(resolution);

    float widest = 0.f, line = 0.f;
    for (const auto c : utils::decodeUtf8(text)) {
        if (c == U'\n') {
            widest = std::max(widest, line);
            line = 0.f;
            continue;
        }
        auto it = glyphs.find(c);
        if (it == glyphs.end()) it = glyphs.find(U'?');
        if (it != glyphs.end()) line += static_cast<float>(it->second.ha) * scale;
    }
    return std::max(widest, line);
}

std::vector<Shape> Font::generateShapes(const std::string& text, float size) const {

    std::vector<Shape> shapes;
    const auto paths = createPaths(text, size, *this);

    for (const auto& path : paths) {

        auto pathShapes = path.toShapes();
        freeParts(pathShapes);
        shapes.insert(shapes.end(), pathShapes.begin(), pathShapes.end());
    }

    return shapes;
}

Image Font::rasterize(const std::string& text, float pixelHeight, const Color& color,
                      int supersampling, TextBox box) const {

    const std::vector<unsigned char> empty(4, 0);
    if (text.empty() || pixelHeight < 1.f) return {empty, 1, 1};

    const int ss = std::max(1, supersampling);

    // The font's line, in font units: ascender to descender, or the bounding
    // box for a typeface file that carries neither.
    float lineTop = static_cast<float>(ascender), lineBottom = static_cast<float>(descender);
    if (lineTop <= lineBottom) {
        lineTop = boundingBox.yMax;
        lineBottom = boundingBox.yMin;
    }
    const bool lineBox = box == TextBox::Line && lineTop > lineBottom && resolution > 0;

    // Scale 'size' up by ss so we rasterize at ss× the output resolution.
    const float bboxSpan = boundingBox.yMax - boundingBox.yMin + static_cast<float>(underlineThickness);
    const float lineSpan = lineBox ? lineTop - lineBottom : bboxSpan;
    const float size = (lineSpan > 0.f)
                               ? pixelHeight * static_cast<float>(ss) * static_cast<float>(resolution) / lineSpan
                               : pixelHeight * static_cast<float>(ss);

    const auto shapes = generateShapes(text, size);
    if (shapes.empty()) return {empty, 1, 1};

    struct Poly {
        std::vector<Vector2> outline;
        std::vector<std::vector<Vector2>> holes;
    };
    std::vector<Poly> polys;

    float mnX = std::numeric_limits<float>::max(), mxX = std::numeric_limits<float>::lowest();
    float mnY = std::numeric_limits<float>::max(), mxY = std::numeric_limits<float>::lowest();

    for (const auto& shape : shapes) {
        auto sp = shape.extractPoints(16);
        if (sp.shape.empty()) continue;
        for (const auto& p : sp.shape) {
            mnX = std::min(mnX, p.x);
            mxX = std::max(mxX, p.x);
            mnY = std::min(mnY, p.y);
            mxY = std::max(mxY, p.y);
        }
        for (const auto& hole : sp.holes) {
            for (const auto& p : hole) {
                mnX = std::min(mnX, p.x);
                mxX = std::max(mxX, p.x);
                mnY = std::min(mnY, p.y);
                mxY = std::max(mxY, p.y);
            }
        }
        polys.push_back({std::move(sp.shape), std::move(sp.holes)});
    }

    if (polys.empty() || mxX <= mnX || mxY <= mnY) return {empty, 1, 1};

    // High-res (super-sampled) buffer dimensions.
    const int pad = 2 * ss;
    const int hiW = static_cast<int>(std::ceil(mxX - mnX)) + 2 * pad;
    int hiH = static_cast<int>(std::ceil(mxY - mnY)) + 2 * pad;

    // Buffer row `padY` starts at y = originY: the ink's bottom edge, above a
    // margin of `pad` rows.
    float originY = mnY;
    int padY = pad;
    if (lineBox) {
        // The rows are the line's own instead, whatever the ink: ascender down
        // to descender, and as far again as createPaths moved down per '\n'.
        const float unit = size / static_cast<float>(resolution);
        const auto newlines = static_cast<float>(std::ranges::count(text, '\n'));
        originY = lineBottom * unit - newlines * lineAdvance(*this) * unit;
        padY = 0;
        const float rows = (lineTop * unit - originY) / static_cast<float>(ss);
        hiH = ss * std::max(1, static_cast<int>(std::lround(rows)));
    }

    std::vector<unsigned char> mask(static_cast<size_t>(hiW * hiH), 0);

    // Where the edges of the ring being filled cross each row; emptied again by every ring.
    std::vector<std::vector<float>> crossings(static_cast<size_t>(hiH));

    // Scanline-fill one polygon ring into `mask` at high resolution.
    // Font y-axis goes up; image rows go down, so y is flipped.
    auto rasterRing = [&](const std::vector<Vector2>& ring, unsigned char val) {
        const int n = static_cast<int>(ring.size());
        if (n < 3) return;

        // Each edge visits the rows it spans, which are few: a glyph is made of many short ones.
        int top = hiH, bottom = -1;
        for (int i = 0; i < n; i++) {
            const Vector2& a = ring[i];
            const Vector2& b = ring[(i + 1) % n];
            if (a.y == b.y) continue;
            const float lo = std::min(a.y, b.y), hi = std::max(a.y, b.y);
            // One row more on either side than it takes: the test below decides.
            const auto from = static_cast<int>(std::max(0.f, std::floor(lo - originY) + static_cast<float>(padY - 1)));
            const auto to = static_cast<int>(std::min(static_cast<float>(hiH - 1), std::ceil(hi - originY) + static_cast<float>(padY + 1)));
            for (int row = from; row <= to; row++) {
                const float fy = originY + static_cast<float>(/*hiH - 1 -*/ row - padY) + 0.5f;
                if (fy < lo || fy >= hi) continue;
                const float t = (fy - a.y) / (b.y - a.y);
                crossings[row].push_back(a.x + t * (b.x - a.x));
            }
            top = std::min(top, from);
            bottom = std::max(bottom, to);
        }

        for (int row = top; row <= bottom; row++) {
            auto& xs = crossings[row];
            std::ranges::sort(xs);
            for (size_t k = 0; k + 1 < xs.size(); k += 2) {
                const int x0 = std::max(0, static_cast<int>(xs[k] - mnX) + pad);
                const int x1 = std::min(hiW - 1, static_cast<int>(xs[k + 1] - mnX) + pad);
                for (int col = x0; col <= x1; col++) {
                    mask[row * hiW + col] = val;
                }
            }
            xs.clear();
        }
    };

    for (const auto& poly : polys) {
        rasterRing(poly.outline, 255);
        for (const auto& hole : poly.holes) rasterRing(hole, 0);
    }

    // Box-filter ss×ss blocks down to output resolution → anti-aliased alpha.
    const int imgW = hiW / ss;
    const int imgH = hiH / ss;
    const auto ssArea = static_cast<float>(ss * ss);

    const auto cr = static_cast<unsigned char>(color.r * 255.f);
    const auto cg = static_cast<unsigned char>(color.g * 255.f);
    const auto cb = static_cast<unsigned char>(color.b * 255.f);

    std::vector<unsigned char> rgba(static_cast<size_t>(imgW * imgH * 4), 0);
    for (int row = 0; row < imgH; row++) {
        for (int col = 0; col < imgW; col++) {
            int sum = 0;
            for (int dy = 0; dy < ss; dy++)
                for (int dx = 0; dx < ss; dx++)
                    sum += mask[(row * ss + dy) * hiW + (col * ss + dx)];
            const auto alpha = static_cast<unsigned char>(static_cast<float>(sum) / ssArea);
            const int i = (row * imgW + col) * 4;
            rgba[i + 0] = cr;
            rgba[i + 1] = cg;
            rgba[i + 2] = cb;
            rgba[i + 3] = alpha;
        }
    }

    return {std::move(rgba), static_cast<unsigned int>(imgW), static_cast<unsigned int>(imgH)};
}
