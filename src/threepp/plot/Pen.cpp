#include "Internal.hpp"

#include "threepp/textures/Texture.hpp"

#include <cstring>

using namespace threepp;
using namespace threepp::plot;

namespace {

    struct Run {
        std::string text;
        float rise;// of the baseline, in parts of the size
        float size;// in parts of the size
    };

    constexpr float kSmall = 0.72f, kUp = 0.38f, kDown = -0.17f;

    // Parts text into what stands on the line, above it and below it. Superscript and
    // subscript digits that a font may not have are written as raised and lowered ones.
    std::vector<Run> runs(std::string_view text) {

        std::vector<Run> out;
        const auto put = [&](std::string_view s, float rise, float size) {
            if (s.empty()) return;
            if (!out.empty() && out.back().rise == rise) out.back().text += s;
            else out.push_back({std::string(s), rise, size});
        };

        size_t from = 0;
        for (size_t pos = 0; pos < text.size();) {
            const char c = text[pos];
            if ((c == '^' || c == '_') && pos + 1 < text.size() && text[pos + 1] == '{') {
                if (const size_t close = text.find('}', pos + 2); close != std::string_view::npos) {
                    put(text.substr(from, pos - from), 0.f, 1.f);
                    put(text.substr(pos + 2, close - pos - 2), c == '^' ? kUp : kDown, kSmall);
                    pos = from = close + 1;
                    continue;
                }
            }
            const size_t here = pos;
            const char32_t ch = ui::nextCodePoint(text, pos);
            std::string_view plain;
            const bool low = ch >= 0x2080 && ch <= 0x208b;
            if (ch >= 0x2080 && ch <= 0x2089) plain = std::string_view("0123456789").substr(ch - 0x2080, 1);
            else if (ch == 0x2070 || (ch >= 0x2074 && ch <= 0x2079)) plain = std::string_view("0123456789").substr(ch - 0x2070, 1);
            else if (ch == 0x00b9) plain = "1";
            else if (ch == 0x00b2) plain = "2";
            else if (ch == 0x00b3) plain = "3";
            else if (ch == 0x207b || ch == 0x208b) plain = "\xE2\x88\x92";
            if (!plain.empty()) {
                put(text.substr(from, here - from), 0.f, 1.f);
                put(plain, low ? kDown : kUp, kSmall);
                from = pos;
            }
        }
        put(text.substr(from), 0.f, 1.f);
        return out;
    }

    class PainterPen: public Pen {

    public:
        explicit PainterPen(Painter& painter): painter_(painter) {}

        void box(const Rect& rect, const Rgba& fill, const Radii& radii, const Rgba& border, float borderWidth) override {
            ui::BoxPaint paint;
            paint.fill = fill;
            paint.radii = radii;
            paint.border = border;
            paint.borderWidth = borderWidth;
            painter_.box(rect, paint);
        }

        void stroke(const Points& points, float width, const Rgba& color, Dash dash) override {
            if (dash == Dash::Solid) {
                painter_.polyline(points, width, color);
                return;
            }
            for (const auto& piece : dashed(points, dash, width)) painter_.polyline(piece, width, color);
        }

        void stroke(const Points& points, float width, const std::vector<Rgba>& colors) override { painter_.polyline(points, width, colors); }

        void glow(const std::vector<Points>& lines, float reach, const Rgba& color, Glow& kept) override {

            // Of everything that is near, the nearest counts. Drawn piece by piece, the light
            // would add up wherever the line bends.
            std::uint64_t key = 1469598103934665603ull;
            const auto add = [&](const void* data, size_t size) {
                for (size_t i = 0; i < size; ++i) key = (key ^ static_cast<const unsigned char*>(data)[i]) * 1099511628211ull;
            };
            const float d = painter_.scale();
            const Rect clip = painter_.clip();
            for (const auto& line : lines) add(line.data(), line.size() * sizeof(Vector2));
            for (const float v : {reach, d, color.r, color.g, color.b, color.a, clip.x, clip.y, clip.w, clip.h}) add(&v, sizeof(v));

            if (key != kept.key) {
                kept.key = key;
                kept.pixels = {};
                float x0 = 1.0e9f, y0 = 1.0e9f, x1 = -1.0e9f, y1 = -1.0e9f;
                for (const auto& line : lines) {
                    for (const auto& p : line) {
                        x0 = std::min(x0, p.x);
                        y0 = std::min(y0, p.y);
                        x1 = std::max(x1, p.x);
                        y1 = std::max(y1, p.y);
                    }
                }
                kept.rect = Rect{x0 - reach, y0 - reach, x1 - x0 + 2.f * reach, y1 - y0 + 2.f * reach}.intersect(clip);
                // It is soft, so a third of the pixels will do.
                const float s = d / 3.f;
                const int w = static_cast<int>(std::ceil(kept.rect.w * s)), h = static_cast<int>(std::ceil(kept.rect.h * s));
                if (w < 1 || h < 1 || w > 4096 || h > 4096) return;
                kept.rect.w = static_cast<float>(w) / s;
                kept.rect.h = static_cast<float>(h) / s;
                std::vector<float> near(static_cast<size_t>(w) * h, reach * reach);
                for (const auto& line : lines) {
                    for (size_t i = 0; i < line.size(); ++i) {
                        const Vector2 &a = line[i], &b = line[std::min(i + 1, line.size() - 1)];
                        const float ex = b.x - a.x, ey = b.y - a.y, length2 = ex * ex + ey * ey;
                        const int i0 = std::max(0, static_cast<int>((std::min(a.x, b.x) - reach - kept.rect.x) * s)), i1 = std::min(w - 1, static_cast<int>((std::max(a.x, b.x) + reach - kept.rect.x) * s));
                        const int j0 = std::max(0, static_cast<int>((std::min(a.y, b.y) - reach - kept.rect.y) * s)), j1 = std::min(h - 1, static_cast<int>((std::max(a.y, b.y) + reach - kept.rect.y) * s));
                        for (int j = j0; j <= j1; ++j) {
                            const float py = kept.rect.y + (static_cast<float>(j) + 0.5f) / s - a.y;
                            for (int k = i0; k <= i1; ++k) {
                                const float px = kept.rect.x + (static_cast<float>(k) + 0.5f) / s - a.x;
                                const float t = length2 > 0.f ? std::clamp((px * ex + py * ey) / length2, 0.f, 1.f) : 0.f;
                                const float qx = px - ex * t, qy = py - ey * t;
                                float& n = near[static_cast<size_t>(j) * w + k];
                                n = std::min(n, qx * qx + qy * qy);
                            }
                        }
                    }
                }
                kept.pixels = {w, h, std::vector<unsigned char>(near.size() * 4), nullptr};
                for (size_t i = 0; i < near.size(); ++i) {
                    const float f = 1.f - std::sqrt(near[i]) / reach, g = std::max(0.f, 1.f - 2.6f * (1.f - f));
                    const std::uint32_t c = color.faded(0.22f * f * f + 0.34f * g * g).packed();
                    std::memcpy(&kept.pixels.rgba[i * 4], &c, 4);
                }
            }
            if (kept.pixels.w > 0) image(kept.rect, kept.pixels);
        }

        void band(const Points& above, const Points& below, const std::pair<float, float>& between, const Rgba& first, const Rgba& second, bool upright) override {
            painter_.band(above, below, between, first, second, upright);
        }

        void triangle(const Vector2& a, const Vector2& b, const Vector2& c, const Rgba& fill) override { painter_.triangle(a, b, c, fill); }

        void polygon(const Points& outline, const Rgba& fill) override {
            // Cut into slices at the heights of its corners. Slices share no pixel, so
            // a translucent one shows no seams, as it would cut into triangles.
            std::vector<float> heights;
            for (const auto& p : outline) heights.push_back(p.y);
            std::sort(heights.begin(), heights.end());
            heights.erase(std::unique(heights.begin(), heights.end()), heights.end());
            struct Side {
                float top, bottom;// x there
            };
            std::vector<Side> sides;
            for (size_t i = 0; i + 1 < heights.size(); ++i) {
                const float y0 = heights[i], y1 = heights[i + 1], middle = 0.5f * (y0 + y1);
                sides.clear();
                for (size_t k = 0; k < outline.size(); ++k) {
                    const Vector2 &a = outline[k], &b = outline[(k + 1) % outline.size()];
                    if ((a.y <= middle) == (b.y <= middle)) continue;
                    const float slope = (b.x - a.x) / (b.y - a.y);
                    sides.push_back({a.x + slope * (y0 - a.y), a.x + slope * (y1 - a.y)});
                }
                std::sort(sides.begin(), sides.end(), [](const Side& a, const Side& b) { return a.top + a.bottom < b.top + b.bottom; });
                for (size_t k = 0; k + 1 < sides.size(); k += 2) {
                    painter_.band({{sides[k].top, y0}, {sides[k].bottom, y1}}, {{sides[k + 1].top, y0}, {sides[k + 1].bottom, y1}}, {0.f, 1.f}, fill, fill, true);
                }
            }
        }

        void marker(Marker shape, const Vector2& at, float radius, const Rgba& fill, float ring, const Rgba& ringColor) override {
            painter_.marker(shape, at, radius, fill, ring, ringColor);
        }

        void sector(const Vector2& center, float inner, float outer, float from, float to, const Rgba& fill) override {
            painter_.arc(center, outer, outer - inner, from, to, fill);
        }

        void image(const Rect& rect, const Pixels& pixels) override {
            if (pixels.w <= 0 || pixels.h <= 0) return;
            if (!pixels.texture) {
                // A texture's first row is the bottom of the picture.
                std::vector<unsigned char> turned(pixels.rgba.size());
                const size_t row = static_cast<size_t>(pixels.w) * 4;
                for (int y = 0; y < pixels.h; ++y) std::memcpy(turned.data() + row * (pixels.h - 1 - y), pixels.rgba.data() + row * y, row);
                pixels.texture = Texture::create(Image(std::move(turned), pixels.w, pixels.h));
                pixels.texture->generateMipmaps = false;
                pixels.texture->minFilter = pixels.texture->magFilter = Filter::Linear;
                pixels.texture->wrapS = pixels.texture->wrapT = TextureWrapping::ClampToEdge;
                pixels.texture->needsUpdate();
            }
            painter_.image(rect, pixels.texture);
        }

        void shadow(const Rect& rect, float radius, float blur, const Rgba& color) override {
            painter_.shadow(rect, {radius, radius, radius, radius}, 0.f, blur * 0.25f, blur, 0.f, color);
        }

        void glyphs(std::string_view text, float x, float baseline, float size, const Rgba& color, bool bold, bool upwards) override {
            if (upwards) painter_.textUp(text, x, baseline, face(bold), size, color);
            else painter_.text(text, x, baseline, face(bold), size, color);
        }

        void clip(const Rect& rect) override { painter_.pushClip(rect); }
        void unclip() override { painter_.popClip(); }
        void fade(float opacity) override { painter_.pushOpacity(opacity); }
        void unfade() override { painter_.popOpacity(); }
        [[nodiscard]] float density() const override { return painter_.scale(); }

    private:
        Painter& painter_;
    };

}// namespace

std::unique_ptr<Pen> threepp::plot::makePainterPen(Painter& painter) { return std::make_unique<PainterPen>(painter); }

float Pen::textWidth(std::string_view text, float size, bool bold) const {
    float w = 0.f;
    for (const auto& run : runs(text)) w += face(bold).width(run.text, size * run.size);
    return w;
}

void Pen::text(std::string_view text, float x, float baseline, float size, const Rgba& color, Align align, bool bold) {
    if (align != Align::Left) x -= textWidth(text, size, bold) * (align == Align::Center ? 0.5f : 1.f);
    for (const auto& run : runs(text)) {
        glyphs(run.text, x, baseline - run.rise * size, size * run.size, color, bold, false);
        x += face(bold).width(run.text, size * run.size);
    }
}

void Pen::textUp(std::string_view text, float x, float y, float size, const Rgba& color, Align align, bool bold) {
    if (align != Align::Left) y += textWidth(text, size, bold) * (align == Align::Center ? 0.5f : 1.f);
    for (const auto& run : runs(text)) {
        glyphs(run.text, x - run.rise * size, y, size * run.size, color, bold, true);
        y -= face(bold).width(run.text, size * run.size);
    }
}

std::string Pen::fitted(const std::string& text, float size, float width, bool bold) const {
    if (textWidth(text, size, bold) <= width) return text;
    const std::string dots = "\xE2\x80\xA6";
    std::string out;
    for (size_t pos = 0; pos < text.size();) {
        const size_t from = pos;
        ui::nextCodePoint(text, pos);
        const std::string longer = out + text.substr(from, pos - from);
        if (textWidth(longer + dots, size, bold) > width) break;
        out = longer;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out.empty() ? out : out + dots;
}

std::vector<Points> threepp::plot::dashed(const Points& points, Dash dash, float width) {

    const float w = std::max(width, 1.f);
    std::vector<float> pattern;// drawn, left out, drawn ...; round caps add a width to what is drawn
    switch (dash) {
        case Dash::Dashed: pattern = {4.f * w, 3.5f * w}; break;
        case Dash::Dotted: pattern = {0.01f * w, 2.4f * w}; break;
        case Dash::DashDot: pattern = {5.f * w, 3.f * w, 0.01f * w, 3.f * w}; break;
        default: return {points};
    }

    std::vector<Points> out;
    size_t part = 0;
    float left = pattern[0];
    bool on = true;
    if (!points.empty()) out.push_back({points.front()});
    for (size_t i = 0; i + 1 < points.size(); ++i) {
        const Vector2 &a = points[i], &b = points[i + 1];
        const Vector2 d = b - a;
        const float length = std::sqrt(d.x * d.x + d.y * d.y);
        if (!(length > 0.f) || length > 1.0e5f) continue;
        float at = 0.f;
        while (length - at > left) {
            at += left;
            const Vector2 p = a + d * (at / length);
            if (on) out.back().push_back(p);
            else out.push_back({p});
            on = !on;
            part = (part + 1) % pattern.size();
            left = pattern[part];
        }
        left -= length - at;
        if (on) out.back().push_back(b);
    }
    if (!out.empty() && out.back().size() < 2) out.pop_back();
    return out;
}
