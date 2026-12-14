// Figures as files: PNG through stb, and SVG and PDF written here. Both of those
// take the letters as outlines, so they look the same without the font, and a
// publisher has no font to ask for.

#include "Internal.hpp"

#include "stb_image_write.h"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace threepp;
using namespace threepp::plot;

// stb_image_write.h has it, and does not say so.
extern "C" unsigned char* stbi_zlib_compress(unsigned char* data, int data_len, int* out_len, int quality);

namespace {

    constexpr float kPi = 3.14159265f;

    // A number with no more digits than show.
    std::string num(double v, int decimals = 2) {
        char buffer[64];
        if (!std::isfinite(v)) v = 0;
        v = std::clamp(v, -1.0e9, 1.0e9);
        const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer), v, std::chars_format::fixed, decimals);
        std::string s(buffer, end);
        if (s.find('.') != std::string::npos) {
            while (s.back() == '0') s.pop_back();
            if (s.back() == '.') s.pop_back();
        }
        return s == "-0" ? "0" : s;
    }

    std::vector<unsigned char> deflate(const void* data, size_t size) {
        int length = 0;
        // stb wants it writable and does not write to it.
        auto* out = stbi_zlib_compress(static_cast<unsigned char*>(const_cast<void*>(data)), static_cast<int>(size), &length, 9);
        std::vector<unsigned char> result(out, out + length);
        std::free(out);
        return result;
    }

    Points markerOutline(Marker shape, const Vector2& at, float r) {
        const auto around = [&](int n, float turn, float radius, float inner = 0.f) {
            Points p;
            const int count = inner > 0.f ? 2 * n : n;
            for (int i = 0; i < count; ++i) {
                const float a = turn + 2.f * kPi * static_cast<float>(i) / static_cast<float>(count);
                const float k = inner > 0.f && i % 2 == 1 ? inner : radius;
                p.emplace_back(at.x + k * std::cos(a), at.y + k * std::sin(a));
            }
            return p;
        };
        switch (shape) {
            case Marker::Square: return around(4, kPi / 4.f, 0.886f * r * std::sqrt(2.f));
            case Marker::Diamond: return around(4, 0.f, 1.2f * r);
            case Marker::TriangleUp: return around(3, -kPi / 2.f, 1.2f * r);
            case Marker::TriangleDown: return around(3, kPi / 2.f, 1.2f * r);
            case Marker::Star: return around(5, -kPi / 2.f, 1.2f * r, 0.46f * r);
            case Marker::Hexagon: return around(6, -kPi / 2.f, r);
            case Marker::Plus:
            case Marker::Cross: {
                const float b = 0.27f * r;
                Points p{{-b, -r}, {b, -r}, {b, -b}, {r, -b}, {r, b}, {b, b}, {b, r}, {-b, r}, {-b, b}, {-r, b}, {-r, -b}, {-b, -b}};
                const float k = std::sqrt(0.5f);
                for (auto& q : p) {
                    if (shape == Marker::Cross) q = Vector2((q.x - q.y) * k, (q.x + q.y) * k);
                    q = q + at;
                }
                return p;
            }
            default: return {};
        }
    }

    // What SVG and PDF have in common: everything is a path that is filled or stroked.
    class PathPen: public FilePen {

    public:
        struct Paint {
            Rgba fill{};
            Rgba stroke{};
            float width{0};
            Dash dash{Dash::Solid};
            // With `second`, the fill goes to it along `along`.
            std::optional<Rgba> second{};
            std::pair<Vector2, Vector2> along{};
        };

        struct Path {
            struct Op {
                char kind;// m, l, c or z, as PDF has them
                std::array<Vector2, 3> p{};
            };
            std::vector<Op> ops;

            void move(const Vector2& p) { ops.push_back({'m', {p}}); }
            void line(const Vector2& p) { ops.push_back({'l', {p}}); }
            void curve(const Vector2& a, const Vector2& b, const Vector2& p) { ops.push_back({'c', {a, b, p}}); }
            void close() { ops.push_back({'z'}); }
            void polyline(const Points& points) {
                for (size_t i = 0; i < points.size(); ++i) {
                    if (i == 0) move(points[i]);
                    else line(points[i]);
                }
            }
            void polygon(const Points& points) {
                polyline(points);
                if (!points.empty()) close();
            }
            // Part of a circle, as curves of at most a quarter.
            void arc(const Vector2& c, float r, float from, float to, bool start) {
                const int n = std::max(1, static_cast<int>(std::ceil(std::abs(to - from) / (kPi / 2.f) - 1.0e-4f)));
                const float step = (to - from) / static_cast<float>(n), k = 4.f / 3.f * std::tan(step / 4.f);
                const auto at = [&](float a) { return Vector2(c.x + r * std::cos(a), c.y + r * std::sin(a)); };
                if (start) move(at(from));
                else line(at(from));
                for (int i = 0; i < n; ++i) {
                    const float a = from + step * static_cast<float>(i), b = a + step;
                    const Vector2 pa = at(a), pb = at(b);
                    curve({pa.x - k * r * std::sin(a), pa.y + k * r * std::cos(a)}, {pb.x + k * r * std::sin(b), pb.y - k * r * std::cos(b)}, pb);
                }
            }
        };

        virtual void draw(const Path& path, const Paint& paint) = 0;

        void box(const Rect& r, const Rgba& fill, const Radii& radii, const Rgba& border, float borderWidth) override {
            if (r.w <= 0.f || r.h <= 0.f) return;
            const Rect b = r.inset(border.a > 0.f ? borderWidth * 0.5f : 0.f);
            Path path;
            const float most = std::min(b.w, b.h) * 0.5f;
            const std::array<Vector2, 4> corner{Vector2{b.x, b.y}, Vector2{b.right(), b.y}, Vector2{b.right(), b.bottom()}, Vector2{b.x, b.bottom()}};
            for (int i = 0; i < 4; ++i) {
                const float k = std::min(radii[i], most);
                if (k <= 0.f) {
                    if (i == 0) path.move(corner[i]);
                    else path.line(corner[i]);
                    continue;
                }
                const Vector2 c{corner[i].x + (i == 0 || i == 3 ? k : -k), corner[i].y + (i < 2 ? k : -k)};
                const float from = kPi * (1.f + 0.5f * static_cast<float>(i));
                path.arc(c, k, from, from + kPi * 0.5f, i == 0);
            }
            path.close();
            draw(path, {.fill = fill, .stroke = border, .width = border.a > 0.f ? borderWidth : 0.f});
        }

        void stroke(const Points& points, float width, const Rgba& color, Dash dash) override {
            if (points.size() < 2) return;
            Path path;
            path.polyline(points);
            draw(path, {.stroke = color, .width = width, .dash = dash});
        }

        void stroke(const Points& points, float width, const std::vector<Rgba>& colors) override {
            // As many pieces of one colour as there are steps that show.
            for (size_t i = 0; i + 1 < points.size();) {
                const Rgba color = colors[i].mix(colors[i + 1], 0.5f);
                const auto near = [&](const Rgba& c) { return std::abs(c.r - color.r) + std::abs(c.g - color.g) + std::abs(c.b - color.b) < 0.03f; };
                Points run{points[i]};
                do {
                    run.push_back(points[++i]);
                } while (i + 1 < points.size() && near(colors[i].mix(colors[i + 1], 0.5f)));
                stroke(run, width, color, Dash::Solid);
            }
        }

        void glow(const std::vector<Points>& lines, float reach, const Rgba& color, Glow&) override {
            // Wide lines under narrower ones, each as opaque as makes the sum fall off as the
            // picture does (PainterPen).
            constexpr int steps = 14;
            float before = 0.f;
            for (int i = 0; i < steps; ++i) {
                const float f = (static_cast<float>(i) + 0.5f) / steps, g = std::max(0.f, 1.f - 2.6f * (1.f - f));
                const float all = color.a * (0.22f * f * f + 0.34f * g * g);
                const Rgba layer = color.withAlpha((all - before) / (1.f - before));
                before = all;
                for (const auto& line : lines) stroke(line, 2.f * reach * (1.f - static_cast<float>(i) / steps), layer, Dash::Solid);
            }
        }

        void band(const Points& above, const Points& below, const std::pair<float, float>& between, const Rgba& first, const Rgba& second, bool upright) override {
            if (above.size() < 2 || above.size() != below.size()) return;
            Points outline = above;
            outline.insert(outline.end(), below.rbegin(), below.rend());
            Path path;
            path.polygon(outline);
            Paint paint{.fill = first};
            if (!(first == second)) {
                paint.second = second;
                if (upright) paint.along = {Vector2(between.first, 0.f), Vector2(between.second, 0.f)};
                else paint.along = {Vector2(0.f, between.first), Vector2(0.f, between.second)};
            }
            draw(path, paint);
        }

        void polygon(const Points& outline, const Rgba& fill) override {
            Path path;
            path.polygon(outline);
            draw(path, {.fill = fill});
        }

        void triangle(const Vector2& a, const Vector2& b, const Vector2& c, const Rgba& fill) override { polygon({a, b, c}, fill); }

        void marker(Marker shape, const Vector2& at, float radius, const Rgba& fill, float ring, const Rgba& ringColor) override {
            Path path;
            if (shape == Marker::Circle) {
                path.arc(at, radius, 0.f, 2.f * kPi, true);
                path.close();
            } else {
                path.polygon(markerOutline(shape, at, radius));
            }
            if (ring > 0.f && ringColor.a > 0.f) draw(path, {.fill = ringColor, .stroke = ringColor, .width = 2.f * ring});
            draw(path, {.fill = fill});
        }

        void sector(const Vector2& center, float inner, float outer, float from, float to, const Rgba& fill) override {
            Path path;
            path.arc(center, outer, from, to, true);
            if (inner > 0.f) path.arc(center, inner, to, from, false);
            else path.line(center);
            path.close();
            draw(path, {.fill = fill});
        }

        // A file is not hovered over, and nothing in it casts a shadow.
        void shadow(const Rect&, float, float, const Rgba&) override {}

        void glyphs(std::string_view text, float x, float baseline, float size, const Rgba& color, bool bold, bool upwards) override {
            Path path;
            const auto& f = face(bold);
            for (size_t pos = 0; pos < text.size();) {
                const auto& outline = f.outline(ui::nextCodePoint(text, pos));
                for (const auto& contour : outline.contours) {
                    Points points;
                    for (const auto& p : contour) {
                        if (upwards) points.emplace_back(x - p.y * size, baseline - p.x * size);
                        else points.emplace_back(x + p.x * size, baseline - p.y * size);
                    }
                    path.polygon(points);
                }
                if (upwards) baseline -= outline.advance * size;
                else x += outline.advance * size;
            }
            if (!path.ops.empty()) draw(path, {.fill = color});
        }

        [[nodiscard]] float density() const override { return 3.f; }

    protected:
        static std::vector<float> pattern(const Paint& paint) {
            const float w = std::max(paint.width, 1.f);
            switch (paint.dash) {
                case Dash::Dashed: return {4.f * w, 3.5f * w};
                case Dash::Dotted: return {0.01f * w, 2.4f * w};
                case Dash::DashDot: return {5.f * w, 3.f * w, 0.01f * w, 3.f * w};
                default: return {};
            }
        }
    };

    // ---- SVG ------------------------------------------------------------------

    class SvgPen: public PathPen {

    public:
        SvgPen(float width, float height): width_(width), height_(height) {}

        void draw(const Path& path, const Paint& paint) override {
            std::string d;
            for (const auto& op : path.ops) {
                if (op.kind == 'z') {
                    d += 'Z';
                    continue;
                }
                d += op.kind == 'm' ? 'M' : op.kind == 'l' ? 'L' : 'C';
                for (int i = 0; i < (op.kind == 'c' ? 3 : 1); ++i) d += (i ? " " : "") + num(op.p[i].x) + " " + num(op.p[i].y);
            }
            body_ += "<path d=\"" + d + "\"";
            if (paint.second) {
                const std::string id = "g" + std::to_string(++ids_);
                defs_ += "<linearGradient id=\"" + id + "\" gradientUnits=\"userSpaceOnUse\" x1=\"" + num(paint.along.first.x) + "\" y1=\"" + num(paint.along.first.y) +
                         "\" x2=\"" + num(paint.along.second.x) + "\" y2=\"" + num(paint.along.second.y) + "\"><stop" + color("stop-color", "stop-opacity", paint.fill) +
                         "/><stop offset=\"1\"" + color("stop-color", "stop-opacity", *paint.second) + "/></linearGradient>\n";
                body_ += " fill=\"url(#" + id + ")\"";
            } else {
                body_ += paint.fill.a > 0.f ? color("fill", "fill-opacity", paint.fill) : " fill=\"none\"";
            }
            if (paint.width > 0.f && paint.stroke.a > 0.f) {
                body_ += color("stroke", "stroke-opacity", paint.stroke) + " stroke-width=\"" + num(paint.width) + "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"";
                if (const auto p = pattern(paint); !p.empty()) {
                    body_ += " stroke-dasharray=\"";
                    for (size_t i = 0; i < p.size(); ++i) body_ += (i ? " " : "") + num(p[i]);
                    body_ += "\"";
                }
            }
            body_ += "/>\n";
        }

        void image(const Rect& rect, const Pixels& pixels) override {
            if (pixels.w <= 0 || pixels.h <= 0) return;
            const auto png = encodePng(pixels.rgba, pixels.w, pixels.h);
            static const char* letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string base64;
            base64.reserve(png.size() * 4 / 3 + 4);
            for (size_t i = 0; i < png.size(); i += 3) {
                std::uint32_t v = 0;
                for (size_t k = 0; k < 3; ++k) v = v << 8 | (i + k < png.size() ? png[i + k] : 0u);
                for (size_t k = 0; k < 4; ++k) base64 += i + k > png.size() ? '=' : letters[v >> (18 - 6 * k) & 63u];
            }
            body_ += "<image x=\"" + num(rect.x) + "\" y=\"" + num(rect.y) + "\" width=\"" + num(rect.w) + "\" height=\"" + num(rect.h) +
                     "\" preserveAspectRatio=\"none\" href=\"data:image/png;base64," + base64 + "\"/>\n";
        }

        void clip(const Rect& r) override {
            const std::string id = "c" + std::to_string(++ids_);
            defs_ += "<clipPath id=\"" + id + "\"><rect x=\"" + num(r.x) + "\" y=\"" + num(r.y) + "\" width=\"" + num(r.w) + "\" height=\"" + num(r.h) + "\"/></clipPath>\n";
            body_ += "<g clip-path=\"url(#" + id + ")\">\n";
        }
        void unclip() override { body_ += "</g>\n"; }

        std::string finish() override {
            return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" + num(width_) + "\" height=\"" + num(height_) + "\" viewBox=\"0 0 " + num(width_) + " " + num(height_) +
                   "\">\n<defs>\n" + defs_ + "</defs>\n" + body_ + "</svg>\n";
        }

    private:
        float width_, height_;
        std::string defs_, body_;
        int ids_{0};

        static std::string color(const char* name, const char* opacity, const Rgba& c) {
            char hex[8];
            const auto p = c.packed();
            std::snprintf(hex, sizeof(hex), "#%06x", static_cast<unsigned int>((p & 255u) << 16 | (p & 0xff00u) | (p >> 16 & 255u)));
            std::string s = std::string(" ") + name + "=\"" + hex + "\"";
            if (c.a < 0.999f) s += std::string(" ") + opacity + "=\"" + num(c.a, 3) + "\"";
            return s;
        }
    };

    // ---- PDF ------------------------------------------------------------------

    class PdfPen: public PathPen {

    public:
        // One unit is 0.75 points, as a pixel of CSS.
        PdfPen(float width, float height): width_(width * 0.75f), height_(height * 0.75f) {
            body_ = "0.75 0 0 -0.75 0 " + num(height_) + " cm\n1 J 1 j\n";
        }

        void draw(const Path& path, const Paint& paint) override {

            const bool fills = paint.fill.a > 0.f || (paint.second && paint.second->a > 0.f), strokes = paint.width > 0.f && paint.stroke.a > 0.f;
            if (!fills && !strokes) return;

            std::string d;
            for (const auto& op : path.ops) {
                if (op.kind == 'z') {
                    d += "h\n";
                    continue;
                }
                for (int i = 0; i < (op.kind == 'c' ? 3 : 1); ++i) d += num(op.p[i].x) + " " + num(op.p[i].y) + " ";
                d += op.kind;
                d += '\n';
            }

            body_ += "q\n";
            if (paint.second) {
                body_ += d + "W n\n";
                shade(paint);
            } else {
                alpha(fills ? paint.fill.a : 1.f, strokes ? paint.stroke.a : 1.f);
                if (fills) body_ += num(paint.fill.r, 4) + " " + num(paint.fill.g, 4) + " " + num(paint.fill.b, 4) + " rg\n";
                if (strokes) {
                    body_ += num(paint.stroke.r, 4) + " " + num(paint.stroke.g, 4) + " " + num(paint.stroke.b, 4) + " RG " + num(paint.width) + " w\n";
                    if (const auto p = pattern(paint); !p.empty()) {
                        body_ += "[";
                        for (const float v : p) body_ += num(v) + " ";
                        body_ += "] 0 d\n";
                    }
                }
                body_ += d + (fills && strokes ? "B\n" : fills ? "f\n" : "S\n");
            }
            body_ += "Q\n";
        }

        void image(const Rect& rect, const Pixels& pixels) override {
            if (pixels.w <= 0 || pixels.h <= 0) return;
            const size_t n = static_cast<size_t>(pixels.w) * pixels.h;
            std::vector<unsigned char> rgb(n * 3), a(n);
            bool opaque = true;
            for (size_t i = 0; i < n; ++i) {
                std::memcpy(&rgb[i * 3], &pixels.rgba[i * 4], 3);
                a[i] = pixels.rgba[i * 4 + 3];
                opaque = opaque && a[i] == 255;
            }
            const std::string size = "/Type /XObject /Subtype /Image /Width " + std::to_string(pixels.w) + " /Height " + std::to_string(pixels.h) + " /BitsPerComponent 8";
            const std::string mask = opaque ? "" : " /SMask " + std::to_string(stream(size + " /ColorSpace /DeviceGray", a.data(), a.size())) + " 0 R";
            const int id = stream(size + " /ColorSpace /DeviceRGB" + mask, rgb.data(), rgb.size());
            images_ += "/I" + std::to_string(id) + " " + std::to_string(id) + " 0 R ";
            body_ += "q " + num(rect.w) + " 0 0 " + num(-rect.h) + " " + num(rect.x) + " " + num(rect.bottom()) + " cm /I" + std::to_string(id) + " Do Q\n";
        }

        void clip(const Rect& r) override { body_ += "q " + num(r.x) + " " + num(r.y) + " " + num(r.w) + " " + num(r.h) + " re W n\n"; }
        void unclip() override { body_ += "Q\n"; }

        std::string finish() override {
            const int content = stream("", body_.data(), body_.size());
            const int pages = static_cast<int>(objects_.size()) + 2;// after the page
            const int page = object("<< /Type /Page /Parent " + std::to_string(pages) + " 0 R /MediaBox [0 0 " + num(width_) + " " + num(height_) + "] /Contents " +
                                    std::to_string(content) + " 0 R /Group << /S /Transparency /CS /DeviceRGB >> /Resources << /ExtGState << " + states_ +
                                    ">> /Shading << " + shadings_ + ">> /XObject << " + images_ + ">> >> >>");
            object("<< /Type /Pages /Kids [" + std::to_string(page) + " 0 R] /Count 1 >>");
            const int catalog = object("<< /Type /Catalog /Pages " + std::to_string(pages) + " 0 R >>");

            std::string out = "%PDF-1.5\n%\xE2\xE3\xCF\xD3\n";
            std::vector<size_t> offsets;
            for (size_t i = 0; i < objects_.size(); ++i) {
                offsets.push_back(out.size());
                out += std::to_string(i + 1) + " 0 obj\n" + objects_[i] + "\nendobj\n";
            }
            const size_t table = out.size();
            out += "xref\n0 " + std::to_string(objects_.size() + 1) + "\n0000000000 65535 f \n";
            for (const size_t at : offsets) {
                char line[32];
                std::snprintf(line, sizeof(line), "%010llu 00000 n \n", static_cast<unsigned long long>(at));
                out += line;
            }
            out += "trailer\n<< /Size " + std::to_string(objects_.size() + 1) + " /Root " + std::to_string(catalog) + " 0 R >>\nstartxref\n" + std::to_string(table) + "\n%%EOF\n";
            return out;
        }

    private:
        float width_, height_;
        std::string body_, states_, shadings_, images_;
        std::vector<std::string> objects_;
        std::map<std::pair<int, int>, int> alphas_;

        int object(std::string text) {
            objects_.push_back(std::move(text));
            return static_cast<int>(objects_.size());
        }

        int stream(const std::string& entries, const void* data, size_t size) {
            const auto packed = deflate(data, size);
            return object("<< " + entries + " /Filter /FlateDecode /Length " + std::to_string(packed.size()) + " >>\nstream\n" +
                          std::string(packed.begin(), packed.end()) + "\nendstream");
        }

        void alpha(float fill, float stroke) {
            const std::pair key{static_cast<int>(std::lround(fill * 1000.f)), static_cast<int>(std::lround(stroke * 1000.f))};
            const auto [it, isNew] = alphas_.try_emplace(key, static_cast<int>(alphas_.size()));
            const std::string name = "/A" + std::to_string(it->second);
            if (isNew) states_ += name + " << /ca " + num(fill, 3) + " /CA " + num(stroke, 3) + " >> ";
            body_ += name + " gs\n";
        }

        static std::string axial(const Paint& paint, const std::string& space, const std::string& from, const std::string& to) {
            return "<< /ShadingType 2 /ColorSpace " + space + " /Coords [" + num(paint.along.first.x) + " " + num(paint.along.first.y) + " " + num(paint.along.second.x) + " " +
                   num(paint.along.second.y) + "] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [" + from + "] /C1 [" + to + "] >> >>";
        }

        // The colour along a line, through a mask with the opacity along it.
        void shade(const Paint& paint) {
            const auto rgb = [](const Rgba& c) { return num(c.r, 4) + " " + num(c.g, 4) + " " + num(c.b, 4); };
            const int gray = object(axial(paint, "/DeviceGray", num(paint.fill.a, 4), num(paint.second->a, 4)));
            const std::string form = "/S" + std::to_string(gray) + " sh\n";
            // The mask is laid out by the matrix in force where it is set.
            const int group = stream("/Type /XObject /Subtype /Form /BBox [-10000 -10000 20000 20000] /Group << /S /Transparency /CS /DeviceGray >> /Resources << /Shading << /S" +
                                             std::to_string(gray) + " " + std::to_string(gray) + " 0 R >> >>",
                                     form.data(), form.size());
            const std::string mask = "/M" + std::to_string(group);
            states_ += mask + " << /SMask << /Type /Mask /S /Luminosity /G " + std::to_string(group) + " 0 R >> >> ";
            const int color = object(axial(paint, "/DeviceRGB", rgb(paint.fill), rgb(*paint.second)));
            shadings_ += "/S" + std::to_string(color) + " " + std::to_string(color) + " 0 R ";
            body_ += mask + " gs\n/S" + std::to_string(color) + " sh\n";
        }
    };

}// namespace

std::unique_ptr<FilePen> threepp::plot::makeSvgPen(float width, float height) { return std::make_unique<SvgPen>(width, height); }
std::unique_ptr<FilePen> threepp::plot::makePdfPen(float width, float height) { return std::make_unique<PdfPen>(width, height); }

std::vector<unsigned char> threepp::plot::encodePng(const std::vector<unsigned char>& rgba, int width, int height) {
    std::vector<unsigned char> out;
    const auto write = [](void* to, void* data, int size) {
        const auto* bytes = static_cast<unsigned char*>(data);
        auto& file = *static_cast<std::vector<unsigned char>*>(to);
        file.insert(file.end(), bytes, bytes + size);
    };
    if (!stbi_write_png_to_func(write, &out, width, height, 4, rgba.data(), width * 4)) throw std::runtime_error("plot: the picture cannot be written as PNG");
    return out;
}
