#include "Packaging.hpp"

#include "threepp/extras/core/Font.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <string_view>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    constexpr int n = Packaging::kSize;

    // What a texel shows: the colour as sRGB has it, the height in millimetres.
    struct Texel {
        float r = 1.f, g = 1.f, b = 1.f;
        float height = 0.f, rough = 0.85f;

        void shade(float by) { r *= by, g *= by, b *= by; }
        // Ink, that the board shows through.
        void ink(const Color& c, float cover) { r *= 1.f + (c.r - 1.f) * cover, g *= 1.f + (c.g - 1.f) * cover, b *= 1.f + (c.b - 1.f) * cover; }
        void paint(const Color& c, float cover) { r += (c.r - r) * cover, g += (c.g - g) * cover, b += (c.b - b) * cover; }
    };

    struct Rect {
        int x = 0, y = 0, w = 0, h = 0;// y from the top
    };

    class Sheet {

    public:
        Sheet(): texels_(static_cast<std::size_t>(n) * n) {}

        // f(x, y, texel) for every texel of the rectangle, x and y from its upper left corner.
        template<class F>
        void work(const Rect& r, F&& f) {

            const auto row = [&](int j) {
                auto* t = &texels_[static_cast<std::size_t>(n - 1 - r.y - j) * n + static_cast<std::size_t>(r.x)];
                for (int i = 0; i < r.w; ++i) f(static_cast<float>(i) + 0.5f, static_cast<float>(j) + 0.5f, t[i]);
            };
            if (r.w * r.h > 20000) ThreadPool::shared().parallelFor(0, r.h, row);
            else
                for (int j = 0; j < r.h; ++j) row(j);
        }

        // Ink where `inside` says so of a place in the rectangle, with soft edges.
        template<class F>
        void stamp(const Rect& r, const Color& ink, float strength, F&& inside) {

            work(r, [&](float x, float y, Texel& t) {
                int hits = 0;
                for (const float dx : {-0.33f, 0.f, 0.33f}) {
                    for (const float dy : {-0.33f, 0.f, 0.33f}) hits += inside(x + dx, y + dy);
                }
                if (hits) t.ink(ink, strength * worn(static_cast<float>(r.x) + x, static_cast<float>(r.y) + y) * static_cast<float>(hits) / 9.f);
            });
        }

        enum class Align { Left,
                           Middle };

        // A line whose box is `high` texels tall, or lower where it would be wider than `most`, its upper edge at y.
        void text(const std::string& line, int x, int y, int high, const Color& ink, float strength, bool bold = false, Align align = Align::Left, int most = 1 << 12) {

            static const Font font = FontLoader().defaultFont();
            const auto drawn = [&](int tall) { return font.rasterize(line, static_cast<float>(tall), Color(1.f, 1.f, 1.f), 4, TextBox::Line); };
            auto image = drawn(high);
            const int extra = bold ? std::max(1, high / 18) : 0;
            if (const int wide = static_cast<int>(image.width()) + extra; wide > most) image = drawn(high * (most - extra) / wide);
            const auto& from = image.data<unsigned char>();
            const int w = static_cast<int>(image.width()), h = static_cast<int>(image.height());
            const int left = align == Align::Middle ? x - (w + extra) / 2 : x;
            const auto cover = [&](int i, int j) { return i < 0 || i >= w ? 0 : static_cast<int>(from[(static_cast<std::size_t>(h - 1 - j) * w + i) * 4 + 3]); };
            work({left, y, w + extra, h}, [&](float px, float py, Texel& t) {
                const int i = static_cast<int>(px), j = static_cast<int>(py);
                int deepest = 0;
                for (int k = 0; k <= extra; ++k) deepest = std::max(deepest, cover(i - k, j));
                if (deepest) t.ink(ink, strength * worn(static_cast<float>(left) + px, static_cast<float>(y) + py) * static_cast<float>(deepest) / 255.f);
            });
        }

        // Bars across the rectangle.
        void bars(const Rect& r, const std::string& text) {

            const auto widths = code128(text);
            float all = 0.f;
            for (const int k : widths) all += static_cast<float>(k);
            std::vector<float> dark(static_cast<std::size_t>(r.w), 0.f);
            float at = 0.f;
            for (std::size_t k = 0; k < widths.size(); ++k) {
                const float a = at / all * static_cast<float>(r.w), b = (at += static_cast<float>(widths[k])) / all * static_cast<float>(r.w);
                if (k % 2) continue;
                for (int i = static_cast<int>(a); i < std::min(r.w, static_cast<int>(std::ceil(b))); ++i) {
                    dark[static_cast<std::size_t>(i)] += std::min(b, static_cast<float>(i + 1)) - std::max(a, static_cast<float>(i));
                }
            }
            work(r, [&](float x, float, Texel& t) { t.ink(Color(0.07f, 0.07f, 0.08f), dark[static_cast<std::size_t>(x)]); });
        }

        [[nodiscard]] const std::vector<Texel>& texels() const { return texels_; }

        // How much of the ink has stayed on: print on board is uneven, and lighter between its flutes.
        static float worn(float x, float y) {

            const float patch = noise::valueNoise(x / 23.f, y / 31.f, 1 << 12, 91), fine = noise::valueNoise(x / 2.1f, y / 4.3f, 1 << 12, 92);
            return std::clamp(0.72f + 0.34f * patch + 0.16f * fine, 0.f, 1.f);
        }

    private:
        std::vector<Texel> texels_;
    };

    using Align = Sheet::Align;

    float cloudy(float x, float y, unsigned int seed, int octaves = 3) {

        return noise::fbmOf([&](float a, float b) { return noise::valueNoise(a, b, 1 << 12, seed); }, x, y, octaves, 2.1f, 0.5f);
    }

    float smoothly(float from, float to, float x) { return noise::smooth(std::clamp((x - from) / (to - from), 0.f, 1.f)); }

    // ------------------------------------------------------------------ board

    // Corrugated board: fibres, flecks, flutes that show, the bulge of a full box, dents, and grime along its foot.
    void addBoard(Sheet& sheet, const Rect& r, float wide, float high, unsigned int seed, bool standing) {

        struct Dent {
            float x, y, rx, ry, deep, turn;
        };
        math::Rng rng(seed);
        std::vector<Dent> dents;
        for (int i = 0; i < 6; ++i) {
            // Most of them near an edge.
            float x = rng.nextFloat(), y = rng.nextFloat();
            if (i % 3) (rng.nextFloat() < 0.5f ? x : y) = rng.nextFloat() < 0.5f ? rng.nextFloat(0.f, 0.1f) : rng.nextFloat(0.9f, 1.f);
            dents.push_back({x * wide, y * high, rng.nextFloat(10.f, 46.f), rng.nextFloat(7.f, 24.f), rng.nextFloat(0.8f, 3.f), rng.nextFloat(0.f, math::PI)});
        }
        const float px = wide / static_cast<float>(r.w), py = high / static_cast<float>(r.h);
        sheet.work(r, [&](float i, float j, Texel& t) {
            const float x = i * px, y = j * py;// millimetres
            const float sx = 2.f * x / wide - 1.f, sy = 2.f * y / high - 1.f;
            const float flute = std::sin(x * math::TWO_PI / 6.9f);
            const float cloud = cloudy(x / 95.f, y / 95.f, seed + 1), fibre = noise::valueNoise(x / 1.6f, y / 7.f, 1 << 12, seed + 2);
            const float grain = noise::hash2(static_cast<int>(i), static_cast<int>(j), seed + 3);
            float shade = 0.955f + 0.13f * (cloud - 0.5f) + 0.05f * (fibre - 0.5f) + 0.03f * (grain - 0.5f) + 0.012f * flute;
            // Flecks of what the board was before.
            const float cx = std::floor(x / 5.f), cy = std::floor(y / 5.f);
            if (noise::hash2(static_cast<int>(cx), static_cast<int>(cy), seed + 4) > 0.93f) {
                const float dx = x / 5.f - cx - 0.5f, dy = y / 5.f - cy - 0.5f;
                shade -= 0.1f * std::max(0.f, 1.f - (dx * dx * 9.f + dy * dy * 40.f));
            }
            const float rim = std::min({x, y, wide - x, high - y});// from the nearest edge
            const float rough = noise::valueNoise(x / 11.f, y / 11.f, 1 << 12, seed + 5);
            shade -= 0.17f * rough * std::max(0.f, 1.f - rim / (3.f + 14.f * rough));
            if (standing) shade -= 0.14f * std::max(0.f, 1.f - (high - y) / (24.f + 90.f * cloud)) * rough;
            // Where it was rubbed along something.
            shade += 0.08f * smoothly(0.7f, 0.86f, noise::valueNoise(x / 85.f + 0.13f * y / 9.f, y / 4.5f, 1 << 12, seed + 6)) * smoothly(0.45f, 0.7f, cloudy(x / 120.f, y / 60.f, seed + 7, 2));

            float height = 0.045f * flute + 1.9f * (1.f - sx * sx) * (1.f - sy * sy) + 0.9f * (cloud - 0.5f) + 0.5f * rough * std::max(0.f, 1.f - rim / 14.f);
            for (const auto& d : dents) {
                const float c = std::cos(d.turn), s = std::sin(d.turn), dx = x - d.x, dy = y - d.y;
                const float a = (dx * c + dy * s) / d.rx, b = (dy * c - dx * s) / d.ry, q = a * a + b * b;
                if (q > 6.f) continue;
                height -= d.deep * std::exp(-q);
                shade -= 0.05f * std::exp(-2.f * q);
            }
            t.shade(shade);
            t.height = height;
            t.rough = 0.86f + 0.06f * (cloud - 0.5f);
        });
    }

    struct Tape {
        Color tint;
        float rough;
    };
    constexpr float kTapeWide = 50.f;
    const Tape kTapes[] = {{Color(0.70f, 0.52f, 0.33f), 0.32f}, {Color(0.93f, 0.89f, 0.82f), 0.3f}, {Color(0.86f, 0.80f, 0.69f), 0.8f}};

    // Tape over it: `across` is the way from its middle and `along` that along it, in millimetres.
    void tape(Texel& t, const Tape& kind, float across, float along, unsigned int seed) {

        const float cover = std::clamp((0.5f * kTapeWide - std::abs(across)) / 1.2f + 0.5f, 0.f, 1.f);
        if (cover <= 0.f) return;
        const float crease = noise::valueNoise(along / 3.2f, across / 34.f, 1 << 12, seed), bubble = cloudy(along / 21.f, across / 17.f, seed + 1, 2);
        t.ink(kind.tint, cover * (0.9f + 0.2f * (bubble - 0.5f)));
        t.shade(1.f + 0.05f * cover * (crease - 0.5f));
        t.height += cover * (0.12f + 0.14f * smoothly(0.6f, 0.9f, crease) + 0.2f * (bubble - 0.5f));
        t.rough += (kind.rough + 0.22f * bubble * bubble - t.rough) * cover;
    }

    void addTop(Sheet& sheet, int kind) {

        const Rect r{kind * 512, 1152, 512, 384};
        const auto seed = 300u + static_cast<unsigned int>(kind) * 10u;
        addBoard(sheet, r, 600.f, 400.f, seed, false);
        sheet.work(r, [&](float i, float j, Texel& t) {
            const float x = i * 600.f / 512.f, y = j * 400.f / 384.f - 200.f;
            // The flaps' edges, one lying higher than the other, and the slit between them.
            const float wander = 2.2f * (cloudy(x / 130.f, 1.3f, seed + 7, 2) - 0.5f), at = y - wander;
            t.height += (at > 0.f ? 0.7f : 0.f) - 1.8f * std::exp(-at * at / 1.6f);
            t.shade(1.f - 0.62f * std::exp(-at * at / 1.1f));
            if (kind < 3) tape(t, kTapes[kind], y, x, seed + 8);
        });
        if (kind == 3) {// closed with staples
            sheet.stamp(r, Color(0.45f, 0.44f, 0.42f), 1.f, [](float x, float y) {
                const float a = std::fmod(x, 74.f) - 37.f, b = std::abs(y - 192.f) - 17.f;
                return std::abs(a) < 11.f && std::abs(b) < 1.3f;
            });
        }
    }

    // ----------------------------------------------------------- what is printed

    // The signs of ISO 780, in a frame: this way up, fragile, keep dry.
    enum class Sign { Up,
                      Fragile,
                      Dry };

    void addSign(Sheet& sheet, Sign sign, int x, int y, int size, const Color& ink) {

        sheet.stamp({x, y, size, size}, ink, 1.f, [&](float px, float py) {
            const float u = px / static_cast<float>(size), v = py / static_cast<float>(size), a = std::abs(u - 0.5f);
            if (std::max(a, std::abs(v - 0.5f)) > 0.465f) return true;
            switch (sign) {
                case Sign::Up: {
                    const float b = std::abs(a - 0.2f);
                    return (v > 0.15f && v < 0.4f && b < 0.6f * (v - 0.15f)) || (v >= 0.4f && v < 0.74f && b < 0.05f) || (v > 0.79f && v < 0.86f && a < 0.36f);
                }
                case Sign::Fragile: {
                    const float w = v < 0.54f ? 0.23f * std::sqrt(std::max(0.f, 1.f - (v - 0.14f) * (v - 0.14f) / 0.16f)) : 0.028f;
                    const bool glass = (v > 0.14f && v < 0.8f && a < w) || (v >= 0.79f && v < 0.86f && a < 0.19f);
                    const float zig = v < 0.24f ? 0.56f - 0.6f * (v - 0.14f) : v < 0.33f ? 0.5f + 0.7f * (v - 0.24f) : 0.563f - 0.6f * (v - 0.33f);
                    return glass && !(v < 0.42f && std::abs(u - zig) < 0.016f);
                }
                default: {
                    const float dy = v - 0.5f, d = std::sqrt(a * a + dy * dy);
                    const float hem = std::hypot(std::fmod(a + 0.055f, 0.11f) - 0.055f, v - 0.51f);
                    const bool cloth = dy < 0.f && d < 0.32f && hem > 0.05f, pole = a < 0.019f && v > 0.16f && v < 0.8f;
                    const bool hook = std::abs(std::hypot(u - 0.445f, v - 0.79f) - 0.055f) < 0.019f && v > 0.79f;
                    const float drop = std::hypot(std::abs(a - 0.16f), 0.6f * (v - 0.13f));
                    return cloth || pole || hook || drop < 0.026f;
                }
            }
        });
    }

    void stripe(Sheet& sheet, const Rect& r, const Color& ink) {

        sheet.stamp(r, ink, 1.f, [](float, float) { return true; });
    }

    // The round stamp every board mill puts on its boxes.
    void addMill(Sheet& sheet, int x, int y, const Color& ink) {

        constexpr int size = 64;
        sheet.stamp({x, y, size, size}, ink, 0.85f, [](float px, float py) {
            const float d = std::hypot(px - 32.f, py - 32.f);
            return (d < 31.f && d > 29.2f) || (d < 21.f && d > 20.f);
        });
        sheet.text("BC 7.1", x + 32, y + 22, 15, ink, 0.85f, true, Align::Middle);
        sheet.text("kN/m", x + 32, y + 35, 11, ink, 0.85f, false, Align::Middle);
    }

    // The long side and the end of one print. Names and goods are made up.
    void addPrint(Sheet& sheet, int print) {

        const int x = print % 2 * 896, y = print / 2 * 384, e = x + 512;
        const auto seed = 100u + static_cast<unsigned int>(print) * 20u;
        addBoard(sheet, {x, y, 512, 384}, 600.f, 400.f, seed, true);
        addBoard(sheet, {e, y, 384, 384}, 400.f, 400.f, seed + 10u, true);

        const Color blue(0.13f, 0.24f, 0.47f), brown(0.27f, 0.15f, 0.09f), red(0.70f, 0.13f, 0.10f), black(0.15f, 0.15f, 0.16f), green(0.08f, 0.36f, 0.23f);
        switch (print) {
            case 0: {
                const auto peaks = [&](int px, int py, float size) {
                    sheet.stamp({px, py, static_cast<int>(1.7f * size), static_cast<int>(size)}, blue, 1.f, [&](float a, float b) {
                        const float s = a / size, t = 1.f - b / size;
                        const bool high = t < 1.f - std::abs(s - 0.62f) * 1.6f, low = t < 0.66f - std::abs(s - 1.2f) * 1.45f;
                        const bool gap = !high && t < 0.72f - std::abs(s - 1.2f) * 1.45f;
                        const bool snow = high && t > 0.62f + 0.05f * std::sin(s * 21.f);
                        return (high && !snow) || (low && !gap && !high);
                    });
                };
                peaks(x + 42, y + 74, 76.f);
                sheet.text("NORDTIND", x + 186, y + 66, 66, blue, 1.f, true, Align::Left, 286);
                sheet.text("LED PANEL 60 x 60   4000 K", x + 188, y + 132, 25, blue, 1.f, false, Align::Left, 284);
                stripe(sheet, {x + 42, y + 176, 428, 4}, blue);
                sheet.text("4 PCS   36 W   IP 40", x + 42, y + 192, 24, blue, 1.f);
                sheet.text("ART. 4417-60", x + 42, y + 222, 20, blue, 0.9f);
                addSign(sheet, Sign::Up, x + 286, y + 262, 56, blue);
                addSign(sheet, Sign::Fragile, x + 350, y + 262, 56, blue);
                addSign(sheet, Sign::Dry, x + 414, y + 262, 56, blue);
                peaks(e + 40, y + 232, 34.f);
                sheet.text("NORDTIND", e + 106, y + 230, 34, blue, 1.f, true, Align::Left, 238);
                sheet.text("LED PANEL 60 x 60", e + 40, y + 278, 21, blue, 1.f);
                break;
            }
            case 1:
                addSign(sheet, Sign::Up, x + 380, y + 118, 72, black);
                sheet.text("80 x 60 x 40   2.1 BC", x + 40, y + 322, 18, black, 0.85f);
                addMill(sheet, x + 42, y + 246, black);
                addSign(sheet, Sign::Up, e + 270, y + 232, 62, black);
                break;
            case 2:
                stripe(sheet, {x, y + 96, 512, 7}, brown);
                stripe(sheet, {x, y + 250, 512, 7}, brown);
                sheet.stamp({x + 44, y + 118, 116, 116}, brown, 1.f, [](float a, float b) {// a coffee bean
                    const float u = (a - 58.f) / 54.f, v = (b - 58.f) / 54.f, s = 0.819f * u + 0.574f * v, t = 0.819f * v - 0.574f * u;
                    return s * s / 0.42f + t * t < 0.98f && std::abs(s - 0.13f * std::sin(3.f * t)) > 0.045f;
                });
                sheet.text("SKOGSBRENT", x + 176, y + 122, 56, brown, 1.f, true, Align::Left, 300);
                sheet.text("WHOLE COFFEE BEANS", x + 178, y + 174, 24, brown, 1.f, false, Align::Left, 296);
                sheet.text("8 x 1 kg", x + 178, y + 203, 28, brown, 1.f, true);
                addSign(sheet, Sign::Dry, x + 414, y + 280, 54, brown);
                addSign(sheet, Sign::Up, x + 352, y + 280, 54, brown);
                stripe(sheet, {e, y + 96, 384, 7}, brown);
                stripe(sheet, {e, y + 250, 384, 7}, brown);
                sheet.text("SKOGSBRENT", e + 40, y + 262, 34, brown, 1.f, true);
                sheet.text("8 x 1 kg", e + 40, y + 300, 24, brown, 1.f);
                break;
            case 3: {
                const auto band = [&](int px, int w, const char* line, int high) {
                    stripe(sheet, {px, y + 150, w, 82}, red);
                    sheet.stamp({px, y + 142, w, 98}, red, 1.f, [](float, float b) { return b < 4.f || b > 94.f; });
                    // Board shows where the letters were left out.
                    static const Font font = FontLoader().defaultFont();
                    const auto image = font.rasterize(line, static_cast<float>(high), Color(1.f, 1.f, 1.f), 4, TextBox::Line);
                    const auto& from = image.data<unsigned char>();
                    const int tw = static_cast<int>(image.width()), th = static_cast<int>(image.height()), left = px + (w - tw) / 2, top = y + 191 - th / 2;
                    sheet.work({left, top, tw, th}, [&](float a, float b, Texel& t) {
                        const float cover = static_cast<float>(from[(static_cast<std::size_t>(th - 1 - static_cast<int>(b)) * tw + static_cast<int>(a)) * 4 + 3]) / 255.f;
                        t.paint(Color(0.95f, 0.94f, 0.92f), 0.93f * cover);
                    });
                };
                band(x, 512, "FRAGILE   GLASS", 60);
                addSign(sheet, Sign::Fragile, x + 40, y + 56, 72, red);
                addSign(sheet, Sign::Up, x + 122, y + 56, 72, red);
                sheet.text("24 PCS  0.4 L", x + 212, y + 74, 34, red, 1.f, true);
                sheet.text("HANDLE WITH CARE   DO NOT STACK MORE THAN 6", x + 40, y + 258, 19, red, 0.95f, false, Align::Left, 432);
                band(e, 384, "FRAGILE", 52);
                break;
            }
            case 4:
                sheet.stamp({x + 42, y + 64, 122, 122}, black, 1.f, [](float a, float b) { return std::max(std::abs(a - 61.f), std::abs(b - 61.f)) > 54.f; });
                sheet.text("10", x + 103, y + 74, 100, black, 1.f, true, Align::Middle);
                sheet.text("VERK 8", x + 188, y + 60, 62, black, 1.f, true, Align::Left, 284);
                sheet.text("WORK GLOVES  120 PAIRS", x + 190, y + 120, 24, black, 1.f, false, Align::Left, 282);
                sheet.text("EN 388   4 1 2 1 X", x + 190, y + 150, 21, black, 0.95f);
                stripe(sheet, {x + 42, y + 212, 428, 3}, black);
                sheet.text("SIZE   7    8    9   [10]   11", x + 42, y + 226, 25, black, 1.f, false, Align::Left, 350);
                addMill(sheet, x + 404, y + 268, black);
                sheet.text("VERK 8", e + 40, y + 226, 44, black, 1.f, true);
                sheet.text("SIZE 10   120 PAIRS", e + 40, y + 276, 22, black, 1.f);
                break;
            default:
                stripe(sheet, {x, y + 70, 512, 92}, green);
                sheet.work({x, y + 70, 512, 92}, [](float a, float b, Texel& t) {// a wave left out of the band
                    if (std::abs(b - 74.f - 5.f * std::sin(a * 0.0491f)) < 3.f) t.paint(Color(0.93f, 0.93f, 0.9f), 0.8f);
                });
                sheet.text("RENVIK", x + 40, y + 172, 60, green, 1.f, true, Align::Left, 196);
                sheet.text("ALL PURPOSE CLEANER", x + 250, y + 178, 21, green, 1.f, false, Align::Left, 226);
                sheet.text("4 x 5 L", x + 250, y + 202, 30, green, 1.f, true);
                addSign(sheet, Sign::Up, x + 352, y + 262, 58, green);
                addSign(sheet, Sign::Dry, x + 416, y + 262, 58, green);
                stripe(sheet, {e, y + 70, 384, 92}, green);
                sheet.text("RENVIK", e + 40, y + 236, 42, green, 1.f, true);
                sheet.text("4 x 5 L", e + 40, y + 284, 24, green, 1.f);
                break;
        }
        // The tape from over the top, which follows the print's kind.
        const auto& kind = kTapes[print % 3];
        sheet.work({e, y, 384, 100}, [&](float i, float j, Texel& t) {
            const float drop = 62.f + 2.5f * noise::valueNoise(i / 2.6f, 0.5f, 1 << 12, seed + 5);// torn off
            const float a = i * 400.f / 384.f - 200.f, b = j * 400.f / 384.f;
            if (b < drop) tape(t, kind, a, b, seed + 6);
        });
    }

    // ----------------------------------------------------------------- labels

    void addPaper(Sheet& sheet, const Rect& r, unsigned int seed) {

        sheet.work(r, [&](float x, float y, Texel& t) {
            t = {};
            const float cloud = cloudy(x / 60.f, y / 60.f, seed, 2);
            t.shade(0.955f + 0.03f * (cloud - 0.5f) + 0.012f * (noise::hash2(static_cast<int>(x), static_cast<int>(y), seed) - 0.5f));
            t.height = 0.35f * cloud;
            t.rough = 0.72f;
        });
    }

    void addLabel(Sheet& sheet, int kind) {

        const Color black(0.08f, 0.08f, 0.09f);
        const int x = 1792, y = kind * 192;
        addPaper(sheet, {x, y, 256, 192}, 500u + static_cast<unsigned int>(kind));
        switch (kind) {
            case 0:
                sheet.text("TO", x + 12, y + 8, 14, black, 1.f);
                sheet.text("DOCK 4", x + 12, y + 20, 34, black, 1.f, true);
                sheet.text("ROUTE 27   STOP 3", x + 12, y + 56, 16, black, 1.f);
                stripe(sheet, {x + 8, y + 78, 240, 2}, black);
                sheet.bars({x + 16, y + 88, 224, 66}, "27-004417-03");
                sheet.text("27-004417-03", x + 128, y + 160, 17, black, 1.f, false, Align::Middle);
                break;
            case 1:
                sheet.bars({x + 14, y + 12, 228, 50}, "S-810226");
                sheet.text("S-810226", x + 128, y + 64, 16, black, 1.f, false, Align::Middle);
                stripe(sheet, {x + 8, y + 86, 240, 2}, black);
                sheet.text("QTY 24", x + 12, y + 94, 30, black, 1.f, true);
                sheet.text("LOT 26-311", x + 140, y + 98, 18, black, 1.f);
                sheet.text("PACKED 14.12", x + 140, y + 118, 15, black, 1.f);
                sheet.text("GROSS 11.8 kg", x + 12, y + 140, 18, black, 1.f);
                break;
            case 2:
                stripe(sheet, {x, y, 256, 42}, Color(0.86f, 0.38f, 0.05f));
                sheet.text("PRIORITY", x + 128, y + 4, 34, black, 1.f, true, Align::Middle);
                sheet.bars({x + 16, y + 56, 224, 74}, "P9 55120 7");
                sheet.text("P9 55120 7", x + 128, y + 134, 18, black, 1.f, false, Align::Middle);
                sheet.text("1 / 2", x + 128, y + 158, 24, black, 1.f, true, Align::Middle);
                break;
            default:
                sheet.text("C7", x + 14, y + 8, 88, black, 1.f, true);
                sheet.text("ZONE", x + 140, y + 18, 18, black, 1.f);
                sheet.text("114", x + 140, y + 36, 48, black, 1.f, true);
                stripe(sheet, {x + 8, y + 100, 240, 2}, black);
                sheet.bars({x + 14, y + 112, 228, 48}, "C7-114-2290");
                sheet.text("C7-114-2290", x + 128, y + 163, 16, black, 1.f, false, Align::Middle);
        }
    }

    void addPalletLabel(Sheet& sheet, int kind) {

        const Color black(0.08f, 0.08f, 0.09f);
        const int x = 1792, y = 768 + kind * 184;
        addPaper(sheet, {x, y, 256, 184}, 520u + static_cast<unsigned int>(kind));
        sheet.text(kind ? "HUB NORTH" : "GOODS IN", x + 12, y + 6, 22, black, 1.f, true);
        sheet.text(kind ? "COUNT 30" : "COUNT 48", x + 168, y + 9, 16, black, 1.f);
        stripe(sheet, {x + 8, y + 30, 240, 2}, black);
        const std::string content = kind ? "02 900112 37 30" : "02 900417 37 48", number = kind ? "00 900000071" : "00 900000038";
        sheet.bars({x + 14, y + 40, 228, 44}, content);
        sheet.text(content, x + 128, y + 85, 14, black, 1.f, false, Align::Middle);
        sheet.bars({x + 14, y + 106, 228, 56}, number);
        sheet.text(number, x + 128, y + 163, 15, black, 1.f, true, Align::Middle);
    }

    // ------------------------------------------------------------------ sacks

    // Folds that run in from the corners and the two sewn ends, over woven cloth or paper.
    void addSack(Sheet& sheet, int kind) {

        const Rect r{kind * 512, 1536, 512, 356};
        const auto seed = 700u + static_cast<unsigned int>(kind) * 10u;
        const bool paper = kind == 0;
        const Color green(0.09f, 0.37f, 0.22f), blue(0.10f, 0.24f, 0.50f), black(0.16f, 0.16f, 0.17f), red(0.66f, 0.14f, 0.10f);
        sheet.work(r, [&](float i, float j, Texel& t) {
            const float x = i * 660.f / 512.f, y = j * 460.f / 356.f;
            const float ex = std::min(x, 660.f - x), ey = std::min(y, 460.f - y);
            const float bent = 26.f * (cloudy(x / 70.f, y / 70.f, seed, 2) - 0.5f);
            // Across the ends the folds are along x, along the sides along y.
            const float a = 1.f - std::abs(2.f * noise::valueNoise(x / 170.f, (y + bent) / 17.f, 1 << 12, seed + 1) - 1.f);
            const float b = 1.f - std::abs(2.f * noise::valueNoise((x + bent) / 26.f, y / 110.f, 1 << 12, seed + 2) - 1.f);
            const float c = 1.f - std::abs(2.f * cloudy((x + bent) / 74.f, (y - bent) / 58.f, seed + 3, 2) - 1.f);
            const float fold = a * a * std::max(0.f, 1.f - ex / 150.f) * 1.5f + b * b * std::max(0.f, 1.f - ey / 85.f) * 1.3f + c * c * 0.8f;
            const float cloud = cloudy(x / 60.f, y / 60.f, seed + 4);
            float shade = 0.95f + 0.06f * (cloud - 0.5f) - 0.035f * fold;
            t.height = 2.3f * fold;
            if (paper) {
                shade += 0.025f * (noise::valueNoise(x / 2.f, y / 2.f, 1 << 12, seed + 5) - 0.5f);
                t.rough = 0.84f;
            } else {
                // Tapes over and under each other, 2.6 mm wide.
                const int m = static_cast<int>(std::floor(x / 2.6f)), k = static_cast<int>(std::floor(y / 2.6f));
                const bool over = (m + k) % 2 == 0;
                t.height += over ? 0.05f : 0.f;
                shade += (over ? 0.012f : -0.018f) + 0.03f * (noise::hash2(over ? k : -m, over ? 1 : 2, seed + 6) - 0.5f);
                t.rough = 0.72f;
            }
            // The seam across the ends, sewn through a tape.
            if (ex < 24.f && ex > 9.f) {
                shade *= paper ? 0.86f : 0.9f;
                t.height += 0.5f;
                if (std::abs(ex - 16.f) < 1.3f && std::fmod(y, 9.f) < 6.f) shade *= 0.55f, t.height -= 0.4f;
            }
            t.shade(shade);
        });

        const int x = r.x, y = r.y, mid = x + 256;
        const auto along = [&](const std::string& line, int high, const Color& ink) {// on the sides, that show in a stack
            sheet.text(line, mid, y + 318, high, ink, 0.95f, true, Align::Middle, 266);
        };
        if (kind == 0) {
            stripe(sheet, {x + 84, y + 60, 344, 46}, black);
            sheet.text("GRUNNMUR", mid, y + 122, 56, black, 1.f, true, Align::Middle, 330);
            sheet.text("CEMENT MORTAR  M5", mid, y + 186, 26, black, 1.f, false, Align::Middle);
            sheet.text("25 kg", mid, y + 220, 48, black, 1.f, true, Align::Middle);
            along("CEMENT MORTAR M5   25 kg", 20, black);
        } else {
            const Color& ink = kind == 1 ? blue : green;
            for (const int at : {58, 404}) stripe(sheet, {x + at, y, 50, 356}, ink);
            for (const int at : {114, 394}) stripe(sheet, {x + at, y, 4, 356}, kind == 1 ? ink : red);
            sheet.stamp({mid - 74, y + 70, 148, 70}, ink, 1.f, [&](float a, float b) {
                const float u = (a - 74.f) / 70.f, v = (b - 35.f) / 30.f;
                if (kind == 2) {// an ear of grain
                    const float s = std::fmod(a, 14.f) / 14.f - 0.5f, w = std::abs(b - 35.f);
                    return w < 1.8f || (a > 20.f && a < 132.f && w > 4.f && w < 22.f && std::abs(s - (w - 13.f) / 30.f) < 0.28f);
                }
                const float body = std::abs(v) / std::max(0.05f, 0.95f * std::sqrt(std::max(0.f, 1.f - (u + 0.25f) * (u + 0.25f) / 0.5f)));
                const bool fish = (body < 1.f && u > -0.95f) || (u > 0.34f && u < 0.92f && std::abs(v) < 1.55f * (u - 0.28f));
                return fish && std::hypot(u + 0.62f, 0.5f * (v + 0.22f)) > 0.055f;
            });
            sheet.text(kind == 1 ? "FISH FEED" : "SEED BARLEY", mid, y + 146, 44, ink, 1.f, true, Align::Middle, 236);
            sheet.text(kind == 1 ? "PELLET 9 mm" : "TREATED", mid, y + 194, 24, ink, 1.f, false, Align::Middle);
            sheet.text("25 kg", mid, y + 224, 46, ink, 1.f, true, Align::Middle);
            along(kind == 1 ? "FISH FEED 9 mm   25 kg" : "SEED BARLEY   25 kg", 20, ink);
        }
    }

    // ----------------------------------------------------------------- crates

    // Plastic that has been handled: scratches and dust, both paler than it is, so its own shade is kPlastic.
    void addPlastic(Sheet& sheet, const Rect& r, float wide, float high, unsigned int seed, int scratches) {

        const float px = wide / static_cast<float>(r.w), py = high / static_cast<float>(r.h);
        sheet.work(r, [&](float i, float j, Texel& t) {
            const float x = i * px, y = j * py;
            const float cloud = cloudy(x / 80.f, y / 80.f, seed), smear = cloudy(x / 60.f, y / 14.f, seed + 1);
            const float low = std::max(0.f, 1.f - (high - y) / (30.f + 90.f * cloud)), rim = std::min({x, wide - x, y, high - y});
            const float dust = 0.5f * low * smear + 0.35f * smoothly(0.5f, 0.75f, cloudy(x / 130.f, y / 95.f, seed + 3)) * smear + 0.25f * std::max(0.f, 1.f - rim / (4.f + 14.f * smear));
            t.shade(Packaging::kPlastic * (1.f + 0.08f * (cloud - 0.5f)));
            t.paint(Color(0.93f, 0.92f, 0.89f), 0.55f * std::min(dust, 1.f));
            t.height = 0.25f * cloud + 0.03f * noise::hash2(static_cast<int>(i), static_cast<int>(j), seed + 2);
            t.rough = 0.42f + 0.16f * smear + 0.3f * std::min(dust, 1.f);
        });
        math::Rng rng(seed);
        for (int k = 0; k < scratches; ++k) {
            // Most of them level, as crates slide past each other.
            const float t = rng.nextFloat(), length = 10.f + 150.f * t * t * t, lean = rng.nextFloatSpread(0.5f), wideAt = rng.nextFloat(0.4f, 0.9f), deep = 0.12f + 0.6f * std::pow(rng.nextFloat(), 3.f);
            const float x0 = rng.nextFloat(3.f, std::max(4.f, static_cast<float>(r.w) - length - 3.f)), y0 = rng.nextFloat(6.f, static_cast<float>(r.h) - 6.f);
            const Rect box{r.x + static_cast<int>(x0), std::clamp(r.y + static_cast<int>(y0 - 17.f), r.y, r.y + r.h - 36), static_cast<int>(length), 35};
            const float at = static_cast<float>(r.y) + y0 - static_cast<float>(box.y);
            sheet.work(box, [&](float a, float b, Texel& t) {
                const float d = std::abs(b - at - lean * (a - 0.5f * length) * 0.35f);
                const float cover = std::clamp(wideAt - d + 0.5f, 0.f, 1.f) * std::clamp(std::min(a, length - a) / 8.f, 0.f, 1.f) * deep;
                if (cover <= 0.f) return;
                t.paint(Color(1.f, 1.f, 1.f), 0.75f * cover);
                t.height -= 0.12f * cover;
                t.rough += (0.7f - t.rough) * cover;
            });
        }
    }

    void addCard(Sheet& sheet, int kind) {

        const Color black(0.08f, 0.08f, 0.09f);
        const int x = 1896, y = 1808 + kind * 100;
        addPaper(sheet, {x, y, 152, 100}, 540u + static_cast<unsigned int>(kind));
        sheet.text(kind ? "M8 x 40" : "BEARING 6204", x + 8, y + 6, kind ? 28 : 19, black, 1.f, true);
        sheet.text(kind ? "BOLT A4-80   200" : "BOX 40", x + 8, y + 36, 14, black, 1.f);
        sheet.bars({x + 8, y + 56, 136, 34}, kind ? "4408-40" : "6204-2RS");
    }

    // ------------------------------------------------------------- odds and ends

    void addStrips(Sheet& sheet) {

        sheet.work({0, 1896, 512, 16}, [](float x, float y, Texel& t) {// a board's edge: paler, rubbed and nicked
            const float rub = cloudy(x / 14.f, y / 5.f, 801), nick = smoothly(0.74f, 0.82f, noise::valueNoise(x / 5.f, y / 7.f, 1 << 12, 802));
            t.shade(1.02f - 0.16f * rub * rub - 0.22f * nick);
            t.rough = 0.9f;
        });
        sheet.work({0, 1916, 512, 24}, [](float x, float y, Texel& t) {// a plastic band, embossed
            const float a = std::fmod(x + y, 7.f) / 7.f, b = std::fmod(x - y + 700.f, 7.f) / 7.f;
            t.height = 0.1f * (std::abs(a - 0.5f) + std::abs(b - 0.5f));
            t.shade(0.92f + 0.08f * std::abs(a - 0.5f) + 0.08f * std::abs(b - 0.5f));
            t.rough = 0.42f;
        });
        addBoard(sheet, {0, 1944, 512, 40}, 600.f, 50.f, 810u, false);
        addBoard(sheet, {512, 1896, 256, 152}, 300.f, 180.f, 820u, false);
        sheet.work({2008, 2012, 36, 32}, [](float, float, Texel& t) {
            t = {};
            t.rough = 0.8f;
        });
    }

    struct Pictures {
        std::shared_ptr<DataTexture> colour, normal, rough;
    };

    Pictures bake() {

        Sheet sheet;
        for (int i = 0; i < Packaging::kPrints; ++i) addPrint(sheet, i);
        for (int i = 0; i < Packaging::kTops; ++i) addTop(sheet, i);
        for (int i = 0; i < Packaging::kLabels; ++i) addLabel(sheet, i);
        for (int i = 0; i < Packaging::kPalletLabels; ++i) addPalletLabel(sheet, i);
        for (int i = 0; i < Packaging::kSacks; ++i) addSack(sheet, i);
        addPlastic(sheet, {1536, 1536, 512, 272}, 600.f, 320.f, 900u, 80);
        addPlastic(sheet, {1536, 1808, 360, 240}, 600.f, 400.f, 910u, 90);
        // A lid is stiffened by a raised border and shallow troughs.
        sheet.work({1536, 1808, 360, 240}, [](float i, float j, Texel& t) {
            const float x = i * 600.f / 360.f, y = j * 400.f / 240.f, rim = std::min({x, y, 600.f - x, 400.f - y});
            const float trough = std::max(std::abs(std::fmod(x, 180.f) - 120.f) - 62.f, std::abs(y - 200.f) - 140.f);
            t.height += 2.2f * (1.f - smoothly(16.f, 24.f, rim)) - 1.8f * (1.f - smoothly(-4.f, 4.f, trough));
        });
        for (int i = 0; i < 2; ++i) addCard(sheet, i);
        addStrips(sheet);

        const auto& from = sheet.texels();
        constexpr float pitch = 1.15f;// millimetres from texel to texel
        constexpr int half = n / 2;
        std::vector<unsigned char> colour(from.size() * 4, 255), normal(from.size() * 4, 255), rough(static_cast<std::size_t>(half) * half * 4, 255);
        ThreadPool::shared().parallelFor(0, n, [&](int j) {
            for (int i = 0; i < n; ++i) {
                const auto at = [&](int x, int y) -> const Texel& { return from[static_cast<std::size_t>(std::clamp(y, 0, n - 1)) * n + static_cast<std::size_t>(std::clamp(x, 0, n - 1))]; };
                const auto& t = at(i, j);
                auto* c = &colour[(static_cast<std::size_t>(j) * n + static_cast<std::size_t>(i)) * 4];
                c[0] = noise::toByte(t.r), c[1] = noise::toByte(t.g), c[2] = noise::toByte(t.b);
                // Steps between the pieces are none in what they show.
                const auto slope = [](float d) { return std::abs(d) > 3.f ? 0.f : d / (2.f * pitch); };
                const float dx = slope(at(i + 1, j).height - at(i - 1, j).height), dy = slope(at(i, j + 1).height - at(i, j - 1).height);
                const float k = 1.f / std::sqrt(dx * dx + dy * dy + 1.f);
                auto* v = &normal[(static_cast<std::size_t>(j) * n + static_cast<std::size_t>(i)) * 4];
                v[0] = noise::toByte(0.5f - 0.5f * dx * k), v[1] = noise::toByte(0.5f - 0.5f * dy * k), v[2] = noise::toByte(0.5f + 0.5f * k);
                if (i % 2 || j % 2) continue;
                auto* q = &rough[(static_cast<std::size_t>(j / 2) * half + static_cast<std::size_t>(i / 2)) * 4];
                q[1] = noise::toByte(0.25f * (t.rough + at(i + 1, j).rough + at(i, j + 1).rough + at(i + 1, j + 1).rough));
                q[2] = 0;
            }
        });
        const auto texture = [](std::vector<unsigned char>&& px, int size, bool srgb) {
            auto t = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(size), static_cast<unsigned int>(size));
            texgen::finishTexture(t, srgb, false, 8);
            if (!srgb) t->colorSpace = ColorSpace::Linear;
            return t;
        };
        return {texture(std::move(colour), n, true), texture(std::move(normal), n, false), texture(std::move(rough), half, false)};
    }

}// namespace

std::shared_ptr<Material> build::makePackagingMaterial(const char* name) {

    static std::mutex mutex;
    static std::weak_ptr<DataTexture> colour, normal, rough;
    Pictures p;
    {
        const std::lock_guard lock(mutex);
        p = {colour.lock(), normal.lock(), rough.lock()};
        if (!p.colour || !p.normal || !p.rough) {
            p = bake();
            colour = p.colour, normal = p.normal, rough = p.rough;
        }
    }
    auto m = MeshStandardMaterial::create();
    m->name = name;
    m->vertexColors = true;
    m->map = p.colour;
    m->normalMap = p.normal;
    m->roughnessMap = p.rough;
    m->roughness = 1.f;
    m->metalness = 0.f;
    return m;
}
