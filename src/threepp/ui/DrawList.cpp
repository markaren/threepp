
#include "threepp/ui/DrawList.hpp"

#include "threepp/textures/Texture.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/utils/NumberText.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr float kPi = std::numbers::pi_v<float>;

    float clamp01(float v) { return std::clamp(v, 0.f, 1.f); }

    float encodeSRGB(float c) {
        return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f;
    }

    float decodeSRGB(float c) {
        return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }

    const std::unordered_map<std::string_view, std::uint32_t>& namedColors() {
        static const std::unordered_map<std::string_view, std::uint32_t> names{
                {"aliceblue", 0xf0f8ff}, {"antiquewhite", 0xfaebd7}, {"aqua", 0x00ffff}, {"aquamarine", 0x7fffd4},
                {"azure", 0xf0ffff}, {"beige", 0xf5f5dc}, {"bisque", 0xffe4c4}, {"black", 0x000000},
                {"blanchedalmond", 0xffebcd}, {"blue", 0x0000ff}, {"blueviolet", 0x8a2be2}, {"brown", 0xa52a2a},
                {"burlywood", 0xdeb887}, {"cadetblue", 0x5f9ea0}, {"chartreuse", 0x7fff00}, {"chocolate", 0xd2691e},
                {"coral", 0xff7f50}, {"cornflowerblue", 0x6495ed}, {"cornsilk", 0xfff8dc}, {"crimson", 0xdc143c},
                {"cyan", 0x00ffff}, {"darkblue", 0x00008b}, {"darkcyan", 0x008b8b}, {"darkgoldenrod", 0xb8860b},
                {"darkgray", 0xa9a9a9}, {"darkgreen", 0x006400}, {"darkgrey", 0xa9a9a9}, {"darkkhaki", 0xbdb76b},
                {"darkmagenta", 0x8b008b}, {"darkolivegreen", 0x556b2f}, {"darkorange", 0xff8c00}, {"darkorchid", 0x9932cc},
                {"darkred", 0x8b0000}, {"darksalmon", 0xe9967a}, {"darkseagreen", 0x8fbc8f}, {"darkslateblue", 0x483d8b},
                {"darkslategray", 0x2f4f4f}, {"darkslategrey", 0x2f4f4f}, {"darkturquoise", 0x00ced1}, {"darkviolet", 0x9400d3},
                {"deeppink", 0xff1493}, {"deepskyblue", 0x00bfff}, {"dimgray", 0x696969}, {"dimgrey", 0x696969},
                {"dodgerblue", 0x1e90ff}, {"firebrick", 0xb22222}, {"floralwhite", 0xfffaf0}, {"forestgreen", 0x228b22},
                {"fuchsia", 0xff00ff}, {"gainsboro", 0xdcdcdc}, {"ghostwhite", 0xf8f8ff}, {"gold", 0xffd700},
                {"goldenrod", 0xdaa520}, {"gray", 0x808080}, {"green", 0x008000}, {"greenyellow", 0xadff2f},
                {"grey", 0x808080}, {"honeydew", 0xf0fff0}, {"hotpink", 0xff69b4}, {"indianred", 0xcd5c5c},
                {"indigo", 0x4b0082}, {"ivory", 0xfffff0}, {"khaki", 0xf0e68c}, {"lavender", 0xe6e6fa},
                {"lavenderblush", 0xfff0f5}, {"lawngreen", 0x7cfc00}, {"lemonchiffon", 0xfffacd}, {"lightblue", 0xadd8e6},
                {"lightcoral", 0xf08080}, {"lightcyan", 0xe0ffff}, {"lightgoldenrodyellow", 0xfafad2}, {"lightgray", 0xd3d3d3},
                {"lightgreen", 0x90ee90}, {"lightgrey", 0xd3d3d3}, {"lightpink", 0xffb6c1}, {"lightsalmon", 0xffa07a},
                {"lightseagreen", 0x20b2aa}, {"lightskyblue", 0x87cefa}, {"lightslategray", 0x778899}, {"lightslategrey", 0x778899},
                {"lightsteelblue", 0xb0c4de}, {"lightyellow", 0xffffe0}, {"lime", 0x00ff00}, {"limegreen", 0x32cd32},
                {"linen", 0xfaf0e6}, {"magenta", 0xff00ff}, {"maroon", 0x800000}, {"mediumaquamarine", 0x66cdaa},
                {"mediumblue", 0x0000cd}, {"mediumorchid", 0xba55d3}, {"mediumpurple", 0x9370db}, {"mediumseagreen", 0x3cb371},
                {"mediumslateblue", 0x7b68ee}, {"mediumspringgreen", 0x00fa9a}, {"mediumturquoise", 0x48d1cc}, {"mediumvioletred", 0xc71585},
                {"midnightblue", 0x191970}, {"mintcream", 0xf5fffa}, {"mistyrose", 0xffe4e1}, {"moccasin", 0xffe4b5},
                {"navajowhite", 0xffdead}, {"navy", 0x000080}, {"oldlace", 0xfdf5e6}, {"olive", 0x808000},
                {"olivedrab", 0x6b8e23}, {"orange", 0xffa500}, {"orangered", 0xff4500}, {"orchid", 0xda70d6},
                {"palegoldenrod", 0xeee8aa}, {"palegreen", 0x98fb98}, {"paleturquoise", 0xafeeee}, {"palevioletred", 0xdb7093},
                {"papayawhip", 0xffefd5}, {"peachpuff", 0xffdab9}, {"peru", 0xcd853f}, {"pink", 0xffc0cb},
                {"plum", 0xdda0dd}, {"powderblue", 0xb0e0e6}, {"purple", 0x800080}, {"rebeccapurple", 0x663399},
                {"red", 0xff0000}, {"rosybrown", 0xbc8f8f}, {"royalblue", 0x4169e1}, {"saddlebrown", 0x8b4513},
                {"salmon", 0xfa8072}, {"sandybrown", 0xf4a460}, {"seagreen", 0x2e8b57}, {"seashell", 0xfff5ee},
                {"sienna", 0xa0522d}, {"silver", 0xc0c0c0}, {"skyblue", 0x87ceeb}, {"slateblue", 0x6a5acd},
                {"slategray", 0x708090}, {"slategrey", 0x708090}, {"snow", 0xfffafa}, {"springgreen", 0x00ff7f},
                {"steelblue", 0x4682b4}, {"tan", 0xd2b48c}, {"teal", 0x008080}, {"thistle", 0xd8bfd8},
                {"tomato", 0xff6347}, {"turquoise", 0x40e0d0}, {"violet", 0xee82ee}, {"wheat", 0xf5deb3},
                {"white", 0xffffff}, {"whitesmoke", 0xf5f5f5}, {"yellow", 0xffff00}, {"yellowgreen", 0x9acd32}};
        return names;
    }

    struct Arg {
        float value;
        bool percent;
    };

    // The numbers in "rgb(1, 2 3 / 50%)".
    std::vector<Arg> arguments(std::string_view text) {
        std::vector<Arg> out;
        while (!text.empty()) {
            float v = 0.f;
            if (utils::readNumber(text, v)) out.push_back({v, text.starts_with('%')});
            else text.remove_prefix(1);
        }
        return out;
    }

    // ---- The shapes. ui.frag and the GL pass's fragment shader say the same. ----

    float roundedBox(float px, float py, float halfW, float halfH, const float* r) {
        const float rad = px < 0.f ? (py < 0.f ? r[0] : r[3]) : (py < 0.f ? r[1] : r[2]);
        const float qx = std::abs(px) - halfW + rad;
        const float qy = std::abs(py) - halfH + rad;
        const float mx = std::max(qx, 0.f), my = std::max(qy, 0.f);
        return std::min(std::max(qx, qy), 0.f) + std::sqrt(mx * mx + my * my) - rad;
    }

    float erfApprox(float x) {
        const float s = x < 0.f ? -1.f : 1.f;
        const float a = std::abs(x);
        float y = 1.f + (0.278393f + (0.230389f + 0.078108f * (a * a)) * a) * a;
        y *= y;
        return s - s / (y * y);
    }

    // A rounded box under a Gaussian blur: exact across x, four samples along y
    // (Evan Wallace, "Fast Rounded Rectangle Shadows").
    float blurredBox(float px, float py, float halfW, float halfH, float sigma, float corner) {
        const float low = py - halfH, high = py + halfH;
        const float start = std::clamp(-3.f * sigma, low, high);
        const float end = std::clamp(3.f * sigma, low, high);
        const float step = (end - start) / 4.f;
        float y = start + step * 0.5f;
        float value = 0.f;
        for (int i = 0; i < 4; ++i) {
            const float delta = std::min(halfH - corner - std::abs(py - y), 0.f);
            const float curved = halfW - corner + std::sqrt(std::max(0.f, corner * corner - delta * delta));
            const float k = std::sqrt(0.5f) / sigma;
            const float across = 0.5f * (erfApprox((px + curved) * k) - erfApprox((px - curved) * k));
            value += across * std::exp(-(y * y) / (2.f * sigma * sigma)) / (std::sqrt(2.f * kPi) * sigma) * step;
            y += step;
        }
        return value;
    }

    // How far outside a marker of radius r about the origin.
    float markerDistance(float x, float y, int shape, float r) {
        float ax = std::abs(x), ay = std::abs(y);
        switch (static_cast<Marker>(shape)) {
            case Marker::Square: return std::max(ax, ay) - 0.886f * r;
            case Marker::Diamond: return (ax + ay - 1.2f * r) * 0.70711f;
            case Marker::TriangleUp:
            case Marker::TriangleDown: {
                const float down = shape == static_cast<int>(Marker::TriangleUp) ? y : -y;
                return std::max(down - 0.6f * r, ax * 0.86603f - down * 0.5f - 0.6f * r);
            }
            case Marker::Plus:
            case Marker::Cross: {
                if (shape == static_cast<int>(Marker::Cross)) {
                    const float u = (ax + ay) * 0.70711f, v = std::abs(ax - ay) * 0.70711f;
                    ax = u;
                    ay = v;
                }
                return std::max(std::max(ax, ay) - r, std::min(ax, ay) - 0.27f * r);
            }
            case Marker::Star: {
                const float fifth = 2.f * kPi / 5.f;
                float turn = std::atan2(x, -y) + 0.5f * fifth;
                turn = std::abs(turn - fifth * std::floor(turn / fifth) - 0.5f * fifth);
                const float length = std::sqrt(x * x + y * y);
                return length * std::sin(turn) * 0.80902f + (length * std::cos(turn) - 1.2f * r) * 0.58779f;
            }
            case Marker::Hexagon: return std::max(ax, ax * 0.5f + ay * 0.86603f) - 0.86603f * r;
            default: return std::sqrt(x * x + y * y) - r;
        }
    }

    struct Premultiplied {
        float r{}, g{}, b{}, a{};
        [[nodiscard]] Premultiplied operator*(float k) const { return {r * k, g * k, b * k, a * k}; }
    };

    Premultiplied unpack(std::uint32_t c) {
        const float a = static_cast<float>(c >> 24 & 255u) / 255.f;
        return {static_cast<float>(c & 255u) / 255.f * a, static_cast<float>(c >> 8 & 255u) / 255.f * a,
                static_cast<float>(c >> 16 & 255u) / 255.f * a, a};
    }

    Premultiplied mix(const Premultiplied& x, const Premultiplied& y, float t) {
        return {x.r + (y.r - x.r) * t, x.g + (y.g - x.g) * t, x.b + (y.b - x.b) * t, x.a + (y.a - x.a) * t};
    }

    Premultiplied over(const Premultiplied& top, const Premultiplied& under) {
        const float k = 1.f - top.a;
        return {top.r + under.r * k, top.g + under.g * k, top.b + under.b * k, top.a + under.a * k};
    }

    struct CpuImage {
        const unsigned char* data{};
        int w{}, h{}, channels{};

        [[nodiscard]] Rgba texel(int x, int y) const {
            x = std::clamp(x, 0, w - 1);
            y = std::clamp(y, 0, h - 1);
            const unsigned char* p = data + (static_cast<size_t>(y) * w + x) * channels;
            return {static_cast<float>(p[0]) / 255.f, static_cast<float>(p[1]) / 255.f, static_cast<float>(p[2]) / 255.f,
                    channels == 4 ? static_cast<float>(p[3]) / 255.f : 1.f};
        }

        [[nodiscard]] Rgba sample(float u, float v) const {
            const float fx = u * static_cast<float>(w) - 0.5f, fy = v * static_cast<float>(h) - 0.5f;
            const int x = static_cast<int>(std::floor(fx)), y = static_cast<int>(std::floor(fy));
            const float tx = fx - static_cast<float>(x), ty = fy - static_cast<float>(y);
            return texel(x, y).mix(texel(x + 1, y), tx).mix(texel(x, y + 1).mix(texel(x + 1, y + 1), tx), ty);
        }
    };

    CpuImage cpuImage(const std::shared_ptr<Texture>& texture) {
        if (!texture || texture->images().empty()) return {};
        auto& image = texture->image();
        if (image.width() == 0 || image.height() == 0) return {};
        try {
            const auto& data = image.data<unsigned char>();
            const size_t texels = static_cast<size_t>(image.width()) * image.height();
            const int channels = static_cast<int>(data.size() / texels);
            if (channels != 3 && channels != 4) return {};
            return {data.data(), static_cast<int>(image.width()), static_cast<int>(image.height()), channels};
        } catch (const std::bad_variant_access&) {
            return {};// float pixels have no place in a display-referred panel
        }
    }

}// namespace

// ---- Rect ----------------------------------------------------------------

Rect Rect::intersect(const Rect& o) const {
    const float x0 = std::max(x, o.x), y0 = std::max(y, o.y);
    const float x1 = std::min(right(), o.right()), y1 = std::min(bottom(), o.bottom());
    return {x0, y0, std::max(0.f, x1 - x0), std::max(0.f, y1 - y0)};
}

Rect Rect::inset(float by) const {
    return {x + by, y + by, std::max(0.f, w - 2.f * by), std::max(0.f, h - 2.f * by)};
}

// ---- Rgba ----------------------------------------------------------------

Rgba Rgba::fromColor(const Color& color, float alpha) {
    return {encodeSRGB(clamp01(color.r)), encodeSRGB(clamp01(color.g)), encodeSRGB(clamp01(color.b)), alpha};
}

Color Rgba::toColor() const {
    Color c;
    c.r = decodeSRGB(r);
    c.g = decodeSRGB(g);
    c.b = decodeSRGB(b);
    return c;
}

Rgba Rgba::hex(std::uint32_t rgb, float alpha) {
    return {static_cast<float>(rgb >> 16 & 255u) / 255.f, static_cast<float>(rgb >> 8 & 255u) / 255.f,
            static_cast<float>(rgb & 255u) / 255.f, alpha};
}

Rgba Rgba::mix(const Rgba& other, float t) const {
    // Premultiplied, so that fading to "transparent" does not pass through black.
    const float alpha = a + (other.a - a) * t;
    if (alpha <= 0.f) return {other.r, other.g, other.b, 0.f};
    const auto channel = [&](float x, float y) { return (x * a * (1.f - t) + y * other.a * t) / alpha; };
    return {channel(r, other.r), channel(g, other.g), channel(b, other.b), alpha};
}

std::uint32_t Rgba::packed() const {
    const auto byte = [](float v) { return static_cast<std::uint32_t>(std::lround(clamp01(v) * 255.f)); };
    return byte(r) | byte(g) << 8 | byte(b) << 16 | byte(a) << 24;
}

namespace {

    std::string_view trimmed(std::string_view s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
        return s;
    }

    // "in srgb, red 30%, rgb(0, 0, 255)": what is in a color-mix().
    std::optional<Rgba> mixed(std::string_view text) {

        std::vector<std::string_view> parts;
        int depth = 0;
        size_t from = 0;
        for (size_t i = 0; i <= text.size(); ++i) {
            if (i < text.size() && text[i] == '(') ++depth;
            else if (i < text.size() && text[i] == ')') --depth;
            else if (i == text.size() || (text[i] == ',' && depth == 0)) {
                parts.push_back(trimmed(text.substr(from, i - from)));
                from = i + 1;
            }
        }
        if (parts.size() != 3 || parts[0] != "in srgb") return std::nullopt;

        std::array<Rgba, 2> colors;
        std::array<std::optional<float>, 2> shares;
        for (size_t i = 0; i < 2; ++i) {
            auto part = parts[i + 1];
            if (!part.empty() && part.back() == '%') {
                const auto space = part.find_last_of(" \t)");
                if (space == std::string_view::npos) return std::nullopt;
                std::string_view number = part.substr(space + 1);
                float share = 0.f;
                if (!utils::readNumber(number, share) || number != "%" || share < 0.f || share > 100.f) return std::nullopt;
                shares[i] = share / 100.f;
                part = part.substr(0, space + 1);
            }
            const auto color = Rgba::parse(part);
            if (!color) return std::nullopt;
            colors[i] = *color;
        }
        float a = shares[0].value_or(shares[1] ? 1.f - *shares[1] : 0.5f), b = shares[1].value_or(1.f - a);
        const float sum = a + b;
        if (sum <= 0.f) return std::nullopt;
        // Less than all of it is so much less opaque.
        const float all = std::min(1.f, sum);
        a /= sum;
        b /= sum;
        const float alpha = colors[0].a * a + colors[1].a * b;
        if (alpha <= 0.f) return Rgba{0.f, 0.f, 0.f, 0.f};
        const auto channel = [&](float x, float y) { return (x * colors[0].a * a + y * colors[1].a * b) / alpha; };
        return Rgba{channel(colors[0].r, colors[1].r), channel(colors[0].g, colors[1].g), channel(colors[0].b, colors[1].b), alpha * all};
    }

}// namespace

std::optional<Rgba> Rgba::parse(std::string_view text) {

    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
    if (text.empty()) return std::nullopt;

    if (text.front() == '#') {
        text.remove_prefix(1);
        std::uint32_t v = 0;
        for (const char c : text) {
            if (!std::isxdigit(static_cast<unsigned char>(c))) return std::nullopt;
            v = v << 4 | static_cast<std::uint32_t>(c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
        }
        const auto nibble = [&](int i) { return static_cast<float>((v >> (4 * i) & 15u) * 17u) / 255.f; };
        const auto byte = [&](int i) { return static_cast<float>(v >> (8 * i) & 255u) / 255.f; };
        switch (text.size()) {
            case 3: return Rgba{nibble(2), nibble(1), nibble(0), 1.f};
            case 4: return Rgba{nibble(3), nibble(2), nibble(1), nibble(0)};
            case 6: return Rgba{byte(2), byte(1), byte(0), 1.f};
            case 8: return Rgba{byte(3), byte(2), byte(1), byte(0)};
            default: return std::nullopt;
        }
    }

    if (const auto open = text.find('('); open != std::string_view::npos && text.back() == ')') {
        const auto name = text.substr(0, open);
        if (name == "color-mix") return mixed(text.substr(open + 1, text.size() - open - 2));
        const auto args = arguments(text.substr(open + 1, text.size() - open - 2));
        if (args.size() < 3) return std::nullopt;
        const float alpha = args.size() > 3 ? (args[3].percent ? args[3].value / 100.f : args[3].value) : 1.f;
        if (name == "rgb" || name == "rgba") {
            const auto channel = [](const Arg& a) { return clamp01(a.value / (a.percent ? 100.f : 255.f)); };
            return Rgba{channel(args[0]), channel(args[1]), channel(args[2]), clamp01(alpha)};
        }
        if (name == "hsl" || name == "hsla") {
            const float h = std::fmod(std::fmod(args[0].value, 360.f) + 360.f, 360.f) / 30.f;
            const float s = clamp01(args[1].value / 100.f), l = clamp01(args[2].value / 100.f);
            const auto f = [&](float n) {
                const float k = std::fmod(n + h, 12.f);
                return l - s * std::min(l, 1.f - l) * std::max(-1.f, std::min({k - 3.f, 9.f - k, 1.f}));
            };
            return Rgba{f(0.f), f(8.f), f(4.f), clamp01(alpha)};
        }
        return std::nullopt;
    }

    if (text == "transparent") return Rgba{0.f, 0.f, 0.f, 0.f};
    std::string lower(text);
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (const auto it = namedColors().find(lower); it != namedColors().end()) return hex(it->second);
    return std::nullopt;
}

// ---- DrawList --------------------------------------------------------------

void DrawList::clear() {
    primitives.clear();
    commands.clear();
    ++version;
}

void DrawList::rasterize(std::vector<unsigned char>& rgba, int outWidth, int outHeight) const {

    rgba.resize(static_cast<size_t>(outWidth) * outHeight * 4, 0);

    const std::vector<unsigned char>* glyphs = atlas ? &atlas->pixels() : nullptr;
    const int atlasWidth = atlas ? atlas->width() : 0;

    for (const auto& command : commands) {

        const CpuImage image = cpuImage(command.image);

        for (std::uint32_t i = command.first; i < command.first + command.count; ++i) {

            const Primitive& p = primitives[i];
            const int kind = static_cast<int>(p.params[0]);
            const float halfW = p.rect[2] * 0.5f, halfH = p.rect[3] * 0.5f;
            const float cx = p.rect[0] + halfW, cy = p.rect[1] + halfH;
            const float sigma = p.params[2] * 0.5f;
            const float pad = kind == Primitive::Shadow ? 3.f * sigma + 1.f : 1.f;

            const int x0 = std::max({0, static_cast<int>(std::floor(p.rect[0] - pad)), static_cast<int>(std::floor(p.clip[0]))});
            const int y0 = std::max({0, static_cast<int>(std::floor(p.rect[1] - pad)), static_cast<int>(std::floor(p.clip[1]))});
            const int x1 = std::min({outWidth, static_cast<int>(std::ceil(p.rect[0] + p.rect[2] + pad)), static_cast<int>(std::ceil(p.clip[2]))});
            const int y1 = std::min({outHeight, static_cast<int>(std::ceil(p.rect[1] + p.rect[3] + pad)), static_cast<int>(std::ceil(p.clip[3]))});

            const Premultiplied fill = unpack(p.colors[0]), fill2 = unpack(p.colors[1]), border = unpack(p.colors[2]);
            const float clipRadii[4]{p.params[3], p.params[3], p.params[3], p.params[3]};
            const float clipHalfW = (p.clip[2] - p.clip[0]) * 0.5f, clipHalfH = (p.clip[3] - p.clip[1]) * 0.5f;

            // The pixels whose centre lies at least `edge` inside a box, `from` up to `to`.
            const auto within = [](float low, float high, float edge) {
                return std::pair{static_cast<int>(std::ceil(low + edge - 0.5f)), static_cast<int>(std::floor(high - edge - 0.5f)) + 1};
            };
            // Well inside the clip nothing is cut off,
            const float clipEdge = std::max(p.params[3], 0.5f) + 0.01f;
            const auto [clipX0, clipX1] = within(p.clip[0], p.clip[2], clipEdge);
            const auto [clipY0, clipY1] = within(p.clip[1], p.clip[3], clipEdge);
            // and well inside an opaque box of one colour that colour is all there is: most of what an interface is made of.
            const bool plain = kind == Primitive::Box && fill.a >= 1.f && p.colors[0] == p.colors[1];
            const float boxEdge = std::max({p.radii[0], p.radii[1], p.radii[2], p.radii[3], 0.5f + std::max(p.params[1], 0.f)}) + 0.01f;
            auto [plainX0, plainX1] = within(p.rect[0], p.rect[0] + p.rect[2], boxEdge);
            auto [plainY0, plainY1] = within(p.rect[1], p.rect[1] + p.rect[3], boxEdge);
            plainX0 = std::max({plainX0, clipX0, x0});
            plainX1 = std::min({plainX1, clipX1, x1});
            plainY0 = std::max(plainY0, clipY0);
            plainY1 = std::min(plainY1, clipY1);
            // A picture shown at its own size is its texels, one to a pixel.
            const int left = static_cast<int>(p.rect[0]), top = static_cast<int>(p.rect[1]);
            const bool upright = p.uv[1] == 1.f && p.uv[3] == 0.f;// (its first row is the bottom)
            const bool texels = kind == Primitive::Image && image.data && p.colors[0] == 0xffffffffu &&
                                p.rect[0] == static_cast<float>(left) && p.rect[1] == static_cast<float>(top) &&
                                p.rect[2] == static_cast<float>(image.w) && p.rect[3] == static_cast<float>(image.h) &&
                                p.uv[0] == 0.f && p.uv[2] == 1.f && (upright || (p.uv[1] == 0.f && p.uv[3] == 1.f)) &&
                                p.radii[0] == 0.f && p.radii[1] == 0.f && p.radii[2] == 0.f && p.radii[3] == 0.f;
            const int texelsX0 = std::max({x0, clipX0, left}), texelsX1 = std::min({x1, clipX1, left + image.w});
            const int texelsY0 = std::max(clipY0, top), texelsY1 = std::min(clipY1, top + image.h);

            const auto blend = [](unsigned char* dst, const Premultiplied& c) {
                const float da = static_cast<float>(dst[3]) / 255.f;
                const Premultiplied out = over(c, {static_cast<float>(dst[0]) / 255.f * da, static_cast<float>(dst[1]) / 255.f * da, static_cast<float>(dst[2]) / 255.f * da, da});
                const auto byte = [](float v) { return static_cast<unsigned char>(std::lround(clamp01(v) * 255.f)); };
                dst[0] = byte(out.r / out.a);
                dst[1] = byte(out.g / out.a);
                dst[2] = byte(out.b / out.a);
                dst[3] = byte(out.a);
            };

            const auto row = [&, plainX0 = plainX0, plainX1 = plainX1, plainY0 = plainY0, plainY1 = plainY1,
                              clipX0 = clipX0, clipX1 = clipX1, clipY0 = clipY0, clipY1 = clipY1](int y) {
                const bool plainRow = plain && y >= plainY0 && y < plainY1;
                const bool texelRow = texels && y >= texelsY0 && y < texelsY1;
                for (int x = x0; x < x1; ++x) {

                    if (plainRow && x >= plainX0 && x < plainX1) {
                        unsigned char* dst = rgba.data() + (static_cast<size_t>(y) * outWidth + x) * 4;
                        for (; x < plainX1; ++x, dst += 4) std::memcpy(dst, &p.colors[0], 4);
                        --x;
                        continue;
                    }

                    if (texelRow && x >= texelsX0 && x < texelsX1) {
                        const int line = upright ? image.h - 1 - (y - top) : y - top;
                        const unsigned char* src = image.data + (static_cast<size_t>(line) * image.w + (x - left)) * image.channels;
                        unsigned char* dst = rgba.data() + (static_cast<size_t>(y) * outWidth + x) * 4;
                        for (; x < texelsX1; ++x, src += image.channels, dst += 4) {
                            const unsigned char alpha = image.channels == 4 ? src[3] : 255;
                            if (alpha == 0) continue;
                            if (alpha == 255) {
                                std::memcpy(dst, src, 3);
                                dst[3] = 255;
                            } else {
                                blend(dst, unpack(static_cast<std::uint32_t>(src[0] | src[1] << 8 | src[2] << 16) | static_cast<std::uint32_t>(alpha) << 24));
                            }
                        }
                        --x;
                        continue;
                    }

                    const float fx = static_cast<float>(x) + 0.5f, fy = static_cast<float>(y) + 0.5f;
                    const float px = fx - cx, py = fy - cy;
                    Premultiplied c;

                    switch (kind) {
                        case Primitive::Box: {
                            const float d = roundedBox(px, py, halfW, halfH, p.radii);
                            const float cover = clamp01(0.5f - d);
                            if (cover <= 0.f) continue;
                            c = mix(fill, fill2, clamp01(px * p.uv[0] + py * p.uv[1] + 0.5f));
                            if (p.params[1] > 0.f) c = over(border * clamp01(0.5f + d + p.params[1]), c);
                            c = c * cover;
                            break;
                        }
                        case Primitive::Shadow: {
                            const float corner = std::max({p.radii[0], p.radii[1], p.radii[2], p.radii[3]});
                            const float cover = sigma > 0.01f
                                                        ? blurredBox(px, py, halfW, halfH, sigma, std::min({corner, halfW, halfH}))
                                                        : clamp01(0.5f - roundedBox(px, py, halfW, halfH, p.radii));
                            // A shadow lies outside the box that casts it, so a
                            // translucent box is not darkened by its own.
                            const float hw = (p.uv[2] - p.uv[0]) * 0.5f, hh = (p.uv[3] - p.uv[1]) * 0.5f;
                            const float spread = p.params[1];
                            const float inner[4]{std::max(0.f, p.radii[0] - spread), std::max(0.f, p.radii[1] - spread),
                                                 std::max(0.f, p.radii[2] - spread), std::max(0.f, p.radii[3] - spread)};
                            const float hole = clamp01(0.5f - roundedBox(fx - p.uv[0] - hw, fy - p.uv[1] - hh, hw, hh, inner));
                            c = fill * (cover * (1.f - hole));
                            break;
                        }
                        case Primitive::Glyph: {
                            if (!glyphs) continue;
                            const int gx = x - static_cast<int>(p.rect[0]), gy = y - static_cast<int>(p.rect[1]);
                            if (gx < 0 || gy < 0 || gx >= static_cast<int>(p.rect[2]) || gy >= static_cast<int>(p.rect[3])) continue;
                            const size_t texel = (static_cast<size_t>(p.uv[1]) + gy) * atlasWidth + static_cast<size_t>(p.uv[0]) + gx;
                            if (!(*glyphs)[texel]) continue;
                            c = fill * (static_cast<float>((*glyphs)[texel]) / 255.f);
                            break;
                        }
                        case Primitive::Image: {
                            if (!image.data) continue;
                            const float cover = clamp01(0.5f - roundedBox(px, py, halfW, halfH, p.radii));
                            if (cover <= 0.f) continue;
                            const float u = p.uv[0] + (p.uv[2] - p.uv[0]) * (px / p.rect[2] + 0.5f);
                            const float v = p.uv[1] + (p.uv[3] - p.uv[1]) * (py / p.rect[3] + 0.5f);
                            const Rgba s = image.sample(u, v);
                            c = Premultiplied{s.r * s.a * fill.r, s.g * s.a * fill.g, s.b * s.a * fill.b, s.a * fill.a} * cover;
                            break;
                        }
                        case Primitive::Line: {
                            const float ax = p.uv[0], ay = p.uv[1], bx = p.uv[2] - ax, by = p.uv[3] - ay;
                            // Where two segments of a polyline meet, each pixel belongs to one of them.
                            if ((fx - ax) * p.radii[1] + (fy - ay) * p.radii[2] < 0.f) continue;
                            if ((p.radii[3] != 0.f || p.params[1] != 0.f) && (fx - p.uv[2]) * p.radii[3] + (fy - p.uv[3]) * p.params[1] >= 0.f) continue;
                            const float len2 = bx * bx + by * by;
                            const float t = len2 > 0.f ? clamp01(((fx - ax) * bx + (fy - ay) * by) / len2) : 0.f;
                            const float dx = fx - ax - bx * t, dy = fy - ay - by * t;
                            const float w = std::max(p.radii[0], 1.f);
                            const float off = std::sqrt(dx * dx + dy * dy);
                            const float cover = clamp01(0.5f + w * 0.5f - off) * std::min(p.radii[0], 1.f);
                            if (cover <= 0.f) continue;
                            c = mix(fill, fill2, t) * cover;
                            break;
                        }
                        case Primitive::Arc: {
                            const float r = std::sqrt(px * px + py * py);
                            const float ring = std::abs(r - halfW + p.radii[0] * 0.5f) - p.radii[0] * 0.5f;
                            const float half = (p.uv[1] - p.uv[0]) * 0.5f, mid = p.uv[0] + half;
                            const float ca = std::cos(mid), sa = std::sin(mid);
                            const float a = std::abs(std::atan2(-px * sa + py * ca, px * ca + py * sa)) - half;
                            const float d = half >= kPi ? ring : std::max(ring, a * r);
                            c = fill * clamp01(0.5f - d);
                            break;
                        }
                        case Primitive::Area: {
                            const bool turned = p.params[1] > 0.5f;
                            const float sx = turned ? fy : fx, sy = turned ? fx : fy;
                            const float start = p.rect[turned ? 1 : 0], length = p.rect[turned ? 3 : 2];
                            // Pixels whose centre it has, so that its neighbours leave no seam.
                            if (sx < start || sx >= start + length) continue;
                            const float slopeA = (p.uv[1] - p.uv[0]) / length, slopeB = (p.uv[3] - p.uv[2]) / length;
                            const float a = p.uv[0] + slopeA * (sx - start), b = p.uv[2] + slopeB * (sx - start);
                            const float cover = clamp01(0.5f + (sy - a) / std::sqrt(1.f + slopeA * slopeA)) + clamp01(0.5f + (b - sy) / std::sqrt(1.f + slopeB * slopeB)) - 1.f;
                            if (cover <= 0.f) continue;
                            c = mix(fill, fill2, clamp01((sy - p.radii[0]) / (p.radii[1] - p.radii[0]))) * cover;
                            break;
                        }
                        case Primitive::Mark: {
                            const float d = markerDistance(px, py, static_cast<int>(p.uv[0] + 0.5f), p.uv[1]);
                            const float cover = clamp01(0.5f - d + p.uv[2]);
                            if (cover <= 0.f) continue;
                            c = mix(border, fill, clamp01(0.5f - d)) * cover;
                            break;
                        }
                        case Primitive::Triangle: {
                            const auto beyond = [&](float ax, float ay, float bx, float by) {
                                const float ex = bx - ax, ey = by - ay;
                                return ((fx - ax) * ey - (fy - ay) * ex) / std::max(std::sqrt(ex * ex + ey * ey), 1.0e-6f);
                            };
                            const float d = std::max({beyond(p.uv[0], p.uv[1], p.uv[2], p.uv[3]), beyond(p.uv[2], p.uv[3], p.radii[0], p.radii[1]),
                                                      beyond(p.radii[0], p.radii[1], p.uv[0], p.uv[1])});
                            c = fill * clamp01(0.5f - d);
                            break;
                        }
                        default: continue;
                    }

                    if (x < clipX0 || x >= clipX1 || y < clipY0 || y >= clipY1)
                        c = c * clamp01(0.5f - roundedBox(fx - p.clip[0] - clipHalfW, fy - p.clip[1] - clipHalfH, clipHalfW, clipHalfH, clipRadii));
                    if (c.a <= 0.f) continue;

                    blend(rgba.data() + (static_cast<size_t>(y) * outWidth + x) * 4, c);
                }
            };
            // The rows do not depend on each other. (A small shape is drawn before the threads are awake.)
            if (static_cast<std::int64_t>(x1 - x0) * (y1 - y0) > 8192) ThreadPool::shared().parallelFor(y0, y1, row);
            else for (int y = y0; y < y1; ++y) row(y);
        }
    }
}

// ---- Painter ---------------------------------------------------------------

namespace {

    bool visible(const Rect& r, const Rect& clip, float pad = 0.f) {
        return r.x - pad < clip.right() && r.right() + pad > clip.x && r.y - pad < clip.bottom() && r.bottom() + pad > clip.y;
    }

    // CSS: corners that would overlap shrink together.
    void setRadii(float* out, const Radii& radii, float scale, const Rect& pixels) {
        float k = 1.f;
        const auto fit = [&](float a, float b, float side) {
            if ((a + b) * scale > side && a + b > 0.f) k = std::min(k, side / ((a + b) * scale));
        };
        fit(radii[0], radii[1], pixels.w);
        fit(radii[2], radii[3], pixels.w);
        fit(radii[1], radii[2], pixels.h);
        fit(radii[3], radii[0], pixels.h);
        for (int i = 0; i < 4; ++i) out[i] = radii[i] * scale * k;
    }

}// namespace

Painter::Painter(DrawList& list, float scale): list_(list), scale_(scale) {

    clips_.push_back({{0.f, 0.f, list.width, list.height}, 0.f});
}

Rect Painter::snapped(const Rect& rect) const {
    // Edges land on pixel rows and columns, so a hairline is one crisp pixel and
    // two boxes that touch leave no seam.
    const float x0 = std::round(rect.x * scale_), y0 = std::round(rect.y * scale_);
    const float x1 = std::round(rect.right() * scale_), y1 = std::round(rect.bottom() * scale_);
    return {x0, y0, x1 - x0, y1 - y0};
}

std::uint32_t Painter::color(const Rgba& c) const {
    return c.faded(opacities_.back()).packed();
}

Primitive& Painter::push(Primitive::Kind kind, const Rect& pixels, const std::shared_ptr<Texture>& image) {

    auto& commands = list_.commands;
    // Everything that samples no image can share a command with what went before.
    if (commands.empty() || (image && commands.back().image && commands.back().image != image)) {
        commands.push_back({static_cast<std::uint32_t>(list_.primitives.size()), 0, image});
    } else if (image) {
        commands.back().image = image;
    }
    ++commands.back().count;

    auto& p = list_.primitives.emplace_back();
    const Clip& clip = clips_.back();
    p.rect[0] = pixels.x;
    p.rect[1] = pixels.y;
    p.rect[2] = pixels.w;
    p.rect[3] = pixels.h;
    p.clip[0] = clip.rect.x;
    p.clip[1] = clip.rect.y;
    p.clip[2] = clip.rect.right();
    p.clip[3] = clip.rect.bottom();
    p.params[0] = static_cast<float>(kind);
    p.params[3] = clip.radius;
    return p;
}

void Painter::box(const Rect& rect, const BoxPaint& paint) {

    const Rect px = snapped(rect);
    const bool bordered = paint.borderWidth > 0.f && paint.border.a > 0.f;
    if (px.w <= 0.f || px.h <= 0.f || !visible(px, clips_.back().rect)) return;
    if (paint.fill.a <= 0.f && !(paint.fill2 && paint.fill2->a > 0.f) && !bordered) return;

    auto& p = push(Primitive::Box, px);
    setRadii(p.radii, paint.radii, scale_, px);
    p.colors[0] = color(paint.fill);
    p.colors[1] = paint.fill2 ? color(*paint.fill2) : p.colors[0];
    if (paint.fill2) {
        const float dx = std::sin(paint.angle), dy = -std::cos(paint.angle);
        const float length = std::abs(px.w * dx) + std::abs(px.h * dy);
        p.uv[0] = dx / length;
        p.uv[1] = dy / length;
    }
    if (bordered) {
        p.colors[2] = color(paint.border);
        p.params[1] = std::max(1.f, std::round(paint.borderWidth * scale_));
    }
}

void Painter::fill(const Rect& rect, const Rgba& color, float radius) {
    BoxPaint paint;
    paint.fill = color;
    paint.radii = {radius, radius, radius, radius};
    box(rect, paint);
}

void Painter::shadow(const Rect& rect, const Radii& radii, float offsetX, float offsetY, float blur, float spread, const Rgba& c) {

    const Rect hole = snapped(rect);
    const float s = std::round(spread * scale_);
    const Rect px{hole.x + offsetX * scale_ - s, hole.y + offsetY * scale_ - s, hole.w + 2.f * s, hole.h + 2.f * s};
    if (c.a <= 0.f || px.w <= 0.f || px.h <= 0.f || !visible(px, clips_.back().rect, 1.5f * blur * scale_ + 1.f)) return;

    auto& p = push(Primitive::Shadow, px);
    setRadii(p.radii, radii, scale_, hole);
    for (float& r : p.radii) r = r > 0.f ? std::max(0.f, r + s) : 0.f;
    p.uv[0] = hole.x;
    p.uv[1] = hole.y;
    p.uv[2] = hole.right();
    p.uv[3] = hole.bottom();
    p.params[1] = s;
    p.params[2] = blur * scale_;
    p.colors[0] = color(c);
}

void Painter::image(const Rect& rect, const std::shared_ptr<Texture>& texture, const Radii& radii, const Rgba& tint,
                    const std::array<float, 4>& uv) {

    const Rect px = snapped(rect);
    if (!texture || px.w <= 0.f || px.h <= 0.f || !visible(px, clips_.back().rect)) return;

    auto& p = push(Primitive::Image, px, texture);
    setRadii(p.radii, radii, scale_, px);
    // A texture's first row is the bottom of the picture, as everywhere in threepp.
    p.uv[0] = uv[0];
    p.uv[1] = 1.f - uv[1];
    p.uv[2] = uv[2];
    p.uv[3] = 1.f - uv[3];
    p.colors[0] = color(tint);
    // VulkanRenderer has the GPU decode these, and has to be told to undo it.
    p.colors[3] = texture->colorSpace == ColorSpace::sRGB ? 1u : 0u;
}

void Painter::line(const Vector2& from, const Vector2& to, float thickness, const Rgba& c) {

    const float ax = from.x * scale_, ay = from.y * scale_, bx = to.x * scale_, by = to.y * scale_;
    const float w = thickness * scale_, pad = std::max(w, 1.f) * 0.5f;
    const Rect px{std::min(ax, bx) - pad, std::min(ay, by) - pad, std::abs(bx - ax) + 2.f * pad, std::abs(by - ay) + 2.f * pad};
    if (c.a <= 0.f || w <= 0.f || !visible(px, clips_.back().rect, 1.f)) return;

    auto& p = push(Primitive::Line, px);
    p.radii[0] = w;
    p.uv[0] = ax;
    p.uv[1] = ay;
    p.uv[2] = bx;
    p.uv[3] = by;
    p.colors[0] = p.colors[1] = color(c);
}

void Painter::polyline(const std::vector<Vector2>& points, float thickness, const Rgba& c) {
    const std::uint32_t packed = color(c);
    polyline(points, thickness, &packed, 0);
}

void Painter::polyline(const std::vector<Vector2>& points, float thickness, const std::vector<Rgba>& colors) {
    if (colors.size() < points.size()) return;
    std::vector<std::uint32_t> packed(points.size());
    for (size_t i = 0; i < points.size(); ++i) packed[i] = color(colors[i]);
    polyline(points, thickness, packed.data(), 1);
}

void Painter::polyline(const std::vector<Vector2>& points, float thickness, const std::uint32_t* colors, size_t stride) {

    const float w = thickness * scale_, pad = std::max(w, 1.f) * 0.5f;
    if (w <= 0.f) return;

    // The points without those that coincide, in pixels.
    std::vector<Vector2> at;
    std::vector<size_t> from;
    at.reserve(points.size());
    from.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        const Vector2 q = points[i] * scale_;
        if (!at.empty() && std::abs(q.x - at.back().x) + std::abs(q.y - at.back().y) < 1.0e-3f) continue;
        at.push_back(q);
        from.push_back(i);
    }
    if (at.size() == 1 && points.size() > 1) {// all in one place: a dot
        at.push_back(at.front());
        from.push_back(from.front());
    }

    const Rect clip = clips_.back().rect;
    const auto direction = [&](size_t i) {
        const Vector2 d = at[i + 1] - at[i];
        const float length = std::sqrt(d.x * d.x + d.y * d.y);
        return std::pair{length > 0.f ? d / length : Vector2(), length};
    };

    std::pair<Vector2, float> now;
    Vector2 cut;// the normal of the line that parts this segment from the one before
    if (at.size() > 1) now = direction(0);
    for (size_t i = 0; i + 1 < at.size(); ++i) {
        const std::pair<Vector2, float> next = i + 2 < at.size() ? direction(i + 1) : std::pair<Vector2, float>{};
        // It halves the turn. Segments too short for that overlap instead.
        Vector2 after;
        if (next.second > 0.f) {
            const float cosine = std::clamp(now.first.dot(next.first), -1.f, 1.f);
            const float halfTurn = std::sqrt((1.f - cosine) / std::max(1.f + cosine, 1.0e-6f));
            if (std::min(now.second, next.second) > (pad + 1.f) * halfTurn) after = now.first + next.first;
        }
        const Vector2 &a = at[i], &b = at[i + 1];
        const Rect px{std::min(a.x, b.x) - pad, std::min(a.y, b.y) - pad, std::abs(b.x - a.x) + 2.f * pad, std::abs(b.y - a.y) + 2.f * pad};
        const std::uint32_t c0 = colors[from[i] * stride], c1 = colors[from[i + 1] * stride];
        if (((c0 | c1) >> 24) != 0 && visible(px, clip, 1.f)) {
            auto& p = push(Primitive::Line, px);
            p.radii[0] = w;
            p.radii[1] = cut.x;
            p.radii[2] = cut.y;
            p.radii[3] = after.x;
            p.params[1] = after.y;
            p.uv[0] = a.x;
            p.uv[1] = a.y;
            p.uv[2] = b.x;
            p.uv[3] = b.y;
            p.colors[0] = c0;
            p.colors[1] = c1;
        }
        cut = after;
        now = next;
    }
}

void Painter::marker(Marker shape, const Vector2& center, float radius, const Rgba& fill, float ring, const Rgba& ringColor) {

    const float r = radius * scale_, around = std::max(0.f, ring * scale_);
    const float reach = 1.25f * r + around;
    const Rect px{center.x * scale_ - reach, center.y * scale_ - reach, 2.f * reach, 2.f * reach};
    if (r <= 0.f || (fill.a <= 0.f && (around <= 0.f || ringColor.a <= 0.f)) || !visible(px, clips_.back().rect, 1.f)) return;

    auto& p = push(Primitive::Mark, px);
    p.uv[0] = static_cast<float>(shape);
    p.uv[1] = r;
    p.uv[2] = around;
    p.colors[0] = color(fill);
    p.colors[2] = around > 0.f ? color(ringColor) : p.colors[0];
}

void Painter::arc(const Vector2& center, float radius, float thickness, float from, float to, const Rgba& c) {

    const float r = radius * scale_;
    const Rect px{center.x * scale_ - r, center.y * scale_ - r, 2.f * r, 2.f * r};
    if (c.a <= 0.f || r <= 0.f || to <= from || !visible(px, clips_.back().rect, 1.f)) return;

    auto& p = push(Primitive::Arc, px);
    p.radii[0] = std::min(thickness * scale_, r);
    p.uv[0] = from;
    p.uv[1] = to;
    p.colors[0] = color(c);
}

void Painter::triangle(const Vector2& a, const Vector2& b, const Vector2& c, const Rgba& fill) {

    const Vector2 p0 = a * scale_;
    Vector2 p1 = b * scale_, p2 = c * scale_;
    const float turn = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    if (std::abs(turn) < 1.0e-4f || fill.a <= 0.f) return;
    if (turn < 0.f) std::swap(p1, p2);
    const float x = std::min({p0.x, p1.x, p2.x}), y = std::min({p0.y, p1.y, p2.y});
    const Rect px{x, y, std::max({p0.x, p1.x, p2.x}) - x, std::max({p0.y, p1.y, p2.y}) - y};
    if (!visible(px, clips_.back().rect, 1.f)) return;

    auto& p = push(Primitive::Triangle, px);
    p.uv[0] = p0.x;
    p.uv[1] = p0.y;
    p.uv[2] = p1.x;
    p.uv[3] = p1.y;
    p.radii[0] = p2.x;
    p.radii[1] = p2.y;
    p.colors[0] = color(fill);
}

void Painter::area(const std::vector<Vector2>& points, float baseline, const Rgba& top, const Rgba& bottom) {

    float highest = baseline;
    std::vector<Vector2> base;
    base.reserve(points.size());
    for (const auto& q : points) {
        highest = std::min(highest, q.y);
        base.emplace_back(q.x, baseline);
    }
    if (highest < baseline) band(points, base, {highest, baseline}, top, bottom);
}

void Painter::band(const std::vector<Vector2>& above, const std::vector<Vector2>& below, const std::pair<float, float>& between,
                   const Rgba& first, const Rgba& second, bool upright) {

    const std::uint32_t c0 = color(first), c1 = color(second);
    if ((c0 | c1) >> 24 == 0) return;

    for (size_t i = 0; i + 1 < std::min(above.size(), below.size()); ++i) {
        // Along the band, and across it.
        const auto along = [&](const Vector2& q) { return (upright ? q.y : q.x) * scale_; };
        const auto across = [&](const Vector2& q) { return (upright ? q.x : q.y) * scale_; };
        const float start = along(above[i]), length = along(above[i + 1]) - start;
        const float a0 = across(above[i]), a1 = across(above[i + 1]), b0 = across(below[i]), b1 = across(below[i + 1]);
        const float low = std::min({a0, a1, b0, b1}), high = std::max({a0, a1, b0, b1});
        if (!(length > 0.f)) continue;
        const Rect px = upright ? Rect{low, start, high - low, length} : Rect{start, low, length, high - low};
        if (!visible(px, clips_.back().rect, 1.f)) continue;
        auto& p = push(Primitive::Area, px);
        p.uv[0] = a0;
        p.uv[1] = a1;
        p.uv[2] = b0;
        p.uv[3] = b1;
        p.radii[0] = between.first * scale_;
        p.radii[1] = between.second * scale_;
        if (p.radii[0] == p.radii[1]) p.radii[1] += 1.f;
        p.params[1] = upright ? 1.f : 0.f;
        p.colors[0] = c0;
        p.colors[1] = c1;
    }
}

float Painter::text(std::string_view text, float x, float baseline, const FontFace& face, float size, const Rgba& c,
                    float letterSpacing) {

    const std::uint32_t packed = color(c);
    const float pixelSize = size * scale_;
    const float baseRow = std::round(baseline * scale_);
    const Rect clipRect = clips_.back().rect;
    const bool drawn = packed >> 24 != 0 && pixelSize >= 1.f && list_.atlas;

    for (size_t pos = 0; pos < text.size();) {
        const char32_t ch = nextCodePoint(text, pos);
        if (drawn && ch != U' ' && ch != U'\n') {
            const float penX = x * scale_;
            const float column = std::floor(penX);
            const int phase = std::min(3, static_cast<int>((penX - column) * 4.f));
            const auto& g = list_.atlas->glyph(face, ch, pixelSize, phase);
            const Rect px{column + static_cast<float>(g.left), baseRow + static_cast<float>(g.top), static_cast<float>(g.w), static_cast<float>(g.h)};
            if (g.w > 0 && visible(px, clipRect)) {
                auto& p = push(Primitive::Glyph, px);
                p.uv[0] = static_cast<float>(g.x);
                p.uv[1] = static_cast<float>(g.y);
                p.colors[0] = packed;
            }
        }
        x += face.advance(ch, size) + letterSpacing;
    }
    return x;
}

void Painter::textUp(std::string_view text, float x, float y, const FontFace& face, float size, const Rgba& c) {

    const std::uint32_t packed = color(c);
    const float pixelSize = size * scale_;
    if (packed >> 24 == 0 || pixelSize < 1.f || !list_.atlas) return;
    const float column = std::round(x * scale_);
    const Rect clipRect = clips_.back().rect;

    float pen = -y * scale_;// upwards
    for (size_t pos = 0; pos < text.size();) {
        const char32_t ch = nextCodePoint(text, pos);
        const float row = std::floor(pen);
        const int phase = std::min(3, static_cast<int>((pen - row) * 4.f));
        const auto& g = list_.atlas->glyph(face, ch, pixelSize, phase, true);
        const Rect px{column + static_cast<float>(g.left), -row + static_cast<float>(g.top), static_cast<float>(g.w), static_cast<float>(g.h)};
        if (g.w > 0 && visible(px, clipRect)) {
            auto& p = push(Primitive::Glyph, px);
            p.uv[0] = static_cast<float>(g.x);
            p.uv[1] = static_cast<float>(g.y);
            p.colors[0] = packed;
        }
        pen += face.advance(ch, size) * scale_;
    }
}

void Painter::pushClip(const Rect& rect, float radius) {

    const Clip outer = clips_.back();
    const Rect px = snapped(rect);
    const Rect both = px.intersect(outer.rect);
    // One rounded clip at a time: an inner one that reaches past the outer's
    // edges keeps the outer's corners.
    const bool inside = both == px;
    // No more than makes a pill of it, as the corners of a box.
    clips_.push_back({both, std::min({inside ? radius * scale_ : outer.radius, both.w * 0.5f, both.h * 0.5f})});
}

void Painter::popClip() {
    if (clips_.size() > 1) clips_.pop_back();
}

Rect Painter::clip() const {
    const Rect& r = clips_.back().rect;
    return {r.x / scale_, r.y / scale_, r.w / scale_, r.h / scale_};
}

void Painter::pushOpacity(float opacity) { opacities_.push_back(opacities_.back() * opacity); }

void Painter::popOpacity() {
    if (opacities_.size() > 1) opacities_.pop_back();
}
