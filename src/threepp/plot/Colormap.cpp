#include "threepp/plot/Colormap.hpp"
#include "threepp/plot/Theme.hpp"

#include "Internal.hpp"
#include "ColormapData.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace threepp;
using namespace threepp::plot;
using threepp::ui::Rgba;

namespace {

    float decode(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
    float encode(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f; }

    struct Lab {
        float l, a, b;
    };

    Lab toLab(const Rgba& c) {
        const float r = decode(c.r), g = decode(c.g), b = decode(c.b);
        const float l = std::cbrt(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
        const float m = std::cbrt(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
        const float s = std::cbrt(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
        return {0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
                1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
                0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s};
    }

    Rgba fromLab(const Lab& c, float alpha) {
        const float l = std::pow(c.l + 0.3963377774f * c.a + 0.2158037573f * c.b, 3.f);
        const float m = std::pow(c.l - 0.1055613458f * c.a - 0.0638541728f * c.b, 3.f);
        const float s = std::pow(c.l - 0.0894841775f * c.a - 1.2914855480f * c.b, 3.f);
        const auto channel = [](float v) { return encode(std::clamp(v, 0.f, 1.f)); };
        return {channel(4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s),
                channel(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s),
                channel(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s), alpha};
    }

    // One hue, from what recedes into a light background to what stands out on it.
    const std::vector<std::uint32_t> kBlues{0xe9f2fd, 0xcce3fd, 0xb6d5f8, 0x9dc8f7, 0x84b9f3, 0x6aabf1, 0x519ced, 0x338ced, 0x257de0, 0x2370cd, 0x1b64be, 0x1757ac, 0x0f4a96, 0x0e3d7e};
    const std::vector<std::uint32_t> kBluesOnDark{0x1d2836, 0x123056, 0x0e3d7e, 0x0f4a96, 0x1757ac, 0x1b64be, 0x2370cd, 0x257de0, 0x338ced, 0x519ced, 0x6aabf1, 0x84b9f3, 0x9dc8f7, 0xb6d5f8, 0xcce3fd};

    // The two arms of what diverges, from the middle outwards; the middle is the theme's.
    const std::vector<std::uint32_t> kBalance{0x0e3d7e, 0x257de0, 0x84b9f3, 0, 0xf5a08f, 0xdc3c3d, 0x7c1620};
    const std::vector<std::uint32_t> kTidal{0x064b46, 0x12958a, 0x7fcfc4, 0, 0xf5b878, 0xd9730d, 0x7a3a06};

    // On a dark ground what is far from the middle is bright, as it is dark on a light one.
    const std::vector<std::uint32_t> kBalanceOnDark{0xb6d5f8, 0x4a9bf2, 0x1d5596, 0, 0x93322f, 0xf0625a, 0xffc0b6};
    const std::vector<std::uint32_t> kTidalOnDark{0x9eeadd, 0x14ad9c, 0x0e5f57, 0, 0x8c4d14, 0xf08a2a, 0xffd5a3};

    std::vector<Rgba> colors(const std::vector<std::uint32_t>& hex, const Rgba& middle = {}) {
        std::vector<Rgba> out;
        for (const auto c : hex) out.push_back(c == 0 && hex.size() == 7 ? middle : Rgba::hex(c));
        return out;
    }

}// namespace

Colormap::Colormap(const char* name): Colormap(std::string(name)) {}

Colormap::Colormap(const std::string& name) {

    std::string base = name;
    const bool turned = base.ends_with("_r");
    if (turned) base.resize(base.size() - 2);

    if (base == "blues") {
        kind_ = Kind::Blues;
        fill(colors(kBlues));
    } else if (base == "balance" || base == "tidal") {
        kind_ = base == "balance" ? Kind::Balance : Kind::Tidal;
        fill(colors(base == "balance" ? kBalance : kTidal, Rgba::hex(0xefefef)));
    } else {
        const auto& data = colormapData();
        const auto it = std::find_if(data.begin(), data.end(), [&](const auto& m) { return m.first == base; });
        if (it == data.end()) {
            std::string known;
            for (const auto& n : names()) known += (known.empty() ? "" : ", ") + n;
            throw std::invalid_argument("Colormap: there is no '" + name + "'. There are " + known);
        }
        fill(colors(it->second));
    }
    if (turned) *this = reversed();
}

Colormap::Colormap(std::vector<Rgba> colors) {
    if (colors.empty()) throw std::invalid_argument("Colormap: no colours given");
    fill(colors);
}

Colormap::Colormap(const std::vector<std::string>& css) {
    std::vector<Rgba> colors;
    for (const auto& c : css) colors.push_back(*Ink(c));
    if (colors.empty()) throw std::invalid_argument("Colormap: no colours given");
    fill(colors);
}

void Colormap::fill(const std::vector<Rgba>& knots) {

    // Between knots in OKLab, so that the way from one colour to the next does not
    // go through a darker or a duller one.
    std::vector<Lab> lab;
    lab.reserve(knots.size());
    for (const auto& k : knots) lab.push_back(toLab(k));

    table_.resize(256);
    for (int i = 0; i < 256; ++i) {
        const float at = static_cast<float>(i) / 255.f * static_cast<float>(knots.size() - 1);
        const size_t k = std::min(static_cast<size_t>(at), knots.size() - (knots.size() > 1 ? 2 : 1));
        const size_t next = std::min(k + 1, knots.size() - 1);
        const float t = at - static_cast<float>(k);
        const Lab &a = lab[k], &b = lab[next];
        table_[i] = fromLab({a.l + (b.l - a.l) * t, a.a + (b.a - a.a) * t, a.b + (b.b - a.b) * t}, knots[k].a + (knots[next].a - knots[k].a) * t);
    }
}

Rgba Colormap::operator()(double t) const {
    if (!(t > 0.0)) return table_.front();
    if (t >= 1.0) return table_.back();
    const double at = t * 255.0;
    const auto i = static_cast<size_t>(at);
    return table_[i].mix(table_[i + 1], static_cast<float>(at - static_cast<double>(i)));
}

Colormap Colormap::reversed() const {
    Colormap out = *this;
    std::reverse(out.table_.begin(), out.table_.end());
    out.turned_ = !turned_;
    return out;
}

Colormap Colormap::on(const Theme& theme) const {

    if (kind_ == Kind::Plain) return *this;
    const bool dark = isDark(theme);
    Colormap out = *this;
    if (kind_ == Kind::Blues) out.fill(colors(dark ? kBluesOnDark : kBlues));
    else if (kind_ == Kind::Balance) out.fill(colors(dark ? kBalanceOnDark : kBalance, theme.middle));
    else out.fill(colors(dark ? kTidalOnDark : kTidal, theme.middle));
    if (turned_) std::reverse(out.table_.begin(), out.table_.end());
    return out;
}

const std::vector<std::string>& Colormap::names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> out;
        for (const auto& [name, colors] : colormapData()) out.emplace_back(name);
        out.insert(out.end(), {"blues", "balance", "tidal"});
        return out;
    }();
    return names;
}

// ---- Theme ------------------------------------------------------------------

Theme Theme::dark() {
    Theme t;
    t.background = Rgba::hex(0x191919);
    t.text = Rgba::hex(0xefefef);
    t.muted = Rgba::hex(0x9c9c9c);
    t.grid = Rgba::hex(0x303030);
    t.axis = Rgba::hex(0x575757);
    t.middle = Rgba::hex(0x383838);
    for (const auto c : {0x338cedu, 0xe76624u, 0x00a888u, 0xd28e05u, 0xe24d8bu, 0x0aac23u, 0x9887efu, 0xeb6263u}) t.series.push_back(Rgba::hex(c));
    return t;
}

Theme Theme::light() {
    Theme t;
    t.background = Rgba::hex(0xffffff);
    t.text = Rgba::hex(0x191919);
    t.muted = Rgba::hex(0x666666);
    t.grid = Rgba::hex(0xe7e7e7);
    t.axis = Rgba::hex(0xb4b4b4);
    t.middle = Rgba::hex(0xefefef);
    for (const auto c : {0x257de0u, 0xf47230u, 0x00b894u, 0xf2a600u, 0xee7facu, 0x008a17u, 0x6a4ce2u, 0xec4647u}) t.series.push_back(Rgba::hex(c));
    return t;
}

Theme Theme::paper() {
    Theme t = light();
    t.text = Rgba::hex(0x000000);
    t.muted = Rgba::hex(0x333333);
    t.axis = Rgba::hex(0x808080);
    t.fontSize = 14;
    t.titleSize = 16;
    return t;
}

Theme Theme::neon() {
    Theme t = dark();
    t.background = Rgba::hex(0x0a0e1f);
    t.text = Rgba::hex(0xf0f6ff);
    t.muted = Rgba::hex(0x8c9bc4);
    t.grid = Rgba::hex(0x182040);
    t.axis = Rgba::hex(0x3a4678);
    t.middle = Rgba::hex(0x1c2444);
    t.series.clear();
    for (const auto c : {0x22d3eeu, 0xff4d9du, 0xa3e635u, 0x9d7bffu, 0xffb020u, 0x5aa2ffu, 0x2ee6a6u, 0xff7043u}) t.series.push_back(Rgba::hex(c));
    t.glow = 1;
    return t;
}

Theme Theme::named(const std::string& name) {
    if (name == "dark") return dark();
    if (name == "light") return light();
    if (name == "paper") return paper();
    if (name == "neon") return neon();
    throw std::invalid_argument("plot theme: 'dark', 'light', 'paper' or 'neon', not '" + name + "'");
}

namespace {
    Theme& current() {
        static Theme theme = Theme::dark();
        return theme;
    }
}// namespace

void Theme::setDefault(const Theme& theme) { current() = theme; }
const Theme& Theme::standard() { return current(); }
