
#include "threepp/ui/Svg.hpp"

#include "Coverage.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/loaders/SVGLoader.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/utils/Log.hpp"
#include "threepp/utils/NumberText.hpp"
#include "threepp/utils/StringUtils.hpp"

#include "pugixml.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <vector>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constinit log::Category kLog{"ui"};
    constexpr int kLargest = 4096;// pixels along a side; larger is enlarged from it

    // Pixels, or nothing for a share of something (%, em).
    std::optional<float> length(const char* text) {
        const std::string s = utils::trim(text);
        std::string_view unit = s;
        float v = 0.f;
        if (!utils::readNumber(unit, v)) return std::nullopt;
        const float k = unit.empty() || unit == "px" ? 1.f
                        : unit == "pt"               ? 96.f / 72.f
                        : unit == "pc"               ? 16.f
                        : unit == "in"               ? 96.f
                        : unit == "cm"               ? 96.f / 2.54f
                        : unit == "mm"               ? 96.f / 25.4f
                                                     : 0.f;
        return v * k > 0.f ? std::optional(v * k) : std::nullopt;
    }

    // A number or a percentage; `otherwise` for anything else.
    float share(const std::string& text, float otherwise) {
        std::string_view rest = text;
        float v = 0.f;
        if (!utils::readNumber(rest, v)) return otherwise;
        return rest.starts_with('%') ? v / 100.f : v;
    }

    struct Paint {
        bool used{false};
        bool text{false};// in the colour of the text, with the alpha of `color`
        Rgba color{0.f, 0.f, 0.f, 1.f};
    };

    // What an attribute says, or the style attribute, which weighs more.
    std::string property(const pugi::xml_node& node, const std::string& name) {
        std::string value = node.attribute(name.c_str()).value();
        for (const auto& declaration : utils::split(node.attribute("style").value(), ';')) {
            const auto colon = declaration.find(':');
            if (colon != std::string::npos && utils::trim(declaration.substr(0, colon)) == name) value = utils::trim(declaration.substr(colon + 1));
        }
        return utils::trim(value);
    }

    pugi::xml_node byId(const pugi::xml_node& root, const std::string& id) {
        return root.find_node([&](const pugi::xml_node& n) { return id == n.attribute("id").value(); });
    }

    // The average along a gradient: the one colour nearest to it.
    std::optional<Rgba> averageOf(const pugi::xml_node& root, const std::string& id) {

        auto gradient = byId(root, id);
        for (int hops = 0; gradient && !gradient.child("stop") && hops < 8; ++hops) {
            std::string other = gradient.attribute("href").value();
            if (other.empty()) other = gradient.attribute("xlink:href").value();
            gradient = other.starts_with('#') ? byId(root, other.substr(1)) : pugi::xml_node();
        }

        std::vector<std::pair<float, Rgba>> stops;
        for (const auto& stop : gradient.children("stop")) {
            const float offset = std::clamp(share(property(stop, "offset"), 0.f), stops.empty() ? 0.f : stops.back().first, 1.f);
            Rgba color = Rgba::parse(property(stop, "stop-color")).value_or(Rgba{0.f, 0.f, 0.f, 1.f});
            color.a *= std::clamp(share(property(stop, "stop-opacity"), 1.f), 0.f, 1.f);
            stops.emplace_back(offset, color);
        }
        if (stops.empty()) return std::nullopt;
        stops.insert(stops.begin(), {0.f, stops.front().second});
        stops.emplace_back(1.f, stops.back().second);

        std::array<float, 4> sum{};
        for (size_t i = 1; i < stops.size(); ++i) {
            const Rgba c = stops[i - 1].second.mix(stops[i].second, 0.5f);
            const float part = stops[i].first - stops[i - 1].first;
            sum[0] += c.r * part;
            sum[1] += c.g * part;
            sum[2] += c.b * part;
            sum[3] += c.a * part;
        }
        return Rgba{sum[0], sum[1], sum[2], sum[3]};
    }

}// namespace

struct Svg::Impl {

    struct Layer {
        SVGLoader::SVGData data;
        Paint fill, stroke;
    };

    struct Drawn {
        int width, height;
        std::array<float, 4> text;
        std::weak_ptr<Texture> texture;
    };

    std::vector<Layer> layers;
    float x{}, y{}, w{}, h{};// the view box
    float width{}, height{};
    bool stretches{false};
    bool inTextColor{true};
    std::vector<Drawn> drawn;

    Paint paint(const pugi::xml_node& root, const std::optional<std::string>& value, float opacity, bool& flattened) const {

        Paint out;
        const std::string v = value ? utils::trim(*value) : "";
        const std::string lower = utils::toLower(v);
        if (v.empty() || lower == "none" || lower == "transparent" || opacity <= 0.f) return out;
        out.used = true;
        if (lower == "currentcolor") {
            out.text = true;
        } else if (lower.starts_with("url(")) {
            const auto close = v.find(')');
            std::string id = utils::trim(v.substr(4, close == std::string::npos ? close : close - 4));
            std::erase_if(id, [](char c) { return c == '"' || c == '\'' || c == '#'; });
            if (const auto average = averageOf(root, id)) {
                out.color = *average;
                flattened = true;
            } else {
                // What stands behind it is for when there is no such thing.
                const auto otherwise = close == std::string::npos ? std::nullopt : std::optional(v.substr(close + 1));
                return paint(root, otherwise, opacity, flattened);
            }
        } else if (const auto color = Rgba::parse(v)) {
            out.color = *color;
        } else {
            THREEPP_LOG(kLog, Warn) << "SVG: '" << v << "' is not a colour";
            out.text = true;
        }
        out.color.a *= opacity;
        return out;
    }

    // One path in one colour, over what is there.
    struct Sheet {

        int width, height;
        std::vector<float> rgba;// premultiplied, row 0 at the top

        Sheet(int width, int height): width(width), height(height), rgba(static_cast<size_t>(width) * height * 4, 0.f) {}

        // `triangles`: polygons whose areas add up, whichever way they turn.
        void draw(const std::vector<std::vector<Vector2>>& polygons, const Rgba& color, bool evenOdd, bool triangles) {

            float x0 = std::numeric_limits<float>::max(), y0 = x0, x1 = std::numeric_limits<float>::lowest(), y1 = x1;
            for (const auto& polygon : polygons) {
                for (const auto& p : polygon) {
                    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return;
                    x0 = std::min(x0, p.x);
                    y0 = std::min(y0, p.y);
                    x1 = std::max(x1, p.x);
                    y1 = std::max(y1, p.y);
                }
            }
            const auto bound = [](float v, int most) { return static_cast<int>(std::clamp(v, 0.f, static_cast<float>(most))); };
            const int left = bound(std::floor(x0), width), top = bound(std::floor(y0), height);
            const int w = bound(std::ceil(x1), width) - left, h = bound(std::ceil(y1), height) - top;
            if (w <= 0 || h <= 0) return;

            Coverage coverage(w, h);
            const Vector2 corner(static_cast<float>(left), static_cast<float>(top));
            for (const auto& polygon : polygons) {
                bool turn = false;
                if (triangles) {
                    const Vector2 a = polygon[1] - polygon[0], b = polygon[2] - polygon[0];
                    turn = a.x * b.y - a.y * b.x < 0.f;
                }
                for (size_t i = 0; i < polygon.size(); ++i) {
                    const Vector2 a = polygon[i] - corner, b = polygon[(i + 1) % polygon.size()] - corner;
                    if (turn) coverage.edge(b, a);
                    else coverage.edge(a, b);
                }
            }
            coverage.each(evenOdd, [&](int column, int row, float covered) {
                const float a = covered * color.a;
                if (a <= 0.f) return;
                float* p = &rgba[(static_cast<size_t>(top + row) * width + left + column) * 4];
                p[0] = color.r * a + p[0] * (1.f - a);
                p[1] = color.g * a + p[1] * (1.f - a);
                p[2] = color.b * a + p[2] * (1.f - a);
                p[3] = a + p[3] * (1.f - a);
            });
        }

        // Rows from the bottom up, as a texture has them.
        [[nodiscard]] std::vector<unsigned char> bytes() const {

            // What is transparent has the average colour, for where a texture is
            // sampled between its pixels.
            std::array<float, 4> sum{};
            for (size_t i = 0; i < rgba.size(); ++i) sum[i % 4] += rgba[i];
            const auto byte = [](float v) { return static_cast<unsigned char>(std::lround(std::clamp(v, 0.f, 1.f) * 255.f)); };

            std::vector<unsigned char> out(rgba.size());
            for (int row = 0; row < height; ++row) {
                const float* from = &rgba[static_cast<size_t>(height - 1 - row) * width * 4];
                unsigned char* to = &out[static_cast<size_t>(row) * width * 4];
                for (int i = 0; i < width * 4; i += 4) {
                    const float* p = from[i + 3] > 0.f ? from + i : sum.data();
                    for (int c = 0; c < 3; ++c) to[i + c] = p[3] > 0.f ? byte(p[c] / p[3]) : 0;
                    to[i + 3] = byte(from[i + 3]);
                }
            }
            return out;
        }
    };

    [[nodiscard]] std::shared_ptr<Texture> draw(int pixelsWide, int pixelsHigh, const Rgba& text) const {

        Sheet sheet(pixelsWide, pixelsHigh);
        float sx = static_cast<float>(pixelsWide) / w, sy = static_cast<float>(pixelsHigh) / h;
        if (!stretches) sx = sy = std::min(sx, sy);
        const float left = 0.5f * (static_cast<float>(pixelsWide) - w * sx), top = 0.5f * (static_cast<float>(pixelsHigh) - h * sy);
        const auto shown = [&](const Vector2& p) { return Vector2(left + (p.x - x) * sx, top + (p.y - y) * sy); };
        const auto ink = [&](const Paint& paint) {
            return paint.text ? Rgba{text.r, text.g, text.b, text.a * paint.color.a} : paint.color;
        };
        // Segments of a curve, so that it is round at this size.
        const auto segments = static_cast<unsigned int>(std::clamp(std::ceil(2.f * std::sqrt(static_cast<float>(std::max(pixelsWide, pixelsHigh)))), 8.f, 64.f));

        for (const auto& layer : layers) {

            std::vector<std::vector<Vector2>> lines;
            for (const auto& part : layer.data.path.subPaths) lines.push_back(part->getPoints(segments));

            if (layer.fill.used) {
                std::vector<std::vector<Vector2>> polygons;
                for (const auto& line : lines) {
                    if (line.size() < 3) continue;
                    auto& polygon = polygons.emplace_back();
                    polygon.reserve(line.size());
                    for (const auto& p : line) polygon.push_back(shown(p));
                }
                sheet.draw(polygons, ink(layer.fill), layer.data.style.fillRule == "evenodd", false);
            }

            if (layer.stroke.used) {
                auto style = layer.data.style;
                style.strokeWidth *= layer.data.strokeScale;
                std::vector<std::vector<Vector2>> triangles;
                for (const auto& line : lines) {
                    const auto geometry = SVGLoader::pointsToStroke(line, style, segments, 4e-5f * std::max(w, h));
                    const auto* position = geometry ? geometry->getAttribute<float>("position") : nullptr;
                    if (!position) continue;
                    const auto point = [&](int i) { return shown({position->getX(i), position->getY(i)}); };
                    for (int i = 0; i + 2 < position->count(); i += 3) triangles.push_back({point(i), point(i + 1), point(i + 2)});
                }
                sheet.draw(triangles, ink(layer.stroke), false, true);
            }
        }

        auto texture = Texture::create(Image(sheet.bytes(), static_cast<unsigned int>(pixelsWide), static_cast<unsigned int>(pixelsHigh)));
        texture->colorSpace = ColorSpace::sRGB;
        texture->generateMipmaps = false;
        texture->minFilter = texture->magFilter = Filter::Linear;
        texture->wrapS = texture->wrapT = TextureWrapping::ClampToEdge;
        texture->needsUpdate();
        return texture;
    }
};

Svg::Svg(std::unique_ptr<Impl> impl): pimpl_(std::move(impl)) {}

Svg::~Svg() = default;

std::shared_ptr<Svg> Svg::load(const std::filesystem::path& path) {

    std::ifstream file(path, std::ios::binary);
    std::ostringstream text;
    if (file) text << file.rdbuf();
    auto svg = file ? parse(text.str()) : nullptr;
    if (!svg) {
        THREEPP_LOG(kLog, Warn) << "SVG: '" << path.string() << "' cannot be read";
    }
    return svg;
}

std::shared_ptr<Svg> Svg::parse(const std::string& text) {

    pugi::xml_document document;
    const auto result = document.load_string(text.c_str());
    auto root = document.child("svg");
    if (!root) {
        THREEPP_LOG(kLog, Warn) << "SVG: there is no <svg> in it" << (result ? "" : std::string(": ") + result.description());
        return nullptr;
    }

    // Without a colour it would be black, on an interface that may be as well.
    if (property(root, "fill").empty()) {
        root.remove_attribute("fill");
        root.append_attribute("fill") = "currentColor";
    }
    std::ostringstream xml;
    document.save(xml, "", pugi::format_raw);

    auto impl = std::make_unique<Impl>();
    bool flattened = false;
    for (auto& data : SVGLoader().parse(xml.str())) {
        const auto& style = data.style;
        if (!style.visibility) continue;
        const Paint fill = impl->paint(root, style.fill, style.fillOpacity * style.opacity, flattened);
        Paint stroke;
        if (style.strokeWidth > 0.f) stroke = impl->paint(root, style.stroke, style.strokeOpacity * style.opacity, flattened);
        if (!fill.used && !stroke.used) continue;
        impl->inTextColor = impl->inTextColor && (!fill.used || fill.text) && (!stroke.used || stroke.text);
        impl->layers.push_back({std::move(data), fill, stroke});
    }

    std::set<std::string> missing;
    root.find_node([&](const pugi::xml_node& n) {
        const std::string name = n.name();
        for (const char* unknown : {"text", "image", "foreignObject"}) {
            if (name == unknown) missing.insert("<" + name + ">");
        }
        for (const char* unknown : {"mask", "filter"}) {
            if (!property(n, unknown).empty()) missing.insert(unknown);
        }
        return false;
    });
    if (flattened) missing.insert("gradients (drawn in their average colour)");
    if (!missing.empty()) {
        std::string all;
        for (const auto& m : missing) all += (all.empty() ? "" : ", ") + m;
        THREEPP_LOG(kLog, Warn) << "SVG: an interface does not draw " << all;
    }

    // ---- What part of the plane it shows, and how large ----

    std::vector<float> box;
    std::string numbers = root.attribute("viewBox").value();
    std::ranges::replace(numbers, ',', ' ');
    std::istringstream in(numbers);
    for (std::string word; in >> word;) {
        std::string_view rest = word;
        float v = 0.f;
        if (!utils::readNumber(rest, v)) break;
        box.push_back(v);
    }

    const auto width = length(root.attribute("width").value()), height = length(root.attribute("height").value());
    auto& i = *impl;
    if (box.size() == 4 && box[2] > 0.f && box[3] > 0.f) {
        i.x = box[0];
        i.y = box[1];
        i.w = box[2];
        i.h = box[3];
    } else if (width && height) {
        i.w = *width;
        i.h = *height;
    } else {
        // Nothing says: all there is.
        float x0 = std::numeric_limits<float>::max(), y0 = x0, x1 = std::numeric_limits<float>::lowest(), y1 = x1;
        for (const auto& layer : i.layers) {
            const float out = layer.stroke.used ? 0.5f * layer.data.style.strokeWidth * layer.data.strokeScale : 0.f;
            for (const auto& part : layer.data.path.subPaths) {
                for (const auto& p : part->getPoints(16)) {
                    x0 = std::min(x0, p.x - out);
                    y0 = std::min(y0, p.y - out);
                    x1 = std::max(x1, p.x + out);
                    y1 = std::max(y1, p.y + out);
                }
            }
        }
        if (x1 <= x0 || y1 <= y0) {
            x0 = y0 = 0.f;
            x1 = y1 = 1.f;
        }
        i.x = x0;
        i.y = y0;
        i.w = x1 - x0;
        i.h = y1 - y0;
    }
    i.width = width ? *width : height ? *height * i.w / i.h
                                      : i.w;
    i.height = height ? *height : i.width * i.h / i.w;
    i.stretches = utils::trim(root.attribute("preserveAspectRatio").value()) == "none";

    return std::shared_ptr<Svg>(new Svg(std::move(impl)));
}

float Svg::width() const { return pimpl_->width; }

float Svg::height() const { return pimpl_->height; }

bool Svg::inTextColor() const { return pimpl_->inTextColor; }

std::shared_ptr<Texture> Svg::texture(int width, int height, const Rgba& text) const {

    width = std::clamp(width, 1, kLargest);
    height = std::clamp(height, 1, kLargest);
    const std::array<float, 4> key{text.r, text.g, text.b, text.a};
    auto& drawn = pimpl_->drawn;
    std::erase_if(drawn, [](const Impl::Drawn& d) { return d.texture.expired(); });
    for (const auto& d : drawn) {
        if (d.width != width || d.height != height || d.text != key) continue;
        if (auto texture = d.texture.lock()) return texture;
    }
    auto texture = pimpl_->draw(width, height, text);
    drawn.push_back({width, height, key, texture});
    return texture;
}
