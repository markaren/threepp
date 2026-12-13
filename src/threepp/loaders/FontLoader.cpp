
#include "threepp/loaders/FontLoader.hpp"

#include "threepp/utils/StringUtils.hpp"

#include "nlohmann/json.hpp"
#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"

#include <algorithm>
#include <fstream>
#include <initializer_list>
#include "threepp/utils/Log.hpp"
#include "threepp/utils/PathText.hpp"
#include <utility>


namespace {
    constinit threepp::log::Category kLog{"loader.font"};
}

using namespace threepp;

namespace {

    Font toFont(const nlohmann::json& json) {

        // at(), not operator[]: on a const json a missing key is undefined
        // behaviour, and a typeface file that lacks one is only a bad file.
        Font data;
        data.familyName = json.at("familyName");
        data.resolution = json.at("resolution");
        data.lineHeight = json.at("lineHeight");
        data.ascender = json.value("ascender", 0);
        data.descender = json.value("descender", 0);
        const auto& box = json.at("boundingBox");
        data.boundingBox = Font::BoundingBox{
                box.at("xMin").get<float>(),
                box.at("xMax").get<float>(),
                box.at("yMin").get<float>(),
                box.at("yMax").get<float>(),
        };

        auto& glyphs = data.glyphs;
        for (auto& [str_key, value] : json.at("glyphs").items()) {
            const auto codepoints = utils::decodeUtf8(str_key);
            if (codepoints.empty()) continue;
            const char32_t key = codepoints[0];
            glyphs[key] = Font::Glyph{
                    .x_min = value.at("x_min").get<float>(),
                    .x_max = value.at("x_max").get<float>(),
                    .ha = value.at("ha")};
            if (value.contains("o")) {
                std::string o = value.at("o").get<std::string>();
                glyphs[key].o = utils::split(o, ' ');
            }
        }

        return data;
    }

    std::optional<Font> parseTTF(const std::vector<unsigned char>& fontData, const std::string& name);

    std::optional<Font> loadFromTTF(const std::filesystem::path& ttfFile) {

        std::ifstream file(ttfFile, std::ios::binary);
        if (!file.is_open()) {
            return std::nullopt;
        }

        file.seekg(0, std::ios::end);
        std::streampos fileSize = file.tellg();
        file.seekg(0, std::ios::beg);

        // Read the file contents into a vector
        std::vector<unsigned char> fontData(fileSize);
        file.read(reinterpret_cast<char*>(fontData.data()), fileSize);
        file.close();

        return parseTTF(fontData, utils::pathToUtf8(ttfFile.stem()));
    }

    std::optional<Font> parseTTF(const std::vector<unsigned char>& fontData, const std::string& name) {

        stbtt_fontinfo info;
        if (!stbtt_InitFont(&info, fontData.data(), 0)) {
            return std::nullopt;
        }

        Font font;
        font.familyName = name;
        font.resolution = ttUSHORT(info.data + info.head + 18);
        int lineGap = 0;
        stbtt_GetFontVMetrics(&info, &font.ascender, &font.descender, &lineGap);
        // From one baseline to the next: ascender to descender, and the gap the
        // font asks for between lines. Font.cpp moves the lines of a TTF by this.
        font.lineHeight = font.ascender - font.descender + lineGap;

        int width, height, xOffset, yOffset;
        float scale = stbtt_ScaleForPixelHeight(&info, 16);

        // Printable ASCII, Latin-1 + Latin Extended-A (accents, ø, µ, °, ×),
        // Greek (λ, θ, ω for maths and physics labels), and the common
        // typographic and mathematical symbols.
        static constexpr std::pair<char32_t, char32_t> ranges[] = {
                {0x0020, 0x007E}, {0x00A0, 0x017F}, {0x0370, 0x03FF}, {0x2010, 0x2027},
                {0x2030, 0x203A}, {0x20AC, 0x20AC}, {0x2190, 0x21FF}, {0x2200, 0x22FF}};

        // The outline format is three.js's typeface one, which lists the END
        // point of a curve before its control point(s):
        //   q x y cpx cpy          b x y cp1x cp1y cp2x cp2y
        const auto put = [](Font::Glyph& g, const char* op, std::initializer_list<int> values) {
            g.o.emplace_back(op);
            for (const int v : values) g.o.emplace_back(std::to_string(v));
        };

        for (const auto& [first, last] : ranges) {
            for (char32_t ch = first; ch <= last; ++ch) {
                const int glyphIndex = stbtt_FindGlyphIndex(&info, static_cast<int>(ch));
                if (glyphIndex == 0) continue;

                Font::Glyph glyph;
                stbtt_GetGlyphHMetrics(&info, glyphIndex, &glyph.ha, nullptr);
                stbtt_GetGlyphBitmapBox(&info, glyphIndex, scale, scale, &xOffset, &yOffset, &width, &height);
                glyph.x_min = static_cast<float>(xOffset);
                glyph.x_max = static_cast<float>(xOffset + width);

                stbtt_vertex* vertices = nullptr;
                const int numVertices = stbtt_GetGlyphShape(&info, glyphIndex, &vertices);
                for (int j = 0; j < numVertices; ++j) {
                    const auto& v = vertices[j];
                    switch (v.type) {
                        case STBTT_vmove: put(glyph, "m", {v.x, v.y}); break;
                        case STBTT_vline: put(glyph, "l", {v.x, v.y}); break;
                        case STBTT_vcurve: put(glyph, "q", {v.x, v.y, v.cx, v.cy}); break;
                        case STBTT_vcubic: put(glyph, "b", {v.x, v.y, v.cx, v.cy, v.cx1, v.cy1}); break;
                        default: break;
                    }
                }
                STBTT_free(vertices, info.userdata);

                font.glyphs[ch] = std::move(glyph);
            }
        }

        return font;
    }


}// namespace


std::optional<Font> FontLoader::load(const std::filesystem::path& path) {

    if (!std::filesystem::exists(path)) {
        THREEPP_LOG(kLog, Error) << "Cannot load " << absolute(path).string() << ": the file does not exist";
        return std::nullopt;
    }

    const auto ext = path.extension();
    if (path.extension() == ".ttf" || path.extension() == ".TTF") {
        return loadFromTTF(path);
    }

    std::ifstream file(path);
    try {
        return toFont(nlohmann::json::parse(file));
    } catch (const nlohmann::json::exception& e) {
        THREEPP_LOG(kLog, Error) << "Cannot load " << path.string() << ": " << e.what();
        return std::nullopt;
    }
}

std::optional<Font> FontLoader::load(const std::vector<unsigned char>& data) {

    // A TrueType file begins with its version, 1.0 or "true"; a typeface is JSON.
    constexpr unsigned char ttf[]{0, 1, 0, 0}, apple[]{'t', 'r', 'u', 'e'};
    if (data.size() > 12 && (std::equal(ttf, ttf + 4, data.begin()) || std::equal(apple, apple + 4, data.begin()))) {
        return parseTTF(data, "");
    }

    try {
        return toFont(nlohmann::json::parse(data));
    } catch (const nlohmann::json::exception& e) {
        THREEPP_LOG(kLog, Error) << "Cannot load the typeface data: " << e.what();
        return std::nullopt;
    }
}
