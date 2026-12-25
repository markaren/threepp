#include "WarehouseFittings.hpp"

#include "Packaging.hpp"
#include "SolidBuilder.hpp"

#include "threepp/extras/core/Font.hpp"
#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    // The widths of the symbols' three bars and three spaces, 0 to 105, and the stop with one bar more.
    constexpr std::array<std::string_view, 107> kSymbols{
            "212222", "222122", "222221", "121223", "121322", "131222", "122213", "122312", "132212", "221213", "221312", "231212",
            "112232", "122132", "122231", "113222", "123122", "123221", "223211", "221132", "221231", "213212", "223112", "312131",
            "311222", "321122", "321221", "312212", "322112", "322211", "212123", "212321", "232121", "111323", "131123", "131321",
            "112313", "132113", "132311", "211313", "231113", "231311", "112133", "112331", "132131", "113123", "113321", "133121",
            "313121", "211331", "231131", "213113", "213311", "213131", "311123", "311321", "331121", "312113", "312311", "332111",
            "314111", "221411", "431111", "111224", "111422", "121124", "121421", "141122", "141221", "112214", "112412", "122114",
            "122411", "142112", "142211", "241211", "221114", "413111", "241112", "134111", "111242", "121142", "121241", "114212",
            "124112", "124211", "411212", "421112", "421211", "212141", "214121", "412121", "111143", "111341", "131141", "114113",
            "114311", "411113", "411311", "113141", "114131", "311141", "411131", "211412", "211214", "211232", "2331112"};
    constexpr int kStartB = 104, kStop = 106, kModules = 11, kStopModules = 13;

    // The numbers of a text's symbols.
    std::vector<int> symbolsOf(const std::string& text) {

        std::vector<int> out{kStartB};
        int check = kStartB;
        for (std::size_t i = 0; i < text.size(); ++i) {
            const int value = static_cast<unsigned char>(text[i]) - 32;
            if (value < 0 || value > 94) return {};
            check += static_cast<int>(i + 1) * value;
            out.push_back(value);
        }
        out.push_back(check % 103);
        out.push_back(kStop);
        return out;
    }

    // One picture with all that the labels are put together of: letters, symbols, and plain black and white.
    struct Atlas {
        static constexpr int width = 1024, height = 256;
        static constexpr int cell = 48, rise = 80;       // of a letter
        static constexpr int module = 4, guard = 5, strip = 24;// of a symbol
        static constexpr std::string_view letters = "0123456789-";

        struct Piece {
            float u0 = 0.f, u1 = 0.f, v0 = 0.f, v1 = 0.f;
        };

        std::shared_ptr<Texture> texture;
        std::array<Piece, letters.size()> letter;
        std::array<Piece, kSymbols.size()> symbol;
        Piece up, down, white;

        Atlas() {

            std::vector<unsigned char> px(static_cast<std::size_t>(width) * height * 4, 255);
            const auto put = [&](int x, int y, unsigned char value) {// y from the top
                auto* p = &px[(static_cast<std::size_t>(height - 1 - y) * width + static_cast<std::size_t>(x)) * 4];
                p[0] = p[1] = p[2] = value;
            };
            const auto piece = [](int x, int y, int w, int h) {
                return Piece{static_cast<float>(x) / width, static_cast<float>(x + w) / width, 1.f - static_cast<float>(y + h) / height, 1.f - static_cast<float>(y) / height};
            };

            const auto font = FontLoader().defaultFont();
            int x = 0;
            for (std::size_t i = 0; i < letters.size(); ++i, x += cell) {
                const auto image = font.rasterize(std::string(1, letters[i]), static_cast<float>(rise) - 8.f, Color(0, 0, 0), 4, TextBox::Line);
                const auto& from = image.data<unsigned char>();
                const int w = static_cast<int>(image.width()), h = static_cast<int>(image.height());
                const int left = x + (cell - w) / 2, top = 4;
                for (int j = 0; j < h && top + j < rise; ++j) {
                    for (int k = 0; k < w; ++k) {
                        // Rows from below, as textures have them.
                        const float cover = static_cast<float>(from[(static_cast<std::size_t>(h - 1 - j) * w + k) * 4 + 3]) / 255.f;
                        if (left + k > x && left + k < x + cell - 1) put(left + k, top + j, static_cast<unsigned char>(std::lround(255.f - 239.f * cover)));
                    }
                }
                letter[i] = piece(x, 0, cell, rise);
            }
            // Arrows to the place a label is for.
            for (const bool points : {true, false}) {
                for (int j = 0; j < 40; ++j) {
                    const int half = (points ? j : 39 - j) / 2;
                    for (int k = -half; k <= half; ++k) put(x + cell / 2 + k, 20 + j, 16);
                }
                (points ? up : down) = piece(x, 0, cell, rise);
                x += cell;
            }
            white = piece(x + 16, 16, 16, 16);

            x = 0;
            int y = rise + 4;
            for (std::size_t i = 0; i < kSymbols.size(); ++i) {
                const int modules = i == kStop ? kStopModules : kModules, w = modules * module + 2 * guard;
                if (x + w > width) {
                    x = 0;
                    y += strip;
                }
                int at = 0;
                bool dark = true;
                const auto column = [&](int k, bool black) {
                    for (int j = 0; j < strip; ++j) put(x + k, y + j, black ? 16 : 255);
                };
                // Its first bar and its last space go on past the edge, so that no neighbour shows through.
                for (int k = 0; k < guard; ++k) column(k, true);
                for (const char c : kSymbols[i]) {
                    for (int k = 0; k < (c - '0') * module; ++k) column(guard + at++, dark);
                    dark = !dark;
                }
                for (int k = 0; k < guard; ++k) column(guard + at + k, !dark);
                symbol[i] = piece(x + guard, y + 8, modules * module, strip - 16);
                x += w;
            }
            auto t = DataTexture::create(ImageData{std::move(px)}, width, height);
            texgen::finishTexture(t, true, false, 8);
            texture = t;
        }
    };

}// namespace

std::vector<int> build::code128(const std::string& text) {

    std::vector<int> out;
    for (const int s : symbolsOf(text)) {
        for (const char c : kSymbols[static_cast<std::size_t>(s)]) out.push_back(c - '0');
    }
    return out;
}

void build::addLabels(Object3D& to, const WarehousePlan& plan, const std::vector<Warehouse::Location>& locations) {

    if (locations.empty()) return;
    const Atlas atlas;

    std::vector<float> position, normal, uv;
    std::vector<unsigned int> index;
    // In the label's plane: right and up from its middle.
    Vector3 middle, right;
    const auto quad = [&](float x0, float x1, float y0, float y1, const Atlas::Piece& from, float out) {
        const auto first = static_cast<unsigned int>(position.size() / 3);
        const Vector3 face(-right.z, 0, right.x);// away from the beam
        using Corner = std::array<float, 4>;
        for (const auto& [x, y, u, v] : {Corner{x0, y0, from.u0, from.v0}, Corner{x1, y0, from.u1, from.v0}, Corner{x1, y1, from.u1, from.v1}, Corner{x0, y1, from.u0, from.v1}}) {
            position.insert(position.end(), {middle.x + right.x * x + face.x * out, middle.y + y, middle.z + right.z * x + face.z * out});
            normal.insert(normal.end(), {face.x, 0.f, face.z});
            uv.insert(uv.end(), {u, v});
        }
        index.insert(index.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
    };

    constexpr float w = 0.2f, h = 0.084f, lift = 0.0006f;
    for (const auto& l : locations) {
        const auto& row = std::find_if(plan.rows.begin(), plan.rows.end(), [&](const WarehousePlan::Row& r) {
            return r.aisle == l.aisle - 1 && (r.side < 0.f) == (l.bay % 2 == 1);
        });
        const std::size_t run = static_cast<std::size_t>(row - plan.rows.begin());
        const float side = row->side;
        // On the aisle's face of the beams, turned to it: the floor's places on the first beam, left of the ones over it.
        const float face = plan.racks.runs[run].x - side * (0.5f * plan.racks.depth + 0.0052f);
        right.set(0, 0, side);
        const float level = static_cast<float>(std::max(1, l.level)) * plan.racks.levelHeight - 0.055f;
        const float along = l.level == 0 ? -0.13f : l.level == 1 ? 0.13f : 0.f;
        middle.set(face, level, l.stand.y + right.z * along);

        quad(-0.5f * w, 0.5f * w, -0.5f * h, 0.5f * h, atlas.white, 0.f);
        // The letters with the arrow before them, as large as fits.
        const auto count = static_cast<float>(l.code.size() + 1);
        const float tall = std::min(0.046f, 0.95f * w / count * static_cast<float>(Atlas::rise) / static_cast<float>(Atlas::cell));
        const float wide = tall * static_cast<float>(Atlas::cell) / static_cast<float>(Atlas::rise);
        float x = -0.5f * wide * count;
        quad(x, x + wide, 0.5f * h - 0.002f - tall, 0.5f * h - 0.002f, l.level == 0 ? atlas.down : atlas.up, lift);
        for (const char c : l.code) {
            x += wide;
            const auto k = Atlas::letters.find(c);
            if (k != std::string_view::npos) quad(x, x + wide, 0.5f * h - 0.002f - tall, 0.5f * h - 0.002f, atlas.letter[k], lift);
        }
        // The bars, with the ten modules of white beside them that a reader wants.
        const auto symbols = symbolsOf(l.code);
        const float modules = static_cast<float>(symbols.size() - 1) * kModules + kStopModules, module = w / (modules + 20.f);
        x = -0.5f * modules * module;
        for (const int s : symbols) {
            const float next = x + module * static_cast<float>(s == kStop ? kStopModules : kModules);
            quad(x, next, -0.5f * h + 0.005f, -0.5f * h + 0.034f, atlas.symbol[static_cast<std::size_t>(s)], lift);
            x = next;
        }
    }

    auto geometry = std::make_shared<BufferGeometry>();
    geometry->setAttribute("position", FloatBufferAttribute::create(position, 3));
    geometry->setAttribute("normal", FloatBufferAttribute::create(normal, 3));
    geometry->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
    geometry->setIndex(index);
    geometry->computeBoundingBox();
    geometry->computeBoundingSphere();
    auto paper = MeshStandardMaterial::create();
    paper->name = "labels";
    paper->map = atlas.texture;
    paper->roughness = 0.55f;
    auto mesh = Mesh::create(geometry, paper);
    mesh->name = "location labels";
    mesh->receiveShadow = true;
    to.add(mesh);
}
