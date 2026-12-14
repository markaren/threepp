// What a renderer draws of an interface, held against DrawList::rasterize. The
// GPU and the CPU evaluate the same shapes from two copies of the code
// (ui_shapes.glsl, DrawList.cpp); this is what keeps the copies the same.

#ifndef THREEPP_TESTS_UI_PARITY_HPP
#define THREEPP_TESTS_UI_PARITY_HPP

#include "threepp/textures/Texture.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace ui_parity {

    inline constexpr int kWidth = 320, kHeight = 310;
    inline constexpr unsigned char kBackground[3]{64, 96, 128};

    // One of everything there is to draw.
    inline std::unique_ptr<threepp::ui::Document> everything() {

        using namespace threepp;
        auto doc = std::make_unique<ui::Document>(static_cast<float>(kWidth), static_cast<float>(kHeight));
        doc->setSize(kWidth, kHeight, 1.25f);

        auto& panel = doc->add<ui::Panel>("Panel \xC3\xA5");
        panel.setStyle("left: 8px; top: 8px; width: 150px");
        panel.slider("Value", 3.f, 0.f, 10.f, {});
        panel.checkbox("On", true, {});
        panel.select("Mode", 0, {"First", "Second"}, {});
        panel.button("Press", {}).addClass("primary");

        auto& gradient = doc->add<ui::Element>();
        gradient.setStyle("position: absolute; left: 170px; top: 10px; width: 70px; height: 40px; border-radius: 4px 12px 20px 0; "
                          "background: linear-gradient(60deg, #ff8800, rgba(0, 80, 255, 0.4)); border: 2px solid #ffffff; "
                          "box-shadow: 3px 5px 14px 2px rgba(0, 0, 0, 0.6)");
        doc->add<ui::Element>().setStyle("position: absolute; left: 170px; top: 64px; width: 30px; height: 30px; border-radius: 50%; background: tomato; opacity: 0.6; box-shadow: 0 0 0 3px white");

        // Two rows of four, and so small that filtering it is most of what shows.
        std::vector<unsigned char> pixels;
        for (int i = 0; i < 8; ++i) pixels.insert(pixels.end(), {static_cast<unsigned char>(i * 36), static_cast<unsigned char>(255 - i * 36), static_cast<unsigned char>(i % 2 * 255), 255});
        auto texture = Texture::create(Image(pixels, 4, 2));
        texture->generateMipmaps = false;
        texture->minFilter = Filter::Linear;
        texture->wrapS = texture->wrapT = TextureWrapping::ClampToEdge;
        texture->needsUpdate();
        doc->add<ui::ImageView>(texture).setStyle("position: absolute; left: 208px; top: 60px; width: 40px; height: 30px; border-radius: 6px");

        auto& plot = doc->add<ui::Sparkline>(20);
        plot.setStyle("position: absolute; left: 170px; top: 104px; width: 78px; height: 30px");
        for (int i = 0; i < 20; ++i) plot.push(std::sin(static_cast<float>(i) * 0.7f));

        doc->add<ui::ImageView>(ui::Svg::parse(R"(<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/>
            <path d="M6 12h12M12 6v12" stroke="#ff8800"/></svg>)")).setStyle("position: absolute; left: 222px; top: 100px; width: 25.5px; color: rgba(120, 220, 255, 0.8)");
        doc->add<ui::ImageView>(ui::Svg::parse(R"(<svg viewBox="0 0 24 24"><path d="M3 2l18 10L3 22z"/></svg>)")).setStyle("position: absolute; left: 4px; top: 4px; width: 17px; color: #ffd040");

        auto& whole = doc->add<ui::Plot>(ui::Plot::Options{.yLabel = "level", .window = 4});
        whole.setStyle("position: absolute; left: 8px; top: 190px; width: 240px; height: 54px; font-size: 9px");
        const auto level = whole.addSeries("a");
        for (int i = 0; i < 20; ++i) level->add(i * 0.2, std::cos(i * 0.5));

        auto& cut = doc->add<ui::Element>();
        cut.setStyle("position: absolute; left: 170px; top: 144px; width: 78px; height: 40px; overflow: hidden; border-radius: 14px; background: #202428");
        cut.add<ui::Drawing>([](ui::Painter& p, const ui::Rect& r) {
            p.arc({r.x + 24, r.y + 20}, 17, 5, 2.4f, 7.1f, {0.3f, 0.8f, 0.5f, 0.9f});
            p.line({r.x + 2, r.y + 36}, {r.x + 90, r.y + 3}, 3.f, {1.f, 0.9f, 0.2f});
            p.line({r.x + 2, r.y + 30}, {r.x + 90, r.y + 1}, 0.4f, {1.f, 1.f, 1.f});
            p.triangle({r.x + 60, r.y + 6}, {r.x + 74, r.y + 14.5f}, {r.x + 57, r.y + 22}, {0.9f, 0.3f, 0.5f, 0.8f});
            p.triangle({r.x + 60, r.y + 25}, {r.x + 63, r.y + 36}, {r.x + 74, r.y + 31}, {0.4f, 0.7f, 1.f});
            // A translucent line that turns, with a colour for each point, a band between two
            // lines, the same upright, and a marker of every shape.
            p.polyline({{r.x + 3, r.y + 8}, {r.x + 16, r.y + 3}, {r.x + 22, r.y + 16}, {r.x + 36, r.y + 9}, {r.x + 52, r.y + 15}}, 5.f, {{1.f, 0.2f, 0.2f, 0.6f}, {1.f, 1.f, 0.2f, 0.6f}, {0.2f, 1.f, 0.2f, 0.6f}, {0.2f, 0.6f, 1.f, 0.6f}, {1.f, 0.2f, 1.f, 0.6f}});
            p.band({{r.x + 40, r.y + 20}, {r.x + 47.3f, r.y + 23}, {r.x + 58, r.y + 19}}, {{r.x + 40, r.y + 27}, {r.x + 47.3f, r.y + 24}, {r.x + 58, r.y + 28}}, {r.y + 19, r.y + 28}, {0.9f, 0.9f, 1.f, 0.9f}, {0.2f, 0.3f, 0.9f, 0.5f});
            p.band({{r.x + 4, r.y + 14}, {r.x + 7, r.y + 22.6f}, {r.x + 3, r.y + 30}}, {{r.x + 9, r.y + 14}, {r.x + 8, r.y + 22.6f}, {r.x + 12, r.y + 30}}, {r.x + 3, r.x + 12}, {0.f, 1.f, 0.6f, 0.8f}, {0.f, 0.4f, 1.f, 0.8f}, true);
            for (int i = 0; i < 9; ++i) p.marker(static_cast<ui::Marker>(i), {r.x + 5.3f + 8.2f * static_cast<float>(i), r.y + 34.4f}, 3.1f, {1.f, 0.6f, 0.2f, 0.9f}, i % 2 == 0 ? 1.1f : 0.f, {1.f, 1.f, 1.f});
        }).setStyle("height: 40px");

        doc->update(0.f);
        doc->update(1.f);// past every transition
        return doc;
    }

    // A mark of 20 by 20 in the lower right corner, wherever that is.
    inline void addCornerMark(threepp::ui::Document& doc) {
        doc.add<threepp::ui::Element>().setStyle("position: absolute; right: 0; bottom: 0; width: 20px; height: 20px; background: #ff0000");
    }

    // Whether a picture `width` wide has that mark, and has it there only. `rgb`
    // has row 0 at the top.
    inline bool markInCorner(const std::vector<unsigned char>& rgb, int width, int height) {
        if (rgb.size() != static_cast<size_t>(width) * height * 3) return false;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto* p = &rgb[(static_cast<size_t>(y) * width + x) * 3];
                const bool marked = p[0] > 250 && p[1] < 5 && p[2] < 5;
                if (marked != (x >= width - 20 && y >= height - 20)) return false;
            }
        }
        return true;
    }

    struct Difference {
        int worst{0};
        int beyond{0};// channels more than 2 levels apart
    };

    // `rgb` is the renderer's picture, row 0 at the top.
    inline Difference compare(const threepp::ui::DrawList& list, const std::vector<unsigned char>& rgb) {

        std::vector<unsigned char> expected;
        for (int i = 0; i < kWidth * kHeight; ++i) expected.insert(expected.end(), {kBackground[0], kBackground[1], kBackground[2], 255});
        list.rasterize(expected, kWidth, kHeight);

        Difference d;
        for (int i = 0; i < kWidth * kHeight; ++i) {
            for (int c = 0; c < 3; ++c) {
                const int by = std::abs(static_cast<int>(expected[i * 4 + c]) - static_cast<int>(rgb[i * 3 + c]));
                d.worst = std::max(d.worst, by);
                d.beyond += by > 2;
            }
        }
        return d;
    }

}// namespace ui_parity

#endif//THREEPP_TESTS_UI_PARITY_HPP
