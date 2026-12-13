// An SVG picture for an interface: an icon, a logo, a diagram.
//
//   const auto save = ui::Svg::load("icons/save.svg");
//   button.add<ui::ImageView>(save).setStyle("width: 18px");
//
// It is drawn at the size it is shown, so it is sharp at any. What the file gives
// no colour, and what it gives `currentColor`, has the colour of the text.
//
// Paths, basic shapes, strokes, transforms, groups, <use>, style sheets and
// opacity are drawn. A gradient is drawn in its average colour. Text, pictures,
// clipping, masks, filters, patterns and dashes are not.

#ifndef THREEPP_UI_SVG_HPP
#define THREEPP_UI_SVG_HPP

#include "threepp/ui/DrawList.hpp"

#include <filesystem>
#include <memory>
#include <string>

namespace threepp::ui {

    class Svg {

    public:
        // Nothing, and a line in the log, if it cannot be read.
        static std::shared_ptr<Svg> load(const std::filesystem::path& path);
        static std::shared_ptr<Svg> parse(const std::string& text);

        ~Svg();

        // The size it has by itself, in UI units.
        [[nodiscard]] float width() const;
        [[nodiscard]] float height() const;

        // Nothing in it has a colour of its own.
        [[nodiscard]] bool inTextColor() const;

        // The picture in `width` by `height` pixels, as large as fits and centred
        // (filling them if the file has preserveAspectRatio="none"), `text` being
        // the colour of the text. The same texture again as long as somebody holds
        // it. It is an ordinary one, also for a material.
        [[nodiscard]] std::shared_ptr<Texture> texture(int width, int height, const Rgba& text = {1.f, 1.f, 1.f, 1.f}) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;

        explicit Svg(std::unique_ptr<Impl> impl);
    };

}// namespace threepp::ui

#endif//THREEPP_UI_SVG_HPP
