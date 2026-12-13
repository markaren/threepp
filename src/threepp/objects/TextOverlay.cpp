
#include "threepp/objects/TextOverlay.hpp"

#include "threepp/canvas/Monitor.hpp"
#include "threepp/loaders/FontLoader.hpp"

#include <algorithm>
#include <array>
#include <cmath>

using namespace threepp;

namespace {

    // Places are numbered by rows of three, from the top left.
    constexpr int kColumns = 3, kPlaces = 9;

    Vector2 anchorOf(TextOverlay::Place place) {
        const int i = static_cast<int>(place);
        return {0.5f * static_cast<float>(i % kColumns), 1.f - 0.5f * static_cast<float>(i / kColumns)};
    }

    int placeAt(const Vector2& anchor) {
        const auto half = [](float v) { return std::clamp(static_cast<int>(std::lround(2 * v)), 0, 2); };
        return half(1 - anchor.y) * kColumns + half(anchor.x);
    }

}// namespace

TextOverlay::TextOverlay(const std::optional<Font>& font, const std::optional<float>& scale)
    : font_(font ? *font : FontLoader().defaultFont()) {

#ifdef __APPLE__
    // Window units are points here, and several pixels each.
    pixelScale_ = scale.value_or(1.f);
    density_ = monitor::contentScale().first;
#else
    pixelScale_ = scale ? *scale : monitor::contentScale().first;
#endif
}

std::shared_ptr<TextOverlay> TextOverlay::create(const std::optional<Font>& font, const std::optional<float>& scale) {

    return std::make_shared<TextOverlay>(font, scale);
}

std::shared_ptr<TextSprite> TextOverlay::addText(const std::string& text, Place place, float size, const Color& color) {

    // Whole pixels, and as many rows of glyph as there are pixels: sharp.
    const float height = std::max(1.f, std::round(size * pixelScale_));

    auto label = TextSprite::create(font_, height, TextBox::Line);
    label->setRasterRows(static_cast<int>(std::lround(height * density_)));
    label->setColor(color);
    label->setText(text);
    label->screenSpace = true;
    label->screenAnchor = anchorOf(place);
    add(label);
    layout();

    return label;
}

void TextOverlay::layout() {

    const float gap = std::round(margin * pixelScale_);

    const auto eachLabel = [this](const auto& f) {
        for (const auto& child : children) {
            const auto label = dynamic_cast<TextSprite*>(child);
            if (label && label->visible && label->screenSpace) f(*label, placeAt(label->screenAnchor));
        }
    };

    std::array<float, kPlaces> height{};
    eachLabel([&](const TextSprite& label, int place) { height[place] += static_cast<float>(label.scale.y); });

    // From the place's anchor to each label's top left corner, y up, in whole
    // pixels so that the glyphs' texels land on them.
    std::array<float, kPlaces> used{};
    eachLabel([&](TextSprite& label, int place) {
        const int column = place % kColumns, row = place / kColumns;
        const auto width = static_cast<float>(label.scale.x);
        const float x = column == 0 ? gap : (column == 1 ? -std::round(width / 2) : -gap - width);
        const float top = row == 0 ? -gap : (row == 1 ? std::round(height[place] / 2) : gap + height[place]);
        const float y = top - used[place];
        used[place] += static_cast<float>(label.scale.y);

        label.center.set(0, 1);
        if (label.position.x != x || label.position.y != y) label.position.set(x, y, 0);
    });
}

void TextOverlay::updateMatrixWorld(bool force) {

    layout();
    Object3D::updateMatrixWorld(force);
}

const std::string& TextOverlay::type() const {

    static const std::string type = "TextOverlay";
    return type;
}

void TextOverlay::copy(const Object3D& source, bool recursive) {

    Object3D::copy(source, recursive);

    if (const auto overlay = dynamic_cast<const TextOverlay*>(&source)) margin = overlay->margin;
}

std::shared_ptr<Object3D> TextOverlay::createDefault() {

    return create(font_, pixelScale_);
}
