#ifndef THREEPP_TEXTOVERLAY_HPP
#define THREEPP_TEXTOVERLAY_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/extras/core/Font.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/objects/TextSprite.hpp"

#include <memory>
#include <optional>
#include <string>

namespace threepp {

    // Text on the screen, in front of the 3D scene it is added to.
    //
    //     auto text = TextOverlay::create();
    //     scene.add(text);
    //     auto speed = text->addText("Speed 0 km/h");
    //     text->addText("Paused", TextOverlay::Place::Center, 48, Color::yellow);
    //     ...
    //     speed->setText("Speed 12 km/h");
    //
    // Both renderers draw it with the scene, at the same place in the window
    // whatever its size, in the colours given. Labels that share a place are
    // lines below one another, in the order added; a hidden label takes no room.
    //
    // It is made of screen-space TextSprites, which it places when the scene's
    // world matrices are updated, as render() does. Its own position, rotation
    // and scale have no effect.
    class TextOverlay: public Object3D {

    public:
        enum class Place {
            TopLeft,
            Top,
            TopRight,
            Left,
            Center,
            Right,
            BottomLeft,
            Bottom,
            BottomRight
        };

        // The built-in font if none is given. `scale` multiplies the sizes and
        // the margin. Empty takes the display's content scale; give 1 where the
        // picture must not depend on the machine, as in a film.
        explicit TextOverlay(const std::optional<Font>& font = {}, const std::optional<float>& scale = {});

        static std::shared_ptr<TextOverlay> create(const std::optional<Font>& font = {}, const std::optional<float>& scale = {});

        // `size` is the height of a line of text in pixels, before scale. Change
        // the label with its setText, setColor and visible; take it away with
        // remove().
        std::shared_ptr<TextSprite> addText(const std::string& text, Place place = Place::TopLeft,
                                            float size = 20, const Color& color = Color::white);

        // What multiplies the sizes in here.
        [[nodiscard]] float pixelScale() const { return pixelScale_; }

        void updateMatrixWorld(bool force = false) override;

        [[nodiscard]] const std::string& type() const override;

        void copy(const Object3D& source, bool recursive = true) override;

        float margin = 12;// to the window's edges, before scale

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        Font font_;
        float pixelScale_{1};
        float density_{1};// glyph texels per pixel, above 1 where a pixel is several

        void layout();
    };

}// namespace threepp

#endif//THREEPP_TEXTOVERLAY_HPP
