// https://github.com/mrdoob/three.js/blob/r129/src/objects/Sprite.js

#ifndef THREEPP_SPRITE_HPP
#define THREEPP_SPRITE_HPP

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/materials/SpriteMaterial.hpp"

#include <functional>

namespace threepp {

    class Sprite: public Object3D {

    public:
        // Pivot within the sprite quad. 0.5,0.5 = centred; 0,0 = bottom-left
        // anchor; 1,1 = top-right anchor.
        Vector2 center{0.5f, 0.5f};

        // Screen-space rendering mode. When true, the renderer composites
        // this sprite over the 3D scene using an ortho camera derived from
        // the swapchain extent — no separate scene/camera setup. Disabled
        // by default so existing 3D sprites are unaffected.
        //
        // Layout when screenSpace == true, y pointing UP:
        //   pixelPosition = screenAnchor * viewportSize + position.xy
        // `screenAnchor` is a place in the viewport: (0, 0) its bottom-left
        // corner, (1, 1) its top-right, and the default (0, 1) its top-left.
        // `position.xy` is the offset from there in pixels, so the way in from
        // the top or the right edge is negative. `scale.xy` is the size in
        // pixels.
        //
        // The renderer takes the viewport's size each frame, so anchored
        // sprites move with the window. A parent's transform is not applied;
        // a hidden parent still hides the sprite.
        //
        // Screen-space sprites are drawn after the scene, in ascending
        // renderOrder and then in scene order. Their colours are shown as
        // given: no tone mapping and no fog.
        bool    screenSpace = false;
        Vector2 screenAnchor{0.f, 1.f};

        // Optional click handlers for screen-space sprites. Fired by
        // SpriteInteractor (see threepp/extras/SpriteInteractor.hpp) when
        // a mouse event hits the sprite's pixel-AABB. Ignored when
        // screenSpace == false.
        std::function<void(int button)> onMouseDown;
        std::function<void(int button)> onMouseUp;

        explicit Sprite(const std::shared_ptr<SpriteMaterial>& material);

        [[nodiscard]] const std::string& type() const override;

        void raycast(const Raycaster& raycaster, std::vector<Intersection>& intersects) override;

        std::shared_ptr<BufferGeometry> geometry() const override;

        std::shared_ptr<Material> material() const override;

        void setMaterial(const std::shared_ptr<SpriteMaterial>& material);

        void copy(const Object3D& source, bool recursive = true) override;

        static std::shared_ptr<Sprite> create(const std::shared_ptr<SpriteMaterial>& material = nullptr);

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        std::shared_ptr<BufferGeometry> _geometry;
        std::shared_ptr<SpriteMaterial> _material;
    };

}// namespace threepp

#endif//THREEPP_SPRITE_HPP
