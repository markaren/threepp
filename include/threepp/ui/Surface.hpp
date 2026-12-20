// An interface that stands in the scene: a panel on a machine, a screen in a
// cockpit, a tablet in a hand.
//
//   ui::Surface screen(480, 320);                     // UI units
//   screen.ui().add<ui::Button>("Start").onClick(...);
//   scene->add(screen.mesh());                        // 1 unit wide until scaled
//   screen.usePointer(canvas, *camera);               // click it with the mouse
//
//   canvas.animate([&] {
//       screen.update(dt);
//       renderer.render(*scene, *camera);
//   });
//
// It is drawn on the CPU into an ordinary texture, and only when something in
// it has changed, so every renderer and the path tracer show it like any other
// material, lit and reflected.

#ifndef THREEPP_UI_SURFACE_HPP
#define THREEPP_UI_SURFACE_HPP

#include "threepp/input/PeripheralsEventSource.hpp"
#include "threepp/ui/Document.hpp"

#include <memory>
#include <vector>

namespace threepp {
    class Camera;
    class Mesh;
    class Texture;
}// namespace threepp

namespace threepp::ui {

    class Surface: private InputLayer {

    public:
        // `width` x `height` UI units, `density` texels to each: 2 for a panel
        // that is looked at from close by.
        Surface(float width, float height, float density = 2.f);
        ~Surface() override;

        Surface(const Surface&) = delete;
        Surface& operator=(const Surface&) = delete;

        [[nodiscard]] Document& ui() { return document_; }

        // For any material's map; the picture's bottom left is uv (0, 0).
        [[nodiscard]] const std::shared_ptr<Texture>& texture() const { return texture_; }
        // A plane 1 wide and as high as the shape asks, showing the texture as
        // it is (unlit). Give it a material of your own to light it.
        [[nodiscard]] const std::shared_ptr<Mesh>& mesh() const { return mesh_; }

        // What shows behind the elements; transparent unless set.
        void setBackground(const Rgba& color);

        // Draws the texture again if anything has changed. Call it every frame.
        // Returns whether it did.
        bool update(float dt);

        // The pointer of `window` works the panel where the ray from `camera`
        // meets the mesh, unless an interface in front of it or another object
        // in `occluders` is nearer. Both have to outlive the surface.
        void usePointer(PeripheralsEventSource& window, Camera& camera, std::vector<Object3D*> occluders = {});

        // Where uv (0..1, from the bottom left) lies in the document.
        [[nodiscard]] Vector2 fromUv(const Vector2& uv) const;

    private:
        Document document_;
        float density_;
        int width_, height_;// texels
        Rgba background_;
        std::shared_ptr<Texture> texture_;
        std::shared_ptr<Mesh> mesh_;
        std::vector<unsigned char> pixels_;
        std::uint64_t drawn_{~0ull};

        PeripheralsEventSource* window_{nullptr};
        Camera* camera_{nullptr};
        std::vector<Object3D*> occluders_;
        int pressed_{0};// the buttons, a bit each

        [[nodiscard]] std::optional<Vector2> meets(const Vector2& position) const;

        bool onMouseDown(int button, const Vector2& pos) override;
        bool onMouseUp(int button, const Vector2& pos) override;
        bool onMouseMove(const Vector2& pos) override;
        bool onMouseWheel(const Vector2& delta) override;
        void onMouseLost() override;
        bool onKey(const KeyEvent& event, bool down) override;
        bool onText(char32_t character) override;
        [[nodiscard]] bool wantsKeyboard() const override { return document_.wantsKeyboard(); }
    };

}// namespace threepp::ui

#endif//THREEPP_UI_SURFACE_HPP
