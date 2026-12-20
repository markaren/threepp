
#include "threepp/textures/FramebufferTexture.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

using namespace threepp;

int main() {

    Canvas canvas("UI framebuffer");
    GLRenderer renderer(canvas);

    Scene scene;
    PerspectiveCamera camera(60, canvas.aspect());
    camera.position.z = 10;

    auto material = MeshBasicMaterial::create();
    material->color = Color::red;
    material->wireframe = true;
    auto sphere = Mesh::create(SphereGeometry::create(1), material);
    scene.add(sphere);

    unsigned int textureSizeXY = 256;
    auto texture = FramebufferTexture::create(textureSizeXY, textureSizeXY);

    OrbitControls controls{camera, canvas};

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer.setSize(size);
    });

    // The middle of the frame, copied into the texture, shown in a panel.
    bool uiOnly = true;
    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("UI frame");
    panel.setStyle("left: 0px; top: 0px; width: auto");
    panel.checkbox("UI only", uiOnly);
    panel.body().add<ui::ImageView>(texture).setStyle("width: " + std::to_string(textureSizeXY) + "px; height: " + std::to_string(textureSizeXY) + "px");

    Vector2 coords;
    canvas.animate([&] {
        renderer.render(scene, camera);

        const auto size = canvas.size();
        coords.x = (float(size.width()) / 2) - (float(textureSizeXY) / 2);
        coords.y = (float(size.height()) / 2) - (float(textureSizeXY) / 2);

        renderer.copyFramebufferToTexture({coords.x, coords.y}, *texture);

        if (uiOnly) renderer.clear();

        ui.render(renderer);
    });
}
