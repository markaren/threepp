#include "renderer_factory.hpp"

#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <string>

using namespace threepp;

int main() {

    Canvas canvas("Multiple Scenes", {{"aa", 4}});

    Scene sceneLeft;
    sceneLeft.background = Color(0xBCD48F);

    Scene sceneRight;
    sceneRight.background = Color(0x8FBCD4);

    auto geometry = IcosahedronGeometry::create(1, 3);

    auto materialLeft = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color::lightgrey));
    auto materialRight = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color::gray));
    materialRight->wireframe = true;

    auto meshLeft = Mesh::create(geometry, materialLeft);
    sceneLeft.add(meshLeft);

    auto meshRight = Mesh::create(geometry, materialRight);
    sceneRight.add(meshRight);

    auto camera = PerspectiveCamera::create(35, canvas.aspect(), 0.1f, 100);
    camera->position.z = 6;

    auto light = HemisphereLight::create(0xffffff, 0x444444);
    light->position.set(-2, 2, 2);

    sceneLeft.add(light);
    sceneRight.add(light->clone());// need to clone second light for some reason

    OrbitControls controls(*camera, canvas);

    auto renderer = createRenderer(canvas);
    renderer->setScissorTest(true);
    renderer->setClearAlpha(0);
    renderer->setClearColor(0);

    // Where the two scenes meet, in pixels from the left.
    int sliderPos = canvas.size().width() / 2;

    canvas.onWindowResize([&](WindowSize size) {
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
        renderer->setSize(size);
        sliderPos = std::min(sliderPos, size.width());
    });

    // The handle: a circle on the split that drags it sideways. What the
    // pointer does on it belongs to the interface, so the camera stays put
    // while it is dragged.
    ui::Document ui(canvas);
    auto& handle = ui.add<ui::Element>();
    handle.setStyle("position: absolute; top: 50%; width: 40px; height: 40px; translate: -50% -50%; "
                    "border-radius: 20px; border: 2px solid rgba(255, 255, 255, 0.9); "
                    "background: rgba(33, 150, 243, 0.7); box-shadow: 0 2px 6px rgba(0, 0, 0, 0.35); "
                    "cursor: ew-resize");

    bool dragging = false;
    handle.on(ui::InputEvent::Type::PointerDown, [&](ui::InputEvent& event) {
        dragging = event.button == 0;
    });
    handle.on(ui::InputEvent::Type::PointerUp, [&](ui::InputEvent&) {
        dragging = false;
    });
    // While the handle is held, the pointer's moves come here wherever it is.
    handle.on(ui::InputEvent::Type::PointerMove, [&](ui::InputEvent& event) {
        if (!dragging) return;
        const int x = static_cast<int>(event.position.x * ui.scale());// UI units -> pixels
        sliderPos = std::clamp(x, 0, canvas.size().width());
    });

    int handleAt = -1;
    canvas.animate([&] {
        const auto size = canvas.size();

        if (sliderPos != handleAt) {
            handleAt = sliderPos;
            handle.setStyle("left", std::to_string(static_cast<float>(sliderPos) / ui.scale()) + "px");
        }

        renderer->setScissor(0, 0, sliderPos, size.height());
        renderer->render(sceneLeft, *camera);

        renderer->setScissor(sliderPos, 0, size.width() - sliderPos, size.height());
        renderer->render(sceneRight, *camera);

        ui.render(*renderer);
    });
}
