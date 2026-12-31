
#include "renderer_factory.hpp"

#include "threepp/canvas/Monitor.hpp"
#include "threepp/objects/TextSprite.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

using namespace threepp;


auto createBox() {

    const auto boxGeometry = BoxGeometry::create();
    const auto boxMaterial = MeshBasicMaterial::create();
    boxMaterial->color.setRGB(1, 0, 0);
    boxMaterial->transparent = true;
    boxMaterial->opacity = 0.1f;
    auto box = Mesh::create(boxGeometry, boxMaterial);

    auto wiredBox = LineSegments::create(WireframeGeometry::create(*boxGeometry));
    wiredBox->materialAs<LineBasicMaterial>()->depthTest = false;
    wiredBox->materialAs<LineBasicMaterial>()->color = Color::gray;
    box->add(wiredBox);

    return box;
}

auto createSphere() {

    const auto sphereGeometry = SphereGeometry::create(0.5f);
    const auto sphereMaterial = MeshBasicMaterial::create();
    sphereMaterial->color.setHex(0x00ff00);
    sphereMaterial->wireframe = true;
    auto sphere = Mesh::create(sphereGeometry, sphereMaterial);
    sphere->position.setX(-1);

    return sphere;
}

auto createPlane() {

    const auto planeGeometry = PlaneGeometry::create(5, 5);
    const auto planeMaterial = MeshBasicMaterial::create();
    planeMaterial->color.setHex(Color::yellow);
    planeMaterial->transparent = true;
    planeMaterial->opacity = 0.5f;
    planeMaterial->side = Side::Double;
    auto plane = Mesh::create(planeGeometry, planeMaterial);
    plane->position.setZ(-2);

    return plane;
}

int main() {

    Canvas canvas("threepp demo", {{"aa", 4}});
    auto renderer = createRenderer(canvas);

    auto scene = Scene::create();
    scene->background = Color::aliceblue;
    auto camera = PerspectiveCamera::create(75, canvas.aspect(), 0.1f, 1000);
    camera->position.z = 5;

    auto box = createBox();
    scene->add(box);

    auto sphere = createSphere();
    box->add(sphere);

    auto plane = createPlane();
    auto planeMaterial = plane->materialAs<MeshBasicMaterial>();
    scene->add(plane);

    FontLoader fontLoader;
    const auto font1 = fontLoader.defaultFont();
    const auto font2 = *fontLoader.load(std::string(DATA_FOLDER) + "/fonts/typeface/gentilis_regular.typeface.json");

    // Screen-space text labels — Sprite::screenSpace + screenAnchor route
    // these through the renderer's ortho overlay automatically, no separate
    // HUD scene / camera / autoClear ritual. Anchor (0,0) = bottom-left of
    // the viewport; (1,1) = top-right. position.xy is the pixel offset from
    // the anchor (negative = "from the opposite edge", CSS-style). Resize
    // is implicit — the renderer samples viewport size each frame.
    auto hudText1 = TextSprite::create(font1, 40 * monitor::contentScale().first);
    hudText1->setText("Hello World!");
    hudText1->setColor(Color::black);
    hudText1->setVerticalAlignment(TextSprite::VerticalAlignment::Above);
    hudText1->screenSpace = true;
    hudText1->screenAnchor.set(0.f, 0.f);
    hudText1->position.set(5.f, 5.f, 0.f);
    scene->add(hudText1);

    auto hudText2 = TextSprite::create(font2, 10 * monitor::contentScale().first);
    hudText2->setColor(Color::red);
    hudText2->setVerticalAlignment(TextSprite::VerticalAlignment::Below);
    hudText2->setHorizontalAlignment(TextSprite::HorizontalAlignment::Right);
    hudText2->screenSpace = true;
    hudText2->screenAnchor.set(1.f, 1.f);
    hudText2->position.set(-5.f, -5.f, 0.f);
    scene->add(hudText2);


    canvas.onWindowResize([&](WindowSize size) {
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
        renderer->setSize(size);
    });

    // Plane-transform widgets, with the settings of the runtime-selected
    // renderer (GL/Vulkan) below them.
    Vector3 position;
    Vector3 euler;// degrees
    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Plane transform");
    auto& positionField = panel.vector("position", position);
    auto& rotationField = panel.vector("rotation", euler, 1);
    for (int axis = 0; axis < 3; ++axis) {
        positionField.field(axis).setRange(-5, 5);
        rotationField.field(axis).setRange(-180, 180);
    }
    panel.color("Color", planeMaterial->color);
    panel.slider("Opacity", planeMaterial->opacity, 0.f, 1.f).onChange([&](float opacity) {
        planeMaterial->transparent = opacity != 1;
    });
    panel.body().add<ui::RendererSettings>(*renderer, *scene);


    Clock clock;
    canvas.animate([&] {
        const auto dt = clock.getDelta();

        box->rotation.y += 0.5f * dt;

        hudText2->setText("Delta=" + std::to_string(dt));

        renderer->render(*scene, *camera);
        ui.render(*renderer);

        plane->position.copy(position);
        plane->rotation.set(math::DEG2RAD * euler.x, math::DEG2RAD * euler.y, math::DEG2RAD * euler.z);
    });
}
