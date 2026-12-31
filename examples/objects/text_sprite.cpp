
#include "renderer_factory.hpp"

#include "threepp/objects/TextSprite.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

using namespace threepp;

int main() {

    Canvas canvas("TextSprite", {{"aa", 4}, {"vsync", false}});
    auto renderer = createRenderer(canvas);

    Scene scene;
    PerspectiveCamera camera(75, canvas.aspect(), 0.1f, 100);
    camera.position.set(0, 0, 10);

    FontLoader fontLoader;
    auto font = fontLoader.load(std::string(DATA_FOLDER) + "/fonts/typeface/gentilis_regular.typeface.json");

    auto text = TextSprite::create(*font);
    text->setColor(Color::white);

    std::string shown = "Hello world!";
    text->setText(shown);

    scene.add(text);

    auto grid = AxesHelper::create(1);
    scene.add(grid);

    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Controls");
    // A row of buttons that share its width.
    const auto buttons = [&]() -> ui::Element& {
        auto& row = panel.body().add<ui::Element>();
        row.setStyle("display: flex; gap: 6px");
        return row;
    };
    const auto button = [](ui::Element& row, const std::string& name, std::function<void()> onClick) {
        row.add<ui::Button>(name, std::move(onClick)).setStyle("flex: 1");
    };

    //color
    panel.button("Random color", [&] {
        text->setColor(Color().randomize());
    });

    //input text
    panel.textField("Text", shown).onChange([&](const std::string& value) {
        text->setText(value);
    });

    //horizontal alignment
    panel.label("Horizontal alignment:");
    ui::Element& horizontal = buttons();
    button(horizontal, "Left", [&] { text->setHorizontalAlignment(TextSprite::HorizontalAlignment::Left); });
    button(horizontal, "Center", [&] { text->setHorizontalAlignment(TextSprite::HorizontalAlignment::Center); });
    button(horizontal, "Right", [&] { text->setHorizontalAlignment(TextSprite::HorizontalAlignment::Right); });

    // vertical alignment
    panel.label("Vertical alignment:");
    ui::Element& vertical = buttons();
    button(vertical, "Above", [&] { text->setVerticalAlignment(TextSprite::VerticalAlignment::Above); });
    button(vertical, "Center", [&] { text->setVerticalAlignment(TextSprite::VerticalAlignment::Center); });
    button(vertical, "Below", [&] { text->setVerticalAlignment(TextSprite::VerticalAlignment::Below); });

    // scale
    float scale = 1.f;
    panel.slider("Scale", scale, 0.1f, 5.f).onChange([&](float value) {
        text->setWorldScale(value);
    });
    panel.body().add<ui::RendererSettings>(*renderer, scene);

    canvas.onWindowResize([&](WindowSize newSize) {
        renderer->setSize(newSize);
        camera.aspect = canvas.aspect();
        camera.updateProjectionMatrix();
    });

    canvas.animate([&] {

        renderer->render(scene, camera);
        ui.render(*renderer);
    });
}
