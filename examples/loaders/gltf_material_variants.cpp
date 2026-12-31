
#include "renderer_factory.hpp"

#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <vector>

using namespace threepp;

int main() {

    Canvas canvas("glTF Material Variants", {{"antialiasing", 4}});
    auto renderer = createRenderer(canvas);
    renderer->toneMapping = ToneMapping::ACESFilmic;

    auto scene = Scene::create();

    RGBELoader hdrLoader;
    if (auto hdrTexture = hdrLoader.load(std::string(DATA_FOLDER) + "/textures/env/san_giuseppe_bridge/san_giuseppe_bridge_4k.hdr" )) {
        scene->background = hdrTexture;
        scene->environment = hdrTexture;
    } else {
        scene->background = Color::aliceblue;
    }

    auto camera = PerspectiveCamera::create(45, canvas.aspect(), 0.01f, 100.f);
    camera->position.set(0, 0.5f, 1.f);

    auto dirLight = DirectionalLight::create(0xffffff, 1.5f);
    dirLight->position.set(1, 2, 1);
    scene->add(dirLight);

    GLTFLoader loader;
    auto result = loader.load(std::string(DATA_FOLDER) +
                              "/models/gltf/MaterialsVariantsShoe/MaterialsVariantsShoe.glb");
    if (!result) return 1;

    scene->add(result->scene);


    OrbitControls controls{*camera, canvas};
    controls.target.copy(result->scene->position);
    controls.update();

    // Grab variant info (names are empty if extension absent)
    auto& variants = result->variants;
    int selectedVariant = -1;// -1 = default (no variant applied)

    // -------------------------------------------------------------------------
    //  Variant panel
    // -------------------------------------------------------------------------
    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Material Variants");

    // One button per variant, "Default" first; the one applied is highlighted.
    std::vector<ui::Button*> buttons;
    const auto select = [&](int variant) {
        if (variant == selectedVariant) return;
        if (variant == -1) {
            variants.reset(*result->scene);
        } else {
            variants.apply(variants.names[variant], *result->scene);
        }
        selectedVariant = variant;
        for (size_t i = 0; i < buttons.size(); ++i) {
            buttons[i]->setClass("primary", static_cast<int>(i) - 1 == selectedVariant);
        }
    };

    if (variants.empty()) {
        panel.label("No variants in this file.").addClass("muted");
    } else {
        panel.label("Variants:");

        buttons.push_back(&panel.button("Default", [&] { select(-1); }));
        buttons.front()->addClass("primary");

        for (int i = 0; i < static_cast<int>(variants.names.size()); ++i) {
            buttons.push_back(&panel.button(variants.names[i], [&, i] { select(i); }));
        }
    }
    panel.body().add<ui::RendererSettings>(*renderer, *scene);

    canvas.onWindowResize([&](WindowSize size) {
        renderer->setSize(size);
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
    });

    canvas.animate([&] {
        renderer->render(*scene, *camera);
        ui.render(*renderer);
    });
}
