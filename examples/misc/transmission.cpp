
#include "renderer_factory.hpp"

#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <cmath>

using namespace threepp;

int main() {

    Canvas canvas("Transmission");
    auto renderer = createRenderer(canvas);
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.0f;

    auto scene = Scene::create();

    auto camera = PerspectiveCamera::create(50, canvas.aspect(), 0.1f, 100);
    camera->position.set(0, 0, 8);

    scene->add(AmbientLight::create(0xffffff, 0.3f));
    auto dirLight = DirectionalLight::create(0xffffff, 1.5f);
    dirLight->position.set(5, 5, 5);
    scene->add(dirLight);

    RGBELoader hdrLoader;
    if (auto hdrTex = hdrLoader.load(std::string(DATA_FOLDER) + "/textures/env/san_giuseppe_bridge/san_giuseppe_bridge_4k.hdr")) {
        scene->background = hdrTex;
        scene->environment = hdrTex;
    }

    // Colorful opaque background objects
    std::array<Color, 6> colors = {
            Color(0xe74c3c), Color(0x3498db), Color(0x2ecc71),
            Color(0xf39c12), Color(0x9b59b6), Color(0x1abc9c)};

    std::vector<std::shared_ptr<Mesh>> boxes;
    auto boxGeo = BoxGeometry::create(1.2f, 1.2f, 1.2f);
    for (int i = 0; i < 6; ++i) {
        auto mat = MeshStandardMaterial::create();
        mat->color = colors[i];
        mat->roughness = 0.5f;
        auto box = Mesh::create(boxGeo, mat);
        float angle = static_cast<float>(i) / 6.f * math::TWO_PI;
        box->position.set(std::cos(angle) * 3.0f, std::sin(angle) * 3.0f, -2.0f);
        boxes.push_back(box);
        scene->add(box);
    }

    // Glass sphere
    auto sphereGeo = SphereGeometry::create(1.5f, 64, 32);
    auto glassMat = MeshPhysicalMaterial::create();
    glassMat->transmission = 1.0f;
    glassMat->roughness = 0.0f;
    glassMat->metalness = 0.0f;
    glassMat->setIor(1.5f);
    glassMat->thickness = 2.0f;
    auto sphere = Mesh::create(sphereGeo, glassMat);
    scene->add(sphere);

    // The controls write the material itself.
    const auto changed = [&](const auto&) { glassMat->needsUpdate(); };

    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Transmission");
    panel.slider("Transmission", glassMat->transmission, 0.f, 1.f).onChange(changed);
    panel.slider("Roughness", glassMat->roughness, 0.f, 1.f).onChange(changed);
    panel.slider("Metalness", glassMat->metalness, 0.f, 1.f).onChange(changed);
    panel.slider("IOR", ui::Binding<float>{[&] { return glassMat->ior; }, [&](const float& ior) { glassMat->setIor(ior); }}, 1.f, 2.333f).onChange(changed);
    panel.slider("Thickness", glassMat->thickness, 0.f, 5.f).onChange(changed);
    panel.slider("Attenuation Dist.", glassMat->attenuationDistance, 0.f, 10.f).onChange(changed);
    panel.color("Attenuation Color", glassMat->attenuationColor).onChange(changed);

    // KHR_materials_iridescence. Sweeping thickness is the interesting one:
    // the hue cycles fastest in the 200-800 nm range and washes out to a
    // flat achromatic tint above ~2000 nm, where the spectral terms die.
    auto& iridescence = panel.section("Iridescence");
    iridescence.slider("Iridescence", glassMat->iridescence, 0.f, 1.f).onChange(changed);
    iridescence.slider("Iridescence IOR", glassMat->iridescenceIOR, 1.f, 2.5f).onChange(changed);
    iridescence.slider("Film Thickness (nm)", glassMat->iridescenceThicknessNm, 0.f, 1600.f).onChange(changed);
    panel.body().add<ui::RendererSettings>(*renderer, *scene);

    OrbitControls controls(*camera, canvas);

    canvas.onWindowResize([&](WindowSize size) {
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
        renderer->setSize(size);
    });

    Clock clock;
    canvas.animate([&] {
        auto t = clock.getElapsedTime();
        for (size_t i = 0; i < boxes.size(); ++i) {
            float angle = static_cast<float>(i) / 6.f * math::TWO_PI + t * 0.3f;
            boxes[i]->position.set(std::cos(angle) * 3.0f, std::sin(angle) * 3.0f, -2.0f);
        }
        renderer->render(*scene, *camera);
        ui.render(*renderer);
    });
}
