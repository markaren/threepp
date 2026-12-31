// Vulkan physical camera + PostComposite showcase.
//
// The whole scene is authored in REAL photometric units:
//   • sun        = DirectionalLight, 100,000 lux (a clear-day sun)
//   • sky fill   = HemisphereLight
//   • streetlamp = PointLight in lumens (a 150 W HPS lamp ≈ 16,000 lm)
//   • display    = emissive panel in nits (phone-in-sunlight ≈ 2,000 nits)
// and exposed by a real camera: EV100 from aperture/shutter/ISO
// (setPhysicalCamera + setCameraExposure). The Day and Night presets swap
// the LIGHT LEVELS and the CAMERA SETTINGS the way a photographer would —
// the materials never change, yet both land correctly exposed. Auto
// exposure (EV compensation around the physical base), white balance,
// AgX/ACES tone mapping and a lift-less saturation/contrast grade round
// out the camera/display pipeline (PostComposite).

#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

int main() {

    Canvas canvas("Vulkan - Physical camera", {{"vsync", false}, {"size", WindowSize{1600, 900}}});
    VulkanRenderer renderer(canvas);

    Scene scene;
    scene.background = Color(0.36f, 0.52f, 0.72f);// daylight sky placeholder

    // ── Geometry: ground + roughness ramp + colour checks ───────────────────
    auto groundMat = MeshStandardMaterial::create(
            MeshStandardMaterial::Params{}.color(Color(0.42f, 0.40f, 0.36f)).roughness(0.95f));
    auto ground = Mesh::create(PlaneGeometry::create(60.f, 60.f), groundMat);
    ground->rotation.x = -math::PI / 2.f;
    scene.add(ground);

    for (int i = 0; i < 6; ++i) {// dielectric roughness ramp + one chrome ball
        const bool chrome = i == 5;
        auto m = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                      .color(chrome ? Color(0.95f, 0.95f, 0.95f)
                                                                    : Color(0.75f, 0.72f, 0.68f))
                                                      .roughness(chrome ? 0.05f : 0.1f + 0.17f * static_cast<float>(i))
                                                      .metalness(chrome ? 1.f : 0.f));
        auto s = Mesh::create(SphereGeometry::create(0.5f, 48, 32), m);
        s->position.set(-3.5f + 1.4f * static_cast<float>(i), 0.5f, 0.f);
        scene.add(s);
    }
    const Color checkCols[4] = {Color(0.72f, 0.12f, 0.10f), Color(0.10f, 0.60f, 0.16f),
                                Color(0.10f, 0.22f, 0.75f), Color(0.85f, 0.72f, 0.12f)};
    for (int i = 0; i < 4; ++i) {// colour-checker boxes (WB / grade reference)
        auto m = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(checkCols[i]).roughness(0.7f));
        auto b = Mesh::create(BoxGeometry::create(0.7f, 0.7f, 0.7f), m);
        b->position.set(-2.1f + 1.4f * static_cast<float>(i), 0.35f, 2.0f);
        scene.add(b);
    }

    // ── Lights in real units ─────────────────────────────────────────────────
    auto sun = DirectionalLight::create(Color(1.0f, 0.96f, 0.90f), 100000.f);// lux
    sun->position.set(18.f, 30.f, 12.f);
    scene.add(sun);
    auto sky = HemisphereLight::create(Color(0.55f, 0.70f, 1.00f), Color(0.35f, 0.32f, 0.28f), 14000.f);
    scene.add(sky);

    // 150 W high-pressure-sodium streetlamp ≈ 16,000 lm (converted to candela
    // at upload by setPhysicalLightUnits). Off during the Day preset.
    auto lamp = PointLight::create(Color(1.0f, 0.75f, 0.45f), 0.f);
    lamp->position.set(2.5f, 4.0f, -1.5f);
    lamp->radius = 0.1f;
    scene.add(lamp);
    auto lampBulbMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                            .color(Color::black)
                                                            .emissive(Color(1.0f, 0.75f, 0.45f))
                                                            .roughness(1.f));
    lampBulbMat->emissiveIntensity = 0.f;// nits; lit only at night
    auto lampBulb = Mesh::create(SphereGeometry::create(0.12f, 24, 16), lampBulbMat);
    lampBulb->position.copy(lamp->position);
    lampBulb->setRayCastShadow(false);// the lamp sits at its centre
    scene.add(lampBulb);

    // A 2,000-nit "phone display" panel — barely readable at noon, glaring at
    // night, with NO intensity hacks: nits are nits, the camera does the rest.
    auto panelMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                         .color(Color::black)
                                                         .emissive(Color(0.25f, 0.75f, 1.0f))
                                                         .roughness(0.9f));
    panelMat->emissiveIntensity = 2000.f;// nits
    auto panel = Mesh::create(BoxGeometry::create(1.1f, 0.65f, 0.05f), panelMat);
    panel->position.set(3.2f, 1.0f, 1.2f);
    panel->rotation.y = -0.5f;
    scene.add(panel);

    // ── Physical camera ──────────────────────────────────────────────────────
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.setPhysicalLightUnits(true);
    renderer.setPhysicalCamera(true);
    float aperture = 16.f, shutterInv = 125.f, iso = 100.f;// sunny-16 daylight
    renderer.setCameraExposure(aperture, 1.f / shutterInv, iso);
    renderer.setFocusDistance(8.f);// initial DoF focus (tunable in the settings panel)

    PerspectiveCamera camera(45.f, canvas.aspect(), 0.1f, 200.f);
    camera.position.set(0.f, 2.6f, 8.5f);
    OrbitControls controls{camera, canvas};
    controls.target.set(0.f, 0.7f, 0.f);
    controls.update();

    // ── UI state ─────────────────────────────────────────────────────────────
    // Sensor + lens as a real camera would be specified; setFocalLength then
    // derives the FOV, and the same film gauge feeds the DoF CoC and
    // cameraIntrinsics().
    float lensMm = 29.f;
    camera.filmGauge = 36.f;// full frame
    camera.setFocalLength(lensMm);
    float gradeSat = 1.f, gradeContrast = 1.f;

    auto applyGrade = [&] {
        VulkanRenderer::ColorGrade g;
        g.saturation = gradeSat;
        g.contrast = gradeContrast;
        renderer.setColorGrade(g);
    };
    auto applyExposure = [&] { renderer.setCameraExposure(aperture, 1.f / shutterInv, iso); };

    auto dayPreset = [&] {
        sun->intensity = 100000.f;                 // lux
        sky->intensity = 14000.f;
        lamp->intensity = 0.f;
        lampBulbMat->emissiveIntensity = 0.f;
        lampBulbMat->needsUpdate();
        scene.background = Color(0.36f, 0.52f, 0.72f);
        aperture = 16.f; shutterInv = 125.f; iso = 100.f;// sunny 16
        applyExposure();
    };
    auto nightPreset = [&] {
        sun->intensity = 0.f;
        sky->intensity = 40.f;                     // deep-dusk skylight
        lamp->intensity = 16000.f;                 // lumens (150 W HPS)
        lampBulbMat->emissiveIntensity = 30000.f;  // nits — the arc tube itself
        lampBulbMat->needsUpdate();
        scene.background = Color(0.012f, 0.016f, 0.03f);
        aperture = 2.0f; shutterInv = 30.f; iso = 1600.f;// night handheld
        applyExposure();
    };

    // Generic camera/display controls (physical camera, aperture/shutter/ISO,
    // EV comp, auto exposure, DoF, tone map, white balance) come from the
    // shared panel's Camera + Display sections; only the presets, the lens
    // (which also drives camera.fov) and the colour grade live here.
    ui::Document ui(canvas);
    auto& gui = ui.add<ui::Panel>("Physical camera");
    gui.label("Lights are authored in real units (sun 100k lux, lamp "
                "16k lm, display 2k nits); the camera exposes them.");
    auto& presets = gui.body().add<ui::Element>();
    presets.setStyle("display: flex; gap: 8px");
    presets.add<ui::Button>("Day (sunny 16)", dayPreset);
    presets.add<ui::Button>("Night (f/2, 1/30, ISO 1600)", nightPreset);

    // Live EV100 readout from the renderer's camera-exposure state, so it
    // tracks edits made through the panel and the presets alike.
    gui.body().add<ui::Label>([&] {
        const auto ce = renderer.cameraExposure();
        const float ev100 = std::log2(ce.aperture * ce.aperture / ce.shutterSeconds * 100.f / ce.iso) -
                            renderer.exposureCompensation();
        return "EV100 " + ui::format(ev100, 1);
    }).addClass("muted");

    gui.separator();
    // Sensor + lens, specified the way a real camera is. filmGauge is the
    // sensor WIDTH in mm and setFocalLength derives the FOV from it, so
    // the framing, the depth-of-field CoC and the reported intrinsics all
    // come from ONE description of the camera.
    struct SensorPreset {
        const char* label;
        float widthMm;
    };
    static constexpr SensorPreset kSensors[] = {
            {"Full frame (36 mm)", 36.f},
            {"APS-C (23.6 mm)", 23.6f},
            {"Micro 4/3 (17.3 mm)", 17.3f},
            {"1/2.3\" robot cam (6.17 mm)", 6.17f},
    };
    std::vector<std::string> sensorNames;
    for (const auto& s : kSensors) sensorNames.emplace_back(s.label);
    // None of them is chosen while the gauge is another.
    auto sensor = std::make_shared<ui::Select>(sensorNames);
    sensor->bind({[&] {
                      for (int i = 0; i < static_cast<int>(std::size(kSensors)); ++i) {
                          if (std::abs(camera.filmGauge - kSensors[i].widthMm) < 0.01f) return i;
                      }
                      return -1;
                  },
                  [&](const int& i) {
                      camera.filmGauge = kSensors[i].widthMm;
                      camera.setFocalLength(lensMm);// re-derive the FOV on the new sensor
                  }});
    gui.row("Sensor", sensor);
    // Focal length drives BOTH the framing and the CoC — the photographic
    // control that makes depth of field readable.
    auto lens = std::make_shared<ui::Slider>(3.f, 135.f, lensMm);
    lens->bind(lensMm);
    lens->setLogarithmic().setFormat("%.1f mm");
    lens->onChange([&](float) { camera.setFocalLength(lensMm); });
    gui.row("Lens", lens)
            .setTooltip("Thin-lens bokeh from the SAME camera: "
                        "shallow depth of field needs a LONG lens "
                        "AND a wide aperture, exactly like real "
                        "photography — at 24 mm nothing blurs, at "
                        "85 mm f/2 the background melts. Shrink the "
                        "SENSOR at the same framing and the blur goes "
                        "away too, which is why a phone has to fake "
                        "it. Opening the aperture also brightens the "
                        "exposure (re-expose with EV comp / shutter / "
                        "ISO, or enable auto exposure). Enable depth "
                        "of field in the renderer settings below — "
                        "along with Lens distortion and Sensor noise, "
                        "which model the rest of a real camera.");
    auto& intrinsics = gui.body().add<ui::Label>([&] {
        const auto k = renderer.cameraIntrinsics();
        return "intrinsics fx " + ui::format(k.fx, 0) + "  cx " + ui::format(k.cx, 0) + "  cy " + ui::format(k.cy, 0);
    });
    intrinsics.addClass("muted");

    gui.separator();
    gui.label("Colour grade").addClass("muted");
    gui.slider("Saturation", gradeSat, 0.f, 2.f).onChange([&](float) { applyGrade(); });
    gui.slider("Contrast", gradeContrast, 0.5f, 1.5f).onChange([&](float) { applyGrade(); });

    gui.separator();
    gui.label("Drag = orbit, scroll = zoom").addClass("muted");
    gui.body().add<ui::RendererSettings>(renderer, scene);

    canvas.onWindowResize([&](const WindowSize& ns) {
        renderer.setSize(ns);
        camera.aspect = canvas.aspect();
        camera.updateProjectionMatrix();
    });

    canvas.animate([&] {
        controls.update();
        renderer.render(scene, camera);
        intrinsics.setVisible(renderer.cameraIntrinsics().width > 0u);
        ui.render(renderer);
    });

    return 0;
}
