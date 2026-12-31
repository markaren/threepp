// Vulkan deferred lights showcase — five side-by-side sections each lit by a
// different light source, demonstrating the renderer's analytic light path
// (DirectionalLight, PointLight, SpotLight, RectAreaLight) and the emissive-
// mesh NEE path. AmbientLight contributes a uniform diffuse fill that the
// user can toggle to see the shadow falloff with no fill.

#include "threepp/geometries/TorusGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/lights/RectAreaLight.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <functional>
#include <memory>
#include <string>

using namespace threepp;

namespace {

    // Five sections side-by-side, 3.4 units wide each.
    constexpr float kSectionDx = 3.4f;
    constexpr float kSectionXs[5] = {
            -2 * kSectionDx,
            -1 * kSectionDx,
            0.0f,
            +1 * kSectionDx,
            +2 * kSectionDx,
    };
    constexpr float kRoomDepth = 6.0f;
    constexpr float kRoomHeight = 5.0f;

    auto matteWhite() {
        return MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.78f, 0.78f, 0.78f)).roughness(0.9f));
    }

    void addRoom(Scene& scene) {
        const float roomWidth = 5 * kSectionDx + 1.0f;
        // Floor
        auto floor = Mesh::create(PlaneGeometry::create(roomWidth, kRoomDepth), matteWhite());
        floor->rotation.x = -math::PI / 2.f;
        scene.add(floor);
        // Back wall
        auto back = Mesh::create(PlaneGeometry::create(roomWidth, kRoomHeight), matteWhite());
        back->position.set(0.f, kRoomHeight / 2.f, -kRoomDepth / 2.f);
        scene.add(back);
        // Ceiling — kept dark + matte so emissive panels above it don't lift
        // the unlit sections; lighting differences between sections stay visible.
        auto ceil = Mesh::create(PlaneGeometry::create(roomWidth, kRoomDepth),
                                 MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.15f, 0.15f, 0.15f)).roughness(1.0f)));
        ceil->rotation.x = math::PI / 2.f;
        ceil->position.y = kRoomHeight;
        scene.add(ceil);

        // Dividing walls between each pair of sections — keep each light's
        // contribution local. Two-sided so the camera can pan around either
        // side of a divider without seeing through it.
        for (int i = 0; i + 1 < 5; ++i) {
            const float wx = 0.5f * (kSectionXs[i] + kSectionXs[i + 1]);
            auto wallMat = matteWhite();
            wallMat->side = Side::Double;
            auto wall = Mesh::create(PlaneGeometry::create(kRoomDepth, kRoomHeight), wallMat);
            wall->rotation.y = math::PI / 2.f;
            wall->position.set(wx, kRoomHeight / 2.f, 0.f);
            scene.add(wall);
        }
    }

    // Per-section receivers: a chrome sphere (highlights), a matte sphere
    // (diffuse + shadow), and a small cube (cast a hard shadow on the floor).
    void addReceivers(Scene& scene, float sectionX) {
        auto chromeMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.95f, 0.95f, 0.95f)).roughness(0.05f).metalness(1.0f));
        auto chrome = Mesh::create(SphereGeometry::create(0.45f, 48, 32), chromeMat);
        chrome->position.set(sectionX - 0.85f, 0.45f, 0.6f);
        scene.add(chrome);

        auto matte = Mesh::create(SphereGeometry::create(0.45f, 48, 32), matteWhite());
        matte->position.set(sectionX + 0.0f, 0.45f, 0.0f);
        scene.add(matte);

        auto cubeMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0.85f, 0.85f, 0.85f)).roughness(0.6f));
        auto cube = Mesh::create(BoxGeometry::create(0.55f, 0.55f, 0.55f), cubeMat);
        cube->position.set(sectionX + 0.85f, 0.275f, 0.5f);
        cube->rotation.y = 0.4f;
        scene.add(cube);
    }

}// namespace

int main() {

    Canvas canvas("Vulkan Deferred - Lights", {{"vsync", false}, {"size", WindowSize{1700, 900}}});
    VulkanRenderer renderer(canvas);

    Scene scene;
    scene.background = Color(0.02f, 0.02f, 0.02f);

    addRoom(scene);
    for (float sx : kSectionXs) addReceivers(scene, sx);

    // ── Section 1: DirectionalLight ─────────────────────────────────────────
    // Sun-like — direction is what matters; position only affects the shadow
    // camera, not the lighting. Warm color, parallel rays.
    auto dirLight = DirectionalLight::create(Color(1.0f, 0.85f, 0.65f), 2.5f);
    dirLight->position.set(kSectionXs[0] + 2.f, 4.f, 2.f);
    Object3D dirlightTarget;
    dirlightTarget.position.set(kSectionXs[0], 0.f, 0.f);
    dirLight->setTarget(dirlightTarget);
    scene.add(dirLight);

    // ── Section 2: PointLight ───────────────────────────────────────────────
    // Omni-directional with inverse-square falloff. Cool color so it visually
    // separates from the warm DirectionalLight neighbour.
    auto pointLight = PointLight::create(Color(0.55f, 0.75f, 1.0f), 12.0f);
    pointLight->position.set(kSectionXs[1], 1.6f, 0.5f);
    scene.add(pointLight);

    // ── Section 3: SpotLight ────────────────────────────────────────────────
    // Cone-shaped beam, sharp penumbra controlled by penumbra ∈ [0, 1].
    // Magenta so it reads as a stage spotlight. Aimed at the floor below.
    auto spotLight = SpotLight::create(Color(1.0f, 0.35f, 0.9f), 30.0f);
    Object3D spotlightTarget;
    spotlightTarget.position.set(kSectionXs[2], 0.f, 0.f);
    spotLight->position.set(kSectionXs[2], 3.5f, 0.5f);
    spotLight->setTarget(spotlightTarget);
    spotLight->angle = math::PI / 7.f;
    spotLight->penumbra = 0.4f;
    spotLight->distance = 0.f;// 0 = infinite range
    scene.add(spotLight);

    // ── Section 4: RectAreaLight ────────────────────────────────────────────
    // Soft area light — produces realistic soft shadows at sphere edges and
    // contact-shadow penumbra under the cube. Faces -Z by default; rotate to
    // face down. Warm white, modest size so the demo room can fit it.
    auto rectLight = RectAreaLight::create(Color(1.0f, 0.95f, 0.85f), 8.0f, 1.6f, 0.6f);
    rectLight->position.set(kSectionXs[3], 3.2f, 0.3f);
    // lookAt-target directly below the light so its local -Z (emit direction)
    // points straight down; the panel visualization matches with rotation.x.
    rectLight->lookAt(Vector3(kSectionXs[3], 0.f, 0.3f));
    scene.add(rectLight);
    // Visualize the panel — emissive plane matched to the light dimensions.
    // PlaneGeometry's front face is +Z, so rotation.x = -π/2 turns it face-down.
    auto rectPanelMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color::black).emissive(Color(1.0f, 0.95f, 0.85f)).emissiveIntensity(6.0f).roughness(1.0f));
    auto rectPanel = Mesh::create(PlaneGeometry::create(1.6f, 0.6f), rectPanelMat);
    rectPanel->position.copy(rectLight->position);
    rectPanel->rotation.x = -math::PI / 2.f;
    scene.add(rectPanel);

    // ── Section 5: Emissive mesh (NEE-sampled) ──────────────────────────────
    // No analytic light here — illumination comes purely from a glowing torus
    // that the renderer samples explicitly via emissive-triangle NEE. Cyan to make
    // the colour bleed obvious on the matte receivers.
    auto neonMat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color::black).emissive(Color(0.1f, 0.95f, 1.0f)).emissiveIntensity(22.0f).roughness(1.0f));
    auto neon = Mesh::create(TorusGeometry::create(0.55f, 0.05f, 16, 64), neonMat);
    neon->rotation.x = math::PI / 2.f;
    neon->position.set(kSectionXs[4], 2.6f, 0.5f);
    scene.add(neon);

    // ── AmbientLight (toggleable fill) ──────────────────────────────────────
    auto ambient = AmbientLight::create(Color(1.0f, 1.0f, 1.0f), 0.0f);
    scene.add(ambient);

    // ── Camera + controls ───────────────────────────────────────────────────
    PerspectiveCamera camera(38.f, canvas.aspect(), 0.1f, 100.f);
    camera.position.set(0.f, 3.6f, 11.f);
    OrbitControls controls{camera, canvas};
    controls.target.set(0.f, 1.f, 0.f);
    controls.update();

    // ── UI ──────────────────────────────────────────────────────────────────
    bool dirOn = true, pointOn = true, spotOn = true, rectOn = true, neonOn = true;
    float dirIntensity = dirLight->intensity;
    float pointIntensity = pointLight->intensity;
    float spotIntensity = spotLight->intensity;
    float rectIntensity = rectLight->intensity;
    float neonIntensity = neonMat->emissiveIntensity;
    float ambIntensity = 0.0f;

    // ── Shadow softness ─────────────────────────────────────────────────────
    // Point/Spot source radius (world units): a non-zero radius disc-samples
    // the shadow ray toward the light, giving sharp contact shadows that
    // widen into a penumbra with occluder distance. 0 = hard 1-ray shadow.
    // The directional light's disc size (sun angular radius) lives in the
    // shared settings panel. (RectArea + emissive are already area-sampled,
    // hence inherently soft.)
    float localRadius = 0.12f;
    pointLight->radius = localRadius;
    spotLight->radius = localRadius;

    // Generic renderer settings (sun softness, ReSTIR, ...) come from the
    // shared panel below the per-light widgets.
    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Vulkan Deferred - Lights");
    panel.label("Five sections, each lit by a different light type:"
                " directional, point, spot, rect-area, emissive mesh.");
    panel.separator();

    // A light's switch, with its intensity on the same row.
    const auto light = [&](const std::string& name, bool& on, float& intensity, float max,
                           std::function<void(bool)> toggled, std::function<void(float)> changed) {
        auto slider = std::make_shared<ui::Slider>(0.f, max, intensity);
        slider->bind(intensity);
        slider->onChange(std::move(changed));
        auto& row = panel.row("", slider);
        auto toggle = std::make_shared<ui::Checkbox>(name, on);
        toggle->bind(on);
        toggle->onChange(std::move(toggled));
        toggle->addClass("ui-name");
        row.insert(0, toggle);
    };

    light("Directional (sun)", dirOn, dirIntensity, 8.f,
          [&](bool) { dirLight->intensity = dirOn ? dirIntensity : 0.f; },
          [&](float) { if (dirOn) dirLight->intensity = dirIntensity; });

    light("Point", pointOn, pointIntensity, 60.f,
          [&](bool) { pointLight->intensity = pointOn ? pointIntensity : 0.f; },
          [&](float) { if (pointOn) pointLight->intensity = pointIntensity; });

    light("Spot", spotOn, spotIntensity, 80.f,
          [&](bool) { spotLight->intensity = spotOn ? spotIntensity : 0.f; },
          [&](float) { if (spotOn) spotLight->intensity = spotIntensity; });

    light("Rect area", rectOn, rectIntensity, 30.f,
          [&](bool) {
              rectLight->intensity = rectOn ? rectIntensity : 0.f;
              rectPanel->visible = rectOn;// hide emissive panel so NEE can't sample it
          },
          [&](float) { if (rectOn) rectLight->intensity = rectIntensity; });

    // Emissive torus is the only light here — toggling intensity to 0 alone
    // doesn't bump the material version, so the GPU MaterialDesc keeps the
    // old emissive and the torus still glows. Hide the mesh instead.
    light("Emissive mesh", neonOn, neonIntensity, 60.f,
          [&](bool) { neon->visible = neonOn; },
          [&](float) {
              if (!neonOn) return;
              neonMat->emissiveIntensity = neonIntensity;
              neonMat->needsUpdate();// version bump so the renderer picks up the new value
          });

    panel.separator();
    panel.slider("Ambient fill", ambIntensity, 0.0f, 1.0f).onChange([&](float) {
        ambient->intensity = ambIntensity;
    });

    panel.separator();
    panel.label("Shadow softness").addClass("muted");
    // Point (section 2) + Spot (section 3): source radius in world units.
    // 0 = hard, larger = wider penumbra. RectArea/emissive are already soft.
    auto radius = std::make_shared<ui::Slider>(0.0f, 1.0f, localRadius);
    radius->bind(localRadius);
    radius->onChange([&](float) {
        pointLight->radius = localRadius;
        spotLight->radius = localRadius;
    });
    panel.row("Point/Spot radius", radius)
            .setTooltip("Physical source size of the point/spot light. "
                        "The shadow ray is disc-sampled toward it, so "
                        "shadows keep a sharp contact and soften with "
                        "distance. 0 = single hard shadow ray.");

    panel.separator();
    panel.label("Drag = orbit, scroll = zoom").addClass("muted");
    panel.body().add<ui::RendererSettings>(renderer, scene);

    canvas.onWindowResize([&](const WindowSize& ns) {
        renderer.setSize(ns);
        camera.aspect = canvas.aspect();
        camera.updateProjectionMatrix();
    });

    canvas.animate([&] {
        controls.update();
        renderer.render(scene, camera);
        ui.render(renderer);
    });

    return 0;
}
