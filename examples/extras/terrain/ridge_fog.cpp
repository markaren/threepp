// Valley fog with a noise-displaced top, on either renderer.
//
// A procedural ridged valley under a low sun, filled with a layer of fog
// (Scene::heightFog) whose top is displaced by a drifting 3D noise
// (HeightFog::topNoise), so the fog line climbs and falls along the slopes. The
// ridges shadow the fog: VulkanRenderer traces the sun through it, GLRenderer
// has a GodRaysPass for that, which goes through the sun's shadow map.
//
//   ridge_fog [--gl | --vulkan] [--shot name.png] [--frames N] [--time seconds]
//             [--top-noise metres] [--top-scale metres] [--density sigma]
//             [--base y] [--falloff metres] [--no-shafts] [--cam x,y,z] [--look x,y,z]
//
// --time pins the renderer clock, so two captures at the same time are the same
// fog field and two at different times show its motion.

#include "capture_util.hpp"
#include "renderer_factory.hpp"
#include "uniform_environment.hpp"

#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/postprocessing/postprocessing.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    float hash2(int x, int z) {
        auto h = static_cast<unsigned int>(x) * 374761393u + static_cast<unsigned int>(z) * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        return static_cast<float>((h ^ (h >> 16)) & 0xffffffu) / static_cast<float>(0xffffff);
    }

    float valueNoise(float x, float z) {
        const float fx = std::floor(x), fz = std::floor(z);
        const int ix = static_cast<int>(fx), iz = static_cast<int>(fz);
        float tx = x - fx, tz = z - fz;
        tx = tx * tx * (3.f - 2.f * tx);
        tz = tz * tz * (3.f - 2.f * tz);
        const float a = hash2(ix, iz), b = hash2(ix + 1, iz);
        const float c = hash2(ix, iz + 1), d = hash2(ix + 1, iz + 1);
        return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * tz;
    }

    // Ridged fBm: sharp crests, rounded valleys. A broad trough along z keeps a
    // valley floor in front of the camera for the fog to pool in.
    float terrainHeight(float x, float z) {
        float sum = 0.f, amp = 1.f, freq = 1.f / 260.f, norm = 0.f;
        for (int o = 0; o < 6; ++o) {
            const float n = 1.f - std::abs(valueNoise(x * freq + 13.7f * o, z * freq - 7.1f * o) * 2.f - 1.f);
            sum += n * n * amp;
            norm += amp;
            amp *= 0.5f;
            freq *= 2.03f;
        }
        const float ridge  = sum / norm;
        const float trough = std::clamp(std::abs(x) / 320.f, 0.f, 1.f);
        return -20.f + 170.f * ridge * (0.25f + 0.75f * trough * trough);
    }

    std::shared_ptr<Mesh> makeTerrain() {
        constexpr int   N    = 384;
        constexpr float size = 1800.f;
        std::vector<float> pos, col;
        std::vector<unsigned int> idx;
        pos.reserve((N + 1) * (N + 1) * 3);
        col.reserve((N + 1) * (N + 1) * 3);
        for (int j = 0; j <= N; ++j) {
            for (int i = 0; i <= N; ++i) {
                const float x = (static_cast<float>(i) / N - 0.5f) * size;
                const float z = (static_cast<float>(j) / N - 0.5f) * size;
                const float y = terrainHeight(x, z);
                pos.insert(pos.end(), {x, y, z});
                const float t = std::clamp((y + 20.f) / 150.f, 0.f, 1.f);
                Color c(0.10f, 0.17f, 0.08f);
                c.lerp(Color(0.30f, 0.28f, 0.25f), std::clamp((t - 0.35f) / 0.4f, 0.f, 1.f));
                col.insert(col.end(), {c.r, c.g, c.b});
            }
        }
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < N; ++i) {
                const auto a = static_cast<unsigned int>(j * (N + 1) + i);
                const auto b = a + 1;
                const auto c = a + (N + 1);
                const auto d = c + 1;
                idx.insert(idx.end(), {a, c, b, b, c, d});
            }
        }
        auto geo = BufferGeometry::create();
        geo->setIndex(idx);
        geo->setAttribute("position", FloatBufferAttribute::create(pos, 3));
        geo->setAttribute("color", FloatBufferAttribute::create(col, 3));
        geo->computeVertexNormals();
        auto mat = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                        .roughness(0.95f)
                                                        .metalness(0.f)
                                                        .vertexColors(true));
        auto mesh = Mesh::create(geo, mat);
        mesh->castShadow = mesh->receiveShadow = true;
        return mesh;
    }

}// namespace

int main(int argc, char** argv) {

    const auto args = capture::parseArgs(argc, argv);
    std::string shotPath;
    double pinnedTime = -1.0;
    std::optional<GraphicsAPI> api;
    bool shafts = true;
    HeightFog hf;
    // The displacement is kept below the falloff: the noise then modulates a
    // soft gradient. Several falloffs of displacement make the layer nearly
    // binary, and since the noise is read at the surface point the fog then
    // looks painted on the terrain.
    hf.density       = 0.025f;
    hf.baseY         = 12.f;
    hf.falloff       = 11.f;
    hf.noiseAmount   = 0.f;
    hf.topNoise      = 9.f;
    hf.topNoiseScale = 200.f;
    hf.topNoiseSpeed = 4.f;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--shot") && i + 1 < argc) shotPath = argv[++i];
        else if (!std::strcmp(argv[i], "--gl")) api = GraphicsAPI::OpenGL;
        else if (!std::strcmp(argv[i], "--vulkan")) api = GraphicsAPI::Vulkan;
        else if (!std::strcmp(argv[i], "--no-shafts")) shafts = false;
        else if (!std::strcmp(argv[i], "--time") && i + 1 < argc) pinnedTime = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--top-noise") && i + 1 < argc) hf.topNoise = static_cast<float>(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--top-scale") && i + 1 < argc) hf.topNoiseScale = static_cast<float>(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--density") && i + 1 < argc) hf.density = static_cast<float>(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--base") && i + 1 < argc) hf.baseY = static_cast<float>(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--falloff") && i + 1 < argc) hf.falloff = static_cast<float>(std::atof(argv[++i]));
    }
    const int shotFrames = args.frames.value_or(90);
    int shotFrame = 0;

    Canvas canvas("Ridge fog", {{"vsync", false}, {"headless", !shotPath.empty()}});
    auto renderer = createRenderer(canvas, api);
    auto* gl = dynamic_cast<GLRenderer*>(renderer.get());
    renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 0.75f;
    renderer->shadowMap().enabled = true;

    Scene scene;
    const Color sky(0.62f, 0.72f, 0.82f);
    scene.background = sky;
    scene.environment = uniformEnvironment(sky);// the sky lights the slopes and the fog, not only the backdrop
    // The medium's colour. Under an explicit height fog, scene.fog's density stays
    // in the medium as uniform air at every height, so it is kept far below the
    // layer's: the valley's fog is the height fog alone.
    scene.fog = FogExp2(Color(0.82f, 0.87f, 0.91f), 1e-5f);

    scene.add(makeTerrain());

    // A low sun and little fill: the slopes facing away stay dark, which is
    // what the lit fog reads against.
    auto sun = DirectionalLight::create(Color(1.0f, 0.82f, 0.62f), 3.6f);
    sun->position.set(-600.f, 150.f, -250.f);
    sun->castShadow = true;
    if (auto* box = sun->shadow->camera->as<OrthographicCamera>()) {// the whole valley: the fog past it would all be lit
        box->left = box->bottom = -1000.f;
        box->right = box->top = 1000.f;
        box->nearPlane = -1200.f;
        box->farPlane = 2200.f;
    }
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->normalBias = 1.f;
    scene.add(sun);
    scene.add(AmbientLight::create(Color(0.62f, 0.72f, 0.82f), 0.18f * math::PI));// irradiance (three.js r155+)

    scene.heightFog = hf;
    if (pinnedTime >= 0.0) renderer->setSimTime(pinnedTime);

    PerspectiveCamera camera(45.f, canvas.aspect(), 1.f, 6000.f);
    camera.position.copy(args.camPos.value_or(Vector3(-60.f, 85.f, 400.f)));
    OrbitControls controls{camera, canvas};
    controls.target.copy(args.camTarget.value_or(Vector3(0.f, 25.f, 0.f)));
    controls.update();

    std::unique_ptr<EffectComposer> composer;
    std::shared_ptr<GodRaysPass> rays;
    if (gl && shafts) {
        EffectComposer::Options options;
        options.samples = 4;
        composer = std::make_unique<EffectComposer>(*gl, options);
        composer->addPass(std::make_shared<RenderPass>(scene, camera));
        rays = std::make_shared<GodRaysPass>(scene, camera, *sun);
        rays->maxDistance = 1800.f;
        rays->anisotropy = 0.f;// as the renderers' own fog
        composer->addPass(rays);
        composer->addPass(std::make_shared<OutputPass>());
    }

    // Interactive runs only draw it: the capture path must not draw UI into its frames.
    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Ridge fog");
    panel.label("Valley fog. \"Top noise\" displaces the top of the layer with a "
                "drifting noise; at 0 the layer is flat.");
    panel.separator();
    auto& fog = panel.body().add<ui::Fields>("div");
    fog.setStyle("gap: 6px");
    fog.onChange([&] { scene.heightFog = hf; });
    fog.slider("Density", hf.density, 0.001f, 0.1f).setLogarithmic();
    fog.slider("Base Y (m)", hf.baseY, -20.f, 120.f);
    fog.slider("Falloff (m)", hf.falloff, 1.f, 80.f);
    fog.slider("Top noise (m)", hf.topNoise, 0.f, 60.f);
    fog.slider("Top noise scale (m)", hf.topNoiseScale, 20.f, 600.f);
    fog.slider("Top noise speed (m/s)", hf.topNoiseSpeed, 0.f, 30.f);
    if (rays) fog.checkbox("Ridge shadows in the fog", rays->enabled);
    panel.body().add<ui::RendererSettings>(*renderer);

    canvas.onWindowResize([&](const WindowSize& ns) {
        renderer->setSize(ns);
        if (composer) composer->setSize(ns.width(), ns.height());
        camera.aspect = canvas.aspect();
        camera.updateProjectionMatrix();
    });

    canvas.animate([&] {
        controls.update();
        if (composer) composer->render();
        else renderer->render(scene, camera);
        if (shotPath.empty()) {
            ui.render(*renderer);
        } else if (++shotFrame >= shotFrames) {
            capture::finishShot(*renderer, shotPath);
        }
    });

    return 0;
}
