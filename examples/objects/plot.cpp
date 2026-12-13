// Live plots in an interface (threepp::ui): a driven mass on a spring, its motion
// plotted as it happens, beside the spring's frequency response. The drive sweeps
// slowly through the resonance at 1 Hz until you take hold of it.
//
// The panels are resized by the borders between them and moved by their titles, and
// the plots are as large as their panels.
//
//   plot [--api gl|vulkan] [--shot file.png]
//
// For plots in the corners of a window, without an interface, see PlotOverlay.

#include "renderer_factory.hpp"

#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr double kNatural = 2 * math::PI * 1.0;// [rad/s]
    constexpr float kRest = 2.2f;                  // length of the unloaded spring

    // What the panel sets. The mass is 1 kg.
    struct Drive {
        float force{8};      // amplitude [N]
        float hz{0.8f};
        float damping{0.08f};// ratio
        bool sweep{true};
        bool paused{false};
    };

    // Steady-state amplitude of the mass when driven at `hz`.
    double response(const Drive& drive, double hz) {
        const double w = 2 * math::PI * hz;
        return drive.force / std::hypot(kNatural * kNatural - w * w, 2 * drive.damping * kNatural * w);
    }

    // A coil hanging from the origin, kRest long.
    std::shared_ptr<Mesh> makeSpring() {
        std::vector<Vector3> points;
        constexpr int turns = 10, perTurn = 24;
        for (int i = 0; i <= turns * perTurn; ++i) {
            const float a = math::TWO_PI * static_cast<float>(i) / perTurn;
            const float t = static_cast<float>(i) / (turns * perTurn);
            points.emplace_back(0.28f * std::cos(a), -kRest * t, 0.28f * std::sin(a));
        }
        const auto geometry = TubeGeometry::create(std::make_shared<CatmullRomCurve3>(points), turns * perTurn, 0.035f, 8);
        return Mesh::create(geometry, MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0xcbd5e1)));
    }

}// namespace

int main(int argc, char** argv) {

    std::string shot;
    std::optional<GraphicsAPI> api;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shot") shot = argv[++i];
        else if (a == "--api") api = std::string(argv[++i]) == "vulkan" ? GraphicsAPI::Vulkan : GraphicsAPI::OpenGL;
    }

    Canvas canvas(Canvas::Parameters().title("Plot").size({1280, 800}).antialiasing(8).vsync(false).headless(!shot.empty()));
    auto renderer = createRenderer(canvas, api);

    Scene scene;
    scene.background = Color(0x2b3038);

    PerspectiveCamera camera(45, canvas.aspect(), 0.1f, 100);
    camera.position.set(0, -2, 7);
    OrbitControls controls{camera, canvas};
    controls.target.set(0, -2, 0);
    controls.update();

    scene.add(HemisphereLight::create(0xffffff, 0x404040, 1.5f));
    auto sun = DirectionalLight::create(0xffffff, 1.5f);
    sun->position.set(3, 5, 4);
    scene.add(sun);

    auto ceiling = Mesh::create(BoxGeometry::create(2, 0.12f, 1), MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0x64748b)));
    ceiling->position.y = 0.06f;
    scene.add(ceiling);
    auto spring = makeSpring();
    scene.add(spring);
    auto mass = Mesh::create(BoxGeometry::create(1, 0.6f, 1), MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0xe76624)));
    scene.add(mass);

    // ---- The interface ----

    Drive drive;
    double x = 0, v = 0, time = 0, phase = 0, pending = 0, nextSample = 0;

    ui::Document ui(canvas);
    auto& dock = ui.add<ui::Dock>();
    using Side = ui::Dock::Side;
    dock.setSideSize(Side::Bottom, 290);

    auto& motion = dock.addPanel("Mass", Side::Bottom).plot({.xLabel = "time [s]", .yLabel = "m", .window = 10, .legendValues = true});
    motion.setStyle("flex: 1");
    const auto position = motion.addSeries("position");
    const auto wanted = motion.addSeries("drive");

    auto& frequency = dock.addPanel("Frequency response", Side::Bottom).plot({.xLabel = "drive [Hz]", .yLabel = "amplitude [m]"});
    frequency.setStyle("flex: 1");
    const auto curve = frequency.addSeries("steady state");
    const auto now = frequency.addSeries("now");// one sample, drawn as a dot

    const auto drawCurve = [&] {
        std::vector<double> hz, amplitude;
        for (int i = 0; i <= 200; ++i) {
            hz.push_back(0.2 + 1.8 * i / 200);
            amplitude.push_back(response(drive, hz.back()));
        }
        curve->set(hz, amplitude);
    };
    drawCurve();

    auto& panel = dock.addPanel("Spring", Side::Right);
    panel.checkbox("Sweep", drive.sweep);
    // Taking hold of the frequency ends the sweep.
    panel.slider("Drive [Hz]", drive.hz, 0.2f, 2.f, 0.01f).onChange([&](float) { drive.sweep = false; });
    panel.slider("Force [N]", drive.force, 0.f, 12.f, 0.1f).onChange([&](float) { drawCurve(); });
    panel.slider("Damping", drive.damping, 0.05f, 0.5f, 0.01f).onChange([&](float) { drawCurve(); });
    auto& buttons = panel.body().add<ui::Element>();
    buttons.setStyle("display: flex; gap: 8px; margin-top: 8px");
    auto& run = buttons.add<ui::Button>("Pause", [&] { drive.paused = !drive.paused; });
    run.addClass("primary").setStyle("flex: 1");
    // Time starts over, and with it the plot: a sample before the last one does that.
    buttons.add<ui::Button>("Restart", [&] { x = v = time = phase = nextSample = 0; }).setStyle("flex: 1");

    // The interface is as large as what the renderer draws.
    canvas.onWindowResize([&](WindowSize size) { renderer->setSize(size); });

    // ---- Every frame ----

    constexpr double kStep = 0.002;
    double direction = 1;

    const auto frame = [&](float dt) {
        if (!drive.paused) pending += std::min(static_cast<double>(dt), 0.1);
        while (pending >= kStep) {
            pending -= kStep;
            time += kStep;
            if (drive.sweep) {
                if (drive.hz > 1.5f) direction = -1;
                else if (drive.hz < 0.5f) direction = 1;
                drive.hz += static_cast<float>(direction * 0.05 * kStep);
            }
            phase += 2 * math::PI * drive.hz * kStep;
            const double force = drive.force * std::cos(phase);
            v += (force - kNatural * kNatural * x - 2 * drive.damping * kNatural * v) * kStep;
            x += v * kStep;
            if (time >= nextSample) {
                position->add(time, x);
                wanted->add(time, force / (kNatural * kNatural));// as the displacement it would hold
                nextSample += 0.02;
            }
        }
        now->clear();
        now->add(drive.hz, response(drive, drive.hz));

        const float length = kRest - static_cast<float>(x) * 0.6f;// drawn at 0.6 units per metre
        spring->scale.y = length / kRest;
        mass->position.y = -length - 0.3f;

        run.setText(drive.paused ? "Run" : "Pause");

        // The picture is centred in what the panels leave it.
        const auto window = dock.center().bounds();
        const auto all = ui.size();
        if (window.w > 0.f && window.h > 0.f) {
            camera.aspect = window.w / window.h;
            camera.setViewOffset(window.w, window.h, -window.x, -window.y, all.w, all.h);
        }
        renderer->render(scene, camera);
        ui.render(*renderer, dt);
    };

    if (!shot.empty()) {
        constexpr int kFrames = 12 * 60;
        for (int i = 0; i < kFrames; ++i) {
            canvas.animateOnce([&] {
                frame(1.f / 60.f);
                if (i == kFrames - 1) renderer->writeFramebuffer(shot);
            });
        }
        std::cout << "wrote " << shot << std::endl;
        return 0;
    }

    Clock clock;
    canvas.animate([&] { frame(clock.getDelta()); });
}
