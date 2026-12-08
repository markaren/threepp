// Plot and PlotOverlay: a driven mass on a spring, its motion plotted as it
// happens, beside the spring's frequency response. The drive frequency sweeps
// slowly through the resonance at 1 Hz.

#include "renderer_factory.hpp"

#include "threepp/extras/curves/CatmullRomCurve3.hpp"
#include "threepp/objects/Plot.hpp"
#include "threepp/threepp.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;

namespace {

    constexpr double kNatural = 2 * math::PI * 1.0;// [rad/s]
    constexpr double kDamping = 0.08;              // damping ratio
    constexpr double kForce = 8;                   // drive amplitude per unit mass [m/s^2]

    // Steady-state amplitude of the mass when driven at `hz`.
    double response(double hz) {
        const double w = 2 * math::PI * hz;
        return kForce / std::hypot(kNatural * kNatural - w * w, 2 * kDamping * kNatural * w);
    }

    constexpr float kRest = 2.2f;// length of the unloaded spring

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

int main() {

    Canvas canvas("Plot", {{"aa", 8}});
    auto renderer = createRenderer(canvas);

    Scene scene;
    scene.background = Color(0x2b3038);

    // Looking below the mass leaves the lower half of the window to the plots.
    PerspectiveCamera camera(45, canvas.aspect(), 0.1f, 100);
    camera.position.set(0, -3.4f, 9.5f);
    OrbitControls controls{camera, canvas};
    controls.target.set(0, -3.4f, 0);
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

    PlotOverlay plots;

    const auto motion = plots.add({.title = "Mass", .xLabel = "time [s]", .yLabel = "m", .window = 10, .legendValues = true, .width = 390},
                                  PlotOverlay::Corner::BottomLeft);
    const auto position = motion->addSeries("position");
    const auto drive = motion->addSeries("drive");

    const auto frequency = plots.add({.title = "Frequency response", .xLabel = "drive [Hz]", .yLabel = "amplitude [m]", .width = 320},
                                     PlotOverlay::Corner::BottomRight);
    const auto curve = frequency->addSeries("steady state");
    const auto now = frequency->addSeries("now");// one sample, drawn as a dot

    std::vector<double> hz, amplitude;
    for (int i = 0; i <= 200; ++i) {
        hz.push_back(0.2 + 1.8 * i / 200);
        amplitude.push_back(response(hz.back()));
    }
    curve->set(hz, amplitude);

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    constexpr double kStep = 0.002;
    double x = 0, v = 0, time = 0, phase = 0, pending = 0, nextSample = 0;

    Clock clock;
    canvas.animate([&] {
        pending += std::min(static_cast<double>(clock.getDelta()), 0.1);
        double driveHz = 1;
        while (pending >= kStep) {
            pending -= kStep;
            time += kStep;
            driveHz = 1 + 0.5 * std::sin(2 * math::PI * time / 40);
            phase += 2 * math::PI * driveHz * kStep;
            const double force = kForce * std::cos(phase);
            v += (force - kNatural * kNatural * x - 2 * kDamping * kNatural * v) * kStep;
            x += v * kStep;
            if (time >= nextSample) {
                position->add(time, x);
                drive->add(time, force / (kNatural * kNatural));// as the displacement it would hold
                nextSample += 0.02;
            }
        }
        now->clear();
        now->add(driveHz, response(driveHz));

        const float length = kRest - static_cast<float>(x) * 0.6f;// drawn at 0.6 units per metre
        spring->scale.y = length / kRest;
        mass->position.y = -length - 0.3f;

        renderer->render(scene, camera);
        plots.render(*renderer);
    });
}
