// An operator's screen for a robot, made with threepp::ui: one frame with the
// 3D picture as a window in it, sliders bound to the joints, a live plot, tags
// that follow the arm, and a control panel that stands in the scene and is
// pressed with the mouse.
//
// The panels are resized by the borders between them and moved by their titles: to
// another side, or out into the open.
//
//   ui_robot [--api gl|vulkan] [--shot file.png [--frames n] [--size 1600x900] [--light]]

#include "renderer_factory.hpp"

#include <threepp/loaders/URDFLoader.hpp>
#include <threepp/threepp.hpp>
#include <threepp/ui/ui.hpp>

#include <array>
#include <cmath>
#include <iostream>

using namespace threepp;

namespace {

    const char* kStyle = R"css(
        .bar { display: flex; align-items: center; gap: 12px; padding: 0 14px; background: var(--background); flex-shrink: 0 }
        .top { height: 46px; border-bottom: 1px solid var(--line) }
        .bottom { height: 46px; border-top: 1px solid var(--line) }
        .push { margin-left: auto }

        .state { display: flex; align-items: center; gap: 7px }
        .state > .dot { width: 8px; height: 8px; border-radius: 4px; background: var(--ok); transition: 200ms }
        .state.paused > .dot { background: var(--warning) }
        .state.stopped > .dot { background: var(--danger) }

        .readout { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2px 10px }
        .readout > .number { font-size: 22px; line-height: 1.2 }
        .fills { flex: 1 }

        .tag { display: flex; align-items: center; justify-content: center; width: 24px; height: 18px; border-radius: 9px; font-size: 11px;
               background: rgba(16, 18, 22, 0.72); color: #dfe4ea }
        .tip { display: flex; gap: 8px; padding: 5px 10px; border-radius: 4px; background: var(--accent); color: white;
               white-space: nowrap; translate: 0 -38px; box-shadow: 0 3px 10px var(--shadow) }
    )css";

    const char* kPendant = R"css(
        :root { --surface: #14171b; font-size: 15px }
        root { padding: 18px; gap: 12px }
        .name { font-size: 22px; font-weight: bold }
        .stop { background: #c8322b; color: white; font-size: 24px; font-weight: bold; min-height: 74px; border-radius: 10px }
        .stop:hover { background: #dd433b }
        .stop:active { background: #9f241e }
        .go { background: #2e9c5a; color: white; min-height: 46px; font-size: 17px }
        .go:hover { background: #38b469 }
    )css";

    // In the colour of the text around them.
    const char* kPlay = R"(<svg viewBox="0 0 14 14"><path d="M3 1.2v11.6L12.6 7z"/></svg>)";
    const char* kPause = R"(<svg viewBox="0 0 14 14"><path d="M3 2h3v10H3zM8 2h3v10H8z"/></svg>)";
    const char* kHome = R"(<svg viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round">
        <path d="M1 7l6-5.5L13 7M3 5.5v7h8v-7"/></svg>)";

    enum class State { Running,
                       Paused,
                       Stopped };

    // Where the arm goes, joint by joint in degrees, round and round.
    const std::array<std::array<float, 7>, 5> kProgram{{
            {0, 20, 0, -80, 0, 60, 0},
            {50, 45, 10, -70, -20, 70, 40},
            {75, 25, 0, -100, 10, 40, 90},
            {-40, 35, -15, -85, 25, 65, -30},
            {-70, 50, 0, -60, 0, 75, 0},
    }};
    constexpr float kLeg = 2.6f;// seconds

    float poseAt(float time, size_t joint) {
        const float leg = time / kLeg;
        const auto from = static_cast<size_t>(leg) % kProgram.size();
        const float t = leg - std::floor(leg);
        const float ease = t * t * t * (t * (t * 6.f - 15.f) + 10.f);
        return kProgram[from][joint] + (kProgram[(from + 1) % kProgram.size()][joint] - kProgram[from][joint]) * ease;
    }

}// namespace

int main(int argc, char** argv) {

    std::string shot;
    std::optional<GraphicsAPI> api;
    int frames = 90;
    WindowSize size{1600, 900};
    bool light = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shot" && i + 1 < argc) shot = argv[++i];
        else if (a == "--frames" && i + 1 < argc) frames = std::atoi(argv[++i]);
        else if (a == "--api" && i + 1 < argc) api = std::string(argv[++i]) == "vulkan" ? GraphicsAPI::Vulkan : GraphicsAPI::OpenGL;
        else if (a == "--size" && i + 1 < argc) {
            int w = 0, h = 0;
            if (std::sscanf(argv[++i], "%dx%d", &w, &h) == 2) size = {w, h};
        } else if (a == "--light") light = true;
    }

    Canvas canvas(Canvas::Parameters().title("Robot cell").size(size).antialiasing(4).vsync(false).headless(!shot.empty()));
    auto renderer = createRenderer(canvas, api);
    renderer->shadowMap().enabled = true;
    renderer->toneMapping = ToneMapping::ACESFilmic;

    // ---- The cell ----

    auto scene = Scene::create();
    auto camera = PerspectiveCamera::create(38, canvas.aspect(), 0.05f, 60);
    camera->position.set(2.1f, 1.35f, 2.3f);
    OrbitControls controls(*camera, canvas);
    controls.target.set(0, 0.62f, 0);
    controls.maxPolarAngle = math::PI * 0.49f;
    controls.update();

    auto sky = HemisphereLight::create(0xdfe8f2, 0x5a554e, 1.1f);
    scene->add(sky);
    auto sun = DirectionalLight::create(0xfff2e0, 2.6f);
    sun->position.set(2.2f, 4.f, 2.4f);
    sun->castShadow = true;
    sun->shadow->mapSize.set(2048, 2048);
    if (auto* shadowCamera = sun->shadow->camera->as<OrthographicCamera>()) {
        shadowCamera->left = shadowCamera->bottom = -2.f;
        shadowCamera->right = shadowCamera->top = 2.f;
        shadowCamera->updateProjectionMatrix();
    }
    sun->shadow->normalBias = 0.02f;
    scene->add(sun);

    auto floorMaterial = MeshStandardMaterial::create({{"color", Color(0x8d9297)}, {"roughness", 0.85f}});
    auto floor = Mesh::create(CircleGeometry::create(80, 64), floorMaterial);
    floor->rotateX(-math::PI / 2);
    floor->receiveShadow = true;
    scene->add(floor);
    auto plinth = Mesh::create(CylinderGeometry::create(0.24f, 0.27f, 0.1f, 64), MeshStandardMaterial::create({{"color", Color(0x3a3f45)}, {"roughness", 0.6f}}));
    plinth->position.y = 0.05f;
    plinth->castShadow = plinth->receiveShadow = true;
    scene->add(plinth);

    URDFLoader loader;
    auto robot = loader.load(std::filesystem::path(DATA_FOLDER) / "urdf" / "lbr_iiwa_14_r820.urdf");
    if (!robot) {
        std::cerr << "the robot's description is not there" << std::endl;
        return 1;
    }
    robot->showColliders(false);
    robot->rotation.x = -math::PI / 2;
    robot->position.y = 0.1f;
    auto paint = MeshStandardMaterial::create({{"color", Color(0xe2702a)}, {"roughness", 0.42f}});
    robot->traverseType<Mesh>([&](Mesh& m) {
        m.castShadow = m.receiveShadow = true;
        m.setMaterial(paint);
    });
    scene->add(robot);

    // The control panel on its stand, which is an interface of its own.
    State state = State::Running;
    ui::Surface pendant(320, 240, 2.5f);
    pendant.setBackground(*ui::Rgba::parse("#14171b"));
    auto& screen = pendant.ui();
    screen.addStyleSheet(kPendant);
    screen.add<ui::Label>("Cell 4").addClass("name");
    screen.add<ui::Label>([&] { return state == State::Running ? "Program running" : state == State::Paused ? "Paused"
                                                                                                           : "Stopped by the operator"; })
            .addClass("muted");
    auto& stop = screen.add<ui::Button>("STOP", [&] { state = State::Stopped; });
    stop.addClass("stop");
    auto& go = screen.add<ui::Button>("Start", [&] { state = State::Running; });
    go.addClass("go");

    auto stand = Group::create();
    auto steel = MeshStandardMaterial::create({{"color", Color(0x2b2f34)}, {"roughness", 0.5f}, {"metalness", 0.3f}});
    auto post = Mesh::create(BoxGeometry::create(0.05f, 0.86f, 0.05f), steel);
    post->position.y = 0.43f;
    auto foot = Mesh::create(BoxGeometry::create(0.34f, 0.02f, 0.28f), steel);
    foot->position.y = 0.01f;
    auto head = Group::create();
    head->position.y = 0.95f;
    head->rotation.x = -0.35f;
    auto housing = Mesh::create(BoxGeometry::create(0.46f, 0.36f, 0.04f), steel);
    pendant.mesh()->scale.setScalar(0.42f);
    pendant.mesh()->position.z = 0.0215f;
    head->add(housing);
    head->add(pendant.mesh());
    for (auto* m : {post.get(), foot.get(), housing.get()}) m->castShadow = m->receiveShadow = true;
    stand->add(post);
    stand->add(foot);
    stand->add(head);
    stand->position.set(-0.35f, 0, 0.95f);
    stand->rotation.y = 0.95f;
    scene->add(stand);
    pendant.usePointer(canvas, *camera, {robot.get()});

    // ---- The screen round it ----

    ui::Document ui(canvas);
    ui.addStyleSheet(kStyle);
    if (light) ui.addStyleSheet(ui::lightTheme());

    float clock = 0.f, speed = 1.f;
    std::vector<float> joints(robot->numDOF(), 0.f);
    Vector3 tool;
    std::optional<Vector3> toolBefore;
    float toolSpeed = 0.f, sinceSample = 0.f;
    double elapsed = 0;
    bool tags = true;
    Color arm = paint->color;

    auto& top = ui.add<ui::Element>();
    top.addClass("bar top");
    top.add<ui::Label>("LBR iiwa 14 R820").setStyle("font-weight: bold");
    top.add<ui::Label>("7 axes, 14 kg, reach 820 mm").addClass("muted");
    auto& status = top.add<ui::Element>();
    status.addClass("state push");
    status.add<ui::Element>().addClass("dot");
    status.add<ui::Label>([&] { return state == State::Running ? "Running" : state == State::Paused ? "Paused"
                                                                                                    : "Stopped"; });

    using Side = ui::Dock::Side;
    auto& dock = ui.add<ui::Dock>();
    dock.setSideSize(Side::Right, 280);

    auto& jointPanel = dock.addPanel("Joints", Side::Left);
    for (size_t i = 0; i < robot->numDOF(); ++i) {
        const auto range = robot->getJointRange(i, true);
        // Taking hold of a joint takes the arm out of its program.
        jointPanel.slider("Axis " + std::to_string(i + 1), joints[i], range.min, range.max, 0.1f).onChange([&](float) {
            if (state == State::Running) state = State::Paused;
        });
    }

    auto& programPanel = dock.addPanel("Program", Side::Left);
    programPanel.slider("Speed", speed, 0.1f, 2.f, 0.05f);
    auto& buttons = programPanel.body().add<ui::Element>();
    buttons.setStyle("display: flex; gap: 8px; margin-top: 8px");
    const auto play = ui::Svg::parse(kPlay), pause = ui::Svg::parse(kPause);
    auto& run = buttons.add<ui::Button>("", [&] { state = state == State::Running ? State::Paused : State::Running; });
    run.addClass("primary").setStyle("flex: 1");
    auto& runIcon = run.add<ui::ImageView>(pause);
    auto& runText = run.add<ui::Label>("Pause");
    auto& home = buttons.add<ui::Button>("", [&] {
        state = State::Paused;
        std::ranges::fill(joints, 0.f);
    });
    home.setStyle("flex: 1").setTooltip("Every axis to zero");
    home.add<ui::ImageView>(ui::Svg::parse(kHome));
    home.add<ui::Label>("Home");

    auto& toolPanel = dock.addPanel("Tool centre point, mm", Side::Right);
    auto& readout = toolPanel.body().add<ui::Element>();
    readout.addClass("readout");
    for (const char* axis : {"X", "Y", "Z"}) readout.add<ui::Label>(axis).addClass("muted");
    for (int i = 0; i < 3; ++i) {
        // The robot's own axes: z is up.
        readout.add<ui::Label>([&, i] { return ui::format((i == 0 ? tool.x : i == 1 ? -tool.z : tool.y) * 1000.f, 0); }).addClass("number");
    }
    toolPanel.value("Speed, mm/s", [&] { return ui::format(toolSpeed * 1000.f, 0); });
    auto& trend = toolPanel.sparkline("");
    trend.setRange(0.f, 1400.f);
    trend.setStyle("height: 40px");

    auto& viewPanel = dock.addPanel("View", Side::Right);
    viewPanel.color("Arm", arm);
    viewPanel.slider("Sun", sun->intensity, 0.f, 6.f);
    viewPanel.checkbox("Axis tags", tags);
    viewPanel.select("Theme", light ? 1 : 0, {"Dark", "Light"}, [&](int i) {
        ui.clearStyleSheets();
        ui.addStyleSheet(kStyle);
        if (i == 1) ui.addStyleSheet(ui::lightTheme());
    });

    // threepp's own Plot, as large as its panel.
    auto& plotPanel = dock.addPanel("Joint angles", Side::Bottom);
    auto& plot = plotPanel.plot({.xLabel = "time [s]", .yLabel = "angle [deg]", .window = 12});
    plot.addClass("fills");
    std::vector<std::shared_ptr<ui::Plot::Series>> angles;
    for (size_t i = 0; i < robot->numDOF(); ++i) angles.push_back(plot.addSeries("A" + std::to_string(i + 1)));

    auto& bottom = ui.add<ui::Element>();
    bottom.addClass("bar bottom");
    const float total = kLeg * static_cast<float>(kProgram.size());
    bottom.add<ui::Label>("Pick and place").setStyle("white-space: nowrap");
    auto& timeline = bottom.add<ui::Slider>(0.f, total, 0.f);
    timeline.bind(clock).setStyle("flex: 1");
    bottom.add<ui::Label>([&] { return ui::format(clock, 1) + " / " + ui::format(total, 1) + " s"; }).setStyle("width: 84px; text-align: right; white-space: nowrap");

    // Tags on the arm. Every joint's link is an object of the scene.
    std::vector<ui::Element*> marks;
    const auto info = robot->getArticulatedJointInfo();
    for (size_t i = 0; i < info.size(); i += 2) {// the axes between share a place with these
        auto link = robot->getObjectByName(info[i].child);
        if (!link) continue;
        auto& mark = ui.add<ui::Label>("A" + std::to_string(i + 1));
        mark.addClass("tag");
        ui.anchor(mark, link->shared_from_this(), *camera);
        marks.push_back(&mark);
    }
    auto& tip = ui.add<ui::Element>();
    tip.addClass("tip");
    tip.add<ui::Label>("TCP");
    tip.add<ui::Label>([&] { return ui::format(tool.y * 1000.f, 0) + " mm up"; });
    ui.anchor(tip, [&]() -> std::optional<Vector3> { return tool; }, *camera);

    // ---- Every frame ----

    const auto frame = [&](float dt) {

        if (state == State::Running) {
            clock = std::fmod(clock + dt * speed, total);
            for (size_t i = 0; i < joints.size(); ++i) joints[i] = poseAt(clock, i);
        }
        for (size_t i = 0; i < joints.size(); ++i) robot->setJointValue(i, joints[i], true);
        robot->updateMatrixWorld(true);
        tool.setFromMatrixPosition(robot->getEndEffectorTransform());
        // Sixty times a second, however many frames there are.
        sinceSample += dt;
        elapsed += dt;
        if (sinceSample > 0.99f / 60.f) {
            toolSpeed = toolBefore ? tool.distanceTo(*toolBefore) / sinceSample : 0.f;
            toolBefore = tool;
            trend.push(toolSpeed * 1000.f);
            for (size_t i = 0; i < angles.size(); ++i) angles[i]->add(elapsed, joints[i]);
            sinceSample = 0.f;
        }

        if (!paint->color.equals(arm)) {
            paint->color.copy(arm);
            paint->needsUpdate();
        }
        status.setClass("paused", state == State::Paused);
        status.setClass("stopped", state == State::Stopped);
        runIcon.setSvg(state == State::Running ? pause : play);
        runText.setText(state == State::Running ? "Pause" : "Run");
        for (auto* m : marks) m->setVisible(tags);
        pendant.update(dt);

        // The picture is centred in what the panels leave it.
        const auto window = dock.center().bounds();
        const auto all = ui.size();
        if (window.w > 0.f && window.h > 0.f) {
            camera->aspect = window.w / window.h;
            camera->setViewOffset(window.w, window.h, -window.x, -window.y, all.w, all.h);
        }
        renderer->render(*scene, *camera);
        ui.render(*renderer, dt);
    };

    scene->background = Color(0x9aa3ab);

    // The interface is as large as what the renderer draws.
    canvas.onWindowResize([&](WindowSize size) { renderer->setSize(size); });

    if (!shot.empty()) {
        for (int i = 0; i < frames; ++i) {
            canvas.animateOnce([&] {
                frame(1.f / 60.f);
                if (i == frames - 1) {
                    renderer->writeFramebuffer(shot);
                    std::cout << "wrote " << shot << std::endl;
                }
            });
        }
        return 0;
    }

    Clock time;
    canvas.animate([&] { frame(time.getDelta()); });
}
