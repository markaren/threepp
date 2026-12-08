// MotorControl: PID position control of a simulated DC motor.
//
// The slider sets a target angle and the PID sets the motor voltage from the
// error between target and shaft:
//
//   u = kp * e  +  ki * integral(e dt)  +  kd * de/dt
//
// The dial shows the shaft, the target (blue marker) and the error between
// them (orange band). The upper chart plots target and shaft over the last ten
// seconds, the lower one the three terms and their sum, the voltage the motor
// gets (clamped to its 12 V supply). Things to try: ki = kd = 0 (P only), kd up
// to damp the overshoot, a load torque to see P alone leave an offset and the
// integral term remove it, a large kp to drive the voltage into its limit.
//
// The simulation runs at a fixed 1 kHz, apart from the frame rate. Steps the
// length of a frame would make the motion depend on it, and one slow frame
// (the first one, which also builds the window, the UI and the pipelines) would
// be a single long, inaccurate step that throws the shaft forward.

#include "DCMotor.hpp"
#include "renderer_factory.hpp"
#include "utility/Regulator.hpp"

#include "threepp/extras/imgui/RendererSettings.hpp"
#include "threepp/objects/Plot.hpp"
#include "threepp/objects/TextSprite.hpp"
#include "threepp/threepp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr double kRadToDeg = 180.0 / math::PI;
    constexpr double kDegToRad = math::PI / 180.0;

    // The degree sign in UTF-8, spelled as bytes: MSVC builds of this example
    // do not read the source as UTF-8.
    const std::string kDeg = "\xC2\xB0";

    // Palette. The error band and the P trace share a colour: P is kp times
    // that error.
    constexpr int kInk = 0x1e293b;   // shaft, measured trace, total voltage, text
    constexpr int kMuted = 0x64748b; // ticks and axis labels
    constexpr int kFace = 0xf1f5f9;  // dial face
    constexpr int kGrid = 0xe2e8f0;  // dial track
    constexpr int kTarget = 0x2563eb;// target
    constexpr int kP = 0xf97316;     // error, P term
    constexpr int kI = 0x16a34a;     // I term
    constexpr int kD = 0x9333ea;     // D term
    constexpr int kShaft = 0x94a3b8; // the motor shaft in the hub

    std::string format(const char* fmt, double value) {
        char buf[32];
        std::snprintf(buf, sizeof buf, fmt, value);
        return buf;
    }

    // Everything here is flat and lies in z = 0, so renderOrder alone decides
    // what covers what, the same on both backends. Double sided, so no shape
    // depends on its winding to be seen.
    std::shared_ptr<Mesh> flatMesh(std::shared_ptr<BufferGeometry> geometry, int color, int order) {
        auto material = MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(color));
        material->side = Side::Double;
        auto mesh = Mesh::create(std::move(geometry), material);
        mesh->renderOrder = order;
        return mesh;
    }

    std::shared_ptr<TextSprite> makeLabel(const Font& font, float height, int color,
                                          TextSprite::HorizontalAlignment h = TextSprite::HorizontalAlignment::Center) {
        // TextBox::Line: one line of the font is `height` tall whatever the
        // string, so "0°" and "180°" get the same glyph size.
        auto label = TextSprite::create(font, height, TextBox::Line);
        label->setColor(Color(color));
        label->setHorizontalAlignment(h);
        label->setVerticalAlignment(TextSprite::VerticalAlignment::Center);
        return label;
    }

    // Static flat shapes collected into one triangle list.
    class Triangles {

    public:
        void triangle(const Vector2& a, const Vector2& b, const Vector2& c) {
            for (const auto* p : {&a, &b, &c}) xyz_.insert(xyz_.end(), {p->x, p->y, 0.f});
        }

        void quad(const Vector2& a, const Vector2& b, const Vector2& c, const Vector2& d) {
            triangle(a, b, c);
            triangle(a, c, d);
        }

        // A bar `width` wide along `angle`, from radius r0 out to r1.
        void radialBar(float angle, float r0, float r1, float width) {
            const Vector2 dir(std::cos(angle), std::sin(angle));
            const Vector2 side(-dir.y * width / 2, dir.x * width / 2);
            const Vector2 a(dir.x * r0, dir.y * r0), b(dir.x * r1, dir.y * r1);
            quad({a.x - side.x, a.y - side.y}, {b.x - side.x, b.y - side.y},
                 {b.x + side.x, b.y + side.y}, {a.x + side.x, a.y + side.y});
        }

        [[nodiscard]] std::shared_ptr<BufferGeometry> geometry() const {
            auto g = BufferGeometry::create();
            g->setAttribute("position", FloatBufferAttribute::create(xyz_, 3));
            return g;
        }

    private:
        std::vector<float> xyz_;
    };

    // A mesh with a fixed vertex count and index list whose positions are
    // rewritten in place: no allocation per frame, and the renderer re-uploads
    // one buffer instead of meeting a new geometry every frame.
    class DynamicMesh {

    public:
        DynamicMesh(size_t vertices, std::vector<unsigned int> index, int color, int order) {
            auto g = BufferGeometry::create();
            position_ = FloatBufferAttribute::create(std::vector<float>(vertices * 3, 0.f), 3);
            g->setAttribute("position", position_);
            g->setIndex(std::move(index));
            mesh_ = flatMesh(g, color, order);
            mesh_->frustumCulled = false;// the bounding sphere is never recomputed
        }

        void set(size_t i, float x, float y) { position_->setXYZ(i, x, y, 0.f); }

        void commit() { position_->needsUpdate(); }

        [[nodiscard]] const std::shared_ptr<Mesh>& mesh() const { return mesh_; }

    private:
        std::shared_ptr<FloatBufferAttribute> position_;
        std::shared_ptr<Mesh> mesh_;
    };

    // A ring sector whose start and end angles change every frame.
    class ArcBand {

    public:
        ArcBand(float inner, float outer, int color, int order)
            : inner_(inner), outer_(outer), mesh_(2 * (kSegments + 1), makeIndex(), color, order) {}

        void update(float from, float to) {
            for (unsigned k = 0; k <= kSegments; ++k) {
                const float a = from + (to - from) * static_cast<float>(k) / kSegments;
                mesh_.set(2 * k, inner_ * std::cos(a), inner_ * std::sin(a));
                mesh_.set(2 * k + 1, outer_ * std::cos(a), outer_ * std::sin(a));
            }
            mesh_.commit();
        }

        [[nodiscard]] const std::shared_ptr<Mesh>& mesh() const { return mesh_.mesh(); }

    private:
        static constexpr unsigned kSegments = 96;

        float inner_, outer_;
        DynamicMesh mesh_;

        static std::vector<unsigned int> makeIndex() {
            std::vector<unsigned int> index;
            for (unsigned k = 0; k < kSegments; ++k) {
                const unsigned i0 = 2 * k, o0 = i0 + 1, i1 = i0 + 2, o1 = i0 + 3;
                index.insert(index.end(), {i0, o0, o1, i0, o1, i1});
            }
            return index;
        }
    };

    // The motor seen from the front, on a protractor: 0° to the right,
    // counter-clockwise positive, 0° to 180° marked.
    class Dial: public Object3D {

    public:
        explicit Dial(const Font& font)
            : errorBand_(kTrackInner, kTrackOuter, kP, 2) {

            add(flatMesh(CircleGeometry::create(0.9f, 96, 0, math::PI), kFace, 0));
            add(flatMesh(RingGeometry::create(kTrackInner, kTrackOuter, 128, 1, 0, math::PI), kGrid, 1));
            add(errorBand_.mesh());

            Triangles ticks;
            for (int deg = 0; deg <= 180; deg += 5) {
                const bool major = deg % 30 == 0;
                const auto a = static_cast<float>(deg * kDegToRad);
                ticks.radialBar(a, 0.69f, major ? 0.755f : 0.72f, major ? 0.008f : 0.004f);
                if (major) {
                    auto label = makeLabel(font, 0.06f, kMuted);
                    label->setText(std::to_string(deg) + kDeg);
                    label->position.set(0.82f * std::cos(a), 0.82f * std::sin(a), 0);
                    add(label);
                }
            }
            add(flatMesh(ticks.geometry(), kMuted, 3));

            Triangles marker;// points at the track from outside it
            marker.triangle({0.675f, 0.f}, {0.765f, -0.034f}, {0.765f, 0.034f});
            target_ = flatMesh(marker.geometry(), kTarget, 4);
            add(target_);

            Shape arm;// a bar with a rounded tip, along +x
            constexpr float w = 0.035f, length = 0.58f;
            arm.moveTo(0, -w).lineTo(length, -w);
            arm.absarc(length, 0, w, -math::PI / 2, math::PI / 2, false);
            arm.lineTo(0, w).lineTo(0, -w);
            shaft_ = flatMesh(ShapeGeometry::create(arm, 16), kInk, 5);
            add(shaft_);

            add(flatMesh(CircleGeometry::create(0.11f, 64), kInk, 6));
            add(flatMesh(CircleGeometry::create(0.04f, 32), kShaft, 7));

            readout_ = makeLabel(font, 0.13f, kInk);
            readout_->position.set(0, -0.19f, 0);
            add(readout_);
        }

        void update(double measured, double target) {
            shaft_->rotation.z = static_cast<float>(measured);
            target_->rotation.z = static_cast<float>(target);
            errorBand_.update(static_cast<float>(measured), static_cast<float>(target));
        }

        void setReadout(double measured) {
            readout_->setText(format("%.1f", measured * kRadToDeg) + kDeg);
        }

    private:
        static constexpr float kTrackInner = 0.62f;
        static constexpr float kTrackOuter = 0.67f;

        ArcBand errorBand_;
        std::shared_ptr<Mesh> shaft_;
        std::shared_ptr<Mesh> target_;
        std::shared_ptr<TextSprite> readout_;
    };

    // The motor and its controller, stepped at a fixed rate.
    struct Servo {
        DCMotor motor;
        PIDRegulator pid{3, 1, 0.3f};

        double target{};    // [rad]
        double loadTorque{};// [N m]
        double time{};      // [s] simulated

        Servo() {
            const auto supply = static_cast<float>(motor.params().maxVoltage);
            pid.setOutputLimits(-supply, supply);
            pid.setDerivativeFilter(0.01f);
        }

        void step(double dt) {
            const double error = target - motor.position();
            const double voltage = pid.regulate(static_cast<float>(error), static_cast<float>(dt));
            motor.update(voltage, loadTorque, dt);
            time += dt;
        }

        void reset() {
            motor.reset(0);
            pid.reset();
        }
    };

}// namespace

int main() {

    Canvas canvas("Motor control", {{"aa", 6}});
    auto renderer = createRenderer(canvas);

    Scene scene;
    scene.background = Color::white;

    // One unit is half the window height; x spans +-aspect.
    OrthographicCamera camera(-canvas.size().aspect(), canvas.size().aspect(), 1, -1);
    camera.position.z = 1;

    FontLoader fontLoader;
    const auto font = fontLoader.defaultFont();

    // Dial and charts sit to the right of the settings panel, as one group
    // kept against the window's right edge.
    auto content = Group::create();
    scene.add(content);

    auto dial = std::make_shared<Dial>(font);
    dial->position.y = 0.29f;
    dial->scale.setScalar(0.74f);
    content->add(dial);

    // The charts of the last ten seconds, below the dial. The voltage chart is
    // added first, so it takes the corner and the angle chart stacks above it.
    PlotOverlay plots;
    plots.margin = 0;// white on white: the plots' own padding is spacing enough
    const auto voltagePlot = plots.add({.xLabel = "time [s]", .yLabel = "V", .window = 10, .legendValues = true, .theme = Plot::Theme::light(), .textHeight = 13},
                                       PlotOverlay::Corner::BottomRight);
    const auto anglePlot = plots.add({.yLabel = "deg", .window = 10, .legendValues = true, .xTickLabels = false, .theme = Plot::Theme::light(), .textHeight = 13},
                                     PlotOverlay::Corner::BottomRight);

    anglePlot->setYLimits(-20, 200);
    const auto targetLine = anglePlot->addSeries("target", Color(kTarget));
    const auto measuredLine = anglePlot->addSeries("measured", Color(kInk));

    voltagePlot->setYLimits(-15, 15);
    const auto pLine = voltagePlot->addSeries("P", Color(kP));
    const auto iLine = voltagePlot->addSeries("I", Color(kI));
    const auto dLine = voltagePlot->addSeries("D", Color(kD));
    const auto uLine = voltagePlot->addSeries("u", Color(kInk));

    const auto layout = [&](const WindowSize& size) {
        const float aspect = size.aspect();
        camera.left = -aspect;
        camera.right = aspect;
        camera.updateProjectionMatrix();
        content->position.x = aspect - 1.08f;

        // The charts follow the window's height, as the dial does.
        const float unit = static_cast<float>(size.height()) / plots.scale();
        anglePlot->setSize(1.04f * unit, 0.25f * unit);
        voltagePlot->setSize(1.04f * unit, 0.285f * unit);
    };
    layout(canvas.size());

    canvas.onWindowResize([&](WindowSize size) {
        layout(size);
        renderer->setSize(size);
    });

    Servo servo;
    float targetDeg = 120;
    float loadTorque = 0;

    auto& gains = servo.pid.params();
    RendererSettingsUi ui(canvas, *renderer, [&] {
        // Narrow widgets keep the panel clear of the dial and the charts.
        ImGui::PushItemWidth(ImGui::GetFontSize() * 10);

        ImGui::SeparatorText("Setpoint");
        ImGui::SliderFloat("target", &targetDeg, 0, 180, "%.0f deg");

        ImGui::SeparatorText("PID gains");
        ImGui::SliderFloat("kp", &gains.kp, 0, 20, "%.1f V/rad");
        ImGui::SliderFloat("ki", &gains.ki, 0, 10, "%.2f V/(rad s)");
        ImGui::SliderFloat("kd", &gains.kd, 0, 2, "%.2f V s/rad");

        ImGui::SeparatorText("Disturbance");
        ImGui::SliderFloat("load", &loadTorque, -1, 1, "%.2f N m");

        ImGui::SeparatorText("Motor voltage");
        const double volts = servo.motor.voltage();
        char overlay[32];
        std::snprintf(overlay, sizeof overlay, "%+.1f V", volts);
        ImGui::ProgressBar(static_cast<float>(std::abs(volts) / servo.motor.params().maxVoltage),
                           ImVec2(ImGui::CalcItemWidth(), 0), overlay);

        if (ImGui::Button("Reset")) {
            servo.reset();
            for (const auto& plot : {anglePlot, voltagePlot}) {
                for (const auto& series : plot->series()) series->clear();
            }
        }

        ImGui::PopItemWidth();
    }, "Motor control");

    constexpr double kStep = 0.001;          // [s], the simulation's fixed step
    constexpr double kSampleInterval = 0.02;// [s] of simulated time between plotted samples
    double pending = 0;            // simulated time owed to the wall clock
    double nextSample = 0;
    int frame = 0;

    Clock clock;
    canvas.animate([&] {
        servo.target = targetDeg * kDegToRad;
        servo.loadTorque = loadTorque;

        // A frame longer than 0.1 s (start-up, a dragged window) is not caught
        // up: the motion pauses instead of jumping.
        pending += std::min(static_cast<double>(clock.getDelta()), 0.1);
        while (pending >= kStep) {
            servo.step(kStep);
            pending -= kStep;
            if (servo.time >= nextSample) {
                const auto& t = servo.pid.terms();
                targetLine->add(servo.time, servo.target * kRadToDeg);
                measuredLine->add(servo.time, servo.motor.position() * kRadToDeg);
                pLine->add(servo.time, t.p);
                iLine->add(servo.time, t.i);
                dLine->add(servo.time, t.d);
                uLine->add(servo.time, servo.motor.voltage());
                nextSample += kSampleInterval;
            }
        }

        dial->update(servo.motor.position(), servo.target);
        if (frame++ % 4 == 0) {// text is rasterized on change: a few times a second is plenty
            dial->setReadout(servo.motor.position());
        }

        renderer->render(scene, camera);
        plots.render(*renderer);
        ui.render();
    });
}
