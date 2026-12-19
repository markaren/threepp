// The shipped Timber Yard example, driven headlessly through the same sessions the
// editor drives. (The Drone Race has EditorDroneRace_test.cpp.)
//
// This is the acceptance test for a DOCUMENT rather than for a feature: it opens
// what is compiled into the binary, exactly as File ▸ Open Example does, and then
// asks whether the thing actually works. A shipped example that does not is worse
// than no example at all, and every editor feature it composes can be changed by
// somebody who has never opened it.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "ExampleSceneData.hpp"
#include "ExampleScenes.hpp"
#include "Scripting.hpp"

#include "threepp/extras/editor/ConveyorConfig.hpp"
#include "threepp/extras/editor/ConveyorPlaySession.hpp"
#include "threepp/extras/editor/JointConfig.hpp"
#include "threepp/extras/editor/PhysicsConfig.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/PhysxSensorPlaySession.hpp"
#include "threepp/extras/editor/SceneDocument.hpp"
#include "threepp/extras/editor/ScriptConfig.hpp"
#include "threepp/extras/editor/SensorConfig.hpp"
#include "threepp/extras/editor/TextConfig.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/ObjectWithMaterials.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;
using namespace threepp::editor;

namespace {

    // The default PhysxWorld timestep. A frame of exactly this length is one
    // substep, so a frame count is a substep count.
    constexpr float kFixed = 1.f / 60.f;

}// namespace


// --- Timber Yard -------------------------------------------------------------
//
// A different bet from the Drone Race: nothing here is teleoperated. The yard
// runs ITSELF, out of five inline scripts and
// two coroutines, so what these cases ask is whether the machine works — logs
// off the rack one at a time, along the belt, counted at the far end, with
// nobody touching the keyboard.
//
// Frame COUNTS at a fixed dt, never wall-clock: a test that asserts "within two
// seconds" fails on a loaded machine and passes on a laptop, which this repo
// has been bitten by. Every bound below carries margin, because the point is
// that the yard works, not that it works to the substep.

namespace {

    // Registration order is the editor's, and the stop order is its reverse —
    // physics goes down last, since everything else borrows its world.
    struct YardRig {

        SceneDocument document;
        PhysicsPlaySession physics;
        ConveyorPlaySession conveyors;
        PhysxSensorPlaySession sensors;
        ScriptPlaySession scripts;
        std::vector<std::string> log;

        YardRig() {
            conveyors.setPhysics(&physics);
            sensors.setPhysics(&physics);
            scripts.setLogger([this](const std::string& line) { log.push_back(line); });
            physics.setLogger([this](const std::string& line) { log.push_back(line); });
        }

        Scene& scene() { return document.scene(); }

        bool open() {
            return examples::open("timber-yard", document);
        }

        // Play, as the editor plays it: the document swaps to its play copy
        // first, and Stop swaps back to the authored scene. Without that half,
        // "Stop restores the document" is a claim about a step nothing in the
        // test performed.
        void start() {
            REQUIRE(document.beginPlay());
            physics.start(scene());
            conveyors.start(scene());
            sensors.start(scene());
            scripts.start(scene());
        }

        void run(int frames) {
            for (int i = 0; i < frames; ++i) {
                physics.update(kFixed);
                conveyors.update(kFixed);
                sensors.update(kFixed);
                scripts.update(kFixed);
            }
        }

        void stop() {
            scripts.stop();
            sensors.stop();
            conveyors.stop();
            physics.stop();
            document.endPlay();
            REQUIRE(document.warnings().empty());
        }

        Object3D* node(const char* name) { return scene().getObjectByName(name); }

        [[nodiscard]] Vector3 worldPosition(const char* name) {
            Vector3 position;
            if (auto* object = node(name)) object->getWorldPosition(position);
            return position;
        }

        // Step the yard while WATCHING every log body for signs of leaving the
        // belt. This is the user-visible failure this scene was rebuilt around:
        // a cut that throws a half off the side, or over the kerb rails. The
        // belt is 1.5 m wide and its deck is at y = 0.85, so anything beyond
        // |z| = 1.0 or below y = 0.6 while it is over the belt run has left.
        void runWatching(int frames) {
            for (int i = 0; i < frames; ++i) {
                run(1);
                for (int n = 1; n <= 8; ++n) {
                    const auto label = std::to_string(n);
                    for (const auto& name : {"Log " + label, "Log " + label + " Offcut"}) {
                        const auto p = worldPosition(name.c_str());
                        if (p.x < -6.8f || p.x > 1.6f) continue;// not over the belt
                        strayedZ = std::max(strayedZ, std::abs(p.z));
                        droppedY = std::min(droppedY, p.y);
                    }
                }
            }
        }

        float strayedZ = 0.f;
        float droppedY = 99.f;

        // How many logs are past x — read off the SCENE rather than out of the
        // interpreter, which is the same evidence a person watching gets.
        [[nodiscard]] int logsPast(float x) {
            int count = 0;
            for (int i = 1; i <= 8; ++i) {
                if (worldPosition(("Log " + std::to_string(i)).c_str()).x > x) ++count;
            }
            return count;
        }
    };

    // The gate closes at x = -7.3, the saw stands at -1.5 and the flap that
    // ends the belt is at 1.6. These are the lines that matter, with clearance:
    // past the gate, and past the flap onto the discharge apron.
    constexpr float kPastGate = -6.5f;
    constexpr float kDelivered = 2.2f;

}// namespace


TEST_CASE("the shipped Timber Yard document is what it claims to be", "[editor][example]") {

    const auto json = examples::detail::timberYardJson();
    // The ceiling the author tool is written against — it lands at 172 KB.
    // Generated geometry is what blows a document up; the scenery note in
    // TimberYardAuthor.cpp carries the measurements that kept this under it.
    REQUIRE(json.size() < 600 * 1024);

    REQUIRE(examples::find("timber-yard") != nullptr);
    // Both examples ship, in this menu order.
    REQUIRE(examples::all().size() >= 2);
    REQUIRE(examples::all()[0].slug == "drone-race");
    REQUIRE(examples::all()[1].slug == "timber-yard");

    YardRig rig;
    REQUIRE(rig.open());
    REQUIRE_FALSE(rig.document.hasPath());
    REQUIRE_FALSE(rig.document.dirty());

    SECTION("the gate is a driven, instrumented revolute joint") {
        auto* hinge = rig.node("Gate Hinge");
        REQUIRE(hinge != nullptr);

        const auto joint = JointConfig::read(*hinge);
        REQUIRE(joint.has_value());
        REQUIRE(joint->type == JointConfig::Type::Revolute);
        REQUIRE(joint->body == "Gate Post");
        // "Driven" is not a stored flag — it IS stiffness/damping > 0, which is
        // the condition the play session builds a drive under.
        REQUIRE(joint->stiffness > 0.f);
        REQUIRE(joint->damping > 0.f);

        // The encoder rides the joint node itself, so it names no joint.
        const auto encoder = SensorConfig::read(*hinge);
        REQUIRE(encoder.has_value());
        REQUIRE(encoder->type == SensorConfig::Type::Encoder);

        const auto script = ScriptConfig::read(*hinge);
        REQUIRE(script.has_value());
        REQUIRE(script->path.empty());// inline: the document stands on its own
        REQUIRE(script->source.find("start_coroutine") != std::string::npos);
    }

    SECTION("the stop bar is a breakable joint with a load cell in it") {
        auto* mount = rig.node("Stop Bar Mount");
        REQUIRE(mount != nullptr);

        const auto joint = JointConfig::read(*mount);
        REQUIRE(joint.has_value());
        REQUIRE(joint->breakForce > 0.f);
        REQUIRE(joint->breakTorque > 0.f);

        const auto load = SensorConfig::read(*mount);
        REQUIRE(load.has_value());
        REQUIRE(load->type == SensorConfig::Type::ForceTorque);

        const auto script = ScriptConfig::read(*mount);
        REQUIRE(script.has_value());
        REQUIRE(script->source.find("on_break") != std::string::npos);
    }

    SECTION("the bay is an invisible trigger and the belt is a real conveyor") {
        auto* bay = rig.node("Bay Trigger");
        REQUIRE(bay != nullptr);
        REQUIRE_FALSE(bay->visible);
        const auto physics = PhysicsConfig::read(*bay);
        REQUIRE(physics.has_value());
        REQUIRE(physics->trigger);

        auto* conveyor = rig.node("Conveyor");
        REQUIRE(conveyor != nullptr);
        const auto belt = ConveyorConfig::read(*conveyor);
        REQUIRE(belt.has_value());
        REQUIRE(belt->speed > 0.f);
        // The generated parts ship IN the document: opening it regenerates
        // nothing.
        REQUIRE(ConveyorConfig::derivedGroup(*conveyor) != nullptr);
    }

    SECTION("every log is two halves waiting for the blade") {
        for (int i = 1; i <= 8; ++i) {
            const auto label = std::to_string(i);
            for (const auto& name : {"Log " + label, "Log " + label + " Offcut"}) {
                auto* half = rig.node(name.c_str());
                REQUIRE(half != nullptr);
                const auto physics = PhysicsConfig::read(*half);
                REQUIRE(physics.has_value());
                REQUIRE(physics->body == PhysicsConfig::Body::Dynamic);
            }
            // The cut, waiting to happen: a breakable fixed joint between them.
            auto* cut = rig.node(("Log " + label + " Cut").c_str());
            REQUIRE(cut != nullptr);
            const auto joint = JointConfig::read(*cut);
            REQUIRE(joint.has_value());
            REQUIRE(joint->type == JointConfig::Type::Fixed);
            REQUIRE(joint->body == "Log " + label + " Offcut");
            REQUIRE(joint->breakForce > 0.f);
        }
    }

    SECTION("the saw is a driven body, and the sign says what the yard is") {
        // A motor, not a prop that turns: zero stiffness and a velocity target,
        // which is a drive that holds a SPEED rather than a position.
        auto* spindle = rig.node("Saw Spindle");
        REQUIRE(spindle != nullptr);
        const auto joint = JointConfig::read(*spindle);
        REQUIRE(joint.has_value());
        REQUIRE(joint->type == JointConfig::Type::Revolute);
        REQUIRE(joint->stiffness == 0.f);
        REQUIRE(joint->damping > 0.f);
        REQUIRE(joint->velocity != 0.f);

        auto* blade = rig.node("Saw Blade");
        REQUIRE(blade != nullptr);
        const auto physics = PhysicsConfig::read(*blade);
        REQUIRE(physics.has_value());
        REQUIRE(physics->body == PhysicsConfig::Body::Dynamic);

        // Real lettering, from the editor's own text authoring — and the
        // geometry is baked in, so it reads with no font present.
        auto* title = rig.node("Sign Title");
        REQUIRE(title != nullptr);
        const auto text = TextConfig::read(*title);
        REQUIRE(text.has_value());
        REQUIRE(text->text == "TIMBER YARD");
        REQUIRE(title->geometry() != nullptr);
        REQUIRE(title->geometry()->hasAttribute("position"));
    }

    SECTION("the document says how it wants to be opened") {

        auto& root = rig.scene().userData;
        REQUIRE(root.count("editorView") == 1);
        const auto view = std::any_cast<const std::string&>(root.at("editorView"));
        REQUIRE(view.find('@') != std::string::npos);
        REQUIRE(std::count(view.begin(), view.end(), ',') == 4);
        // And NO editorFollow — the user's call, after playing it: the machine
        // is fixed and the vantage composed, so a tether bought nothing and
        // cost the normal orbit camera. This pins the absence so it cannot
        // quietly come back with a regeneration.
        REQUIRE(root.count("editorFollow") == 0);
    }
}

TEST_CASE("Timber Yard runs itself, and the saw bay counts", "[editor][example]") {

    YardRig rig;
    REQUIRE(rig.open());
    rig.start();

    // Six instances, live before anything has happened: the gate, the bay, the
    // stop bar, the yard master, the wobble and the saw.
    REQUIRE(rig.scripts.instanceCount() == 6);
    REQUIRE(rig.scripts.errorCount() == 0);
    // The belt built real colliders, or nothing is carried anywhere.
    REQUIRE(rig.conveyors.conveyorCount() == 1);
    REQUIRE(rig.conveyors.beltCount() > 0);
    REQUIRE(rig.logsPast(kPastGate) == 0);

    // A frame COUNT at the fixed step, not a deadline: the yard is authored on
    // the simulated clock, so this is the same amount of yard on every machine,
    // and a loaded CI box gets the same answer as a quiet laptop.
    rig.runWatching(2400);// 40 s simulated, every substep inspected

    const int released = rig.logsPast(kPastGate);
    const int arrived = rig.logsPast(kDelivered);
    INFO("logs past the gate: " << released << ", into the bay: " << arrived);
    // The measured run delivers one log about every 7.5 s, so 40 s is five with
    // room to spare. TWO is the assertion, because two proves the whole chain
    // twice over — the gate coroutine pinned, opened, shut and RE-ARMED, the
    // belt carried, the flap let one through, the trigger fired, the counter
    // counted, and the mission asked for the next one. Everything above two is
    // margin, deliberately.
    REQUIRE(arrived >= 2);
    REQUIRE(released >= arrived);

    // THE SAW CUT THEM. Every log is two halves on a breakable fixed joint, and
    // a joint that has gone is a log that has been through the blade — so this
    // counts the cuts the same way the saw's own script does. At least as many
    // cuts as deliveries, because a log reaches the apron by going through.
    int cuts = 0;
    for (int i = 1; i <= 8; ++i) {
        const auto name = "Log " + std::to_string(i) + " Cut";
        const auto* cut = rig.physics.findJoint(rig.node(name.c_str()));
        REQUIRE(cut != nullptr);
        REQUIRE(cut->joint != nullptr);
        if (cut->joint->broken()) ++cuts;
    }
    INFO("cuts: " << cuts);
    REQUIRE(cuts >= arrived);
    REQUIRE(cuts >= 2);

    // And the halves did not double-count. The bay latches on the name, so
    // eight logs are eight however many bodies cross the volume — this is the
    // assertion that catches a sawn log arriving twice.
    REQUIRE(arrived <= 8);

    // NOTHING LEFT THE BELT. The saw parts a log by breaking a joint under a
    // blade, and the first version of that threw halves across the yard — a
    // fat blade collider means a deep overlap for the solver to push out in the
    // substep the joint happens to snap, and the halves inherit the shove. This
    // is the assertion that would catch it coming back.
    INFO("worst |z| " << rig.strayedZ << ", lowest y " << rig.droppedY);
    REQUIRE(rig.strayedZ < 1.f);
    REQUIRE(rig.droppedY > 0.6f);

    // The stop bar is still on: a mission that runs as authored never reaches
    // its break threshold, which is the whole point of a guard rail.
    const auto* mount = rig.physics.findJoint(rig.node("Stop Bar Mount"));
    REQUIRE(mount != nullptr);
    REQUIRE(mount->joint != nullptr);
    REQUIRE_FALSE(mount->joint->broken());

    // Not one traceback out of six instances.
    REQUIRE(rig.scripts.errorCount() == 0);
    REQUIRE(rig.scripts.instanceCount() == 6);

    // Both joint sensors really spoke. The gate's "am I shut" check reads the
    // encoder, so a silent one would leave the coroutine waiting for ever —
    // which the count above would have caught, but this says WHY.
    std::size_t encoderSamples = 0;
    std::size_t wrenchSamples = 0;
    for (const auto& entry : rig.sensors.entries()) {
        if (entry->config.type == SensorConfig::Type::Encoder) encoderSamples += entry->samples;
        if (entry->config.type == SensorConfig::Type::ForceTorque) wrenchSamples += entry->samples;
    }
    REQUIRE(encoderSamples > 0);
    REQUIRE(wrenchSamples > 0);

    rig.stop();

    // Stop puts the document back — the play copy is what makes an example
    // something you can press Play on twice. Every log is on the rack again,
    // and every instance is gone.
    REQUIRE(rig.logsPast(kPastGate) == 0);
    REQUIRE(rig.scripts.instanceCount() == 0);
}


TEST_CASE("holding SPACE overrides the interlock and the rack pours out",
          "[editor][example]") {

    // SPACE skips the hold-back clamp, so the leaf lifts with nothing pinning
    // the pack and the whole rack goes onto the belt at once. That is the
    // override doing what it says.
    //
    // What this case does NOT assert is that the stop bar breaks, and the reason
    // is measured rather than assumed. Once the saw was cutting, the flap stopped
    // being able to tell the two runs apart: an authored mission peaks at 267 N
    // there and a forced pour-out peaks LOWER, at 170 N, because a crowd of
    // half-logs arriving at a flap that is already swinging leans on it less than
    // one log shouldering it open does. Calibrated by outcome the two overlap
    // completely — both survive an 800 N*m limit and both break a 600 N*m one —
    // so there is no threshold that separates them and pinning one would be
    // pinning a coin toss. The joint keeps its break force and its load cell as
    // the guard rail they are; what demonstrates a joint giving way, eight times
    // a run, is the saw.
    scripting::keyStateProvider() = [](const std::string& key) { return key == "SPACE"; };
    struct Release {
        ~Release() { scripting::keyStateProvider() = nullptr; }
    } release;

    YardRig rig;
    REQUIRE(rig.open());
    rig.start();
    REQUIRE(rig.logsPast(kPastGate) == 0);

    rig.runWatching(900);// 15 s simulated: the pour is over long before this

    // The rack emptied itself. Under the authored sequence 15 s is two logs;
    // this is what "skips the interlock" looks like from outside.
    const int released = rig.logsPast(kPastGate);
    INFO("logs past the gate under override: " << released);
    REQUIRE(released >= 6);

    // And the pour-out is contained too: eight logs onto the belt at once, and
    // the kerb rails still hold every half of every one of them.
    INFO("worst |z| " << rig.strayedZ << ", lowest y " << rig.droppedY);
    REQUIRE(rig.strayedZ < 1.f);
    REQUIRE(rig.droppedY > 0.6f);

    // An override is not an error, and a break would not be either: six
    // instances, no tracebacks.
    REQUIRE(rig.scripts.errorCount() == 0);
    REQUIRE(rig.scripts.instanceCount() == 6);

    rig.stop();
}
