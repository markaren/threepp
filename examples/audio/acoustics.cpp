// Sound with walls in the way, and the sound made visible.
//
// An android walks about a yard at night and is the ears of the demo. A boombox plays behind a concrete
// wall and a curtain, and a PA in a garage. AcousticsSystem finds out what stands between him and each of
// them, and what the place he is in echoes like: that is what you hear. The floor shows the sound on its
// way, slowed down (sound_floor.hpp). He strolls by himself until a key takes over.
//
//   acoustics [--gl | --vulkan] [--ears] [--selftest]

#include "renderer_factory.hpp"

#include "acoustics_yard.hpp"
#include "sound_floor.hpp"

#include "threepp/threepp.hpp"

#include "threepp/audio/Acoustics.hpp"
#include "threepp/audio/Audio.hpp"
#include "threepp/extras/character/CharacterController.hpp"
#include "threepp/extras/character/HumanoidAnimator.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/ui/ui.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <iostream>
#include <optional>
#include <string>
#include <vector>


using namespace threepp;

namespace {

    auto makeSlab(float width, float height, float depth, const Vector3& at) {

        auto mesh = Mesh::create(BoxGeometry::create(width, height, depth), MeshBasicMaterial::create());
        mesh->position.copy(at);

        return mesh;
    }

    void addToFloor(SoundFloor& waves, const Yard::Box& box) {

        if (box.name == "roof") return;
        waves.addBox(box.at, box.size.x, box.size.z, box.angle, box.surface.transmission);
    }

    bool check(bool ok, const std::string& what) {

        std::cout << (ok ? "  ok   " : "  FAIL ") << what << std::endl;

        return ok;
    }

    // Six slabs sealing an 8x4x8 room, for the environment probe.
    std::vector<std::shared_ptr<Mesh>> makeClosedRoom() {

        std::vector<std::shared_ptr<Mesh>> walls{
                makeSlab(8.f, 0.2f, 8.f, {0, 0, 0}),
                makeSlab(8.f, 0.2f, 8.f, {0, 4, 0}),
                makeSlab(0.2f, 4.f, 8.f, {-4, 2, 0}),
                makeSlab(0.2f, 4.f, 8.f, {4, 2, 0}),
                makeSlab(8.f, 4.f, 0.2f, {0, 2, -4}),
                makeSlab(8.f, 4.f, 0.2f, {0, 2, 4})};

        for (auto& wall : walls) wall->updateMatrixWorld();

        return walls;
    }

    int selftest() {

        bool ok = true;

        // 1) BVH ray sanity, in the geometry's own local space.
        BVH bvh;
        bvh.build(*BoxGeometry::create(1, 1, 1));

        const Ray hitRay({0, 0, -5}, {0, 0, 1});
        const auto hit = bvh.raycast(hitRay);
        ok &= check(hit.has_value(), "raycast hits a unit box head-on");
        if (hit) {
            ok &= check(std::abs(hit->distance - 4.5f) < 1e-3f,
                        "hit distance is 4.5 (got " + std::to_string(hit->distance) + ")");
        }
        ok &= check(bvh.raycastAny(hitRay, 10.f), "raycastAny agrees on the hit");

        const Ray missRay({3, 0, -5}, {0, 0, 1});
        ok &= check(!bvh.raycast(missRay).has_value(), "raycast misses when offset to the side");
        ok &= check(!bvh.raycastAny(missRay, 10.f), "raycastAny agrees on the miss");

        // 2) Occlusion through the demo's solid wall.
        const auto yard = Yard::boxes();
        auto wall = Yard::makeBox(yard[0]);

        AcousticScene scene;
        scene.add(*wall, AcousticSurface{0.f});

        const float blocked = scene.transmission({0, 1.5f, -2}, {0, 1.5f, 6});
        ok &= check(blocked < 0.05f, "solid wall blocks (" + std::to_string(blocked) + " < 0.05)");

        const float clear = scene.transmission({10, 1.5f, -2}, {0, 1.5f, 6});
        ok &= check(clear > 0.95f, "clear line to the side (" + std::to_string(clear) + " > 0.95)");

        // 3) A transmissive surface passes its share through.
        scene.add(*wall, AcousticSurface{0.6f});

        const float curtain = scene.transmission({0, 1.5f, -2}, {0, 1.5f, 6});
        ok &= check(curtain > 0.5f && curtain < 0.7f,
                    "curtain transmits (" + std::to_string(curtain) + " in [0.5, 0.7])");

        // 4) Hit counting: two walls attenuate twice, whether they arrive as two
        // meshes or as one mesh with two slabs in it.
        auto curtainA = makeSlab(6, 3, 0.4f, {0, 1.5f, 2});
        auto curtainB = makeSlab(6, 3, 0.4f, {0, 1.5f, 4});
        curtainA->updateMatrixWorld();
        curtainB->updateMatrixWorld();

        AcousticScene stacked;
        stacked.add(*curtainA, AcousticSurface{0.6f});
        stacked.add(*curtainB, AcousticSurface{0.6f});

        const float twoMeshes = stacked.transmission({0, 1.5f, -2}, {0, 1.5f, 6});
        ok &= check(twoMeshes > 0.3f && twoMeshes < 0.45f,
                    "two curtains as two meshes (" + std::to_string(twoMeshes) + " in [0.3, 0.45])");

        auto slabA = BoxGeometry::create(6, 3, 0.4f);
        slabA->translate(0, 0, -1);
        auto slabB = BoxGeometry::create(6, 3, 0.4f);
        slabB->translate(0, 0, 1);

        auto merged = Mesh::create(
                mergeBufferGeometries(std::vector<std::shared_ptr<BufferGeometry>>{slabA, slabB}),
                MeshBasicMaterial::create());
        merged->position.set(0, 1.5f, 3);
        merged->updateMatrixWorld();

        AcousticScene fused;
        fused.add(*merged, AcousticSurface{0.6f});

        const float oneMesh = fused.transmission({0, 1.5f, -2}, {0, 1.5f, 6});
        ok &= check(oneMesh > 0.3f && oneMesh < 0.45f,
                    "two curtains merged into one mesh (" + std::to_string(oneMesh) + " in [0.3, 0.45])");

        // 5) Environment probe.
        auto room = makeClosedRoom();

        AcousticScene closed;
        for (const auto& slab : room) closed.add(*slab, AcousticSurface{0.f, 0.05f});

        const auto live = closed.probe({0, 2, 0});
        ok &= check(live.escapeFraction < 0.05f,
                    "closed room keeps its rays (escape " + std::to_string(live.escapeFraction) + " < 0.05)");
        ok &= check(live.rt60 > 1.f,
                    "closed room rings (rt60 " + std::to_string(live.rt60) + " > 1 s)");
        ok &= check(live.meanFreePath > 1.f && live.meanFreePath < 8.f,
                    "mean free path (" + std::to_string(live.meanFreePath) + " in [1, 8] m)");

        auto ground = Mesh::create(PlaneGeometry::create(60, 60), MeshBasicMaterial::create());
        ground->rotateX(-math::PI / 2);
        ground->updateMatrixWorld();

        AcousticScene outdoors;
        outdoors.add(*ground, AcousticSurface{0.f, 0.4f});

        const auto open = outdoors.probe({0, 1.7f, 0});
        ok &= check(open.escapeFraction > 0.5f,
                    "open ground lets rays go (escape " + std::to_string(open.escapeFraction) + " > 0.5)");
        ok &= check(open.wetLevel < 0.15f,
                    "open ground stays dry (wet " + std::to_string(open.wetLevel) + " < 0.15)");

        AcousticScene damped;
        for (const auto& slab : room) damped.add(*slab, AcousticSurface{0.f, 0.6f});

        const auto soft = damped.probe({0, 2, 0});
        ok &= check(soft.rt60 < live.rt60,
                    "absorbent room decays faster (" + std::to_string(soft.rt60) +
                            " < " + std::to_string(live.rt60) + " s)");

        // 6) The waves on the floor, past the same wall and curtain.
        const Vector3 speaker{0, 0, 6};
        const auto loudest = [&](const std::vector<Yard::Box>& boxes, float x, float z) {
            SoundFloor waves(Yard::minX, Yard::minZ, Yard::width, Yard::depth);
            for (const auto& box : boxes) addToFloor(waves, box);
            const auto radio = waves.addSpeaker(speaker, Color(0xffffff));
            float most = 0;
            for (int i = 0; i < 180; ++i) {
                waves.update(1.f / 60, [](size_t, float) { return 1.f; });
                most = std::max(most, std::abs(waves.height(radio, x, z)));
            }
            return most;
        };
        const std::vector<Yard::Box> onlyWall{yard[0]}, onlyCurtain{yard[1]};
        const float unwalled = loudest({}, 0, 1), shadowed = loudest(onlyWall, 0, 1);
        ok &= check(shadowed < 0.6f * unwalled && shadowed > 0.f,
                    "waves are lower behind the wall (" + std::to_string(shadowed) + " < 0.6 x " + std::to_string(unwalled) + ")");
        const float beyond = loudest({}, 7, 1), thinned = loudest(onlyCurtain, 7, 1);
        ok &= check(thinned < 0.95f * beyond && thinned > 0.2f * beyond,
                    "the curtain thins them out (" + std::to_string(thinned) + " of " + std::to_string(beyond) + ")");

        if (!ok) {
            std::cout << "SELFTEST FAIL" << std::endl;
            return 1;
        }

        std::cout << "SELFTEST PASS" << std::endl;
        return 0;
    }

    // The straight ways from the ears to the speakers, as AcousticsSystem casts them: bright up to the
    // first thing they hit, and as faint after it as what comes through.
    class SightLines {

    public:
        SightLines(Object3D& scene, const std::vector<Color>& colors) {

            const auto beam = CylinderGeometry::create(1.f, 1.f, 1.f, 8, 1, true);
            const auto dot = SphereGeometry::create(0.035f, 16, 12);
            for (const auto& color : colors) {
                for (int i = 0; i < raysPerSource; ++i) {
                    Line line{glow(color), glow(color), glow(Color(0xffffff)), nullptr, nullptr, nullptr};
                    line.before = Mesh::create(beam, line.bright);
                    line.behind = Mesh::create(beam, line.faint);
                    line.hit = Mesh::create(dot, line.spark);
                    for (const auto& mesh : {line.before, line.behind, line.hit}) all_->add(mesh);
                    lines_.push_back(line);
                }
            }
            scene.add(all_);
        }

        void setVisible(bool visible) { all_->visible = visible; }

        void update(const std::vector<AcousticDebugRay>& rays) {

            for (size_t i = 0; i < lines_.size(); ++i) {
                auto& line = lines_[i];
                const bool on = i < rays.size();
                const bool stopped = on && rays[i].firstHit;
                line.before->visible = on;
                line.behind->visible = stopped && rays[i].gain > 0.f;
                line.hit->visible = stopped;
                if (!on) continue;

                // The one in the middle is the strongest to look at.
                const float weight = i % raysPerSource == 0 ? 1.f : 0.35f;
                line.bright->opacity = 0.55f * weight;
                line.faint->opacity = 0.55f * weight * 0.5f * rays[i].gain;
                line.spark->opacity = 0.9f * weight;
                const Vector3 end = stopped ? *rays[i].firstHit : rays[i].to;
                stretch(*line.before, rays[i].from, end);
                if (stopped) {
                    stretch(*line.behind, end, rays[i].to);
                    line.hit->position.copy(end);
                }
            }
        }

    private:
        static constexpr int raysPerSource = 5;

        struct Line {
            std::shared_ptr<MeshBasicMaterial> bright, faint, spark;
            std::shared_ptr<Mesh> before, behind, hit;
        };

        std::vector<Line> lines_;
        std::shared_ptr<Group> all_ = Group::create();

        static std::shared_ptr<MeshBasicMaterial> glow(const Color& color) {

            auto m = MeshBasicMaterial::create();
            m->color = color;
            m->transparent = true;
            m->depthWrite = false;
            return m;
        }

        static void stretch(Object3D& beam, const Vector3& a, const Vector3& b) {

            const Vector3 way = b - a;
            const float length = std::max(way.length(), 1e-4f);
            beam.position.copy((a + b) * 0.5f);
            beam.quaternion.setFromUnitVectors({0.f, 1.f, 0.f}, way * (1.f / length));
            beam.scale.set(0.006f, length, 0.006f);
        }
    };

    // How far a camera has to rise, as an angle, to look over what is in the way. All of the yard can be
    // seen from above, so it goes up there instead of closer. It looks where he will be in a moment too, so
    // as to be there in time.
    class Lookout {

    public:
        // `to` is what it looks at; returns where to look from instead of `from`.
        Vector3 update(float dt, const CharacterController& walker, const Vector3& to, const Vector3& from) {

            const Vector3 way = from - to;
            const float far = std::max(way.length(), 1e-3f), level = std::asin(std::clamp(way.y / far, -1.f, 1.f));
            const float yaw = std::atan2(way.x, way.z);
            const auto at = [&](float angle) {
                return Vector3(std::sin(yaw) * std::cos(angle), std::sin(angle), std::cos(yaw) * std::cos(angle)) * far;
            };

            const Vector3 hip = walker.position() + Vector3(0.f, 0.8f, 0.f), soon = hip + walker.velocity() * 0.9f;
            float angle = level;
            while (angle < highest && (walker.clearance(hip, hip + at(angle)) < 1.f || walker.clearance(soon, soon + at(angle)) < 1.f)) angle += 0.06f;
            const float needed = std::max(0.f, std::min(angle, highest) - level);

            // It gathers way and slows down again, as a crane does.
            const float speed = needed > lift_ ? 3.5f : 1.2f;
            rate_ += ((needed - lift_) * speed - rate_) * (1.f - std::exp(-5.f * dt));
            lift_ = std::max(0.f, lift_ + rate_ * dt);
            return to + at(std::max(level, std::min(level + lift_, highest)));
        }

    private:
        static constexpr float highest = 1.42f;
        float lift_ = 0.f, rate_ = 0.f;
    };

    // A place on the way.
    struct Stop {
        float x, z;
        float rest = 0.f;// seconds he stays, with the beat if it is loud
    };

    // Where he strolls when nobody steers him, past everything there is to hear.
    class Stroll {

    public:
        // How to steer, and whether he has reached a place to stay at.
        CharacterController::Input update(float dt, const Vector3& at, bool& resting) {

            const auto& stop = stops[next_];
            const float x = stop.x - at.x, z = stop.z - at.z, far = std::hypot(x, z);
            CharacterController::Input input;
            resting = false;
            if (far < (stop.rest > 0.f ? 0.25f : 0.6f) || rested_ > 0.f) {
                rested_ += dt;
                resting = stop.rest > 0.f;
                if (rested_ >= stop.rest) {
                    rested_ = 0.f;
                    next_ = (next_ + 1) % stops.size();
                }
                return input;
            }
            input.viewYaw = std::atan2(x, z);
            input.forward = 1.f;
            return input;
        }

    private:
        static constexpr std::array<Stop, 11> stops{{{-1.2f, 0.6f, 1.5f}, {-4.4f, 2.2f}, {-5.f, 5.4f}, {-8.8f, 5.f, 9.f}, {-5.2f, 5.6f}, {-2.6f, 7.6f}, {1.3f, 7.9f, 9.f}, {4.6f, 7.2f}, {8.9f, 4.2f}, {8.4f, -0.6f, 1.5f}, {2.4f, 0.4f}}};
        size_t next_ = 0;
        float rested_ = 0.f;
    };

    constexpr const char* kStyle = R"(
        :root { --accent: #ffb060 }
        #ears { position: absolute; left: 24px; top: 24px; width: 292px; padding: 18px 20px 16px; gap: 14px;
                background: rgba(10, 12, 16, 0.72); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 14px }
        .title { font-size: 20px; font-weight: bold }
        .quiet { color: rgba(233, 235, 238, 0.6); font-size: 13px }
        .source { gap: 6px }
        .line { display: flex; align-items: center; gap: 9px }
        .dot { width: 9px; height: 9px; border-radius: 5px }
        .state { margin-left: auto }
        .trace { width: 100%; height: 40px }
        .echo { font-size: 20px; font-weight: bold; margin-left: auto }
        #keys { position: absolute; left: 24px; bottom: 22px; pointer-events: none }
    )";

    // The last seconds of how loud one speaker is at the ears.
    class Trace {

    public:
        void add(float level) {
            levels_.push_back(level);
            if (levels_.size() > 240) levels_.pop_front();
        }

        void paint(ui::Painter& painter, const ui::Rect& box, const ui::Rgba& color) const {

            painter.line({box.x, box.y + box.h - 0.5f}, {box.x + box.w, box.y + box.h - 0.5f}, 1.f, {1.f, 1.f, 1.f, 0.14f});
            if (levels_.size() < 2) return;
            std::vector<Vector2> points;
            for (size_t i = 0; i < levels_.size(); ++i) {
                const float x = box.x + box.w * (1.f - static_cast<float>(levels_.size() - 1 - i) / 239.f);
                points.emplace_back(x, box.y + box.h - 1.f - (box.h - 3.f) * std::min(1.f, levels_[i]));
            }
            painter.area(points, box.y + box.h, color.faded(0.45f), color.faded(0.04f));
            painter.polyline(points, 1.6f, color);
        }

    private:
        std::deque<float> levels_;
    };

    // The track without its quiet beginning.
    std::shared_ptr<AudioBuffer> fromTheFirstBeat(const std::shared_ptr<AudioBuffer>& track) {

        const Loudness loudness(*track);
        double start = 0.;
        while (start < 0.5 * track->duration() && loudness.at(start) < 0.7f) start += 0.01;

        const auto& all = track->samples();
        const auto first = static_cast<std::ptrdiff_t>(start * track->sampleRate()) * track->channels();
        return AudioBuffer::create({all.begin() + first, all.end()}, track->sampleRate(), track->channels());
    }

    const char* inWords(float occlusion) {

        return occlusion < 0.12f ? "clear" : occlusion < 0.75f ? "muffled" : "blocked";
    }

}// namespace

int main(int argc, char** argv) {

    const std::vector<std::string> args(argv, argv + argc);
    const auto given = [&](const char* name) { return std::ranges::find(args, name) != args.end(); };
    if (given("--selftest")) return selftest();

    std::optional<GraphicsAPI> api;
    if (given("--gl")) api = GraphicsAPI::OpenGL;
    if (given("--vulkan")) api = GraphicsAPI::Vulkan;

    Canvas canvas("Acoustics demo", {{"aa", 4}, {"size", WindowSize{1600, 900}}});
    auto renderer = createRenderer(canvas, api);
    renderer->shadowMap().enabled = true;
        renderer->toneMapping = ToneMapping::ACESFilmic;
    renderer->toneMappingExposure = 1.15f;

    auto scene = Scene::create();
    scene->background = Color(0x06080c);
    scene->fog = Fog(Color(0x06080c), 24.f, 70.f);
    if (auto hall = RGBELoader().load(std::string(DATA_FOLDER) + "/textures/env/empty_warehouse_01_2k.hdr")) {
        scene->environment = hall;// for the steel, the lacquer and the puddles to have something to mirror
        scene->environmentIntensity = 0.13f;
    }

    // ---- The place, once to look at, once for the sound and once for the waves on the floor ----

    SoundFloor waves(Yard::minX, Yard::minZ, Yard::width, Yard::depth);
    Yard yard(waves);
    scene->add(yard.scene);

    AcousticScene acoustics;
    CharacterController controller;
    acoustics.add(*yard.floor, AcousticSurface{0.f, 0.4f});// flat, so it reflects without ever occluding
    controller.addCollider(*yard.floor, false);

    const auto boxes = Yard::boxes();
    std::vector<std::shared_ptr<Mesh>> proxies;
    for (const auto& box : boxes) {
        const auto& mesh = proxies.emplace_back(Yard::makeBox(box));
        acoustics.add(*mesh, box.surface);
        if (box.name != "roof") controller.addCollider(*mesh);// the camera looks in through the glass
        addToFloor(waves, box);
    }
    yard.scene->updateMatrixWorld();
    for (const auto& body : {yard.boombox.body, yard.garage.body}) controller.addCollider(*body);

    // ---- The sound ----

    // A run without a window has nobody to listen to it.
    AudioListener listener(canvas.headless() ? AudioListener::Output::None : AudioListener::Output::Device);
    auto ears = Object3D::create();
    ears->addRef(listener);
    scene->add(ears);

    const auto music = fromTheFirstBeat(AudioBuffer::load(std::string(DATA_FOLDER) + "/sounds/376737_Skullbeatz___Bad_Cat_Maste.mp3"));
    const Loudness loudness(*music);

    PositionalAudio radio(listener, music), inside(listener, music);
    inside.setVolume(0.7f);

    AcousticsSystem system(acoustics, listener);

    struct Source {
        const Yard::Speaker& speaker;
        PositionalAudio& audio;
        float volume;
        float level = 0.f;// at the ears, about 1 right in front of it
        Trace trace;
    };
    std::array<Source, 2> sources{Source{yard.boombox, radio, 1.f, 0.f, {}}, Source{yard.garage, inside, 0.7f, 0.f, {}}};
    for (auto& [speaker, audio, volume, level, trace] : sources) {
        audio.setDistanceModel(PositionalAudio::DistanceModel::Inverse);
        audio.setMinDistance(1);
        audio.setLooping(true);
        auto front = Object3D::create();// just before the cones, not in the cabinet
        front->position.z = 0.5f;
        front->addRef(audio);
        speaker.body->add(front);
        speaker.body->updateMatrixWorld();
        Vector3 at;
        front->getWorldPosition(at);
        waves.addSpeaker(at, speaker.color);
        system.add(audio);
        audio.play();
    }

    // ---- The one who listens ----

    auto model = HumanoidModel::create();
    scene->add(model);
    std::shared_ptr<MeshStandardMaterial> eyes;
    model->traverseType<Mesh>([&](Mesh& mesh) {
        if (mesh.material()->name == "glow") eyes = std::dynamic_pointer_cast<MeshStandardMaterial>(mesh.material());
#ifdef THREEPP_WITH_VULKAN
        // Vulkan samples every emissive mesh as a lamp; these are only to look at.
        if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get()); vk && mesh.material()->name == "glow") vk->setEmissiveCastsLight(mesh, false);
#endif
    });
#ifdef THREEPP_WITH_VULKAN
    if (auto* vk = dynamic_cast<VulkanRenderer*>(renderer.get())) {
        vk->setEmissiveCastsLight(*yard.floor, false);
        vk->setBloomIntensity(0.08f);
    }
#endif

    controller.teleport({3.f, 0.f, 0.2f}, -math::PI / 2);
    controller.place(*model);
    auto animator = HumanoidAnimator::create(*model);
    animator->setGround(controller.groundProbe());
    auto follow = PointLight::create(0xd5e0ff, 18.f, 7.f, 2.f);// he is hard to see at night
    scene->add(follow);
    Stroll stroll;
    float still = 0.f;

    PerspectiveCamera camera(45, canvas.aspect(), 0.05f, 200);
    OrbitControls orbit(camera, canvas);
    orbit.enablePan = false;
    orbit.enableKeys = false;
    orbit.minDistance = 2.f;
    orbit.maxDistance = 22.f;
    orbit.maxPolarAngle = 0.49f * math::PI;
    orbit.target.copy(controller.position() + Vector3(0.f, 1.2f, 0.f));
    camera.position.copy(orbit.target + Vector3(1.4f, 6.f, -7.8f));
    Lookout lookout;

    // ---- What is shown and what can be changed ----

    SightLines lines(*scene, {yard.boombox.color, yard.garage.color});
    bool strolling = true, throughEars = given("--ears"), acousticsOn = true, showWaves = true, showLines = true;
    float volume = canvas.headless() ? 1.f : listener.getMasterVolume();

    ui::Document ui(canvas);
    ui.addStyleSheet(kStyle);

    std::vector<ui::Element*> traces;
    auto& hud = ui.add<ui::Element>();
    hud.setId("ears");
    hud.add<ui::Label>("What he hears").addClass("title");
    for (auto& source : sources) {
        const auto color = ui::Rgba::hex(source.speaker.color.getHex());
        auto& block = hud.add<ui::Element>();
        block.addClass("source");
        auto& line = block.add<ui::Element>();
        line.addClass("line");
        line.add<ui::Element>().addClass("dot").setStyle("background", "#" + source.speaker.color.getHexString());
        line.add<ui::Label>(source.speaker.name);
        line.add<ui::Label>([&] { return std::string(inWords(system.occlusionOf(source.audio))); }).addClass("state quiet");
        traces.push_back(&block.add<ui::Drawing>([&source, color](ui::Painter& painter, const ui::Rect& box) { source.trace.paint(painter, box, color); }).addClass("trace"));
    }
    auto& echo = hud.add<ui::Element>();
    echo.addClass("line");
    echo.add<ui::Label>("Echo");
    echo.add<ui::Label>([&] { const float rt60 = system.environment().rt60;
        return rt60 < 0.05f ? std::string("none") : ui::format(rt60, 1) + " s"; }).addClass("echo");

    auto& keys = ui.add<ui::Label>([&] {
        return std::string(strolling ? "WASD to take over    " : "WASD walk    SHIFT run    G let him stroll    ") +
               "E " + (throughEars ? "back outside" : "through his eyes") + "    M acoustics " + (acousticsOn ? "off" : "on");
    });
    keys.setId("keys").addClass("quiet");

    auto& panel = ui.add<ui::Panel>("Settings");
    panel.setStyle("left: auto; right: 24px; top: 24px");
    panel.setCollapsed(true);
    panel.checkbox("Acoustics", acousticsOn).onChange([&](bool on) { system.setEnabled(on); });
    panel.checkbox("Floor waves", showWaves);
    panel.checkbox("Sight lines", showLines);
    panel.slider("Volume", volume, 0.f, 1.f).onChange([&](float v) { listener.setMasterVolume(v); });
    panel.body().add<ui::RendererSettings>(*renderer, *scene);

    canvas.onKeyPressed([&](KeyEvent e) {
        if (e.key == Key::G) strolling = true;
        if (e.key == Key::E) throughEars = !throughEars;
        if (e.key == Key::M) system.setEnabled(acousticsOn = !acousticsOn);
    });
    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    // ---- Every frame ----

    const auto held = [&](Key key) { return canvas.isKeyDown(key) ? 1.f : 0.f; };
    Clock clock;
    double played = 0.;
    float dt = 1.f / 60;
    canvas.animate([&] {
        const float passed = canvas.headless() ? 1.f / 60 : clock.getDelta();
        played += passed;
        dt += 0.1f * (std::min(passed, 0.1f) - dt);// steps of an even length walk evenly

        // he walks
        CharacterController::Input input;
        input.forward = held(Key::W) - held(Key::S);
        input.strafe = held(Key::A) - held(Key::D);
        input.run = canvas.isKeyDown(Key::LEFT_SHIFT);
        input.jump = canvas.isKeyDown(Key::SPACE);
        const Vector3 view = orbit.target - camera.position;
        input.viewYaw = std::atan2(view.x, view.z);
        if (input.forward != 0.f || input.strafe != 0.f || input.jump) strolling = false;
        bool resting = false;
        if (strolling) input = stroll.update(dt, controller.position(), resting);
        controller.update(dt, input);
        controller.place(*model);

        // and stays for the music where it is good
        const bool walking = input.forward != 0.f || input.strafe != 0.f || input.jump;
        still = walking ? 0.f : still + dt;
        float nearness = 0.f;
        for (const auto& source : sources) nearness = std::max(nearness, source.level);
        if (walking) {
            animator->stop();
        } else if (still > 0.7f && nearness > 0.17f && animator->playing().empty()) {
            animator->play(*HumanoidGesture::named("dance"));
        }
        animator->update(dt, controller.motion());

        // the camera goes along, slowly round him while he strolls
        const Vector3 chest = controller.position() + Vector3(0.f, 1.2f, 0.f);
        const Vector3 step = (chest - orbit.target) * (1.f - std::exp(-5.f * dt));
        orbit.target += step;
        camera.position += step;
        orbit.autoRotate = strolling;
        orbit.autoRotateSpeed = -0.6f;
        orbit.update();
        const Vector3 wanted = camera.position;
        // through his eyes, where he goes if he goes by himself, else where the mouse looks
        const bool led = throughEars && strolling;
        const float yaw = led ? controller.yaw() : std::atan2(orbit.target.x - wanted.x, orbit.target.z - wanted.z);

        ears->position.copy(controller.position() + Vector3(0.f, 1.65f, 0.f));
        ears->rotation.y = yaw + math::PI;// it listens the way the picture looks, so that left is left
        model->visible = !throughEars;
        follow->visible = !throughEars;
        follow->position.copy(controller.position() + Vector3(0.f, 3.1f, 0.f));
        if (throughEars) {
            camera.position.copy(ears->position);
            const float down = led ? -0.22f : 0.6f * (orbit.target.y - wanted.y) / orbit.target.distanceTo(wanted);
            camera.lookAt(ears->position + Vector3(std::sin(yaw), down, std::cos(yaw)));
        } else {
            camera.position.copy(lookout.update(dt, controller, orbit.target, wanted));
            camera.lookAt(orbit.target);
        }

        // The acoustics read matrixWorld, and the renderer only refreshes it at the end of the frame.
        scene->updateMatrixWorld();
        camera.updateMatrixWorld();
        system.update(passed);
        listener.advance(passed);

        // what each speaker does right now, and how much of it he gets
        float heard = 0.f;
        for (auto& source : sources) {
            Vector3 at;
            source.audio.getWorldPosition(at);
            const float now = loudness.at(played);
            source.level = source.volume * (1.f - system.occlusionOf(source.audio)) / std::max(1.f, at.distanceTo(ears->position));
            source.trace.add(1.1f * std::sqrt(source.level) * now);
            source.speaker.pump(now);
            heard = std::max(heard, std::sqrt(source.level) * now);
        }
        if (eyes) eyes->emissiveIntensity = 0.5f + 3.f * heard;

        waves.update(passed, [&](size_t, float ago) { return showWaves ? loudness.at(std::max(0., played - ago)) : 0.f; });
        waves.paint();
        yard.update(waves);

        lines.setVisible(showLines && acousticsOn && !throughEars);
        lines.update(system.debugRays());

        for (auto* trace : traces) trace->markForPaint();
        renderer->render(*scene, camera);
        ui.render(*renderer);
        camera.position.copy(wanted);
    });
}
