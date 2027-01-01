// Ambient bird flock: threepp::Flock from extras/fauna, exposed to Python.
//
// Flock is a Mesh subclass that owns its own simulation and rebakes one merged
// geometry every update() — so from Python it is the same three lines it is
// from C++: construct it, add it to the scene, call update(dt) once a frame.
//
// Bound as a subclass of the already-registered Mesh (Mesh is a non-virtual base
// of Flock, so the concrete Object3D API bound on Mesh comes through safely) —
// the same pattern as InstancedMesh and DisplacedMesh.
//
// Params is a wide struct (~80 fields). What is bound here is the subset a host
// actually reaches for: population, territory, flight envelope, the boids
// weights, perching, and the look. Everything else keeps its C++ default, which
// the header argues for at length at each site.
#include "bindings.hpp"

#include "threepp/extras/fauna/Butterflies.hpp"
#include "threepp/extras/fauna/Deer.hpp"
#include "threepp/extras/fauna/Eagle.hpp"
#include "threepp/extras/fauna/Flock.hpp"
#include "threepp/extras/fauna/Gull.hpp"
#include "threepp/objects/Bone.hpp"

#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <variant>

namespace threepp_py {

    void init_fauna(py::module_& m) {

        using namespace threepp;

        py::enum_<Flock::BirdState>(m, "BirdState")
                .value("Cruise", Flock::BirdState::Cruise)
                .value("Approach", Flock::BirdState::Approach)
                .value("Flare", Flock::BirdState::Flare)
                .value("Perched", Flock::BirdState::Perched)
                .value("Launch", Flock::BirdState::Launch)
                .value("Evade", Flock::BirdState::Evade)
                .export_values();

        py::enum_<Flock::BirdRole>(m, "BirdRole")
                .value("Follower", Flock::BirdRole::Follower)
                .value("Leader", Flock::BirdRole::Leader)
                .value("Loner", Flock::BirdRole::Loner)
                .export_values();

        py::enum_<Flock::Gait>(m, "Gait")
                .value("Hop", Flock::Gait::Hop)
                .value("Walk", Flock::Gait::Walk)
                .export_values();

        py::enum_<Flock::Species>(m, "BirdSpecies")
                .value("Songbird", Flock::Species::Songbird)
                .value("HerringGull", Flock::Species::HerringGull);

        // ---- look ------------------------------------------------------------
        py::class_<fauna::BirdShape>(m, "BirdShape")
                .def(py::init<>())
                .def_readwrite("body_length", &fauna::BirdShape::bodyLength, "m, bill tip to tail tip")
                .def_readwrite("body_radius", &fauna::BirdShape::bodyRadius, "m, max half-width of the body spindle")
                .def_readwrite("wing_span", &fauna::BirdShape::wingSpan, "m, tip to tip, fully extended")
                .def_readwrite("tail_fork", &fauna::BirdShape::tailFork, "-1 forked .. +1 wedge; 0 = square");

        py::class_<fauna::BirdPlumage>(m, "BirdPlumage")
                .def(py::init<>())
                .def_readwrite("back", &fauna::BirdPlumage::back, "dorsal colour (LINEAR rgb; multiplies albedo)")
                .def_readwrite("belly", &fauna::BirdPlumage::belly, "ventral colour")
                .def_readwrite("cap", &fauna::BirdPlumage::cap, "crown + bill")
                .def_readwrite("leg", &fauna::BirdPlumage::leg)
                .def_readwrite("wingtip_dark", &fauna::BirdPlumage::wingtipDark, "0..1 multiplier at the primaries")
                .def_readwrite("tail_band_dark", &fauna::BirdPlumage::tailBandDark)
                .def_readwrite("cap_strength", &fauna::BirdPlumage::capStrength)
                .def_readwrite("lightness_jitter", &fauna::BirdPlumage::lightnessJitter);

        // ---- params ----------------------------------------------------------
        py::class_<Flock::Params>(m, "FlockParams")
                .def(py::init<>())
                .def_static("herring_gull", &Flock::Params::herringGull,
                            "A herring gull's look, size and way of flying. Set the territory and the number after.")
                .def_readwrite("seed", &Flock::Params::seed)
                .def_readwrite("bird_count", &Flock::Params::birdCount,
                               "Hard-clamped to [0, 256]: neighbour search is O(N^2).")
                // territory
                .def_readwrite("home", &Flock::Params::home, "Centre of the loiter volume (world m); drifts at runtime.")
                .def_readwrite("roam_radius", &Flock::Params::roamRadius)
                .def_readwrite("cruise_altitude", &Flock::Params::cruiseAltitude, "m above the baked ground under home")
                .def_readwrite("altitude_spread", &Flock::Params::altitudeSpread)
                .def_readwrite("home_drift_rate", &Flock::Params::homeDriftRate)
                // species
                .def_readwrite("species", &Flock::Params::species,
                               "What the birds look like. HerringGull has its own colours and is shape.body_length long.")
                .def_readwrite("mass_kg", &Flock::Params::massKg, "drives wingbeat_hz allometrically")
                .def_readwrite("wingbeat_hz", &Flock::Params::wingbeatHz, "0 => derived from mass_kg")
                .def_readwrite("gait", &Flock::Params::gait)
                // flight
                .def_readwrite("cruise_speed", &Flock::Params::cruiseSpeed)
                .def_readwrite("min_speed", &Flock::Params::minSpeed)
                .def_readwrite("max_speed", &Flock::Params::maxSpeed)
                .def_readwrite("max_accel_along", &Flock::Params::maxAccelAlong)
                .def_readwrite("max_accel_lateral", &Flock::Params::maxAccelLateral)
                .def_readwrite("max_turn_rate", &Flock::Params::maxTurnRate)
                .def_readwrite("max_bank", &Flock::Params::maxBank)
                // boids
                .def_readwrite("neighbour_count", &Flock::Params::neighbourCount,
                               "Topological, not metric: a fixed NUMBER of nearest neighbours.")
                .def_readwrite("neighbour_radius", &Flock::Params::neighbourRadius)
                .def_readwrite("separation_distance", &Flock::Params::separationDistance)
                .def_readwrite("w_separation", &Flock::Params::wSeparation)
                .def_readwrite("w_alignment", &Flock::Params::wAlignment)
                .def_readwrite("w_cohesion", &Flock::Params::wCohesion)
                .def_readwrite("w_wander", &Flock::Params::wWander)
                .def_readwrite("w_bounds", &Flock::Params::wBounds)
                .def_readwrite("w_altitude", &Flock::Params::wAltitude)
                .def_readwrite("w_obstacle", &Flock::Params::wObstacle)
                .def_readwrite("w_ground", &Flock::Params::wGround)
                .def_readwrite("w_goal", &Flock::Params::wGoal)
                .def_readwrite("w_observer", &Flock::Params::wObserver)
                .def_readwrite("leader_fraction", &Flock::Params::leaderFraction)
                .def_readwrite("loner_fraction", &Flock::Params::lonerFraction)
                // obstacles / ground
                .def_readwrite("lookahead_time", &Flock::Params::lookaheadTime)
                .def_readwrite("obstacle_margin", &Flock::Params::obstacleMargin)
                .def_readwrite("min_ground_clearance", &Flock::Params::minGroundClearance)
                // perching
                .def_readwrite("perching", &Flock::Params::perching)
                .def_readwrite("perch_search_radius", &Flock::Params::perchSearchRadius)
                .def_readwrite("perch_interval_min", &Flock::Params::perchIntervalMin)
                .def_readwrite("perch_interval_max", &Flock::Params::perchIntervalMax)
                .def_readwrite("rest_interval_min", &Flock::Params::restIntervalMin)
                .def_readwrite("rest_interval_max", &Flock::Params::restIntervalMax)
                .def_readwrite("max_perched_fraction", &Flock::Params::maxPerchedFraction)
                .def_readwrite("perch_contagion", &Flock::Params::perchContagion)
                .def_readwrite("launch_contagion", &Flock::Params::launchContagion)
                .def_readwrite("ground_bias", &Flock::Params::groundBias)
                .def_readwrite("abort_chance", &Flock::Params::abortChance)
                // disturbance
                .def_readwrite("flight_initiation_distance", &Flock::Params::flightInitiationDistance)
                .def_readwrite("startle_wave_speed", &Flock::Params::startleWaveSpeed)
                // look
                .def_readwrite("shape", &Flock::Params::shape)
                .def_readwrite("plumage", &Flock::Params::plumage)
                .def_readwrite("size_variation", &Flock::Params::sizeVariation)
                .def_readwrite("birds_cast_shadow", &Flock::Params::birdsCastShadow)
                .def_readwrite("lod_far_distance", &Flock::Params::lodFarDistance)
                .def_readwrite("wind", &Flock::Params::wind, "world XZ; perched birds face into it");

        // ---- the flock -------------------------------------------------------
        py::class_<Flock, Mesh, std::shared_ptr<Flock>>(m, "Flock")
                .def(py::init([](const Flock::Params& p) { return Flock::create(p); }),
                     py::arg("params"),
                     "Build a flock from a FlockParams. Add it to a Scene and call "
                     "update(dt) once per frame.")
                .def(py::init([](int bird_count, const Vector3& home, float roam_radius,
                                 float cruise_altitude, float cruise_speed, bool perching,
                                 unsigned int seed) {
                         Flock::Params p;
                         p.birdCount = bird_count;
                         p.home = home;
                         p.roamRadius = roam_radius;
                         p.cruiseAltitude = cruise_altitude;
                         p.cruiseSpeed = cruise_speed;
                         p.perching = perching;
                         p.seed = seed;
                         return Flock::create(p);
                     }),
                     py::arg("bird_count") = 18, py::arg("home") = Vector3(0.f, 14.f, 0.f),
                     py::arg("roam_radius") = 42.0f, py::arg("cruise_altitude") = 14.0f,
                     py::arg("cruise_speed") = 9.0f, py::arg("perching") = true,
                     py::arg("seed") = 1337u,
                     "Convenience constructor over the handful of fields most hosts set. "
                     "For the rest, build a FlockParams and pass that instead.")
                .def("update", &Flock::update, py::arg("dt"),
                     "Advance the simulation and rebake the geometry. CALL ONCE PER FRAME. "
                     "dt is clamped internally to [0, 0.05] s; dt <= 0 is a no-op.")
                // Perching. bake_perches walks the scene for landable surfaces; the
                // async form spreads the work over frames, the blocking form does not.
                .def("bake_perches", &Flock::bakePerches, py::arg("scene_root"),
                     "Scan a scene for landable surfaces (async; poll bake_complete()).")
                .def("bake_perches_blocking", &Flock::bakePerchesBlocking, py::arg("scene_root"),
                     "Same, but finish before returning.")
                .def("bake_complete", &Flock::bakeComplete)
                .def("bake_progress", &Flock::bakeProgress)
                .def("perch_count", &Flock::perchCount)
                .def("add_perch", &Flock::addPerch,
                     py::arg("world_pos"), py::arg("world_normal"), py::arg("walkable"),
                     "Add one perch by hand, instead of (or as well as) baking.")
                // Wrapped: bound directly, std::function<bool(const Mesh&)> made
                // pybind11 pass the Mesh BY VALUE, a copy of a non-copyable type,
                // and the bake raised "return_value_policy = copy". The mesh goes
                // to Python as a reference instead; the predicate runs inside the
                // bake (begin / bake_blocking), on the calling thread.
                .def("set_perch_filter",
                     [](Flock& f, const py::object& predicate) {
                         if (predicate.is_none()) {
                             f.setPerchFilter(nullptr);
                             return;
                         }
                         // The deleter takes the GIL: the Flock may drop the
                         // predicate from a thread that does not hold it.
                         std::shared_ptr<py::function> fn(
                                 new py::function(predicate.cast<py::function>()),
                                 [](py::function* p) {
                                     py::gil_scoped_acquire gil;
                                     delete p;
                                 });
                         f.setPerchFilter([fn](const Mesh& mesh) -> bool {
                             py::gil_scoped_acquire gil;
                             return (*fn)(py::cast(const_cast<Mesh*>(&mesh),
                                                   py::return_value_policy::reference))
                                     .cast<bool>();
                         });
                     },
                     py::arg("predicate"),
                     "predicate(mesh) -> bool, deciding which meshes may be landed on "
                     "(None clears it). Applied by the next bake_perches / bake_perches_blocking.")
                // Disturbance
                .def("startle", &Flock::startle,
                     py::arg("epicentre"), py::arg("radius") = 1e9f, py::arg("strength") = 1.0f,
                     "Flush the flock away from a world point.")
                .def("set_disturbance_source", [](Flock& f, Object3D* o) { f.setDisturbanceSource(o); },
                     py::arg("source"), py::keep_alive<1, 2>(),
                     "Birds take flight when this object comes within "
                     "flight_initiation_distance. Pass None to clear.")
                .def("set_observer", [](Flock& f, Camera* c) { f.setObserver(c); },
                     py::arg("camera"), py::keep_alive<1, 2>(),
                     "Soft repulsion from the camera, so birds do not fly through the lens.")
                .def("set_wind", [](Flock& f, float x, float z) { f.setWind(Vector2(x, z)); },
                     py::arg("x"), py::arg("z"),
                     "World XZ wind direction; perched birds turn to face into it.")
                // Read-out
                .def("bird_count", &Flock::birdCount)
                .def("perched_count", &Flock::perchedCount)
                .def("flying_count", &Flock::flyingCount)
                .def("state_of", &Flock::stateOf, py::arg("i"))
                .def("role_of", &Flock::roleOf, py::arg("i"))
                .def("bird_position", &Flock::birdPosition, py::arg("i"),
                     py::return_value_policy::copy)
                .def("bird_velocity", &Flock::birdVelocity, py::arg("i"),
                     py::return_value_policy::copy)
                .def("update_count", &Flock::updateCount)
                .def("stalled_updates", &Flock::stalledUpdates)
                .def_property_readonly("params", [](Flock& f) { return f.params(); },
                                       "A COPY of the construction params (read-only).");

        // ---- the herring gull by itself ---------------------------------------
        using fauna::BirdPose;
        using fauna::Gull;

        py::class_<BirdPose>(m, "BirdPose", "How a bird is held at a moment: where it is, its wings, head, tail and legs. Flock makes one for each of its birds.")
                .def(py::init<>(), "In the air at the origin, its bill along +z, at the top of a wingbeat.")
                .def_readwrite("position", &BirdPose::pos)
                .def_readwrite("left", &BirdPose::bx, "The bird's own axes, of unit length and square to each other.")
                .def_readwrite("up", &BirdPose::by)
                .def_readwrite("ahead", &BirdPose::bz)
                .def_readwrite("scale", &BirdPose::scale)
                .def_readwrite("cycle", &BirdPose::cyclePos, "How far through a wingbeat it is, 0 to 1, the wings up at 0.")
                .def_readwrite("flap", &BirdPose::flapWeight, "How much of a wingbeat there is, 0 to 1; 0 is a glide.")
                .def_readwrite("fold", &BirdPose::perchFold, "0 to 1, the wings folded against the flanks.")
                .def_readwrite("head_yaw", &BirdPose::headYaw)
                .def_readwrite("head_pitch", &BirdPose::headPitch)
                .def_readwrite("head_roll", &BirdPose::headRoll)
                .def_readwrite("tail_spread", &BirdPose::tailSpread, "0 to 1")
                .def_readwrite("tail_pitch", &BirdPose::tailPitch)
                .def_readwrite("legs", &BirdPose::legExtend, "0 to 1, from tucked up to stretched down.")
                .def_readwrite("feet", &BirdPose::footWorld, "Where the left foot and the right one stand, if they are planted.")
                .def_readwrite("planted", &BirdPose::feetPlanted);

        py::class_<Gull, Object3D, std::shared_ptr<Gull>>(
                m, "Gull", "A herring gull that is posed by hand. All of them share one body. Flocks of FlockParams.herring_gull() make theirs by themselves.")
                .def(py::init([](float length) {
                         py::gil_scoped_release release;
                         return std::make_shared<Gull>(length);
                     }),
                     py::arg("length") = fauna::kGullLength, "length: from the tip of its bill to that of its tail (m).")
                .def("pose", [](Gull& g, const BirdPose& pose) { g.pose(pose); }, py::arg("pose"), "Puts it there, in its parent's space.")
                .def_property_readonly("level", &Gull::level, "Which level of detail shows, 0 the finest. The camera it is drawn with picks it.");

        // ---- the white-tailed eagle ------------------------------------------
        using fauna::Eagle;
        using fauna::EagleBody;
        using fauna::EagleRig;

        py::enum_<Eagle::Act>(m, "EagleAct")
                .value("Perch", Eagle::Act::Perch, "Looking about, its toes round what is at the origin.")
                .value("TakeOff", Eagle::Act::TakeOff, "From there, 6 m ahead and 1 m up.")
                .value("Land", Eagle::Act::Land, "To there, in from 6 m behind and a little above.")
                .value("Flap", Eagle::Act::Flap, "One wingbeat after the other, on the spot.")
                .value("Glide", Eagle::Act::Glide)
                .value("Fly", Eagle::Act::Fly, "A few wingbeats and a glide, in turn.");

        py::class_<EagleBody, std::shared_ptr<EagleBody>>(m, "EagleBody", "The parts of an Eagle, which several of them may share.")
                .def(py::init([](std::uint64_t seed, int texture) {
                         py::gil_scoped_release release;
                         return std::make_shared<EagleBody>(fauna::makeEagle({seed, texture}));
                     }),
                     py::arg("seed") = 0, py::arg("texture") = 3072,
                     "Takes some seconds. texture: texels to a side of the pictures of its head and of its trunk; the other ones are smaller.");

        const auto jointOf = [](const Eagle& e, const std::string& name) {
            for (int j = 0; j < EagleRig::count; ++j)
                if (e.bone(static_cast<EagleRig::Joint>(j))->name == name) return static_cast<EagleRig::Joint>(j);
            throw py::key_error(name);
        };
        py::class_<Eagle, Group, std::shared_ptr<Eagle>>(
                m, "Eagle",
                "A white-tailed eagle that perches, takes off, flies and lands. It looks along +z, and what it perches on is at the origin. "
                "act() begins something, and update(dt) once a frame moves it; the scene moves it through the air.")
                .def(py::init([](std::uint64_t seed, int texture) {
                         py::gil_scoped_release release;
                         return std::make_shared<Eagle>(fauna::EagleParams{seed, texture});
                     }),
                     py::arg("seed") = 0, py::arg("texture") = 3072, "One with a body of its own, which takes some seconds to make.")
                .def(py::init([](const std::shared_ptr<EagleBody>& body) { return std::make_shared<Eagle>(body); }), py::arg("body"))
                .def("act", &Eagle::act, py::arg("what"), "Begins with that, going over from what it does. It perches when it has landed, and flies on when it has taken off.")
                .def_property_readonly("doing", &Eagle::doing)
                .def("update", &Eagle::update, py::arg("dt"))
                .def("pose", &Eagle::pose, py::arg("what"), py::arg("seconds"), "Just as it is so many seconds into it, for a scene that keeps the time itself.")
                .def_static("length", &Eagle::length, py::arg("what"), "How long it takes until it is over or begins again (s).")
                .def("fly", &Eagle::fly, py::arg("seconds"), py::arg("stroke"), py::arg("beating"),
                     "In the air by hand: a glide that is `seconds` old, and over it a wingbeat, with the wings up at `stroke` 0 and 1, as far as `beating` "
                     "says, 0 to 1. The bones may be turned further after that.")
                .def("bone", [jointOf](const Eagle& e, const std::string& name) { return e.bone(jointOf(e, name)); }, py::arg("name"),
                     "root, head, tail, and with l_ or r_ before them shoulder, elbow, wrist, fingers, thigh and foot.")
                .def("joint", [jointOf](const Eagle& e, const std::string& name) { return e.joint(jointOf(e, name)); }, py::arg("name"),
                     "Where that bone's joint is now, in this object's frame.");

        // ---- deer ------------------------------------------------------------
        using fauna::Deer;
        using fauna::DeerBody;
        using fauna::DeerKind;
        using fauna::DeerParams;
        using fauna::DeerRig;
        py::enum_<DeerKind>(m, "DeerKind")
                .value("Stag", DeerKind::Stag, "With antlers, and a mane on its neck.")
                .value("Hind", DeerKind::Hind)
                .value("Calf", DeerKind::Calf, "Of its first summer.");
        py::enum_<Deer::Act>(m, "DeerAct")
                .value("Stand", Deer::Act::Stand, "At ease, looking about.")
                .value("Graze", Deer::Act::Graze, "Its muzzle in the grass, a step now and then.")
                .value("Watch", Deer::Act::Watch, "Neck up and still, both ears where it looks.")
                .value("Roar", Deer::Act::Roar, "A stag in the rut: neck out, mouth open.");

        using Point = std::variant<Vector3, std::array<float, 3>>;
        const auto toVector = [](const Point& p) {
            if (const auto* v = std::get_if<Vector3>(&p)) return *v;
            const auto& a = std::get<std::array<float, 3>>(p);
            return Vector3{a[0], a[1], a[2]};
        };
        using Ground = std::function<float(const Vector3&)>;
        const auto deerParams = [](DeerKind kind, std::uint64_t seed, float height, float winter, int points, int texture) {
            return DeerParams{.seed = seed, .kind = kind, .height = height, .winter = winter, .points = points, .texture = texture};
        };
        py::class_<DeerBody, std::shared_ptr<DeerBody>>(m, "DeerBody", "The parts of a Deer, which many of them may share.")
                .def(py::init([deerParams](DeerKind kind, std::uint64_t seed, float height, float winter, int points, int texture) {
                         py::gil_scoped_release release;
                         return std::make_shared<DeerBody>(fauna::makeDeer(deerParams(kind, seed, height, winter, points, texture)));
                     }),
                     py::arg("kind") = DeerKind::Stag, py::arg("seed") = 0, py::arg("height") = 0.f, py::arg("winter") = 0.35f, py::arg("points") = 12, py::arg("texture") = 2048,
                     "Takes some seconds. height: at the withers (m), 0 for what is usual for its kind. winter: its coat, from 0, the summer's, to 1. "
                     "points: of a stag's antlers, 6 to 14 on both together. texture: texels to a side of its pictures.")
                .def_readonly("height", &DeerBody::height, "At the withers (m).");

        const auto jointIn = [](const Deer& d, const std::string& name) {
            const auto& bones = d.children;
            for (std::size_t j = 0; j < DeerRig::count; ++j)
                if (bones[j]->name == name) return static_cast<DeerRig::Joint>(j);
            throw py::key_error(name);
        };
        py::class_<Deer, Group, std::shared_ptr<Deer>>(
                m, "Deer",
                "A red deer that stands, grazes, walks, trots and gallops, and plants its feet on the ground there is. At rest it looks along +z. "
                "act() and go() say what to do, one after the other, and update(dt) once a frame moves it.")
                .def(py::init([deerParams](DeerKind kind, std::uint64_t seed, float height, float winter, int points, int texture, Ground ground) {
                         py::gil_scoped_release release;
                         return std::make_shared<Deer>(deerParams(kind, seed, height, winter, points, texture), std::move(ground));
                     }),
                     py::arg("kind") = DeerKind::Stag, py::arg("seed") = 0, py::arg("height") = 0.f, py::arg("winter") = 0.35f, py::arg("points") = 12, py::arg("texture") = 2048,
                     py::arg("ground") = Ground{},
                     "One with a body of its own, which takes some seconds to make; see DeerBody. ground: how far a point is from it, below zero under it (m); "
                     "without it the ground is the plane y = 0.")
                .def(py::init([](const std::shared_ptr<DeerBody>& body, Ground ground, std::uint64_t seed) { return std::make_shared<Deer>(body, std::move(ground), seed); }),
                     py::arg("body"), py::arg("ground") = Ground{}, py::arg("seed") = 0,
                     "One of many with the same body. seed is for what it does by itself, so that no two do it at once.")
                .def("place", [toVector](Deer& d, const Point& at, const Point& heading) { d.place(toVector(at), toVector(heading)); },
                     py::arg("at") = std::array<float, 3>{0.f, 0.f, 0.f}, py::arg("heading") = std::array<float, 3>{0.f, 0.f, 1.f},
                     "Puts it there at once, on the ground, and forgets what it was to do.")
                .def("act", [](Deer& d, Deer::Act what, float seconds) { d.act(what, seconds); }, py::arg("what"), py::arg("seconds"),
                     "What to do next, after all that was asked for before. When there is no more it goes on with the last thing.")
                .def("go", [toVector](Deer& d, const std::vector<Point>& way, float speed) {
                         std::vector<Vector3> to(way.size());
                         std::ranges::transform(way, to.begin(), toVector);
                         d.go(to, speed); }, py::arg("way"), py::arg("speed") = 1.2f,
                     "Through these places at that speed (m/s): it walks up to about 2, trots up to about 5 and gallops beyond.")
                .def("clear", &Deer::clear, "Drops all that is left to do.")
                .def_property_readonly("busy", &Deer::busy)
                .def("watch", [toVector](Deer& d, const std::optional<Point>& what) { d.watch(what ? std::optional(toVector(*what)) : std::nullopt); }, py::arg("what"),
                     "Something for it to keep an eye on; None, and it looks about by itself.")
                .def("update", &Deer::update, py::arg("dt"))
                .def_property_readonly("speed", &Deer::speed, "How fast it goes (m/s).")
                .def("joint", [jointIn](const Deer& d, const std::string& name) { return d.joint(jointIn(d, name)); }, py::arg("name"),
                     "Where a bone's joint is now, in this object's frame: pelvis, chest, head, tail, l_hoof, r_hind_hoof and so on, as its bones are named.");

        // ---- butterflies -----------------------------------------------------
        using fauna::Butterflies;
        using fauna::ButterfliesParams;
        using fauna::Butterfly;
        using fauna::ButterflyFlower;
        using fauna::ButterflyPose;
        using fauna::ButterflySpecies;
        using fauna::ButterflyState;
        using fauna::ButterflyTraits;

        py::enum_<ButterflySpecies>(m, "ButterflySpecies", "Seven butterflies of a Norwegian summer.")
                .value("Peacock", ButterflySpecies::Peacock)
                .value("SmallTortoiseshell", ButterflySpecies::SmallTortoiseshell)
                .value("RedAdmiral", ButterflySpecies::RedAdmiral)
                .value("Swallowtail", ButterflySpecies::Swallowtail)
                .value("Brimstone", ButterflySpecies::Brimstone)
                .value("LargeWhite", ButterflySpecies::LargeWhite)
                .value("CommonBlue", ButterflySpecies::CommonBlue);
        py::class_<ButterflyTraits>(m, "ButterflyTraits", "What a species is like.")
                .def_property_readonly("name", [](const ButterflyTraits& t) { return std::string(t.name); }, "In English.")
                .def_readonly("span", &ButterflyTraits::span, "Wing tip to wing tip, spread flat (m).")
                .def_readonly("beat", &ButterflyTraits::beat, "Wingbeats a second.")
                .def_readonly("speed", &ButterflyTraits::speed, "It flies at about (m/s).")
                .def_readonly("glide", &ButterflyTraits::glide, "The share of its flight it glides.")
                .def_readonly("basks", &ButterflyTraits::basks, "Sits with its wings spread; else they stay shut when it rests.")
                .def_readonly("quivers", &ButterflyTraits::quivers, "Keeps its wings going while it feeds.");
        m.def("butterfly_traits", [](ButterflySpecies s) { return fauna::butterflyTraits(s); }, py::arg("species"));

        py::class_<ButterflyPose>(m, "ButterflyPose", "How a butterfly holds itself.")
                .def(py::init([](float raise, float hindRaise, float sweep, float hindSweep, float twist, float legs, float proboscis) {
                         return ButterflyPose{raise, hindRaise, sweep, hindSweep, twist, legs, proboscis};
                     }),
                     py::arg("raise_") = 0.f, py::arg("hind_raise") = 0.f, py::arg("sweep") = 0.f, py::arg("hind_sweep") = 0.f, py::arg("twist") = 0.f,
                     py::arg("legs") = 1.f, py::arg("proboscis") = 0.f)
                .def_readwrite("raise_", &ButterflyPose::raise, "The forewings' angle over the flat (rad): 0 spread, 1.55 shut over the back.")
                .def_readwrite("hind_raise", &ButterflyPose::hindRaise)
                .def_readwrite("sweep", &ButterflyPose::sweep, "The forewings swung forward (rad).")
                .def_readwrite("hind_sweep", &ButterflyPose::hindSweep)
                .def_readwrite("twist", &ButterflyPose::twist, "The wings turned about their length, the leading edge down (rad).")
                .def_readwrite("legs", &ButterflyPose::legs, "Let down from 0.5 up, drawn up under it below.")
                .def_readwrite("proboscis", &ButterflyPose::proboscis, "0 rolled up, 1 out and down to what it stands on.");
        m.def("butterfly_beat", &fauna::butterflyBeat, py::arg("species"), py::arg("phase"), py::arg("glide") = 0.f,
              "The wings as they are `phase` of the way through a beat (0 at the top of the stroke), flying; `glide` from 0, beating, "
              "to 1, held still in a shallow V.");

        py::class_<Butterfly, Object3D, std::shared_ptr<Butterfly>>(
                m, "Butterfly",
                "One butterfly, its wings painted both sides, to pose and to place. It faces +z, and the origin is the middle of its thorax.")
                .def(py::init([](ButterflySpecies species) {
                         py::gil_scoped_release release;
                         return Butterfly::create(species);
                     }),
                     py::arg("species") = ButterflySpecies::Peacock)
                .def("pose", &Butterfly::pose, py::arg("pose"))
                .def_property_readonly("species", &Butterfly::species)
                .def_property_readonly("stand", [](const Butterfly& b) { return b.body().stand; }, "How high its thorax is over its feet (m).");

        py::class_<ButterflyFlower>(m, "ButterflyFlower", "A place for a butterfly to sit.")
                .def(py::init([toVector](const Point& position, const Point& normal, bool nectar) { return ButterflyFlower{toVector(position), toVector(normal), nectar}; }),
                     py::arg("position"), py::arg("normal") = std::array<float, 3>{0.f, 1.f, 0.f}, py::arg("nectar") = true)
                .def_readwrite("position", &ButterflyFlower::position, "Where its feet go.")
                .def_readwrite("normal", &ButterflyFlower::normal, "Up from there.")
                .def_readwrite("nectar", &ButterflyFlower::nectar, "It feeds there; else it only rests.");
        py::enum_<ButterflyState>(m, "ButterflyState")
                .value("Flying", ButterflyState::Flying)
                .value("Landing", ButterflyState::Landing, "Making for a flower.")
                .value("Settled", ButterflyState::Settled, "Sitting on it.")
                .value("Dancing", ButterflyState::Dancing, "Spiralling up round another.");
        py::class_<Butterflies::Flier>(m, "ButterflyFlier", "One of Butterflies, as it is now.")
                .def_readonly("position", &Butterflies::Flier::position)
                .def_readonly("velocity", &Butterflies::Flier::velocity)
                .def_readonly("rotation", &Butterflies::Flier::rotation)
                .def_readonly("species", &Butterflies::Flier::species)
                .def_readonly("state", &Butterflies::Flier::state)
                .def_readonly("pose", &Butterflies::Flier::pose)
                .def_readonly("size", &Butterflies::Flier::size, "Against the species' usual.")
                .def_readonly("flower", &Butterflies::Flier::flower, "The one it sits on or makes for, or -1.");

        py::class_<Butterflies, Object3D, std::shared_ptr<Butterflies>>(
                m, "Butterflies",
                "Butterflies that fly about a meadow by themselves: they flutter and glide, feed on flowers, and spiral up round each "
                "other. set_flowers() says where they may sit, and update(dt) once a frame flies them.")
                .def(py::init([toVector](int count, const std::vector<ButterflySpecies>& species, const Point& center, float radius, float height, std::uint32_t seed) {
                         const ButterfliesParams params{count, species, toVector(center), radius, height, seed};
                         py::gil_scoped_release release;
                         return Butterflies::create(params);
                     }),
                     py::arg("count") = 30, py::arg("species") = std::vector<ButterflySpecies>{}, py::arg("center") = std::array<float, 3>{0.f, 0.f, 0.f},
                     py::arg("radius") = 6.f, py::arg("height") = 1.4f, py::arg("seed") = 1,
                     "species: those that fly here, in turn; empty, all seven. center and radius: the ground they keep to. "
                     "height: the highest they wander over it (m).")
                .def("set_ground", &Butterflies::setGround, py::arg("height"), "height(x, z) of the ground. None: flat, at center's y.")
                .def("set_flowers", &Butterflies::setFlowers, py::arg("flowers"))
                .def("update", &Butterflies::update, py::arg("dt"))
                .def("startle", [toVector](Butterflies& b, const Point& from, float radius) { b.startle(toVector(from), radius); }, py::arg("from_"), py::arg("radius") = 1.f,
                     "Puts up those within radius of the point and sends them away from it.")
                .def("settle", &Butterflies::settle, py::arg("i"), py::arg("flower"), "Puts one at rest on a flower now, for a picture.")
                .def("__len__", &Butterflies::count)
                .def("flier", [](const Butterflies& b, int i) {
                         if (i < 0 || i >= b.count()) throw py::index_error();
                         return b.flier(i);
                     },
                     py::arg("i"));
    }

}// namespace threepp_py
