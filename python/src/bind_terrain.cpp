#include "bindings.hpp"
#include "list_copies.hpp"

#include "threepp/constants.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/Corridors.hpp"
#include "threepp/extras/terrain/GeoScene.hpp"
#include "threepp/extras/terrain/MountainBackdrop.hpp"
#include "threepp/extras/terrain/Rock.hpp"
#include "threepp/extras/terrain/TerrainGenerator.hpp"
#include "threepp/extras/terrain/Tunnel.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/textures/Texture.hpp"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace threepp_py {

    static std::array<float, 3> to_rgb(const std::vector<float>& c) {
        if (c.size() != 3) throw py::value_error("a colour is (r, g, b), got " + std::to_string(c.size()) + " values");
        return {c[0], c[1], c[2]};
    }

    // Places on the map: Vector3s, (x, z) pairs or (x, y, z) triples, in a list or the rows of an array.
    static std::vector<threepp::Vector3> to_places(const py::iterable& points) {
        std::vector<threepp::Vector3> out;
        for (const auto& p : points) {
            if (py::isinstance<threepp::Vector3>(p)) {
                out.push_back(p.cast<threepp::Vector3>());
                continue;
            }
            const auto v = p.cast<std::vector<float>>();
            if (v.size() == 2) out.emplace_back(v[0], 0.f, v[1]);
            else if (v.size() == 3) out.emplace_back(v[0], v[1], v[2]);
            else throw py::value_error("a place is (x, z) or (x, y, z), got " + std::to_string(v.size()) + " values");
        }
        return out;
    }

    // Corridors over a height function written in Python. It is called from worker threads, which must not throw: the
    // first exception waits here until the call that led to it is back.
    struct PyCorridors: threepp::terrain::Corridors {

        struct Failed {
            std::atomic<bool> any = false;
            std::mutex mutex;
            std::exception_ptr first;

            void raise() {
                if (!any) return;
                any = false;
                std::rethrow_exception(std::exchange(first, nullptr));
            }
        };
        std::shared_ptr<Failed> failed = std::make_shared<Failed>();

        explicit PyCorridors(const threepp::Mesh& terrain): Corridors(terrain) {}

        PyCorridors(std::function<float(float, float)> height, float cell): PyCorridors(std::make_shared<Failed>(), std::move(height), cell) {}

        // What it gave until then is not what the land is like.
        void raise() const {
            if (!failed->any) return;
            layAgain();
            failed->raise();
        }

        // `f` without the GIL.
        template<class F>
        auto run(F&& f) const {
            const auto call = [&] {
                try {
                    py::gil_scoped_release nogil;
                    return f();
                } catch (...) {
                    raise();
                    throw;
                }
            };
            if constexpr (std::is_void_v<decltype(f())>) {
                call();
                raise();
            } else {
                auto out = call();
                raise();
                return out;
            }
        }

    private:
        PyCorridors(std::shared_ptr<Failed> slot, std::function<float(float, float)> height, float cell)
            : Corridors([slot, height = std::move(height)](float x, float z) {
                  if (slot->any) return 0.f;
                  try {
                      return height(x, z);
                  } catch (...) {
                      const std::lock_guard lock(slot->mutex);
                      if (!slot->first) slot->first = std::current_exception();
                      slot->any = true;
                      return 0.f;
                  }
              }, cell),
              failed(std::move(slot)) {}
    };

    static void init_corridors(py::module_& m) {

        using namespace threepp;
        using namespace threepp::terrain;

        py::enum_<Junction>(m, "Junction", "How a road's traffic enters the earlier roads it meets, which is what the marks there tell.")
                .value("Auto",     Junction::Auto,     "GiveWay for a road wide enough to have lines, Driveway for a gravel or a narrow one.")
                .value("GiveWay",  Junction::GiveWay,  "A row of teeth.")
                .value("Stop",     Junction::Stop,     "A broad line.")
                .value("Equal",    Junction::Equal,    "No priority, give way to the right: every centre line breaks.")
                .value("Driveway", Junction::Driveway, "The earlier road's lines run on past it.");

        py::enum_<Sign>(m, "Sign", "The signs along the roads of Corridors, as Norway has them.")
                .value("BendRight",  Sign::BendRight,  "A sharp bend.")
                .value("BendLeft",   Sign::BendLeft)
                .value("BendsRight", Sign::BendsRight, "Several, the first of them to the right.")
                .value("BendsLeft",  Sign::BendsLeft)
                .value("GiveWay",    Sign::GiveWay)
                .value("Stop",       Sign::Stop)
                .value("Priority",   Sign::Priority,   "Those on side roads give way.")
                .value("SpeedLimit", Sign::SpeedLimit)
                .value("Roundabout", Sign::Roundabout)
                .value("Crossing",   Sign::Crossing,   "Pedestrians.")
                .value("ArrowRight", Sign::ArrowRight, "Round a bend to the right.")
                .value("ArrowLeft",  Sign::ArrowLeft);

        py::class_<RoadSign>(m, "RoadSign", "A sign that Corridors put up.")
                .def_readonly("sign",     &RoadSign::sign)
                .def_readonly("speed",    &RoadSign::speed,    "km/h, of a speed limit.")
                .def_readonly("road",     &RoadSign::road,     "The road whose traffic it is for.")
                .def_readonly("width",    &RoadSign::width,    "Metres.")
                .def_readonly("height",   &RoadSign::height,   "Metres.")
                .def_readonly("position", &RoadSign::position, "The middle of its face.")
                .def_readonly("facing",   &RoadSign::facing,   "The way the face looks, level.")
                .def("__repr__", [](const RoadSign& s) {
                    return "<RoadSign " + py::str(py::cast(s.sign).attr("name")).cast<std::string>() + " on road " + std::to_string(s.road) + ">";
                });

        py::class_<RoadTunnel>(m, "RoadTunnel", "A tunnel that Corridors dug.")
                .def_readonly("road",   &RoadTunnel::road, "The road that goes through it.")
                .def_readonly("length", &RoadTunnel::length)
                .def_property_readonly("openings", [](const RoadTunnel& t) { return t.openings; }, "Both, on the road's surface in its middle.")
                .def_property_readonly("inward",   [](const RoadTunnel& t) { return t.inward; }, "The way from each into the hill, level.")
                .def("__repr__", [](const RoadTunnel& t) {
                    return "<RoadTunnel of " + std::to_string(std::lround(t.length)) + " m on road " + std::to_string(t.road) + ">";
                });

        py::enum_<Passage>(m, "Passage", "How something gets over a stream.")
                .value("Culvert", Passage::Culvert, "A pipe under a road or a walkway.")
                .value("Bridge",  Passage::Bridge)
                .value("Logs",    Passage::Logs,    "Split ones, side by side, for a trail.");

        py::class_<StreamCrossing>(m, "StreamCrossing", "Where something goes over a stream of Corridors.")
                .def_readonly("passage",   &StreamCrossing::passage)
                .def_readonly("stream",    &StreamCrossing::stream)
                .def_readonly("way",       &StreamCrossing::way,       "The road or the walkway, or the trail.")
                .def_readonly("is_trail",  &StreamCrossing::isTrail)
                .def_readonly("position",  &StreamCrossing::position,  "On its surface, over the middle of the stream.")
                .def_readonly("span",      &StreamCrossing::span,      "Of a bridge from abutment to abutment, of logs their length, of a culvert the pipe's inner diameter.")
                .def_readonly("clearance", &StreamCrossing::clearance, "From the water, as it usually runs, up to what is over it.")
                .def("__repr__", [](const StreamCrossing& c) {
                    return "<StreamCrossing " + py::str(py::cast(c.passage).attr("name")).cast<std::string>() + " of " + (c.isTrail ? "trail " : "road ") +
                           std::to_string(c.way) + " over stream " + std::to_string(c.stream) + ">";
                });

        const auto tunnelOptions = [](float headroom, float verge, float concrete, float wet, float lampSpacing, const Color& lampColor,
                                      float lampIntensity, std::uint64_t seed) {
            return TunnelOptions{headroom, verge, concrete, wet, lampSpacing, lampColor, lampIntensity, seed};
        };

        py::class_<Tunnel, Group, std::shared_ptr<Tunnel>>(
                m, "Tunnel",
                "A road tunnel blown through rock, with sprayed concrete, kerbs, lamps and cables, each end a pipe of concrete cut "
                "off along the slope of the hill. Corridors.add_tunnel() makes one for a road through a hill; by itself it is for "
                "ground of your own.")
                .def(py::init([tunnelOptions](const py::iterable& middle, const std::vector<float>& bank, float width, float headroom, float verge,
                                              float concrete, float wet, float lampSpacing, const Color& lampColor, float lampIntensity, std::uint64_t seed) {
                         const auto options = tunnelOptions(headroom, verge, concrete, wet, lampSpacing, lampColor, lampIntensity, seed);
                         const Tunnel::Road road{to_places(middle), bank, width};
                         py::gil_scoped_release nogil;// the rock is made on the thread pool
                         return Tunnel::create(road, options);
                     }),
                     py::arg("middle"), py::kw_only(), py::arg("bank") = std::vector<float>{}, py::arg("width") = 6.5f,
                     py::arg("headroom") = 4.6f, py::arg("verge") = 1.f, py::arg("concrete") = 0.4f, py::arg("wet") = 0.4f,
                     py::arg("lamp_spacing") = 15.f, py::arg("lamp_color") = Color(1.f, 0.56f, 0.2f), py::arg("lamp_intensity") = 1.f, py::arg("seed") = 1,
                     "middle is the road's surface from one opening to the other, (x, y, z), bank at each of these the metres it goes "
                     "up for each metre to the right (none: level), width that of the asphalt. The rest as in Corridors.add_tunnel().")
                .def_property_readonly("length", &Tunnel::length)
                .def_property_readonly("lamps", [](const Tunnel& t) { return t.lamps(); }, "Middles of the lamps' lower faces.")
                .def("set_lamp_intensity", &Tunnel::setLampIntensity, py::arg("intensity"))
                .def("create_lights", &Tunnel::createLights,
                     "Lights that shine as the lamps do now, for GLRenderer. VulkanRenderer lights the tunnel from the lamps themselves.");

        using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

        // The arrays' worth of `f` at each (x, z).
        const auto each = [](const PyCorridors& c, const py::array& ax, const py::array& az, auto zero, auto f) {
            const Array x = Array::ensure(ax), z = Array::ensure(az);
            if (!x || !z) throw py::error_already_set();
            if (x.ndim() != z.ndim() || !std::equal(x.shape(), x.shape() + x.ndim(), z.shape())) throw py::value_error("x and z differ in shape");
            py::array_t<decltype(zero)> out(std::vector<py::ssize_t>(x.shape(), x.shape() + x.ndim()));
            const float *px = x.data(), *pz = z.data();
            auto* to = out.mutable_data();
            const py::ssize_t n = x.size();
            c.run([&] {
                for (py::ssize_t i = 0; i < n; ++i) to[i] = f(px[i], pz[i]);
            });
            return out;
        };

        py::class_<PyCorridors>(m, "Corridors",
                              "Roads, walkways, forest trails, streams and pole lines across a terrain, and what they do to the land they cross. A road is given as a "
                              "few points on the map and finds its own level; the ground is graded to it with slopes and no walls, "
                              "the marks and signs are laid out where roads meet, guardrails stand along the drops, tunnels go "
                              "through hills, bridges and pipes over streams, and the trees in the way go.\n\n"
                              "    land = tp.Corridors(terrain)\n"
                              "    road = land.add_road([(-150, 20), (-20, -30), (150, 40)])\n"
                              "    land.add_pole_line(land.beside(road, 7, 40))\n"
                              "    land.add_walkway([(-20, -30), (10, 40), (60, 60)])\n"
                              "    land.add_trail([(60, 60), (140, 120)], trees=places)\n"
                              "    land.shape(terrain)\n"
                              "    land.clear(forest)\n"
                              "    scene.add(land.build())")
                .def(py::init<const Mesh&>(), py::arg("terrain"),
                     "Over the land as this mesh has it now: a grid of vertices along x and z, as TerrainGenerator makes it.")
                .def(py::init<std::function<float(float, float)>, float>(), py::arg("height"), py::arg("cell") = 1.f,
                     "Over the land as height(x, z) gives it. cell is how far apart the vertices of a terrain you bring to "
                     "height_at() yourself are; shape() makes its own fine enough.")
                .def("add_road", [](PyCorridors& c, const py::iterable& points, float width, float shoulder, bool gravel, bool oneWay,
                                    float wear, Junction junction, float cornerRadius, float maxGrade, float minRadius,
                                    float crestRadius, float cutAngle, float fillAngle, float clearing, const std::optional<float>& lowest,
                                    int speedLimit, bool guardrails, bool signs) {
                         RoadOptions o;
                         o.width = width;
                         o.shoulder = shoulder;
                         o.gravel = gravel;
                         o.oneWay = oneWay;
                         o.wear = wear;
                         o.junction = junction;
                         o.cornerRadius = cornerRadius;
                         o.maxGrade = maxGrade;
                         o.minRadius = minRadius;
                         o.crestRadius = crestRadius;
                         o.cutAngle = cutAngle;
                         o.fillAngle = fillAngle;
                         o.clearing = clearing;
                         if (lowest) o.lowest = *lowest;
                         o.speedLimit = speedLimit;
                         o.guardrails = guardrails;
                         o.signs = signs;
                         const auto places = to_places(points);
                         return c.run([&] { return c.addRoad(places, o); });
                     },
                     py::arg("points"), py::kw_only(), py::arg("width") = 6.5f, py::arg("shoulder") = 0.8f, py::arg("gravel") = false,
                     py::arg("one_way") = false, py::arg("wear") = 0.5f, py::arg("junction") = Junction::Auto,
                     py::arg("corner_radius") = 7.f, py::arg("max_grade") = 0.09f, py::arg("min_radius") = 18.f,
                     py::arg("crest_radius") = 250.f, py::arg("cut_angle") = 34.f, py::arg("fill_angle") = 30.f,
                     py::arg("clearing") = 3.f, py::arg("lowest") = py::none(), py::arg("speed_limit") = 60,
                     py::arg("guardrails") = true, py::arg("signs") = true,
                     "Through the points, (x, z) or (x, y, z) with y not used. Ending on the point it starts from, the road is a "
                     "circuit; one_way makes a roundabout of that. A road that ends on another gives way to it as junction says, "
                     "whichever was added first; of two that cross the later one does; and of several that end at one spot the two "
                     "that go straightest on run through. Add all roads before you ask for anything: they are laid out "
                     "together, when something first is. Lengths in metres, angles in degrees, max_grade in metres up per "
                     "metre along; lowest is a height its asphalt stays above, over water. speed_limit, in km/h, decides which drops "
                     "get a guardrail, which bends a sign and how wide a bend in a tunnel is. Returns the road's number.")
                .def("add_walkway", [](PyCorridors& c, const py::iterable& points, float width, bool gravel, bool crossings, float maxGrade,
                                       float minRadius, float sideAngle, float clearing, const std::optional<float>& lowest) {
                         WalkwayOptions o{width, gravel, crossings, maxGrade, minRadius, sideAngle, clearing};
                         if (lowest) o.lowest = *lowest;
                         const auto places = to_places(points);
                         return c.run([&] { return c.addWalkway(places, o); });
                     },
                     py::arg("points"), py::kw_only(), py::arg("width") = 3.f, py::arg("gravel") = false, py::arg("crossings") = true,
                     py::arg("max_grade") = 1.f / 12.f, py::arg("min_radius") = 8.f, py::arg("side_angle") = 33.7f, py::arg("clearing") = 1.f,
                     py::arg("lowest") = py::none(),
                     "A narrow road for those on foot, asphalt or, with gravel, stone dust. It gives way to every road, whichever was added "
                     "first, and with crossings there is a zebra crossing where it goes over a road with asphalt and a limit of 50 km/h or "
                     "less. The measures are those of the Norwegian guide for walkways: 2.5 to 4 m wide, no steeper than 1:12, or 1:20 "
                     "for a wheelchair. Returns its number, which is one among the roads': beside() finds places for its lamps, "
                     "centreline() its middle.")
                .def("add_trail", [](PyCorridors& c, const py::iterable& points, float width, float wander, float maxGrade, float clearing,
                                     const std::optional<py::iterable>& trees, const std::optional<float>& lowest) {
                         TrailOptions o{width, wander, maxGrade, clearing};
                         if (trees) o.trees = to_places(*trees);
                         if (lowest) o.lowest = *lowest;
                         const auto places = to_places(points);
                         return c.run([&] { return c.addTrail(places, o); });
                     },
                     py::arg("points"), py::kw_only(), py::arg("width") = 0.8f, py::arg("wander") = 1.f, py::arg("max_grade") = 0.2f,
                     py::arg("clearing") = 0.6f, py::arg("trees") = py::none(), py::arg("lowest") = py::none(),
                     "A forest trail, worn into the soil by those who walk there. It finds its own way from each point to the next: along a "
                     "slope rather than up it, to and fro where it would be steeper than max_grade, and round the trees, whose "
                     "places are (x, z) or (x, y, z) and whose roots lie across it where they stand close. wander is how much it winds "
                     "besides; 0 takes it evenly through the points, whatever is there. width is of what is worn bare, about. Given on a "
                     "road, a walkway or another trail it begins or ends there, else it is lost in the wood. lowest keeps it above a "
                     "lake or the sea. Returns the trail's number, counted apart from the roads'.")
                .def("trail", [](const PyCorridors& c, int number) { return c.run([&] { return c.trail(number); }); }, py::arg("number"),
                     "The middle of a trail, a point for about every half metre, y the height of its surface.")
                .def("add_stream", [](PyCorridors& c, const py::iterable& points, float width, float depth, float bank, float bankAngle, float wander,
                                      float flow, float stones, float clearing, std::optional<float> mouth) {
                         StreamOptions o;
                         o.width = width;
                         o.depth = depth;
                         o.bank = bank;
                         o.bankAngle = bankAngle;
                         o.wander = wander;
                         o.flow = flow;
                         o.stones = stones;
                         o.clearing = clearing;
                         if (mouth) o.mouth = *mouth;
                         const auto places = to_places(points);
                         return c.run([&] { return c.addStream(places, o); });
                     },
                     py::arg("points"), py::kw_only(), py::arg("width") = 2.f, py::arg("depth") = 0.35f, py::arg("bank") = 0.45f,
                     py::arg("bank_angle") = 35.f, py::arg("wander") = 1.f, py::arg("flow") = 0.f, py::arg("stones") = 1.f,
                     py::arg("clearing") = 0.8f, py::arg("mouth") = py::none(),
                     "A stream, from its source on down. It finds the lowest way from each point to the next and digs its own bed there, never "
                     "uphill: pools and riffles, and runs between stones with a fall now and then where it is steep. What crosses it gets over it: a road on a bridge, or "
                     "over a pipe where the stream is small, a walkway on a footbridge, a trail on logs. width and depth are of the water as it "
                     "usually runs, flow in m^3/s (0: what fills such a bed), stones how many lie in it, mouth the level of the lake or the "
                     "sea it runs out into. river() gives its water. Returns the stream's number.")
                .def("stream", [](const PyCorridors& c, int number) { return c.run([&] { return c.stream(number); }); }, py::arg("number"),
                     "The middle of a stream, a point for about every quarter of a metre, y the water's surface as it usually is.")
                .def("stream_crossings", [](const PyCorridors& c) { return c.run([&] { return c.streamCrossings(); }); },
                     "Where roads, walkways and trails go over the streams.")
                .def("river", [](const PyCorridors& c, int stream, const py::iterable& obstacles, const std::shared_ptr<Material>& material) {
                         std::vector<std::shared_ptr<Object3D>> kept;
                         for (const auto& o : obstacles) kept.push_back(as_object3d(o));
                         std::vector<Object3D*> given;
                         for (const auto& o : kept) given.push_back(o.get());
                         return c.run([&] { return c.river(stream, given, material); });
                     }, py::arg("stream"), py::arg("obstacles") = py::tuple(), py::arg("material") = py::none(),
                     "The water of a stream, running already: add it to the scene and step() it every frame. It goes through the pipes, and round "
                     "the stones that build() makes and whatever else is given as obstacles. Call it when all roads are there.")
                .def("add_crossing", [](PyCorridors& c, int road, const py::iterable& place) {
                         c.addCrossing(road, to_places(py::make_tuple(place)).front());
                     }, py::arg("road"), py::arg("place"), "A zebra crossing over a road, where it passes nearest to place.")
                .def("add_crossing", [](PyCorridors& c, int road, const Vector3& place) { c.addCrossing(road, place); },
                     py::arg("road"), py::arg("place"))
                .def("add_tunnel", [tunnelOptions](PyCorridors& c, int road, const py::handle& from, const py::handle& to, float headroom, float verge,
                                                   float concrete, float wet, float lampSpacing, const Color& lampColor, float lampIntensity, std::uint64_t seed) {
                         const auto places = to_places(py::make_tuple(from, to));
                         c.addTunnel(road, places[0], places[1], tunnelOptions(headroom, verge, concrete, wet, lampSpacing, lampColor, lampIntensity, seed));
                     },
                     py::arg("road"), py::arg("start"), py::arg("end"), py::kw_only(), py::arg("headroom") = 4.6f, py::arg("verge") = 1.f,
                     py::arg("concrete") = 0.4f, py::arg("wet") = 0.4f, py::arg("lamp_spacing") = 15.f, py::arg("lamp_color") = Color(1.f, 0.56f, 0.2f),
                     py::arg("lamp_intensity") = 1.f, py::arg("seed") = 1,
                     "Take a road through the hill between two places near it, on a circuit the one the road comes to first as start. "
                     "Best give the foot of the hill on this side and on that: up to there the road follows the ground, it opens where "
                     "the hill first covers it, and only shape() opens a terrain there. The road goes through as the Norwegian rules "
                     "for tunnels want it, straight or in one even bend, wide enough for its speed_limit, from well before the one "
                     "opening to well behind the other, and no steeper than 5 percent. Points that would have it wind there only say "
                     "about where it goes. Another road can pass over the hill and meets this one no more. headroom is free out to "
                     "the road's edges, verge goes from there to the wall, concrete is how much of the rock is sprayed and wet how "
                     "much water comes through, 0 to 1; lamp_spacing 0 leaves out the lamps. VulkanRenderer lights the tunnel from "
                     "its lamps, for GLRenderer add Tunnel.create_lights(). ValueError when the roads are laid out, if the hill is "
                     "too low, the road turns too much for one such bend or another one meets it in the tunnel.")
                .def("tunnels", [](const PyCorridors& c) { return c.run([&] { return c.tunnels(); }); }, "The tunnels as they are dug now.")
                .def("guardrails", [](const PyCorridors& c) { return c.run([&] { return c.guardrails(); }); },
                     "The middle of each guardrail's beam from end to end, a point for about every metre, for the roads as they are now.")
                .def("signs", [](const PyCorridors& c) { return c.run([&] { return c.signs(); }); }, "The signs beside the roads as they are now.")
                .def("add_pole_line", [](PyCorridors& c, const py::iterable& points, float height, float spacing, int wires, float sag,
                                         float headroom, float clearing, float undergrowth) {
                         PoleLineOptions o;
                         o.height = height;
                         o.spacing = spacing;
                         o.wires = wires;
                         o.sag = sag;
                         o.headroom = headroom;
                         o.clearing = clearing;
                         o.undergrowth = undergrowth;
                         const auto places = to_places(points);
                         return c.run([&] { return c.addPoleLine(places, o); });
                     },
                     py::arg("points"), py::kw_only(), py::arg("height") = 8.f, py::arg("spacing") = 45.f, py::arg("wires") = 4,
                     py::arg("sag") = 0.018f, py::arg("headroom") = 4.5f, py::arg("clearing") = 4.f, py::arg("undergrowth") = 2.f,
                     "Straight from point to point with a pole at each and as many between as the spacing takes. Trees within "
                     "clearing metres go, plants lower than undergrowth stay. One wire is a cable on the poles themselves, more "
                     "hang from crossarms. Returns the line's number.")
                .def("beside", [](const PyCorridors& c, int road, float offset, float spacing) {
                         return c.run([&] { return c.beside(road, offset, spacing); });
                     }, py::arg("road"), py::arg("offset"), py::arg("spacing"),
                     "Places along a road, offset metres to the right of its middle (below 0: to the left) and spacing apart.")
                .def("centreline", [](const PyCorridors& c, int road) { return c.run([&] { return c.centreline(road); }); }, py::arg("road"),
                     "The middle of a road, a point for about every metre, y the height of its surface.")
                .def("poles", [](const PyCorridors& c, int line) { return c.run([&] { return c.poles(line); }); }, py::arg("line"), "The feet of a line's poles.")
                // Arrays first: one of a single element would pass for a number.
                .def("height_at", [each](const PyCorridors& c, const py::array& x, const py::array& z) {
                         return each(c, x, z, 0.f, [&](float a, float b) { return c.heightAt(a, b); });
                     }, py::arg("x"), py::arg("z"),
                     "The ground with the roads, trails and streams in it; arrays give an array. Under these it is a little below the surface.")
                .def("height_at", [](const PyCorridors& c, float x, float z) { return c.run([&] { return c.heightAt(x, z); }); },
                     py::arg("x"), py::arg("z"))
                .def("blocks", [each](const PyCorridors& c, const py::array& x, const py::array& z, float height) {
                         return each(c, x, z, false, [&](float a, float b) { return c.blocks(a, b, height); });
                     }, py::arg("x"), py::arg("z"), py::arg("height"),
                     "Whether a plant height metres tall cannot stand here; arrays give an array. It cannot on a road or a trail or in a stream, nor, unless "
                     "it is low, in a cleared strip, inside a roundabout or on ground that was dug away or filled.")
                .def("blocks", [](const PyCorridors& c, float x, float z, float height) { return c.run([&] { return c.blocks(x, z, height); }); },
                     py::arg("x"), py::arg("z"), py::arg("height"))
                .def("shape", [](const PyCorridors& c, Mesh& terrain) { c.run([&] { c.shape(terrain); }); }, py::arg("terrain"),
                     "Bring a terrain to the new ground, with its normals and bounds. Where its vertices are too far apart for a "
                     "road or a trail it gets finer cells along it, in a new geometry. Can be called again after more roads.")
                .def("paint", [](const PyCorridors& c, const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& albedo, float worldSize) {
                         if (albedo.ndim() != 3 || albedo.shape(0) != albedo.shape(1) || albedo.shape(2) != 4) {
                             throw py::value_error("the albedo map is not an array of shape (size, size, 4)");
                         }
                         const auto size = static_cast<int>(albedo.shape(0));
                         std::vector<unsigned char> pixels(albedo.data(), albedo.data() + albedo.size());
                         c.run([&] { c.paint(pixels, size, worldSize); });
                         py::array_t<uint8_t> out({size, size, 4});
                         std::memcpy(out.mutable_data(), pixels.data(), pixels.size());
                         return out;
                     }, py::arg("albedo"), py::arg("world_size"),
                     "The albedo map with what the work leaves on the ground: gravel along the roads and streams, soil and rock on fresh "
                     "slopes, trodden earth along the trails. RGBA8 of shape (size, size, 4), as TerrainGenerator.bake_surface_maps gives it.")
                .def("clear", [](const PyCorridors& c, const py::handle& plants) {
                         const auto object = as_object3d(plants);
                         return c.run([&] { return c.clear(*object); });
                     }, py::arg("plants"),
                     "Take the plants that blocks() says no to out of every InstancedMesh in and under plants, and put the others on "
                     "the new ground. Trunk and crown at one place go together. For plants on the land as it was: call it once. "
                     "Returns how many went.")
                .def("build", [](const PyCorridors& c) { return c.run([&] { return c.build(); }); }, "The roads with their rails and signs, the trails, the tunnels (each a Tunnel), the poles and the wires.");
    }

    void init_terrain(py::module_& m) {

        using namespace threepp;
        using namespace threepp::terrain;

        py::enum_<NoiseType>(m, "NoiseType")
                .value("fBm",    NoiseType::fBm)
                .value("Ridged", NoiseType::Ridged)
                .value("Hybrid", NoiseType::Hybrid)
                .value("Ranges", NoiseType::Ranges)
                .value("Mesas",  NoiseType::Mesas);

        py::enum_<Falloff>(m, "TerrainFalloff")
                .value("Off",    Falloff::None)   // 'None' is a Python keyword
                .value("Radial", Falloff::Radial)
                .value("Cone",   Falloff::Cone);

        py::enum_<ErosionType>(m, "ErosionType")
                .value("Off",       ErosionType::None)  // 'None' is a Python keyword
                .value("Hydraulic", ErosionType::Hydraulic)
                .value("Thermal",   ErosionType::Thermal)
                .value("Both",      ErosionType::Both);

        // ── TerrainParams ─────────────────────────────────────────────────────
        py::class_<TerrainParams>(m, "TerrainParams")
                .def(py::init<>())
                .def_readwrite("seed",              &TerrainParams::seed)
                .def_readwrite("world_size",        &TerrainParams::worldSize)
                .def_readwrite("resolution",        &TerrainParams::resolution)
                .def_readwrite("noise_type",        &TerrainParams::noiseType)
                .def_readwrite("feature_scale",     &TerrainParams::featureScale)
                .def_readwrite("octaves",           &TerrainParams::octaves)
                .def_readwrite("lacunarity",        &TerrainParams::lacunarity)
                .def_readwrite("gain",              &TerrainParams::gain)
                .def_readwrite("amplitude",         &TerrainParams::amplitude)
                .def_readwrite("warp",              &TerrainParams::warp)
                .def_readwrite("ridge_sharpness",   &TerrainParams::ridgeSharpness)
                .def_readwrite("height_exponent",   &TerrainParams::heightExponent)
                .def_readwrite("terraces",          &TerrainParams::terraces)
                .def_readwrite("falloff",           &TerrainParams::falloff)
                .def_readwrite("falloff_start",     &TerrainParams::falloffStart)
                .def_readwrite("erosion", &TerrainParams::erosion)
                .def_readwrite("river_strength", &TerrainParams::riverStrength)
                .def_readwrite("erosion_age", &TerrainParams::erosionAge)
                .def_readwrite("carve", &TerrainParams::carve)
                .def_readwrite("soil_creep", &TerrainParams::soilCreep)
                .def_readwrite("valley_fill", &TerrainParams::valleyFill)
                .def_readwrite("talus_angle", &TerrainParams::talusAngle)
                .def_readwrite("cliff_angle", &TerrainParams::cliffAngle)
                .def_readwrite("cliff_amount", &TerrainParams::cliffAmount)
                .def_readwrite("cliff_floor", &TerrainParams::cliffFloor)
                .def_readwrite("strata_thickness", &TerrainParams::strataThickness)
                .def_readwrite("strata_tilt", &TerrainParams::strataTilt)
                .def_readwrite("snow_line", &TerrainParams::snowLine)
                .def_readwrite("snow_noise_amp", &TerrainParams::snowNoiseAmp)
                .def_readwrite("snow_slope", &TerrainParams::snowSlope)
                .def_readwrite("forest_line", &TerrainParams::forestLine)
                .def_readwrite("forest_cover", &TerrainParams::forestCover)
                .def_readwrite("turf_line", &TerrainParams::turfLine)
                .def_readwrite("turf_slope", &TerrainParams::turfSlope)
                .def_readwrite("scree_slope", &TerrainParams::screeSlope)
                .def_readwrite("ao_strength", &TerrainParams::aoStrength)
                .def_readwrite("ao_max", &TerrainParams::aoMax)
                .def_property("rock_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.rockColor.begin(), p.rockColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.rockColor = to_rgb(c); })
                .def_property("rock_band_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.rockBandColor.begin(), p.rockBandColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.rockBandColor = to_rgb(c); })
                .def_property("stain_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.stainColor.begin(), p.stainColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.stainColor = to_rgb(c); })
                .def_property("scree_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.screeColor.begin(), p.screeColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.screeColor = to_rgb(c); })
                .def_property("grass_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.grassColor.begin(), p.grassColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.grassColor = to_rgb(c); })
                .def_property("dry_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.dryColor.begin(), p.dryColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.dryColor = to_rgb(c); })
                .def_property("forest_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.forestColor.begin(), p.forestColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.forestColor = to_rgb(c); })
                .def_property("gravel_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.gravelColor.begin(), p.gravelColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.gravelColor = to_rgb(c); })
                .def_property("snow_color",
                        [](const TerrainParams& p) { return std::vector<float>(p.snowColor.begin(), p.snowColor.end()); },
                        [](TerrainParams& p, const std::vector<float>& c) { p.snowColor = to_rgb(c); });

        // ── TerrainGenerator ──────────────────────────────────────────────────
        py::class_<TerrainGenerator>(m, "TerrainGenerator")
                .def(py::init<unsigned int>(), py::arg("seed") = 1337u)
                .def("reseed", &TerrainGenerator::reseed, py::arg("seed"))
                .def_property_readonly("seed", &TerrainGenerator::seed)
                .def_property_readonly("dim",  &TerrainGenerator::dim)
                // Step 1: build noise field
                .def("build_field", [](TerrainGenerator& g, const TerrainParams& p) {
                         py::gil_scoped_release r;
                         g.buildField(p);
                     }, py::arg("params"))
                // Step 2: erode in place
                .def("erode", [](TerrainGenerator& g, const TerrainParams& p) {
                         py::gil_scoped_release r;
                         g.erode(p);
                     }, py::arg("params"))
                // Step 3: bake field → BufferGeometry
                .def("make_geometry", [](TerrainGenerator& g, const TerrainParams& p) {
                         py::gil_scoped_release r;
                         return g.makeGeometry(p);
                     }, py::arg("params"))
                .def("displace_to", [](TerrainGenerator& g, BufferGeometry& geo, const TerrainParams& p) {
                         py::gil_scoped_release r;
                         g.displaceTo(geo, p);
                     }, py::arg("geometry"), py::arg("params"))
                // Convenience: build [+ erode] → geometry in one call
                .def("create_geometry", [](TerrainGenerator& g, const TerrainParams& p, bool withErosion) {
                         py::gil_scoped_release r;
                         return g.createGeometry(p, withErosion);
                     }, py::arg("params"), py::arg("with_erosion") = false)
                // Analytic height query (pre-erosion, useful for physics/placement)
                .def("height_at", &TerrainGenerator::heightAt,
                     py::arg("wx"), py::arg("wz"), py::arg("params"))
                // Raw field as float32 numpy array of shape (dim, dim)
                .def("get_field", [](const TerrainGenerator& g) {
                         const auto& f = g.getField();
                         const int d = g.dim();
                         py::array_t<float> arr({d, d});
                         if (!f.empty()) std::memcpy(arr.mutable_data(), f.data(), f.size() * sizeof(float));
                         return arr;
                     },
                     "Height field as float32 numpy array of shape (dim, dim), values in [0,1].")
                // Albedo and normal maps from the current field
                .def("bake_surface_maps", [](const TerrainGenerator& g, const TerrainParams& p, int size, bool normal,
                                             const std::optional<float>& waterLevel) {
                         TerrainSurfaceMaps maps;
                         {
                             py::gil_scoped_release r;
                             maps = g.bakeSurfaceMaps(p, size, normal,
                                                      waterLevel.value_or(std::numeric_limits<float>::quiet_NaN()));
                         }
                         const auto image = [&](const std::vector<unsigned char>& pixels) -> py::object {
                             if (pixels.empty()) return py::none();
                             py::array_t<uint8_t> arr({maps.size, maps.size, 4});
                             std::memcpy(arr.mutable_data(), pixels.data(), pixels.size());
                             return std::move(arr);
                         };
                         return py::make_tuple(image(maps.albedo), image(maps.normal));
                     },
                     py::arg("params"), py::arg("size") = 0, py::arg("normal") = true,
                     py::arg("water_level") = py::none(),
                     "(albedo, normal) as RGBA8 arrays of shape (size, size, 4), laid out for make_geometry's UVs: "
                     "rock beds, scree, turf, forest floor, river gravel and snow, and a tangent-space normal map "
                     "of the broken ground. size 0 = one texel per vertex; normal is None when not asked for; "
                     "water_level (metres) lays a beach round water you add there.")
                .def("forest_density", [](const TerrainGenerator& g, const TerrainParams& p) {
                         std::vector<float> density;
                         {
                             py::gil_scoped_release r;
                             density = g.forestDensity(p);
                         }
                         const int d = g.dim();
                         py::array_t<float> arr({d, d});
                         if (!density.empty()) std::memcpy(arr.mutable_data(), density.data(), density.size() * sizeof(float));
                         return arr;
                     },
                     py::arg("params"),
                     "Where trees stand, [0,1] per field cell (dim, dim): below the forest line, on slopes soil holds, "
                     "off exposed crests and avalanche chutes.")
                // Bake slope/altitude splat → RGBA8 numpy array of shape (dim, dim, 4)
                .def("bake_splat_colors", [](TerrainGenerator& g, const TerrainParams& p) {
                         std::vector<unsigned char> buf;
                         const int d = g.dim();
                         {
                             py::gil_scoped_release r;
                             buf = g.bakeSplatColors(p);
                         }
                         py::array_t<uint8_t> arr({d, d, 4});
                         if (!buf.empty()) std::memcpy(arr.mutable_data(), buf.data(), buf.size());
                         return arr;
                     }, py::arg("params"),
                     "Bake slope/altitude splat into RGBA8 numpy array of shape (dim, dim, 4).")
                // Convenience: bake splat → sRGB DataTexture (ready to assign to material.map)
                .def("bake_splat_texture", [](TerrainGenerator& g, const TerrainParams& p) -> std::shared_ptr<Texture> {
                         std::vector<unsigned char> buf;
                         const int d = g.dim();
                         {
                             py::gil_scoped_release r;
                             buf = g.bakeSplatColors(p);
                         }
                         auto tex = DataTexture::create(ImageData(std::move(buf)),
                                                        static_cast<unsigned int>(d),
                                                        static_cast<unsigned int>(d));
                         tex->colorSpace  = ColorSpace::sRGB;
                         tex->magFilter   = Filter::Linear;
                         tex->minFilter   = Filter::Linear;
                         tex->needsUpdate();
                         std::shared_ptr<Texture> t = tex;
                         return t;
                     }, py::arg("params"),
                     "Bake splat colours into a sRGB DataTexture ready for material.map.");

        // ── GeoScene ──────────────────────────────────────────────────────────
        // Real-world geodata terrain (Kartverket DTM region pack) as ONE Group:
        // tiles + LOD, band structure sets, cliff shell, canopy forest and
        // synthetic bathymetry, all wired with GeoScene's defaults.
        // Holder is shared_ptr and the base is Group, so it drops straight into
        // scene.add() and behaves like any other Object3D from Python.
        py::class_<GeoScene, Group, std::shared_ptr<GeoScene>>(m, "GeoScene")
                .def(py::init([](const std::string& packDir, bool bands, bool cliffShell,
                                 bool forest, float forestExtent,
                                 const std::array<float, 3>& forestFocus, int forestCap,
                                 bool scatter, float shellLevelStep, float shellExtent,
                                 bool bathymetry, float shoreSlope, float maxDepth,
                                 unsigned int seed, bool buildings, bool pitchedRoofs,
                                 bool measuredRoofs, bool urbanProps, bool cars, bool boats,
                                 bool decks, float propsCellSize, float propsExtent,
                                 int streamBudget, float forestDilate, int urbanForestCap,
                                 float carMaxSlope, bool roadRibbon, float ribbonDistance,
                                 bool landUsePaint, bool quayApron, float streamPrefetch, int tileStageFrames) {
                         GeoSceneOptions o;
                         o.packDir = packDir;
                         o.bands = bands;
                         o.cliffShell = cliffShell;
                         o.forest = forest;
                         o.forestExtent = forestExtent;
                         o.forestCap = forestCap;
                         o.focus.set(forestFocus[0], forestFocus[1], forestFocus[2]);
                         o.scatter = scatter;
                         o.shellLevelStep = shellLevelStep;
                         o.shellExtent = shellExtent;
                         o.bathymetry = bathymetry;
                         o.shoreSlope = shoreSlope;
                         o.maxDepth = maxDepth;
                         o.seed = seed;
                         // The urban layer. Every one of these is ALSO gated on
                         // the pack carrying the data — a pack with no
                         // buildings.json / landuse.json takes none of these
                         // branches whatever is asked for here.
                         o.buildings = buildings;
                         o.pitchedRoofs = pitchedRoofs;
                         o.measuredRoofs = measuredRoofs;
                         o.urbanProps = urbanProps;
                         o.cars = cars;
                         o.boats = boats;
                         o.decks = decks;
                         o.propsCellSize = propsCellSize;
                         o.propsExtent = propsExtent;
                         o.streamBudget = streamBudget;
                         o.forestDilate = forestDilate;
                         o.urbanForestCap = urbanForestCap;
                         o.carMaxSlope = carMaxSlope;
                         // Roads: the painted bed is always on (it is part of
                         // the terrain bake); these two are the NEAR-FIELD
                         // ribbon on top of it, and the surveyed surfacing.
                         o.roadRibbon = roadRibbon;
                         o.ribbonDistance = ribbonDistance;
                         o.landUsePaint = landUsePaint;
                         // The harbour front. Off is the A/B, not a shortcut:
                         // with it off the DTM's sea-level quay cells stay
                         // water and the sink excavates them, which is what
                         // puts the Skansekaia warehouses in the fjord.
                         o.quayApron = quayApron;
                         o.streamPrefetch = streamPrefetch;
                         o.tileStageFrames = tileStageFrames;
                         // Loading a 4 km 1 m pack is seconds of I/O + a distance
                         // transform + shell/forest baking: hold no GIL for it,
                         // or a threaded caller stalls for the whole load.
                         py::gil_scoped_release r;
                         return GeoScene::create(o);
                     }),
                     py::arg("pack_dir"), py::arg("bands") = true,
                     py::arg("cliff_shell") = true, py::arg("forest") = true,
                     py::arg("forest_extent") = 1100.f,
                     py::arg("forest_focus") = std::array<float, 3>{0.f, 0.f, 0.f},
                     py::arg("forest_cap") = 40000, py::arg("scatter") = true,
                     py::arg("shell_level_step") = 2.f, py::arg("shell_extent") = 1200.f,
                     py::arg("bathymetry") = true, py::arg("shore_slope") = 0.35f,
                     py::arg("max_depth") = 180.f, py::arg("seed") = 4242u,
                     py::arg("buildings") = true, py::arg("pitched_roofs") = true,
                     py::arg("measured_roofs") = true, py::arg("urban_props") = true,
                     py::arg("cars") = true, py::arg("boats") = true, py::arg("decks") = true,
                     py::arg("props_cell_size") = 250.f, py::arg("props_extent") = 1500.f,
                     py::arg("stream_budget") = 2, py::arg("forest_dilate") = 4.f,
                     py::arg("urban_forest_cap") = 80000,
                     // APPENDED, so every call already written keeps working.
                     py::arg("car_max_slope") = 28.f,
                     py::arg("road_ribbon") = true, py::arg("ribbon_distance") = 600.f,
                     py::arg("land_use_paint") = true,
                     py::arg("quay_apron") = true,
                     py::arg("stream_prefetch") = 0.f,
                     py::arg("tile_stage_frames") = 0,
                     "Load a geodata region pack and build the whole terrain scene. "
                     "Raises RuntimeError if the pack directory is missing or malformed. "
                     "`car_max_slope` (degrees) refuses a parked car on ground steeper than "
                     "this: OSM parking polygons are drawn in plan view and some are draped "
                     "over a mountainside. "
                     "`road_ribbon` adds bridge decks plus near-field road geometry with crisp "
                     "edges and lane markings, distance-culled at `ribbon_distance` metres — "
                     "past that the asphalt painted into the terrain is the road. "
                     "`land_use_paint` paints the surveyed town surfacing (parking, grass, "
                     "pitches, quay concrete) into the splat. "
                     "`quay_apron` raises the reclaimed harbour front out of the water before "
                     "the bathymetry runs: a Kartverket DTM stores reclaimed land at exactly "
                     "sea level (93.8% of ground inside the Alesund pack's pier polygons reads "
                     "0.00 m), so without it the sink excavates the quay into the seabed and "
                     "the harbour buildings stand with their walls in the fjord. "
                     "`stream_prefetch` (metres, default 0 = off) builds and attaches the streamed forest "
                     "and car cells HIDDEN that far ahead of their ring and shows them when they enter it; "
                     "the Vulkan renderer admits a hidden mesh over the frames in between, so a cell's "
                     "first frame on screen only flips it visible. "
                     "`tile_stage_frames` (default 0 = off) attaches a terrain tile hidden as soon as its "
                     "bake is done and swaps it in that many updates later, so its swap only flips "
                     "visibility (the swap comes that many updates later than without).")
                .def("update", [](GeoScene& g, const Vector3& p) { g.update(p); }, py::arg("pos"),
                     "Once per frame, with the ACTIVE camera position: tile LOD + scatter.")
                .def("update", [](GeoScene& g, const std::array<float, 3>& p) {
                         g.update(Vector3(p[0], p[1], p[2]));
                     }, py::arg("pos"))
                .def("update", [](GeoScene& g, const Vector3& p, const std::vector<Vector3>& sensors) {
                         g.update(p, sensors);
                     }, py::arg("pos"), py::arg("sensors"),
                     "The same for a scene that sensors read as well as the camera: `sensors` are the "
                     "world positions of sensor rigs (a sonar under a boat, a lidar on a rover). A terrain "
                     "tile is as fine as the closest of the camera and the sensors needs; scatter and the "
                     "streamed forest and cars follow the camera alone. A ray-traced sensor reads the tiles "
                     "the renderer holds, so without this a sensor far from the camera sees coarse terrain.")
                .def("height_at", &GeoScene::heightAt, py::arg("x"), py::arg("z"),
                     "Terrain height (m) at a world XZ — DEM + road carve + relief + bathymetry.")
                .def_property_readonly("pack_world_size", &GeoScene::packWorldSize)
                .def_property_readonly("sea_level", &GeoScene::seaLevel)
                .def_property_readonly("height_min", [](const GeoScene& g) { return g.pack().region.heightMin; })
                .def_property_readonly("height_max", [](const GeoScene& g) { return g.pack().region.heightMax; })
                .def_property_readonly("attribution", [](const GeoScene& g) { return g.pack().region.attribution; })
                .def_property_readonly("stats", [](const GeoScene& g) {
                         const auto s = g.stats();
                         py::dict d;
                         d["tiles"] = s.tiles;
                         d["baking"] = s.baking;
                         d["shell_tris"] = s.shellTris;
                         d["forest_sites"] = s.forestSites;
                         d["forest_cells"] = s.forestCells;
                         d["load_seconds"] = s.loadSeconds;
                         d["buildings"] = s.buildings;
                         d["building_tris"] = s.buildingTris;
                         d["cars"] = s.cars;
                         d["car_cells_live"] = s.carCellsLive;
                         d["boats"] = s.boats;
                         d["deck_runs"] = s.deckRuns;
                         d["cars_rejected_slope"] = s.carsRejectedSlope;
                         d["road_chunks"] = s.roadChunks;
                         d["road_chunks_live"] = s.roadChunksLive;
                         d["apron_cells"] = s.apronCells;
                         return d;
                     },
                     "dict: tiles, baking, shell_tris, forest_sites, forest_cells, load_seconds, "
                     "buildings, building_tris, cars, car_cells_live, boats, deck_runs, "
                     "cars_rejected_slope, road_chunks, road_chunks_live, apron_cells. "
                     "`cars` is the pack-wide placement count; `car_cells_live` is what is "
                     "streamed in around the last update() position. Likewise `road_chunks` is "
                     "every near-field ribbon chunk built pack-wide and `road_chunks_live` the "
                     "ones inside ribbon_distance of that position.")
                .def_property_readonly("stream_stats", [](const GeoScene& g) {
                         const auto one = [](const CellStreamerStats& s) {
                             py::dict d;
                             d["active"] = s.active;
                             d["cached"] = s.cached;
                             d["builds"] = s.builds;
                             d["adds"] = s.adds;
                             d["removes"] = s.removes;
                             d["pending"] = s.pending;
                             d["evictions"] = s.evictions;
                             d["prefetched"] = s.prefetched;
                             d["shows"] = s.shows;
                             d["total_builds"] = s.totalBuilds;
                             d["total_removes"] = s.totalRemoves;
                             d["total_evictions"] = s.totalEvictions;
                             return d;
                         };
                         py::dict d;
                         d["forest"] = one(g.forestStreamStats());
                         d["cars"] = one(g.carStreamStats());
                         return d;
                     },
                     "dict of the streamed content's cell streamers, 'forest' and 'cars', each a dict: "
                     "active, cached (cells ever built, kept for revisits), builds / adds (cached "
                     "cells re-attached) / removes / pending / evictions (CellStreamerOptions::evictRadius) / shows "
                     "(hidden cells shown) by the last update(), prefetched (cells attached hidden ahead of "
                     "their ring, stream_prefetch), total_builds, total_removes, total_evictions. All 0 for a layer the pack "
                     "does not stream.");

        // ── MountainBackdrop ──────────────────────────────────────────────────
        // Distant ranges round a play area, one ring mesh. The C++ options take the ground
        // as a std::function, but the ring is built on worker threads, where a Python
        // callable would need the GIL the constructor's caller holds; the ground comes in
        // as a height grid instead, sampled in C++.
        using MBO = MountainBackdropOptions;
        py::class_<Massif>(m, "Massif",
                           "A big peak placed on purpose: a Gaussian bump (radius = sigma) shaped by the ranges' own "
                           "noise, so it reads as part of them.")
                .def(py::init([](float x, float z, float radius, float height) {
                         Massif ms;
                         ms.centre.set(x, z);
                         ms.radius = radius;
                         ms.height = height;
                         return ms;
                     }),
                     py::arg("x") = 0.f, py::arg("z") = 0.f, py::arg("radius") = 1600.f, py::arg("height") = 1100.f)
                .def_readwrite("centre", &Massif::centre, "World (x, z) of the peak (m), as a Vector2.")
                .def_readwrite("radius", &Massif::radius, "Gaussian sigma (m).")
                .def_readwrite("height", &Massif::height, "Added at the centre (m).")
                .def("__repr__", [](const Massif& ms) {
                    return "Massif(x=" + std::to_string(ms.centre.x) + ", z=" + std::to_string(ms.centre.y) +
                           ", radius=" + std::to_string(ms.radius) + ", height=" + std::to_string(ms.height) + ")";
                });

        py::class_<MBO> mbo(m, "MountainBackdropOptions",
                            "Options for MountainBackdrop. Radii are metres from the world origin.");
        py::enum_<MBO::Shading>(mbo, "Shading")
                .value("PerPixel", MBO::Shading::PerPixel)
                .value("Textured", MBO::Shading::Textured);
        mbo.def(py::init<>())
                .def_readwrite("inner_radius", &MBO::innerRadius, "The ranges begin to rise here (m).")
                .def_readwrite("full_radius", &MBO::fullRadius, "Full height from here outward (m).")
                .def_readwrite("outer_radius", &MBO::outerRadius, "Edge of the mesh (m).")
                .def_readwrite("segments", &MBO::segments, "Around the ring; the ring spacing follows.")
                .def_readwrite("seed", &MBO::seed)
                .def_readwrite("height", &MBO::height, "Typical height of a range (m).")
                .def_readwrite("crest_height", &MBO::crestHeight, "The thin ridged layer along the crests (m).")
                .def_readwrite("feature_scale", &MBO::featureScale, "Metres per base-noise period.")
                .def_property("massifs", copyOf(&MBO::massifs), assignTo(&MBO::massifs),
                               "List of Massif (a copy: assign a new list to change it).")
                .def_readwrite("sink", &MBO::sink,
                               "Inside inner_radius the ranges sit this far (m) under the ground, out of sight.")
                .def_readwrite("shading", &MBO::shading,
                               "PerPixel (GLRenderer only: a ShaderMaterial with its own aerial haze) or Textured "
                               "(the same rule baked into a colour and a normal map on a MeshStandardMaterial, scene "
                               "fog for the haze; every renderer, and the one to use on VulkanRenderer).")
                .def_readwrite("texels_per_segment", &MBO::texelsPerSegment, "Textured: the maps' resolution.")
                .def_readwrite("snow_slope", &MBO::snowSlope,
                               "Slope (1 - normal.y) up to which 'snow' lies on open ground. Give snow_color a "
                               "forest's colour and the rule reads as wooded ridges with bare crags.")
                .def_readwrite("snow_color", &MBO::snowColor)
                .def_readwrite("rock_color", &MBO::rockColor, "The darker strata.")
                .def_readwrite("rock_band_color", &MBO::rockBandColor, "The lighter strata.")
                .def_readwrite("haze_distance", &MBO::hazeDistance, "PerPixel: e-folding distance of the haze (m).")
                .def_readwrite("haze_color", &MBO::hazeColor, "PerPixel: the sky's colour at the horizon.")
                .def_readwrite("haze_sun_color", &MBO::hazeSunColor, "PerPixel: the haze's tint toward the sun.")
                .def_readwrite("sun_direction", &MBO::sunDirection, "PerPixel: toward the sun.")
                .def("set_ground_grid",
                     [](MBO& o, const py::array_t<float, py::array::c_style | py::array::forcecast>& heights,
                        float x0, float z0, float cell) {
                         if (heights.ndim() != 2) throw py::value_error("heights must be a 2-D array [nz, nx]");
                         const auto nz = static_cast<int>(heights.shape(0)), nx = static_cast<int>(heights.shape(1));
                         if (nx < 2 || nz < 2) throw py::value_error("heights must be at least 2 x 2");
                         if (!(cell > 0.f)) throw py::value_error("cell must be > 0");
                         auto h = std::make_shared<std::vector<float>>(heights.data(), heights.data() + static_cast<size_t>(nx) * nz);
                         o.ground = [h, nx, nz, x0, z0, cell](float x, float z) {
                             const float fx = std::clamp((x - x0) / cell, 0.f, static_cast<float>(nx - 1));
                             const float fz = std::clamp((z - z0) / cell, 0.f, static_cast<float>(nz - 1));
                             const int ix = std::min(static_cast<int>(fx), nx - 2), iz = std::min(static_cast<int>(fz), nz - 2);
                             const float tx = fx - static_cast<float>(ix), tz = fz - static_cast<float>(iz);
                             const float* d = h->data() + static_cast<size_t>(iz) * nx + ix;
                             return (d[0] * (1.f - tx) + d[1] * tx) * (1.f - tz) + (d[nx] * (1.f - tx) + d[nx + 1] * tx) * tz;
                         };
                     },
                     py::arg("heights"), py::arg("x0"), py::arg("z0"), py::arg("cell"),
                     "The surface the ranges stand on, as a height grid: heights[j, i] is the ground at world "
                     "(x0 + i * cell, z0 + j * cell), bilinear between, the edge's value beyond. Without one the "
                     "ground is flat at 0. Copied, so the array can be dropped.")
                .def("clear_ground", [](MBO& o) { o.ground = nullptr; }, "Back to flat ground at 0.")
                .def_property_readonly("has_ground", [](const MBO& o) { return static_cast<bool>(o.ground); });

        py::class_<MountainBackdrop, Group, std::shared_ptr<MountainBackdrop>>(
                m, "MountainBackdrop",
                "Distant mountain ranges round a play area: one ring of terrain from a kilometre or two out to the "
                "horizon (derivative-damped, warped fBm with sharp crests, smooth flanks and gullies; massifs where "
                "a shot needs them). Add it to a scene; on VulkanRenderer use Shading.Textured.")
                .def(py::init([](const MBO& o) {
                         py::gil_scoped_release nogil;// the ring and the Textured bake run on the thread pool
                         return MountainBackdrop::create(o);
                     }),
                     py::arg("options") = MBO{})
                .def("height_at", &MountainBackdrop::heightAt, py::arg("x"), py::arg("z"),
                     "Height of the ranges at world (x, z); the mesh samples exactly this.")
                .def_property_readonly("mesh", [](const MountainBackdrop& b) { return b.mesh(); },
                                       "The ring itself (share its geometry and material to put the ranges in a "
                                       "second scene).")
                .def_property_readonly("options", [](const MountainBackdrop& b) { return b.options(); },
                                       "A copy of the options it was built with.")
                .def("set_haze", &MountainBackdrop::setHaze, py::arg("color"), py::arg("sun_color"),
                     py::arg("sun_direction"), py::arg("distance"),
                     "PerPixel only: retune the haze (no-op for Textured, which takes scene fog).");

        // ── Rocks ─────────────────────────────────────────────────────────────
        py::enum_<RockShape>(m, "RockShape")
                .value("Boulder", RockShape::Boulder, "Carried and rounded by ice.")
                .value("Block",   RockShape::Block,   "Broken along its joints, as under a cliff.")
                .value("Slab",    RockShape::Slab,    "Split along its bedding: wide and flat.")
                .value("Cobble",  RockShape::Cobble,  "Worn smooth by water.")
                .value("Outcrop", RockShape::Outcrop, "Bedrock coming out of the ground.");

        py::enum_<Stone>(m, "Stone")
                .value("Gneiss",    Stone::Gneiss)
                .value("Granite",   Stone::Granite)
                .value("Basalt",    Stone::Basalt)
                .value("Sandstone", Stone::Sandstone);

        py::enum_<RockLook>(m, "RockLook", "What has happened to a rock since it broke loose; see RockParams.dress.")
                .value("Broken",    RockLook::Broken,    "Sharp edges, clean stone.")
                .value("Weathered", RockLook::Weathered, "A worn, grey-brown skin with rust and runs of water.")
                .value("Textured",  RockLook::Textured,  "Eaten coarse: pits, crests and beds that stand proud.")
                .value("Lichened",  RockLook::Lichened,  "Crusted over.")
                .value("Mossy",     RockLook::Mossy,     "Under a cover of moss.");

        py::class_<RockParams>(m, "RockParams")
                .def(py::init<>())
                .def_readwrite("shape", &RockParams::shape)
                .def_readwrite("stone", &RockParams::stone)
                .def_readwrite("seed", &RockParams::seed)
                .def_readwrite("size", &RockParams::size, "Its longest side on the ground (m).")
                .def_readwrite("wear", &RockParams::wear, "0 sharp, 1 worn round.")
                .def_readwrite("weathering", &RockParams::weathering, "Of its colour: 0 the clean stone, 1 an old skin.")
                .def_readwrite("coarseness", &RockParams::coarseness, "0 smooth, 1 pitted and ridged all over.")
                .def_readwrite("moss", &RockParams::moss, "0 none, 1 all but the steepest sides.")
                .def_readwrite("lichen", &RockParams::lichen, "0 none, 1 crusted over.")
                .def_readwrite("texture_size", &RockParams::textureSize, "Texels a side.")
                .def("dress", [](RockParams& p, RockLook look) -> RockParams& { return p.dress(look); }, py::arg("look"),
                     py::return_value_policy::reference_internal,
                     "Set wear, weathering, coarseness, moss and lichen for a look. Returns self.");

        py::class_<Rock>(m, "Rock", "The meshes and the material of one generated rock. Its origin is on the ground in the "
                                    "middle of its footprint, and what is below y = 0 is the part in the soil.")
                .def_property_readonly("levels", [](const Rock& r) { return r.levels; },
                                       "Geometries from the finest. The second is cut a quarter as finely, each after that half as finely as the one before, and all are thinned where the stone is smooth.")
                .def_property_readonly("material", [](const Rock& r) { return material_to_py(r.material); })
                .def_property_readonly("min", [](const Rock& r) { return r.min; }, "Corner of the bounds.")
                .def_property_readonly("max", [](const Rock& r) { return r.max; }, "Corner of the bounds.")
                .def_property_readonly("density", [](const Rock& r) { return r.density; }, "Of its stone (kg/m3).");

        m.def("make_rock", [](const RockParams& p) {
                  py::gil_scoped_release nogil;// the meshes and the textures are made on the thread pool
                  return makeRock(p);
              }, py::arg("params") = RockParams{},
              "Generate a rock. The same params give the same one. For a field of rocks, make a few and instance "
              "their levels.");
        m.def("create_rock", [](const Rock& r) { return createRock(r); }, py::arg("rock"),
              "The levels of a Rock under a LOD node, casting and receiving shadows.");
        m.def("create_rock", [](const RockParams& p) {
                  std::optional<Rock> rock;
                  {
                      py::gil_scoped_release nogil;
                      rock = makeRock(p);
                  }
                  return createRock(*rock);
              }, py::arg("params") = RockParams{});

        init_corridors(m);

        // ── Free functions ────────────────────────────────────────────────────
        m.def("apply_terrain_preset",
              [](int preset, TerrainParams& p) { applyPreset(preset, p); },
              py::arg("preset"), py::arg("params"),
              "Apply named preset: 0=Alpine, 1=Rolling Hills, 2=Desert Mesa, 3=Volcanic.");

        m.def("terrain_to_json",
              [](const TerrainParams& p) { return toJson(p); },
              py::arg("params"), "Serialise TerrainParams to a JSON string.");

        m.def("terrain_from_json",
              [](const std::string& json, TerrainParams& p) { return fromJson(json, p); },
              py::arg("json"), py::arg("params"),
              "Deserialise TerrainParams from a JSON string. Unknown keys keep current value.");

        m.def("terrain_save_config",
              [](const std::string& path, const TerrainParams& p) { return saveConfig(path, p); },
              py::arg("path"), py::arg("params"));

        m.def("terrain_load_config",
              [](const std::string& path, TerrainParams& p) { return loadConfig(path, p); },
              py::arg("path"), py::arg("params"));
    }

}// namespace threepp_py
