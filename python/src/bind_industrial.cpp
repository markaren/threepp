// Pallets, pallet racking, the factory hall, the warehouse, ladders, safety fences and guard rails
// (extras/industrial), and garden and farm fences (extras/terrain/Fence.hpp), exposed to Python.
//
//   params = tp.PalletRackParams()
//   params.bays = 4
//   rack = tp.PalletRack(params)
//   scene.add(rack)
//   steel, pallets = world.add_pallet_rack(rack, loose=True)   # with PhysX; see bind_physx.cpp
//
//   hall = tp.FactoryHall()
//   scene.add(hall)
//   scene.add(hall.create_lights())    # for GLRenderer; VulkanRenderer lights the hall from its lamps
//   world.add_factory_hall(hall)       # with PhysX
//
//   params = tp.WarehouseParams()
//   params.docks = 6
//   warehouse = tp.Warehouse(params)
//   scene.add(warehouse)
//   place = warehouse.find("03-12-2-1")                       # aisle, bay, level and place, as on its label
//   way = warehouse.route(warehouse.docks[0].stand, place.stand)
//   building, pallets, staged = world.add_warehouse(warehouse, loose=True)   # with PhysX
//   goods = world.unpack(warehouse.racks, pallets, [place.place])            # its cartons, one by one
//
//   cell = tp.SafetyFenceParams.cell(5, 4)
//   cell.openings = [tp.SafetyFenceOpening(tp.SafetyFenceOpeningKind.Door, side=0, at=2.5)]
//   fence = tp.SafetyFence(cell)
//   scene.add(fence)
//   world.add_collider_boxes(fence, fence.colliders())   # with PhysX
//
//   plot = tp.FenceParams.plot(tp.FenceStyle.Picket, 12, 9)
//   plot.gates = [tp.FenceGate(side=0, at=6)]
//   fence = tp.Fence(plot)
//   scene.add(fence)
//   fence.swing(0, 1)                  # opens the gate
#include "bindings.hpp"
#include "list_copies.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/FactoryHall.hpp"
#include "threepp/extras/industrial/GuardRail.hpp"
#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/extras/industrial/SafetyFence.hpp"
#include "threepp/extras/industrial/Warehouse.hpp"
#include "threepp/extras/terrain/Fence.hpp"
#include "threepp/materials/Material.hpp"

#include <pybind11/stl.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace threepp_py {

    void init_industrial(py::module_& m) {

        using namespace threepp;
        using namespace threepp::industrial;

        m.attr("PALLET_LENGTH") = kPalletLength;
        m.attr("PALLET_WIDTH") = kPalletWidth;
        m.attr("PALLET_HEIGHT") = kPalletHeight;

        // "None" is a Python keyword, so the kind without goods is called Empty.
        py::enum_<LoadKind>(m, "LoadKind", "What stands on a pallet.")
                .value("Empty", LoadKind::None)
                .value("Cartons", LoadKind::Cartons)
                .value("Crates", LoadKind::Crates)
                .value("Sacks", LoadKind::Sacks)
                .value("EmptyPallets", LoadKind::EmptyPallets);

        py::class_<ColliderBox>(m, "ColliderBox", "A box that stands in for a part in collisions, in the frame of the object it belongs to.")
                .def(py::init([](const Vector3& center, const Vector3& size, const Quaternion& rotation, float density) {
                         return ColliderBox{center, size, rotation, density};
                     }),
                     py::arg("center"), py::arg("size"), py::arg("rotation") = Quaternion(), py::arg("density") = 0.f)
                .def_readwrite("center", &ColliderBox::center)
                .def_readwrite("size", &ColliderBox::size)
                .def_readwrite("rotation", &ColliderBox::rotation)
                .def_readwrite("density", &ColliderBox::density, "kg/m3 of the box, for a body that moves.");

        m.def("make_pallet_geometry", &makePalletGeometry, py::arg("seed") = 0, py::arg("afar") = false,
              "An EUR pallet, 1.2 m along x and 0.8 m along z, standing on y = 0. The colours are in the vertices. afar leaves out "
              "what is smaller than a pixel from about 12 m on. A third of the triangles are left.");
        m.def("make_load_geometry", [](LoadKind kind, float maxHeight, std::uint64_t seed, bool afar) { return makeLoadGeometry(kind, maxHeight, seed, nullptr, afar); },
              py::arg("kind"), py::arg("max_height") = 1.2f, py::arg("seed") = 0, py::arg("afar") = false,
              "The goods alone, standing on y = 0. None for LoadKind.Empty, and when nothing of the kind is low enough. afar is as for "
              "a pallet: the same goods.");
        py::class_<LoadPiece>(m, "LoadPiece", "One carton, crate, sack or pallet of a load, with all of its sides. Its origin is in the middle of its underside.")
                .def_readonly("geometry", &LoadPiece::geometry)
                .def_readonly("position", &LoadPiece::position, "Where it stands in the load, in the frame of make_load_geometry().")
                .def_readonly("yaw", &LoadPiece::yaw, "About y.")
                .def_readonly("colliders", &LoadPiece::colliders, "In the piece's own frame.");
        m.def("make_load_pieces", &makeLoadPieces, py::arg("kind"), py::arg("max_height") = 1.2f, py::arg("seed") = 0,
              "The goods of make_load_geometry() with the same arguments as LoadPieces, from below, also those that others hide. Empty for "
              "a load that is strapped together. PhysxWorld.unpack makes bodies of a rack's.");
        m.def("make_pallet_material", [] { return material_to_py(makePalletMaterial()); });
        m.def("make_load_material", [](LoadKind kind) { return material_to_py(makeLoadMaterial(kind)); }, py::arg("kind"));
        m.def("create_pallet", &createPallet, py::arg("kind") = LoadKind::Cartons, py::arg("max_height") = 1.2f, py::arg("seed") = 0,
              "A pallet with its goods, a Group of the meshes 'pallet' and 'load'. max_height is that of the goods.");
        m.def("pallet_colliders", &palletColliders, py::arg("kind") = LoadKind::None, py::arg("max_height") = 1.2f, py::arg("seed") = 0,
              "The ColliderBoxes of create_pallet() with the same arguments. Forks go in from all four sides. "
              "PhysxWorld.add_collider_boxes makes a body of them.");

        py::class_<PalletRack::Run>(m, "PalletRackRun", "Where a run of racking stands: its origin on the floor, its turn about y, and its bays.")
                .def(py::init([](float x, float z, float yaw, int bays) { return PalletRack::Run{x, z, yaw, bays}; }),
                     py::arg("x") = 0.f, py::arg("z") = 0.f, py::arg("yaw") = 0.f, py::arg("bays") = 1)
                .def_readwrite("x", &PalletRack::Run::x)
                .def_readwrite("z", &PalletRack::Run::z)
                .def_readwrite("yaw", &PalletRack::Run::yaw)
                .def_readwrite("bays", &PalletRack::Run::bays)
                .def("__eq__", [](const PalletRack::Run& a, const PalletRack::Run& b) { return a == b; }, py::is_operator())
                .def("__repr__", [](const PalletRack::Run& r) {
                    return "PalletRackRun(x=" + std::to_string(r.x) + ", z=" + std::to_string(r.z) + ", yaw=" + std::to_string(r.yaw) + ", bays=" + std::to_string(r.bays) + ")";
                });

        py::class_<PalletRack::Params>(m, "PalletRackParams", "Lengths in metres.")
                .def(py::init<>())
                .def_readwrite("bays", &PalletRack::Params::bays)
                .def_property("runs", copyOf(&PalletRack::Params::runs), assignTo(&PalletRack::Params::runs),
                              "Several runs, instead of one of `bays` at the origin. A copy: assign a list to change it.")
                .def_readwrite("levels", &PalletRack::Params::levels, "Pairs of beams above each other.")
                .def_readwrite("bay_width", &PalletRack::Params::bayWidth, "Clear width between uprights: 2.7 holds three pallets, 1.8 two.")
                .def_readwrite("depth", &PalletRack::Params::depth, "Over the uprights. The pallets reach 50 mm out on both sides of 1.1.")
                .def_readwrite("level_height", &PalletRack::Params::levelHeight, "Floor to the top of the first beam, and from beam to beam.")
                .def_readwrite("headroom", &PalletRack::Params::headroom, "Uprights above the last beam.")
                .def_readwrite("clearance", &PalletRack::Params::clearance, "Free height over the goods, up to the next beam.")
                .def_readwrite("floor_pallets", &PalletRack::Params::floorPallets, "Pallets under the first beam too.")
                .def_readwrite("guards", &PalletRack::Params::guards, "Column guards on the aisle side.")
                .def_readwrite("labels", &PalletRack::Params::labels, "With bars, on the beams under the pallets.")
                .def_readwrite("fill", &PalletRack::Params::fill, "Share of the places that hold a pallet.")
                .def_readwrite("seed", &PalletRack::Params::seed)
                .def_readwrite("upright_color", &PalletRack::Params::uprightColor)
                .def_readwrite("beam_color", &PalletRack::Params::beamColor)
                .def_readwrite("guard_color", &PalletRack::Params::guardColor);

        py::class_<PalletRack::Place>(m, "PalletRackPlace", "A place for a pallet, in the rack's frame.")
                .def_readonly("run", &PalletRack::Place::run, "Of PalletRackParams.runs.")
                .def_readonly("bay", &PalletRack::Place::bay)
                .def_readonly("level", &PalletRack::Place::level, "0 is the floor.")
                .def_readonly("column", &PalletRack::Place::column, "Along the bay, from -x.")
                .def_readonly("occupied", &PalletRack::Place::occupied)
                .def_readonly("load", &PalletRack::Place::load)
                .def_readonly("position", &PalletRack::Place::position, "Under the middle of the pallet.")
                .def_readonly("yaw", &PalletRack::Place::yaw, "About y, of a pallet with its length along x.")
                .def_readonly("load_height", &PalletRack::Place::loadHeight, "Of the goods, without the pallet.")
                .def_readonly("load_room", &PalletRack::Place::loadRoom, "make_load_geometry(load, load_room, load_seed) and make_load_pieces are the goods here.")
                .def_readonly("load_seed", &PalletRack::Place::loadSeed)
                .def_readonly("colliders", &PalletRack::Place::colliders, "The pallet and its goods, in the frame of position and yaw.");

        py::class_<PalletRack, Group, std::shared_ptr<PalletRack>>(
                m, "PalletRack",
                "A run of selective pallet racking with loaded EUR pallets, along x with its aisle side towards +z. "
                "Its origin is on the floor, in the middle. Drawn instanced; the same params give the same rack. Each child but the "
                "feet is an LOD of two instanced meshes, the second with what is smaller than a pixel from 12 m on left out. A view "
                "added with VulkanRenderer.add_view shows what the main camera chose: for a robot's camera, set auto_update of the "
                "LODs to False before the first frame, and all stay detailed.")
                .def(py::init([](const PalletRack::Params& params) { return PalletRack::create(params); }),
                     py::arg("params") = PalletRack::Params{})
                .def_property_readonly("params", [](const PalletRack& r) { return r.params(); }, "A copy: a rack does not change.")
                .def_property_readonly("places", [](const PalletRack& r) { return r.places(); })
                .def_property_readonly("length", &PalletRack::length, "Over the uprights, of the first run.")
                .def_property_readonly("height", &PalletRack::height)
                .def("colliders", &PalletRack::colliders, "ColliderBoxes for the steel: uprights, bracing, beams and guards.")
                .def_static("pallets_per_bay", &PalletRack::palletsPerBay, py::arg("bay_width"));

        using Opening = FactoryHall::Opening;
        using HallParams = FactoryHall::Params;

        py::enum_<FactoryHall::Side>(m, "FactoryHallSide", "A wall of a FactoryHall, by the direction it lies in from the middle.")
                .value("Front", FactoryHall::Side::Front, "+z, a long side.")
                .value("Back", FactoryHall::Side::Back, "-z, a long side.")
                .value("Right", FactoryHall::Side::Right, "+x, a gable.")
                .value("Left", FactoryHall::Side::Left, "-x, a gable.");

        py::enum_<Opening::Kind>(m, "FactoryHallOpeningKind")
                .value("Gate", Opening::Kind::Gate, "A sectional overhead gate.")
                .value("Door", Opening::Kind::Door, "A steel door for people, with an exit sign over it.")
                .value("Window", Opening::Kind::Window);

        py::class_<Opening>(m, "FactoryHallOpening", "A hole in a wall of a FactoryHall and what fills it.")
                .def(py::init([](Opening::Kind kind, FactoryHall::Side side, float at, float width, float height, float sill, float open) {
                         return Opening{kind, side, at, width, height, sill, open};
                     }),
                     py::arg("kind"), py::arg("side"), py::arg("at") = 0.f, py::arg("width") = 1.f, py::arg("height") = 1.f, py::arg("sill") = 0.f, py::arg("open") = 0.f)
                .def_readwrite("kind", &Opening::kind)
                .def_readwrite("side", &Opening::side)
                .def_readwrite("at", &Opening::at, "Its middle: x on a long side, z on a gable.")
                .def_readwrite("width", &Opening::width)
                .def_readwrite("height", &Opening::height)
                .def_readwrite("sill", &Opening::sill, "A window's lower edge over the floor.")
                .def_readwrite("open", &Opening::open, "Of a gate: 0 shut, 1 all the way up.")
                .def("__eq__", [](const Opening& a, const Opening& b) { return a == b; }, py::is_operator())
                .def("__repr__", [](const Opening& o) {
                    const auto name = [](const auto& value) { return std::string(py::str(py::cast(value).attr("name"))); };
                    return "FactoryHallOpening(" + name(o.kind) + ", " + name(o.side) + ", at=" + std::to_string(o.at) + ", width=" + std::to_string(o.width) +
                           ", height=" + std::to_string(o.height) + ", sill=" + std::to_string(o.sill) + ", open=" + std::to_string(o.open) + ")";
                });

        py::class_<FactoryHall::Area>(m, "FactoryHallArea", "A piece of a FactoryHall's floor.")
                .def(py::init([](float x0, float x1, float z0, float z1) { return FactoryHall::Area{x0, x1, z0, z1}; }),
                     py::arg("x0"), py::arg("x1"), py::arg("z0"), py::arg("z1"))
                .def_readwrite("x0", &FactoryHall::Area::x0)
                .def_readwrite("x1", &FactoryHall::Area::x1)
                .def_readwrite("z0", &FactoryHall::Area::z0)
                .def_readwrite("z1", &FactoryHall::Area::z1)
                .def("__eq__", [](const FactoryHall::Area& a, const FactoryHall::Area& b) { return a == b; }, py::is_operator())
                .def("__repr__", [](const FactoryHall::Area& a) {
                    return "FactoryHallArea(" + std::to_string(a.x0) + ", " + std::to_string(a.x1) + ", " + std::to_string(a.z0) + ", " + std::to_string(a.z1) + ")";
                });

        py::class_<HallParams>(m, "FactoryHallParams", "Lengths in metres.")
                .def(py::init<>())
                .def_readwrite("bays", &HallParams::bays)
                .def_readwrite("bay_length", &HallParams::bayLength, "Between the frames, along x.")
                .def_readwrite("span", &HallParams::span, "Between the long walls, along z.")
                .def_readwrite("clear_height", &HallParams::clearHeight, "Floor to the underside of the trusses.")
                .def_property("inner_columns", copyOf(&HallParams::innerColumns), assignTo(&HallParams::innerColumns),
                              "Rows of columns between the long walls, z: one stands under every truss. A copy: assign a list to change it.")
                .def_readwrite("raised", &HallParams::raised, "The floor's height over the ground outside, which the foundation reaches down to.")
                .def_readwrite("roof_pitch", &HallParams::roofPitch, "Rise per metre.")
                .def_readwrite("standard", &HallParams::standard,
                               "The openings of FactoryHall.standard_openings(), which gate_width to windows steer, or `openings` instead.")
                .def_property("openings", copyOf(&HallParams::openings), assignTo(&HallParams::openings), "Assign a list: what is read is a copy, and appending to it changes nothing.")
                .def_readwrite("gate_width", &HallParams::gateWidth, "Of the gate in the middle of each gable, 0 for none.")
                .def_readwrite("gate_height", &HallParams::gateHeight)
                .def_readwrite("gate_open", &HallParams::gateOpen, "0 shut, 1 all the way up.")
                .def_readwrite("docks", &HallParams::docks, "Loading gates in the back wall.")
                .def_readwrite("windows", &HallParams::windows, "A band of them high up in the long walls.")
                .def_readwrite("rooflights", &HallParams::rooflights)
                .def_readwrite("lamp_rows", &HallParams::lampRows, "Along x.")
                .def_readwrite("lamps_per_bay", &HallParams::lampsPerBay, "In each row.")
                .def_readwrite("lamp_intensity", &HallParams::lampIntensity, "Radiance of the lamps.")
                .def_readwrite("daylight", &HallParams::daylight, "Radiance of the rooflights.")
                .def_readwrite("aisle_width", &HallParams::aisleWidth, "Of the painted lane between the gables, 0 for none.")
                .def_property("markings", copyOf(&HallParams::markings), assignTo(&HallParams::markings), "Painted as well. A copy: assign a list to change it.")
                .def_property("pits", copyOf(&HallParams::pits), assignTo(&HallParams::pits),
                              "Holes in the floor, 0.6 m deep. One that reaches the outside of a wall is open there. A copy: assign a list to change it.")
                .def_readwrite("steel_color", &HallParams::steelColor)
                .def_readwrite("wall_color", &HallParams::wallColor)
                .def_readwrite("outside_color", &HallParams::outsideColor)
                .def_readwrite("gate_color", &HallParams::gateColor)
                .def_readwrite("door_color", &HallParams::doorColor)
                .def_readwrite("paint_color", &HallParams::paintColor)
                .def_readwrite("seed", &HallParams::seed);

        py::class_<FactoryHall, Group, std::shared_ptr<FactoryHall>>(
                m, "FactoryHall",
                "A steel-framed industrial hall: columns, roof trusses, cladding, gates, doors, windows, rooflights, lamps and a "
                "concrete floor. Its length lies along x and its span along z. Its origin is in the middle of the floor, whose top "
                "is y = 0; ground around it belongs a little lower. The lamps and rooflights are emissive surfaces, from which "
                "VulkanRenderer with ray tracing lights the hall. For other renderers see create_lights(). The same params give "
                "the same hall.")
                .def(py::init([](const HallParams& params) { return FactoryHall::create(params); }),
                     py::arg("params") = HallParams{})
                .def_property_readonly("params", [](const FactoryHall& h) { return h.params(); }, "A copy: a hall does not change but for its light.")
                .def_property_readonly("openings", [](const FactoryHall& h) { return h.openings(); },
                                       "Those that were built. One that does not fit between the columns is moved to where it does, and left out "
                                       "if it fits nowhere on its side.")
                .def_static("standard_openings", &FactoryHall::standardOpenings, py::arg("params"))
                .def_static("inner_columns", &FactoryHall::innerColumns, py::arg("params"), "Middles of the columns inside such a hall, on the floor.")
                .def_property_readonly("inner_length", &FactoryHall::innerLength, "Between the walls' inner faces, along x.")
                .def_property_readonly("inner_width", &FactoryHall::innerWidth)
                .def_property_readonly("outer_length", &FactoryHall::outerLength)
                .def_property_readonly("outer_width", &FactoryHall::outerWidth)
                .def_property_readonly("ridge_height", &FactoryHall::ridgeHeight)
                .def_property_readonly("lamps", [](const FactoryHall& h) { return h.lamps(); }, "Middles of the lamps' lower faces, in the hall's frame.")
                .def("set_lamp_intensity", &FactoryHall::setLampIntensity, py::arg("radiance"))
                .def("set_daylight", &FactoryHall::setDaylight, py::arg("radiance"))
                .def("create_lights", [](const FactoryHall& h, bool direct) { return h.createLights(direct); }, py::arg("direct") = true,
                     "Lights that shine like the lamps and rooflights do now, as a Group in the hall's frame: area lights, and a "
                     "hemisphere light for what floor and roof throw back. GLRenderer needs them all. VulkanRenderer needs none with "
                     "ray tracing, and those of direct=False without it. They cast no shadows.")
                .def("colliders", [](const FactoryHall& h) { return h.colliders(); },
                     "ColliderBoxes for the floor, walls, gates, doors, roof, steel and lamps. PhysxWorld.add_factory_hall makes a body of them.");

        // Points on the floor are (x, z) pairs on the Python side: a Vector2's y would read as height.
        const auto toPairs = [](const std::vector<Vector2>& path) {
            std::vector<std::pair<float, float>> out;
            for (const auto& c : path) out.emplace_back(c.x, c.y);
            return out;
        };
        const auto fromPairs = [](const std::vector<std::pair<float, float>>& pairs) {
            std::vector<Vector2> out;
            for (const auto& [x, z] : pairs) out.emplace_back(x, z);
            return out;
        };
        const auto named = [](const auto& value) { return std::string(py::str(py::cast(value).attr("name"))); };
        const auto toPair = [](const Vector2& v) { return std::pair(v.x, v.y); };

        using House = Warehouse::Params;

        py::enum_<Warehouse::Truck>(m, "WarehouseTruck", "What works in the aisles of a Warehouse, which says how wide they are.")
                .value("Counterbalance", Warehouse::Truck::Counterbalance, "3.8 m.")
                .value("Reach", Warehouse::Truck::Reach, "2.9 m.")
                .value("Turret", Warehouse::Truck::Turret, "1.8 m: turns its forks and not itself.");

        py::class_<House>(m, "WarehouseParams", "Lengths in metres.")
                .def(py::init<>())
                .def_readwrite("length", &House::length, "Inside the walls, along the docks. It becomes a whole number of aisles.")
                .def_readwrite("width", &House::width, "Inside the walls. What it has over a whole number of bays goes to the goods by the docks.")
                .def_readwrite("clear_height", &House::clearHeight, "Floor to the underside of the trusses.")
                .def_readwrite("truck", &House::truck)
                .def_readwrite("docks", &House::docks)
                .def_readwrite("dock_height", &House::dockHeight, "Of the floor over the yard.")
                .def_readwrite("dock_open", &House::dockOpen, "Of the docks' gates: 0 shut, 1 all the way up.")
                .def_readwrite("yard", &House::yard, "Depth of the paving before the docks, 0 for none.")
                .def_readwrite("drive_in", &House::driveIn, "A gate with a ramp up to it, at the end of the lane behind the docks.")
                .def_readwrite("levels", &House::levels, "Pairs of beams above each other, 0 for as many as there is height for.")
                .def_readwrite("level_height", &House::levelHeight, "From beam to beam.")
                .def_readwrite("staging", &House::staging, "Depth of the floor for goods by the docks, at least.")
                .def_readwrite("fill", &House::fill, "Share of the racks' places that hold a pallet.")
                .def_readwrite("staging_fill", &House::stagingFill, "The same of the places on the floor by the docks.")
                .def_readwrite("lamp_intensity", &House::lampIntensity, "Radiance of the lamps.")
                .def_readwrite("daylight", &House::daylight, "Radiance of the rooflights.")
                .def_readwrite("upright_color", &House::uprightColor)
                .def_readwrite("beam_color", &House::beamColor)
                .def_readwrite("guard_color", &House::guardColor)
                .def_readwrite("steel_color", &House::steelColor)
                .def_readwrite("wall_color", &House::wallColor)
                .def_readwrite("outside_color", &House::outsideColor)
                .def_readwrite("seed", &House::seed);

        py::class_<Warehouse::Location>(m, "WarehouseLocation", "A place for a pallet in the racks of a Warehouse.")
                .def_readonly("code", &Warehouse::Location::code, "As on its label: aisle, bay, level and place, \"03-12-2-1\".")
                .def_readonly("aisle", &Warehouse::Location::aisle, "From 1, from -x.")
                .def_readonly("bay", &Warehouse::Location::bay, "From 1, from the docks: odd ones on the aisle's -x side, even ones on the other.")
                .def_readonly("level", &Warehouse::Location::level, "0 is the floor.")
                .def_readonly("column", &Warehouse::Location::column, "From 1, from the docks.")
                .def_readonly("place", &Warehouse::Location::place, "Its index in Warehouse.racks.places.")
                .def_readonly("position", &Warehouse::Location::position, "Under the middle of the pallet.")
                .def_property_readonly("stand", [toPair](const Warehouse::Location& l) { return toPair(l.stand); },
                                       "The (x, z) on the floor in the middle of the aisle before it.")
                .def_readonly("heading", &Warehouse::Location::heading, "About y, of one who stands there with +z ahead and faces it.")
                .def("__repr__", [](const Warehouse::Location& l) { return "<WarehouseLocation " + l.code + ">"; });

        py::enum_<Warehouse::Way>(m, "WarehouseWay", "What a lane of a Warehouse is for.")
                .value("Aisle", Warehouse::Way::Aisle, "Between two rows of racks.")
                .value("Cross", Warehouse::Way::Cross, "Across the aisles, with traffic both ways.")
                .value("Dock", Warehouse::Way::Dock, "From the lane behind the docks onto a leveller.")
                .value("DriveIn", Warehouse::Way::DriveIn, "Out through the gate to the top of the ramp: free when dock_open is 1.")
                .value("Foot", Warehouse::Way::Foot, "For people.");

        // "from" is a Python keyword.
        py::class_<Warehouse::Lane>(m, "WarehouseLane", "A straight lane between two of Warehouse.nodes. Nothing stands in it over its whole width, but for a gate that is "
                                                "not open in the one for driving in.")
                .def_readonly("from_", &Warehouse::Lane::from)
                .def_readonly("to", &Warehouse::Lane::to)
                .def_readonly("width", &Warehouse::Lane::width)
                .def_readonly("way", &Warehouse::Lane::way)
                .def("__repr__", [named](const Warehouse::Lane& l) {
                    return "<WarehouseLane " + named(l.way) + " from " + std::to_string(l.from) + " to " + std::to_string(l.to) + ">";
                });

        py::class_<Warehouse::Dock>(m, "WarehouseDock")
                .def_readonly("number", &Warehouse::Dock::number, "From 1, from -x.")
                .def_readonly("x", &Warehouse::Dock::x, "Its middle.")
                .def_property_readonly("stand", [toPair](const Warehouse::Dock& d) { return toPair(d.stand); }, "The (x, z) on the floor behind its leveller.")
                .def_readonly("width", &Warehouse::Dock::width, "Of its gate.")
                .def_readonly("height", &Warehouse::Dock::height);

        py::class_<Warehouse::Staged>(m, "WarehouseStaged", "A place for goods on the floor by the docks of a Warehouse.")
                .def_readonly("dock", &Warehouse::Staged::dock, "The number of the one it is beside.")
                .def_readonly("occupied", &Warehouse::Staged::occupied)
                .def_readonly("load", &Warehouse::Staged::load)
                .def_readonly("load_room", &Warehouse::Staged::loadRoom, "As PalletRackPlace's.")
                .def_readonly("load_seed", &Warehouse::Staged::loadSeed)
                .def_readonly("position", &Warehouse::Staged::position, "Under the middle of the pallet.")
                .def_readonly("yaw", &Warehouse::Staged::yaw)
                .def_readonly("colliders", &Warehouse::Staged::colliders, "In the frame of position and yaw.");

        // Lists are made anew each time they are read.
        py::class_<Warehouse, Group, std::shared_ptr<Warehouse>>(
                m, "Warehouse",
                "A pallet warehouse laid out from its size, its trucks and its docks: a FactoryHall with racking on both sides of every "
                "aisle, places for goods by the docks, docks with levellers over a yard, ways for people, doors and stairs. The aisles run "
                "along z, from the docks at -z. The origin is on the floor in the middle of the hall, and the ground round it lies at "
                "ground_level. Its lamps light it like a FactoryHall's. The same params give the same warehouse.")
                .def(py::init([](const House& params) { return Warehouse::create(params); }), py::arg("params") = House{})
                .def_property_readonly("params", [](const Warehouse& w) { return w.params(); }, "A copy, as built: a warehouse does not change but for its light.")
                .def_property_readonly("hall", &Warehouse::hall, py::return_value_policy::reference_internal)
                .def_property_readonly("racks", &Warehouse::racks, py::return_value_policy::reference_internal, "All of them, as one PalletRack.")
                .def_property_readonly("locations", [](const Warehouse& w) { return w.locations(); }, "All places in the racks, by their codes.")
                .def("find", [](const Warehouse& w, const std::string& code) {
                         const auto* found = w.find(code);
                         return found ? std::optional(*found) : std::nullopt;
                     },
                     py::arg("code"), "The place with this code on its label, or None.")
                .def_property_readonly("docks", [](const Warehouse& w) { return w.docks(); })
                .def_property_readonly("staged", [](const Warehouse& w) { return w.staged(); }, "The places for goods by the docks.")
                .def_property_readonly("nodes", [toPairs](const Warehouse& w) { return toPairs(w.nodes()); }, "Where the lanes meet and end, as (x, z).")
                .def_property_readonly("lanes", [](const Warehouse& w) { return w.lanes(); }, "The map of the ways, between two of `nodes` each.")
                .def("route", [toPairs](const Warehouse& w, std::pair<float, float> from, std::pair<float, float> to, bool onFoot) {
                         return toPairs(w.route({from.first, from.second}, {to.first, to.second}, onFoot));
                     },
                     py::arg("from_"), py::arg("to"), py::arg("on_foot") = false,
                     "The shortest way along the lanes, corner by corner as (x, z), from the place on them nearest to from_ to the one nearest to "
                     "`to`. On foot it may go along every lane, else not along those for people.")
                .def_property_readonly("exits", [toPairs](const Warehouse& w) { return toPairs(w.exits()); }, "Middles of the doors out, on the floor inside them, as (x, z).")
                .def_property_readonly("farthest_from_exit", &Warehouse::farthestFromExit, "From the place on the lanes that is farthest from a way out.")
                .def_property_readonly("aisles", &Warehouse::aisles)
                .def_property_readonly("aisle_width", &Warehouse::aisleWidth, "From goods to goods.")
                .def_property_readonly("ground_level", &Warehouse::groundLevel)
                .def("set_lamp_intensity", &Warehouse::setLampIntensity, py::arg("radiance"))
                .def("set_daylight", &Warehouse::setDaylight, py::arg("radiance"))
                .def("create_lights", [](const Warehouse& w, bool direct) { return w.createLights(direct); }, py::arg("direct") = true, "As FactoryHall.create_lights.")
                .def("colliders", &Warehouse::colliders,
                     "ColliderBoxes for all that does not move: hall, racks, barriers, levellers, stairs, ramp and yard. PhysxWorld.add_warehouse "
                     "makes bodies of these and of the pallets.");

        py::enum_<Ladder::Kind>(m, "LadderKind")
                .value("Steel", Ladder::Kind::Steel, "Flat bar stiles and round rungs, welded.")
                .value("Aluminium", Ladder::Kind::Aluminium, "Box section stiles and ribbed rungs, on rubber feet.")
                .value("Timber", Ladder::Kind::Timber, "Turned rungs let through the stiles.");

        py::class_<Ladder::Params>(m, "LadderParams", "Lengths in metres.")
                .def(py::init<>())
                .def_static("leaning", &Ladder::Params::leaning, py::arg("height"), py::arg("kind") = Ladder::Kind::Aluminium,
                            "One to lean on a wall or a roof's edge, with its upper end at `height`.")
                .def_readwrite("kind", &Ladder::Params::kind)
                .def_readwrite("height", &Ladder::Params::height, "Of the landing it leads up to; without rails, of its upper end.")
                .def_readwrite("width", &Ladder::Params::width, "Clear, between the stiles.")
                .def_readwrite("pitch", &Ladder::Params::pitch, "From rung to rung, or as near to it as divides the height evenly.")
                .def_readwrite("lean", &Ladder::Params::lean, "Degrees from upright, the top away from the climber.")
                .def_readwrite("standoff", &Ladder::Params::standoff, "From the rungs back to the wall, spanned by brackets. 0: free of a wall.")
                .def_readwrite("rails", &Ladder::Params::rails,
                               "Handrails go on for 1.1 m above the landing, far enough apart to walk between. Without them the ladder leads nowhere.")
                .def_readwrite("cage", &Ladder::Params::cage, "Hoops round the climber's back, from 2.3 m up. Steel ladders only.")
                .def_readwrite("color", &Ladder::Params::color)
                .def_readwrite("painted", &Ladder::Params::painted, "Or the metal's own surface.")
                .def_readwrite("seed", &Ladder::Params::seed);

        py::class_<Ladder, Group, std::shared_ptr<Ladder>>(
                m, "Ladder",
                "A ladder that goes up +y from its foot on the floor, with the side it is climbed from towards +z. The same params give "
                "the same ladder. CharacterController.add_ladder makes one that the android climbs.")
                .def(py::init([](const Ladder::Params& params) { return Ladder::create(params); }), py::arg("params") = Ladder::Params{})
                .def_property_readonly("params", [](const Ladder& l) { return l.params(); }, "A copy: a ladder does not change.")
                .def_property_readonly("rungs", [](const Ladder& l) { return l.rungs(); }, "Their middles from the lowest up, in the ladder's frame.")
                .def_property_readonly("rung_radius", &Ladder::rungRadius)
                .def_property_readonly("spacing", &Ladder::spacing, "From rung to rung along the stiles.")
                .def("colliders", &Ladder::colliders, "ColliderBoxes for all of it. PhysxWorld.add_collider_boxes makes a body of them.");

        const auto onOff = [](bool on) { return std::string(on ? "True" : "False"); };

        using Fence = SafetyFence;
        using FenceOpening = SafetyFence::Opening;
        using FenceParams = SafetyFence::Params;

        py::enum_<Fence::Infill>(m, "SafetyFenceInfill", "What is in a SafetyFence's panels.")
                .value("Mesh", Fence::Infill::Mesh, "Welded wire, 30 x 50 mm.")
                .value("Clear", Fence::Infill::Clear, "Polycarbonate.")
                .value("Sheet", Fence::Infill::Sheet, "Ribbed sheet steel.");

        py::enum_<FenceOpening::Kind>(m, "SafetyFenceOpeningKind")
                .value("Door", FenceOpening::Kind::Door, "One leaf, hinged.")
                .value("DoubleDoor", FenceOpening::Kind::DoubleDoor)
                .value("SlidingDoor", FenceOpening::Kind::SlidingDoor)
                .value("Gap", FenceOpening::Kind::Gap, "Nothing, or a panel over it.");

        py::class_<FenceOpening>(m, "SafetyFenceOpening", "A way through one side of a SafetyFence, between two posts of its own.")
                .def(py::init([](FenceOpening::Kind kind, int side, float at, float width, float height, float open, bool flipped) {
                         return FenceOpening{kind, side, at, width, height, open, flipped};
                     }),
                     py::arg("kind") = FenceOpening::Kind::Door, py::arg("side") = 0, py::arg("at") = 1.f, py::arg("width") = 1.f, py::arg("height") = 0.f,
                     py::arg("open") = 0.f, py::arg("flipped") = false)
                .def_readwrite("kind", &FenceOpening::kind)
                .def_readwrite("side", &FenceOpening::side, "From corner `side` of the path to the next one.")
                .def_readwrite("at", &FenceOpening::at, "Its middle, from that corner.")
                .def_readwrite("width", &FenceOpening::width, "Clear, between the posts.")
                .def_readwrite("height", &FenceOpening::height, "Of a gap with a panel over it. 0: as high as the fence.")
                .def_readwrite("open", &FenceOpening::open, "Of a door: 0 shut, 1 all the way. Hinged ones open towards the front.")
                .def_readwrite("flipped", &FenceOpening::flipped, "Hinged on the side of the later corner, or sliding that way.")
                .def("__eq__", [](const FenceOpening& a, const FenceOpening& b) { return a == b; }, py::is_operator())
                .def("__repr__", [named, onOff](const FenceOpening& o) {
                    return "SafetyFenceOpening(" + named(o.kind) + ", side=" + std::to_string(o.side) + ", at=" + std::to_string(o.at) + ", width=" + std::to_string(o.width) +
                           ", height=" + std::to_string(o.height) + ", open=" + std::to_string(o.open) + ", flipped=" + onOff(o.flipped) + ")";
                });

        py::class_<FenceParams>(m, "SafetyFenceParams", "Lengths in metres.")
                .def(py::init<>())
                .def_static("cell", &FenceParams::cell, py::arg("length"), py::arg("width"),
                            "A closed fence round a cell of this size about the origin, its front outside. Side 0 is the one at +z, from -x, "
                            "and the others follow counterclockwise as seen from above.")
                .def_property("path", [toPairs](const FenceParams& p) { return toPairs(p.path); },
                              [fromPairs](FenceParams& p, const std::vector<std::pair<float, float>>& path) { p.path = fromPairs(path); },
                              "The corners as (x, z) pairs. The front, where people walk, is to the right of the way along them. A copy: assign a list to change it.")
                .def_readwrite("closed", &FenceParams::closed, "The last corner joined to the first.")
                .def_readwrite("height", &FenceParams::height)
                .def_readwrite("panel_width", &FenceParams::panelWidth, "From post to post at most; a side is divided evenly.")
                .def_readwrite("infill", &FenceParams::infill)
                .def_property("openings", copyOf(&FenceParams::openings), assignTo(&FenceParams::openings), "A copy: assign a list to change it.")
                .def_readwrite("post_color", &FenceParams::postColor)
                .def_readwrite("panel_color", &FenceParams::panelColor, "Of the frames and the mesh.")
                .def_readwrite("sheet_color", &FenceParams::sheetColor, "Of SafetyFenceInfill.Sheet.");

        py::class_<Fence, Group, std::shared_ptr<Fence>>(
                m, "SafetyFence",
                "Safety fencing round machines, along a line on the floor y = 0: posts, framed panels between them, doors, and gaps for conveyors.")
                .def(py::init([](const FenceParams& params) { return Fence::create(params); }), py::arg("params") = FenceParams{})
                .def_property_readonly("params", [](const Fence& f) { return f.params(); }, "A copy, with `openings` for its openings: a fence does not change.")
                .def_property_readonly("openings", [](const Fence& f) { return f.params().openings; },
                                       "The openings as built: each moved to where it fits between the corners, without those there is no room for.")
                .def_property_readonly("posts", [toPairs](const Fence& f) { return toPairs(f.posts()); }, "Where they stand, as (x, z) pairs.")
                .def("colliders", [](const Fence& f) { return f.colliders(); },
                     "ColliderBoxes for the posts, panels and doors, as far open as they are. PhysxWorld.add_collider_boxes makes a body of them.");

        using RailOpening = GuardRail::Opening;
        using RailParams = GuardRail::Params;

        py::enum_<GuardRail::Kind>(m, "GuardRailKind")
                .value("Handrail", GuardRail::Kind::Handrail, "Round tube, with a rail at half height and a toe board.")
                .value("Barrier", GuardRail::Kind::Barrier, "Ribbed beams between square posts.");

        py::class_<RailOpening>(m, "GuardRailOpening", "A way through one side of a GuardRail.")
                .def(py::init([](int side, float at, float width, bool gate, float open, bool flipped) { return RailOpening{side, at, width, gate, open, flipped}; }),
                     py::arg("side") = 0, py::arg("at") = 1.f, py::arg("width") = 0.9f, py::arg("gate") = false, py::arg("open") = 0.f, py::arg("flipped") = false)
                .def_readwrite("side", &RailOpening::side, "From corner `side` of the path to the next one.")
                .def_readwrite("at", &RailOpening::at, "Its middle, from that corner.")
                .def_readwrite("width", &RailOpening::width, "Clear, between the posts. GuardRail.LADDER_OPENING leads to a Ladder with handrails.")
                .def_readwrite("gate", &RailOpening::gate, "Closed by a swing gate that opens towards the front. Handrails only.")
                .def_readwrite("open", &RailOpening::open, "Of the gate: 0 shut, 1 all the way.")
                .def_readwrite("flipped", &RailOpening::flipped, "Hinged on the side of the later corner.")
                .def("__eq__", [](const RailOpening& a, const RailOpening& b) { return a == b; }, py::is_operator())
                .def("__repr__", [onOff](const RailOpening& o) {
                    return "GuardRailOpening(side=" + std::to_string(o.side) + ", at=" + std::to_string(o.at) + ", width=" + std::to_string(o.width) +
                           ", gate=" + onOff(o.gate) + ", open=" + std::to_string(o.open) + ", flipped=" + onOff(o.flipped) + ")";
                });

        py::class_<RailParams>(m, "GuardRailParams", "Lengths in metres.")
                .def(py::init<>())
                .def_static("barrier", &RailParams::barrier, py::arg("beams") = 1, "A yellow barrier with one beam, 0.45 m high, or two, 1.1 m high.")
                .def_readwrite("kind", &RailParams::kind)
                .def_property("path", [toPairs](const RailParams& p) { return toPairs(p.path); },
                              [fromPairs](RailParams& p, const std::vector<std::pair<float, float>>& path) { p.path = fromPairs(path); },
                              "The corners as (x, z) pairs. The front, where people walk, is to the right of the way along them. A copy: assign a list to change it.")
                .def_readwrite("closed", &RailParams::closed, "The last corner joined to the first.")
                .def_readwrite("height", &RailParams::height, "Of a handrail's middle, or a barrier's posts.")
                .def_readwrite("spacing", &RailParams::spacing, "From post to post at most.")
                .def_readwrite("toe_board", &RailParams::toeBoard, "Of a handrail.")
                .def_property("openings", copyOf(&RailParams::openings), assignTo(&RailParams::openings), "A copy: assign a list to change it.")
                .def_readwrite("color", &RailParams::color)
                .def_readwrite("painted", &RailParams::painted, "Or zinc.");

        py::class_<GuardRail, Group, std::shared_ptr<GuardRail>> rail(
                m, "GuardRail", "A handrail for a platform or a stairhead, or a steel barrier that stops a truck, along a line on the floor y = 0.");
        rail.def(py::init([](const RailParams& params) { return GuardRail::create(params); }), py::arg("params") = RailParams{})
                .def_property_readonly("params", [](const GuardRail& r) { return r.params(); }, "A copy, with `openings` for its openings: a rail does not change.")
                .def_property_readonly("openings", [](const GuardRail& r) { return r.params().openings; },
                                       "The openings as built: each moved to where it fits between the corners, without those there is no room for.")
                .def_property_readonly("posts", [toPairs](const GuardRail& r) { return toPairs(r.posts()); }, "Where they stand, as (x, z) pairs.")
                .def("colliders", [](const GuardRail& r) { return r.colliders(); },
                     "ColliderBoxes for all of it, gates as far open as they are. PhysxWorld.add_collider_boxes makes a body of them.");
        rail.attr("LADDER_OPENING") = GuardRail::ladderOpening;

        using YardFence = terrain::Fence;
        using YardGate = terrain::Fence::Gate;
        using YardParams = terrain::Fence::Params;

        py::enum_<YardFence::Style>(m, "FenceStyle")
                .value("Picket", YardFence::Style::Picket, "Upright pales on two rails, between square posts.")
                .value("Board", YardFence::Style::Board, "Close boards under a coping, too high to look over.")
                .value("Ranch", YardFence::Style::Ranch, "Wide boards along the posts, as round a paddock.")
                .value("Roundpole", YardFence::Style::Roundpole, "The Norwegian skigard: split poles laid aslant between pairs of stakes, tied with withies.")
                .value("Iron", YardFence::Style::Iron, "Square bars through flat rails.")
                .value("ChainLink", YardFence::Style::ChainLink, "Netting on steel tubes.");

        py::enum_<YardFence::Top>(m, "FenceTop", "How the pales of FenceStyle.Picket and the bars of FenceStyle.Iron end.")
                .value("Pointed", YardFence::Top::Pointed, "Pales in a point, bars in a spear head.")
                .value("Round", YardFence::Top::Round, "Pales in a half circle, bars in a ball.")
                .value("Flat", YardFence::Top::Flat);

        py::class_<YardGate>(m, "FenceGate", "A gate in one side of a Fence, made like the fence beside it. It opens towards the back.")
                .def(py::init([](int side, float at, float width, bool twoLeaves, float open, bool flipped) { return YardGate{side, at, width, twoLeaves, open, flipped}; }),
                     py::arg("side") = 0, py::arg("at") = 1.f, py::arg("width") = 1.f, py::arg("two_leaves") = false, py::arg("open") = 0.f, py::arg("flipped") = false)
                .def_readwrite("side", &YardGate::side, "From corner `side` of the path to the next one.")
                .def_readwrite("at", &YardGate::at, "Its middle, from that corner.")
                .def_readwrite("width", &YardGate::width, "Clear, between the posts.")
                .def_readwrite("two_leaves", &YardGate::twoLeaves)
                .def_readwrite("open", &YardGate::open, "0 shut, 1 as far as it goes: 100 degrees, or less if another side or a gate beside it is in the way.")
                .def_readwrite("flipped", &YardGate::flipped, "A single leaf hung on the side of the later corner.")
                .def("__eq__", [](const YardGate& a, const YardGate& b) { return a == b; }, py::is_operator())
                .def("__repr__", [onOff](const YardGate& g) {
                    return "FenceGate(side=" + std::to_string(g.side) + ", at=" + std::to_string(g.at) + ", width=" + std::to_string(g.width) +
                           ", two_leaves=" + onOff(g.twoLeaves) + ", open=" + std::to_string(g.open) + ", flipped=" + onOff(g.flipped) + ")";
                });

        py::class_<YardParams>(m, "FenceParams", "Lengths in metres.")
                .def(py::init<>())
                .def_static("of", &YardParams::of, py::arg("style"), "The usual height, spacing, finish and colour of a style.")
                .def_static("plot", &YardParams::plot, py::arg("style"), py::arg("length"), py::arg("width"),
                            "The same in a closed line round a plot of this size about the origin, its front outside. Side 0 is the one at +z, from -x, "
                            "and the others follow counterclockwise as seen from above.")
                .def_readwrite("style", &YardParams::style, "This alone; FenceParams.of sets what goes with it too.")
                .def_property("path", [toPairs](const YardParams& p) { return toPairs(p.path); },
                              [fromPairs](YardParams& p, const std::vector<std::pair<float, float>>& path) { p.path = fromPairs(path); },
                              "The corners as (x, z) pairs. The front, which faces the road, is to the right of the way along them. A copy: assign a list to change it.")
                .def_readwrite("closed", &YardParams::closed, "The last corner joined to the first.")
                .def_readwrite("height", &YardParams::height, "To the top of the pales, boards, rails or net.")
                .def_readwrite("post_spacing", &YardParams::postSpacing, "At most; a side is divided evenly.")
                .def_readwrite("top", &YardParams::top)
                .def_property("gates", copyOf(&YardParams::gates), assignTo(&YardParams::gates), "A copy: assign a list to change it.")
                .def_readwrite("painted", &YardParams::painted, "Or bare wood, or zinc.")
                .def_readwrite("color", &YardParams::color, "Of the paint, or of the bare wood or zinc.")
                .def_readwrite("weathering", &YardParams::weathering, "0 new, 1 old.")
                .def_readwrite("seed", &YardParams::seed, "Of what differs from board to board.");

        py::class_<YardFence, Group, std::shared_ptr<YardFence>>(
                m, "Fence", "A fence for a garden, a farm or a boundary, with gates to match, along a line on the ground y = 0. SafetyFence is the one for round machines.")
                .def(py::init([](const YardParams& params) { return YardFence::create(params); }), py::arg("params") = YardParams{})
                .def_property_readonly("params", [](const YardFence& f) { return f.params(); }, "A copy, with `gates` for its gates.")
                .def_property_readonly("gates", [](const YardFence& f) { return f.params().gates; },
                                       "The gates as built: each moved to where it fits, without those there is no room for.")
                .def_property_readonly("posts", [toPairs](const YardFence& f) { return toPairs(f.posts()); }, "Where they stand, as (x, z) pairs.")
                .def("swing", &YardFence::swing, py::arg("gate"), py::arg("open"),
                     "Swings `gates[gate]` without building the fence again: 0 shut, 1 all the way. A body made of its colliders does not follow.")
                .def("colliders", [](const YardFence& f) { return f.colliders(); },
                     "ColliderBoxes for all of it, gates as far open as they are. PhysxWorld.add_collider_boxes makes a body of them.");
    }

}// namespace threepp_py
