// Pallets, pallet racking, the factory hall and ladders (extras/industrial), exposed to Python.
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
#include "bindings.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/industrial/FactoryHall.hpp"
#include "threepp/extras/industrial/Ladder.hpp"
#include "threepp/extras/industrial/Pallet.hpp"
#include "threepp/extras/industrial/PalletRack.hpp"
#include "threepp/materials/Material.hpp"

#include <pybind11/stl.h>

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

        m.def("make_pallet_geometry", &makePalletGeometry, py::arg("seed") = 0,
              "An EUR pallet, 1.2 m along x and 0.8 m along z, standing on y = 0. The colours are in the vertices.");
        m.def("make_load_geometry", [](LoadKind kind, float maxHeight, std::uint64_t seed) { return makeLoadGeometry(kind, maxHeight, seed); },
              py::arg("kind"), py::arg("max_height") = 1.2f, py::arg("seed") = 0,
              "The goods alone, standing on y = 0. None for LoadKind.Empty, and when nothing of the kind is low enough.");
        m.def("make_pallet_material", [] { return material_to_py(makePalletMaterial()); });
        m.def("make_load_material", [](LoadKind kind) { return material_to_py(makeLoadMaterial(kind)); }, py::arg("kind"));
        m.def("create_pallet", &createPallet, py::arg("kind") = LoadKind::Cartons, py::arg("max_height") = 1.2f, py::arg("seed") = 0,
              "A pallet with its goods, a Group of the meshes 'pallet' and 'load'. max_height is that of the goods.");
        m.def("pallet_colliders", &palletColliders, py::arg("kind") = LoadKind::None, py::arg("max_height") = 1.2f, py::arg("seed") = 0,
              "The ColliderBoxes of create_pallet() with the same arguments. Forks go in from all four sides. "
              "PhysxWorld.add_collider_boxes makes a body of them.");

        py::class_<PalletRack::Params>(m, "PalletRackParams", "Lengths in metres.")
                .def(py::init<>())
                .def_readwrite("bays", &PalletRack::Params::bays)
                .def_readwrite("levels", &PalletRack::Params::levels, "Pairs of beams above each other.")
                .def_readwrite("bay_width", &PalletRack::Params::bayWidth, "Clear width between uprights: 2.7 holds three pallets, 1.8 two.")
                .def_readwrite("depth", &PalletRack::Params::depth, "Over the uprights. The pallets reach 50 mm out on both sides of 1.1.")
                .def_readwrite("level_height", &PalletRack::Params::levelHeight, "Floor to the top of the first beam, and from beam to beam.")
                .def_readwrite("headroom", &PalletRack::Params::headroom, "Uprights above the last beam.")
                .def_readwrite("floor_pallets", &PalletRack::Params::floorPallets, "Pallets under the first beam too.")
                .def_readwrite("guards", &PalletRack::Params::guards, "Column guards on the aisle side.")
                .def_readwrite("fill", &PalletRack::Params::fill, "Share of the places that hold a pallet.")
                .def_readwrite("seed", &PalletRack::Params::seed)
                .def_readwrite("upright_color", &PalletRack::Params::uprightColor)
                .def_readwrite("beam_color", &PalletRack::Params::beamColor)
                .def_readwrite("guard_color", &PalletRack::Params::guardColor);

        py::class_<PalletRack::Place>(m, "PalletRackPlace", "A place for a pallet, in the rack's frame.")
                .def_readonly("bay", &PalletRack::Place::bay)
                .def_readonly("level", &PalletRack::Place::level, "0 is the floor.")
                .def_readonly("column", &PalletRack::Place::column, "Along the bay, from -x.")
                .def_readonly("occupied", &PalletRack::Place::occupied)
                .def_readonly("load", &PalletRack::Place::load)
                .def_readonly("position", &PalletRack::Place::position, "Under the middle of the pallet.")
                .def_readonly("yaw", &PalletRack::Place::yaw, "About y, of a pallet with its length along x.")
                .def_readonly("load_height", &PalletRack::Place::loadHeight, "Of the goods, without the pallet.")
                .def_readonly("colliders", &PalletRack::Place::colliders, "The pallet and its goods, in the frame of position and yaw.");

        py::class_<PalletRack, Group, std::shared_ptr<PalletRack>>(
                m, "PalletRack",
                "A run of selective pallet racking with loaded EUR pallets, along x with its aisle side towards +z. "
                "Its origin is on the floor, in the middle. Drawn instanced; the same params give the same rack.")
                .def(py::init([](const PalletRack::Params& params) { return PalletRack::create(params); }),
                     py::arg("params") = PalletRack::Params{})
                .def_property_readonly("params", [](const PalletRack& r) { return r.params(); }, "A copy: a rack does not change.")
                .def_property_readonly("places", [](const PalletRack& r) { return r.places(); })
                .def_property_readonly("length", &PalletRack::length, "Over the uprights.")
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

        py::class_<HallParams>(m, "FactoryHallParams", "Lengths in metres.")
                .def(py::init<>())
                .def_readwrite("bays", &HallParams::bays)
                .def_readwrite("bay_length", &HallParams::bayLength, "Between the frames, along x.")
                .def_readwrite("span", &HallParams::span, "Between the long walls, along z.")
                .def_readwrite("clear_height", &HallParams::clearHeight, "Floor to the underside of the trusses.")
                .def_readwrite("roof_pitch", &HallParams::roofPitch, "Rise per metre.")
                .def_readwrite("standard", &HallParams::standard,
                               "The openings of FactoryHall.standard_openings(), which gate_width to windows steer, or `openings` instead.")
                .def_readwrite("openings", &HallParams::openings, "Assign a list: what is read is a copy, and appending to it changes nothing.")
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
    }

}// namespace threepp_py
