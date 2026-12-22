// Pallets, pallet racking and ladders (extras/industrial), exposed to Python.
//
//   params = tp.PalletRackParams()
//   params.bays = 4
//   rack = tp.PalletRack(params)
//   scene.add(rack)
//   steel, pallets = world.add_pallet_rack(rack, loose=True)   # with PhysX; see bind_physx.cpp
#include "bindings.hpp"

#include "threepp/core/BufferGeometry.hpp"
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
