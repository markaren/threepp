// Bake: textures for a mesh out of a more detailed shape (extras/geometry/Bake.hpp).
#include "bindings.hpp"
#include "float_arrays.hpp"

#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/Bake.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <memory>
#include <optional>
#include <span>
#include <string>

using namespace threepp;
namespace py = pybind11;

namespace {

    using threepp_py::Floats;

    std::span<const float> span(const Floats& a) { return {a.data(), static_cast<std::size_t>(a.size())}; }

    std::vector<py::ssize_t> shape(std::size_t first, const py::array& like) {
        std::vector<py::ssize_t> to{static_cast<py::ssize_t>(first)};
        for (py::ssize_t i = 1; i < like.ndim(); ++i) to.push_back(like.shape(i));
        return to;
    }

    // (V,) or (V, C) values of vertices, as (N,) or (N, C) of texels.
    template<class T>
    py::array_t<float> interpolated(const T& self, const py::object& values) {
        const Floats v = threepp_py::floatsOf(values);
        if (v.ndim() < 1 || v.shape(0) == 0) throw py::value_error("Bake: no values");
        std::vector<float> out;
        const auto channels = v.size() / v.shape(0);
        {
            py::gil_scoped_release release;
            out = self.interpolate(span(v), static_cast<int>(channels));
        }
        const std::size_t n = out.size() / static_cast<std::size_t>(channels);
        return threepp_py::handedOver<float>(std::move(out), shape(n, v));
    }

    py::array_t<unsigned int> triangles(const std::vector<Bake::Spot>& spots) {
        py::array_t<unsigned int> to(static_cast<py::ssize_t>(spots.size()));
        for (std::size_t i = 0; i < spots.size(); ++i) to.mutable_data()[i] = spots[i].triangle;
        return to;
    }

    Floats weights(const std::vector<Bake::Spot>& spots) {
        Floats to({static_cast<py::ssize_t>(spots.size()), py::ssize_t{3}});
        float* w = to.mutable_data();
        for (std::size_t i = 0; i < spots.size(); ++i) w[3 * i] = 1.f - spots[i].b - spots[i].c, w[3 * i + 1] = spots[i].b, w[3 * i + 2] = spots[i].c;
        return to;
    }

}// namespace

namespace threepp_py {

    void init_bake(py::module_& m) {

        py::class_<Bake> bake(m, "Bake",
                              "Textures for a mesh with a uv: what a detailed shape looks like, kept as pictures on a light one, which "
                              "then looks like it with a fraction of its triangles.\n\n"
                              "    light = tp.unwrap(sdf.mesh(troll, low, high, .05).geometry()).geometry\n"
                              "    bake = tp.Bake(light, 4096)\n"
                              "    on = bake.onto(troll, reach=.05)       # the place on it that each texel stands for\n"
                              "    m = tp.MeshStandardMaterial()\n"
                              "    m.normal_map = bake.normal_map(on.normals)\n"
                              "    m.map = bake.texture(paint(on.positions))\n\n"
                              "The detailed shape can be a geometry or a function as sdf.mesh() takes. Colours need not come from "
                              "anywhere: `positions` says where on the surface each texel lies, and the rest can be worked out from that. "
                              "An array with one row for each texel goes by the order of `texels` everywhere.");

        py::class_<Bake::Places>(bake, "Places", "Where on a shape each texel lies.")
                .def_property_readonly("positions", [](const Bake::Places& p) { return rows(p.positions); }, "(N, 3) float32.")
                .def_property_readonly("normals", [](const Bake::Places& p) { return rows(p.normals); }, "(N, 3) float32, of unit length.")
                .def_property_readonly("found", [](const Bake::Places& p) { return py::array_t<bool>(static_cast<py::ssize_t>(p.found.size()), reinterpret_cast<const bool*>(p.found.data())); },
                                       "(N,) bool: whether the shape was there. If not, the place is the nearest one on a geometry, or the texel's own "
                                       "with a function; and the normal is the texel's own.")
                .def_property_readonly("triangles", [](const Bake::Places& p) { return triangles(p.spots); }, "(N,) uint32: the triangle it is on. Empty for a function.")
                .def_property_readonly("weights", [](const Bake::Places& p) { return weights(p.spots); }, "(N, 3) float32: how much of each corner is in it.")
                .def("interpolate", &interpolated<Bake::Places>, py::arg("values"),
                     "What each texel has of something that the vertices of the detailed geometry have: (V,) or (V, C) values, as (N,) or (N, C).");

        bake.def(py::init([](const BufferGeometry& geometry, int size) {
                     py::gil_scoped_release release;
                     return std::make_unique<Bake>(geometry, size);
                 }),
                 py::arg("geometry"), py::arg("size") = 2048,
                 "A picture with `size` texels to a side for a geometry with a uv, such as unwrap() gives it. The geometry is copied.")
                .def_property_readonly("size", &Bake::size)
                .def_property_readonly("texel_size", &Bake::texelSize, "How wide a texel is on the surface, taken over all of it.")
                .def_property_readonly("texel_sizes", [](const Bake& b) {
                         auto wide = b.texelSizes();
                         const auto n = static_cast<py::ssize_t>(wide.size());
                         return handedOver<float>(std::move(wide), {n});
                     }, "(N,) float32: how wide each of them is. They differ where unwrap() was given a detail.")
                .def_property_readonly("texels", [](const Bake& b) { return py::array_t<unsigned int>(static_cast<py::ssize_t>(b.texels().size()), b.texels().data()); },
                                       "(N,) uint32: the texels that the surface shows any of, as column + size * row. The first row is v = 0.")
                .def_property_readonly("triangles", [](const Bake& b) { return triangles(b.spots()); }, "(N,) uint32: the triangle each lies on.")
                .def_property_readonly("weights", [](const Bake& b) { return weights(b.spots()); }, "(N, 3) float32: how much of each of its corners is in it.")
                .def_property_readonly("positions", [](const Bake& b) { return rows(b.positions()); }, "(N, 3) float32: the place on the surface that each shows.")
                .def_property_readonly("normals", [](const Bake& b) { return rows(b.normals()); }, "(N, 3) float32: which way the surface is shaded there, of unit length.")
                .def("interpolate", &interpolated<Bake>, py::arg("values"),
                     "What each texel has of something that the vertices have: (V,) or (V, C) values, as (N,) or (N, C).")
                .def("onto", [](const Bake& b, const BufferGeometry& detailed, float reach) {
                         py::gil_scoped_release release;
                         return b.onto(detailed, reach);
                     },
                     py::arg("detailed"), py::arg("reach"),
                     "Each texel's place on a more detailed shape: what one sees of it looking straight at the texel from `reach` in "
                     "front of it, and as far behind. That is how far apart the two may be; what lies farther off isn't found, and with "
                     "more than is needed some of it may be of a neighbour, as where two fingers lie side by side.")
                .def("onto", [](const Bake& b, const py::function& distance, float reach, std::size_t batch) {
                         const auto ask = distancesOf(distance, "Bake.onto");
                         py::gil_scoped_release release;
                         return b.onto(ask, reach, batch);
                     },
                     py::arg("distance"), py::arg("reach"), py::arg("batch") = std::size_t{400'000},
                     "The same on a solid given by its distances, a function as in sdf.mesh(). The normals are its slope over a texel.")
                .def("relief", [](const Bake& b, const py::object& heights, const std::optional<py::object>& positions, const std::optional<py::object>& normals) {
                         const Floats h = floatsOf(heights);
                         const auto given = [](const std::optional<py::object>& o) { return o && !o->is_none(); };
                         if (given(positions) != given(normals)) throw py::value_error("Bake.relief: positions and normals go together");
                         std::vector<Vector3> at, up, out;
                         if (given(positions)) at = pointsOf(*positions, "Bake.relief: the positions"), up = pointsOf(*normals, "Bake.relief: the normals");
                         {
                             py::gil_scoped_release release;
                             if (at.empty()) at = b.positions(), up = b.normals();
                             out = b.relief(span(h), at, up);
                         }
                         return rows(std::move(out));
                     },
                     py::arg("heights"), py::arg("positions") = py::none(), py::arg("normals") = py::none(),
                     "The normals of a surface that stands out by so much at each texel, given as (N,) heights: folds, pores, scales. "
                     "It stands out from the mesh, or from a more detailed shape with the positions and normals that onto() found.")
                .def("normal_map", [](const Bake& b, const py::object& normals) -> std::shared_ptr<Texture> {
                         const auto up = pointsOf(normals, "Bake.normal_map: the normals");
                         py::gil_scoped_release release;
                         return b.normalMap(up);
                     },
                     py::arg("normals"), "A material's normal_map for the surface to face the way these (N, 3) normals do.")
                .def("texture", [](const Bake& b, const py::object& values, bool srgb) -> std::shared_ptr<Texture> {
                         const py::array a = arrayOf(values);
                         const auto channels = a.ndim() == 1 ? 1 : a.ndim() == 2 ? static_cast<int>(a.shape(1)) : 0;
                         if (a.dtype().kind() == 'u' && a.itemsize() == 1) {
                             const std::span<const unsigned char> bytes(static_cast<const unsigned char*>(a.data()), static_cast<std::size_t>(a.size()));
                             py::gil_scoped_release release;
                             return b.texture(bytes, channels, srgb);
                         }
                         if (a.dtype().kind() != 'f') throw py::value_error("Bake.texture: the values must be floats from 0 to 1 or uint8, not " + std::string(py::str(a.dtype())));
                         const Floats f(a);
                         py::gil_scoped_release release;
                         return b.texture(span(f), channels, srgb);
                     },
                     py::arg("values"), py::arg("srgb") = true,
                     "A texture out of a value for each texel, a single one (N,), a colour (N, 3) or a colour with alpha (N, 4). Floats go "
                     "from 0 to 1, and with srgb=True they are linear colours that are stored as sRGB, which is right for map and emissive_map. "
                     "srgb=False is for roughness_map, metalness_map and ao_map. uint8 values are stored as they are.")
                .def("picture", [](const Bake& b, const py::object& values) {
                         const py::array a = arrayOf(values);
                         const auto n = static_cast<py::ssize_t>(b.texels().size());
                         if (a.ndim() < 1 || a.shape(0) != n) throw py::value_error("Bake.picture: there are " + std::to_string(n) + " texels, not " + std::to_string(a.ndim() < 1 ? 0 : a.shape(0)));
                         auto to = shape(static_cast<std::size_t>(b.size()), a);
                         to.insert(to.begin(), b.size());
                         py::array out(a.dtype(), to);
                         const std::size_t bytes = static_cast<std::size_t>(a.nbytes()) / static_cast<std::size_t>(n);
                         const auto* from = static_cast<const char*>(a.data());
                         auto* into = static_cast<char*>(out.mutable_data());
                         const auto& nearest = b.nearest();
                         py::gil_scoped_release release;
                         ThreadPool::shared().parallelFor(0, b.size(), [&](int y) {
                             const auto s = static_cast<std::size_t>(b.size());
                             for (std::size_t i = static_cast<std::size_t>(y) * s; i < static_cast<std::size_t>(y + 1) * s; ++i) std::memcpy(into + i * bytes, from + nearest[i] * bytes, bytes);
                         });
                         return out;
                     },
                     py::arg("values"),
                     "The whole picture, (size, size) or (size, size, C), out of a value for each texel, (N,) or (N, C). What the surface shows "
                     "nothing of has the value of the texel nearest to it. The first row is v = 0, as data_texture() wants it; a file has it last.");
    }

}// namespace threepp_py
