// threepp.sdf: solids as distance functions, and their triangles (extras/geometry/Sdf.hpp).
//
// The shapes take (N,3) points and give N distances, on all cores. mesh() takes any function
// from points to distances: one made of these, of numpy, or one that runs on the GPU in torch
// or Warp.
#include "bindings.hpp"
#include "float_arrays.hpp"
#include "named_parts.hpp"

#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "threepp/core/BufferGeometry.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>

using namespace threepp;
using namespace threepp_py;
namespace py = pybind11;

namespace {

    using Place = std::variant<Vector3, std::array<float, 3>>;// tp.Vector3, or three numbers

    Vector3 vec(const Place& v) {
        if (const auto* xyz = std::get_if<std::array<float, 3>>(&v)) return {(*xyz)[0], (*xyz)[1], (*xyz)[2]};
        return std::get<Vector3>(v);
    }

    std::size_t countOf(const Floats& points) {
        if (points.ndim() != 2 || points.shape(1) != 3) throw py::value_error("points must be an (N, 3) array");
        return static_cast<std::size_t>(points.shape(0));
    }

    // fn(point, i) for each of them, without the GIL.
    template<class Fn>
    void eachPoint(const Floats& points, const Fn& fn) {
        const std::size_t n = countOf(points);
        const float* p = points.data();
        py::gil_scoped_release release;
        constexpr std::size_t kBlock = 1024;
        ThreadPool::shared().parallelFor(0, static_cast<int>((n + kBlock - 1) / kBlock), [&](int b) {
            const std::size_t from = static_cast<std::size_t>(b) * kBlock;
            for (std::size_t i = from; i < std::min(from + kBlock, n); ++i) fn(Vector3(p[3 * i], p[3 * i + 1], p[3 * i + 2]), i);
        });
    }

    template<class Fn>
    Floats distances(const Floats& points, const Fn& fn) {
        Floats out(static_cast<py::ssize_t>(countOf(points)));
        float* d = out.mutable_data();
        eachPoint(points, [&](const Vector3& p, std::size_t i) { d[i] = fn(p); });
        return out;
    }

    py::array_t<float> numbers(std::vector<float> from) {
        const auto n = static_cast<py::ssize_t>(from.size());
        return handedOver<float>(std::move(from), {n});
    }

    // The vertices of a geometry, or points.
    std::vector<Vector3> placesOf(const py::object& at, const std::string& who) {
        if (!py::isinstance<BufferGeometry>(at)) return pointsOf(at, who + ": what isn't a geometry");
        const auto* position = at.cast<const BufferGeometry&>().getAttribute<float>("position");
        if (!position) throw py::value_error(who + ": the geometry has no positions");
        std::vector<Vector3> points(static_cast<std::size_t>(position->count()));
        for (std::size_t i = 0; i < points.size(); ++i) points[i].set(position->getX(i), position->getY(i), position->getZ(i));
        return points;
    }

    void put(NamedParts& parts, NamedParts::How how, const std::string& part, const py::function& distance, const std::optional<Place>& low, const std::optional<Place>& high, float blend) {
        if (low.has_value() != high.has_value()) throw py::value_error("sdf.Parts: a box goes from low to high");
        parts.add(how, part, distance, low ? Box3(vec(*low), vec(*high)) : sdf::Parts::everywhere(), blend);
    }

    using FinerBox = std::tuple<Place, Place, float>;

    template<class Mesh>
    sdf::Surface meshed(const Mesh& mesh, const Place& low, const Place& high, int pulls, float crumbs, float normals, const std::vector<FinerBox>& finer) {
        sdf::MeshOptions options;
        options.pulls = pulls, options.crumbs = crumbs, options.normals = normals;
        for (const auto& [from, to, cell] : finer) options.finer.push_back({Box3(vec(from), vec(to)), cell});
        sdf::Surface s;
        {
            py::gil_scoped_release release;
            s = mesh(Box3(vec(low), vec(high)), options);
        }
        if (s.empty()) throw py::value_error("sdf.mesh: there is no surface inside the box");
        return s;
    }

}// namespace

namespace threepp_py {

    void init_sdf(py::module_& root) {

        auto m = root.def_submodule("sdf",
                                    "Solids as functions: how far each of (N, 3) points is from a shape, below zero inside it. And\n"
                                    "the triangles of such a solid.\n\n"
                                    "    def pear(p):\n"
                                    "        d = sdf.join(sdf.sphere(p, (0, 0, 0), .5), sdf.sphere(p, (0, .6, 0), .3), .25)\n"
                                    "        return d + .01 * sdf.fbm(p * 6)\n\n"
                                    "    surface = sdf.mesh(pear, (-1, -1, -1), (1, 1.5, 1), .02)\n"
                                    "    mesh = tp.Mesh(surface.geometry(), material)");

        // ---- shapes ------------------------------------------------------------
        m.def("local", [](const Floats& points, const Place& at, const Quaternion& turn) {
                 Floats out({static_cast<py::ssize_t>(countOf(points)), py::ssize_t{3}});
                 float* q = out.mutable_data();
                 eachPoint(points, [&, at = vec(at)](const Vector3& p, std::size_t i) {
                     const Vector3 v = sdf::local(p, at, turn);
                     q[3 * i] = v.x, q[3 * i + 1] = v.y, q[3 * i + 2] = v.z;
                 });
                 return out;
             },
              py::arg("points"), py::arg("at"), py::arg("turn"),
              "The points as a thing sees them that stands `at` a place and is turned by `turn`: any shape about the "
              "origin can be put anywhere with it.");
        m.def("sphere", [](const Floats& points, const Place& at, float radius) { return distances(points, [&, at = vec(at)](const Vector3& p) { return sdf::sphere(p, at, radius); }); },
              py::arg("points"), py::arg("at"), py::arg("radius"));
        m.def("ellipsoid", [](const Floats& points, const Place& at, const Place& radii) { return distances(points, [&, at = vec(at), radii = vec(radii)](const Vector3& p) { return sdf::ellipsoid(p, at, radii); }); },
              py::arg("points"), py::arg("at"), py::arg("radii"), "Exact on the surface, and near enough away from it.");
        m.def("cone", [](const Floats& points, const Place& a, const Place& b, float ra, float rb) { return distances(points, [&, a = vec(a), b = vec(b)](const Vector3& p) { return sdf::cone(p, a, b, ra, rb); }); },
              py::arg("points"), py::arg("a"), py::arg("b"), py::arg("ra"), py::arg("rb"),
              "Round at both ends, its radius running from `ra` at `a` to `rb` at `b`.");
        m.def("capsule", [](const Floats& points, const Place& a, const Place& b, float radius) { return distances(points, [&, a = vec(a), b = vec(b)](const Vector3& p) { return sdf::capsule(p, a, b, radius); }); },
              py::arg("points"), py::arg("a"), py::arg("b"), py::arg("radius"));
        m.def("box", [](const Floats& points, const Place& at, const Place& half, float rounded) { return distances(points, [&, at = vec(at), half = vec(half)](const Vector3& p) { return sdf::box(p, at, half, rounded); }); },
              py::arg("points"), py::arg("at"), py::arg("half"), py::arg("rounded") = 0.f,
              "`half` its size along each axis, its edges and corners rounded.");
        m.def("cylinder", [](const Floats& points, const Place& at, float radius, float half_height, float rounded) { return distances(points, [&, at = vec(at)](const Vector3& p) { return sdf::cylinder(p, at, radius, half_height, rounded); }); },
              py::arg("points"), py::arg("at"), py::arg("radius"), py::arg("half_height"), py::arg("rounded") = 0.f, "Standing along y.");
        m.def("torus", [](const Floats& points, const Place& at, float radius, float tube) { return distances(points, [&, at = vec(at)](const Vector3& p) { return sdf::torus(p, at, radius, tube); }); },
              py::arg("points"), py::arg("at"), py::arg("radius"), py::arg("tube"), "Lying round y.");
        m.def("halfspace", [](const Floats& points, const Place& at, const Place& normal) {
                 const float length = vec(normal).length();
                 if (!(length > 0.f)) throw py::value_error("halfspace: the normal has no length");
                 const Vector3 n = vec(normal) * (1.f / length);
                 return distances(points, [&, at = vec(at)](const Vector3& p) { return sdf::halfspace(p, at, n); });
             },
              py::arg("points"), py::arg("at"), py::arg("normal"), "All of space on the side the normal points away from.");
        m.def("tube", [](const Floats& points, const Floats& line, const Floats& radii, float blend) {
                 const std::size_t n = countOf(line);
                 if (n == 0 || radii.ndim() != 1 || static_cast<std::size_t>(radii.shape(0)) != n) throw py::value_error("tube: one radius for each place of the line");
                 std::vector<sdf::Knot> knots(n);
                 for (std::size_t i = 0; i < n; ++i) knots[i] = {Vector3(line.data()[3 * i], line.data()[3 * i + 1], line.data()[3 * i + 2]), radii.data()[i]};
                 return distances(points, [&](const Vector3& p) { return sdf::tube(p, knots, blend); });
             },
              py::arg("points"), py::arg("line"), py::arg("radii"), py::arg("blend") = 0.f,
              "A limb through a line of places, each with its own radius.");

        // ---- putting them together ---------------------------------------------
        m.def("join", py::vectorize([](float a, float b, float blend) { return sdf::join(a, b, blend); }), py::arg("a"), py::arg("b"), py::arg("blend") = 0.f,
              "Both of them, running into each other where they are less than `blend` apart.");
        m.def("meet", py::vectorize([](float a, float b, float blend) { return sdf::meet(a, b, blend); }), py::arg("a"), py::arg("b"), py::arg("blend") = 0.f,
              "Where both are, the edge between them rounded.");
        m.def("cut", py::vectorize([](float a, float b, float blend) { return sdf::cut(a, b, blend); }), py::arg("a"), py::arg("b"), py::arg("blend") = 0.f,
              "The first without the second.");

        // ---- noise -------------------------------------------------------------
        m.def("noise", [](const Floats& points, int seed) { return distances(points, [&](const Vector3& p) { return sdf::noise(p, seed); }); },
              py::arg("points"), py::arg("seed") = 0, "Smooth and without order, -1..1, with one bump or hollow to about every unit.");
        m.def("fbm", [](const Floats& points, int octaves, int seed) { return distances(points, [&](const Vector3& p) { return sdf::fbm(p, octaves, seed); }); },
              py::arg("points"), py::arg("octaves") = 4, py::arg("seed") = 0, "Noise on noise, each octave half as large and half as strong.");
        m.def("ridged", [](const Floats& points, int octaves, int seed) { return distances(points, [&](const Vector3& p) { return sdf::ridged(p, octaves, seed); }); },
              py::arg("points"), py::arg("octaves") = 4, py::arg("seed") = 0, "The same with sharp crests, -1..1.");
        m.def("cells", [](const Floats& points, int seed, float jitter) {
                 const auto n = static_cast<py::ssize_t>(countOf(points));
                 Floats nearest(n), next(n), number(n);
                 float *a = nearest.mutable_data(), *b = next.mutable_data(), *c = number.mutable_data();
                 eachPoint(points, [&](const Vector3& p, std::size_t i) {
                     const sdf::Cell cell = sdf::cells(p, seed, jitter);
                     a[i] = cell.nearest, b[i] = cell.next, c[i] = cell.number;
                 });
                 return py::make_tuple(nearest, next, number);
             },
              py::arg("points"), py::arg("seed") = 0, py::arg("jitter") = 1.f,
              "Space parted into cells round points of which there is one to every unit: how far the nearest of them is, how "
              "far the next one, and the cell's own number, 0..1.");

        // ---- triangles ---------------------------------------------------------
        py::class_<sdf::Surface>(m, "Surface", "Triangles that share their vertices, wound to be seen from outside.")
                .def_property_readonly("empty", &sdf::Surface::empty)
                .def_property_readonly("positions", [](const sdf::Surface& s) { return rows(s.positions); }, "(V, 3) float32.")
                .def_property_readonly("normals", [](const sdf::Surface& s) { return rows(s.normals); }, "(V, 3) float32, from the slope of the distances.")
                .def_property_readonly("index", [](const sdf::Surface& s) {
                         py::array_t<unsigned int> to({static_cast<py::ssize_t>(s.index.size() / 3), py::ssize_t{3}});
                         if (!s.index.empty()) std::memcpy(to.mutable_data(), s.index.data(), s.index.size() * sizeof(unsigned int));
                         return to;
                     }, "(T, 3) uint32.")
                .def("geometry", &sdf::Surface::geometry, "A BufferGeometry with position, normal and index.");

        // ---- parts that have names ---------------------------------------------
        py::class_<NamedPart, std::shared_ptr<NamedPart>>(m, "Part", "What there is to know of one of the Parts.")
                .def(py::init([](bool mirrored, std::vector<NamedBone> bones, float soft, float give, float cell, float detail) {
                         return std::make_shared<NamedPart>(NamedPart{mirrored, std::move(bones), soft, give, cell, detail});
                     }),
                     py::arg("mirrored") = false, py::arg("bones") = std::vector<NamedBone>{}, py::arg("soft") = 1.f, py::arg("give") = -1.f, py::arg("cell") = 0.f, py::arg("detail") = 0.f)
                .def_readwrite("mirrored", &NamedPart::mirrored,
                               "It is there once more on the other side of x = 0. Its shapes are the one where x is above 0, and are only asked about that side.")
                .def_property(
                        "bones", [](const NamedPart& p) { return py::tuple(py::cast(p.bones)); }, [](NamedPart& p, std::vector<NamedBone> bones) { p.bones = std::move(bones); },
                        "The bones that hold its skin, by name or number; of a mirrored part those of both sides, and each holds what is on its own. "
                        "Without any it goes with what it sits on.")
                .def_readwrite("soft", &NamedPart::soft, "How softly those go over into each other, as `soft` of skin_weights().")
                .def_readwrite("give", &NamedPart::give,
                               "Over how far its skin goes over into that of the parts round it. Below 0: as far as its shapes run into them.")
                .def_readwrite("cell", &NamedPart::cell, "How far apart the nodes of the mesh are in the boxes of its shapes, at most. 0: as everywhere else.")
                .def_readwrite("detail", &NamedPart::detail,
                               "How many times finer it is than the rest, in the triangles that thinning leaves and in the texture. 0: as what it sits on, "
                               "and that is 1 for the first.");

        py::class_<NamedParts, std::shared_ptr<NamedParts>>(m, "Parts",
                                                            "A solid made of parts that have names, so that what comes after the sculpting knows what is what: where the mesh has to "
                                                            "be finer, which bones hold which skin, and where triangles and texture are worth more.\n\n"
                                                            "    hare = sdf.Parts()\n"
                                                            "    hare[\"body\"].bones = [\"hips\", \"back\", \"chest\"]\n"
                                                            "    hare[\"ear\"] = sdf.Part(mirrored=True, bones=[\"left ear\", \"right ear\"], cell=.1, detail=2)\n"
                                                            "    hare.join(\"body\", body, (-6, 3, -14), (6, 16, 8))\n"
                                                            "    hare.join(\"ear\", ear, (0, 15, 4), (5, 26, 9), blend=1)      # runs into the body\n\n"
                                                            "    skin = sdf.mesh(hare, (-8, -1, -16), (8, 28, 14), .4).geometry()\n"
                                                            "    tp.set_skin_weights(skin, tp.skin_weights(skin, skeleton, parts=hare))\n"
                                                            "    skin = tp.thin_geometry(skin, .02, detail=hare.detail(skin))   # an ear is within half of that\n"
                                                            "    skin = tp.unwrap(skin, detail=hare.detail(skin)).geometry      # and has twice the texels to its length\n\n"
                                                            "`body` and `ear` are functions as mesh() takes. Each is only asked about what is near its box, which is where the time "
                                                            "goes. Several may go by one name: together they are the part. All of it is again such a function.")
                .def(py::init<>())
                .def("__getitem__", &NamedParts::at, py::arg("name"), "What is known of a part, to be read and changed. If there is none by that name, there is one from now on.")
                .def("__setitem__", &NamedParts::set, py::arg("name"), py::arg("part").none(false))
                .def("__contains__", [](const NamedParts& p, const std::string& name) { return std::find(p.names().begin(), p.names().end(), name) != p.names().end(); }, py::arg("name"))
                .def_property_readonly("names", [](const NamedParts& p) { return p.names(); }, "In the order they were first named in.")
                .def("join", [](NamedParts& self, const std::string& part, const py::function& distance, const std::optional<Place>& low, const std::optional<Place>& high, float blend) { put(self, NamedParts::How::Join, part, distance, low, high, blend); },
                     py::arg("part"), py::arg("distance"), py::arg("low") = py::none(), py::arg("high") = py::none(), py::arg("blend") = 0.f,
                     "Puts a shape to a part. All of it is in the box from `low` to `high`, and it runs into what is there already where they are less "
                     "than `blend` apart. Without a box it is asked about everything.")
                .def("cut", [](NamedParts& self, const std::string& part, const py::function& distance, const std::optional<Place>& low, const std::optional<Place>& high, float blend) { put(self, NamedParts::How::Cut, part, distance, low, high, blend); },
                     py::arg("part"), py::arg("distance"), py::arg("low") = py::none(), py::arg("high") = py::none(), py::arg("blend") = 0.f,
                     "Takes a shape away from what is there already. The skin that this leaves belongs to the part.")
                .def("mark", [](NamedParts& self, const std::string& part, const py::function& distance, const std::optional<Place>& low, const std::optional<Place>& high, float blend) { put(self, NamedParts::How::Mark, part, distance, low, high, blend); },
                     py::arg("part"), py::arg("distance"), py::arg("low") = py::none(), py::arg("high") = py::none(), py::arg("blend") = 0.f,
                     "Gives a part the skin that is inside of a shape, whose edge is `blend` wide. The solid stays as it is.")
                .def("__call__", [](NamedParts& self, const py::object& points) {
                         const auto at = pointsOf(points, "sdf.Parts: the points");
                         const auto& parts = self.now();
                         std::vector<float> out(at.size());
                         {
                             py::gil_scoped_release release;
                             parts(at.data(), out.data(), at.size());
                         }
                         return numbers(std::move(out));
                     },
                     py::arg("points"), "How far each of (N, 3) points is from all of it.")
                .def("share", [](NamedParts& self, const std::string& part, const py::object& skin) {
                         const auto at = placesOf(skin, "sdf.Parts.share");
                         const auto& parts = self.now();
                         std::vector<float> out;
                         {
                             py::gil_scoped_release release;
                             out = parts.share(part, at);
                         }
                         return numbers(std::move(out));
                     },
                     py::arg("part"), py::arg("skin"), "How much of a part there is at each vertex of a geometry, or at each of (N, 3) points on the skin, 0 to 1. All the parts together are 1.")
                .def("detail", [](NamedParts& self, const py::object& skin) {
                         const auto at = placesOf(skin, "sdf.Parts.detail");
                         const auto& parts = self.now();
                         std::vector<float> out;
                         {
                             py::gil_scoped_release release;
                             out = parts.detail(at);
                         }
                         return numbers(std::move(out));
                     },
                     py::arg("skin"), "How many times finer than the rest each vertex of a geometry is to be, or each of (N, 3) points: as the part that there is most of. "
                                      "For thin_geometry() and unwrap().");

        m.def("mesh",
              [](NamedParts& parts, const Place& low, const Place& high, float cell, int pulls, float crumbs, float normals, std::size_t batch, const std::vector<FinerBox>& finer) {
                  const auto& solid = parts.now();
                  return meshed([&](const Box3& box, const sdf::MeshOptions& options) { return sdf::mesh(solid, box, cell, options, batch); }, low, high, pulls, crumbs, normals, finer);
              },
              py::arg("parts"), py::arg("low"), py::arg("high"), py::arg("cell"), py::arg("pulls") = 2, py::arg("crumbs") = 0.f,
              py::arg("normals") = 0.5f, py::arg("batch") = std::size_t{400'000}, py::arg("finer") = std::vector<FinerBox>{},
              "The surface of a solid of named parts, as below. In the boxes of parts with a cell size of their own the grid is that fine.");
        m.def("mesh",
              [](const py::function& distance, const Place& low, const Place& high, float cell, int pulls, float crumbs, float normals, std::size_t batch, const std::vector<FinerBox>& finer) {
                  const auto ask = distancesOf(distance, "sdf.mesh");
                  return meshed([&](const Box3& box, const sdf::MeshOptions& options) { return sdf::meshInBatches(ask, box, cell, options, batch); }, low, high, pulls, crumbs, normals, finer);
              },
              py::arg("distance"), py::arg("low"), py::arg("high"), py::arg("cell"), py::arg("pulls") = 2, py::arg("crumbs") = 0.f,
              py::arg("normals") = 0.5f, py::arg("batch") = std::size_t{400'000}, py::arg("finer") = std::vector<FinerBox>{},
              "The surface of the solid inside the box from `low` to `high`, from a grid with nodes `cell` apart.\n\n"
              "`distance` gets (N, 3) float32 points, up to `batch` of them, and gives N distances as anything numpy, torch "
              "or Warp calls an array, on the GPU too.\n\n"
              "It is closed, every edge belongs to two triangles, and where the solid runs out of the box it ends on the box. "
              "Each vertex is pulled onto the exact surface `pulls` times. Loose pieces with less than `crumbs` of the "
              "largest one's vertices are left out. The normals are taken over `normals` cells: more is smoother.\n\n"
              "`finer` are boxes in which the grid is finer, each as (low, high, cell). Cells are halved as often as that takes, and "
              "it is one closed surface all the same.");

        // ---- what it is like at a place ----------------------------------------
        m.def("normals",
              [](const py::function& distance, const py::object& points, const std::variant<float, Floats>& step, std::size_t batch) {
                  const auto at = pointsOf(points, "sdf.normals: the points");
                  const auto* own = std::get_if<Floats>(&step);
                  std::vector<Vector3> out;
                  {
                      const auto ask = distancesOf(distance, "sdf.normals");
                      const std::span<const float> steps(own ? own->data() : nullptr, own ? static_cast<std::size_t>(own->size()) : 0);
                      py::gil_scoped_release release;
                      out = own ? sdf::normals(ask, at, steps, batch) : sdf::normals(ask, at, std::get<float>(step), batch);
                  }
                  return rows(std::move(out));
              },
              py::arg("distance"), py::arg("points"), py::arg("step"), py::arg("batch") = std::size_t{400'000},
              "Which way the surface of a solid faces at each of the points on it or near it: where the distance grows "
              "fastest, (N, 3) and of unit length. `step` is how far off it is looked at, one for all or one for each, and what is smaller "
              "than that isn't seen.\n\n"
              "`distance` is a function as in mesh(), here and in the next two.");
        m.def("occlusion",
              [](const py::function& distance, const py::object& points, const py::object& normals, float reach, std::size_t batch) {
                  const auto at = pointsOf(points, "sdf.occlusion: the points"), up = pointsOf(normals, "sdf.occlusion: the normals");
                  std::vector<float> out;
                  {
                      const auto ask = distancesOf(distance, "sdf.occlusion");
                      py::gil_scoped_release release;
                      out = sdf::occlusion(ask, at, up, reach, batch);
                  }
                  const auto n = static_cast<py::ssize_t>(out.size());
                  return handedOver<float>(std::move(out), {n});
              },
              py::arg("distance"), py::arg("points"), py::arg("normals"), py::arg("reach"), py::arg("batch") = std::size_t{400'000},
              "How open it is at each of the points, seen along the normal: 1 on a plain, 0 deep in a slit. What is farther off "
              "than `reach` hides nothing. An ao_map wants just this.");
        m.def("convexity",
              [](const py::function& distance, const py::object& points, float size, std::size_t batch) {
                  const auto at = pointsOf(points, "sdf.convexity: the points");
                  std::vector<float> out;
                  {
                      const auto ask = distancesOf(distance, "sdf.convexity");
                      py::gil_scoped_release release;
                      out = sdf::convexity(ask, at, size, batch);
                  }
                  const auto n = static_cast<py::ssize_t>(out.size());
                  return handedOver<float>(std::move(out), {n});
              },
              py::arg("distance"), py::arg("points"), py::arg("size"), py::arg("batch") = std::size_t{400'000},
              "-1 in a crease, 0 where it is flat and 1 on an edge or a knob, those of about the given size: where dirt gathers "
              "and where paint wears off.");
    }

}// namespace threepp_py
