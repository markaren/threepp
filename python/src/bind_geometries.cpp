// Geometry factories. Each is a BufferGeometry subclass constructed through its
// float-argument `create(...)` overload, with defaults copied verbatim from the
// C++ headers so Python construction matches three.js.
#include "bindings.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/geometries/geometries.hpp"
// Not aggregated by geometries.hpp:
#include "threepp/extras/core/Shape.hpp"
#include "threepp/extras/geometry/Unwrap.hpp"
#include "threepp/geometries/ConvexGeometry.hpp"
#include "threepp/geometries/ExtrudeGeometry.hpp"
#include "threepp/geometries/OctahedronGeometry.hpp"
#include "threepp/geometries/TorusKnotGeometry.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Euler.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <optional>
#include <span>
#include <stdexcept>

using namespace threepp;

namespace threepp_py {

    void init_geometries(py::module_& m) {

        py::class_<BoxGeometry, BufferGeometry, std::shared_ptr<BoxGeometry>>(m, "BoxGeometry")
                .def(py::init([](float w, float h, float d, unsigned ws, unsigned hs, unsigned ds) {
                    return BoxGeometry::create(w, h, d, ws, hs, ds);
                }),
                     py::arg("width") = 1.f, py::arg("height") = 1.f, py::arg("depth") = 1.f,
                     py::arg("width_segments") = 1, py::arg("height_segments") = 1, py::arg("depth_segments") = 1)
                .def_readonly("width", &BoxGeometry::width)
                .def_readonly("height", &BoxGeometry::height)
                .def_readonly("depth", &BoxGeometry::depth);

        py::class_<SphereGeometry, BufferGeometry, std::shared_ptr<SphereGeometry>>(m, "SphereGeometry")
                .def(py::init([](float radius, unsigned ws, unsigned hs, float phiStart, float phiLength, float thetaStart, float thetaLength) {
                    return SphereGeometry::create(radius, ws, hs, phiStart, phiLength, thetaStart, thetaLength);
                }),
                     py::arg("radius") = 1.f, py::arg("width_segments") = 16, py::arg("height_segments") = 12,
                     py::arg("phi_start") = 0.f, py::arg("phi_length") = math::TWO_PI,
                     py::arg("theta_start") = 0.f, py::arg("theta_length") = math::PI)
                .def_readonly("radius", &SphereGeometry::radius);

        py::class_<PlaneGeometry, BufferGeometry, std::shared_ptr<PlaneGeometry>>(m, "PlaneGeometry")
                .def(py::init([](float w, float h, unsigned ws, unsigned hs) {
                    return PlaneGeometry::create(w, h, ws, hs);
                }),
                     py::arg("width") = 1.f, py::arg("height") = 1.f,
                     py::arg("width_segments") = 1, py::arg("height_segments") = 1)
                .def_readonly("width", &PlaneGeometry::width)
                .def_readonly("height", &PlaneGeometry::height);

        py::class_<CylinderGeometry, BufferGeometry, std::shared_ptr<CylinderGeometry>>(m, "CylinderGeometry")
                .def(py::init([](float rt, float rb, float h, unsigned rs, unsigned hs, bool open, float ts, float tl) {
                    return CylinderGeometry::create(rt, rb, h, rs, hs, open, ts, tl);
                }),
                     py::arg("radius_top") = 1.f, py::arg("radius_bottom") = 1.f, py::arg("height") = 1.f,
                     py::arg("radial_segments") = 16, py::arg("height_segments") = 1, py::arg("open_ended") = false,
                     py::arg("theta_start") = 0.f, py::arg("theta_length") = math::TWO_PI);

        py::class_<ConeGeometry, BufferGeometry, std::shared_ptr<ConeGeometry>>(m, "ConeGeometry")
                .def(py::init([](float radius, float h, unsigned rs, unsigned hs, bool open, float ts, float tl) {
                    return ConeGeometry::create(radius, h, rs, hs, open, ts, tl);
                }),
                     py::arg("radius") = 1.f, py::arg("height") = 1.f,
                     py::arg("radial_segments") = 16, py::arg("height_segments") = 1, py::arg("open_ended") = false,
                     py::arg("theta_start") = 0.f, py::arg("theta_length") = math::TWO_PI);

        // three.js' DecalGeometry: the triangles of `mesh` inside an oriented box (position, orientation, size),
        // clipped to it and projected along its z for uvs, in world space. Draw it with a transparent material,
        // depth_write=False and polygon_offset=True (polygon_offset_factor < 0): that is the decal signature the
        // Vulkan gbuffer routes to its albedo-blend pipeline; GL draws it forward with the depth bias.
        py::class_<DecalGeometry, BufferGeometry, std::shared_ptr<DecalGeometry>>(m, "DecalGeometry")
                .def(py::init([](const Mesh& mesh, const Vector3& position, const Euler& orientation, const Vector3& size) {
                    return DecalGeometry::create(mesh, position, orientation, size);
                }),
                     py::arg("mesh"), py::arg("position"), py::arg("orientation"), py::arg("size"),
                     "The part of mesh's surface inside the box at position, turned by orientation (Euler), of "
                     "size (x, y across, z the projection depth), as world-space triangles with uvs over the box "
                     "face. Use it with a material that is transparent, depth_write=False and polygon_offset=True "
                     "(factor about -4): a decal (bullet holes, blood, scorch marks).");

        py::class_<CapsuleGeometry, BufferGeometry, std::shared_ptr<CapsuleGeometry>>(m, "CapsuleGeometry")
                .def(py::init([](float radius, float length, unsigned cs, unsigned rs) {
                    return CapsuleGeometry::create(radius, length, cs, rs);
                }),
                     py::arg("radius") = 0.5f, py::arg("length") = 1.f,
                     py::arg("cap_segments") = 8, py::arg("radial_segments") = 16)
                .def_readonly("radius", &CapsuleGeometry::radius)
                .def_readonly("length", &CapsuleGeometry::length);

        py::class_<TorusGeometry, BufferGeometry, std::shared_ptr<TorusGeometry>>(m, "TorusGeometry")
                .def(py::init([](float radius, float tube, unsigned rs, unsigned ts, float arc) {
                    return TorusGeometry::create(radius, tube, rs, ts, arc);
                }),
                     py::arg("radius") = 1.f, py::arg("tube") = 0.4f,
                     py::arg("radial_segments") = 20, py::arg("tubular_segments") = 64, py::arg("arc") = math::TWO_PI);

        py::class_<TorusKnotGeometry, BufferGeometry, std::shared_ptr<TorusKnotGeometry>>(m, "TorusKnotGeometry")
                .def(py::init([](float radius, float tube, unsigned ts, unsigned rs, unsigned p, unsigned q) {
                    return TorusKnotGeometry::create(radius, tube, ts, rs, p, q);
                }),
                     py::arg("radius") = 1.f, py::arg("tube") = 0.4f,
                     py::arg("tubular_segments") = 64, py::arg("radial_segments") = 16,
                     py::arg("p") = 2, py::arg("q") = 3);

        py::class_<CircleGeometry, BufferGeometry, std::shared_ptr<CircleGeometry>>(m, "CircleGeometry")
                .def(py::init([](float radius, unsigned segments, float thetaStart, float thetaLength) {
                    return CircleGeometry::create(radius, segments, thetaStart, thetaLength);
                }),
                     py::arg("radius") = 1.f, py::arg("segments") = 16,
                     py::arg("theta_start") = 0.f, py::arg("theta_length") = math::TWO_PI);

        py::class_<RingGeometry, BufferGeometry, std::shared_ptr<RingGeometry>>(m, "RingGeometry")
                .def(py::init([](float inner, float outer, unsigned ts, unsigned ps, float thetaStart, float thetaLength) {
                    return RingGeometry::create(inner, outer, ts, ps, thetaStart, thetaLength);
                }),
                     py::arg("inner_radius") = 0.5f, py::arg("outer_radius") = 1.f,
                     py::arg("theta_segments") = 16, py::arg("phi_segments") = 2,
                     py::arg("theta_start") = 0.f, py::arg("theta_length") = math::TWO_PI);

        py::class_<IcosahedronGeometry, BufferGeometry, std::shared_ptr<IcosahedronGeometry>>(m, "IcosahedronGeometry")
                .def(py::init([](float radius, unsigned detail) {
                    return IcosahedronGeometry::create(radius, detail);
                }),
                     py::arg("radius") = 1.f, py::arg("detail") = 0);

        py::class_<OctahedronGeometry, BufferGeometry, std::shared_ptr<OctahedronGeometry>>(m, "OctahedronGeometry")
                .def(py::init([](float radius, unsigned detail) {
                    return OctahedronGeometry::create(radius, detail);
                }),
                     py::arg("radius") = 1.f, py::arg("detail") = 0);

        // ---- ConvexGeometry --------------------------------------------------
        // Convex hull of an input point set (pass a list of Vector3).
        // contains_point() is a cheap point-in-hull test; a negative tolerance asks
        // for the point to lie that far inside, None uses the geometry's own.
        py::class_<ConvexGeometry, BufferGeometry, std::shared_ptr<ConvexGeometry>>(m, "ConvexGeometry")
                .def(py::init([](const std::vector<Vector3>& points) {
                    return ConvexGeometry::create(points);
                }),
                     py::arg("points"))
                .def("contains_point", &ConvexGeometry::containsPoint, py::arg("point"), py::arg("tolerance") = py::none());

        // ---- TubeGeometry ----------------------------------------------------
        // `path` is kept alive by the geometry. radial_segments defaults to 8 as in
        // three.js (the C++ create() default is 16).
        py::class_<TubeGeometry, BufferGeometry, std::shared_ptr<TubeGeometry>>(m, "TubeGeometry")
                .def(py::init([](std::shared_ptr<Curve3> path, unsigned ts, float radius, unsigned rs, bool closed) {
                         if (!path) throw std::invalid_argument("TubeGeometry: path must not be None");
                         return TubeGeometry::create(std::move(path), TubeGeometry::Params(ts, radius, rs, closed));
                     }),
                     py::arg("path"), py::arg("tubular_segments") = 64, py::arg("radius") = 1.f,
                     py::arg("radial_segments") = 8, py::arg("closed") = false)
                .def_readonly("radius", &TubeGeometry::radius)
                .def("get_path", &TubeGeometry::getPath, py::return_value_policy::reference_internal);

        // ---- ExtrudeGeometry -------------------------------------------------
        // One Shape or a list of them, swept `depth` along +z. bevel_enabled defaults
        // to True as in three.js. The output is non-indexed.
        py::class_<ExtrudeGeometry, BufferGeometry, std::shared_ptr<ExtrudeGeometry>>(m, "ExtrudeGeometry")
                .def(py::init([](const py::object& shapes, float depth, unsigned steps, bool bevelEnabled,
                                 unsigned curveSegments, float bevelThickness, float bevelSize,
                                 float bevelOffset, unsigned bevelSegments) {
                         std::vector<Shape> list;
                         if (py::isinstance<Shape>(shapes)) {
                             list.push_back(shapes.cast<Shape>());
                         } else {
                             for (const auto& h : shapes) list.push_back(h.cast<Shape>());
                         }
                         if (list.empty()) throw std::invalid_argument("ExtrudeGeometry: needs at least one shape");

                         ExtrudeGeometry::Options options;
                         options.depth = depth;
                         options.steps = steps;
                         options.bevelEnabled = bevelEnabled;
                         options.curveSegments = curveSegments;
                         options.bevelThickness = bevelThickness;
                         options.bevelSize = bevelSize;
                         options.bevelOffset = bevelOffset;
                         options.bevelSegments = bevelSegments;
                         return ExtrudeGeometry::create(list, options);
                     }),
                     py::arg("shapes"), py::arg("depth") = 1.f, py::arg("steps") = 1,
                     py::arg("bevel_enabled") = true, py::arg("curve_segments") = 12,
                     py::arg("bevel_thickness") = 0.2f, py::arg("bevel_size") = 0.1f,
                     py::arg("bevel_offset") = 0.f, py::arg("bevel_segments") = 3);

        // ---- ShapeGeometry ---------------------------------------------------
        // Flat triangulation of the shapes.
        py::class_<ShapeGeometry, BufferGeometry, std::shared_ptr<ShapeGeometry>>(m, "ShapeGeometry")
                .def(py::init([](const py::object& shapes, unsigned curveSegments) {
                         std::vector<Shape> list;
                         if (py::isinstance<Shape>(shapes)) {
                             list.push_back(shapes.cast<Shape>());
                         } else {
                             for (const auto& h : shapes) list.push_back(h.cast<Shape>());
                         }
                         if (list.empty()) throw std::invalid_argument("ShapeGeometry: needs at least one shape");
                         return ShapeGeometry::create(list, curveSegments);
                     }),
                     py::arg("shapes"), py::arg("curve_segments") = 12);

        // ---- BufferGeometry merge / simplify utilities (free functions) ------
        // Merge static scene geometry into one draw, or weld / decimate imported
        // meshes for faster GPU sim. Each returns a new BufferGeometry.
        m.def("merge_buffer_geometries",
              [](const std::vector<std::shared_ptr<BufferGeometry>>& geometries, bool use_groups) {
                  for (const auto& g : geometries) {
                      if (!g) throw std::invalid_argument("merge_buffer_geometries: a geometry is None");
                  }
                  return mergeBufferGeometries(geometries, use_groups);
              },
              py::arg("geometries"), py::arg("use_groups") = false);
        m.def("merge_vertices",
              [](const BufferGeometry& geometry, float tolerance) {
                  py::gil_scoped_release release;
                  return mergeVertices(geometry, tolerance);
              },
              py::arg("geometry"), py::arg("tolerance") = 1e-4f);
        m.def("simplify_geometry",
              [](const BufferGeometry& geometry, float ratio, float error) {
                  py::gil_scoped_release release;
                  return simplifyGeometry(geometry, ratio, error);
              },
              py::arg("geometry"), py::arg("ratio"), py::arg("error") = 1e-2f);
        m.def("thin_geometry",
              [](const BufferGeometry& geometry, float off, bool keep_rim, const std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>>& detail) {
                  const std::span<const float> own(detail ? detail->data() : nullptr, detail ? static_cast<std::size_t>(detail->size()) : 0);
                  if (detail && (detail->ndim() != 1 || own.empty())) throw std::invalid_argument("thin_geometry: detail must be one number per vertex");
                  py::gil_scoped_release release;
                  return thinGeometry(geometry, off, keep_rim, own);
              },
              py::arg("geometry"), py::arg("off"), py::arg("keep_rim") = false, py::arg("detail") = py::none(),
              "The same surface in as few triangles as stay within `off` of it, in the geometry's own units. Vertices are "
              "left out and none is moved, so uvs, normals, colours and skin weights stay as they were. Open edges, such as the "
              "hem of a cloth or a hole, stay within `off` as well; keep_rim leaves the vertices along them alone, for a mesh "
              "whose edges meet others.\n\n"
              "`detail` is a number above 0 for each vertex, and it stays within `off` over that round each: half as far off where it "
              "is 2. sdf.Parts.detail() gives it for a solid of named parts.\n\n"
              "A mesh that will get a normal map from a Bake needs no normals of its own, and gets lighter without them: "
              "delete_attribute(\"normal\") before this, and compute_vertex_normals() after it.");

        py::class_<Unwrapped>(m, "Unwrapped", "What unwrap() returns.")
                .def_readonly("geometry", &Unwrapped::geometry,
                              "The same triangles in the same order, with an index and a uv. Every other attribute is as it was.")
                .def_property_readonly("pieces", [](const Unwrapped& u) { return py::array_t<int>(static_cast<py::ssize_t>(u.pieces.size()), u.pieces.data()); }, "The piece each triangle belongs to.")
                .def_property_readonly("vertices", [](const Unwrapped& u) { return py::array_t<unsigned int>(static_cast<py::ssize_t>(u.vertices.size()), u.vertices.data()); }, "Which of the old vertices each vertex was.")
                .def_readonly("count", &Unwrapped::count, "The number of pieces.")
                .def_readonly("density", &Unwrapped::density, "Texels to a unit of length, where the detail is 1.")
                .def_readonly("used", &Unwrapped::used, "The share of the sheet that is covered.");
        m.def("unwrap",
              [](const BufferGeometry& geometry, float stretch, int size, float margin, const std::optional<py::array_t<int, py::array::c_style | py::array::forcecast>>& parts, const std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>>& detail) {
                  UnwrapOptions options{stretch, size, margin, {}, {}};
                  if (parts) {
                      if (parts->ndim() != 1) throw std::invalid_argument("unwrap: parts must be one number per triangle");
                      options.parts.assign(parts->data(), parts->data() + parts->size());
                  }
                  if (detail) {
                      if (detail->ndim() != 1 || detail->size() == 0) throw std::invalid_argument("unwrap: detail must be one number per vertex");
                      options.detail.assign(detail->data(), detail->data() + detail->size());
                  }
                  py::gil_scoped_release release;
                  return unwrap(geometry, options);
              },
              py::arg("geometry"), py::arg("stretch") = 1.3f, py::arg("size") = 2048, py::arg("margin") = 4.f, py::arg("parts") = py::none(), py::arg("detail") = py::none(),
              "Lays the surface of any mesh out flat, so that a picture can be put on it: gives it a uv, with its vertices "
              "doubled along the seams. It is cut into few pieces, none of which overlap or are mirrored, all at the same "
              "scale. stretch: how much longer or shorter a length may get, for all but a twentieth of a piece; less stretch is "
              "more pieces. size, margin: texels along the sheet, and how many stay free between two pieces. parts: a number "
              "per triangle; a seam runs wherever two that differ meet. detail: a number above 0 per vertex, for so many times as many "
              "texels to a length there, as sdf.Parts.detail() gives it. A piece has one scale for all of it, so a seam runs where two of "
              "them meet that differ by about a half or more.\n\n"
              "A piece far longer than the others, such as a strap, is cut across, as it would make the picture coarser for all "
              "of them. That can only be done between its triangles, and thin_geometry leaves a straight strap with triangles as "
              "long as it is.");
    }

}// namespace threepp_py
