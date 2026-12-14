// Point-cloud algorithms: voxel spatial index, ICP registration, marching cubes.
// Primary interface uses numpy (N,3) float32 arrays for speed; Vector3 lists
// also accepted via pybind11/stl.h.
#include "bindings.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/geometry/DistanceField.hpp"
#include "threepp/extras/pointcloud/Icp.hpp"
#include "threepp/extras/pointcloud/MarchingCubes.hpp"
#include "threepp/extras/pointcloud/VoxelGrid.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

using namespace threepp;
namespace py = pybind11;

namespace {

    // A contiguous (N,3) float32 buffer and a std::vector<Vector3> have the same
    // bytes, so both conversions below are a single memcpy. Clouds crossing this
    // boundary run to hundreds of thousands of points.
    static_assert(sizeof(Vector3) == 3 * sizeof(float) && std::is_standard_layout_v<Vector3>,
                  "Vector3 must be three tightly packed floats for the memcpy conversions below");

    // (N,3) float32 numpy array → std::vector<Vector3>
    std::vector<Vector3> numpyToPoints(const py::array_t<float, py::array::c_style | py::array::forcecast>& arr) {
        if (arr.ndim() != 2 || arr.shape(1) != 3)
            throw std::invalid_argument("point array must be shape (N, 3)");
        std::vector<Vector3> pts(static_cast<std::size_t>(arr.shape(0)));
        if (!pts.empty()) std::memcpy(pts.data(), arr.data(), pts.size() * sizeof(Vector3));
        return pts;
    }

    // std::vector<Vector3> → (N,3) float32 numpy array
    py::array_t<float> pointsToNumpy(const std::vector<Vector3>& pts) {
        py::array_t<float> arr({static_cast<py::ssize_t>(pts.size()), static_cast<py::ssize_t>(3)});
        if (!pts.empty()) std::memcpy(arr.mutable_data(), pts.data(), pts.size() * sizeof(Vector3));
        return arr;
    }

    void requireVoxelSize(float size) {
        if (!(size > 0.f)) throw std::invalid_argument("voxel_size must be > 0");
    }

}// namespace

namespace threepp_py {

    void init_pointcloud(py::module_& m) {

        // ---- VoxelGrid -------------------------------------------------------
        py::class_<VoxelGrid>(m, "VoxelGrid",
                "Voxel-hash spatial index. O(1) insert, nearest-neighbour queries over the "
                "27 surrounding voxels. Use voxelSize >= search radius for exact results.")
                .def(py::init([](float voxel_size, std::size_t max_points_per_voxel, float min_spacing) {
                         requireVoxelSize(voxel_size);
                         return VoxelGrid(voxel_size, max_points_per_voxel, min_spacing);
                     }),
                     py::arg("voxel_size"),
                     py::arg("max_points_per_voxel") = 20,
                     py::arg("min_spacing") = 0.f)
                .def("clear", &VoxelGrid::clear)
                .def_property_readonly("empty", &VoxelGrid::empty)
                .def_property_readonly("size", &VoxelGrid::size)
                .def_property_readonly("voxel_size", &VoxelGrid::voxelSize)
                .def_property_readonly("voxel_count", &VoxelGrid::voxelCount)
                .def("insert", &VoxelGrid::insert, py::arg("point"),
                     "Insert a single Vector3. Returns True if stored (passed cap + spacing).")
                .def("insert_array", [](VoxelGrid& self, const py::array_t<float, py::array::c_style | py::array::forcecast>& arr) {
                         auto pts = numpyToPoints(arr);
                         // GIL released for the insert loop (matches splat/marching
                         // below). Contract: don't touch the same VoxelGrid from
                         // another Python thread concurrently — the GIL no longer
                         // serialises it for you.
                         py::gil_scoped_release release;
                         std::size_t n = 0;
                         for (const auto& p : pts) n += self.insert(p) ? 1 : 0;
                         return n;
                     }, py::arg("points"),
                     "Insert an (N,3) float32 array. Returns number of points actually stored.")
                .def("nearest", [](const VoxelGrid& self, const Vector3& query, float max_dist) -> py::object {
                         Vector3 out;
                         if (self.nearest(query, max_dist, out)) return py::cast(out);
                         return py::none();
                     }, py::arg("query"), py::arg("max_dist"),
                     "Nearest stored point within max_dist. Returns Vector3 or None.")
                .def("collect", [](const VoxelGrid& self) {
                         std::vector<Vector3> pts;
                         self.collect(pts);
                         return pointsToNumpy(pts);
                     }, "Return all stored points as (N,3) float32 numpy array.")
                .def("collect_voxel_centers", [](const VoxelGrid& self) {
                         std::vector<Vector3> pts;
                         self.collectVoxelCenters(pts);
                         return pointsToNumpy(pts);
                     }, "Return one centre point per occupied voxel as (N,3) float32 numpy array.");

        // ---- voxel_downsample -----------------------------------------------
        m.def("voxel_downsample",
              [](const py::array_t<float, py::array::c_style | py::array::forcecast>& arr, float voxel_size) {
                  requireVoxelSize(voxel_size);
                  auto pts = numpyToPoints(arr);
                  return pointsToNumpy(voxelDownsample(pts, voxel_size));
              },
              py::arg("points"), py::arg("voxel_size"),
              "Voxel-downsample an (N,3) float32 point array. Returns (M,3) float32.");

        // ---- IcpOptions / IcpResult ------------------------------------------
        py::class_<IcpOptions>(m, "IcpOptions")
                .def(py::init<>())
                .def_readwrite("max_iterations", &IcpOptions::maxIterations)
                .def_readwrite("max_correspondence_distance", &IcpOptions::maxCorrespondenceDistance)
                .def_readwrite("min_correspondence_distance", &IcpOptions::minCorrespondenceDistance)
                .def_readwrite("robust_sigma", &IcpOptions::robustSigma)
                .def_readwrite("translation_tolerance", &IcpOptions::translationTolerance)
                .def_readwrite("rotation_tolerance", &IcpOptions::rotationTolerance);

        py::class_<IcpResult>(m, "IcpResult")
                .def_readonly("iterations", &IcpResult::iterations)
                .def_readonly("correspondences", &IcpResult::correspondences)
                .def_readonly("converged", &IcpResult::converged)
                .def("__repr__", [](const IcpResult& r) {
                    return "<IcpResult iters=" + std::to_string(r.iterations) +
                           " corr=" + std::to_string(r.correspondences) +
                           " converged=" + (r.converged ? "True" : "False") + ">";
                });

        // ---- icp_point_to_point ----------------------------------------------
        m.def("icp_point_to_point",
              [](const py::array_t<float, py::array::c_style | py::array::forcecast>& source,
                 const VoxelGrid& target, Matrix4& pose, const IcpOptions& opts) {
                  auto pts = numpyToPoints(source);
                  // GIL released for the solve. Contract: `target` and `pose` must
                  // not be touched from other Python threads while this runs.
                  py::gil_scoped_release release;
                  return icpPointToPoint(pts, target, pose, opts);
              },
              py::arg("source"), py::arg("target"), py::arg("pose"), py::arg("opts") = IcpOptions{},
              "Register source (N,3) float32 array against a VoxelGrid target. "
              "pose (Matrix4) is updated in place; seed it with an initial guess first.");

        // ---- ScalarField -----------------------------------------------------
        py::class_<ScalarField>(m, "ScalarField")
                .def(py::init<>())
                .def_readonly("nx", &ScalarField::nx)
                .def_readonly("ny", &ScalarField::ny)
                .def_readonly("nz", &ScalarField::nz)
                .def_readonly("origin", &ScalarField::origin)
                .def_readonly("cell_size", &ScalarField::cellSize)
                .def_property_readonly("empty", &ScalarField::empty)
                .def("at", &ScalarField::at, py::arg("x"), py::arg("y"), py::arg("z"))
                .def("data_numpy", [](const ScalarField& f) {
                         py::array_t<float> arr({f.nz, f.ny, f.nx});
                         std::memcpy(arr.mutable_data(), f.data.data(), f.data.size() * sizeof(float));
                         return arr;
                     }, "Return field data as (nz, ny, nx) float32 numpy array.")
                // The inverse of data_numpy: any field computed in numpy (a TSDF fused
                // from depth images, an SDF, a density) can go through marching_cubes.
                .def_static("from_numpy", [](const py::array_t<float, py::array::c_style | py::array::forcecast>& data,
                                             const Vector3& origin, float cell_size) {
                         if (data.ndim() != 3) throw std::runtime_error("ScalarField.from_numpy: expected a (nz, ny, nx) array");
                         if (cell_size <= 0.f) throw std::runtime_error("ScalarField.from_numpy: cell_size must be > 0");
                         ScalarField f;
                         f.nz = static_cast<int>(data.shape(0));
                         f.ny = static_cast<int>(data.shape(1));
                         f.nx = static_cast<int>(data.shape(2));
                         f.data.assign(data.data(), data.data() + data.size());
                         f.origin = origin;
                         f.cellSize = cell_size;
                         return f;
                     }, py::arg("data"), py::arg("origin"), py::arg("cell_size"),
                     "Field from a (nz, ny, nx) float32 array (the layout data_numpy returns); node "
                     "(x, y, z) sits at origin + cell_size * (x, y, z).");

        // ---- SurfaceSet / DistanceField --------------------------------------
        using Points = py::array_t<float, py::array::c_style | py::array::forcecast>;

        py::class_<SurfaceSet>(m, "SurfaceSet",
                "Meshes and points, gathered up to measure distances to. What is added is copied. Each connected "
                "part of a mesh that is closed counts as a solid, with the distance below zero inside; a part that "
                "is open is a sheet, and the distance to it is positive on both sides.")
                .def(py::init<>())
                .def("add_geometry", &SurfaceSet::addGeometry, py::return_value_policy::reference_internal,
                     py::arg("geometry"), py::arg("transform") = Matrix4(), py::arg("solid") = true,
                     "The triangles of a geometry, moved by `transform`. solid=False: closed parts are shells too.")
                .def("add_object", &SurfaceSet::addObject, py::return_value_policy::reference_internal,
                     py::arg("root"), py::arg("solid") = true,
                     "Every visible mesh at or below `root`, instances included, where it is in the world.")
                .def("add_points", [](SurfaceSet& self, const Points& points, float radius) -> SurfaceSet& {
                         return self.addPoints(numpyToPoints(points), radius);
                     }, py::return_value_policy::reference_internal, py::arg("points"), py::arg("radius") = 0.f,
                     "(N,3) points, each a ball of the given radius: a lidar scan, a depth image, occupied voxels.")
                .def_property_readonly("empty", &SurfaceSet::empty)
                .def_property_readonly("bounds", &SurfaceSet::bounds)
                .def("distance", &SurfaceSet::distance, py::arg("point"),
                     py::arg("max_distance") = std::numeric_limits<float>::infinity(),
                     "The exact distance to the nearest surface, below zero inside a solid; max_distance when there "
                     "is none that near.")
                .def("distance", [](const SurfaceSet& self, const Points& points, float max_distance) {
                         const auto p = numpyToPoints(points);
                         py::array_t<float> out(static_cast<py::ssize_t>(p.size()));
                         auto* d = out.mutable_data();
                         {
                             py::gil_scoped_release release;
                             for (std::size_t i = 0; i < p.size(); ++i) d[i] = self.distance(p[i], max_distance);
                         }
                         return out;
                     }, py::arg("points"), py::arg("max_distance") = std::numeric_limits<float>::infinity(),
                     "The same for (N,3) points, as N distances.");

        py::class_<DistanceField, std::shared_ptr<DistanceField>>(m, "DistanceField",
                "The distance to the nearest surface, sampled on a grid and interpolated: typically a hundredth of "
                "a cell off, up to half of one at an edge, at a sheet or midway between two surfaces.")
                .def(py::init([](const SurfaceSet& surfaces, float cell_size, float margin) {
                         py::gil_scoped_release release;
                         return std::make_shared<DistanceField>(surfaces, cell_size, margin);
                     }), py::arg("surfaces"), py::arg("cell_size"), py::arg("margin") = 0.25f,
                     "Over the surfaces and `margin` round them.")
                .def(py::init([](const SurfaceSet& surfaces, float cell_size, const Box3& bounds) {
                         py::gil_scoped_release release;
                         return std::make_shared<DistanceField>(surfaces, cell_size, bounds);
                     }), py::arg("surfaces"), py::arg("cell_size"), py::arg("bounds"),
                     "Over `bounds` only. Surfaces outside still count for the distances inside.")
                .def(py::init<ScalarField>(), py::arg("values"), "From distances worked out elsewhere.")
                .def_property_readonly("empty", &DistanceField::empty)
                .def_property_readonly("bounds", &DistanceField::bounds)
                .def_property_readonly("values", &DistanceField::values, py::return_value_policy::reference_internal,
                                       "The grid itself, a ScalarField. marching_cubes at level d makes the surface d "
                                       "away from everything.")
                .def("distance", &DistanceField::distance, py::arg("point"),
                     "Interpolated. Outside the grid it is the least it can be when there is nothing out there.")
                .def("distance", [](const DistanceField& self, const Points& points) {
                         const auto p = numpyToPoints(points);
                         py::array_t<float> out(static_cast<py::ssize_t>(p.size()));
                         auto* d = out.mutable_data();
                         {
                             py::gil_scoped_release release;
                             for (std::size_t i = 0; i < p.size(); ++i) d[i] = self.distance(p[i]);
                         }
                         return out;
                     }, py::arg("points"), "The same for (N,3) points, as N distances.")
                .def("gradient", &DistanceField::gradient, py::arg("point"),
                     "The direction in which the distance grows fastest, about 1 long: the way out.")
                .def("gradient", [](const DistanceField& self, const Points& points) {
                         auto p = numpyToPoints(points);
                         {
                             py::gil_scoped_release release;
                             for (auto& v : p) v = self.gradient(v);
                         }
                         return pointsToNumpy(p);
                     }, py::arg("points"), "The same for (N,3) points, as (N,3) directions.");

        // ---- IsoMesh --------------------------------------------------------
        py::class_<IsoMesh>(m, "IsoMesh")
                .def(py::init<>())
                .def_property_readonly("empty", &IsoMesh::empty)
                .def_property_readonly("positions", [](const IsoMesh& m) {
                         return pointsToNumpy(m.positions);
                     }, "(N,3) float32 vertex positions (3 per triangle, unwelded).")
                .def_property_readonly("normals", [](const IsoMesh& m) {
                         return pointsToNumpy(m.normals);
                     }, "(N,3) float32 per-vertex normals.");

        // ---- splat_points_to_field / marching_cubes -------------------------
        m.def("splat_points_to_field",
              [](const py::array_t<float, py::array::c_style | py::array::forcecast>& arr,
                 float cell_size, float radius, std::size_t max_nodes) {
                  auto pts = numpyToPoints(arr);
                  py::gil_scoped_release release;
                  return splatPointsToField(pts, cell_size, radius, max_nodes);
              },
              py::arg("points"), py::arg("cell_size"), py::arg("radius"),
              py::arg("max_nodes") = std::size_t(8'000'000),
              "Build a union-of-balls scalar field from an (N,3) point array.");

        m.def("marching_cubes",
              [](const ScalarField& f, float isolevel) {
                  py::gil_scoped_release release;
                  return marchingCubes(f, isolevel);
              },
              py::arg("field"), py::arg("isolevel") = 0.5f,
              "Extract an isosurface mesh from a ScalarField. Returns an IsoMesh.");

        // ---- iso_mesh_to_geometry -------------------------------------------
        m.def("iso_mesh_to_geometry",
              [](const IsoMesh& iso) {
                  auto geom = BufferGeometry::create();
                  const auto n = iso.positions.size();
                  std::vector<float> pos(n * 3), nrm(n * 3);
                  for (std::size_t i = 0; i < n; ++i) {
                      pos[i * 3 + 0] = iso.positions[i].x;
                      pos[i * 3 + 1] = iso.positions[i].y;
                      pos[i * 3 + 2] = iso.positions[i].z;
                      nrm[i * 3 + 0] = iso.normals[i].x;
                      nrm[i * 3 + 1] = iso.normals[i].y;
                      nrm[i * 3 + 2] = iso.normals[i].z;
                  }
                  geom->setAttribute("position", FloatBufferAttribute::create(std::move(pos), 3));
                  geom->setAttribute("normal", FloatBufferAttribute::create(std::move(nrm), 3));
                  return geom;
              },
              py::arg("iso_mesh"),
              "Convert an IsoMesh to a BufferGeometry ready for tp.Mesh(geom, material).");
    }

}// namespace threepp_py
